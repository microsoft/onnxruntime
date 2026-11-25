# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""CUDA tests for the opt-in BF16/INT4 MatMulNBits short GEMM (session config ep.cuda.fpa_intb_short_gemm).

On sm_12x the kernel takes up to 16 rows of a block-size-32 weight without zero points or bias. It must match a float64
reference of the dequantized weight up to the BF16 rounding of the output, with one and two row tiles (M <= 8 and
9..16) and with both K-warp counts (8 while N / 16 <= 3 * SMs, else 4). More rows, a K the kernel does not tile and
deterministic compute (on the in-tree EP; the plugin EP does not report it to kernels yet) keep the default dispatch,
and an invalid option value fails the session.
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from cuda_plugin_ep_helper import CUDA_PLUGIN_EP_NAME, ensure_cuda_plugin_ep_registered
from onnx import TensorProto, helper

import onnxruntime as ort

SHORT_GEMM = "ep.cuda.fpa_intb_short_gemm"
RECEIPT = "kernel=short GEMM"
BLOCK_SIZE = 32


def _cuda_target():
    """Returns a plugin EP device, the CUDA provider name, or None if CUDA is unavailable."""
    if ensure_cuda_plugin_ep_registered():
        devices = [d for d in ort.get_ep_devices() if d.ep_name == CUDA_PLUGIN_EP_NAME]
        if devices:
            return devices[0]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        return "CUDAExecutionProvider"
    return None


def _bf16_values(values):
    """float32 values that BF16 represents exactly (truncated), and their BF16 bits."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32) & np.uint32(0xFFFF0000)
    return bits.view(np.float32), (bits >> 16).astype(np.uint16)


def _create_session(target, n, k, weights, scale_bits, options):
    node = helper.make_node(
        "MatMulNBits",
        ["A_bf16", "B", "scales"],
        ["Y_bf16"],
        domain="com.microsoft",
        N=n,
        K=k,
        bits=4,
        block_size=BLOCK_SIZE,
    )
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["A"], ["A_bf16"], to=TensorProto.BFLOAT16),
            node,
            helper.make_node("Cast", ["Y_bf16"], ["Y"], to=TensorProto.FLOAT),
        ],
        "short_gemm",
        [helper.make_tensor_value_info("A", TensorProto.FLOAT, ["M", k])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", n])],
        [
            helper.make_tensor("B", TensorProto.UINT8, list(weights.shape), weights.tobytes(), raw=True),
            helper.make_tensor("scales", TensorProto.BFLOAT16, list(scale_bits.shape), scale_bits.tobytes(), raw=True),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
    )
    model.ir_version = 10
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    so.add_session_config_entry("ep.cuda.fpa_intb_gemm", "1")
    # Only the default dispatch of the fallback cases needs tactics; they are profiled when first used.
    so.add_session_config_entry("ep.cuda.fpa_intb_profile_m", "16")
    so.use_deterministic_compute = options.pop("deterministic", False)
    for key, value in options.items():
        so.add_session_config_entry(key, value)
    if isinstance(target, str):
        return ort.InferenceSession(model.SerializeToString(), so, providers=[target])
    so.add_provider_for_devices([target], {})
    return ort.InferenceSession(model.SerializeToString(), so)


# (label, N, K, M values, deterministic compute). N None is the smallest N (a multiple of 64, as the fpA_intB layout
# needs) above 3 * SMs 16-column tiles, where the kernel switches from 8 to 4 K-warps.
CASES = (
    ("kwarps8", 256, 512, (1, 8, 9, 16, 17), False),
    ("kwarps4", None, 512, (1, 8, 9, 16), False),
    ("k_untiled", 256, 320, (1, 16), False),
    ("deterministic", 256, 512, (1, 16), True),
)


def _runs_short_gemm(label, m):
    return label in ("kwarps8", "kwarps4") and m <= 16


def _worker():
    target = _cuda_target()
    if target is None or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        print("SKIP", flush=True)
        return
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    rng = np.random.default_rng(2026)
    for label, n, k, rows, deterministic in CASES:
        if deterministic and not isinstance(target, str):
            # The plugin EP does not pass the session's deterministic compute setting to kernels yet
            # (OpKernelContext::GetUseDeterministicCompute in include/onnxruntime/ep/adapter/op_kernel.h).
            print("DETERMINISTIC UNSUPPORTED", flush=True)
            continue
        cols = n or 64 * (3 * sm_count * 16 // 64 + 1)
        weights = rng.integers(0, 256, (cols, k // BLOCK_SIZE, 16), dtype=np.uint8)
        magnitudes = rng.uniform(0.002, 0.02, (cols, k // BLOCK_SIZE)) * rng.choice(
            (-1.0, 1.0), (cols, k // BLOCK_SIZE)
        )
        scales, scale_bits = _bf16_values(magnitudes)
        q = np.empty((cols, k), dtype=np.float64)
        q[:, 0::2] = (weights & 0x0F).reshape(cols, k // 2)
        q[:, 1::2] = (weights >> 4).reshape(cols, k // 2)
        dequantized = (q - 8.0) * np.repeat(scales.astype(np.float64), BLOCK_SIZE, axis=1)
        session = _create_session(
            target, cols, k, weights, scale_bits, {SHORT_GEMM: "1", "deterministic": deterministic}
        )
        for m in rows:
            a, _ = _bf16_values(rng.standard_normal((m, k)))
            print(f"CASE {label} M={m}", flush=True)
            actual = session.run(None, {"A": a})[0]
            expected = a.astype(np.float64) @ dequantized.T
            # The short GEMM sums in FP32 and rounds once to BF16; the default dispatch is less accurate.
            tolerance = 1e-2 if _runs_short_gemm(label, m) else 5e-2
            np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance, err_msg=f"{label} M={m}")
        del session
    print("DONE", flush=True)

    weights = np.zeros((256, 512 // BLOCK_SIZE, 16), dtype=np.uint8)
    _, scale_bits = _bf16_values(np.ones((256, 512 // BLOCK_SIZE)))
    try:
        _create_session(target, 256, 512, weights, scale_bits, {SHORT_GEMM: "2"})
    except Exception as e:
        print(f"REJECTED {e}", flush=True)


class TestMatMulNBitsShortGemm(unittest.TestCase):
    def test_short_gemm_dispatch_and_parity(self):
        # Run in a subprocess so the dispatch receipts (ORT_FPA_INTB_DEBUG) written to stdout can be inspected.
        env = os.environ.copy()
        env["ORT_FPA_INTB_DEBUG"] = "1"
        package_root = str(Path(ort.__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-6000:])
        if "SKIP" in result.stdout.splitlines():
            self.skipTest("requires a CUDA sm_12x device")
        self.assertIn("DONE", result.stdout)
        self.assertIn("Invalid MatMulNBits short GEMM option '2'", result.stdout)

        receipts = {}
        case = None
        for line in result.stdout.splitlines():
            if line.startswith("CASE "):
                case = line[len("CASE ") :]
                receipts[case] = False
            elif case is not None and RECEIPT in line:
                receipts[case] = True
        skip_deterministic = "DETERMINISTIC UNSUPPORTED" in result.stdout.splitlines()
        expected = {
            f"{label} M={m}": _runs_short_gemm(label, m)
            for label, _, _, rows, deterministic in CASES
            if not (deterministic and skip_deterministic)
            for m in rows
        }
        self.assertEqual(receipts, expected)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        _worker()
    else:
        unittest.main()
