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
import unittest.mock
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


INT8_RECEIPT = "kernel=int8 short GEMM"


def _create_int8_session(target, n, k, block_size, weights, scale_bits, deterministic=False):
    node = helper.make_node(
        "MatMulNBits",
        ["A_bf16", "B", "scales"],
        ["Y_bf16"],
        domain="com.microsoft",
        N=n,
        K=k,
        bits=8,
        block_size=block_size,
    )
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["A"], ["A_bf16"], to=TensorProto.BFLOAT16),
            node,
            helper.make_node("Cast", ["Y_bf16"], ["Y"], to=TensorProto.FLOAT),
        ],
        "int8_short_gemm",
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
    so.add_session_config_entry("ep.cuda.fpa_intb_profile_m", "16,32")
    so.use_deterministic_compute = deterministic
    if isinstance(target, str):
        return ort.InferenceSession(model.SerializeToString(), so, providers=[target])
    so.add_provider_for_devices([target], {})
    return ort.InferenceSession(model.SerializeToString(), so)


# (label, N, K, block_size, M values, deterministic).
# N <= 4096 uses 8 K-warps; N > 4096 uses 4 K-warps. K=384 / K=640 exercise partial K-warp iterations.
INT8_CASES = (
    ("int8_gs32_kw8", 256, 384, 32, (8, 9, 16, 17, 32, 33), False),
    ("int8_gs64_kw8", 256, 640, 64, (9, 16, 32), False),
    ("int8_gs128_kw8", 256, 512, 128, (9, 17, 32), False),
    ("int8_gs32_kw4", 4224, 512, 32, (9, 16, 32), False),
    ("int8_deterministic", 256, 512, 32, (16, 32), True),
)


def _runs_int8_short_gemm(label, m, disabled=False):
    if disabled:
        return False
    return label != "int8_deterministic" and 9 <= m <= 32


def _int8_worker(disabled=False):
    target = _cuda_target()
    if target is None or not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        print("SKIP", flush=True)
        return
    rng = np.random.default_rng(20261128)
    for label, n, k, block_size, rows, deterministic in INT8_CASES:
        if deterministic and not isinstance(target, str):
            print("DETERMINISTIC UNSUPPORTED", flush=True)
            continue
        n_blocks = k // block_size
        weights = rng.integers(0, 256, (n, n_blocks, block_size), dtype=np.uint8)
        magnitudes = rng.uniform(0.002, 0.02, (n, n_blocks)) * rng.choice((-1.0, 1.0), (n, n_blocks))
        scales, scale_bits = _bf16_values(magnitudes)
        dequantized_f32 = (weights.astype(np.float32).reshape(n, k) - 128.0) * np.repeat(scales, block_size, axis=1)
        dequantized = torch.from_numpy(dequantized_f32).to(torch.bfloat16).to(torch.float64).numpy()
        session = _create_int8_session(target, n, k, block_size, weights, scale_bits, deterministic=deterministic)
        for m in rows:
            a, _ = _bf16_values(rng.standard_normal((m, k)))
            print(f"CASE {label} M={m}", flush=True)
            actual = session.run(None, {"A": a})[0]
            expected = a.astype(np.float64) @ dequantized.T
            tolerance = 2e-2 if _runs_int8_short_gemm(label, m, disabled) else 5e-2
            np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance, err_msg=f"{label} M={m}")
        del session
    print("DONE", flush=True)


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

    def _run_int8_subprocess(self, disabled=False):
        env = os.environ.copy()
        env["ORT_FPA_INTB_DEBUG"] = "1"
        env["ORT_INT8_TC_SHORT_GEMM"] = "0" if disabled else "1"
        package_root = str(Path(ort.__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
        arg = "--int8-worker-disabled" if disabled else "--int8-worker"
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), arg],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-6000:])
        if "SKIP" in result.stdout.splitlines():
            self.skipTest("requires a CUDA sm_80+ device")
        self.assertIn("DONE", result.stdout)
        receipts = {}
        case = None
        for line in result.stdout.splitlines():
            if line.startswith("CASE "):
                case = line[len("CASE ") :]
                receipts[case] = False
            elif case is not None and INT8_RECEIPT in line:
                receipts[case] = True
        skip_deterministic = "DETERMINISTIC UNSUPPORTED" in result.stdout.splitlines()
        expected = {
            f"{label} M={m}": _runs_int8_short_gemm(label, m, disabled=disabled)
            for label, _, _, _, rows, deterministic in INT8_CASES
            if not (deterministic and skip_deterministic)
            for m in rows
        }
        self.assertEqual(receipts, expected)

    def test_int8_short_gemm_dispatch_and_parity(self):
        self._run_int8_subprocess(disabled=False)

    def test_int8_short_gemm_disabled_fallback(self):
        self._run_int8_subprocess(disabled=True)


def _create_chain_session(target, width, layers, provider_options):
    """`layers` are the (bits, weights, scale bits) of square MatMulNBits nodes that follow each other directly."""
    nodes = [helper.make_node("Cast", ["A"], ["x0"], to=TensorProto.BFLOAT16)]
    initializers = []
    for i, (bits, weights, scale_bits) in enumerate(layers):
        nodes.append(
            helper.make_node(
                "MatMulNBits",
                [f"x{i}", f"B{i}", f"scales{i}"],
                [f"x{i + 1}"],
                domain="com.microsoft",
                N=width,
                K=width,
                bits=bits,
                block_size=BLOCK_SIZE,
            )
        )
        initializers += [
            helper.make_tensor(f"B{i}", TensorProto.UINT8, list(weights.shape), weights.tobytes(), raw=True),
            helper.make_tensor(
                f"scales{i}", TensorProto.BFLOAT16, list(scale_bits.shape), scale_bits.tobytes(), raw=True
            ),
        ]
    nodes.append(helper.make_node("Cast", [f"x{len(layers)}"], ["Y"], to=TensorProto.FLOAT))
    graph = helper.make_graph(
        nodes,
        "chain",
        [helper.make_tensor_value_info("A", TensorProto.FLOAT, ["M", width])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", width])],
        initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
    )
    model.ir_version = 10
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.add_session_config_entry("ep.cuda.fpa_intb_gemm", "1")
    so.add_session_config_entry("ep.cuda.fpa_intb_profile_m", "1")
    so.add_session_config_entry(SHORT_GEMM, "1")
    if isinstance(target, str):
        return ort.InferenceSession(model.SerializeToString(), so, providers=[(target, provider_options)])
    so.add_provider_for_devices([target], provider_options)
    return ort.InferenceSession(model.SerializeToString(), so)


def _plugin_device():
    return next((d for d in ort.get_ep_devices() if d.ep_name == CUDA_PLUGIN_EP_NAME), None)


def _copy_to_device(value, array):
    if _plugin_device() is None:
        value.update_inplace(array)
    else:
        ort.copy_tensors([ort.OrtValue.ortvalue_from_numpy(array)], [value], None)


def _device_value(array):
    device = _plugin_device()
    if device is None:
        return ort.OrtValue.ortvalue_from_numpy(array, "cuda", 0)
    memory_info = device.memory_info(ort.OrtDeviceMemoryType.DEFAULT)
    value = ort.OrtValue.ortvalue_from_shape_and_type(array.shape, array.dtype.type, memory_info=memory_info)
    _copy_to_device(value, array)
    return value


def _to_numpy(value, like):
    if _plugin_device() is None:
        return value.numpy()
    host = np.zeros_like(like)
    ort.copy_tensors([value], [ort.OrtValue.ortvalue_from_numpy(host)], None)
    return host


class TestMatMulNBitsOverlap(unittest.TestCase):
    def test_overlapping_projections_read_finished_activations(self):
        # Every projection lets its successor start early. Until the producer has finished, the successor may only read
        # its constant weights: activations read too soon would be those of the previous run.
        target = _cuda_target()
        if target is None or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
            self.skipTest("requires a CUDA sm_90+ device")
        width = 2048
        rng = np.random.default_rng(7)
        layers = []
        for bits, scale in ((8, 3e-4), (4, 5e-3), (4, 5e-3), (8, 3e-4), (8, 3e-4), (4, 5e-3)):
            weights = rng.integers(0, 256, (width, width // BLOCK_SIZE, BLOCK_SIZE * bits // 8), dtype=np.uint8)
            _, scale_bits = _bf16_values(rng.uniform(0.5 * scale, 1.5 * scale, (width, width // BLOCK_SIZE)))
            layers.append((bits, weights, scale_bits))
        # Alone, a projection follows a Cast, which does not let it start early.
        single = [_create_chain_session(target, width, [layer], {}) for layer in layers]
        for prefetch in ("0", "4"):
            for m in (1, 8):
                with unittest.mock.patch.dict(os.environ, {"ORT_MATMUL_NBITS_L2_PREFETCH": prefetch}):
                    chain = _create_chain_session(target, width, layers, {})
                    graph = _create_chain_session(target, width, layers, {"enable_cuda_graph": "1"})
                a = np.zeros((m, width), dtype=np.float32)
                device_a, device_y = _device_value(a), _device_value(a)
                binding = graph.io_binding()
                binding.bind_ortvalue_input("A", device_a)
                binding.bind_ortvalue_output("Y", device_y)
                for run in range(4):  # the first run captures the CUDA graph, the others replay it
                    with self.subTest(prefetch=prefetch, m=m, run=run):
                        a, _ = _bf16_values(rng.standard_normal((m, width)))
                        expected = a
                        for session in single:
                            expected = session.run(None, {"A": expected})[0]
                        self.assertGreater(np.abs(expected).max(), 0.1)
                        np.testing.assert_array_equal(chain.run(None, {"A": a})[0], expected)
                        _copy_to_device(device_a, a)
                        graph.run_with_iobinding(binding)
                        np.testing.assert_array_equal(_to_numpy(device_y, a), expected)


W8A8_OPTION = "ep.cuda.matmul_nbits_w8a8_prefill"
W8A8_ENV = "ORT_MATMUL_NBITS_W8A8_PREFILL"
W8A8_RECEIPT = "kernel=w8a8_int8_tc"
W8A8_MIN_M = 64

# (label, accuracy_level, session option or None, ORT_MATMUL_NBITS_W8A8_PREFILL or None, M, expects W8A8).
# The W8A8 path rounds activations to INT8, so it runs only at accuracy_level 4 or when opted in at accuracy_level 0;
# the session option takes precedence over the environment variable, and M below the threshold falls back.
W8A8_CASES = (
    ("default", 0, None, None, 128, False),
    ("option_off", 0, "0", None, 128, False),
    ("option_on", 0, "1", None, 128, True),
    ("option_on_below_min_m", 0, "1", None, W8A8_MIN_M - 1, False),
    ("accuracy_level4", 4, None, None, 128, True),
    ("accuracy_level4_option_off", 4, "0", None, 128, True),
    ("accuracy_level1_option_on", 1, "1", None, 128, False),
    ("env_on", 0, None, "1", 128, True),
    ("option_off_overrides_env_on", 0, "0", "1", 128, False),
    ("option_on_overrides_env_off", 0, "1", "0", 128, True),
)
# Without ORT_FPA_INTB_W8A8_MIN_M, SM 12.0 and SM 8.9 take W8A8 from 512 rows.
W8A8_DEFAULT_MIN_M = 512
W8A8_DEFAULT_MIN_M_CASES = (
    ("default_min_m_below", 4, None, None, W8A8_DEFAULT_MIN_M - 1, False),
    ("default_min_m", 4, None, None, W8A8_DEFAULT_MIN_M, True),
)


def _has_w8a8_device(default_min_m=False):
    if not torch.cuda.is_available():
        return False
    capability = torch.cuda.get_device_capability()
    # Other SM 12.x devices run W8A8 only with an explicit ORT_FPA_INTB_W8A8_MIN_M.
    if default_min_m:
        return capability in ((12, 0), (8, 9))
    return capability[0] == 12 or capability == (8, 9)


def _create_w8a8_session(
    target, n, k, weights, scale_bits, accuracy_level, option, bits=8, activation_type=TensorProto.BFLOAT16
):
    node = helper.make_node(
        "MatMulNBits",
        ["A_16", "B", "scales"],
        ["Y_16"],
        domain="com.microsoft",
        N=n,
        K=k,
        bits=bits,
        block_size=BLOCK_SIZE,
        accuracy_level=accuracy_level,
    )
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["A"], ["A_16"], to=activation_type),
            node,
            helper.make_node("Cast", ["Y_16"], ["Y"], to=TensorProto.FLOAT),
        ],
        "w8a8_prefill",
        [helper.make_tensor_value_info("A", TensorProto.FLOAT, ["M", k])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", n])],
        [
            helper.make_tensor("B", TensorProto.UINT8, list(weights.shape), weights.tobytes(), raw=True),
            helper.make_tensor("scales", activation_type, list(scale_bits.shape), scale_bits.tobytes(), raw=True),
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
    if option is not None:
        so.add_session_config_entry(W8A8_OPTION, option)
    if isinstance(target, str):
        return ort.InferenceSession(model.SerializeToString(), so, providers=[target])
    so.add_provider_for_devices([target], {})
    return ort.InferenceSession(model.SerializeToString(), so)


def _w8a8_worker(cases, default_min_m=False):
    target = _cuda_target()
    if target is None or not _has_w8a8_device(default_min_m):
        print("SKIP", flush=True)
        return
    rng = np.random.default_rng(20260707)
    n, k = 256, 512
    weights = rng.integers(0, 256, (n, k // BLOCK_SIZE, BLOCK_SIZE), dtype=np.uint8)
    magnitudes = rng.uniform(0.002, 0.02, (n, k // BLOCK_SIZE)) * rng.choice((-1.0, 1.0), (n, k // BLOCK_SIZE))
    scales, scale_bits = _bf16_values(magnitudes)
    dequantized = (weights.astype(np.float64).reshape(n, k) - 128.0) * np.repeat(scales, BLOCK_SIZE, axis=1)
    for label, accuracy_level, option, env_value, m, expects_w8a8 in cases:
        # The kernel reads the environment variable when the session creates it.
        if env_value is None:
            os.environ.pop(W8A8_ENV, None)
        else:
            os.environ[W8A8_ENV] = env_value
        session = _create_w8a8_session(target, n, k, weights, scale_bits, accuracy_level, option)
        a, _ = _bf16_values(rng.standard_normal((m, k)))
        print(f"CASE {label}", flush=True)
        actual = session.run(None, {"A": a})[0]
        expected = a.astype(np.float64) @ dequantized.T
        # Per-row INT8 activations add about 1% of the output range; the BF16 paths round the output only.
        tolerance = (3e-2 if expects_w8a8 else 1e-2) * np.abs(expected).max()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance, err_msg=label)
        del session
    os.environ.pop(W8A8_ENV, None)
    print("DONE", flush=True)

    try:
        _create_w8a8_session(target, n, k, weights, scale_bits, 0, "on")
    except Exception as e:
        print(f"REJECTED {e}", flush=True)


W8A8_FUSED_ENV = "ORT_FPA_INTB_W8A8_FUSED"
W8A8_FUSED_RECEIPT = f"{W8A8_RECEIPT} fused"
W8A8_NOT_FUSED_RECEIPT = "no fused kernel in this build"
# (N, K, rows). Partial tiles of 256 rows x 128 columns, tiles that two or many thread blocks share, and more rows than
# one launch takes for K = 4096.
W8A8_FUSED_SHAPES = (
    (128, 8192, (64, 256, 600)),
    (320, 512, (64, 700, 4099)),
    (2048, 4096, (512, 8200)),
    (12352, 2048, (1500,)),
)


def _w8a8_fused_worker():
    """The fused kernel of SM 12.x has the result bits of the cuBLAS route, for 8-bit and for 4-bit weights."""
    target = _cuda_target()
    if target is None or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        print("SKIP", flush=True)
        return
    rng = np.random.default_rng(20261223)

    def create(fused, *args, **kwargs):
        os.environ[W8A8_FUSED_ENV] = fused
        return _create_w8a8_session(target, *args, **kwargs)

    for n, k, all_rows in W8A8_FUSED_SHAPES:
        blocks = k // BLOCK_SIZE
        magnitudes = rng.uniform(0.002, 0.02, (n, blocks)) * rng.choice((-1.0, 1.0), (n, blocks))
        bytes8 = rng.integers(0, 256, (n, blocks, BLOCK_SIZE), dtype=np.uint8)
        nibbles = rng.integers(0, 16, (n, blocks, BLOCK_SIZE), dtype=np.uint8)
        bytes4 = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
        for activation_type in (TensorProto.BFLOAT16, TensorProto.FLOAT16):
            if activation_type == TensorProto.BFLOAT16:
                scale_bits = _bf16_values(magnitudes)[1]
            else:
                scale_bits = magnitudes.astype(np.float16)
            common = (n, k), (scale_bits, 0), {"activation_type": activation_type}
            for label, weights, reference_weights, bits, option in (
                ("int8", bytes8, bytes8, 8, "1"),
                ("int4", bytes4, nibbles + 120, 4, "2"),  # the reference has the same values as 8-bit weights
            ):
                shape, scale_args, kwargs = common
                print(f"CASE {label} {n}x{k} {activation_type}", flush=True)
                fused = create("1", *shape, weights, *scale_args, option, bits=bits, **kwargs)
                reference = create("0", *shape, reference_weights, *scale_args, "1", **kwargs)
                for m in all_rows:
                    a = _bf16_values(rng.standard_normal((m, k)))[0]
                    a[m // 2] = 0
                    np.testing.assert_array_equal(fused.run(None, {"A": a})[0], reference.run(None, {"A": a})[0])
    # 4-bit weights do not take the route without the option value "2".
    print("CASE int4 option 1", flush=True)
    session = create("1", *common[0], bytes4, *common[1], "1", bits=4, **common[2])
    session.run(None, {"A": a})
    print("DONE", flush=True)


def _w8a8_int4_worker():
    """On SM 8.9, 4-bit weights with the option value "2" give the bits of 8-bit weights with the same values."""
    target = _cuda_target()
    if target is None or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        print("SKIP", flush=True)
        return
    rng = np.random.default_rng(20261228)
    # Weights that fit into the registers of a block and weights that are read twice (K = 8192), and a chunked output.
    for n, k, all_rows in ((128, 8192, (64, 300)), (2048, 4096, (512,)), (12288, 2048, (512, 3000))):
        blocks = k // BLOCK_SIZE
        magnitudes = rng.uniform(0.002, 0.02, (n, blocks)) * rng.choice((-1.0, 1.0), (n, blocks))
        nibbles = rng.integers(0, 16, (n, blocks, BLOCK_SIZE), dtype=np.uint8)
        weights = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
        for activation_type in (TensorProto.BFLOAT16, TensorProto.FLOAT16):
            if activation_type == TensorProto.BFLOAT16:
                scale_bits = _bf16_values(magnitudes)[1]
            else:
                scale_bits = magnitudes.astype(np.float16)
            common = {"activation_type": activation_type}
            int4 = _create_w8a8_session(target, n, k, weights, scale_bits, 0, "2", bits=4, **common)
            int8 = _create_w8a8_session(target, n, k, nibbles + 120, scale_bits, 0, "1", **common)
            for m in all_rows:
                print(f"CASE {n}x{k} {activation_type} {m}", flush=True)
                a = _bf16_values(rng.standard_normal((m, k)))[0]
                a[m // 2] = 0
                np.testing.assert_array_equal(int4.run(None, {"A": a})[0], int8.run(None, {"A": a})[0])
    print("DONE", flush=True)


class TestMatMulNBitsW8A8Prefill(unittest.TestCase):
    def test_w8a8_int4_weights_match_int8_weights(self):
        env = os.environ.copy()
        env.update({"ORT_FPA_INTB_DEBUG": "1", "ORT_FPA_INTB_W8A8_MIN_M": str(W8A8_MIN_M)})
        env.pop(W8A8_ENV, None)
        package_root = str(Path(ort.__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--w8a8-int4-worker"],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-6000:])
        if "SKIP" in result.stdout.splitlines():
            self.skipTest("requires an SM 8.9 CUDA device")
        self.assertIn("DONE", result.stdout)
        for case in result.stdout.split("CASE ")[1:]:
            self.assertEqual(case.count(W8A8_RECEIPT), 2, case)

    def test_w8a8_fused_kernel_matches_cublas(self):
        env = os.environ.copy()
        env.update({"ORT_FPA_INTB_DEBUG": "1", "ORT_FPA_INTB_W8A8_MIN_M": str(W8A8_MIN_M)})
        env.pop(W8A8_ENV, None)
        package_root = str(Path(ort.__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--w8a8-fused-worker"],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-6000:])
        if "SKIP" in result.stdout.splitlines():
            self.skipTest("requires an SM 12.x CUDA device")
        self.assertIn("DONE", result.stdout)
        if W8A8_NOT_FUSED_RECEIPT in result.stdout:
            self.skipTest("the build has no fused W8A8 kernel for this device")
        cases = result.stdout.split("CASE ")[1:]
        self.assertEqual(len(cases), 4 * len(W8A8_FUSED_SHAPES) + 1)
        for case, (_, _, rows) in zip(cases[:-1], [s for s in W8A8_FUSED_SHAPES for _ in range(4)], strict=True):
            # One receipt of each route per row count.
            self.assertEqual(case.count(W8A8_FUSED_RECEIPT), len(rows), case)
            self.assertEqual(case.count(W8A8_RECEIPT), 2 * len(rows), case)
        self.assertNotIn(W8A8_RECEIPT, cases[-1])

    def _run_w8a8_subprocess(self, worker_arg, min_m, cases):
        # Run in a subprocess so the dispatch receipts (ORT_FPA_INTB_DEBUG) written to stdout can be inspected.
        env = os.environ.copy()
        env["ORT_FPA_INTB_DEBUG"] = "1"
        if min_m is None:
            env.pop("ORT_FPA_INTB_W8A8_MIN_M", None)
        else:
            env["ORT_FPA_INTB_W8A8_MIN_M"] = str(min_m)
        env.pop(W8A8_ENV, None)
        package_root = str(Path(ort.__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), worker_arg],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-6000:])
        if "SKIP" in result.stdout.splitlines():
            self.skipTest("requires a CUDA device that runs W8A8 prefill for this configuration")
        self.assertIn("DONE", result.stdout)
        self.assertIn("Invalid MatMulNBits W8A8 prefill option 'on'", result.stdout)

        receipts = {}
        case = None
        for line in result.stdout.splitlines():
            if line.startswith("CASE "):
                case = line[len("CASE ") :]
                receipts[case] = False
            elif case is not None and W8A8_RECEIPT in line:
                receipts[case] = True
        self.assertEqual(receipts, {label: expects for label, *_, expects in cases})

    def test_w8a8_prefill_option(self):
        self._run_w8a8_subprocess("--w8a8-worker", W8A8_MIN_M, W8A8_CASES)

    def test_w8a8_prefill_default_min_m(self):
        self._run_w8a8_subprocess("--w8a8-worker-default-min-m", None, W8A8_DEFAULT_MIN_M_CASES)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        _worker()
    elif sys.argv[1:] == ["--int8-worker"]:
        _int8_worker(disabled=False)
    elif sys.argv[1:] == ["--int8-worker-disabled"]:
        _int8_worker(disabled=True)
    elif sys.argv[1:] == ["--w8a8-worker"]:
        _w8a8_worker(W8A8_CASES)
    elif sys.argv[1:] == ["--w8a8-worker-default-min-m"]:
        _w8a8_worker(W8A8_DEFAULT_MIN_M_CASES, default_min_m=True)
    elif sys.argv[1:] == ["--w8a8-fused-worker"]:
        _w8a8_fused_worker()
    elif sys.argv[1:] == ["--w8a8-int4-worker"]:
        _w8a8_int4_worker()
    else:
        unittest.main()
