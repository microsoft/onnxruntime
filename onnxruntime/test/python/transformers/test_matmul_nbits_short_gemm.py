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
import re
import subprocess
import sys
import tempfile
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


def _create_chain_session(target, width, layers, provider_options, deterministic=False, results_prefix=None):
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
    so.use_deterministic_compute = deterministic
    if results_prefix is not None:
        so.add_session_config_entry("ep.cuda.gemm_tactic_cache_tuning_results_prefix", results_prefix)
    if isinstance(target, str):
        return ort.InferenceSession(model.SerializeToString(), so, providers=[(target, provider_options)])
    so.add_provider_for_devices([target], provider_options)
    return ort.InferenceSession(model.SerializeToString(), so)


# INT8 projections of this width and these row counts do not use a tuned tactic if they overlap the previous kernel.
OVERLAP_WIDTH = 2048
OVERLAP_ROWS = (1, 8)
# K steps. The kernels limit the last value to the 32 steps of the projections.
OVERLAP_PREFETCH = ("0", "4", "1000000000")
INT8_OVERLAP_RECEIPT = "kernel=int8 tc GEMV"


def _overlap_layers(rng, bits_of_layers):
    layers = []
    for bits in bits_of_layers:
        scale = 3e-4 if bits == 8 else 5e-3
        weights = rng.integers(
            0, 256, (OVERLAP_WIDTH, OVERLAP_WIDTH // BLOCK_SIZE, BLOCK_SIZE * bits // 8), dtype=np.uint8
        )
        _, scale_bits = _bf16_values(
            rng.uniform(0.5 * scale, 1.5 * scale, (OVERLAP_WIDTH, OVERLAP_WIDTH // BLOCK_SIZE))
        )
        layers.append((bits, weights, scale_bits))
    return layers


def _overlap_worker():
    """Compares chains of projections with and without the overlap, and prints which launches a case is about.

    Every projection lets its successor start early. Until the producer has finished, the successor may only read its
    constant weights: activations read too soon would be those of the previous run. Deterministic compute picks the GEMV
    of each projection without the tactic profiler, so that the launch mode is the only difference between the chains.
    """
    target = _cuda_target()
    if target is None or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        print("SKIP", flush=True)
        return
    if not isinstance(target, str):
        print("DETERMINISTIC UNSUPPORTED", flush=True)
        return
    rng = np.random.default_rng(7)

    def create(layers, overlap, prefetch="0", graph=False, deterministic=True):
        env = {"ORT_MATMUL_NBITS_PDL": overlap, "ORT_MATMUL_NBITS_L2_PREFETCH": prefetch}
        provider_options = {"enable_cuda_graph": "1"} if graph else {}
        with unittest.mock.patch.dict(os.environ, env):
            return _create_chain_session(target, OVERLAP_WIDTH, layers, provider_options, deterministic)

    layers = _overlap_layers(rng, (8, 4, 4, 8, 8, 4))
    int8_layers = [layer for layer in layers if layer[0] == 8]
    plain = create(layers, "0")
    plain_int8 = create(int8_layers, "0")
    default_int8 = create(int8_layers, "1", deterministic=False)
    chains = {prefetch: create(layers, "1", prefetch) for prefetch in OVERLAP_PREFETCH}
    for m in OVERLAP_ROWS:
        graphs = {}
        for prefetch in OVERLAP_PREFETCH:
            graph = create(layers, "1", prefetch, graph=True)
            zeros = np.zeros((m, OVERLAP_WIDTH), dtype=np.float32)
            device_a, device_y = (ort.OrtValue.ortvalue_from_numpy(zeros, "cuda", 0) for _ in range(2))
            binding = graph.io_binding()
            binding.bind_ortvalue_input("A", device_a)
            binding.bind_ortvalue_output("Y", device_y)
            graphs[prefetch] = (graph, binding, device_a, device_y)
        # The first run of a session with CUDA graphs captures the graph. The later ones replay it with new activations.
        for run in range(6):
            a, _ = _bf16_values(rng.standard_normal((m, OVERLAP_WIDTH)))
            print(f"CASE plain M={m} run={run}", flush=True)
            expected = plain.run(None, {"A": a})[0]
            assert np.abs(expected).max() > 0.1
            for prefetch in OVERLAP_PREFETCH:
                print(f"CASE overlap prefetch={prefetch} M={m} run={run}", flush=True)
                actual = chains[prefetch].run(None, {"A": a})[0]
                np.testing.assert_array_equal(actual, expected, f"prefetch={prefetch} M={m} run={run}")
                graph, binding, device_a, device_y = graphs[prefetch]
                device_a.update_inplace(a)
                print(f"CASE graph prefetch={prefetch} M={m} run={run}", flush=True)
                graph.run_with_iobinding(binding)
                np.testing.assert_array_equal(
                    device_y.numpy(), expected, f"CUDA graph, prefetch={prefetch} M={m} run={run}"
                )
            print(f"CASE int8 plain M={m} run={run}", flush=True)
            expected = plain_int8.run(None, {"A": a})[0]
            print(f"CASE int8 default M={m} run={run}", flush=True)
            np.testing.assert_array_equal(default_int8.run(None, {"A": a})[0], expected, f"INT8 M={m} run={run}")
    print("DONE", flush=True)


def _int8_tactic_worker(results_prefix):
    """Runs an INT8 projection with default options, and saves the tactics that its session timed."""
    target = _cuda_target()
    if target is None or not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        print("SKIP", flush=True)
        return
    rng = np.random.default_rng(8)
    session = _create_chain_session(
        target, OVERLAP_WIDTH, _overlap_layers(rng, (8,)), {}, results_prefix=results_prefix
    )
    for m in OVERLAP_ROWS:
        print(f"CASE M={m}", flush=True)
        session.run(None, {"A": np.ones((m, OVERLAP_WIDTH), dtype=np.float32)})
    del session
    print("DONE", flush=True)


class TestMatMulNBitsOverlap(unittest.TestCase):
    def _receipts(self, args, **env_changes):
        """The debug lines (ORT_FPA_INTB_DEBUG) that each case of a worker printed."""
        env = os.environ.copy()
        env["ORT_FPA_INTB_DEBUG"] = "1"
        for name in ("ORT_DENSE_PDL", "ORT_MATMUL_NBITS_PDL", "ORT_MATMUL_NBITS_L2_PREFETCH"):
            env.pop(name, None)
        env.update(env_changes)
        package_root = str(Path(ort.__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), *args],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-6000:])
        lines = result.stdout.splitlines()
        if "SKIP" in lines:
            self.skipTest("the CUDA device has no tensor-core GEMV that can overlap the previous kernel")
        if "DETERMINISTIC UNSUPPORTED" in lines:
            self.skipTest("the plugin EP does not pass deterministic compute to kernels")
        self.assertIn("DONE", lines)
        receipts = {}
        case = None
        for line in lines:
            if line.startswith("CASE "):
                case = line[len("CASE ") :]
                receipts[case] = []
            elif case is not None and "[fpA_intB_debug]" in line:
                receipts[case].append(line)
        return receipts

    @staticmethod
    def _overlaps(lines):
        """How each GEMV launch was made: 1 if it may overlap the previous kernel."""
        return [int(match[1]) for line in lines if (match := re.search(r"GEMV launch: .* overlap=(\d)", line))]

    def test_overlapping_projections_read_finished_activations(self):
        for case, lines in self._receipts(["--overlap-worker"]).items():
            with self.subTest(case=case):
                overlaps = self._overlaps(lines)
                if case.startswith("graph ") and not case.endswith("run=0"):
                    self.assertEqual(overlaps, [])  # replays the captured launches
                    continue
                plain = case.startswith(("plain ", "int8 plain "))
                self.assertEqual(set(overlaps), {0 if plain else 1})
                if not case.startswith("graph "):  # that session launches the chain several times in its first run
                    self.assertEqual(len(overlaps), 3 if case.startswith("int8 ") else 6)
                # The INT8 GEMV reports its prefetch distance, which is limited to the K steps.
                distances = {match[1] for line in lines if (match := re.search(r"prefetch_steps=(\d+)", line))}
                if "prefetch=" in case:
                    self.assertEqual(distances, {{"0": "0", "4": "4"}.get(case.split("=")[1].split()[0], "32")})
                untuned = sum(INT8_OVERLAP_RECEIPT in line for line in lines)
                self.assertEqual(untuned, 3 if case.startswith("int8 default ") else 0)

    def test_projections_that_cannot_overlap_use_tuned_tactics(self):
        # ORT_MATMUL_NBITS_PDL allows the overlap in both runs, but ORT_DENSE_PDL=0 turns it off for the whole process.
        overlap = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9
        for dense_pdl, expected in (("0", 0), ("1", int(overlap))):
            with self.subTest(dense_pdl=dense_pdl), tempfile.TemporaryDirectory() as directory:
                prefix = os.path.join(directory, "selected")
                receipts = self._receipts(["--int8-tactic-worker", prefix], ORT_DENSE_PDL=dense_pdl)
                self.assertEqual(len(receipts), len(OVERLAP_ROWS))
                for lines in receipts.values():
                    self.assertEqual(sum("tactic=" in line for line in lines), 1 - expected)
                    self.assertEqual(sum(INT8_OVERLAP_RECEIPT in line for line in lines), expected)
                    self.assertNotIn(1 - expected, self._overlaps(lines))
                # The tactics are saved for the launch mode that they were timed in.
                with open(prefix + ".matmulnbits_fpa_intb.tsv", encoding="utf-8") as file:
                    rows = [line.rstrip("\n").split("\t") for line in file if not line.startswith("#")]
                column = rows[0].index("overlapped_gemv")
                self.assertEqual({row[column] for row in rows[1:]}, {str(expected)})


W8A8_OPTION = "ep.cuda.matmul_nbits_w8a8_prefill"
W8A8_ENV = "ORT_MATMUL_NBITS_W8A8_PREFILL"
W8A8_MIN_M_ENV = "ORT_FPA_INTB_W8A8_MIN_M"  # turns the route on for every device
W8A8_RECEIPT = "kernel=w8a8_int8_tc"
W8A8_MIN_M = 64

# (label, accuracy_level, session option or None, ORT_MATMUL_NBITS_W8A8_PREFILL or None, M, expects W8A8).
# The W8A8 path rounds activations to INT8, so it runs only at accuracy_level 4 or when opted in at accuracy_level 0;
# the session option takes precedence over the environment variable, and M below the threshold falls back.
W8A8_CASES = (
    ("default", 0, None, None, 128, False),
    ("option_off", 0, "0", None, 128, False),
    ("option_on", 0, "1", None, 128, True),
    ("option_on_at_min_m", 0, "1", None, W8A8_MIN_M, True),
    ("option_on_below_min_m", 0, "1", None, W8A8_MIN_M - 1, False),
    ("accuracy_level4", 4, None, None, 128, True),
    ("accuracy_level4_option_off", 4, "0", None, 128, True),
    ("accuracy_level1_option_on", 1, "1", None, 128, False),
    ("env_on", 0, None, "1", 128, True),
    ("option_off_overrides_env_on", 0, "0", "1", 128, False),
    ("option_on_overrides_env_off", 0, "1", "0", 128, True),
)
# Without ORT_FPA_INTB_W8A8_MIN_M, SM 12.0 and SM 8.9 take W8A8 from 512 rows and the other devices never do.
W8A8_DEFAULT_MIN_M = 512
W8A8_DEFAULT_MIN_M_CASES = (
    ("default_min_m_below", 4, None, None, W8A8_DEFAULT_MIN_M - 1, False),
    ("default_min_m", 4, None, None, W8A8_DEFAULT_MIN_M, True),
)


W8A8_NO_DEFAULT_MIN_M = "NO DEFAULT MIN M"


def _has_w8a8_device():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)


def _create_w8a8_session(
    target,
    n,
    k,
    weights,
    scale_bits,
    accuracy_level,
    option,
    bits=8,
    activation_type=TensorProto.BFLOAT16,
    casts=True,
    activation="",
):
    """A session with FP32 input and output around the node, or without casts to bind the tensors of the node."""
    a_name, y_name, io_type = ("A_16", "Y_16", TensorProto.FLOAT) if casts else ("A", "Y", activation_type)
    node_attrs = {
        "N": n,
        "K": k,
        "bits": bits,
        "block_size": BLOCK_SIZE,
        "accuracy_level": accuracy_level,
    }
    if activation:
        node_attrs["activation"] = activation
    node = helper.make_node(
        "MatMulNBits",
        [a_name, "B", "scales"],
        [y_name],
        domain="com.microsoft",
        **node_attrs,
    )
    nodes = [node]
    if casts:
        nodes.insert(0, helper.make_node("Cast", ["A"], [a_name], to=activation_type))
        nodes.append(helper.make_node("Cast", [y_name], ["Y"], to=TensorProto.FLOAT))
    out_n = n // 2 if activation == "swiglu" else n
    graph = helper.make_graph(
        nodes,
        "w8a8_prefill",
        [helper.make_tensor_value_info("A", io_type, ["M", k])],
        [helper.make_tensor_value_info("Y", io_type, ["M", out_n])],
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
    if target is None or not _has_w8a8_device():
        print("SKIP", flush=True)
        return
    route_off = default_min_m and torch.cuda.get_device_capability() not in ((12, 0), (8, 9))
    if route_off:
        print(W8A8_NO_DEFAULT_MIN_M, flush=True)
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
        tolerance = (3e-2 if expects_w8a8 and not route_off else 1e-2) * np.abs(expected).max()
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
W8A8_SM12_DEVICE = "SM 12.x"
W8A8_SM89_DEVICE = "SM 8.9"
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

    # BF16 rows and columns with maxima from subnormal to nearly infinite, next to zero, infinite and NaN ones.
    n, k, m = 320, 512, 700
    blocks = k // BLOCK_SIZE
    nibbles = rng.integers(0, 16, (n, blocks, BLOCK_SIZE), dtype=np.uint8)
    bytes4 = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
    scales = np.ldexp(rng.uniform(0.5, 1.0, (n, blocks)), rng.integers(-130, 123, (n, 1)))
    scales[0], scales[1, 1], scales[2, 2] = 0, np.inf, np.nan
    scales, scale_bits = _bf16_values(scales)
    a = _bf16_values(np.ldexp(rng.standard_normal((m, k)), rng.integers(-133, 124, (m, 1))))[0]
    a[0], a[1, 1], a[2, 2] = 0, -np.inf, np.nan
    for label, weights, bits, option in (("int8", nibbles + 120, 8, "1"), ("int4", bytes4, 4, "2")):
        print(f"CASE wide {label}", flush=True)
        reference = create("0", n, k, nibbles + 120, scale_bits, 0, "1").run(None, {"A": a})[0]
        fused = create("1", n, k, weights, scale_bits, 0, option, bits=bits).run(None, {"A": a})[0]
        np.testing.assert_array_equal(fused, reference)
    # An output whose terms cannot add up to more than FP32 holds is finite.
    with np.errstate(invalid="ignore"):
        dequantized = (nibbles.astype(np.float64).reshape(n, k) - 8) * np.repeat(scales, BLOCK_SIZE, axis=1)
        largest = np.abs(a.astype(np.float64)) @ np.abs(dequantized).T
        assert np.isfinite(reference[largest < 2.0**126]).all()

    # 4-bit weights do not take the route without the option value "2".
    print("CASE int4 option 1", flush=True)
    create("1", n, k, bytes4, scale_bits, 0, "1", bits=4).run(None, {"A": a})
    print("DONE", flush=True)


# (byte offset of A, byte offset of Y) in 512-byte aligned buffers. The fused kernel needs 32-byte alignment of both,
# the cuBLAS INT8 GEMM and its kernels 16 bytes for A and 8 for Y.
W8A8_OFFSETS = ((0, 0), (32, 32), (16, 0), (0, 16), (16, 8), (8, 0), (0, 2), (2, 2))


def _w8a8_offset_kernel(bits, a_offset, y_offset, has_fused, is_sm89=False):
    if has_fused and a_offset % 32 == 0 and y_offset % 32 == 0:
        return "fused"
    # 4-bit weights take the cuBLAS route on SM 8.9 and the fused kernel only on SM 12.x.
    if (bits == 8 or (bits == 4 and is_sm89)) and a_offset % 16 == 0 and y_offset % 8 == 0:
        return "cublas"
    return "other"


def _w8a8_offset_worker():
    """Tensors that are not aligned enough for the fused kernel keep the cuBLAS INT8 GEMM, with the same result."""
    target = _cuda_target()
    if target is None or not _has_w8a8_device():
        print("SKIP", flush=True)
        return
    cap = torch.cuda.get_device_capability()
    if cap[0] == 12:
        print(W8A8_SM12_DEVICE, flush=True)
    is_sm89 = cap == (8, 9)
    if is_sm89:
        print(W8A8_SM89_DEVICE, flush=True)
    rng = np.random.default_rng(20261230)
    n, k, m = 320, 512, 300
    blocks = k // BLOCK_SIZE
    scales, scale_bits = _bf16_values(rng.uniform(0.002, 0.02, (n, blocks)) * rng.choice((-1.0, 1.0), (n, blocks)))
    a = torch.from_numpy(_bf16_values(rng.standard_normal((m, k)))[0]).to("cuda", torch.bfloat16)

    def view(offset, columns):
        buffer = torch.zeros(m * columns + 256, dtype=torch.bfloat16, device="cuda")
        assert buffer.data_ptr() % 512 == 0
        return buffer[offset // 2 : offset // 2 + m * columns].view(m, columns)

    for bits, option in ((8, "1"), (4, "2")):
        codes = rng.integers(0, 1 << bits, (n, blocks, BLOCK_SIZE), dtype=np.uint8)
        weights = codes if bits == 8 else codes[..., ::2] | (codes[..., 1::2] << 4)
        dequantized = (codes.astype(np.float64).reshape(n, k) - (1 << (bits - 1))) * np.repeat(
            scales, BLOCK_SIZE, axis=1
        )
        expected = a.double().cpu().numpy() @ dequantized.T
        session = _create_w8a8_session(target, n, k, weights, scale_bits, 0, option, bits=bits, casts=False)
        w8a8 = None
        for a_offset, y_offset in W8A8_OFFSETS:
            a_view, y_view = view(a_offset, k), view(y_offset, n)
            a_view.copy_(a)
            torch.cuda.synchronize()
            binding = session.io_binding()
            binding.bind_input("A", "cuda", 0, TensorProto.BFLOAT16, a_view.shape, a_view.data_ptr())
            binding.bind_output("Y", "cuda", 0, TensorProto.BFLOAT16, y_view.shape, y_view.data_ptr())
            print(f"CASE {bits} {a_offset} {y_offset}", flush=True)
            binding.synchronize_inputs()
            session.run_with_iobinding(binding)
            binding.synchronize_outputs()
            y = y_view.float().cpu().numpy()
            if _w8a8_offset_kernel(bits, a_offset, y_offset, has_fused=False, is_sm89=is_sm89) == "cublas":
                w8a8 = y if w8a8 is None else w8a8
                np.testing.assert_array_equal(y, w8a8)
            np.testing.assert_allclose(y, expected, rtol=0, atol=3e-2 * np.abs(expected).max())
        del session
    print("DONE", flush=True)


def _w8a8_int4_worker():
    """On SM 8.9, 4-bit weights with option "2" match 8-bit weights bit-for-bit, and SwiGLU stays off W8A8."""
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
                print(f"CASE match {n}x{k} {activation_type} {m}", flush=True)
                a = _bf16_values(rng.standard_normal((m, k)))[0]
                a[m // 2] = 0
                np.testing.assert_array_equal(int4.run(None, {"A": a})[0], int8.run(None, {"A": a})[0])

    # Non-finite rows/scales also match 8-bit weights bit-for-bit (ProjectNonFinite<T, 4> vs <T, 8>).
    n, k, m = 256, 512, 128
    blocks = k // BLOCK_SIZE
    nibbles = rng.integers(0, 16, (n, blocks, BLOCK_SIZE), dtype=np.uint8)
    weights = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
    scales = rng.uniform(0.002, 0.02, (n, blocks)) * rng.choice((-1.0, 1.0), (n, blocks))
    scales[0], scales[1, 1], scales[2, 2] = 0, np.inf, np.nan
    scales, scale_bits = _bf16_values(scales)
    a = _bf16_values(rng.standard_normal((m, k)))[0]
    a[0], a[1, 1], a[2, 2] = 0, -np.inf, np.nan
    int4 = _create_w8a8_session(target, n, k, weights, scale_bits, 0, "2", bits=4)
    int8 = _create_w8a8_session(target, n, k, nibbles + 120, scale_bits, 0, "1", bits=8)
    print("CASE match nonfinite", flush=True)
    np.testing.assert_array_equal(int4.run(None, {"A": a})[0], int8.run(None, {"A": a})[0])

    # activation="swiglu" writes N / 2 columns, so it must not take the W8A8 route on SM 8.9 even with option "2".
    scales_fin = rng.uniform(0.002, 0.02, (n, blocks)) * rng.choice((-1.0, 1.0), (n, blocks))
    scales_fin, scale_bits_fin = _bf16_values(scales_fin)
    a_fin = _bf16_values(rng.standard_normal((m, k)))[0]
    dequantized = (nibbles.astype(np.float64).reshape(n, k) - 8.0) * np.repeat(scales_fin, BLOCK_SIZE, axis=1)
    proj = a_fin.astype(np.float64) @ dequantized.T
    proj_blocks = proj.reshape(m, n // 8, 2, 4)
    gate, up = proj_blocks[:, :, 0, :], proj_blocks[:, :, 1, :]
    expected_swiglu = (gate / (1.0 + np.exp(-gate)) * up).reshape(m, n // 2)
    swiglu = _create_w8a8_session(target, n, k, weights, scale_bits_fin, 0, "2", bits=4, activation="swiglu")
    print("CASE swiglu", flush=True)
    actual_swiglu = swiglu.run(None, {"A": a_fin})[0]
    np.testing.assert_allclose(actual_swiglu, expected_swiglu, rtol=0, atol=2e-2 * np.abs(expected_swiglu).max())
    print("DONE", flush=True)


def _sm89_int4_tc_gemv_worker():
    """On SM 8.9, the default-tuned INT4 GEMV matches the FP64 reference for short row counts."""
    target = _cuda_target()
    if target is None or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        print("SKIP", flush=True)
        return
    rng = np.random.default_rng(20261229)
    n, k = 512, 512
    blocks = k // BLOCK_SIZE
    nibbles = rng.integers(0, 16, (n, blocks, BLOCK_SIZE), dtype=np.uint8)
    weights = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
    magnitudes = rng.uniform(0.002, 0.02, (n, blocks)) * rng.choice((-1.0, 1.0), (n, blocks))
    for activation_type in (TensorProto.BFLOAT16, TensorProto.FLOAT16):
        if activation_type == TensorProto.BFLOAT16:
            scales, scale_bits = _bf16_values(magnitudes)
        else:
            scale_bits = magnitudes.astype(np.float16)
            scales = scale_bits.astype(np.float32)
        dequantized = (nibbles.astype(np.float64).reshape(n, k) - 8.0) * np.repeat(scales, BLOCK_SIZE, axis=1)
        session = _create_w8a8_session(
            target, n, k, weights, scale_bits, 0, "0", bits=4, activation_type=activation_type
        )
        for m in (1, 2, 4, 8, 9):
            a = _bf16_values(rng.standard_normal((m, k)))[0]
            print(f"CASE {activation_type} {m}", flush=True)
            actual = session.run(None, {"A": a})[0]
            expected = a.astype(np.float64) @ dequantized.T
            np.testing.assert_allclose(actual, expected, rtol=2e-2, atol=2e-2, err_msg=f"{activation_type} M={m}")
    print("DONE", flush=True)


def _w8a8_int4_default_min_m_worker():
    """On SM 8.9, the default INT4 W8A8 route starts at 1,024 rows."""
    target = _cuda_target()
    if target is None or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        print("SKIP", flush=True)
        return

    rng = np.random.default_rng(20270101)
    n, k = 64, 64
    nibbles = rng.integers(0, 16, (n, k // BLOCK_SIZE, BLOCK_SIZE), dtype=np.uint8)
    weights = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
    magnitudes = rng.uniform(0.002, 0.02, (n, k // BLOCK_SIZE))
    scales, scale_bits = _bf16_values(magnitudes)
    dequantized = (nibbles.astype(np.float64).reshape(n, k) - 8.0) * np.repeat(scales, BLOCK_SIZE, axis=1)
    session = _create_w8a8_session(target, n, k, weights, scale_bits, 0, "2", bits=4)
    for m in (1023, 1024):
        a = _bf16_values(rng.standard_normal((m, k)))[0]
        print(f"CASE default_min_m M={m}", flush=True)
        actual = session.run(None, {"A": a})[0]
        expected = a.astype(np.float64) @ dequantized.T
        np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-2 * np.abs(expected).max(), err_msg=f"M={m}")
    print("DONE", flush=True)


class TestMatMulNBitsW8A8Prefill(unittest.TestCase):
    def _run_worker(self, arg, min_m):
        # Run in a subprocess so the dispatch receipts (ORT_FPA_INTB_DEBUG) written to stdout can be inspected.
        env = os.environ.copy()
        for name in (W8A8_ENV, W8A8_FUSED_ENV, W8A8_MIN_M_ENV):
            env.pop(name, None)
        env["ORT_FPA_INTB_DEBUG"] = "1"
        if min_m is not None:
            env[W8A8_MIN_M_ENV] = str(min_m)
        package_root = str(Path(ort.__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
        return subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), arg], capture_output=True, text=True, check=False, env=env
        )

    def test_w8a8_int4_weights_match_int8_weights(self):
        result = self._run_worker("--w8a8-int4-worker", W8A8_MIN_M)
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-6000:])
        if "SKIP" in result.stdout.splitlines():
            self.skipTest("requires an SM 8.9 CUDA device")
        self.assertIn("DONE", result.stdout)
        for case in result.stdout.split("CASE ")[1:]:
            if case.startswith("swiglu"):
                self.assertEqual(case.count(W8A8_RECEIPT), 0, case)
            else:
                self.assertEqual(case.count(W8A8_RECEIPT), 2, case)

    def test_w8a8_int4_default_min_m(self):
        result = self._run_worker("--w8a8-int4-default-min-m-worker", None)
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-6000:])
        if "SKIP" in result.stdout.splitlines():
            self.skipTest("requires an SM 8.9 CUDA device")
        self.assertIn("DONE", result.stdout)
        cases = {case.splitlines()[0]: case for case in result.stdout.split("CASE ")[1:]}
        self.assertNotIn(W8A8_RECEIPT, cases["default_min_m M=1023"])
        self.assertIn(W8A8_RECEIPT, cases["default_min_m M=1024"])

    def test_sm89_int4_tc_gemv_default_tuning_parity(self):
        result = self._run_worker("--sm89-int4-tc-gemv-worker", None)
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-6000:])
        if "SKIP" in result.stdout.splitlines():
            self.skipTest("requires an SM 8.9 CUDA device")
        self.assertIn("DONE", result.stdout)

    def test_w8a8_offset_bindings(self):
        result = self._run_worker("--w8a8-offset-worker", W8A8_MIN_M)
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-6000:])
        if "SKIP" in result.stdout.splitlines():
            self.skipTest("requires a CUDA sm_80+ device")
        self.assertIn("DONE", result.stdout)
        has_fused = W8A8_SM12_DEVICE in result.stdout and W8A8_NOT_FUSED_RECEIPT not in result.stdout
        is_sm89 = W8A8_SM89_DEVICE in result.stdout
        kernels = {}
        for case in result.stdout.split("CASE ")[1:]:
            bits, a_offset, y_offset = (int(v) for v in case.splitlines()[0].split())
            kernels[bits, a_offset, y_offset] = (
                "fused" if W8A8_FUSED_RECEIPT in case else "cublas" if W8A8_RECEIPT in case else "other"
            )
        expected = {
            (b, *o): _w8a8_offset_kernel(b, *o, has_fused, is_sm89=is_sm89) for b in (8, 4) for o in W8A8_OFFSETS
        }
        self.assertEqual(kernels, expected)

    def test_w8a8_fused_kernel_matches_cublas(self):
        result = self._run_worker("--w8a8-fused-worker", W8A8_MIN_M)
        # Without the fused kernel, 4-bit weights keep CUTLASS and differ from the cuBLAS reference, so the worker fails
        # after the first 8-bit case has printed this.
        if W8A8_NOT_FUSED_RECEIPT in result.stdout:
            self.skipTest("the build has no fused W8A8 kernel for this device")
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-6000:])
        if "SKIP" in result.stdout.splitlines():
            self.skipTest("requires an SM 12.x CUDA device")
        self.assertIn("DONE", result.stdout)
        cases = result.stdout.split("CASE ")[1:]
        row_counts = [len(rows) for _, _, rows in W8A8_FUSED_SHAPES for _ in range(4)] + [1, 1]
        for case, runs in zip(cases[:-1], row_counts, strict=True):
            # One receipt of each route per row count.
            self.assertEqual(case.count(W8A8_FUSED_RECEIPT), runs, case)
            self.assertEqual(case.count(W8A8_RECEIPT), 2 * runs, case)
        self.assertNotIn(W8A8_RECEIPT, cases[-1])

    def _run_w8a8_cases(self, worker_arg, min_m, cases):
        result = self._run_worker(worker_arg, min_m)
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-6000:])
        if "SKIP" in result.stdout.splitlines():
            self.skipTest("requires a CUDA sm_80+ device")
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
        route_off = W8A8_NO_DEFAULT_MIN_M in result.stdout.splitlines()
        self.assertEqual(receipts, {label: expects and not route_off for label, *_, expects in cases})

    def test_w8a8_prefill_option(self):
        self._run_w8a8_cases("--w8a8-worker", W8A8_MIN_M, W8A8_CASES)

    def test_w8a8_prefill_default_min_m(self):
        self._run_w8a8_cases("--w8a8-worker-default-min-m", None, W8A8_DEFAULT_MIN_M_CASES)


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
    elif sys.argv[1:] == ["--overlap-worker"]:
        _overlap_worker()
    elif sys.argv[1:2] == ["--int8-tactic-worker"]:
        _int8_tactic_worker(sys.argv[2])
    elif sys.argv[1:] == ["--w8a8-fused-worker"]:
        _w8a8_fused_worker()
    elif sys.argv[1:] == ["--w8a8-offset-worker"]:
        _w8a8_offset_worker()
    elif sys.argv[1:] == ["--w8a8-int4-worker"]:
        _w8a8_int4_worker()
    elif sys.argv[1:] == ["--w8a8-int4-default-min-m-worker"]:
        _w8a8_int4_default_min_m_worker()
    elif sys.argv[1:] == ["--sm89-int4-tc-gemv-worker"]:
        _sm89_int4_tc_gemv_worker()
    else:
        unittest.main()
