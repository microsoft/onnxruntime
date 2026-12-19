# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Test native EXL3 Trellis weights in GatherPacked, MatMulPacked, MatMulPackedGroup, and MoEPacked."""

import base64
import functools
import itertools
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

import numpy as np
import onnx
import onnx.numpy_helper

import onnxruntime as ort

TensorProto = onnx.TensorProto
helper = onnx.helper
mock = unittest.mock

TRELLIS_MULT = 0x83DCD12D


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return (((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16) & 0xFFFF).astype(np.uint16)


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


def _fwht_blocks(x: np.ndarray, block: int) -> np.ndarray:
    """Normalized block Sylvester Hadamard along the last axis."""
    orig_shape = x.shape
    y = x.astype(np.float32, copy=True).reshape(-1, block)
    h = 1
    while h < block:
        y = y.reshape(-1, block // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, block)
        h *= 2
    y *= np.float32(block**-0.5)
    return y.reshape(orig_shape)


@functools.cache
def _ensure_cuda_plugin():
    registered = any(device.ep_name == "CUDAExecutionProvider" for device in ort.get_ep_devices())
    if os.environ.get("ORT_CUDA_PLUGIN_PATH") and not registered:
        ort.register_execution_provider_library("CUDAExecutionProvider", os.environ["ORT_CUDA_PLUGIN_PATH"])


def _create_session(model, provider: str, allow_unrounded_gemv=None):
    if provider == "CUDAExecutionProvider":
        _ensure_cuda_plugin()
    so = ort.SessionOptions()
    if allow_unrounded_gemv is not None:
        so.add_session_config_entry("ep.cuda.matmul_packed_allow_unrounded_gemv", allow_unrounded_gemv)
    return ort.InferenceSession(model.SerializeToString(), sess_options=so, providers=[provider])


_SUBPROCESS_TEST_RUNNER = """
import os
import runpy
import sys
if sys.platform == "win32":
    try:
        import torch  # Load PyTorch's bundled CUDA DLLs before importing the test module on Windows.
    except ImportError:
        pass
test_file = sys.argv.pop(1)
sys.path.insert(0, os.path.dirname(test_file))
runpy.run_path(test_file, run_name="__main__")
"""


def _run_trellis_tests_in_subprocess(test_names, env_overrides):
    """Runs tests in a fresh process so CUDA dispatch switches, which are cached at first use, take effect."""
    subprocess.run(
        [sys.executable, "-c", _SUBPROCESS_TEST_RUNNER, __file__, *test_names],
        env={**os.environ, **env_overrides},
        check=True,
    )


def _decode_exl3_reference(codes: np.ndarray, rate: float, k: int, n: int) -> np.ndarray:
    """Bit-by-bit ring reference, including the native fp16 mul1 rounding."""
    words = np.ascontiguousarray(codes).ravel().view(np.uint32).reshape(-1, int(8 * rate))
    ring = np.unpackbits(words.astype(">u4").view(np.uint8).reshape(len(words), -1), axis=1)
    steps = np.full(256, int(rate), dtype=np.int64)
    if rate % 1:
        steps[1::2] += 1
    ends = np.cumsum(steps)
    positions = (ends[:, None] - 16 + np.arange(16)) % int(256 * rate)
    state = (ring[:, positions].astype(np.uint64) * (1 << np.arange(15, -1, -1)).astype(np.uint64)).sum(axis=-1)
    product = (state * np.uint64(TRELLIS_MULT)) & np.uint64(0xFFFFFFFF)
    byte_sum = sum((product >> np.uint64(s)) & np.uint64(255) for s in (0, 8, 16, 24))
    inv = float(np.array(0x1EEE, dtype=np.uint16).view(np.float16))
    bias = float(np.array(0xC931, dtype=np.uint16).view(np.float16))
    values = ((1024 + byte_sum).astype(np.float64) * inv + bias).astype(np.float16).astype(np.float32)
    p = np.arange(256)
    lane, j = p // 8, p % 8
    col = (lane % 4) * 2 + (j & 1) + 8 * ((j >> 1) & 1)
    row = lane // 4 + 8 * ((j >> 2) & 1)
    tiles = np.empty_like(values)
    tiles[:, col * 16 + row] = values
    return tiles.reshape(k // 16, n // 16, 16, 16).transpose(0, 2, 1, 3).reshape(k, n)


def _exl3_type(rate: float) -> int:
    return 120 + int(rate) if rate % 1 else 110 + int(rate)


def _build_trellis_gather_model(
    vocab_size: int,
    k: int,
    bits: int | float,
    desc: list[int],
    output_dtype: int = TensorProto.FLOAT,
    index_dtype: int = TensorProto.INT64,
    include_sides: bool = True,
    packed_type: int | None = None,
):
    row_bytes = int(k * bits / 8)
    inputs = [
        helper.make_tensor_value_info("W", TensorProto.UINT8, [vocab_size, row_bytes]),
        helper.make_tensor_value_info("I", index_dtype, [None]),
    ]
    node_inputs = ["W", "I"]
    if include_sides:
        inputs.extend(
            [
                helper.make_tensor_value_info("PRE", TensorProto.FLOAT, [k]),
                helper.make_tensor_value_info("POST", TensorProto.FLOAT, [vocab_size]),
            ]
        )
        node_inputs.extend(["PRE", "POST"])

    node_attrs = {
        "K": k,
        "packed_type": packed_type if packed_type is not None else _exl3_type(bits),
        "output_dtype": output_dtype,
    }
    if desc:
        node_attrs["trellis_desc"] = desc
    node = helper.make_node("GatherPacked", node_inputs, ["Y"], domain="com.microsoft", **node_attrs)
    out_vi = helper.make_tensor_value_info("Y", output_dtype, [None, k])
    graph = helper.make_graph([node], "trellis_gather_test", inputs, [out_vi])
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )


def _build_trellis_matmul_model(
    k: int,
    n: int,
    bits: int | float,
    desc: list[int],
    in_dtype: int = TensorProto.BFLOAT16,
    out_dtype: int = 0,
    activation_type: str = "none",
    softcap: float = 0.0,
    packed_type: int | None = None,
):
    row_bytes = int(k * bits / 8)
    actual_out_dtype = out_dtype if out_dtype != 0 else in_dtype
    inputs = [
        helper.make_tensor_value_info("A", in_dtype, [None, k]),
        helper.make_tensor_value_info("B", TensorProto.UINT8, [n, row_bytes]),
        helper.make_tensor_value_info("PRE", TensorProto.FLOAT, [k]),
        helper.make_tensor_value_info("POST", TensorProto.FLOAT, [n]),
    ]
    node_inputs = ["A", "B", "", "PRE", "POST"]

    attrs = {
        "K": k,
        "N": n,
        "packed_type": packed_type if packed_type is not None else _exl3_type(bits),
        "trellis_desc": desc,
    }
    if out_dtype != 0:
        attrs["output_dtype"] = out_dtype
    if activation_type != "none":
        attrs["activation_type"] = activation_type
    if softcap > 0.0:
        attrs["softcap"] = softcap

    node = helper.make_node("MatMulPacked", node_inputs, ["Y"], domain="com.microsoft", **attrs)
    out_vi = helper.make_tensor_value_info("Y", actual_out_dtype, [None, n])
    graph = helper.make_graph([node], "trellis_matmul_test", inputs, [out_vi])
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )


class TestTrellisPackedOps(unittest.TestCase):
    def test_trellis_gather_unaligned_codes(self):
        rng = np.random.default_rng(42)
        k, n = 256, 32
        indices = np.array([0, 7, 31], dtype=np.int64)
        has_cuda = os.environ.get("ORT_CUDA_PLUGIN_PATH") or "CUDAExecutionProvider" in ort.get_available_providers()
        if has_cuda:
            from test_gguf_packed_ops import _run_cuda_bound  # noqa: PLC0415

        for rate, packed_type in ((3, _exl3_type(3)), (2.5, _exl3_type(2.5))):
            codes = rng.integers(0, 256, size=(n, int(k * rate / 8)), dtype=np.uint8)
            desc = [0, 0, 1, 1, 128, 1, 0]
            model = _build_trellis_gather_model(n, k, rate, desc, include_sides=False, packed_type=packed_type)
            cpu = _create_session(model, "CPUExecutionProvider")
            expected = cpu.run(None, {"W": codes, "I": indices})[0]
            for offset in (1, 2, 3):
                storage = np.zeros(codes.size + offset, dtype=np.uint8)
                unaligned = storage[offset:].reshape(codes.shape)
                unaligned[:] = codes
                self.assertEqual(unaligned.ctypes.data % 4, offset)
                with self.subTest(rate=rate, offset=offset, ep="CPU"):
                    binding = cpu.io_binding()
                    binding.bind_cpu_input("W", unaligned)
                    binding.bind_cpu_input("I", indices)
                    binding.bind_output("Y", "cpu")
                    cpu.run_with_iobinding(binding)
                    np.testing.assert_array_equal(binding.copy_outputs_to_cpu()[0], expected)
                if has_cuda:
                    with self.subTest(rate=rate, offset=offset, ep="CUDA"):
                        cuda = _create_session(model, "CUDAExecutionProvider")
                        got = _run_cuda_bound(
                            cuda,
                            {"W": (TensorProto.UINT8, codes, offset), "I": (TensorProto.INT64, indices, 0)},
                            (len(indices), k),
                            TensorProto.FLOAT,
                            output_offset=4,
                        )
                        np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-4)

    def test_trellis_gather_sequential_scales_avoid_overflow(self):
        """CPU GatherPacked applies pre and post scales sequentially without overflowing pre * post."""
        k, n = 128, 16
        # Nibble-repeated byte 0x55 yields identical 16-bit trellis state 0x5555 at every 4-bit offset
        # (DecodeExl3Value(0x5555) = 0.356934), so (val * 1e20) * 4e18 ~= 1.43e38 < FLT_MAX stays finite
        # while forming pre * post = 4e38 > FLT_MAX first would overflow to inf.
        codes = np.full((n, int(k * 4 / 8)), 0x55, dtype=np.uint8)
        model = _build_trellis_gather_model(
            n, k, 4, [], output_dtype=TensorProto.FLOAT, include_sides=True, packed_type=_exl3_type(4)
        )
        cpu = _create_session(model, "CPUExecutionProvider")
        pre = np.full((k,), 1e20, dtype=np.float32)
        post = np.full((n,), 4e18, dtype=np.float32)
        out = cpu.run(None, {"W": codes, "I": np.array([0], dtype=np.int64), "PRE": pre, "POST": post})[0]
        self.assertTrue(np.all(np.isfinite(out)))

    def test_matmul_packed_trellis_group_rejects_overflowing_n_list(self):
        """Shape inference rejects N_list values whose combined output width exceeds the supported bound."""
        node = helper.make_node(
            "MatMulPackedGroup",
            ["A", "B0", "B1"],
            ["Y"],
            domain="com.microsoft",
            K=128,
            N_list=[9223372036854775792, 16],
            packed_types=[_exl3_type(4), _exl3_type(4)],
            had_flags=[0, 0],
            input_mask=[0, 0],
            output_map=[0, 0],
        )
        graph = helper.make_graph(
            [node],
            "overflow_group",
            [
                helper.make_tensor_value_info("A", TensorProto.FLOAT16, [2, 128]),
                helper.make_tensor_value_info("B0", TensorProto.UINT8, [16, 64]),
                helper.make_tensor_value_info("B1", TensorProto.UINT8, [16, 64]),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, None)],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        with self.assertRaisesRegex(Exception, "MatMulPackedGroup"):
            _create_session(model, "CPUExecutionProvider")

    def test_matmul_packed_trellis_group_empty_batch_validates_members(self):
        """An empty batch must still reject a member whose weight or scale shape does not match its attributes."""
        if not os.environ.get("ORT_CUDA_PLUGIN_PATH") and "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("CUDAExecutionProvider is required")
        k, n, rate = 128, 16, 4
        row_bytes = k * rate // 8
        node = helper.make_node(
            "MatMulPackedGroup",
            ["A", "B0", "B1", "POST1"],
            ["Y"],
            domain="com.microsoft",
            K=k,
            N_list=[n, n],
            packed_types=[_exl3_type(rate), _exl3_type(rate)],
            had_flags=[0, 0],
            input_mask=[0, 2],
            output_map=[0, 0],
        )
        graph = helper.make_graph(
            [node],
            "empty_group",
            [
                helper.make_tensor_value_info("A", TensorProto.FLOAT16, ["M", k]),
                helper.make_tensor_value_info("B0", TensorProto.UINT8, ["N0", "R0"]),
                helper.make_tensor_value_info("B1", TensorProto.UINT8, ["N1", "R1"]),
                helper.make_tensor_value_info("POST1", TensorProto.FLOAT, ["P1"]),
            ],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, ["M", 2 * n])],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        sess = _create_session(model, "CUDAExecutionProvider")
        a = np.zeros((0, k), dtype=np.float16)
        good = {
            "A": a,
            "B0": np.zeros((n, row_bytes), dtype=np.uint8),
            "B1": np.zeros((n, row_bytes), dtype=np.uint8),
            "POST1": np.ones(n, dtype=np.float32),
        }
        self.assertEqual(sess.run(None, good)[0].shape, (0, 2 * n))
        with self.assertRaisesRegex(Exception, "invalid B shape at member 1"):
            sess.run(None, {**good, "B1": np.zeros((n, row_bytes // 2), dtype=np.uint8)})
        with self.assertRaisesRegex(Exception, r"post must have shape \[N\] at member 1"):
            sess.run(None, {**good, "POST1": np.ones(2 * n, dtype=np.float32)})

    def test_trellis_matmul_unaligned_codes_and_precision_policy(self):
        if not os.environ.get("ORT_CUDA_PLUGIN_PATH") and "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("CUDAExecutionProvider is required")
        from test_gguf_packed_ops import _run_cuda_bound  # noqa: PLC0415

        rng = np.random.default_rng(43)
        k, n, rate = 256, 128, 3
        codes = rng.integers(0, 256, size=(n, k * rate // 8), dtype=np.uint8)
        w = _decode_exl3_reference(codes, rate, k, n)
        pre = rng.uniform(0.5, 1.5, k).astype(np.float32)
        post = rng.uniform(0.5, 1.5, n).astype(np.float32)
        desc = [1, 128, 1, 1, 128, 1, 0]
        model = _build_trellis_matmul_model(k, n, rate, desc, in_dtype=TensorProto.FLOAT16, out_dtype=TensorProto.FLOAT)
        sessions = [_create_session(model, "CUDAExecutionProvider", policy) for policy in ("0", "1")]
        for rows in (1, 32, 80, 160):
            a = rng.normal(0, 0.5, (rows, k)).astype(np.float16)
            feeds = {"A": a, "B": codes, "PRE": pre, "POST": post}
            reference = _fwht_blocks(_fwht_blocks(a.astype(np.float32) * pre, 128) @ w, 128) * post
            outputs = [session.run(None, feeds)[0] for session in sessions]
            with self.subTest(rows=rows, case="policy"):
                np.testing.assert_array_equal(outputs[0], outputs[1])
                max_rel = np.max(np.abs(outputs[0] - reference)) / (np.max(np.abs(reference)) + 1e-6)
                self.assertLess(max_rel, 3e-3)
            for offset in (1, 2, 3):
                with self.subTest(rows=rows, offset=offset):
                    got = _run_cuda_bound(
                        sessions[0],
                        {
                            "A": (TensorProto.FLOAT16, a, 0),
                            "B": (TensorProto.UINT8, codes, offset),
                            "PRE": (TensorProto.FLOAT, pre, 0),
                            "POST": (TensorProto.FLOAT, post, 0),
                        },
                        (rows, n),
                        TensorProto.FLOAT,
                        output_offset=4,
                    )
                    np.testing.assert_array_equal(got, outputs[0])

    def test_exl3_gather_native_integer_and_fractional_layouts(self):
        rng = np.random.default_rng(2718)
        k, n = 256, 32
        providers = ["CPUExecutionProvider"]
        if os.environ.get("ORT_CUDA_PLUGIN_PATH") or "CUDAExecutionProvider" in ort.get_available_providers():
            providers.append("CUDAExecutionProvider")
        for rate in (1, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8):
            codes = rng.integers(0, 256, size=(n, int(k * rate / 8)), dtype=np.uint8)
            pre = rng.choice([-0.5, 0.5], k).astype(np.float32)
            post = rng.uniform(0.02, 0.1, n).astype(np.float32)
            indices = np.array([0, 7, 16, 31], dtype=np.int64)
            ref = _fwht_blocks(_decode_exl3_reference(codes, rate, k, n).T[indices], 128)
            ref *= pre[None, :] * post[indices, None]
            model = _build_trellis_gather_model(n, k, rate, [0, 0, 1, 1, 128, 1, 0], packed_type=_exl3_type(rate))
            feeds = {"W": codes, "I": indices, "PRE": pre, "POST": post}
            for ep in providers:
                with self.subTest(rate=rate, ep=ep):
                    got = _create_session(model, ep).run(None, feeds)[0]
                    np.testing.assert_allclose(got, ref, rtol=2e-5, atol=2e-6)

    def test_exl3_matmul_decode_prefill_bf16_and_f16(self):
        if not os.environ.get("ORT_CUDA_PLUGIN_PATH") and "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("CUDAExecutionProvider is required")
        rng = np.random.default_rng(31415)
        k, n = 384, 256
        for rate in (1, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8):
            codes = rng.integers(0, 256, size=(n, int(k * rate / 8)), dtype=np.uint8)
            w = _decode_exl3_reference(codes, rate, k, n)
            pre = rng.choice([-1.0, 1.0], k).astype(np.float32)
            post = rng.uniform(0.01, 0.05, n).astype(np.float32)
            for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
                model = _build_trellis_matmul_model(
                    k,
                    n,
                    rate,
                    [1, 128, 1, 1, 128, 1, 0],
                    in_dtype=dtype,
                    out_dtype=TensorProto.FLOAT,
                    packed_type=_exl3_type(rate),
                )
                model.graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT
                model.graph.node[0].input[0] = "A_typed"
                model.graph.node.insert(0, helper.make_node("Cast", ["A"], ["A_typed"], to=dtype))
                sess = _create_session(model, "CUDAExecutionProvider")
                for rows in (1, 8, 32, 33, 48, 64, 160):
                    with self.subTest(rate=rate, dtype=dtype, rows=rows):
                        a = rng.normal(0, 0.2, (rows, k)).astype(np.float32)
                        typed = (
                            a.astype(np.float16).astype(np.float32)
                            if dtype == TensorProto.FLOAT16
                            else _bf16_u16_to_f32(_f32_to_bf16_u16(a))
                        )
                        ref = _fwht_blocks(_fwht_blocks(typed * pre, 128) @ w, 128) * post
                        got = sess.run(None, {"A": a, "B": codes, "PRE": pre, "POST": post})[0]
                        relative_max = float(np.max(np.abs(got - ref))) / (float(np.max(np.abs(ref))) + 1e-6)
                        self.assertLess(relative_max, 3e-3)

    def test_exl3_matmul_wide_t128x4_prefill(self):
        """Exercise the SM89/SM120 T128x4 paired-F16ACC prefill tiling across mid and high EXL3 bitrates."""
        if not os.environ.get("ORT_CUDA_PLUGIN_PATH") and "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("CUDAExecutionProvider is required")
        rng = np.random.default_rng(271828)
        k, n, rows = 256, 4096, 1024
        for rate in (3.5, 4, 7, 8):
            codes = rng.integers(0, 256, size=(n, int(k * rate / 8)), dtype=np.uint8)
            w = _decode_exl3_reference(codes, rate, k, n)
            pre = rng.choice([-1.0, 1.0], k).astype(np.float32)
            post = rng.uniform(0.01, 0.05, n).astype(np.float32)
            model = _build_trellis_matmul_model(
                k,
                n,
                rate,
                [1, 128, 1, 1, 128, 1, 0],
                in_dtype=TensorProto.FLOAT16,
                out_dtype=TensorProto.FLOAT,
                packed_type=_exl3_type(rate),
            )
            model.graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT
            model.graph.node[0].input[0] = "A_typed"
            model.graph.node.insert(0, helper.make_node("Cast", ["A"], ["A_typed"], to=TensorProto.FLOAT16))
            sess = _create_session(model, "CUDAExecutionProvider")
            with self.subTest(rate=rate):
                a = rng.normal(0, 0.2, (rows, k)).astype(np.float32)
                typed = a.astype(np.float16).astype(np.float32)
                ref = _fwht_blocks(_fwht_blocks(typed * pre, 128) @ w, 128) * post
                got = sess.run(None, {"A": a, "B": codes, "PRE": pre, "POST": post})[0]
                relative_max = float(np.max(np.abs(got - ref))) / (float(np.max(np.abs(ref))) + 1e-6)
                self.assertLess(relative_max, 3e-3)

    def test_exl3_matmul_large_post_scale_with_tiny_activations(self):
        """The GEMM epilogue must not overflow while combining the post scale with the activation row scale.

        Tiny activations get a large power-of-two prologue shift, so the raw accumulator times a post scale near
        FLT_MAX overflows even though undoing the shift brings the result back to ~1e21. Small batches run the GEMV
        kernels, larger ones the GEMM kernels; both must match an independent float64 reference.
        """
        if not os.environ.get("ORT_CUDA_PLUGIN_PATH") and "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("CUDAExecutionProvider is required")
        rng = np.random.default_rng(16180)
        k, n = 384, 256
        for rate in (2, 4):
            codes = rng.integers(0, 256, size=(n, int(k * rate / 8)), dtype=np.uint8)
            w = _decode_exl3_reference(codes, rate, k, n).astype(np.float64)
            pre = rng.choice([-1.0, 1.0], k).astype(np.float32)
            post = np.full(n, 3.0e38, dtype=np.float32)
            model = _build_trellis_matmul_model(
                k,
                n,
                rate,
                [1, 128, 1, 1, 128, 1, 0],
                in_dtype=TensorProto.BFLOAT16,
                out_dtype=TensorProto.FLOAT,
                packed_type=_exl3_type(rate),
            )
            model.graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT
            model.graph.node[0].input[0] = "A_typed"
            model.graph.node.insert(0, helper.make_node("Cast", ["A"], ["A_typed"], to=TensorProto.BFLOAT16))
            sess = _create_session(model, "CUDAExecutionProvider")
            for rows, tiny_pre_scale in ((1, False), (8, False), (33, False), (64, False), (33, True)):
                with self.subTest(rate=rate, rows=rows, tiny_pre_scale=tiny_pre_scale):
                    if tiny_pre_scale:
                        # The BF16 impulse is normal, but PRE makes its FP32 magnitude subnormal. In the FP32
                        # accumulation GEMM the inverse prologue shift is too small to store as a float.
                        a = np.zeros((rows, k), dtype=np.float32)
                        a[:, 0] = np.ldexp(1.0, -120)
                        case_pre = np.ldexp(pre, -18)
                    else:
                        a = (rng.normal(0, 0.2, (rows, k)) * 2.0**-60).astype(np.float32)
                        case_pre = pre
                    typed = _bf16_u16_to_f32(_f32_to_bf16_u16(a)).astype(np.float64)
                    ref = _fwht_blocks(_fwht_blocks(typed * case_pre, 128) @ w, 128) * post.astype(np.float64)
                    self.assertTrue(np.all(np.isfinite(ref)) and np.max(np.abs(ref)) < 1e30)
                    got = sess.run(None, {"A": a, "B": codes, "PRE": case_pre, "POST": post})[0]
                    self.assertTrue(np.all(np.isfinite(got)), "EXL3 MatMulPacked output overflowed")
                    relative_max = float(np.max(np.abs(got - ref))) / float(np.max(np.abs(ref)))
                    self.assertLess(relative_max, 3e-3)

    def test_gather_packed_exl3_bf16_and_unrotated(self):
        rng = np.random.default_rng(314)
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers() or os.environ.get("ORT_CUDA_PLUGIN_PATH"):
            providers.append("CUDAExecutionProvider")

        # Test both RHT-128 (K=256) and unrotated non-128 K=144 (multiple of 16) with BF16 output.
        for k, desc in ((256, [0, 0, 1, 1, 128, 1, 0]), (144, [])):
            vocab, rate = 32, 2.5
            row_bytes = int(k * rate / 8)
            codes = rng.integers(0, 256, size=(vocab, row_bytes), dtype=np.uint8)
            indices = np.array([0, 7, 16, 31, -1, 999], dtype=np.int32)
            safe_idx = np.where((indices >= 0) & (indices < vocab), indices, 0)
            ref_f32 = _decode_exl3_reference(codes, rate, k, vocab).T[safe_idx]
            if desc:
                ref_f32 = _fwht_blocks(ref_f32, 128)
            ref_bf16_f32 = _bf16_u16_to_f32(_f32_to_bf16_u16(ref_f32))

            gather_attrs = {
                "K": k,
                "packed_type": _exl3_type(rate),
                "output_dtype": TensorProto.BFLOAT16,
            }
            if desc:
                gather_attrs["trellis_desc"] = desc
            node_gather = helper.make_node(
                "GatherPacked",
                ["W", "I"],
                ["Y_bf16"],
                domain="com.microsoft",
                **gather_attrs,
            )
            node_cast = helper.make_node("Cast", ["Y_bf16"], ["Y"], to=TensorProto.FLOAT)
            graph = helper.make_graph(
                [node_gather, node_cast],
                "exl3_gather_bf16_test",
                [
                    helper.make_tensor_value_info("W", TensorProto.UINT8, [vocab, row_bytes]),
                    helper.make_tensor_value_info("I", TensorProto.INT32, [None]),
                ],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, k])],
            )
            model = helper.make_model(
                graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            )
            for ep in providers:
                with self.subTest(ep=ep, k=k, desc=desc):
                    sess = _create_session(model, ep)
                    got_f32 = sess.run(None, {"W": codes, "I": indices})[0]
                    np.testing.assert_allclose(got_f32, ref_bf16_f32, rtol=1e-2, atol=1e-2)

    def test_matmul_packed_exl3_activations_and_softcap(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers() and not os.environ.get("ORT_CUDA_PLUGIN_PATH"):
            self.skipTest("CUDAExecutionProvider is required")
        rng = np.random.default_rng(999)
        k, n, rate = 256, 128, 3
        desc = [1, 128, 1, 1, 128, 1, 0]
        codes = rng.integers(0, 256, size=(n, k * rate // 8), dtype=np.uint8)
        w = _decode_exl3_reference(codes, rate, k, n)
        pre = rng.choice([-1.0, 1.0], size=(k,)).astype(np.float32)
        post = rng.uniform(0.05, 0.2, size=(n,)).astype(np.float32)

        for act, softcap in (("none", 0.0), ("silu", 0.0), ("relu2", 0.0), ("none", 30.0)):
            model = _build_trellis_matmul_model(
                k,
                n,
                rate,
                desc,
                in_dtype=TensorProto.FLOAT16,
                out_dtype=TensorProto.FLOAT,
                activation_type=act,
                softcap=softcap,
            )
            sess = _create_session(model, "CUDAExecutionProvider")
            for rows in (4, 64):
                with self.subTest(act=act, softcap=softcap, rows=rows):
                    a_f16 = rng.normal(0.0, 0.3, size=(rows, k)).astype(np.float16)
                    ref = _fwht_blocks(_fwht_blocks(a_f16.astype(np.float32) * pre, 128) @ w, 128) * post
                    if act == "silu":
                        ref = ref / (1.0 + np.exp(-ref))
                    elif act == "relu2":
                        ref = np.maximum(ref, 0.0) ** 2
                    elif softcap > 0.0:
                        ref = softcap * np.tanh(ref / softcap)
                    got = sess.run(None, {"A": a_f16, "B": codes, "PRE": pre, "POST": post})[0]
                    scale = float(np.max(np.abs(ref))) + 1e-6
                    self.assertLess(float(np.max(np.abs(got - ref))) / scale, 5e-3)

    def test_trellis_validation_errors(self):
        # GatherPacked rejects non-zero rows_kind when the model is loaded (use vocab_size=128 so the descriptor is
        # otherwise valid).
        bad_gather = _build_trellis_gather_model(128, 128, 2, [1, 128, 1, 1, 128, 1, 0], output_dtype=TensorProto.FLOAT)
        with self.assertRaisesRegex(Exception, "rows_kind == 0"):
            _create_session(bad_gather, "CPUExecutionProvider")
        # Reject removed NariQ types 101..106 and reserved 107
        for bad_pt in (101, 103, 106, 107):
            bad_type_model = _build_trellis_gather_model(32, 128, 2, [], include_sides=False, packed_type=bad_pt)
            with self.assertRaisesRegex(Exception, "unsupported packed_type"):
                _create_session(bad_type_model, "CPUExecutionProvider")

        if "CUDAExecutionProvider" in ort.get_available_providers() or os.environ.get("ORT_CUDA_PLUGIN_PATH"):
            # MatMulPacked rejects non-128 block RHT and Paley hadfull descriptors
            for bad_desc in ([1, 256, 1, 1, 128, 1, 0], [2, 0, 1, 1, 128, 1, 0]):
                bad_mm = _build_trellis_matmul_model(256, 256, 3, bad_desc, in_dtype=TensorProto.FLOAT16)
                with self.assertRaisesRegex(Exception, "invalid trellis_desc"):
                    _create_session(bad_mm, "CUDAExecutionProvider")
            # MatMulPacked rejects removed NariQ packed_type 103
            bad_mm_pt = _build_trellis_matmul_model(
                256, 128, 3, [1, 128, 1, 1, 128, 1, 0], in_dtype=TensorProto.FLOAT16, packed_type=103
            )
            with self.assertRaisesRegex(Exception, "unsupported packed_type"):
                _create_session(bad_mm_pt, "CUDAExecutionProvider")

    def test_exl3_gather_empty_request_validates_format(self):
        """An empty index tensor must not let a malformed EXL3 table pass and fail on the first nonempty request."""
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers() or os.environ.get("ORT_CUDA_PLUGIN_PATH"):
            providers.append("CUDAExecutionProvider")
        k = 128
        empty = np.zeros((0,), dtype=np.int64)
        for provider in providers:
            # trellis_post must have shape [vocab_size].
            model = _build_trellis_gather_model(128, k, 2, [0, 128, 1, 1, 128, 1, 0])
            model.graph.input[3].type.tensor_type.shape.dim[0].dim_param = "P"
            sess = _create_session(model, provider)
            feeds = {"W": np.zeros((128, 32), dtype=np.uint8), "I": empty, "PRE": np.ones(k, dtype=np.float32)}
            with self.subTest(provider=provider, case="post shape"):
                with self.assertRaisesRegex(Exception, r"trellis_post must have shape \[vocab_size\]"):
                    sess.run(None, {**feeds, "POST": np.ones(64, dtype=np.float32)})
                got = sess.run(None, {**feeds, "POST": np.ones(128, dtype=np.float32)})[0]
                self.assertEqual(got.shape, (0, k))
            # vocab_size must be a multiple of 16.
            model = _build_trellis_gather_model(40, k, 2, [0, 128, 1, 1, 128, 1, 0])
            with (
                self.subTest(provider=provider, case="vocab size"),
                self.assertRaisesRegex(Exception, "multiple of 16"),
            ):
                _create_session(model, provider).run(
                    None,
                    {
                        "W": np.zeros((40, 32), dtype=np.uint8),
                        "I": empty,
                        "PRE": np.ones(k, dtype=np.float32),
                        "POST": np.ones(40, dtype=np.float32),
                    },
                )

    def test_exl3_matmul_provider_limitations_and_no_cpu_fallback(self):
        # EXL3 MatMulPacked has no CPU fallback and requires USE_TRELLIS + SM80+ CUDA kernels;
        # session creation must fail explicitly when unavailable rather than silently falling back.
        valid_mm = _build_trellis_matmul_model(256, 128, 3, [1, 128, 1, 1, 128, 1, 0], in_dtype=TensorProto.FLOAT16)
        with self.assertRaisesRegex(Exception, "(?i)not implemented|unsupported|MatMulPacked"):
            _create_session(valid_mm, "CPUExecutionProvider")

        has_cuda = bool(
            os.environ.get("ORT_CUDA_PLUGIN_PATH") or "CUDAExecutionProvider" in ort.get_available_providers()
        )
        if not has_cuda:
            return
        _ensure_cuda_plugin()
        so = ort.SessionOptions()
        try:
            sess = ort.InferenceSession(
                valid_mm.SerializeToString(),
                sess_options=so,
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
        except Exception as exc:
            # Disabled USE_TRELLIS build or pre-SM80 device / missing SM80+ kernels: must fail with a clear reason.
            self.assertRegex(
                str(exc),
                r"unsupported packed_type|compute capability 8\.0 or higher",
            )
            return

        # When CUDA SM80+ with USE_TRELLIS is active, the node runs on CUDA and rejects misaligned K/N.
        del sess
        for bad_k, bad_n, pattern in (
            (160, 128, r"K to be a multiple of 128"),
            (256, 24, r"N to be a multiple of 16"),
        ):
            bad_mm = _build_trellis_matmul_model(
                bad_k, bad_n, 3, [1, 128, 1, 1, 128, 1, 0], in_dtype=TensorProto.FLOAT16
            )
            with self.subTest(k=bad_k, n=bad_n), self.assertRaisesRegex(Exception, pattern):
                _create_session(bad_mm, "CUDAExecutionProvider")


def _exl3_moe_slab_row_bytes(rate: float, k: int, n: int) -> int:
    base = int(k * rate / 8)
    side = -(-(2 * k + 2 * n) // n)
    while (n * (base + side)) % 16:
        side += 1
    return base + side


def _make_exl3_moe_bank(rng, num_experts: int, rate: float, k: int, n: int):
    """Random EXL3 expert slabs [E, n, row_bytes] (trellis, suh fp16[k], svh fp16[n], zero pad) and their
    effective fp32 [E, n, k] matrices y = x @ W[e].T."""
    row_bytes = _exl3_moe_slab_row_bytes(rate, k, n)
    trellis_bytes = n * int(k * rate / 8)
    slabs = np.zeros((num_experts, n * row_bytes), dtype=np.uint8)
    dense = np.empty((num_experts, n, k), dtype=np.float32)
    for e in range(num_experts):
        codes = rng.integers(0, 256, size=trellis_bytes, dtype=np.uint8)
        suh = rng.choice([-1.0, 1.0], k).astype(np.float16)
        svh = rng.uniform(0.02, 0.05, n).astype(np.float16)
        slabs[e, :trellis_bytes] = codes
        slabs[e, trellis_bytes : trellis_bytes + 2 * k] = suh.view(np.uint8)
        slabs[e, trellis_bytes + 2 * k : trellis_bytes + 2 * k + 2 * n] = svh.view(np.uint8)
        w = _decode_exl3_reference(codes, rate, k, n)
        eye = np.eye(k, dtype=np.float32)
        dense[e] = (_fwht_blocks(_fwht_blocks(eye * suh.astype(np.float32), 128) @ w, 128) * svh.astype(np.float32)).T
    return slabs.reshape(num_experts, n, row_bytes), dense


def _round_activation(x: np.ndarray, dtype: int) -> np.ndarray:
    if dtype == TensorProto.FLOAT16:
        return x.astype(np.float16).astype(np.float32)
    return _bf16_u16_to_f32(_f32_to_bf16_u16(x))


def _exl3_moe_model(num_experts, hidden, inter, top_k, dtype, types, row_bytes, initializers=None):
    nodes = [
        helper.make_node("Cast", ["X_f32"], ["X"], to=dtype),
        helper.make_node("Cast", ["R_f32"], ["R"], to=dtype),
        helper.make_node(
            "MoEPacked",
            ["X", "R", "G", "U", "D"],
            ["Y"],
            domain="com.microsoft",
            k=top_k,
            normalize_routing_weights=1,
            activation_type="swiglu",
            gate_type=types[0],
            up_type=types[0],
            down_type=types[1],
        ),
        helper.make_node("Cast", ["Y"], ["Y_f32"], to=TensorProto.FLOAT),
    ]
    inputs = [
        helper.make_tensor_value_info("X_f32", TensorProto.FLOAT, ["M", hidden]),
        helper.make_tensor_value_info("R_f32", TensorProto.FLOAT, ["M", num_experts]),
    ]
    if initializers is None:
        inputs += [
            helper.make_tensor_value_info("G", TensorProto.UINT8, [num_experts, inter, row_bytes[0]]),
            helper.make_tensor_value_info("U", TensorProto.UINT8, [num_experts, inter, row_bytes[0]]),
            helper.make_tensor_value_info("D", TensorProto.UINT8, [num_experts, hidden, row_bytes[1]]),
        ]
    graph = helper.make_graph(
        nodes, "exl3_moe_test", inputs, [helper.make_tensor_value_info("Y_f32", TensorProto.FLOAT, ["M", hidden])]
    )
    if initializers is not None:
        graph.initializer.extend(
            onnx.numpy_helper.from_array(a, name=nm) for nm, a in zip("GUD", initializers, strict=True)
        )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )


def _exl3_moe_reference(x, logits, gate, up, down, top_k, dtype):
    x = _round_activation(x, dtype)
    logits = _round_activation(logits, dtype)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    experts = np.argsort(-logits, axis=1, kind="stable")[:, :top_k]
    scales = np.take_along_axis(probs, experts, axis=1)
    scales /= scales.sum(axis=1, keepdims=True)
    out = np.zeros_like(x)
    for r in range(x.shape[0]):
        for rank, e in enumerate(experts[r]):
            g = _round_activation(x[r] @ gate[e].T, dtype)
            u = _round_activation(x[r] @ up[e].T, dtype)
            act = _round_activation(u * (g / (1.0 + np.exp(-g))), dtype)
            out[r] += scales[r, rank] * _round_activation(act @ down[e].T, dtype)
    return _round_activation(out, dtype)


class TestExl3MoEPacked(unittest.TestCase):
    num_experts, hidden, inter, top_k = 8, 256, 384, 2
    # (gate/up rate, down rate): integer and fractional trellis rates, as in the Qwen3.8 Flash-Next EXL3 checkpoints.
    rates = ((3, 2.5), (2.5, 4))

    def setUp(self):
        if not os.environ.get("ORT_CUDA_PLUGIN_PATH") and "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("CUDAExecutionProvider is required")
        _ensure_cuda_plugin()

    def _banks(self, rng, rates):
        gate, gate_w = _make_exl3_moe_bank(rng, self.num_experts, rates[0], self.hidden, self.inter)
        up, up_w = _make_exl3_moe_bank(rng, self.num_experts, rates[0], self.hidden, self.inter)
        down, down_w = _make_exl3_moe_bank(rng, self.num_experts, rates[1], self.inter, self.hidden)
        return (gate, up, down), (gate_w, up_w, down_w)

    def _check(self, got, ref):
        rel = float(np.max(np.abs(got - ref))) / (float(np.max(np.abs(ref))) + 1e-6)
        self.assertLess(rel, 2e-2)

    def test_exl3_moe_rejects_gather_matmul_only_rates(self):
        for types in ((117, 113), (113, 118)):
            model = _exl3_moe_model(
                self.num_experts, self.hidden, self.inter, self.top_k, TensorProto.FLOAT16, types, (16, 16)
            )
            with self.subTest(types=types), self.assertRaisesRegex(Exception, "unsupported"):
                _create_session(model, "CUDAExecutionProvider")

    def test_exl3_moe_rejects_mixed_gate_and_up_formats(self):
        model = _exl3_moe_model(
            self.num_experts, self.hidden, self.inter, self.top_k, TensorProto.FLOAT16, (1, 1), (512, 768)
        )
        moe_node = model.graph.node[2]
        next(attr for attr in moe_node.attribute if attr.name == "up_type").i = _exl3_type(3)
        with self.assertRaisesRegex(Exception, "EXL3 experts require"):
            _create_session(model, "CUDAExecutionProvider")

    def test_exl3_moe_unaligned_expert_slabs(self):
        from test_gguf_packed_ops import _run_cuda_bound  # noqa: PLC0415

        rng = np.random.default_rng(44)
        rates = (3, 2.5)
        raw, dense = self._banks(rng, rates)
        model = _exl3_moe_model(
            self.num_experts,
            self.hidden,
            self.inter,
            self.top_k,
            TensorProto.FLOAT16,
            (_exl3_type(rates[0]), _exl3_type(rates[1])),
            (raw[0].shape[2], raw[2].shape[2]),
        )
        model.graph.node[2].output[0] = "Y_typed"
        model.graph.node[3].input[0] = "Y_typed"
        model.graph.node[3].output[0] = "Y"
        model.graph.output[0].name = "Y"
        session = _create_session(model, "CUDAExecutionProvider")
        x = rng.normal(0, 0.5, (3, self.hidden)).astype(np.float32)
        logits = rng.normal(0, 1, (3, self.num_experts)).astype(np.float32)
        reference = _exl3_moe_reference(x, logits, *dense, self.top_k, TensorProto.FLOAT16)
        for offset in (1, 2, 3):
            with self.subTest(offset=offset):
                got = _run_cuda_bound(
                    session,
                    {
                        "X_f32": (TensorProto.FLOAT, x, 0),
                        "R_f32": (TensorProto.FLOAT, logits, 0),
                        "G": (TensorProto.UINT8, raw[0], offset),
                        "U": (TensorProto.UINT8, raw[1], offset),
                        "D": (TensorProto.UINT8, raw[2], offset),
                    },
                    (len(x), self.hidden),
                    TensorProto.FLOAT,
                    output_offset=4,
                )
                self._check(got, reference)

    def test_exl3_moe_decode_and_prefill(self):
        rng = np.random.default_rng(4242)
        for rates in self.rates:
            raw, dense = self._banks(rng, rates)
            types = (_exl3_type(rates[0]), _exl3_type(rates[1]))
            for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
                model = _exl3_moe_model(
                    self.num_experts,
                    self.hidden,
                    self.inter,
                    self.top_k,
                    dtype,
                    types,
                    (raw[0].shape[2], raw[2].shape[2]),
                )
                sess = _create_session(model, "CUDAExecutionProvider")
                # 1 and 5 rows decode; 160 and 300 rows exercise the 32-route EXL3 prefill kernel (single and multi-tile).
                for rows in (1, 5, 160, 300):
                    with self.subTest(rates=rates, dtype=dtype, rows=rows):
                        x = rng.normal(0, 0.5, (rows, self.hidden)).astype(np.float32)
                        logits = rng.normal(0, 1, (rows, self.num_experts)).astype(np.float32)
                        got = sess.run(None, {"X_f32": x, "R_f32": logits, "G": raw[0], "U": raw[1], "D": raw[2]})[0]
                        self._check(got, _exl3_moe_reference(x, logits, *dense, self.top_k, dtype))

    def test_exl3_moe_wide_hidden_mixed_rate_decode(self):
        # hidden=3072 puts the decode FC1 stage (~49.9 KB) above the 48 KB default, so every FC1 instantiation needs its
        # own shared-memory opt-in; the 2- and 3-bit kernels share one function-pointer type, and the second launched
        # must not inherit the first one's cached setup.
        rng = np.random.default_rng(4343)
        num_experts, hidden, inter, top_k = 4, 3072, 128, 2
        for rate in (2, 3):
            gate, gate_w = _make_exl3_moe_bank(rng, num_experts, rate, hidden, inter)
            up, up_w = _make_exl3_moe_bank(rng, num_experts, rate, hidden, inter)
            down, down_w = _make_exl3_moe_bank(rng, num_experts, rate, inter, hidden)
            model = _exl3_moe_model(
                num_experts,
                hidden,
                inter,
                top_k,
                TensorProto.FLOAT16,
                (_exl3_type(rate), _exl3_type(rate)),
                (gate.shape[2], down.shape[2]),
            )
            sess = _create_session(model, "CUDAExecutionProvider")
            for rows in (1, 5):
                with self.subTest(rate=rate, rows=rows):
                    x = rng.normal(0, 0.5, (rows, hidden)).astype(np.float32)
                    logits = rng.normal(0, 1, (rows, num_experts)).astype(np.float32)
                    got = sess.run(None, {"X_f32": x, "R_f32": logits, "G": gate, "U": up, "D": down})[0]
                    ref = _exl3_moe_reference(x, logits, gate_w, up_w, down_w, top_k, TensorProto.FLOAT16)
                    self._check(got, ref)

    def test_exl3_moe_offload_cpu_cold_experts(self):
        rng = np.random.default_rng(777)
        for rates in (*self.rates, (1, 6), (2, 3.5), (3.5, 5), (5, 1), (6, 3)):
            raw, dense = self._banks(rng, rates)
            slot_bytes = sum(r[0].nbytes for r in raw)
            types = (_exl3_type(rates[0]), _exl3_type(rates[1]))
            for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
                model = _exl3_moe_model(
                    self.num_experts,
                    self.hidden,
                    self.inter,
                    self.top_k,
                    dtype,
                    types,
                    (raw[0].shape[2], raw[2].shape[2]),
                    initializers=raw,
                )
                # No resident experts runs every decode route on the CPU; three resident slots mix CPU and GPU work.
                for resident in (0, 3):
                    so = ort.SessionOptions()
                    so.add_session_config_entry("session.moe.offload.mode", "required")
                    so.add_session_config_entry("session.moe.offload.placement", "adaptive")
                    so.add_session_config_entry("session.moe.offload.cpu_execution", "auto")
                    so.add_session_config_entry("session.moe.offload.async_max_tokens", "16")
                    so.add_session_config_entry(
                        "session.moe.offload.device_expert_bytes", str(resident * slot_bytes + 4096)
                    )
                    sess = ort.InferenceSession(
                        model.SerializeToString(), sess_options=so, providers=["CUDAExecutionProvider"]
                    )
                    for rows in (1, 3, 16, 96):
                        with self.subTest(rates=rates, dtype=dtype, resident=resident, rows=rows):
                            x = rng.normal(0, 0.5, (rows, self.hidden)).astype(np.float32)
                            logits = rng.normal(0, 1, (rows, self.num_experts)).astype(np.float32)
                            got = sess.run(None, {"X_f32": x, "R_f32": logits})[0]
                            self._check(got, _exl3_moe_reference(x, logits, *dense, self.top_k, dtype))

    def test_exl3_moe_offload_prefill_multi_pass(self):
        """Offload prefill at >= 2048 routes builds 64-route tiles: two passes of the 32-route EXL3 prefill kernel."""
        rng = np.random.default_rng(778)
        rates = (3, 2.5)
        raw, dense = self._banks(rng, rates)
        slot_bytes = sum(r[0].nbytes for r in raw)
        types = (_exl3_type(rates[0]), _exl3_type(rates[1]))
        for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
            model = _exl3_moe_model(
                self.num_experts,
                self.hidden,
                self.inter,
                self.top_k,
                dtype,
                types,
                (raw[0].shape[2], raw[2].shape[2]),
                initializers=raw,
            )
            for resident in (0, 3):
                so = ort.SessionOptions()
                so.add_session_config_entry("session.moe.offload.mode", "required")
                so.add_session_config_entry("session.moe.offload.placement", "adaptive")
                so.add_session_config_entry("session.moe.offload.cpu_execution", "auto")
                so.add_session_config_entry("session.moe.offload.async_max_tokens", "16")
                so.add_session_config_entry(
                    "session.moe.offload.device_expert_bytes", str(resident * slot_bytes + 4096)
                )
                sess = ort.InferenceSession(
                    model.SerializeToString(), sess_options=so, providers=["CUDAExecutionProvider"]
                )
                rows = 1100  # 2200 routes over 8 experts: 64-route tiles with partial second passes
                with self.subTest(dtype=dtype, resident=resident):
                    x = rng.normal(0, 0.5, (rows, self.hidden)).astype(np.float32)
                    logits = rng.normal(0, 1, (rows, self.num_experts)).astype(np.float32)
                    got = sess.run(None, {"X_f32": x, "R_f32": logits})[0]
                    self._check(got, _exl3_moe_reference(x, logits, *dense, self.top_k, dtype))

    def test_exl3_moe_unsupported_bounded_host_cache_platform_policy(self):
        rng = np.random.default_rng(779)
        raw, dense = self._banks(rng, (3, 2.5))
        model = _exl3_moe_model(
            self.num_experts,
            self.hidden,
            self.inter,
            self.top_k,
            TensorProto.FLOAT16,
            (113, 122),
            (raw[0].shape[2], raw[2].shape[2]),
            initializers=raw,
        )
        for allow_file_backing, allow_unbounded in (("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")):
            so = ort.SessionOptions()
            so.add_session_config_entry("session.moe.offload.mode", "required")
            so.add_session_config_entry("session.moe.offload.placement", "adaptive")
            so.add_session_config_entry("session.moe.offload.device_expert_bytes", "4096")
            so.add_session_config_entry("session.moe.offload.host_expert_bytes", "1")
            so.add_session_config_entry("session.moe.offload.allow_file_backing", allow_file_backing)
            with (
                self.subTest(allow_file_backing=allow_file_backing, allow_unbounded=allow_unbounded),
                mock.patch.dict(os.environ, {"ORT_QMOE_ALLOW_UNBOUNDED_HOST_CACHE": allow_unbounded}),
            ):
                if os.name == "nt" and allow_file_backing == "1" and allow_unbounded == "1":
                    sess = ort.InferenceSession(
                        model.SerializeToString(), sess_options=so, providers=["CUDAExecutionProvider"]
                    )
                    x = rng.normal(0, 0.5, (1, self.hidden)).astype(np.float32)
                    logits = rng.normal(0, 1, (1, self.num_experts)).astype(np.float32)
                    got = sess.run(None, {"X_f32": x, "R_f32": logits})[0]
                    self._check(got, _exl3_moe_reference(x, logits, *dense, self.top_k, TensorProto.FLOAT16))
                else:
                    with self.assertRaisesRegex(Exception, "host_expert_bytes"):
                        ort.InferenceSession(
                            model.SerializeToString(), sess_options=so, providers=["CUDAExecutionProvider"]
                        )

    def test_exl3_moe_offload_cpu_int8_inputs(self):
        # ep.cuda.moe_packed_exl3_cpu_int8 quantizes the CPU experts' inputs to int8 (on CPUs with AVX-VNNI; others
        # keep the fp32 kernel), so the bound is on the RMS error rather than the largest one.
        rng = np.random.default_rng(778)
        for rates in (*self.rates, (2, 3.5), (6, 1)):
            raw, dense = self._banks(rng, rates)
            types = (_exl3_type(rates[0]), _exl3_type(rates[1]))
            dtype = TensorProto.FLOAT16
            model = _exl3_moe_model(
                self.num_experts,
                self.hidden,
                self.inter,
                self.top_k,
                dtype,
                types,
                (raw[0].shape[2], raw[2].shape[2]),
                initializers=raw,
            )
            so = ort.SessionOptions()
            so.add_session_config_entry("session.moe.offload.mode", "required")
            so.add_session_config_entry("session.moe.offload.placement", "adaptive")
            so.add_session_config_entry("session.moe.offload.cpu_execution", "auto")
            so.add_session_config_entry("session.moe.offload.async_max_tokens", "16")
            so.add_session_config_entry("session.moe.offload.device_expert_bytes", "4096")
            so.add_session_config_entry("ep.cuda.moe_packed_exl3_cpu_int8", "1")
            sess = ort.InferenceSession(model.SerializeToString(), sess_options=so, providers=["CUDAExecutionProvider"])
            for rows in (1, 3, 16):
                with self.subTest(rates=rates, rows=rows):
                    x = rng.normal(0, 0.5, (rows, self.hidden)).astype(np.float32)
                    logits = rng.normal(0, 1, (rows, self.num_experts)).astype(np.float32)
                    got = sess.run(None, {"X_f32": x, "R_f32": logits})[0]
                    ref = _exl3_moe_reference(x, logits, *dense, self.top_k, dtype)
                    rel_rms = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                    self.assertLess(rel_rms, 2e-2)
            # Tiny finite BF16-range impulse (2^-123) where 127/amax overflows FP32 must stay finite and bounded.
            bf16_model = _exl3_moe_model(
                self.num_experts,
                self.hidden,
                self.inter,
                self.top_k,
                TensorProto.BFLOAT16,
                types,
                (raw[0].shape[2], raw[2].shape[2]),
                initializers=raw,
            )
            sess_bf16 = ort.InferenceSession(
                bf16_model.SerializeToString(), sess_options=so, providers=["CUDAExecutionProvider"]
            )
            x_tiny = np.zeros((2, self.hidden), dtype=np.float32)
            x_tiny[0, 0] = np.ldexp(1.0, -123)
            x_tiny[1, 128] = -np.ldexp(1.0, -123)
            logits_tiny = rng.normal(0, 1, (2, self.num_experts)).astype(np.float32)
            got_tiny = sess_bf16.run(None, {"X_f32": x_tiny, "R_f32": logits_tiny})[0]
            ref_tiny = _exl3_moe_reference(x_tiny, logits_tiny, *dense, self.top_k, TensorProto.BFLOAT16)
            self.assertTrue(np.all(np.isfinite(got_tiny)))
            np.testing.assert_allclose(got_tiny, ref_tiny, rtol=0.0, atol=1e-30)

    def test_matmul_packed_trellis_group_fusion_and_concat(self):
        """Verify Level-2 MatMulPackedTrellisGroupFusion fuses sibling EXL3 projections + Concat."""
        if "CUDAExecutionProvider" not in ort.get_available_providers() and not os.environ.get("ORT_CUDA_PLUGIN_PATH"):
            self.skipTest("CUDAExecutionProvider is required")

        rng = np.random.default_rng(20260416)
        k = 256
        specs = [
            ("wq", 256, 3),
            ("wk", 128, 2.5),
            ("wv", 128, 2.5),
            ("wr", 128, 4),
            ("wgate", 256, 7),
        ]
        desc = [1, 128, 1, 1, 128, 1, 0]

        for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
            inits = []
            nodes = [helper.make_node("Cast", ["A_f32"], ["A"], to=dtype)]
            for name, n, rate in specs:
                codes = rng.integers(0, 256, size=(n, int(k * rate / 8)), dtype=np.uint8)
                pre = rng.choice([-1.0, 1.0], size=(k,)).astype(np.float32) * rng.uniform(0.6, 1.4, size=(k,)).astype(
                    np.float32
                )
                post = rng.uniform(0.01, 0.05, size=(n,)).astype(np.float32)
                inits.extend(
                    [
                        onnx.numpy_helper.from_array(codes, name=f"{name}_b"),
                        onnx.numpy_helper.from_array(pre, name=f"{name}_pre"),
                        onnx.numpy_helper.from_array(post, name=f"{name}_post"),
                    ]
                )
                nodes.append(
                    helper.make_node(
                        "MatMulPacked",
                        ["A", f"{name}_b", "", f"{name}_pre", f"{name}_post"],
                        [f"{name}_raw"],
                        name=f"{name}_mm",
                        domain="com.microsoft",
                        K=k,
                        N=n,
                        packed_type=_exl3_type(rate),
                        trellis_desc=desc,
                    )
                )
            # Untouched non-EXL3 FP16 sibling consumer sharing A (as in Inkling-2-Mini wsink_mm).
            wsink_f16 = rng.normal(0.0, 0.05, size=(16, k)).astype(np.float16).view(np.uint8)
            inits.append(onnx.numpy_helper.from_array(wsink_f16, name="wsink_b"))
            nodes.append(
                helper.make_node(
                    "MatMulPacked",
                    ["A", "wsink_b"],
                    ["wsink_raw"],
                    name="wsink_mm",
                    domain="com.microsoft",
                    K=k,
                    N=16,
                    packed_type=1,
                )
            )
            nodes.append(helper.make_node("Concat", ["wk_raw", "wv_raw"], ["kv_cat"], name="kv_cat_node", axis=-1))
            out_names = []
            for raw_name in ("wq_raw", "kv_cat", "wr_raw", "wgate_raw", "wsink_raw"):
                out_f32 = f"{raw_name}_f32"
                out_names.append(out_f32)
                nodes.append(helper.make_node("Cast", [raw_name], [out_f32], to=TensorProto.FLOAT))

            graph = helper.make_graph(
                nodes,
                "exl3_group_fusion_test",
                [helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, [None, k])],
                [helper.make_tensor_value_info(o, TensorProto.FLOAT, [None, None]) for o in out_names],
                initializer=inits,
            )
            model = helper.make_model(
                graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            )

            with tempfile.TemporaryDirectory() as tmpdir:
                opt_path = os.path.join(tmpdir, "opt.onnx")
                so_fused = ort.SessionOptions()
                so_fused.optimized_model_filepath = opt_path
                _ensure_cuda_plugin()
                sess_fused = ort.InferenceSession(
                    model.SerializeToString(), sess_options=so_fused, providers=["CUDAExecutionProvider"]
                )
                opt_model = onnx.load(opt_path, load_external_data=False)
                op_counts = [n.op_type for n in opt_model.graph.node]
                self.assertEqual(op_counts.count("MatMulPackedGroup"), 1)
                self.assertEqual(op_counts.count("MatMulPacked"), 1)  # only wsink_mm remains
                self.assertEqual(op_counts.count("Concat"), 0)

                with mock.patch.dict(os.environ, {"ORT_MATMUL_PACKED_TRELLIS_GROUP_FUSION": "0"}):
                    sess_unfused = _create_session(model, "CUDAExecutionProvider")

                for rows in (1, 8, 32, 33, 64, 257):
                    with self.subTest(dtype=dtype, rows=rows):
                        a = rng.normal(0.0, 0.25, size=(rows, k)).astype(np.float32)
                        got_fused = sess_fused.run(None, {"A_f32": a})
                        got_unfused = sess_unfused.run(None, {"A_f32": a})
                        for idx, (gf, gu) in enumerate(zip(got_fused, got_unfused, strict=True)):
                            np.testing.assert_array_equal(
                                gf,
                                gu,
                                err_msg=f"dtype={dtype} rows={rows} out={idx} mismatch between fused and unfused",
                            )

    def test_gated_low_rank_update_constant_vs_dynamic_pdl_parity(self):
        """Verify GatedLowRankUpdate constant-weight PDL fast path (M=2..8) matches non-PDL dynamic weights."""
        if "CUDAExecutionProvider" not in ort.get_available_providers() and not os.environ.get("ORT_CUDA_PLUGIN_PATH"):
            self.skipTest("CUDAExecutionProvider is required")

        rng = np.random.default_rng(20260417)
        # The M=2..8 PDL fast path only runs for D=2304 and rank=64 (the Inkling-2-Mini loop controller shape).
        d, r = 2304, 64
        w_down_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.04, size=(2 * d, r)).astype(np.float32))
        w_gf_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.04, size=(r, 2 * d)).astype(np.float32))
        out_norm = rng.uniform(0.8, 1.2, size=(d,)).astype(np.float32)

        def make_bf16_init(name: str, u16: np.ndarray):
            return helper.make_tensor(name, TensorProto.BFLOAT16, list(u16.shape), u16.tobytes(), raw=True)

        nodes_const = [
            helper.make_node("Cast", ["cur_f32"], ["cur"], to=TensorProto.BFLOAT16),
            helper.make_node("Cast", ["msg_f32"], ["msg"], to=TensorProto.BFLOAT16),
            helper.make_node(
                "GatedLowRankUpdate",
                ["cur", "msg", "w_down", "w_gf", "out_norm"],
                ["out_bf16"],
                domain="com.microsoft",
                epsilon=1e-6,
                output_norm_epsilon=1e-6,
            ),
            helper.make_node("Cast", ["out_bf16"], ["out_f32"], to=TensorProto.FLOAT),
        ]
        model_const = helper.make_model(
            helper.make_graph(
                nodes_const,
                "inkling_loop_ctrl_const",
                [
                    helper.make_tensor_value_info("cur_f32", TensorProto.FLOAT, [None, d]),
                    helper.make_tensor_value_info("msg_f32", TensorProto.FLOAT, [None, d]),
                ],
                [helper.make_tensor_value_info("out_f32", TensorProto.FLOAT, [None, d])],
                initializer=[
                    make_bf16_init("w_down", w_down_u16),
                    make_bf16_init("w_gf", w_gf_u16),
                    helper.make_tensor("out_norm", TensorProto.FLOAT, [d], out_norm.tobytes(), raw=True),
                ],
            ),
            opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        )

        nodes_dyn = [
            helper.make_node("Cast", ["cur_f32"], ["cur"], to=TensorProto.BFLOAT16),
            helper.make_node("Cast", ["msg_f32"], ["msg"], to=TensorProto.BFLOAT16),
            helper.make_node("Cast", ["w_down_f32"], ["w_down"], to=TensorProto.BFLOAT16),
            helper.make_node("Cast", ["w_gf_f32"], ["w_gf"], to=TensorProto.BFLOAT16),
            helper.make_node(
                "GatedLowRankUpdate",
                ["cur", "msg", "w_down", "w_gf", "out_norm"],
                ["out_bf16"],
                domain="com.microsoft",
                epsilon=1e-6,
                output_norm_epsilon=1e-6,
            ),
            helper.make_node("Cast", ["out_bf16"], ["out_f32"], to=TensorProto.FLOAT),
        ]
        model_dyn = helper.make_model(
            helper.make_graph(
                nodes_dyn,
                "inkling_loop_ctrl_dyn",
                [
                    helper.make_tensor_value_info("cur_f32", TensorProto.FLOAT, [None, d]),
                    helper.make_tensor_value_info("msg_f32", TensorProto.FLOAT, [None, d]),
                    helper.make_tensor_value_info("w_down_f32", TensorProto.FLOAT, [2 * d, r]),
                    helper.make_tensor_value_info("w_gf_f32", TensorProto.FLOAT, [r, 2 * d]),
                    helper.make_tensor_value_info("out_norm", TensorProto.FLOAT, [d]),
                ],
                [helper.make_tensor_value_info("out_f32", TensorProto.FLOAT, [None, d])],
            ),
            opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        )

        sess_const = _create_session(model_const, "CUDAExecutionProvider")
        sess_dyn = _create_session(model_dyn, "CUDAExecutionProvider")
        w_down_f32 = _bf16_u16_to_f32(w_down_u16)
        w_gf_f32 = _bf16_u16_to_f32(w_gf_u16)

        for m in (1, 2, 5, 8, 32):
            with self.subTest(m=m):
                cur = rng.normal(0.0, 0.5, size=(m, d)).astype(np.float32)
                msg = rng.normal(0.0, 0.5, size=(m, d)).astype(np.float32)
                got_const = sess_const.run(None, {"cur_f32": cur, "msg_f32": msg})[0]
                got_dyn = sess_dyn.run(
                    None,
                    {
                        "cur_f32": cur,
                        "msg_f32": msg,
                        "w_down_f32": w_down_f32,
                        "w_gf_f32": w_gf_f32,
                        "out_norm": out_norm,
                    },
                )[0]
                np.testing.assert_array_equal(got_const, got_dyn)
                if 2 <= m <= 8:
                    # Cross-check the decode fast path against the cuBLAS path (M > 8) on the same rows.
                    pad = 32 - m
                    cur_pad = np.concatenate([cur, rng.normal(0.0, 0.5, size=(pad, d)).astype(np.float32)])
                    msg_pad = np.concatenate([msg, rng.normal(0.0, 0.5, size=(pad, d)).astype(np.float32)])
                    ref = sess_const.run(None, {"cur_f32": cur_pad, "msg_f32": msg_pad})[0][:m]
                    rel_rms = float(np.sqrt(np.mean((got_const - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                    self.assertLess(rel_rms, 1e-2)

    def test_gated_low_rank_update_prefill_tc_upmix_parity(self):
        """Verify GatedLowRankUpdate fused Tensor-Core UpMix+Gate+RMSNorm prefill (M>8, D=2304, rank=64) matches decode."""
        rng = np.random.default_rng(202612)
        d, r = 2304, 64
        w_down_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.08, size=(2 * d, r)).astype(np.float32))
        w_gf_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.08, size=(r, 2 * d)).astype(np.float32))
        out_norm = rng.uniform(0.5, 1.5, size=(d,)).astype(np.float32)

        def make_bf16_init(name, arr_u16):
            return helper.make_tensor(name, TensorProto.BFLOAT16, list(arr_u16.shape), arr_u16.tobytes(), raw=True)

        nodes = [
            helper.make_node("Cast", ["cur_f32"], ["cur"], to=TensorProto.BFLOAT16),
            helper.make_node("Cast", ["msg_f32"], ["msg"], to=TensorProto.BFLOAT16),
            helper.make_node(
                "GatedLowRankUpdate",
                ["cur", "msg", "w_down", "w_gf", "out_norm"],
                ["out_bf16"],
                domain="com.microsoft",
                epsilon=1e-6,
                output_norm_epsilon=1e-6,
            ),
            helper.make_node("Cast", ["out_bf16"], ["out_f32"], to=TensorProto.FLOAT),
        ]
        model = helper.make_model(
            helper.make_graph(
                nodes,
                "inkling_loop_ctrl_prefill_tc",
                [
                    helper.make_tensor_value_info("cur_f32", TensorProto.FLOAT, [None, d]),
                    helper.make_tensor_value_info("msg_f32", TensorProto.FLOAT, [None, d]),
                ],
                [helper.make_tensor_value_info("out_f32", TensorProto.FLOAT, [None, d])],
                initializer=[
                    make_bf16_init("w_down", w_down_u16),
                    make_bf16_init("w_gf", w_gf_u16),
                    helper.make_tensor("out_norm", TensorProto.FLOAT, [d], out_norm.tobytes(), raw=True),
                ],
            ),
            opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        )
        sess = _create_session(model, "CUDAExecutionProvider")
        for m in (9, 16, 19, 37):
            with self.subTest(m=m):
                cur = rng.normal(0.0, 0.5, size=(m, d)).astype(np.float32)
                msg = rng.normal(0.0, 0.5, size=(m, d)).astype(np.float32)
                got_pf = sess.run(None, {"cur_f32": cur, "msg_f32": msg})[0]
                parts = []
                for s in range(0, m, 8):
                    parts.append(sess.run(None, {"cur_f32": cur[s : s + 8], "msg_f32": msg[s : s + 8]})[0])
                ref_dec = np.concatenate(parts, axis=0)
                np.testing.assert_allclose(got_pf, ref_dec, rtol=1.5e-2, atol=1.5e-2)

    def test_packed_attention_projection_l2_prefill_parity(self):
        """Verify PackedAttentionProjection L2-resident fast-dequant direct-GEMM prefill matches M<=8 Tensor-Core kernel."""
        rng = np.random.default_rng(202613)
        k, n_q, n_kv, n_r, n_gate, n_sink = 2304, 256, 128, 64, 256, 24

        def pack_q8_0(w_f32):
            rows, cols = w_f32.shape
            n_blk = cols // 32
            w_blk = w_f32.reshape(rows, n_blk, 32)
            amax = np.max(np.abs(w_blk), axis=-1)
            d_f16 = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float16)
            d_f32 = d_f16.astype(np.float32)[..., None]
            qs = np.where(d_f32 > 0, np.round(w_blk / d_f32), 0.0).clip(-127, 127).astype(np.int8)
            out = np.empty((rows, n_blk * 34), dtype=np.uint8)
            for b in range(n_blk):
                out[:, b * 34 : b * 34 + 2] = d_f16[:, b : b + 1].view(np.uint8)
                out[:, b * 34 + 2 : (b + 1) * 34] = qs[:, b, :].view(np.uint8)
            return out

        def make_rows(gtype, rows):
            if gtype == 8:
                return pack_q8_0(rng.normal(0.0, 0.05, size=(rows, k)).astype(np.float32))
            if gtype == 30:
                return _f32_to_bf16_u16(rng.normal(0.0, 0.05, size=(rows, k)).astype(np.float32)).view(np.uint8)
            # Random codes under bounded block scales keep |w| near 0.05, like the Q8_0 rows.
            bel, bbytes = {12: (256, 144), 13: (256, 176), 14: (256, 210), 40: (64, 36)}[gtype]
            raw = rng.integers(0, 256, size=(rows, k // bel, bbytes), dtype=np.uint8)
            if gtype == 40:
                raw[..., :4] = rng.integers(0x08, 0x10, size=(rows, k // bel, 4), dtype=np.uint8)
            else:
                d_off, d = {12: (0, 2**-12), 13: (0, 2**-13), 14: (208, 2**-14)}[gtype]
                raw[..., d_off : d_off + 2] = np.array([d], dtype="<f2").view(np.uint8)
                if gtype != 14:
                    raw[..., 2:4] = np.array([d * 0.5], dtype="<f2").view(np.uint8)
            return raw.reshape(rows, -1)

        k_conv_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.05, size=(32, k)).astype(np.float32))
        v_conv_u16 = _f32_to_bf16_u16(rng.normal(0.0, 0.05, size=(32, k)).astype(np.float32))

        numpy_helper = onnx.numpy_helper

        # (wq, wk, wv, wr, wgate, wsink) types. The mixed set covers every prefill fast-dequant kernel (Q6_K, Q5_K,
        # NVFP4, Q8_0), the generic dequant fallback (Q4_K), and the direct BF16 GEMM.
        for wtypes, same_qkv in itertools.product(((8, 8, 8, 8, 8, 30), (14, 13, 40, 12, 8, 30)), (True, False)):
            wq, wk, wv, wr, wgate, wsink = map(make_rows, wtypes, (n_q, n_kv, n_kv, n_r, n_gate, n_sink))
            with self.subTest(wtypes=wtypes, same_qkv=same_qkv):
                in_k_name = "in_q" if same_qkv else "in_k"
                in_v_name = "in_q" if same_qkv else "in_v"
                nodes = [helper.make_node("Cast", ["in_q_f32"], ["in_q"], to=TensorProto.BFLOAT16)]
                inputs = [helper.make_tensor_value_info("in_q_f32", TensorProto.FLOAT, [None, k])]
                if not same_qkv:
                    nodes.append(helper.make_node("Cast", ["in_k_f32"], ["in_k"], to=TensorProto.BFLOAT16))
                    nodes.append(helper.make_node("Cast", ["in_v_f32"], ["in_v"], to=TensorProto.BFLOAT16))
                    inputs.append(helper.make_tensor_value_info("in_k_f32", TensorProto.FLOAT, [None, k]))
                    inputs.append(helper.make_tensor_value_info("in_v_f32", TensorProto.FLOAT, [None, k]))
                raw_outs = ["q_raw", "kv_cat", "r_raw", "gate_raw", "sink_raw", "kvd_3d"]
                nodes.append(
                    helper.make_node(
                        "PackedAttentionProjection",
                        ["in_q", in_k_name, in_v_name, "wq", "wk", "wv", "wr", "wgate", "wsink", "kc", "vc"],
                        raw_outs,
                        domain="com.microsoft",
                        K=k,
                        N_q=n_q,
                        N_kv=n_kv,
                        N_r=n_r,
                        N_gate=n_gate,
                        N_sink=n_sink,
                        wq_packed_type=wtypes[0],
                        wk_packed_type=wtypes[1],
                        wv_packed_type=wtypes[2],
                        wr_packed_type=wtypes[3],
                        wgate_packed_type=wtypes[4],
                        wsink_packed_type=wtypes[5],
                    )
                )
                f32_outs = []
                for ro in raw_outs:
                    fo = f"{ro}_f32"
                    f32_outs.append(fo)
                    nodes.append(helper.make_node("Cast", [ro], [fo], to=TensorProto.FLOAT))
                inits = [
                    numpy_helper.from_array(wq, name="wq"),
                    numpy_helper.from_array(wk, name="wk"),
                    numpy_helper.from_array(wv, name="wv"),
                    numpy_helper.from_array(wr, name="wr"),
                    numpy_helper.from_array(wgate, name="wgate"),
                    numpy_helper.from_array(wsink, name="wsink"),
                    helper.make_tensor("kc", TensorProto.BFLOAT16, [32, k], k_conv_u16.tobytes(), raw=True),
                    helper.make_tensor("vc", TensorProto.BFLOAT16, [32, k], v_conv_u16.tobytes(), raw=True),
                ]
                model = helper.make_model(
                    helper.make_graph(
                        nodes,
                        "inkling_attn_proj_prefill_test",
                        inputs,
                        [helper.make_tensor_value_info(fo, TensorProto.FLOAT, None) for fo in f32_outs],
                        initializer=inits,
                    ),
                    opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
                )
                sess = _create_session(model, "CUDAExecutionProvider")
                m = 20
                xq = rng.normal(0.0, 0.3, size=(m, k)).astype(np.float32)
                xk = xq if same_qkv else rng.normal(0.0, 0.3, size=(m, k)).astype(np.float32)
                xv = xq if same_qkv else rng.normal(0.0, 0.3, size=(m, k)).astype(np.float32)
                feed_pf = {"in_q_f32": xq} if same_qkv else {"in_q_f32": xq, "in_k_f32": xk, "in_v_f32": xv}
                got_pf = sess.run(None, feed_pf)
                chunks = [[] for _ in raw_outs]
                for s in range(0, m, 8):
                    feed_s = (
                        {"in_q_f32": xq[s : s + 8]}
                        if same_qkv
                        else {"in_q_f32": xq[s : s + 8], "in_k_f32": xk[s : s + 8], "in_v_f32": xv[s : s + 8]}
                    )
                    res_s = sess.run(None, feed_s)
                    for idx, arr in enumerate(res_s):
                        chunks[idx].append(arr)
                for idx in range(len(raw_outs)):
                    ref = np.concatenate(chunks[idx], axis=0)
                    np.testing.assert_allclose(got_pf[idx], ref, rtol=1.5e-2, atol=1.5e-2)

    def test_exl3_moe_prefill_64_route_tiles_parity(self):
        """Verify 64-route EXL3 prefill kernels (total_routes >= 2048) match the FP32 reference."""
        rng = np.random.default_rng(202614)
        (gate, up, down), (gate_w, up_w, down_w) = self._banks(rng, (2.5, 4))
        types = (_exl3_type(2.5), _exl3_type(4))
        for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
            model = _exl3_moe_model(
                self.num_experts,
                self.hidden,
                self.inter,
                8,
                dtype,
                types,
                (gate.shape[2], down.shape[2]),
                initializers=(gate, up, down),
            )
            sess = _create_session(model, "CUDAExecutionProvider")
            # top_k = 8 routes every row to all 8 experts, so m * 8 >= 2048 routes selects the 64-route kernels. Each
            # expert's last tile holds m % 64 routes: 44 needs both 32-route reduction passes, 24 needs only the first.
            for m in (300, 280):
                with self.subTest(dtype=dtype, m=m):
                    x = rng.normal(0.0, 0.3, size=(m, self.hidden)).astype(np.float32)
                    logits = rng.normal(0.0, 1.0, size=(m, self.num_experts)).astype(np.float32)
                    got = sess.run(None, {"X_f32": x, "R_f32": logits})[0]
                    self._check(got, _exl3_moe_reference(x, logits, gate_w, up_w, down_w, 8, dtype))

    def test_trellis_moe_prefill_fc2_pipe_single_tile_batches(self):
        # A staging budget below one tile makes the FC2 prefill pipe run each 64-route tile in its own batch.
        _run_trellis_tests_in_subprocess(
            (
                "TestExl3MoEPacked.test_exl3_moe_prefill_64_route_tiles_parity",
                "TestCptcPackedOps.test_cptc_moe_decode_and_prefill_swiglu_and_situ",
            ),
            {"ORT_MOE_TRELLIS_PREFILL_STAGING_BYTES": "1"},
        )

    def test_exl3_moe_split_fc1_bf16_decode_parity(self):
        """BF16 EXL3 decode with hidden >= inter selects the split FC1 kernels; compare them with the fused kernel."""
        output_path = os.environ.get("_ORT_TRELLIS_TEST_OUTPUT")
        if output_path is None:
            results = {}
            with tempfile.TemporaryDirectory() as work_dir:
                for value in ("0", "1"):
                    path = os.path.join(work_dir, f"{value}.npz")
                    _run_trellis_tests_in_subprocess(
                        (f"{type(self).__name__}.{self._testMethodName}",),
                        {"ORT_MOE_TRELLIS_SPLIT_FC1": value, "_ORT_TRELLIS_TEST_OUTPUT": path},
                    )
                    with np.load(path) as outputs:
                        results[value] = {key: outputs[key] for key in outputs.files}
            fused, split = results["0"], results["1"]
            self.assertEqual(fused.keys(), split.keys())
            for case in fused:
                with self.subTest(case=case):
                    np.testing.assert_allclose(split[case], fused[case], rtol=1e-2, atol=1e-3)
            return

        rng = np.random.default_rng(202617)
        hidden, inter, gu_scale = 512, 256, 0.5
        results = {}
        for rate_idx, rates in enumerate(((2.5, 4), (3, 2.5))):
            gate, gate_w = _make_exl3_moe_bank(rng, self.num_experts, rates[0], hidden, inter)
            up, up_w = _make_exl3_moe_bank(rng, self.num_experts, rates[0], hidden, inter)
            down, down_w = _make_exl3_moe_bank(rng, self.num_experts, rates[1], inter, hidden)
            model = _exl3_moe_model(
                self.num_experts,
                hidden,
                inter,
                self.top_k,
                TensorProto.BFLOAT16,
                (_exl3_type(rates[0]), _exl3_type(rates[1])),
                (gate.shape[2], down.shape[2]),
                initializers=(gate, up, down),
            )
            moe_node = next(node for node in model.graph.node if node.op_type == "MoEPacked")
            moe_node.input.extend(["", "GUScale"])
            model.graph.input.append(helper.make_tensor_value_info("GUScale", TensorProto.FLOAT, [self.num_experts]))
            sess = _create_session(model, "CUDAExecutionProvider")
            # Fewer than 256 routes stay on the decode kernels; these row counts leave partial route tiles.
            for rows in (1, 3, 17):
                with self.subTest(rates=rates, rows=rows):
                    x = rng.normal(0.0, 0.3, size=(rows, hidden)).astype(np.float32)
                    logits = rng.normal(0.0, 1.0, size=(rows, self.num_experts)).astype(np.float32)
                    feeds = {
                        "X_f32": x,
                        "R_f32": logits,
                        "GUScale": np.full(self.num_experts, gu_scale, dtype=np.float32),
                    }
                    got = sess.run(None, feeds)[0]
                    ref = _exl3_moe_reference(
                        x, logits, gate_w * gu_scale, up_w * gu_scale, down_w, self.top_k, TensorProto.BFLOAT16
                    )
                    self._check(got, ref)
                    results[f"r{rate_idx}_{rows}"] = got
        np.savez(output_path, **results)

    def test_trellis_moe_prefill_128_route_tiles_without_pipe(self):
        # The dispatch switches are cached at first use, so test the non-pipelined tiles in a fresh process. The CPTC
        # test covers full and partial 128-route tiles with fractional rates, SwiGLU and SiTU.
        _run_trellis_tests_in_subprocess(
            (
                "TestExl3MoEPacked.test_exl3_moe_prefill_64_route_tiles_parity",
                "TestCptcPackedOps.test_cptc_moe_decode_and_prefill_swiglu_and_situ",
            ),
            {
                "ORT_MOE_EXL3_PREFILL_PIPE": "0",
                "ORT_MOE_CPTC_PREFILL_PIPE": "0",
                "ORT_MOE_PACKED_PREFILL_TILE64_MIN_ROUTES": "2048",
                "ORT_MOE_TRELLIS_PREFILL_128_MIN_ROUTES": "2048",
            },
        )

    def test_rel_paged_attention_fp16_kv_cp_async_parity(self):
        self._check_rel_paged_attention_kv_prefill_parity(TensorProto.FLOAT16, np.float16)

    def test_rel_paged_attention_bf16_kv_prefill_parity(self):
        self._check_rel_paged_attention_kv_prefill_parity(TensorProto.BFLOAT16, np.uint16)

    def test_rel_paged_attention_int8_kv_prefill_parity(self):
        self._check_rel_paged_attention_kv_prefill_parity(TensorProto.INT8, np.int8)

    def _check_rel_paged_attention_kv_prefill_parity(self, kv_proto, kv_np_dtype):
        rng = np.random.default_rng(202615)
        int8_cache = kv_proto == TensorProto.INT8

        def run_seq(kv_proto, kv_np_dtype, block_size, chunks):
            inputs = [
                helper.make_tensor_value_info("q_f32", TensorProto.FLOAT, ["T", 3072]),
                helper.make_tensor_value_info("kv_f32", TensorProto.FLOAT, ["T", 2048]),
                helper.make_tensor_value_info("kc_in", kv_proto, ["B", block_size, 8, 128]),
                helper.make_tensor_value_info("vc_in", kv_proto, ["B", block_size, 8, 128]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, ["bs1"]),
                helper.make_tensor_value_info("past", TensorProto.INT32, ["bs"]),
                helper.make_tensor_value_info("bt", TensorProto.INT32, ["bs", "mb"]),
                helper.make_tensor_value_info("sink_f32", TensorProto.FLOAT, ["T", 24]),
                helper.make_tensor_value_info("meta", TensorProto.INT32, [3]),
                helper.make_tensor_value_info("r_f32", TensorProto.FLOAT, ["T", 384]),
                helper.make_tensor_value_info("rb", TensorProto.FLOAT, [16, 1024]),
                helper.make_tensor_value_info("gate_f32", TensorProto.FLOAT, ["T", 3072]),
                helper.make_tensor_value_info("qcs", TensorProto.FLOAT, [24, 128]),
                helper.make_tensor_value_info("rcs", TensorProto.FLOAT, [24, 16]),
                helper.make_tensor_value_info("pos", TensorProto.INT64, ["T"]),
            ]
            if int8_cache:
                inputs.extend(helper.make_tensor_value_info(name, TensorProto.FLOAT, [8, 128]) for name in ("ks", "vs"))
            nodes = [
                helper.make_node("Cast", ["q_f32"], ["q"], to=TensorProto.BFLOAT16),
                helper.make_node("Cast", ["kv_f32"], ["kv"], to=TensorProto.BFLOAT16),
                helper.make_node("Cast", ["sink_f32"], ["sink"], to=TensorProto.BFLOAT16),
                helper.make_node("Cast", ["r_f32"], ["r"], to=TensorProto.BFLOAT16),
                helper.make_node("Cast", ["gate_f32"], ["gate"], to=TensorProto.BFLOAT16),
                helper.make_node(
                    "PagedAttention",
                    [
                        "q",
                        "kv",
                        "",
                        "kc_in",
                        "vc_in",
                        "cu",
                        "past",
                        "bt",
                        "",
                        "",
                        "",
                        "sink",
                        "",
                        "",
                        "ks" if int8_cache else "",
                        "vs" if int8_cache else "",
                        "meta",
                        "r",
                        "rb",
                        "gate",
                        "qcs",
                        "rcs",
                        "pos",
                    ],
                    ["out_bf16", "kc_out", "vc_out"],
                    domain="com.microsoft",
                    num_heads=24,
                    kv_num_heads=8,
                    local_window_size=-1,
                    is_causal=1,
                    do_rotary=0,
                    qk_norm_epsilon=1e-6,
                    k_quant_type="PER_CHANNEL" if int8_cache else "NONE",
                    v_quant_type="PER_CHANNEL" if int8_cache else "NONE",
                    qk_clip=22.6274,
                    rel_clip=8.0,
                    v_rms_norm=1,
                    log_scale_floor=8192.0,
                    log_scale_alpha=0.1,
                ),
                helper.make_node("Cast", ["out_bf16"], ["out_f32"], to=TensorProto.FLOAT),
            ]
            outputs = [
                helper.make_tensor_value_info("out_f32", TensorProto.FLOAT, ["T", 3072]),
                helper.make_tensor_value_info("kc_out", kv_proto, ["B", block_size, 8, 128]),
                helper.make_tensor_value_info("vc_out", kv_proto, ["B", block_size, 8, 128]),
            ]
            model = helper.make_model(
                helper.make_graph(nodes, "rel_pa_cp_async_test", inputs, outputs),
                opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
            )
            from test_gguf_packed_ops import _CudaDriverBuffer  # noqa: PLC0415

            sess = _create_session(model, "CUDAExecutionProvider")
            mem_infos = sess.get_input_memory_infos()
            dev_id = mem_infos[0].device_id if mem_infos else 0
            tot = sum(chunks)
            n_blks = max(4, (tot + block_size - 1) // block_size + 1)
            kv_shape = (n_blks, block_size, 8, 128)
            kv_zero_u8 = np.zeros(kv_shape, dtype=kv_np_dtype).view(np.uint8).ravel()
            kc_buf = _CudaDriverBuffer(kv_zero_u8.nbytes, dev_id)
            vc_buf = _CudaDriverBuffer(kv_zero_u8.nbytes, dev_id)
            kc_buf.copy_from_numpy(kv_zero_u8)
            vc_buf.copy_from_numpy(kv_zero_u8)
            _CudaDriverBuffer.sync()
            bt = np.arange(n_blks, dtype=np.int32).reshape(1, n_blks)
            outs = []
            past = 0
            for qlen in chunks:
                io = sess.io_binding()
                for nm, arr in (
                    ("q_f32", q_all[past : past + qlen]),
                    ("kv_f32", kv_all[past : past + qlen]),
                    ("sink_f32", sink_all[past : past + qlen]),
                    ("r_f32", r_all[past : past + qlen]),
                    ("rb", rb_all),
                    ("gate_f32", gate_all[past : past + qlen]),
                    ("qcs", qcs_all),
                    ("rcs", rcs_all),
                ):
                    io.bind_cpu_input(nm, arr)
                if int8_cache:
                    io.bind_cpu_input("ks", np.full((8, 128), 0.02, dtype=np.float32))
                    io.bind_cpu_input("vs", np.full((8, 128), 0.02, dtype=np.float32))
                io.bind_input("kc_in", "cuda", dev_id, kv_proto, kv_shape, kc_buf.data_ptr())
                io.bind_input("vc_in", "cuda", dev_id, kv_proto, kv_shape, vc_buf.data_ptr())
                io.bind_cpu_input("cu", np.array([0, qlen], dtype=np.int32))
                io.bind_cpu_input("past", np.array([past], dtype=np.int32))
                io.bind_cpu_input("bt", bt)
                io.bind_cpu_input("meta", np.array([qlen, past + qlen, 1], dtype=np.int32))
                io.bind_cpu_input("pos", np.arange(past, past + qlen, dtype=np.int64))
                io.bind_output("out_f32", "cpu")
                io.bind_output("kc_out", "cuda", dev_id, kv_proto, kv_shape, kc_buf.data_ptr())
                io.bind_output("vc_out", "cuda", dev_id, kv_proto, kv_shape, vc_buf.data_ptr())
                sess.run_with_iobinding(io)
                _CudaDriverBuffer.sync()
                outs.append(io.get_outputs()[0].numpy())
                past += qlen
            return np.concatenate(outs, axis=0)

        tot_max = 265
        q_all = rng.normal(0.0, 0.5, size=(tot_max, 3072)).astype(np.float32)
        kv_all = rng.normal(0.0, 0.5, size=(tot_max, 2048)).astype(np.float32)
        sink_all = rng.normal(0.0, 0.2, size=(tot_max, 24)).astype(np.float32)
        r_all = rng.normal(0.0, 0.5, size=(tot_max, 384)).astype(np.float32)
        gate_all = rng.normal(0.0, 0.5, size=(tot_max, 3072)).astype(np.float32)
        rb_all = rng.normal(0.0, 0.1, size=(16, 1024)).astype(np.float32)
        qcs_all = np.ones((24, 128), dtype=np.float32)
        rcs_all = np.ones((24, 16), dtype=np.float32)

        for chunks in ([96, 8, 1], [256, 8, 1]):
            with self.subTest(chunks=chunks):
                out_async = run_seq(kv_proto, kv_np_dtype, 256, chunks)
                out_sync = run_seq(kv_proto, kv_np_dtype, 16, chunks)
                self.assertTrue(np.all(np.isfinite(out_async)))
                self.assertGreater(float(np.max(np.abs(out_async))), 0.0)
                if int8_cache:
                    # INT8 decode already differs by one BF16 output ULP across block sizes.
                    np.testing.assert_array_max_ulp(out_async, out_sync, maxulp=2**16, dtype=np.float32)
                else:
                    np.testing.assert_array_equal(out_async, out_sync)
                scalar_chunks = [32] * (chunks[0] // 32) + chunks[1:]
                out_scalar_bias = run_seq(kv_proto, kv_np_dtype, 256, scalar_chunks)
                np.testing.assert_allclose(out_async, out_scalar_bias, rtol=1e-2, atol=5e-3)


CPTC_A0 = 0x9282
CPTC_A1 = 0xA981
CPTC_TABLE_DOWN = np.array(
    [
        -124,
        -110,
        -100,
        -94,
        -89,
        -85,
        -81,
        -78,
        -75,
        -73,
        -70,
        -68,
        -66,
        -64,
        -62,
        -60,
        -58,
        -57,
        -55,
        -53,
        -52,
        -50,
        -49,
        -47,
        -46,
        -45,
        -43,
        -42,
        -41,
        -39,
        -38,
        -37,
        -36,
        -35,
        -33,
        -32,
        -31,
        -30,
        -29,
        -28,
        -26,
        -25,
        -24,
        -23,
        -22,
        -21,
        -20,
        -19,
        -17,
        -16,
        -15,
        -14,
        -13,
        -12,
        -11,
        -10,
        -8,
        -7,
        -6,
        -5,
        -4,
        -2,
        -1,
        0,
    ],
    dtype=np.int8,
)
CPTC_TABLE_FULL = np.concatenate([CPTC_TABLE_DOWN, -CPTC_TABLE_DOWN[:-1][::-1]])


def _cptc_type(rate: float) -> int:
    if rate == 2.5:
        return 139
    if rate == 3.5:
        return 140
    return 130 + int(rate)


def _decode_cptc_reference(codes: np.ndarray, rate: float, k: int, n: int) -> np.ndarray:
    """Bit-by-bit ring reference for INT8-table CPTC (a0=0x9282, a1=0xA981, Q=6 mirrored table, scale=32)."""
    words = np.ascontiguousarray(codes).ravel().view(np.uint32).reshape(-1, int(8 * rate))
    ring = np.unpackbits(words.astype(">u4").view(np.uint8).reshape(len(words), -1), axis=1)
    steps = np.full(256, int(rate), dtype=np.int64)
    if rate % 1:
        steps[1::2] += 1
    ends = np.cumsum(steps)
    positions = (ends[:, None] - 16 + np.arange(16)) % int(256 * rate)
    state = (ring[:, positions].astype(np.uint64) * (1 << np.arange(15, -1, -1)).astype(np.uint64)).sum(axis=-1)
    idx = (((state * np.uint64(CPTC_A0)) & np.uint64(0xFFFF)) >> np.uint64(10)) + (
        ((state * np.uint64(CPTC_A1)) & np.uint64(0xFFFF)) >> np.uint64(10)
    )
    values = CPTC_TABLE_FULL[idx].astype(np.float32) * np.float32(1.0 / 32.0)
    p = np.arange(256)
    lane, j = p // 8, p % 8
    col = (lane % 4) * 2 + (j & 1) + 8 * ((j >> 1) & 1)
    row = lane // 4 + 8 * ((j >> 2) & 1)
    tiles = np.empty_like(values)
    tiles[:, col * 16 + row] = values
    return tiles.reshape(k // 16, n // 16, 16, 16).transpose(0, 2, 1, 3).reshape(k, n)


def _decode_cptc_reference_chunked(codes: np.ndarray, rate: float, k: int, n: int, k_chunk: int = 256) -> np.ndarray:
    """Decode large (k, n) CPTC weights in contiguous k-tile chunks to keep reference memory bounded."""
    tile_bytes = int(256 * rate / 8)
    packed_k = np.ascontiguousarray(codes).ravel().reshape(k // 16, (n // 16) * tile_bytes)
    out = np.empty((k, n), dtype=np.float32)
    for k0 in range(0, k, k_chunk):
        kc = min(k_chunk, k - k0)
        sub = packed_k[k0 // 16 : (k0 + kc) // 16]
        out[k0 : k0 + kc] = _decode_cptc_reference(sub, rate, kc, n)
    return out


@functools.cache
def _cuda_sm_count() -> int:
    """Query multiprocessor count of CUDA device 0 (fallback 48 if cudart is unavailable)."""
    import ctypes  # noqa: PLC0415
    import glob  # noqa: PLC0415

    candidates = ["cudart64_13.dll", "cudart64_12.dll", "libcudart.so"]
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates = sorted(glob.glob(os.path.join(cuda_path, "bin", "cudart64_*.dll")), reverse=True) + candidates
    for lib_name in candidates:
        try:
            lib = ctypes.CDLL(lib_name)
            val = ctypes.c_int(0)
            if lib.cudaDeviceGetAttribute(ctypes.byref(val), ctypes.c_int(16), ctypes.c_int(0)) == 0 and val.value > 0:
                return int(val.value)
        except OSError:
            continue
    return 48


def _make_cptc_moe_bank(rng, num_experts: int, rate: float, k: int, n: int):
    row_bytes = _exl3_moe_slab_row_bytes(rate, k, n)
    trellis_bytes = n * int(k * rate / 8)
    slabs = np.zeros((num_experts, n * row_bytes), dtype=np.uint8)
    dense = np.empty((num_experts, n, k), dtype=np.float32)
    for e in range(num_experts):
        codes = rng.integers(0, 256, size=trellis_bytes, dtype=np.uint8)
        suh = rng.choice([-1.0, 1.0], k).astype(np.float16)
        svh = rng.uniform(0.02, 0.05, n).astype(np.float16)
        slabs[e, :trellis_bytes] = codes
        slabs[e, trellis_bytes : trellis_bytes + 2 * k] = suh.view(np.uint8)
        slabs[e, trellis_bytes + 2 * k : trellis_bytes + 2 * k + 2 * n] = svh.view(np.uint8)
        w = _decode_cptc_reference(codes, rate, k, n)
        eye = np.eye(k, dtype=np.float32)
        dense[e] = (_fwht_blocks(_fwht_blocks(eye * suh.astype(np.float32), 128) @ w, 128) * svh.astype(np.float32)).T
    return slabs.reshape(num_experts, n, row_bytes), dense


def _cptc_moe_model(
    num_experts,
    hidden,
    inter,
    top_k,
    dtype,
    types,
    row_bytes,
    initializers=None,
    activation_type="swiglu",
    relu2_softcap=0.0,
):
    relu2 = activation_type == "relu2"
    attrs = {
        "k": top_k,
        "normalize_routing_weights": 1,
        "activation_type": activation_type,
        "gate_type": types[0],
        "up_type": types[0],
        "down_type": types[1],
    }
    if activation_type == "situ":
        attrs["situ_beta"] = 4.0
        attrs["situ_linear_beta"] = 25.0
    if relu2_softcap > 0.0:
        attrs["relu2_softcap"] = relu2_softcap
    nodes = [
        helper.make_node("Cast", ["X_f32"], ["X"], to=dtype),
        helper.make_node("Cast", ["R_f32"], ["R"], to=dtype),
        helper.make_node(
            "MoEPacked", ["X", "R", "G", "" if relu2 else "U", "D"], ["Y"], domain="com.microsoft", **attrs
        ),
        helper.make_node("Cast", ["Y"], ["Y_f32"], to=TensorProto.FLOAT),
    ]
    inputs = [
        helper.make_tensor_value_info("X_f32", TensorProto.FLOAT, ["M", hidden]),
        helper.make_tensor_value_info("R_f32", TensorProto.FLOAT, ["M", num_experts]),
    ]
    if initializers is None:
        inputs += [
            helper.make_tensor_value_info("G", TensorProto.UINT8, [num_experts, inter, row_bytes[0]]),
            helper.make_tensor_value_info("U", TensorProto.UINT8, [num_experts, inter, row_bytes[0]]),
            helper.make_tensor_value_info("D", TensorProto.UINT8, [num_experts, hidden, row_bytes[1]]),
        ]
        if relu2:
            del inputs[3]
    graph = helper.make_graph(
        nodes, "cptc_moe_test", inputs, [helper.make_tensor_value_info("Y_f32", TensorProto.FLOAT, ["M", hidden])]
    )
    if initializers is not None:
        from onnx import numpy_helper  # noqa: PLC0415

        graph.initializer.extend(numpy_helper.from_array(a, name=nm) for nm, a in zip("GUD", initializers, strict=True))
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )


def _cptc_moe_reference(x, logits, gate, up, down, top_k, dtype, activation_type="swiglu", relu2_softcap=0.0):
    x = _round_activation(x, dtype)
    logits = _round_activation(logits, dtype)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    experts = np.argsort(-logits, axis=1, kind="stable")[:, :top_k]
    scales = np.take_along_axis(probs, experts, axis=1)
    scales /= scales.sum(axis=1, keepdims=True)
    out = np.zeros_like(x)
    for r in range(x.shape[0]):
        for rank, e in enumerate(experts[r]):
            g = _round_activation(x[r] @ gate[e].T, dtype)
            if activation_type == "relu2":
                if relu2_softcap > 0.0:
                    g = relu2_softcap * np.tanh(g / relu2_softcap)
                act = _round_activation(np.maximum(g, 0.0) ** 2, dtype)
                out[r] += scales[r, rank] * _round_activation(act @ down[e].T, dtype)
                continue
            u = _round_activation(x[r] @ up[e].T, dtype)
            if activation_type == "situ":
                sig = 1.0 / (1.0 + np.exp(-g))
                g_act = (4.0 * np.tanh(g / 4.0)) * sig
                u_act = 25.0 * np.tanh(u / 25.0)
                act = _round_activation(g_act * u_act, dtype)
            elif activation_type == "relu2":
                act = _round_activation(np.maximum(g, 0.0) ** 2, dtype)
            else:
                act = _round_activation(u * (g / (1.0 + np.exp(-g))), dtype)
            out[r] += scales[r, rank] * _round_activation(act @ down[e].T, dtype)
    return _round_activation(out, dtype)


def _cptc_cpu_cold_outputs(seed: int, all_resident: bool):
    """Outputs of a small CPTC MoEPacked offload session for two fixed inputs. With all_resident the experts run on the
    GPU, otherwise every expert runs on the CPU. The second input has a NaN in row 0 and an inf in row 2."""
    _ensure_cuda_plugin()
    rng = np.random.default_rng(seed)
    num_experts, hidden, inter, top_k = (
        TestCptcPackedOps.num_experts,
        TestCptcPackedOps.hidden,
        TestCptcPackedOps.inter,
        TestCptcPackedOps.top_k,
    )
    raw = (
        _make_cptc_moe_bank(rng, num_experts, 4, hidden, inter)[0],
        _make_cptc_moe_bank(rng, num_experts, 4, hidden, inter)[0],
        _make_cptc_moe_bank(rng, num_experts, 4, inter, hidden)[0],
    )
    model = _cptc_moe_model(
        num_experts,
        hidden,
        inter,
        top_k,
        TensorProto.FLOAT16,
        (_cptc_type(4), _cptc_type(4)),
        (raw[0].shape[2], raw[2].shape[2]),
        initializers=raw,
    )
    slot_bytes = sum(r[0].nbytes for r in raw)
    so = ort.SessionOptions()
    so.add_session_config_entry("session.moe.offload.mode", "required")
    so.add_session_config_entry("session.moe.offload.placement", "adaptive")
    so.add_session_config_entry("session.moe.offload.cpu_execution", "auto")
    so.add_session_config_entry("session.moe.offload.async_max_tokens", "16")
    resident = num_experts if all_resident else 0
    so.add_session_config_entry("session.moe.offload.device_expert_bytes", str(resident * slot_bytes + 4096))
    sess = ort.InferenceSession(model.SerializeToString(), sess_options=so, providers=["CUDAExecutionProvider"])
    x = rng.normal(0, 0.4, (3, hidden)).astype(np.float32)
    logits = rng.normal(0, 1, (3, num_experts)).astype(np.float32)
    x_bad = x.copy()
    x_bad[0, 5] = np.nan
    x_bad[2, 200] = np.inf
    return [sess.run(None, {"X_f32": v, "R_f32": logits})[0] for v in (x, x_bad)]


def _cptc_var_bits_code(rate: float) -> int:
    if rate == 2.5:
        return 9
    if rate == 3.5:
        return 10
    return int(rate)


def _pack_cptc_var(slabs, rates, k: int, n: int) -> np.ndarray:
    """Packs per-expert CPTC slabs into a kPackedTypeCptcInt8Var (141) container: a 24-byte header, a 16-byte entry
    per expert, then the slabs from a 64-byte aligned data start."""
    raw_hdr = 24 + len(slabs) * 16
    data_start = (raw_hdr + 63) & ~63
    pos = data_start
    tbl = bytearray()
    chunks = []
    for s, r in zip(slabs, rates, strict=True):
        flat = np.ascontiguousarray(s, dtype=np.uint8).ravel()
        tbl.extend(struct.pack("<QIBBH", pos, flat.size, _cptc_type(r), _cptc_var_bits_code(r), 0))
        chunks.append(flat)
        pos += flat.size
    buf = np.zeros((pos,), dtype=np.uint8)
    buf[:24] = np.frombuffer(struct.pack("<6I", 0x56545043, 1, len(slabs), n, k, 0), dtype=np.uint8)
    buf[24 : 24 + len(tbl)] = np.frombuffer(tbl, dtype=np.uint8)
    cur = data_start
    for ch in chunks:
        buf[cur : cur + ch.size] = ch
        cur += ch.size
    return buf


def _make_cptc_var_banks(rng, hidden: int, inter: int, fc1_rates, fc2_rates):
    """Returns the (G, U, D) variable-rate containers and the dense (gate, up, down) reference weights."""
    slabs = ([], [], [])
    dense = ([], [], [])
    for r1, r2 in zip(fc1_rates, fc2_rates, strict=True):
        for i, (rate, k, n) in enumerate(((r1, hidden, inter), (r1, hidden, inter), (r2, inter, hidden))):
            s, w = _make_cptc_moe_bank(rng, 1, rate, k, n)
            slabs[i].append(s[0])
            dense[i].append(w[0])
    containers = (
        _pack_cptc_var(slabs[0], fc1_rates, hidden, inter),
        _pack_cptc_var(slabs[1], fc1_rates, hidden, inter),
        _pack_cptc_var(slabs[2], fc2_rates, inter, hidden),
    )
    return containers, tuple(np.stack(d) for d in dense)


def _cptc_var_moe_model(num_experts, hidden, top_k, dtype, initializers=None, activation_type="swiglu"):
    # relu2 experts have a single FC1 projection, so the up input is omitted.
    names = "GD" if activation_type == "relu2" else "GUD"
    inputs = [
        helper.make_tensor_value_info("X_f32", TensorProto.FLOAT, [None, hidden]),
        helper.make_tensor_value_info("R_f32", TensorProto.FLOAT, [None, num_experts]),
    ]
    inits = []
    if initializers is not None:
        inits = [onnx.numpy_helper.from_array(a, nm) for nm, a in zip(names, initializers, strict=True)]
    else:
        inputs.extend(helper.make_tensor_value_info(nm, TensorProto.UINT8, [None]) for nm in names)
    type_attrs = {"gate_type": 141, "down_type": 141}
    if activation_type != "relu2":
        type_attrs["up_type"] = 141
    nodes = [
        helper.make_node("Cast", ["X_f32"], ["X"], to=dtype),
        helper.make_node("Cast", ["R_f32"], ["R"], to=dtype),
        helper.make_node(
            "MoEPacked",
            ["X", "R", "G", "U" if "U" in names else "", "D"],
            ["Y"],
            domain="com.microsoft",
            k=top_k,
            normalize_routing_weights=1,
            activation_type=activation_type,
            **type_attrs,
        ),
        helper.make_node("Cast", ["Y"], ["Y_f32"], to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "cptc_var_moe",
        inputs,
        [helper.make_tensor_value_info("Y_f32", TensorProto.FLOAT, [None, hidden])],
        inits,
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )


def _cptc_var_promotion_run(seed: int):
    """Decode replays of a variable-rate CPTC offload layer with more than 16 resident slots of mixed capacity under
    CUDA graphs, routing each step to a different pair of cold experts so that background promotions copy experts of
    other bitrates into the slots of colder resident experts. Prints the worst relative RMS error over the replays."""
    from test_gguf_packed_ops import _CudaDriverBuffer  # noqa: PLC0415

    _ensure_cuda_plugin()
    rng = np.random.default_rng(seed)
    num_experts, hidden, inter, top_k, m = 32, 256, 384, 2, 2
    # The first experts start resident (no popularity file), so their bitrates set the slot capacities. The cold experts
    # 24..31 mix rates that fit only the wider slots (5 or 6 bits) with rates that fit most slots.
    fc1_rates = [6, 1, 2, 5, 2.5, 1, 6, 2, 3, 1, 5, 2, 1, 6, 2, 1, 3.5, 1, 5, 2, 1, 6, 2, 1, 5, 2, 4, 2.5, 6, 3, 4, 3.5]
    fc2_rates = [5, 2, 1, 6, 2, 1, 5, 2, 3, 1, 6, 1, 2, 5, 1, 2, 3, 1, 6, 1, 2, 5, 1, 2, 4, 3, 5, 2, 6, 2.5, 4, 3]
    containers, dense = _make_cptc_var_banks(rng, hidden, inter, fc1_rates, fc2_rates)
    # Admission budgets 22 layer-average slots. The first resident experts are narrower than the average, so about 22
    # slots stay resident (eviction needs more than 16) and slots 16 and up are the eviction candidates.
    avg_slot_bytes = sum(c.size for c in containers) // num_experts
    dtype = TensorProto.FLOAT16
    model = _cptc_var_moe_model(num_experts, hidden, top_k, dtype, containers)
    so = ort.SessionOptions()
    so.add_session_config_entry("session.moe.offload.mode", "required")
    so.add_session_config_entry("session.moe.offload.placement", "adaptive")
    so.add_session_config_entry("session.moe.offload.cpu_execution", "auto")
    so.add_session_config_entry("session.moe.offload.async_max_tokens", "16")
    so.add_session_config_entry("session.moe.offload.device_expert_bytes", str(22 * avg_slot_bytes + 4096))
    sess = ort.InferenceSession(
        model.SerializeToString(),
        sess_options=so,
        providers=[("CUDAExecutionProvider", {"enable_cuda_graph": "1"})],
    )
    dev_id = sess.get_input_memory_infos()[0].device_id
    x_dev = _CudaDriverBuffer(m * hidden * 4, dev_id)
    r_dev = _CudaDriverBuffer(m * num_experts * 4, dev_id)
    y_dev = _CudaDriverBuffer(m * hidden * 4, dev_id)
    binding = sess.io_binding()
    binding.bind_input("X_f32", "cuda", dev_id, np.float32, (m, hidden), x_dev.data_ptr())
    binding.bind_input("R_f32", "cuda", dev_id, np.float32, (m, num_experts), r_dev.data_ptr())
    binding.bind_output("Y_f32", "cuda", dev_id, np.float32, (m, hidden), y_dev.data_ptr())
    worst = 0.0
    for step in range(48):
        x = rng.normal(0, 0.4, (m, hidden)).astype(np.float32)
        logits = rng.normal(-4, 0.5, (m, num_experts)).astype(np.float32)
        # Each step moves the hot pair over the cold experts, so the EMA keeps changing which experts are hot.
        for row in range(m):
            logits[row, 24 + (step // 4 + row) % 8] = 4.0
            logits[row, 24 + (step // 4 + row + 3) % 8] = 3.0
        x_dev.copy_from_numpy(x)
        r_dev.copy_from_numpy(logits)
        _CudaDriverBuffer.sync()
        sess.run_with_iobinding(binding)
        _CudaDriverBuffer.sync()
        got = y_dev.to_numpy_u8().view(np.float32).reshape(m, hidden)
        ref = _cptc_moe_reference(x, logits, *dense, top_k, dtype)
        err = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
        # max() keeps the previous value when given NaN, so record non-finite errors as inf to fail the parent check.
        worst = max(worst, err if np.isfinite(err) else float("inf"))
    del binding, sess
    print(f"CPTC_VAR_PROMO {worst}", flush=True)


class TestCptcPackedOps(unittest.TestCase):
    num_experts, hidden, inter, top_k = 8, 256, 384, 2
    rates = ((4, 4), (2.5, 3.5))

    # Runs the CPTC MoE with every expert on the CPU (offload, nothing resident) in a fresh process, so the CPU kernel's
    # ISA override (read once per process) takes effect. Prints the output of each input as base64 float32.
    _CPU_COLD_RUNNER = """
import base64, sys
import numpy as np
try:
    import torch  # noqa: F401  # as in the pytest parent (conftest.py), puts the CUDA runtime DLLs on the search path
except ImportError:
    pass
import test_trellis_packed_ops as t

outputs = t._cptc_cpu_cold_outputs(int(sys.argv[1]), sys.argv[2] == "1")
for out in outputs:
    print("CPTC_COLD", base64.b64encode(np.ascontiguousarray(out, dtype=np.float32).tobytes()).decode(), flush=True)
"""

    def setUp(self):
        if not os.environ.get("ORT_CUDA_PLUGIN_PATH") and "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("CUDAExecutionProvider is required")
        _ensure_cuda_plugin()

    def _banks(self, rng, rates):
        gate, gate_w = _make_cptc_moe_bank(rng, self.num_experts, rates[0], self.hidden, self.inter)
        up, up_w = _make_cptc_moe_bank(rng, self.num_experts, rates[0], self.hidden, self.inter)
        down, down_w = _make_cptc_moe_bank(rng, self.num_experts, rates[1], self.inter, self.hidden)
        return (gate, up, down), (gate_w, up_w, down_w)

    def test_cptc_gather_rejected(self):
        for pt in (131, 134, 139, 140):
            model = _build_trellis_gather_model(32, 128, 4, [], include_sides=False, packed_type=pt)
            with self.subTest(pt=pt), self.assertRaisesRegex(Exception, "unsupported packed_type"):
                _create_session(model, "CPUExecutionProvider")
            with self.subTest(pt=pt, ep="CUDA"), self.assertRaisesRegex(Exception, "unsupported packed_type"):
                _create_session(model, "CUDAExecutionProvider")

    def test_cptc_matmul_decode_prefill_bf16_and_f16(self):
        rng = np.random.default_rng(5150)
        k, n = 384, 256
        for rate in (1, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8):
            codes = rng.integers(0, 256, size=(n, int(k * rate / 8)), dtype=np.uint8)
            w = _decode_cptc_reference(codes, rate, k, n)
            pre = rng.choice([-1.0, 1.0], k).astype(np.float32)
            post = rng.uniform(0.01, 0.05, n).astype(np.float32)
            for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
                model = _build_trellis_matmul_model(
                    k,
                    n,
                    rate,
                    [1, 128, 1, 1, 128, 1, 0],
                    in_dtype=dtype,
                    out_dtype=TensorProto.FLOAT,
                    packed_type=_cptc_type(rate),
                )
                model.graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT
                model.graph.node[0].input[0] = "A_typed"
                model.graph.node.insert(0, helper.make_node("Cast", ["A"], ["A_typed"], to=dtype))
                sess = _create_session(model, "CUDAExecutionProvider")
                for rows in (1, 3, 8, 17, 32, 33, 48, 64, 160):
                    with self.subTest(rate=rate, dtype=dtype, rows=rows):
                        a = rng.normal(0, 0.2, (rows, k)).astype(np.float32)
                        typed = (
                            a.astype(np.float16).astype(np.float32)
                            if dtype == TensorProto.FLOAT16
                            else _bf16_u16_to_f32(_f32_to_bf16_u16(a))
                        )
                        ref = _fwht_blocks(_fwht_blocks(typed * pre, 128) @ w, 128) * post
                        got = sess.run(None, {"A": a, "B": codes, "PRE": pre, "POST": post})[0]
                        # Default decode (CptcImmaGemv) and prefill (CptcGemm) both use per-128-block INT8
                        # activation quantization + m16n8k32 IMMA.
                        rel_rms = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                        self.assertLess(rel_rms, 1.5e-2)

    def test_cptc_matmul_imma_on_and_off_backends_match_reference(self):
        # Run CPTC decode with ORT_CPTC_GEMV_IMMA=1 and =0 in separate processes, assert the dispatched backend
        # directly via CPTC_GEMV_DISPATCH, and validate both against the same reference with appropriate tolerances.
        mode = os.environ.get("_ORT_TEST_CPTC_IMMA_CHILD_MODE")
        if mode is None:
            for req_mode in ("1", "0"):
                env = os.environ.copy()
                env["_ORT_TEST_CPTC_IMMA_CHILD_MODE"] = req_mode
                env["ORT_CPTC_GEMV_IMMA"] = req_mode
                env["ORT_CPTC_GEMV_IMMA_LOG"] = "1"
                proc = subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "TestCptcPackedOps.test_cptc_matmul_imma_on_and_off_backends_match_reference",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                expected_tag = f"CPTC_GEMV_DISPATCH imma={req_mode}"
                unexpected_tag = f"CPTC_GEMV_DISPATCH imma={'0' if req_mode == '1' else '1'}"
                self.assertIn(expected_tag, proc.stderr)
                self.assertNotIn(unexpected_tag, proc.stderr)
            return

        rng = np.random.default_rng(5151)
        k, n = 384, 256
        for rate in (2, 3, 3.5, 4):
            codes = rng.integers(0, 256, size=(n, int(k * rate / 8)), dtype=np.uint8)
            w = _decode_cptc_reference(codes, rate, k, n)
            pre = rng.choice([-1.0, 1.0], k).astype(np.float32)
            post = rng.uniform(0.01, 0.05, n).astype(np.float32)
            for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
                model = _build_trellis_matmul_model(
                    k,
                    n,
                    rate,
                    [1, 128, 1, 1, 128, 1, 0],
                    in_dtype=dtype,
                    out_dtype=TensorProto.FLOAT,
                    packed_type=_cptc_type(rate),
                )
                model.graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT
                model.graph.node[0].input[0] = "A_typed"
                model.graph.node.insert(0, helper.make_node("Cast", ["A"], ["A_typed"], to=dtype))
                sess = _create_session(model, "CUDAExecutionProvider")
                for rows in (1, 8, 32):
                    with self.subTest(mode=mode, rate=rate, dtype=dtype, rows=rows):
                        a = rng.normal(0, 0.2, (rows, k)).astype(np.float32)
                        typed = (
                            a.astype(np.float16).astype(np.float32)
                            if dtype == TensorProto.FLOAT16
                            else _bf16_u16_to_f32(_f32_to_bf16_u16(a))
                        )
                        ref = _fwht_blocks(_fwht_blocks(typed * pre, 128) @ w, 128) * post
                        got = sess.run(None, {"A": a, "B": codes, "PRE": pre, "POST": post})[0]
                        if mode == "0":
                            rel_max = float(np.max(np.abs(got - ref))) / (float(np.max(np.abs(ref))) + 1e-6)
                            self.assertLess(rel_max, 3e-3)
                        else:
                            rel_rms = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                            self.assertLess(rel_rms, 1.5e-2)

    def test_cptc_matmul_tiny_bf16_activations(self):
        rng = np.random.default_rng(5155)
        k, n, rate = 128, 16, 3
        codes = rng.integers(0, 256, size=(n, k * rate // 8), dtype=np.uint8)
        weights = _decode_cptc_reference(codes, rate, k, n)
        model = _build_trellis_matmul_model(
            k,
            n,
            rate,
            [0, 128, 1, 0, 128, 1, 0],
            out_dtype=TensorProto.FLOAT,
            packed_type=_cptc_type(rate),
        )
        model.graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT
        model.graph.node[0].input[0] = "A_typed"
        model.graph.node.insert(0, helper.make_node("Cast", ["A"], ["A_typed"], to=TensorProto.BFLOAT16))
        sess = _create_session(model, "CUDAExecutionProvider")
        pre = np.ones(k, dtype=np.float32)
        post = np.full(n, 1e37, dtype=np.float32)

        for rows in (1, 3, 33):
            with self.subTest(rows=rows):
                a = np.zeros((rows, k), dtype=np.float32)
                # All values are exact on the INT8 grid, but 127 / amax does not fit in float.
                a[:, :3] = np.array([127, 31, -15], dtype=np.float32) * np.float32(2.0**-129)
                ref = (a * post[0]) @ weights
                got = sess.run(None, {"A": a, "B": codes, "PRE": pre, "POST": post})[0]
                np.testing.assert_allclose(got, ref, rtol=2e-5, atol=1e-6)

    def test_cptc_matmul_wide_prefill(self):
        rng = np.random.default_rng(5151)
        k, n, rows = 256, 4096, 1024
        for rate in (2.5, 3.5, 4, 6, 8):
            codes = rng.integers(0, 256, size=(n, int(k * rate / 8)), dtype=np.uint8)
            w = _decode_cptc_reference(codes, rate, k, n)
            pre = rng.choice([-1.0, 1.0], k).astype(np.float32)
            post = rng.uniform(0.01, 0.05, n).astype(np.float32)
            model = _build_trellis_matmul_model(
                k,
                n,
                rate,
                [1, 128, 1, 1, 128, 1, 0],
                in_dtype=TensorProto.FLOAT16,
                out_dtype=TensorProto.FLOAT,
                packed_type=_cptc_type(rate),
            )
            model.graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT
            model.graph.node[0].input[0] = "A_typed"
            model.graph.node.insert(0, helper.make_node("Cast", ["A"], ["A_typed"], to=TensorProto.FLOAT16))
            sess = _create_session(model, "CUDAExecutionProvider")
            with self.subTest(rate=rate):
                a = rng.normal(0, 0.2, (rows, k)).astype(np.float32)
                typed = a.astype(np.float16).astype(np.float32)
                ref = _fwht_blocks(_fwht_blocks(typed * pre, 128) @ w, 128) * post
                got = sess.run(None, {"A": a, "B": codes, "PRE": pre, "POST": post})[0]
                rel_rms = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                self.assertLess(rel_rms, 1.5e-2)

    def test_cptc_matmul_activations_and_softcap(self):
        rng = np.random.default_rng(5152)
        k, n, rate = 256, 128, 4
        desc = [1, 128, 1, 1, 128, 1, 0]
        codes = rng.integers(0, 256, size=(n, k * rate // 8), dtype=np.uint8)
        w = _decode_cptc_reference(codes, rate, k, n)
        pre = rng.choice([-1.0, 1.0], size=(k,)).astype(np.float32)
        post = rng.uniform(0.05, 0.2, size=(n,)).astype(np.float32)

        for act, softcap in (("none", 0.0), ("silu", 0.0), ("relu2", 0.0), ("none", 30.0)):
            model = _build_trellis_matmul_model(
                k,
                n,
                rate,
                desc,
                in_dtype=TensorProto.FLOAT16,
                out_dtype=TensorProto.FLOAT,
                activation_type=act,
                softcap=softcap,
                packed_type=_cptc_type(rate),
            )
            sess = _create_session(model, "CUDAExecutionProvider")
            for rows in (4, 64):
                with self.subTest(act=act, softcap=softcap, rows=rows):
                    a_f16 = rng.normal(0.0, 0.3, size=(rows, k)).astype(np.float16)
                    ref = _fwht_blocks(_fwht_blocks(a_f16.astype(np.float32) * pre, 128) @ w, 128) * post
                    if act == "silu":
                        ref = ref / (1.0 + np.exp(-ref))
                    elif act == "relu2":
                        ref = np.maximum(ref, 0.0) ** 2
                    elif softcap > 0.0:
                        ref = softcap * np.tanh(ref / softcap)
                    got = sess.run(None, {"A": a_f16, "B": codes, "PRE": pre, "POST": post})[0]
                    rel_rms = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                    self.assertLess(rel_rms, 1.5e-2)

    def test_cptc_matmul_group_fusion(self):
        rng = np.random.default_rng(5153)
        k = 256
        specs = [("wq", 256, 4), ("wk", 128, 2.5), ("wv", 128, 3.5), ("wr", 128, 8)]
        desc = [1, 128, 1, 1, 128, 1, 0]
        inits = []
        nodes = [helper.make_node("Cast", ["A_f32"], ["A"], to=TensorProto.BFLOAT16)]
        for name, n, rate in specs:
            codes = rng.integers(0, 256, size=(n, int(k * rate / 8)), dtype=np.uint8)
            pre = rng.choice([-1.0, 1.0], size=(k,)).astype(np.float32)
            post = rng.uniform(0.01, 0.05, size=(n,)).astype(np.float32)
            inits.extend(
                [
                    onnx.numpy_helper.from_array(codes, name=f"{name}_b"),
                    onnx.numpy_helper.from_array(pre, name=f"{name}_pre"),
                    onnx.numpy_helper.from_array(post, name=f"{name}_post"),
                ]
            )
            nodes.append(
                helper.make_node(
                    "MatMulPacked",
                    ["A", f"{name}_b", "", f"{name}_pre", f"{name}_post"],
                    [f"{name}_raw"],
                    name=f"{name}_mm",
                    domain="com.microsoft",
                    K=k,
                    N=n,
                    packed_type=_cptc_type(rate),
                    trellis_desc=desc,
                )
            )
        nodes.append(helper.make_node("Concat", ["wk_raw", "wv_raw"], ["kv_cat"], name="kv_cat_node", axis=-1))
        out_names = []
        for raw_name in ("wq_raw", "kv_cat", "wr_raw"):
            out_f32 = f"{raw_name}_f32"
            out_names.append(out_f32)
            nodes.append(helper.make_node("Cast", [raw_name], [out_f32], to=TensorProto.FLOAT))
        graph = helper.make_graph(
            nodes,
            "cptc_group_fusion_test",
            [helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, [None, k])],
            [helper.make_tensor_value_info(o, TensorProto.FLOAT, [None, None]) for o in out_names],
            initializer=inits,
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            opt_path = os.path.join(tmpdir, "opt.onnx")
            so_fused = ort.SessionOptions()
            so_fused.optimized_model_filepath = opt_path
            sess_fused = ort.InferenceSession(
                model.SerializeToString(), sess_options=so_fused, providers=["CUDAExecutionProvider"]
            )
            opt_model = onnx.load(opt_path, load_external_data=False)
            op_counts = [n.op_type for n in opt_model.graph.node]
            self.assertEqual(op_counts.count("MatMulPackedGroup"), 1)
            self.assertEqual(op_counts.count("Concat"), 0)

            with mock.patch.dict(os.environ, {"ORT_MATMUL_PACKED_TRELLIS_GROUP_FUSION": "0"}):
                sess_unfused = _create_session(model, "CUDAExecutionProvider")

            for rows in (1, 8, 32, 64):
                with self.subTest(rows=rows):
                    a = rng.normal(0.0, 0.25, size=(rows, k)).astype(np.float32)
                    for gf, gu in zip(
                        sess_fused.run(None, {"A_f32": a}), sess_unfused.run(None, {"A_f32": a}), strict=True
                    ):
                        np.testing.assert_array_equal(gf, gu)

    def test_cptc_matmul_large_k_split_and_stage_reuse(self):
        """Exercise async cp.async stage reuse, wide-N single-split epilogue, and group-level split selection."""
        rng = np.random.default_rng(5156)
        sm_count = _cuda_sm_count()
        # k = 2048 -> 16 chunks of 128 K-elements; even at splits=3, each split runs 5..6 chunks > kStages (<= 4).
        k = 2048
        desc = [1, 128, 1, 1, 128, 1, 0]
        imma_off = os.environ.get("ORT_CPTC_GEMV_IMMA", "1") == "0"
        rows_list = (1, 9, 17, 32)

        # Widths straddling device-dependent split thresholds in SelectGemvSplitTiles:
        #   - n_narrow:   num_cbs = sm_count       -> multi-split for M=1,9,17,32
        #   - n_wide_gt8: num_cbs = 3*sm_count//2  -> single-split for M=9,17,32; multi-split for M=1
        #   - n_wide_all: num_cbs = 2*sm_count     -> single-split for M=1,9,17,32
        n_narrow = max(2, sm_count) * 128
        n_wide_gt8 = max(3, (3 * sm_count) // 2) * 128
        n_wide_all = max(4, 2 * sm_count) * 128

        # Standalone cases covering both kStages=2 (rate=3) and kStages=3 (rate=2 at M=9..16)
        for rate, n in ((3, n_narrow), (3, n_wide_gt8), (2, n_wide_all)):
            codes = rng.integers(0, 256, size=(n, int(k * rate / 8)), dtype=np.uint8)
            w = _decode_cptc_reference_chunked(codes, rate, k, n)
            pre = rng.choice([-1.0, 1.0], k).astype(np.float32)
            post = rng.uniform(0.01, 0.05, n).astype(np.float32)
            model = _build_trellis_matmul_model(
                k,
                n,
                rate,
                desc,
                in_dtype=TensorProto.FLOAT16,
                out_dtype=TensorProto.FLOAT,
                packed_type=_cptc_type(rate),
            )
            sess = _create_session(model, "CUDAExecutionProvider")
            for rows in rows_list:
                with self.subTest(mode="standalone", rate=rate, n=n, rows=rows):
                    a_f16 = rng.normal(0.0, 0.2, size=(rows, k)).astype(np.float16)
                    ref = _fwht_blocks(_fwht_blocks(a_f16.astype(np.float32) * pre, 128) @ w, 128) * post
                    got = sess.run(None, {"A": a_f16, "B": codes, "PRE": pre, "POST": post})[0]
                    if imma_off:
                        rel_max = float(np.max(np.abs(got - ref))) / (float(np.max(np.abs(ref))) + 1e-6)
                        self.assertLess(rel_max, 3e-3)
                    else:
                        rel_rms = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                        self.assertLess(rel_rms, 1.5e-2)

        # Same-rate 2-member group where each member (num_cbs=sm_count) selects multi-split individually,
        # while their combined group width (total_cbs=2*sm_count) selects single-split for all M=1,9,17,32.
        rate = 3
        n_member = n_narrow
        specs = [("m0", n_member), ("m1", n_member)]
        inits = []
        nodes = []
        refs_w = []
        out_names = []
        for name, n_m in specs:
            codes = rng.integers(0, 256, size=(n_m, int(k * rate / 8)), dtype=np.uint8)
            pre = rng.choice([-1.0, 1.0], size=(k,)).astype(np.float32)
            post = rng.uniform(0.01, 0.05, size=(n_m,)).astype(np.float32)
            refs_w.append((_decode_cptc_reference_chunked(codes, rate, k, n_m), pre, post))
            inits.extend(
                [
                    onnx.numpy_helper.from_array(codes, name=f"{name}_b"),
                    onnx.numpy_helper.from_array(pre, name=f"{name}_pre"),
                    onnx.numpy_helper.from_array(post, name=f"{name}_post"),
                ]
            )
            nodes.append(
                helper.make_node(
                    "MatMulPacked",
                    ["A", f"{name}_b", "", f"{name}_pre", f"{name}_post"],
                    [f"{name}_out"],
                    name=f"{name}_mm",
                    domain="com.microsoft",
                    K=k,
                    N=n_m,
                    packed_type=_cptc_type(rate),
                    trellis_desc=desc,
                )
            )
            nodes.append(helper.make_node("Cast", [f"{name}_out"], [f"{name}_f32"], to=TensorProto.FLOAT))
            out_names.append(f"{name}_f32")

        graph = helper.make_graph(
            nodes,
            "cptc_large_k_group_split_test",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT16, [None, k])],
            [helper.make_tensor_value_info(o, TensorProto.FLOAT, [None, n_member]) for o in out_names],
            initializer=inits,
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            opt_path = os.path.join(tmpdir, "opt.onnx")
            so_fused = ort.SessionOptions()
            so_fused.optimized_model_filepath = opt_path
            sess_fused = ort.InferenceSession(
                model.SerializeToString(), sess_options=so_fused, providers=["CUDAExecutionProvider"]
            )
            opt_model = onnx.load(opt_path, load_external_data=False)
            op_counts = [nd.op_type for nd in opt_model.graph.node]
            self.assertEqual(op_counts.count("MatMulPackedGroup"), 1)
            self.assertEqual(op_counts.count("MatMulPacked"), 0)

            with mock.patch.dict(os.environ, {"ORT_MATMUL_PACKED_TRELLIS_GROUP_FUSION": "0"}):
                sess_unfused = _create_session(model, "CUDAExecutionProvider")

            for rows in rows_list:
                with self.subTest(mode="grouped", rows=rows, n_member=n_member):
                    a_f16 = rng.normal(0.0, 0.2, size=(rows, k)).astype(np.float16)
                    fused_outs = sess_fused.run(None, {"A": a_f16})
                    unfused_outs = sess_unfused.run(None, {"A": a_f16})
                    for idx, (gf, gu, (w, pre, post)) in enumerate(zip(fused_outs, unfused_outs, refs_w, strict=True)):
                        ref = _fwht_blocks(_fwht_blocks(a_f16.astype(np.float32) * pre, 128) @ w, 128) * post
                        if imma_off:
                            rel_max = float(np.max(np.abs(gf - ref))) / (float(np.max(np.abs(ref))) + 1e-6)
                            self.assertLess(rel_max, 3e-3, msg=f"member {idx} fused vs ref")
                        else:
                            rel_rms = float(np.sqrt(np.mean((gf - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                            self.assertLess(rel_rms, 1.5e-2, msg=f"member {idx} fused vs ref")
                        # Fused (single-split) vs unfused (multi-split) should agree up to FP16 rounding / split sum order.
                        fu_rms = float(np.sqrt(np.mean((gf - gu) ** 2) / (np.mean(gu**2) + 1e-12)))
                        self.assertLess(fu_rms, 2e-3, msg=f"member {idx} fused vs unfused")

    def test_cptc_matmul_group_fusion_with_activations(self):
        """Verify sibling projections with silu/relu2 fuse into MatMulPackedGroup across CPTC/EXL3 and FP16/BF16."""
        rng = np.random.default_rng(5154)
        k, n, rate = 256, 256, 3
        desc = [1, 128, 1, 1, 128, 1, 0]
        imma_off = os.environ.get("ORT_CPTC_GEMV_IMMA", "1") == "0"

        for codebook in ("cptc", "exl3"):
            packed_type = _cptc_type(rate) if codebook == "cptc" else _exl3_type(rate)
            decode_fn = _decode_cptc_reference if codebook == "cptc" else _decode_exl3_reference
            codes_g = rng.integers(0, 256, size=(n, int(k * rate / 8)), dtype=np.uint8)
            codes_u = rng.integers(0, 256, size=(n, int(k * rate / 8)), dtype=np.uint8)
            pre_g = rng.choice([-1.0, 1.0], size=(k,)).astype(np.float32)
            pre_u = rng.choice([-1.0, 1.0], size=(k,)).astype(np.float32)
            post_g = rng.uniform(0.01, 0.05, size=(n,)).astype(np.float32)
            post_u = rng.uniform(0.01, 0.05, size=(n,)).astype(np.float32)
            w_g = decode_fn(codes_g, rate, k, n)
            w_u = decode_fn(codes_u, rate, k, n)

            for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
                for act, expected_act_code in (("silu", 2), ("relu2", 1)):
                    specs = [
                        ("w_gate", codes_g, pre_g, post_g, act),
                        ("w_up", codes_u, pre_u, post_u, "none"),
                    ]
                    inits = []
                    nodes = [helper.make_node("Cast", ["A_f32"], ["A"], to=dtype)]
                    for name, codes, pre, post, act_str in specs:
                        inits.extend(
                            [
                                onnx.numpy_helper.from_array(codes, name=f"{name}_b"),
                                onnx.numpy_helper.from_array(pre, name=f"{name}_pre"),
                                onnx.numpy_helper.from_array(post, name=f"{name}_post"),
                            ]
                        )
                        nodes.append(
                            helper.make_node(
                                "MatMulPacked",
                                ["A", f"{name}_b", "", f"{name}_pre", f"{name}_post"],
                                [f"{name}_out"],
                                name=f"{name}_mm",
                                domain="com.microsoft",
                                K=k,
                                N=n,
                                packed_type=packed_type,
                                trellis_desc=desc,
                                activation_type=act_str,
                            )
                        )
                    nodes.append(helper.make_node("Mul", ["w_gate_out", "w_up_out"], ["mlp_act"]))
                    nodes.append(helper.make_node("Cast", ["mlp_act"], ["out_f32"], to=TensorProto.FLOAT))
                    graph = helper.make_graph(
                        nodes,
                        f"{codebook}_{dtype}_{act}_group_fusion_test",
                        [helper.make_tensor_value_info("A_f32", TensorProto.FLOAT, [None, k])],
                        [helper.make_tensor_value_info("out_f32", TensorProto.FLOAT, [None, n])],
                        initializer=inits,
                    )
                    model = helper.make_model(
                        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
                    )
                    with tempfile.TemporaryDirectory() as tmpdir:
                        opt_path = os.path.join(tmpdir, "opt.onnx")
                        so_fused = ort.SessionOptions()
                        so_fused.optimized_model_filepath = opt_path
                        sess_fused = ort.InferenceSession(
                            model.SerializeToString(), sess_options=so_fused, providers=["CUDAExecutionProvider"]
                        )
                        opt_model = onnx.load(opt_path, load_external_data=False)
                        group_nodes = [nd for nd in opt_model.graph.node if nd.op_type == "MatMulPackedGroup"]
                        self.assertEqual(len(group_nodes), 1, msg=f"{codebook} dtype={dtype} act={act} did not fuse")
                        self.assertEqual(
                            sum(1 for nd in opt_model.graph.node if nd.op_type == "MatMulPacked"),
                            0,
                            msg=f"{codebook} dtype={dtype} act={act} left unfused MatMulPacked",
                        )
                        act_attrs = {
                            a.name: list(a.ints) for a in group_nodes[0].attribute if a.name == "activation_types"
                        }
                        self.assertIn(
                            "activation_types", act_attrs, msg=f"{codebook} dtype={dtype} act={act} missing attr"
                        )
                        out_to_act = dict(zip(group_nodes[0].output, act_attrs["activation_types"], strict=True))
                        self.assertEqual(
                            out_to_act,
                            {"w_gate_out": expected_act_code, "w_up_out": 0},
                            msg=f"{codebook} dtype={dtype} act={act} activation_types mismatch",
                        )

                        with mock.patch.dict(os.environ, {"ORT_MATMUL_PACKED_TRELLIS_GROUP_FUSION": "0"}):
                            sess_unfused = _create_session(model, "CUDAExecutionProvider")

                        for rows in (1, 3, 8, 9, 17, 32, 64):
                            with self.subTest(codebook=codebook, dtype=dtype, act=act, rows=rows):
                                a = rng.normal(0.0, 0.25, size=(rows, k)).astype(np.float32)
                                gf = sess_fused.run(None, {"A_f32": a})[0]
                                gu = sess_unfused.run(None, {"A_f32": a})[0]
                                np.testing.assert_allclose(gf, gu, rtol=1e-3, atol=1e-4)

                                # Also check against decoded-weight reference with dtype-exact pre-activation rounding.
                                round_fn = (
                                    (lambda x: x.astype(np.float16).astype(np.float32))
                                    if dtype == TensorProto.FLOAT16
                                    else (lambda x: _bf16_u16_to_f32(_f32_to_bf16_u16(x)))
                                )
                                a_t = round_fn(a)
                                raw_g = round_fn(_fwht_blocks(_fwht_blocks(a_t * pre_g, 128) @ w_g, 128) * post_g)
                                act_g = raw_g / (1.0 + np.exp(-raw_g)) if act == "silu" else np.maximum(raw_g, 0.0) ** 2
                                raw_u = round_fn(_fwht_blocks(_fwht_blocks(a_t * pre_u, 128) @ w_u, 128) * post_u)
                                ref = round_fn(round_fn(act_g) * raw_u)
                                rel_rms = float(np.sqrt(np.mean((gf - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                                # Product act(gate) * up compounds gate (squared for relu2) and up errors.
                                tol = 3e-2 if (codebook == "cptc" and not (rows <= 32 and imma_off)) else 1.5e-2
                                self.assertLess(rel_rms, tol)

    def test_cptc_moe_validation_errors(self):
        for types in ((137, 134), (134, 138)):
            model = _cptc_moe_model(
                self.num_experts, self.hidden, self.inter, self.top_k, TensorProto.FLOAT16, types, (16, 16)
            )
            with self.subTest(types=types), self.assertRaisesRegex(Exception, "unsupported"):
                _create_session(model, "CUDAExecutionProvider")
        # Reject mixing EXL3 and CPTC in MoEPacked
        mix_model = _cptc_moe_model(
            self.num_experts, self.hidden, self.inter, self.top_k, TensorProto.FLOAT16, (134, 114), (16, 16)
        )
        with self.assertRaisesRegex(Exception, "CPTC experts require"):
            _create_session(mix_model, "CUDAExecutionProvider")

    def test_cptc_moe_decode_and_prefill_swiglu_and_situ(self):
        rng = np.random.default_rng(5154)
        for rates in self.rates:
            raw, dense = self._banks(rng, rates)
            types = (_cptc_type(rates[0]), _cptc_type(rates[1]))
            for act in ("swiglu", "situ"):
                for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
                    model = _cptc_moe_model(
                        self.num_experts,
                        self.hidden,
                        self.inter,
                        8 if act == "situ" else self.top_k,
                        dtype,
                        types,
                        (raw[0].shape[2], raw[2].shape[2]),
                        activation_type=act,
                    )
                    sess = _create_session(model, "CUDAExecutionProvider")
                    top_k = 8 if act == "situ" else self.top_k
                    # At top_k=2, 160 rows reach 32-route prefill; 1024 rows reach the 2048-route cutoff for 64-route prefill.
                    for rows in (1, 5, 160, 1024):
                        with self.subTest(rates=rates, act=act, dtype=dtype, rows=rows):
                            x = rng.normal(0, 0.3, (rows, self.hidden)).astype(np.float32)
                            logits = rng.normal(0, 1, (rows, self.num_experts)).astype(np.float32)
                            got = sess.run(None, {"X_f32": x, "R_f32": logits, "G": raw[0], "U": raw[1], "D": raw[2]})[
                                0
                            ]
                            ref = _cptc_moe_reference(x, logits, *dense, top_k, dtype, activation_type=act)
                            rel_rms = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                            self.assertLess(rel_rms, 2e-2)

    def test_cptc_moe_relu2_decode_and_prefill(self):
        """CPTC relu2 experts omit the up projection; cover decode, tiled prefill, and relu2_softcap."""
        rng = np.random.default_rng(5155)
        for rates in self.rates:
            raw, dense = self._banks(rng, rates)
            types = (_cptc_type(rates[0]), _cptc_type(rates[1]))
            for softcap in (0.0, 0.5):
                for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
                    model = _cptc_moe_model(
                        self.num_experts,
                        self.hidden,
                        self.inter,
                        self.top_k,
                        dtype,
                        types,
                        (raw[0].shape[2], raw[2].shape[2]),
                        activation_type="relu2",
                        relu2_softcap=softcap,
                    )
                    sess = _create_session(model, "CUDAExecutionProvider")
                    for rows in (1, 5, 160):
                        with self.subTest(rates=rates, softcap=softcap, dtype=dtype, rows=rows):
                            x = rng.normal(0, 0.3, (rows, self.hidden)).astype(np.float32)
                            logits = rng.normal(0, 1, (rows, self.num_experts)).astype(np.float32)
                            got = sess.run(None, {"X_f32": x, "R_f32": logits, "G": raw[0], "D": raw[2]})[0]
                            ref = _cptc_moe_reference(
                                x,
                                logits,
                                *dense,
                                self.top_k,
                                dtype,
                                activation_type="relu2",
                                relu2_softcap=softcap,
                            )
                            rel_rms = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                            self.assertLess(rel_rms, 3e-2)

    def test_cptc_moe_split_fc1_decode_parity(self):
        """hidden >= inter selects split FC1 decode kernels; compare them with the fused FC1 kernel."""
        output_path = os.environ.get("_ORT_TRELLIS_TEST_OUTPUT")
        if output_path is None:
            results = {}
            with tempfile.TemporaryDirectory() as work_dir:
                for value in ("0", "1"):
                    path = os.path.join(work_dir, f"{value}.npz")
                    _run_trellis_tests_in_subprocess(
                        (f"{type(self).__name__}.{self._testMethodName}",),
                        {"ORT_MOE_TRELLIS_SPLIT_FC1": value, "_ORT_TRELLIS_TEST_OUTPUT": path},
                    )
                    with np.load(path) as outputs:
                        results[value] = {key: outputs[key] for key in outputs.files}
            fused, split = results["0"], results["1"]
            self.assertEqual(fused.keys(), split.keys())
            for case in fused:
                with self.subTest(case=case):
                    np.testing.assert_allclose(split[case], fused[case], rtol=1e-2, atol=1e-3)
            return

        rng = np.random.default_rng(5160)
        hidden, inter = 512, 256
        results = {}
        for rate_idx, rates in enumerate(self.rates):
            gate, gate_w = _make_cptc_moe_bank(rng, self.num_experts, rates[0], hidden, inter)
            up, up_w = _make_cptc_moe_bank(rng, self.num_experts, rates[0], hidden, inter)
            down, down_w = _make_cptc_moe_bank(rng, self.num_experts, rates[1], inter, hidden)
            types = (_cptc_type(rates[0]), _cptc_type(rates[1]))
            for act in ("swiglu", "situ"):
                top_k = 8 if act == "situ" else self.top_k
                for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
                    model = _cptc_moe_model(
                        self.num_experts,
                        hidden,
                        inter,
                        top_k,
                        dtype,
                        types,
                        (gate.shape[2], down.shape[2]),
                        activation_type=act,
                    )
                    sess = _create_session(model, "CUDAExecutionProvider")
                    # Fewer than 256 routes stay on the decode kernels; these row counts leave partial route tiles.
                    for rows in (1, 3, 17):
                        with self.subTest(rates=rates, act=act, dtype=dtype, rows=rows):
                            x = rng.normal(0, 0.3, (rows, hidden)).astype(np.float32)
                            logits = rng.normal(0, 1, (rows, self.num_experts)).astype(np.float32)
                            got = sess.run(None, {"X_f32": x, "R_f32": logits, "G": gate, "U": up, "D": down})[0]
                            ref = _cptc_moe_reference(
                                x, logits, gate_w, up_w, down_w, top_k, dtype, activation_type=act
                            )
                            rel_rms = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                            self.assertLess(rel_rms, 2e-2)
                            results[f"r{rate_idx}_{act}_{dtype}_{rows}"] = got
        np.savez(output_path, **results)

    def test_trellis_moe_prefill_extreme_channel_and_expert_scales(self):
        rng = np.random.default_rng(5159)
        experts, hidden, inter, rate = 8, 128, 1024, 3
        rows = 256  # 2048 routes: select the 64-route prefill pipeline by default.
        x = np.ones((rows, hidden), dtype=np.float32)
        logits = np.zeros((rows, experts), dtype=np.float32)

        def with_svh(bank, scale):
            channels = bank.shape[1]
            input_size = hidden if channels == inter else inter
            svh_start = hidden * inter * rate // 8 + 2 * input_size
            slab = bank.copy().reshape(experts, -1)
            slab[:, svh_start : svh_start + 2 * channels] = np.full(channels, scale, dtype=np.float16).view(np.uint8)
            return slab.reshape(bank.shape)

        def run(sess, activations, g, u, d, gu_scale, d_scale):
            return sess.run(
                None,
                {
                    "X_f32": activations,
                    "R_f32": logits,
                    "G": g,
                    "U": u,
                    "D": d,
                    "GUScale": np.full(experts, gu_scale, dtype=np.float32),
                    "DScale": np.full(experts, d_scale, dtype=np.float32),
                },
            )[0]

        for make_bank, make_model, packed_type in (
            (_make_cptc_moe_bank, _cptc_moe_model, _cptc_type(rate)),
            (_make_exl3_moe_bank, _exl3_moe_model, _exl3_type(rate)),
        ):
            with self.subTest(packed_type=packed_type):
                gate, up = [make_bank(rng, experts, rate, hidden, inter)[0] for _ in range(2)]
                down = make_bank(rng, experts, rate, inter, hidden)[0]
                model = make_model(
                    experts,
                    hidden,
                    inter,
                    experts,
                    TensorProto.BFLOAT16,
                    (packed_type, packed_type),
                    (gate.shape[2], down.shape[2]),
                )
                moe_node = next(node for node in model.graph.node if node.op_type == "MoEPacked")
                moe_node.input.extend(["", "GUScale", "DScale"])
                for name in ("GUScale", "DScale"):
                    model.graph.input.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, [experts]))
                sess = _create_session(model, "CUDAExecutionProvider")

                down_large = with_svh(down, 2.0**15)
                zeros = np.zeros_like(x)
                got_zero = run(
                    sess, zeros, with_svh(gate, 2.0**15), with_svh(up, 2.0**15), down_large, 2.0**126, 2.0**126
                )
                np.testing.assert_array_equal(got_zero, zeros)

                # Large gate/up outputs make the down projection overflow if svh is applied before its expert scale.
                # Moving the same power of two between the two down scales must not change the finite result.
                expected = run(sess, x, gate, up, with_svh(down, 1.0), 2.0**55, 2.0**-100)
                got = run(sess, x, gate, up, down_large, 2.0**55, 2.0**-115)
                self.assertTrue(np.isfinite(expected).all())
                self.assertTrue(np.any(expected != 0))
                np.testing.assert_array_equal(got, expected)

                # Tiny activations make the gate/up projections underflow if the smallest fp16 svh is applied before
                # an amplifying expert scale. Moving the same power of two into GUScale must not change the result.
                x_tiny = np.full_like(x, 2.0**-122)
                expected = run(sess, x_tiny, with_svh(gate, 1.0), with_svh(up, 1.0), down, 2.0**100, 1.0)
                got = run(sess, x_tiny, with_svh(gate, 2.0**-24), with_svh(up, 2.0**-24), down, 2.0**124, 1.0)
                self.assertTrue(np.isfinite(expected).all())
                self.assertTrue(np.any(expected != 0))
                np.testing.assert_array_equal(got, expected)

    def test_cptc_moe_cuda_tiny_bf16_and_non_finite_activations(self):
        """Exercise CUDA MoEPacked CPTC decode (CptcDecodeStageInt8) and 32/64-route prefill
        (CptcRotateAndPackBlock128Int8) on tiny BF16 activations where 127 / amax overflows float32
        (both FC1 input at ~2^-122 and FC2 input after SwiGLU at ~2^-61) and non-finite prefill rows."""
        rng = np.random.default_rng(5158)
        for rates in ((2.5, 3.5), (3, 4)):
            raw, dense = self._banks(rng, rates)
            types = (_cptc_type(rates[0]), _cptc_type(rates[1]))
            model = _cptc_moe_model(
                self.num_experts,
                self.hidden,
                self.inter,
                self.top_k,
                TensorProto.BFLOAT16,
                types,
                (raw[0].shape[2], raw[2].shape[2]),
                activation_type="swiglu",
            )
            sess = _create_session(model, "CUDAExecutionProvider")
            # rows=1,5: decode; rows=160,1024: 32-route & 64-route INT8 IMMA prefill (1024 rows reach the 2048-route cutoff)
            for rows in (1, 5, 160, 1024):
                logits = rng.normal(0, 1, (rows, self.num_experts)).astype(np.float32)
                for exp_pow in (-122, -61):
                    with self.subTest(case="tiny_bf16", rates=rates, rows=rows, exp_pow=exp_pow):
                        x_tiny = np.zeros((rows, self.hidden), dtype=np.float32)
                        x_tiny[:, 0] = np.ldexp(1.0, exp_pow)
                        x_tiny[:, 128] = -np.ldexp(1.0, exp_pow)
                        got = sess.run(None, {"X_f32": x_tiny, "R_f32": logits, "G": raw[0], "U": raw[1], "D": raw[2]})[
                            0
                        ]
                        ref = _cptc_moe_reference(x_tiny, logits, *dense, self.top_k, TensorProto.BFLOAT16)
                        self.assertTrue(np.all(np.isfinite(got)))
                        np.testing.assert_allclose(got, ref, rtol=5e-2, atol=1e-30)

                if rows >= 160:
                    x_clean = rng.normal(0, 0.3, (rows, self.hidden)).astype(np.float32)
                    clean_out = sess.run(
                        None, {"X_f32": x_clean, "R_f32": logits, "G": raw[0], "U": raw[1], "D": raw[2]}
                    )[0]
                    for bad_val in (np.nan, np.inf):
                        with self.subTest(case="non_finite_prefill", rates=rates, rows=rows, bad=float(bad_val)):
                            x_bad = x_clean.copy()
                            x_bad[0, 17] = np.float32(bad_val)
                            got_bad = sess.run(
                                None, {"X_f32": x_bad, "R_f32": logits, "G": raw[0], "U": raw[1], "D": raw[2]}
                            )[0]
                            self.assertFalse(np.any(np.isfinite(got_bad[0])))
                            self.assertTrue(np.all(np.isfinite(got_bad[1:])))
                            np.testing.assert_array_equal(got_bad[1:], clean_out[1:])

    def test_cptc_moe_offload_cpu_cold_experts(self):
        rng = np.random.default_rng(5155)
        for rates in ((4, 4), (2.5, 3.5), (3, 2.5), (6, 1)):
            raw, dense = self._banks(rng, rates)
            slot_bytes = sum(r[0].nbytes for r in raw)
            types = (_cptc_type(rates[0]), _cptc_type(rates[1]))
            for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
                model = _cptc_moe_model(
                    self.num_experts,
                    self.hidden,
                    self.inter,
                    self.top_k,
                    dtype,
                    types,
                    (raw[0].shape[2], raw[2].shape[2]),
                    initializers=raw,
                )
                for resident in (0, 3):
                    so = ort.SessionOptions()
                    so.add_session_config_entry("session.moe.offload.mode", "required")
                    so.add_session_config_entry("session.moe.offload.placement", "adaptive")
                    so.add_session_config_entry("session.moe.offload.cpu_execution", "auto")
                    so.add_session_config_entry("session.moe.offload.async_max_tokens", "16")
                    so.add_session_config_entry(
                        "session.moe.offload.device_expert_bytes", str(resident * slot_bytes + 4096)
                    )
                    sess = ort.InferenceSession(
                        model.SerializeToString(), sess_options=so, providers=["CUDAExecutionProvider"]
                    )
                    for rows in (1, 3, 16, 96, 1100):
                        with self.subTest(rates=rates, dtype=dtype, resident=resident, rows=rows):
                            x = rng.normal(0, 0.4, (rows, self.hidden)).astype(np.float32)
                            logits = rng.normal(0, 1, (rows, self.num_experts)).astype(np.float32)
                            got = sess.run(None, {"X_f32": x, "R_f32": logits})[0]
                            ref = _cptc_moe_reference(x, logits, *dense, self.top_k, dtype)
                            rel_rms = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                            self.assertLess(rel_rms, 2e-2)
                    if dtype == TensorProto.BFLOAT16 and resident == 0:
                        x_tiny = np.zeros((2, self.hidden), dtype=np.float32)
                        x_tiny[0, 0] = np.ldexp(1.0, -122)
                        x_tiny[1, 128] = -np.ldexp(1.0, -122)
                        logits_tiny = rng.normal(0, 1, (2, self.num_experts)).astype(np.float32)
                        got_tiny = sess.run(None, {"X_f32": x_tiny, "R_f32": logits_tiny})[0]
                        ref_tiny = _cptc_moe_reference(x_tiny, logits_tiny, *dense, self.top_k, dtype)
                        self.assertTrue(np.all(np.isfinite(got_tiny)))
                        np.testing.assert_allclose(got_tiny, ref_tiny, rtol=0.0, atol=1e-30)

    def test_cptc_matmul_packed_propagates_non_finite_activations(self):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            self.skipTest("Requires CUDAExecutionProvider")
        rng = np.random.default_rng(5156)
        k, n = 256, 32
        codes = rng.integers(0, 256, size=(n, int(k * 4 / 8)), dtype=np.uint8)
        pre = np.ones((k,), dtype=np.float32)
        post = np.ones((n,), dtype=np.float32)
        model = _build_trellis_matmul_model(
            k, n, 4, [0, 0, 1, 1, 128, 1, 0], in_dtype=TensorProto.FLOAT16, packed_type=_cptc_type(4)
        )
        sess = _create_session(model, "CUDAExecutionProvider")
        for m in (1, 4, 48):
            for bad in (np.float16(np.inf), np.float16(np.nan)):
                with self.subTest(m=m, bad=float(bad)):
                    a = (rng.normal(0, 0.2, size=(m, k))).astype(np.float16)
                    a[0, 17] = bad
                    got = sess.run(None, {"A": a, "B": codes, "PRE": pre, "POST": post})[0]
                    self.assertFalse(np.any(np.isfinite(got[0])))
                    if m > 1:
                        self.assertTrue(np.all(np.isfinite(got[1:])))

    def _run_cpu_cold(self, isa, all_resident=False):
        env = dict(os.environ)
        env["ORT_MOE_PACKED_CPTC_CPU_ISA"] = isa
        proc = subprocess.run(
            [sys.executable, "-c", self._CPU_COLD_RUNNER, "5157", "1" if all_resident else "0"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        outs = [
            np.frombuffer(base64.b64decode(line.split()[1]), dtype=np.float32).reshape(3, self.hidden)
            for line in proc.stdout.splitlines()
            if line.startswith("CPTC_COLD ")
        ]
        self.assertEqual(len(outs), 2, proc.stdout)
        return outs

    def test_cptc_moe_cpu_isa_paths_share_int8_arithmetic(self):
        """Every CPU kernel (forced scalar, AVX2, AVX-VNNI, AVX-512; unavailable ISAs fall back to AVX2) reads the same
        INT8 activations as CUDA, so the CPU paths agree up to float summation order and the host CPU does not change
        the result. A non-finite input makes its row non-finite on every CPU path and on CUDA."""
        results = {isa: self._run_cpu_cold(isa) for isa in ("scalar", "avx2", "avxvnni", "avx512")}
        results["cuda"] = self._run_cpu_cold("", all_resident=True)
        base = results["scalar"][0]

        def rel_rms(a, b):
            return float(np.sqrt(np.mean((a - b) ** 2) / (np.mean(b**2) + 1e-12)))

        for name, (out, bad) in results.items():
            with self.subTest(path=name):
                # Without shared INT8 activations the scalar FP32 path differed from the SIMD paths by ~6e-3.
                self.assertLess(rel_rms(out, base), 1e-2 if name == "cuda" else 1e-3)
                self.assertFalse(np.all(np.isfinite(bad[0])), "NaN input row must stay non-finite")
                self.assertFalse(np.all(np.isfinite(bad[2])), "inf input row must stay non-finite")
                np.testing.assert_array_equal(bad[1], out[1])

    def test_cptc_moe_var_per_expert_full_gpu_and_offload(self):
        """Verify kPackedTypeCptcInt8Var (141) per-expert variable-rate CPTC in full-GPU and offload modes."""
        rng = np.random.default_rng(5158)
        fc1_rates = [2, 2.5, 3, 3.5, 4, 1, 5, 6]
        fc2_rates = [4, 3.5, 3, 2.5, 2, 3, 4, 2.5]
        assert len(fc1_rates) == self.num_experts

        (g_var, u_var, d_var), dense = _make_cptc_var_banks(rng, self.hidden, self.inter, fc1_rates, fc2_rates)

        def _make_var_model(dtype, as_initializers):
            inits = (g_var, u_var, d_var) if as_initializers else None
            return _cptc_var_moe_model(self.num_experts, self.hidden, self.top_k, dtype, inits)

        # 1) Full-GPU non-offload (both constant initializers and dynamic inputs, FP16 and BF16)
        for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
            for as_init in (True, False):
                sess = _create_session(_make_var_model(dtype, as_init), "CUDAExecutionProvider")
                # At top_k=2, 160 rows reach 32-route prefill; 1024 rows reach the 2048-route cutoff for 64-route prefill.
                for rows in (1, 5, 160, 1024):
                    with self.subTest(mode="full_gpu", dtype=dtype, as_init=as_init, rows=rows):
                        x = rng.normal(0, 0.3, (rows, self.hidden)).astype(np.float32)
                        logits = rng.normal(0, 1, (rows, self.num_experts)).astype(np.float32)
                        feeds = {"X_f32": x, "R_f32": logits}
                        if not as_init:
                            feeds.update({"G": g_var, "U": u_var, "D": d_var})
                        got = sess.run(None, feeds)[0]
                        ref = _cptc_moe_reference(x, logits, *dense, self.top_k, dtype)
                        rel_rms = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                        self.assertLess(rel_rms, 2e-2)

        # 2) Hybrid CPU/GPU offload (CPU-only resident=0 and hybrid resident=4, decode + streaming prefill)
        avg_slot_bytes = (g_var.size + u_var.size + d_var.size) // self.num_experts
        for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
            model = _make_var_model(dtype, as_initializers=True)
            for resident in (0, 4):
                so = ort.SessionOptions()
                so.add_session_config_entry("session.moe.offload.mode", "required")
                so.add_session_config_entry("session.moe.offload.placement", "adaptive")
                so.add_session_config_entry("session.moe.offload.cpu_execution", "auto")
                so.add_session_config_entry("session.moe.offload.async_max_tokens", "16")
                so.add_session_config_entry(
                    "session.moe.offload.device_expert_bytes", str(resident * avg_slot_bytes + 4096)
                )
                sess = ort.InferenceSession(
                    model.SerializeToString(), sess_options=so, providers=["CUDAExecutionProvider"]
                )
                for rows in (1, 3, 16, 96, 1100):
                    with self.subTest(mode="offload", dtype=dtype, resident=resident, rows=rows):
                        x = rng.normal(0, 0.4, (rows, self.hidden)).astype(np.float32)
                        logits = rng.normal(0, 1, (rows, self.num_experts)).astype(np.float32)
                        got = sess.run(None, {"X_f32": x, "R_f32": logits})[0]
                        ref = _cptc_moe_reference(x, logits, *dense, self.top_k, dtype)
                        rel_rms = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                        self.assertLess(rel_rms, 2e-2)

    def test_cptc_moe_var_relu2_full_gpu_and_offload(self):
        """relu2 CPTC_INT8_VAR experts (no up container) match the reference resident, with hybrid CPU/GPU offload
        (cold experts decoded on the CPU) and with GPU-streamed offload (CPU execution disabled)."""
        rng = np.random.default_rng(5160)
        fc1_rates = [2, 2.5, 3, 3.5, 4, 1, 5, 6]
        fc2_rates = [4, 3.5, 3, 2.5, 2, 3, 4, 2.5]
        assert len(fc1_rates) == self.num_experts
        (g_var, _, d_var), (gate, _, down) = _make_cptc_var_banks(rng, self.hidden, self.inter, fc1_rates, fc2_rates)
        avg_slot_bytes = (g_var.size + d_var.size) // self.num_experts
        for dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
            model = _cptc_var_moe_model(
                self.num_experts, self.hidden, self.top_k, dtype, (g_var, d_var), activation_type="relu2"
            )
            sessions = {"full_gpu": _create_session(model, "CUDAExecutionProvider")}
            for cpu_execution in ("auto", "disabled"):
                for resident in (0, 4):
                    so = ort.SessionOptions()
                    so.add_session_config_entry("session.moe.offload.mode", "required")
                    so.add_session_config_entry("session.moe.offload.placement", "adaptive")
                    so.add_session_config_entry("session.moe.offload.cpu_execution", cpu_execution)
                    so.add_session_config_entry("session.moe.offload.async_max_tokens", "16")
                    so.add_session_config_entry(
                        "session.moe.offload.device_expert_bytes", str(resident * avg_slot_bytes + 4096)
                    )
                    sessions[f"offload_cpu_{cpu_execution}_resident{resident}"] = ort.InferenceSession(
                        model.SerializeToString(), sess_options=so, providers=["CUDAExecutionProvider"]
                    )
            for mode, sess in sessions.items():
                for rows in (1, 3, 16, 160, 1100):
                    with self.subTest(mode=mode, dtype=dtype, rows=rows):
                        x = rng.normal(0, 0.4, (rows, self.hidden)).astype(np.float32)
                        logits = rng.normal(0, 1, (rows, self.num_experts)).astype(np.float32)
                        got = sess.run(None, {"X_f32": x, "R_f32": logits})[0]
                        ref = _cptc_moe_reference(x, logits, gate, gate, down, self.top_k, dtype, "relu2")
                        rel_rms = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
                        self.assertLess(rel_rms, 2e-2)

    def test_cptc_moe_var_active_rows_graph_after_pinned_reclaim(self):
        from test_gguf_packed_ops import _CudaDriverBuffer  # noqa: PLC0415

        rng = np.random.default_rng(5161)
        ne, hidden, inter, k = self.num_experts, self.hidden, self.inter, self.top_k
        rates = [1, 2, 2.5, 3, 3.5, 4, 5, 6]
        banks, dense = _make_cptc_var_banks(rng, hidden, inter, rates, rates)
        cold_banks, cold_dense = _make_cptc_var_banks(rng, hidden, inter, rates, rates)
        dtype = TensorProto.FLOAT16
        model = _cptc_var_moe_model(ne, hidden, k, dtype, banks)
        model.graph.node[2].name = "resident"
        model.graph.initializer.extend(
            onnx.numpy_helper.from_array(a, name) for name, a in zip(("G2", "U2", "D2"), cold_banks, strict=True)
        )
        cold_node = onnx.NodeProto()
        cold_node.CopyFrom(model.graph.node[2])
        cold_node.name = "cold"
        cold_node.input[:] = ["Y", "R", "G2", "U2", "D2"]
        cold_node.output[0] = "Y2"
        model.graph.node.insert(3, cold_node)
        model.graph.node[-1].input[0] = "Y2"

        so = ort.SessionOptions()
        so.add_session_config_entry("session.moe.offload.mode", "required")
        so.add_session_config_entry("session.moe.offload.placement", "static")
        so.add_session_config_entry("session.moe.offload.device_expert_bytes", str(16 << 20))
        so.add_session_config_entry("session.moe.offload.node_overrides", "cold:max_resident_slots=0")
        so.add_session_config_entry("session.moe.offload.async_max_tokens", "16")
        # Two decode mailboxes fit, but the two prefill wave banks and both mailboxes do not.
        so.add_session_config_entry("session.moe.offload.pinned_bytes", str(1 << 20))
        sess = ort.InferenceSession(
            model.SerializeToString(),
            sess_options=so,
            providers=[("CUDAExecutionProvider", {"enable_cuda_graph": "1"})],
        )
        eager = ort.RunOptions()
        eager.add_run_config_entry("gpu_graph_id", "-1")
        sess.run(None, {"X_f32": np.ones((32, hidden), np.float32), "R_f32": np.ones((32, ne), np.float32)}, eager)

        rows = 4
        x = rng.normal(0, 0.3, (rows, hidden)).astype(np.float32)
        logits = rng.normal(0, 1, (rows, ne)).astype(np.float32)
        device_id = sess.get_input_memory_infos()[0].device_id
        x_dev, r_dev, y_dev, active = (
            _CudaDriverBuffer(nbytes, device_id) for nbytes in (x.nbytes, logits.nbytes, x.nbytes, 8)
        )
        x_dev.copy_from_numpy(x)
        r_dev.copy_from_numpy(logits)
        active.copy_from_numpy(np.array([2], np.int64))
        _CudaDriverBuffer.sync()
        binding = sess.io_binding()
        binding.bind_input("X_f32", "cuda", device_id, np.float32, x.shape, x_dev.data_ptr())
        binding.bind_input("R_f32", "cuda", device_id, np.float32, logits.shape, r_dev.data_ptr())
        binding.bind_output("Y_f32", "cuda", device_id, np.float32, x.shape, y_dev.data_ptr())
        decode = ort.RunOptions()
        decode.add_run_config_entry("ep.cuda.decode_active_rows_ptr", str(active.data_ptr()))
        # The third run captures; the fourth replays, with a different active-row count.
        for _ in range(3):
            sess.run_with_iobinding(binding, decode)
        active.copy_from_numpy(np.array([3], np.int64))
        _CudaDriverBuffer.sync()
        sess.run_with_iobinding(binding, decode)
        _CudaDriverBuffer.sync()
        got = y_dev.to_numpy_u8().view(np.float32).reshape(x.shape)[:3]
        first = _cptc_moe_reference(x[:3], logits[:3], *dense, k, dtype)
        ref = _cptc_moe_reference(first, logits[:3], *cold_dense, k, dtype)
        rel_rms = float(np.sqrt(np.mean((got - ref) ** 2) / (np.mean(ref**2) + 1e-12)))
        self.assertLess(rel_rms, 3e-2)

    def test_cptc_moe_var_container_validation_errors(self):
        """Malformed kPackedTypeCptcInt8Var containers are rejected as constant initializers and as dynamic inputs."""
        rng = np.random.default_rng(5159)
        fc1_rates = [2, 2.5, 3, 3.5, 4, 1, 5, 6]
        fc2_rates = [4, 3.5, 3, 2.5, 2, 3, 4, 2.5]
        (g_var, u_var, d_var), _ = _make_cptc_var_banks(rng, self.hidden, self.inter, fc1_rates, fc2_rates)
        entry0 = 24  # expert 0 entry: <QIBBH offset, length, packed_type, bits_code, pad

        def patched(buf, offset, fmt, *values):
            out = buf.copy()
            raw = struct.pack(fmt, *values)
            out[offset : offset + len(raw)] = np.frombuffer(raw, dtype=np.uint8)
            return out

        g_offset0, g_length0 = struct.unpack_from("<QI", g_var.tobytes(), entry0)
        cases = {
            "bad_magic": (patched(g_var, 0, "<I", 0x12345678), u_var, d_var),
            # A dimension that is a multiple of 128 but whose slab size overflows int64.
            "overflowing_dims": (patched(g_var, 12, "<I", 4294967168), u_var, d_var),
            "dims_over_limit": (patched(g_var, 12, "<I", 8192), u_var, d_var),
            "truncated_table": (g_var[: entry0 + 3 * 16], u_var, d_var),
            "truncated_slabs": (g_var[:-16], u_var, d_var),
            "misaligned_offset": (patched(g_var, entry0, "<Q", g_offset0 + 1), u_var, d_var),
            "offset_out_of_bounds": (patched(g_var, entry0, "<Q", g_var.size), u_var, d_var),
            "wrong_length": (patched(g_var, entry0 + 8, "<I", g_length0 + 16), u_var, d_var),
            # Expert 0 is 2-bit: packed type of the 2-bit CPTC format with the 3-bit bits_code.
            "type_bits_mismatch": (patched(g_var, entry0 + 13, "<B", 3), u_var, d_var),
            # Down container with the gate/up dimensions.
            "projection_dims_mismatch": (g_var, u_var, u_var),
            # Up container whose expert bitrates differ from the gate container.
            "gate_up_bitrate_mismatch": (
                g_var,
                _make_cptc_var_banks(rng, self.hidden, self.inter, fc1_rates[::-1], fc2_rates)[0][1],
                d_var,
            ),
        }
        dtype = TensorProto.FLOAT16
        x = rng.normal(0, 0.3, (2, self.hidden)).astype(np.float32)
        logits = rng.normal(0, 1, (2, self.num_experts)).astype(np.float32)
        dynamic_sess = _create_session(
            _cptc_var_moe_model(self.num_experts, self.hidden, self.top_k, dtype), "CUDAExecutionProvider"
        )
        for name, (g, u, d) in cases.items():
            with self.subTest(case=name, mode="initializer"), self.assertRaisesRegex(Exception, "CPTC_INT8_VAR"):
                sess = _create_session(
                    _cptc_var_moe_model(self.num_experts, self.hidden, self.top_k, dtype, (g, u, d)),
                    "CUDAExecutionProvider",
                )
                sess.run(None, {"X_f32": x, "R_f32": logits})
            with self.subTest(case=name, mode="dynamic"), self.assertRaisesRegex(Exception, "CPTC_INT8_VAR"):
                dynamic_sess.run(None, {"X_f32": x, "R_f32": logits, "G": g, "U": u, "D": d})
        # The valid containers still run on the same dynamic session after the rejected inputs.
        dynamic_sess.run(None, {"X_f32": x, "R_f32": logits, "G": g_var, "U": u_var, "D": d_var})

    def test_cptc_moe_var_adaptive_promotions_across_bitrates(self):
        """Background promotions under CUDA graph replay move variable-rate experts into the compact slots of colder
        experts with other bitrates. The runner checks every replayed output against the reference; the slot copy
        verification (ORT_MOE_PACKED_VERIFY_SLOT_COPIES) compares each promoted expert's device bytes with its exact
        host slab. A copy that overran a narrower slot would corrupt the next compact slot and fail the output check."""
        env = dict(os.environ, ORT_QMOE_SHARED_RESIDENT_LOG="1", ORT_MOE_PACKED_VERIFY_SLOT_COPIES="1")
        runner = (
            "import sys\n"
            "try:\n"
            "    import torch  # noqa: F401\n"
            "except ImportError:\n"
            "    pass\n"
            "import test_trellis_packed_ops as t\n"
            "t._cptc_var_promotion_run(int(sys.argv[1]))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", runner, "5160"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        log = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, log)
        worst = [float(line.split()[1]) for line in proc.stdout.splitlines() if line.startswith("CPTC_VAR_PROMO ")]
        self.assertEqual(len(worst), 1, log)
        self.assertLess(worst[0], 2e-2, log)
        self.assertNotIn("bytes differ after promotion", log)
        resident = re.search(r"QMoEOffload resident layer=0 slots=(\d+) .* promotions=(\d+)", log)
        self.assertIsNotNone(resident, log)
        self.assertGreater(int(resident.group(1)), 16, log)
        self.assertGreater(int(resident.group(2)), 0, log)
        verified = re.search(r"QMoEOffload promotions .* verified_items=(\d+)", log)
        self.assertIsNotNone(verified, log)
        self.assertGreater(int(verified.group(1)), 0, log)


if __name__ == "__main__":
    unittest.main()
