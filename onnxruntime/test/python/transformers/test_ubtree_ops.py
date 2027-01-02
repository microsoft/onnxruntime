# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# ruff: noqa: N806

"""Unit tests for irregular-tree speculative verification (tree_parent_ids) in
PagedAttention, VarlenCausalConvWithState, CausalConvWithState, GatedDeltaNet, and
PackedSparseAttentionIndexer (policy_mode 'qsa') on CUDA.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import onnx

TensorProto = onnx.TensorProto
helper = onnx.helper


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)
    return x / norm


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _round_to_bf16(x: np.ndarray) -> np.ndarray:
    """Rounds to the nearest BF16 value (ties to even) like Cast, keeping float32 storage."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded.astype(np.uint32).view(np.float32)


def _cuda_compute_capability(ort) -> tuple[int, int] | None:
    """Returns the compute capability of the first CUDA device, or None if it cannot be determined."""
    for device in ort.get_ep_devices():
        if device.ep_name == "CUDAExecutionProvider":
            value = device.ep_metadata.get("cuda_compute_capability")
            if value:
                major, minor = value.split(".")
                return int(major), int(minor)
    names = (
        ("cudart64_13.dll", "cudart64_12.dll") if sys.platform == "win32" else ("libcudart.so.13", "libcudart.so.12")
    )
    for name in names:
        try:
            cudart = ctypes.CDLL(name)
        except OSError:
            continue
        major, minor = ctypes.c_int(), ctypes.c_int()
        # cudaDevAttrComputeCapabilityMajor = 75 and cudaDevAttrComputeCapabilityMinor = 76.
        if (
            cudart.cudaDeviceGetAttribute(ctypes.byref(major), 75, 0) == 0
            and cudart.cudaDeviceGetAttribute(ctypes.byref(minor), 76, 0) == 0
        ):
            return major.value, minor.value
    return None


def _cuda_sm_count() -> int | None:
    """Returns the multiprocessor count of the first CUDA device, or None if it cannot be determined."""
    names = (
        ("cudart64_13.dll", "cudart64_12.dll") if sys.platform == "win32" else ("libcudart.so.13", "libcudart.so.12")
    )
    for name in names:
        try:
            cudart = ctypes.CDLL(name)
        except OSError:
            continue
        count = ctypes.c_int()
        # cudaDevAttrMultiProcessorCount = 16.
        if cudart.cudaDeviceGetAttribute(ctypes.byref(count), 16, 0) == 0:
            return count.value
    return None


def _load_ort_with_cuda_plugin():
    """Import onnxruntime (preferring ORT_BUILD_DIR when set) and ensure CUDA EP is available."""
    ort_bld = os.environ.get("ORT_BUILD_DIR", "")
    if ort_bld and os.path.isdir(ort_bld):
        cuda_root = os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4")
        cudnn_root = os.environ.get("CUDNN_HOME", r"C:\cuDNN\9.27.0.42_cuda13")
        candidate_dirs = [
            ort_bld,
            os.path.join(cuda_root, "bin", "arm64"),
            os.path.join(cuda_root, "bin", "x64"),
            os.path.join(cuda_root, "bin"),
            os.path.join(cudnn_root, "bin", "arm64"),
            os.path.join(cudnn_root, "bin", "x64"),
            os.path.join(cudnn_root, "bin"),
            r"C:\cudnn-windows-arm64-9.27.0.42_cuda13\bin\arm64",
            r"C:\cudnn-windows-arm64-9.27.0.42_cuda13\bin",
        ]
        for d in candidate_dirs:
            if os.path.isdir(d) and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(d)
        core_dll = Path(ort_bld) / "onnxruntime.dll"
        if core_dll.is_file():
            ctypes.WinDLL(str(core_dll))
    import onnxruntime as ort  # noqa: PLC0415

    plugin_path = os.environ.get("ORT_CUDA_PLUGIN_PATH", "")
    if plugin_path and os.path.isfile(plugin_path):
        if not any(d.ep_name == "CUDAExecutionProvider" for d in ort.get_ep_devices()):
            ort.register_execution_provider_library("CUDAExecutionProvider", plugin_path)
    return ort


def _make_cpu_session(ort, model_proto: onnx.ModelProto):
    so = ort.SessionOptions()
    return ort.InferenceSession(model_proto.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])


def _make_cuda_session(
    ort,
    model_proto: onnx.ModelProto,
    config_entries: dict[str, str] | None = None,
    provider_options: dict[str, str] | None = None,
):
    so = ort.SessionOptions()
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if config_entries:
        for k, v in config_entries.items():
            so.add_session_config_entry(k, v)
    ep_devs = [d for d in ort.get_ep_devices() if d.ep_name == "CUDAExecutionProvider"]
    if ep_devs:
        so.add_provider_for_devices([ep_devs[0]], provider_options or {})
        return ort.InferenceSession(model_proto.SerializeToString(), sess_options=so)
    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers = [("CUDAExecutionProvider", provider_options)] if provider_options else ["CUDAExecutionProvider"]
        return ort.InferenceSession(model_proto.SerializeToString(), sess_options=so, providers=providers)
    return None


def _run_paged_attention_capture_backend(
    ort, model_proto: onnx.ModelProto, feeds: dict, config_entries: dict[str, str]
):
    """Create a CUDA session with attention debug telemetry, run feeds, and return (outputs, sdpa_kernel_name)."""
    sys.stdout.flush()
    saved_fd = os.dup(1)
    try:
        with tempfile.TemporaryFile() as captured:
            os.dup2(captured.fileno(), 1)
            try:
                with unittest.mock.patch.dict(os.environ, {"ORT_ENABLE_ATTENTION_KERNEL_DEBUG_INFO": "1"}):
                    sess = _make_cuda_session(ort, model_proto, config_entries=config_entries)
                    if sess is None:
                        return None, None
                    outputs = sess.run(None, feeds)
            finally:
                try:
                    sys.stdout.flush()
                finally:
                    os.dup2(saved_fd, 1)
            captured.seek(0)
            debug_output = captured.read().decode(errors="replace")
    finally:
        os.close(saved_fd)
    dispatches = [
        line for line in debug_output.splitlines() if "Operator=PagedAttention" in line and "SdpaKernel=" in line
    ]
    assert dispatches, f"Missing PagedAttention dispatch telemetry: {debug_output}"
    match = re.search(r"\bSdpaKernel=([A-Z0-9_]+)", dispatches[-1])
    assert match is not None, f"Could not parse SdpaKernel from: {dispatches[-1]}"
    return outputs, match.group(1)


def _ancestors(parents: list[int], u: int) -> list[int]:
    chain = []
    cur = u
    while 0 <= cur < len(parents):
        chain.append(cur)
        nxt = parents[cur]
        cur = nxt if nxt < cur else -1
    chain.reverse()
    return chain


class _CudaGraphBinding:
    """Binds every input and output of a CUDA graph session to a fixed device buffer, updated in place per run."""

    def __init__(self, ort, sess, feeds: dict, outputs: dict):
        self.sess = sess
        self.io = sess.io_binding()
        self.inputs = {}
        for name, value in feeds.items():
            self.inputs[name] = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(value), "cuda", 0)
            self.io.bind_ortvalue_input(name, self.inputs[name])
        self.outputs = {}
        for name, (shape, dtype) in outputs.items():
            self.outputs[name] = ort.OrtValue.ortvalue_from_numpy(np.zeros(shape, dtype=dtype), "cuda", 0)
            self.io.bind_ortvalue_output(name, self.outputs[name])

    def run(self, inputs: dict, prefill_outputs: dict | None = None) -> dict:
        for name, value in inputs.items():
            self.inputs[name].update_inplace(np.ascontiguousarray(value))
        for name, value in (prefill_outputs or {}).items():
            self.outputs[name].update_inplace(np.ascontiguousarray(value))
        self.io.synchronize_inputs()
        self.sess.run_with_iobinding(self.io)
        self.io.synchronize_outputs()
        return {name: value.numpy() for name, value in self.outputs.items()}


def _captured_state_update(su_row: np.ndarray, count: int, cap: int, hv: int, hk: int, dk: int, dv: int):
    """The first `count` captured transitions (decay, key, delta) of one GatedDeltaNet state_update row."""
    key_off = cap * hv
    del_off = key_off + cap * hk * dk
    return np.concatenate(
        [
            su_row[: count * hv],
            su_row[key_off : key_off + count * hk * dk],
            su_row[del_off : del_off + count * hv * dv],
        ]
    )


_SHORT_GEMM_ROWS = (9, 16, 24, 32)
_SHORT_GEMM_RECEIPT = "kernel=int4 tc short GEMM"


def _short_gemm_worker():
    """Runs FP16 and BF16 INT4 MatMulNBits for every row count in _SHORT_GEMM_ROWS, announcing each case."""
    ort = _load_ort_with_cuda_plugin()
    ep_devs = [d for d in ort.get_ep_devices() if d.ep_name == "CUDAExecutionProvider"]
    if not ep_devs:
        print("SKIP", flush=True)
        return
    capability = _cuda_compute_capability(ort)
    print(f"CAPABILITY {capability[0]}.{capability[1]}" if capability else "CAPABILITY unknown", flush=True)
    run_bf16 = capability is None or capability[0] >= 8
    if not run_bf16:
        print("BF16 SKIP", flush=True)

    rng = np.random.default_rng(43)
    # The short GEMM uses 8 K-warps when N / 16 <= 3 * sm_count and 4 otherwise, so take one N on each side of that
    # bound for this device (assume a large SM count when it is unknown). K = 17 * 128 gives every K-warp at least
    # two iterations of its 128-wide K step loop.
    sm_count = _cuda_sm_count() or 256
    k_cols = 17 * 128
    large_n = 64 * ((3 * sm_count) // 4 + 1)
    for n_cols in (256, large_n):
        print(f"SHAPE N={n_cols} K={k_cols} KWARPS={8 if n_cols // 16 <= 3 * sm_count else 4}", flush=True)
        weights = rng.integers(0, 256, (n_cols, k_cols // 32, 16), dtype=np.uint8)
        q = np.empty((n_cols, k_cols), dtype=np.float64)
        q[:, 0::2] = (weights & 0x0F).reshape(n_cols, k_cols // 2)
        q[:, 1::2] = (weights >> 4).reshape(n_cols, k_cols // 2)
        raw_scales = rng.uniform(0.002, 0.02, (n_cols, k_cols // 32)) * rng.choice((-1.0, 1.0), (n_cols, k_cols // 32))
        so = ort.SessionOptions()
        so.add_session_config_entry("ep.cuda.fpa_intb_gemm", "1")
        so.add_provider_for_devices([ep_devs[0]], {})

        scales_fp16 = raw_scales.astype(np.float16)
        deq_fp16 = (q - 8.0) * np.repeat(scales_fp16.astype(np.float64), 32, axis=1)
        g_fp16 = helper.make_graph(
            [
                helper.make_node(
                    "MatMulNBits",
                    ["A", "B", "scales"],
                    ["Y"],
                    domain="com.microsoft",
                    N=n_cols,
                    K=k_cols,
                    bits=4,
                    block_size=32,
                )
            ],
            "fp16_short_gemm",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT16, ["M", k_cols])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, ["M", n_cols])],
            [
                helper.make_tensor("B", TensorProto.UINT8, list(weights.shape), weights.tobytes(), raw=True),
                helper.make_tensor(
                    "scales", TensorProto.FLOAT16, list(scales_fp16.shape), scales_fp16.tobytes(), raw=True
                ),
            ],
        )
        m_fp16 = helper.make_model(
            g_fp16, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        sess_fp16 = ort.InferenceSession(m_fp16.SerializeToString(), sess_options=so)
        for m_rows in _SHORT_GEMM_ROWS:
            a_fp16 = rng.standard_normal((m_rows, k_cols)).astype(np.float16)
            print(f"CASE fp16 N={n_cols} M={m_rows}", flush=True)
            (actual,) = sess_fp16.run(None, {"A": a_fp16})
            expected = (a_fp16.astype(np.float64) @ deq_fp16.T).astype(np.float16)
            np.testing.assert_allclose(actual, expected, rtol=5e-3, atol=5e-3, err_msg=f"fp16 N={n_cols} M={m_rows}")

        if not run_bf16:
            continue
        # BF16-representable values make the graph's Cast to BF16 exact, so both paths see identical inputs.
        scales_bf16_f32 = _round_to_bf16(raw_scales)
        scales_bf16_u16 = (scales_bf16_f32.view(np.uint32) >> 16).astype(np.uint16)
        deq_bf16 = (q - 8.0) * np.repeat(scales_bf16_f32.astype(np.float64), 32, axis=1)
        g_bf16 = helper.make_graph(
            [
                helper.make_node("Cast", ["A"], ["A_bf16"], to=TensorProto.BFLOAT16),
                helper.make_node(
                    "MatMulNBits",
                    ["A_bf16", "B", "scales"],
                    ["Y_bf16"],
                    domain="com.microsoft",
                    N=n_cols,
                    K=k_cols,
                    bits=4,
                    block_size=32,
                ),
                helper.make_node("Cast", ["Y_bf16"], ["Y"], to=TensorProto.FLOAT),
            ],
            "bf16_short_gemm",
            [helper.make_tensor_value_info("A", TensorProto.FLOAT, ["M", k_cols])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["M", n_cols])],
            [
                helper.make_tensor("B", TensorProto.UINT8, list(weights.shape), weights.tobytes(), raw=True),
                helper.make_tensor(
                    "scales", TensorProto.BFLOAT16, list(scales_bf16_u16.shape), scales_bf16_u16.tobytes(), raw=True
                ),
            ],
        )
        m_bf16 = helper.make_model(
            g_bf16, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        sess_bf16 = ort.InferenceSession(m_bf16.SerializeToString(), sess_options=so)
        for m_rows in _SHORT_GEMM_ROWS:
            a_bf16 = _round_to_bf16(rng.standard_normal((m_rows, k_cols)))
            print(f"CASE bf16 N={n_cols} M={m_rows}", flush=True)
            (actual,) = sess_bf16.run(None, {"A": a_bf16})
            expected = a_bf16.astype(np.float64) @ deq_bf16.T
            # K = 2176 accumulates more BF16 rounding than K = 512 did; outputs reach ~4, where one BF16 step is 0.016.
            np.testing.assert_allclose(actual, expected, rtol=3e-2, atol=3e-2, err_msg=f"bf16 N={n_cols} M={m_rows}")
    print("DONE", flush=True)


def _causal_conv_projection_model(
    channels: int, kernel: int, dilation: int, state_length: int, capacity: int, with_tree: bool
) -> onnx.ModelProto:
    """CausalConvWithState on the CUDA extended path (channels-last projection input, channels-first state)."""
    inputs = ["x", "w", "", "past"] + (["parents"] if with_tree else [])
    node = helper.make_node(
        "CausalConvWithState",
        inputs,
        ["y", "present", "update"],
        domain="com.microsoft",
        activation="silu",
        channels_last=1,
        dilation=dilation,
        input_channels=channels,
        input_channel_offset=0,
        ndim=1,
        state_channels_last=0,
        state_length=state_length,
        state_update_capacity=capacity,
    )
    vis = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", "L", channels]),
        helper.make_tensor_value_info("w", TensorProto.FLOAT, [channels, 1, kernel]),
        helper.make_tensor_value_info("past", TensorProto.FLOAT, ["B", channels, state_length]),
    ]
    if with_tree:
        vis.append(helper.make_tensor_value_info("parents", TensorProto.INT32, ["T"]))
    outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, None) for name in ("y", "present", "update")]
    graph = helper.make_graph([node], "causal_conv_tree", vis, outputs)
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )


_QSA_HEADS, _QSA_HEAD_SIZE, _QSA_RATIO = 4, 128, 4


def _qsa_indexer_model(
    state_capacity: int,
    token_budget: int,
    capacity: int,
    max_position: int,
    with_tree: bool,
    elem_type: int = TensorProto.FLOAT,
    state_type: int = TensorProto.FLOAT,
) -> onnx.ModelProto:
    """PackedSparseAttentionIndexer with policy_mode 'qsa'; a tree model also binds position_ids and tree_parent_ids.

    The graph keeps float32 inputs and outputs; Cast nodes feed the op elem_type (query, key, norms, rotary caches, KV
    buffer and state_update) and state_type (key state) tensors."""
    elem_inputs = ("query", "key", "qnorm", "knorm", "cos", "sin", "past_kv_buffer")
    input_casts, output_casts = [], []

    def cast_in(name: str) -> str:
        to = state_type if name == "past_key_state" else elem_type if name in elem_inputs else TensorProto.FLOAT
        if to == TensorProto.FLOAT:
            return name
        input_casts.append(helper.make_node("Cast", [name], [f"{name}_cast"], to=to))
        return f"{name}_cast"

    def cast_out(name: str, from_type: int) -> str:
        if from_type == TensorProto.FLOAT:
            return name
        output_casts.append(helper.make_node("Cast", [f"{name}_raw"], [name], to=TensorProto.FLOAT))
        return f"{name}_raw"

    inputs = ["query", "key", "qnorm", "knorm", "cos", "sin", "cu", "past", "", "", ""]
    inputs += ["position_ids" if with_tree else "", "past_key_state", "past_kv_buffer", "", "past_state_lengths"]
    inputs += ["capture_count"] + (["", "", "", "", "", "parents"] if with_tree else [])
    node_outputs = [
        "selected",
        "counts",
        cast_out("present_key_state", state_type),
        cast_out("present_kv_buffer", elem_type),
        "",
        "present_lengths",
        cast_out("update", elem_type),
    ]
    node = helper.make_node(
        "PackedSparseAttentionIndexer",
        [cast_in(name) if name else name for name in inputs],
        node_outputs,
        domain="com.microsoft",
        policy_mode="qsa",
        compress_ratio=_QSA_RATIO,
        state_capacity=state_capacity,
        state_update_capacity=capacity,
        token_budget=token_budget,
        epsilon=1e-6,
        scale=1.0 / math.sqrt(_QSA_HEAD_SIZE),
    )
    size = _QSA_HEAD_SIZE
    vis = [
        helper.make_tensor_value_info("query", TensorProto.FLOAT, ["T", _QSA_HEADS * size]),
        helper.make_tensor_value_info("key", TensorProto.FLOAT, ["T", size]),
        helper.make_tensor_value_info("qnorm", TensorProto.FLOAT, [size]),
        helper.make_tensor_value_info("knorm", TensorProto.FLOAT, [size]),
        helper.make_tensor_value_info("cos", TensorProto.FLOAT, [max_position, 32]),
        helper.make_tensor_value_info("sin", TensorProto.FLOAT, [max_position, 32]),
        helper.make_tensor_value_info("cu", TensorProto.INT32, ["B_plus_1"]),
        helper.make_tensor_value_info("past", TensorProto.INT32, ["B"]),
        helper.make_tensor_value_info("past_key_state", TensorProto.FLOAT, ["B", state_capacity, size]),
        helper.make_tensor_value_info("past_kv_buffer", TensorProto.FLOAT, ["B", 2 * _QSA_RATIO - 1, size]),
        helper.make_tensor_value_info("past_state_lengths", TensorProto.INT32, ["B", 2]),
        helper.make_tensor_value_info("capture_count", TensorProto.INT32, ["B"]),
    ]
    if with_tree:
        vis.append(helper.make_tensor_value_info("position_ids", TensorProto.INT64, ["T"]))
        vis.append(helper.make_tensor_value_info("parents", TensorProto.INT32, ["T"]))
    outputs = [
        helper.make_tensor_value_info(name, output_type, None)
        for name, output_type in (
            ("selected", TensorProto.INT32),
            ("counts", TensorProto.INT32),
            ("present_key_state", TensorProto.FLOAT),
            ("present_kv_buffer", TensorProto.FLOAT),
            ("present_lengths", TensorProto.INT32),
            ("update", TensorProto.FLOAT),
        )
    ]
    graph = helper.make_graph([*input_casts, node, *output_casts], "qsa_indexer_tree", vis, outputs)
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )


def _qsa_request_state(rng: np.random.Generator, past_length: int, state_capacity: int):
    """Committed QSA state of one request: pooled block keys plus the trailing incomplete block."""
    blocks, tail = divmod(past_length, _QSA_RATIO)
    key_state = np.zeros((state_capacity, _QSA_HEAD_SIZE), np.float32)
    key_state[:blocks] = rng.standard_normal((blocks, _QSA_HEAD_SIZE)).astype(np.float32)
    kv_buffer = np.zeros((2 * _QSA_RATIO - 1, _QSA_HEAD_SIZE), np.float32)
    kv_buffer[:tail] = rng.standard_normal((tail, _QSA_HEAD_SIZE)).astype(np.float32)
    return key_state, kv_buffer, np.array([blocks, tail], np.int32)


def _random_tree(rng: np.random.Generator, rows: int) -> np.ndarray:
    parents = np.full(rows, -1, dtype=np.int32)
    for row in range(1, rows):
        parents[row] = rng.integers(0, row)
    return parents


def _random_forest(rng: np.random.Generator, rows: int) -> np.ndarray:
    """A request holding several roots (-1 parents) after row 0."""
    parents = np.full(rows, -1, dtype=np.int32)
    for row in range(1, rows):
        parents[row] = rng.integers(-1, row)
    parents[rows // 2] = -1
    return parents


class TestUBTreeCudaOps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.ort = _load_ort_with_cuda_plugin()
        except Exception as exc:
            raise unittest.SkipTest(f"onnxruntime unavailable: {exc}") from exc

    def test_varlen_causal_conv_tree_parent_ids(self):
        # Branching tree of W=12 nodes across B=2 sequences, kernel_size=4 (pad=3), capacity=16
        B, W, C, K, cap = 2, 12, 64, 4, 16
        parents_seq = [-1, 0, 1, 2, 0, 4, 5, 1, 7, 8, 4, 10]
        tree_parents = np.array(parents_seq * B, dtype=np.int32)
        cu_seqlens = np.array([0, W, 2 * W], dtype=np.int32)
        cap_cnt = np.array([W, W], dtype=np.int32)

        rng = np.random.default_rng(7)
        x = rng.standard_normal((B * W, C)).astype(np.float16)
        w = (rng.standard_normal((C, 1, K)) * 0.25).astype(np.float16)
        bias = (rng.standard_normal((C,)) * 0.1).astype(np.float16)
        init_state = rng.standard_normal((B, C, K - 1)).astype(np.float16)

        ref_out = np.empty_like(x)
        for b in range(B):
            for u in range(W):
                anc = _ancestors(parents_seq, u)
                taps = []
                need_state = K - len(anc)
                if need_state > 0:
                    for s_idx in range(K - 1 - need_state, K - 1):
                        taps.append(init_state[b, :, s_idx].astype(np.float32))
                for node in anc[-K:]:
                    taps.append(x[b * W + node].astype(np.float32))
                taps_t = np.stack(taps, axis=-1)  # [C, K]
                val = (taps_t * w[:, 0, :].astype(np.float32)).sum(axis=-1) + bias.astype(np.float32)
                val = val * _sigmoid(val)
                ref_out[b * W + u] = val.astype(np.float16)

        node = helper.make_node(
            "VarlenCausalConvWithState",
            ["x", "w", "cu", "b", "init", "cap_cnt", "", "", "", "", "", "", "", "parents"],
            ["y", "final_state", "su"],
            domain="com.microsoft",
            activation="silu",
            state_update_capacity=cap,
        )
        g = helper.make_graph(
            [node],
            "conv_tree",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT16, [B * W, C]),
                helper.make_tensor_value_info("w", TensorProto.FLOAT16, [C, 1, K]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [B + 1]),
                helper.make_tensor_value_info("b", TensorProto.FLOAT16, [C]),
                helper.make_tensor_value_info("init", TensorProto.FLOAT16, [B, C, K - 1]),
                helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, [B]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, [B * W]),
            ],
            [
                helper.make_tensor_value_info("y", TensorProto.FLOAT16, [B * W, C]),
                helper.make_tensor_value_info("final_state", TensorProto.FLOAT16, [B, C, K - 1]),
                helper.make_tensor_value_info("su", TensorProto.FLOAT16, [B, cap, C]),
            ],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
        feeds = {
            "x": x,
            "w": w,
            "cu": cu_seqlens,
            "b": bias,
            "init": init_state,
            "cap_cnt": cap_cnt,
            "parents": tree_parents,
        }
        cpu_sess = _make_cpu_session(self.ort, m)
        y_cpu, fs_cpu, su_cpu = cpu_sess.run(None, feeds)
        np.testing.assert_allclose(y_cpu, ref_out, rtol=2e-3, atol=2e-3)
        np.testing.assert_array_equal(su_cpu[0, :W], x[:W])

        sess = _make_cuda_session(self.ort, m)
        if sess is not None:
            y_np, fs_np, su_np = sess.run(None, feeds)
            np.testing.assert_allclose(y_np, ref_out, rtol=2e-3, atol=2e-3)
            np.testing.assert_allclose(fs_np, fs_cpu, rtol=2e-3, atol=2e-3)
            np.testing.assert_array_equal(su_np[0, :W], x[:W])

            # Mixed ragged batch: 12-node tree + 96-token linear (-2) row exceeds 2 * (32 + 16) and must not split.
            lin_len = 96
            tot_mix = W + lin_len
            x_mix = rng.standard_normal((tot_mix, C)).astype(np.float16)
            p_mix = np.array(parents_seq + [-2] * lin_len, dtype=np.int32)
            cu_mix = np.array([0, W, tot_mix], dtype=np.int32)
            cap_mix = np.array([W, 0], dtype=np.int32)
            g_mix = helper.make_graph(
                [node],
                "conv_tree_mix",
                [
                    helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["T", C]),
                    helper.make_tensor_value_info("w", TensorProto.FLOAT16, [C, 1, K]),
                    helper.make_tensor_value_info("cu", TensorProto.INT32, [3]),
                    helper.make_tensor_value_info("b", TensorProto.FLOAT16, [C]),
                    helper.make_tensor_value_info("init", TensorProto.FLOAT16, [2, C, K - 1]),
                    helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, [2]),
                    helper.make_tensor_value_info("parents", TensorProto.INT32, ["T"]),
                ],
                [
                    helper.make_tensor_value_info("y", TensorProto.FLOAT16, ["T", C]),
                    helper.make_tensor_value_info("final_state", TensorProto.FLOAT16, [2, C, K - 1]),
                    helper.make_tensor_value_info("su", TensorProto.FLOAT16, [2, cap, C]),
                ],
            )
            m_mix = helper.make_model(
                g_mix, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            )
            feeds_mix = {
                "x": x_mix,
                "w": w,
                "cu": cu_mix,
                "b": bias,
                "init": init_state,
                "cap_cnt": cap_mix,
                "parents": p_mix,
            }
            y_mix_cpu, fs_mix_cpu, _ = _make_cpu_session(self.ort, m_mix).run(None, feeds_mix)
            y_mix_cuda, fs_mix_cuda, _ = _make_cuda_session(self.ort, m_mix).run(None, feeds_mix)
            np.testing.assert_allclose(y_mix_cuda, y_mix_cpu, rtol=2e-3, atol=2e-3)
            np.testing.assert_allclose(fs_mix_cuda, fs_mix_cpu, rtol=2e-3, atol=2e-3)

    def test_gated_delta_net_tree_parent_ids_staged_and_generic(self):
        # W=32 branching tree exercises slot 31 as well as both QwenStaged (16,16,48,128,128) and generic (4,4,8,64,64).
        parents_seq = [
            -1,
            0,
            1,
            2,
            0,
            4,
            5,
            1,
            7,
            8,
            4,
            10,
            2,
            12,
            0,
            14,
            15,
            3,
            17,
            6,
            19,
            9,
            21,
            11,
            23,
            13,
            25,
            16,
            27,
            28,
            14,
            30,
        ]
        W = len(parents_seq)
        self.assertEqual(W, 32)
        cap = 32
        for hq, hk, hv, dk, dv in [(16, 16, 48, 128, 128), (4, 4, 8, 64, 64)]:
            for su_act_val in (1, 2):
                with self.subTest(hv=hv, dk=dk, su_act=su_act_val):
                    rng = np.random.default_rng(11)
                    q = rng.standard_normal((W, hq, dk)).astype(np.float16)
                    k = rng.standard_normal((W, hk, dk)).astype(np.float16)
                    v = rng.standard_normal((W, hv, dv)).astype(np.float16)
                    decay_raw = rng.standard_normal((W, hv)).astype(np.float16)
                    beta_raw = rng.standard_normal((W, hv)).astype(np.float16)
                    s0 = (rng.standard_normal((1, hv, dv, dk)) * 0.1).astype(np.float32)
                    a_log = np.zeros((hv,), dtype=np.float32)
                    dt_bias = np.zeros((hv,), dtype=np.float32)
                    scale = 1.0 / math.sqrt(dk)

                    # Build 2 pending transitions to fold into s0 before tree verification.
                    su_width = cap * (hv + hk * dk + hv * dv)
                    pending = np.zeros((1, su_width), dtype=np.float32)
                    p_dec = rng.uniform(0.7, 0.95, (2, hv)).astype(np.float32)
                    p_key = (rng.standard_normal((2, hk, dk)) * 0.1).astype(np.float32)
                    p_del = (rng.standard_normal((2, hv, dv)) * 0.1).astype(np.float32)
                    pending[0, : 2 * hv] = p_dec.reshape(-1)
                    key_off = cap * hv
                    del_off = key_off + cap * hk * dk
                    pending[0, key_off : key_off + 2 * hk * dk] = p_key.reshape(-1)
                    pending[0, del_off : del_off + 2 * hv * dv] = p_del.reshape(-1)

                    s0_folded = s0[0].copy()
                    for pt in range(2):
                        for h in range(hv):
                            kh_i = h * hk // hv
                            s0_folded[h] = s0_folded[h] * p_dec[pt, h] + np.outer(p_del[pt, h], p_key[pt, kh_i])

                    states = {-1: s0_folded.copy()}
                    ref_out = np.empty_like(v)
                    for u in range(W):
                        p_state = states[parents_seq[u]].copy()
                        qu = _l2_normalize(q[u].astype(np.float32), eps=1e-12)
                        ku = _l2_normalize(k[u].astype(np.float32), eps=1e-12)
                        g_u = np.exp(-np.exp(a_log) * _softplus(decay_raw[u].astype(np.float32) + dt_bias))
                        b_u = _sigmoid(beta_raw[u].astype(np.float32))
                        next_s = np.empty_like(p_state)
                        for h in range(hv):
                            kh_i = h * hk // hv
                            qh_i = h * hq // hv
                            sh = p_state[h] * g_u[h]
                            pred = sh @ ku[kh_i]
                            delta = b_u[h] * (v[u, h].astype(np.float32) - pred)
                            sh = sh + np.outer(delta, ku[kh_i])
                            next_s[h] = sh
                            ref_out[u, h] = (sh @ qu[qh_i] * scale).astype(np.float16)
                        states[u] = next_s

                    node = helper.make_node(
                        "GatedDeltaNet",
                        [
                            "q",
                            "k",
                            "v",
                            "cu",
                            "decay",
                            "beta",
                            "s0",
                            "a_log",
                            "dt_bias",
                            "cap_cnt",
                            "su_act",
                            "pending",
                            "pending_cnt",
                            "parents",
                        ],
                        ["out", "s_final", "su"],
                        domain="com.microsoft",
                        gate_activation="softplus",
                        beta_activation="sigmoid",
                        update_rule="gated_delta",
                        qk_l2_norm=1,
                        scale=scale,
                        state_update_capacity=cap,
                    )
                    g = helper.make_graph(
                        [node],
                        "gdn_tree",
                        [
                            helper.make_tensor_value_info("q", TensorProto.FLOAT16, [W, hq, dk]),
                            helper.make_tensor_value_info("k", TensorProto.FLOAT16, [W, hk, dk]),
                            helper.make_tensor_value_info("v", TensorProto.FLOAT16, [W, hv, dv]),
                            helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                            helper.make_tensor_value_info("decay", TensorProto.FLOAT16, [W, hv]),
                            helper.make_tensor_value_info("beta", TensorProto.FLOAT16, [W, hv]),
                            helper.make_tensor_value_info("s0", TensorProto.FLOAT, [1, hv, dv, dk]),
                            helper.make_tensor_value_info("a_log", TensorProto.FLOAT, [hv]),
                            helper.make_tensor_value_info("dt_bias", TensorProto.FLOAT, [hv]),
                            helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, [1]),
                            helper.make_tensor_value_info("su_act", TensorProto.INT32, [1]),
                            helper.make_tensor_value_info("pending", TensorProto.FLOAT, [1, su_width]),
                            helper.make_tensor_value_info("pending_cnt", TensorProto.INT32, [1]),
                            helper.make_tensor_value_info("parents", TensorProto.INT32, [W]),
                        ],
                        [
                            helper.make_tensor_value_info("out", TensorProto.FLOAT16, [W, hv, dv]),
                            helper.make_tensor_value_info("s_final", TensorProto.FLOAT, [1, hv, dv, dk]),
                            helper.make_tensor_value_info("su", TensorProto.FLOAT, [1, su_width]),
                        ],
                    )
                    m = helper.make_model(
                        g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
                    )
                    # cap_cnt = [W - 1] (31) commits post-token final_state (states[31]); cap_cnt = [W] (32) keeps s0_folded!
                    for cap_n, want_final in ((W - 1, states[W - 1]), (W, s0_folded)):
                        feeds = {
                            "q": q,
                            "k": k,
                            "v": v,
                            "cu": np.array([0, W], dtype=np.int32),
                            "decay": decay_raw,
                            "beta": beta_raw,
                            "s0": s0,
                            "a_log": a_log,
                            "dt_bias": dt_bias,
                            "cap_cnt": np.array([cap_n], dtype=np.int32),
                            "su_act": np.array([su_act_val], dtype=np.int32),
                            "pending": pending,
                            "pending_cnt": np.array([2], dtype=np.int32),
                            "parents": np.array(parents_seq, dtype=np.int32),
                        }
                        sessions = [("CPU", _make_cpu_session(self.ort, m))]
                        cuda_sess = _make_cuda_session(self.ort, m)
                        if cuda_sess is not None:
                            sessions.append(("CUDA", cuda_sess))
                        for ep_label, s_run in sessions:
                            out_np, s_final_np, su_np = s_run.run(None, feeds)
                            np.testing.assert_allclose(out_np, ref_out, rtol=2e-3, atol=2e-3, err_msg=ep_label)
                            np.testing.assert_allclose(
                                s_final_np[0], want_final, rtol=1e-3, atol=1e-3, err_msg=ep_label
                            )
                            if cap_n == W:
                                # Replay captured factors along chains ending at slot 29 and slot 31!
                                dec_cap = su_np[0, : cap * hv].reshape(cap, hv)
                                key_cap = su_np[0, key_off : key_off + cap * hk * dk].reshape(cap, hk, dk)
                                del_cap = su_np[0, del_off : del_off + cap * hv * dv].reshape(cap, hv, dv)
                                for leaf in (29, 31):
                                    replayed = s0_folded.copy()
                                    for node_idx in _ancestors(parents_seq, leaf):
                                        for h in range(hv):
                                            kh_i = h * hk // hv
                                            replayed[h] = replayed[h] * dec_cap[node_idx, h] + np.outer(
                                                del_cap[node_idx, h], key_cap[node_idx, kh_i]
                                            )
                                    np.testing.assert_allclose(
                                        replayed, states[leaf], rtol=1e-3, atol=1e-3, err_msg=f"{ep_label} leaf={leaf}"
                                    )

        # Ragged edge cases on QwenStaged geometry: empty row [0, 0, 12] and mixed [12-node tree, 40-token linear (-2)].
        hq, hk, hv, dk, dv = 16, 16, 48, 128, 128
        scale = 1.0 / math.sqrt(dk)
        node_rag = helper.make_node(
            "GatedDeltaNet",
            ["q", "k", "v", "cu", "decay", "beta", "s0", "a_log", "dt_bias", "cap_cnt", "su_act", "", "", "parents"],
            ["out", "s_final", "su"],
            domain="com.microsoft",
            gate_activation="softplus",
            beta_activation="sigmoid",
            update_rule="gated_delta",
            qk_l2_norm=1,
            scale=scale,
            state_update_capacity=cap,
        )
        su_w = cap * (hv + hk * dk + hv * dv)
        g_rag = helper.make_graph(
            [node_rag],
            "gdn_ragged",
            [
                helper.make_tensor_value_info("q", TensorProto.FLOAT16, ["T", hq, dk]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, ["T", hk, dk]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, ["T", hv, dv]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [3]),
                helper.make_tensor_value_info("decay", TensorProto.FLOAT16, ["T", hv]),
                helper.make_tensor_value_info("beta", TensorProto.FLOAT16, ["T", hv]),
                helper.make_tensor_value_info("s0", TensorProto.FLOAT, [2, hv, dv, dk]),
                helper.make_tensor_value_info("a_log", TensorProto.FLOAT, [hv]),
                helper.make_tensor_value_info("dt_bias", TensorProto.FLOAT, [hv]),
                helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("su_act", TensorProto.INT32, [1]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, ["T"]),
            ],
            [
                helper.make_tensor_value_info("out", TensorProto.FLOAT16, ["T", hv, dv]),
                helper.make_tensor_value_info("s_final", TensorProto.FLOAT, [2, hv, dv, dk]),
                helper.make_tensor_value_info("su", TensorProto.FLOAT, [2, su_w]),
            ],
        )
        m_rag = helper.make_model(
            g_rag, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        cpu_rag = _make_cpu_session(self.ort, m_rag)
        cuda_rag = _make_cuda_session(self.ort, m_rag)
        if cuda_rag is not None:
            rng = np.random.default_rng(91)
            tree12 = [-1, 0, 1, 2, 0, 4, 5, 1, 7, 8, 4, 10]
            for cu_arr, par_list in (
                (np.array([0, 0, 12], dtype=np.int32), tree12),
                (np.array([0, 12, 52], dtype=np.int32), tree12 + [-2] * 40),
                # total_tokens > 32 * batch: the tree row must still use the tree-aware kernel.
                (np.array([0, 12, 72], dtype=np.int32), tree12 + [-2] * 60),
            ):
                tot = int(cu_arr[-1])
                feeds_rag = {
                    "q": rng.standard_normal((tot, hq, dk)).astype(np.float16),
                    "k": rng.standard_normal((tot, hk, dk)).astype(np.float16),
                    "v": rng.standard_normal((tot, hv, dv)).astype(np.float16),
                    "cu": cu_arr,
                    "decay": rng.standard_normal((tot, hv)).astype(np.float16),
                    "beta": rng.standard_normal((tot, hv)).astype(np.float16),
                    "s0": (rng.standard_normal((2, hv, dv, dk)) * 0.1).astype(np.float32),
                    "a_log": np.zeros((hv,), dtype=np.float32),
                    "dt_bias": np.zeros((hv,), dtype=np.float32),
                    "cap_cnt": np.array([0, 4], dtype=np.int32),
                    "su_act": np.array([1], dtype=np.int32),
                    "parents": np.array(par_list, dtype=np.int32),
                }
                o_cpu, sf_cpu, _ = cpu_rag.run(None, feeds_rag)
                o_cuda, sf_cuda, _ = cuda_rag.run(None, feeds_rag)
                np.testing.assert_allclose(o_cuda, o_cpu, rtol=2e-3, atol=2e-3)
                np.testing.assert_allclose(sf_cuda, sf_cpu, rtol=1e-3, atol=1e-3)

    def test_paged_attention_xqa_spec_dec_tree_parent_ids(self):
        # H256 group-size 6 (num_heads=24, kv_num_heads=4) with W=16 (>8) branching tree!
        nh, nkv, hd = 24, 4, 256
        past_len = 64
        parents_seq = [-1, 0, 1, 2, 0, 4, 5, 1, 7, 8, 4, 10, 2, 12, 0, 14]
        W = len(parents_seq)
        blk_size = 256
        num_blks = 4
        scale = 1.0 / math.sqrt(hd)

        rng = np.random.default_rng(19)
        q = (rng.standard_normal((W, nh, hd)) * 0.2).astype(np.float16)
        k_new = (rng.standard_normal((W, nkv, hd)) * 0.2).astype(np.float16)
        v_new = (rng.standard_normal((W, nkv, hd)) * 0.2).astype(np.float16)
        k_cache = np.zeros((num_blks, blk_size, nkv, hd), dtype=np.float16)
        v_cache = np.zeros((num_blks, blk_size, nkv, hd), dtype=np.float16)
        k_cache[0, :past_len] = (rng.standard_normal((past_len, nkv, hd)) * 0.2).astype(np.float16)
        v_cache[0, :past_len] = (rng.standard_normal((past_len, nkv, hd)) * 0.2).astype(np.float16)

        k_all = np.concatenate([k_cache[0, :past_len], k_new], axis=0).astype(np.float32)
        v_all = np.concatenate([v_cache[0, :past_len], v_new], axis=0).astype(np.float32)
        ref_out = np.empty((W, nh * hd), dtype=np.float16)
        for u in range(W):
            allowed = list(range(past_len)) + [past_len + a for a in _ancestors(parents_seq, u)]
            ku = np.repeat(k_all[allowed], nh // nkv, axis=1)
            vu = np.repeat(v_all[allowed], nh // nkv, axis=1)
            scores = np.einsum("hd,lhd->hl", q[u].astype(np.float32), ku) * scale
            probs = _softmax(scores, axis=-1)
            ref_out[u] = np.einsum("hl,lhd->hd", probs, vu).reshape(-1).astype(np.float16)

        inputs = ["q", "k", "v", "kc", "vc", "cu", "past", "bt"] + [""] * 8 + ["meta"] + [""] * 6 + ["parents"]
        node = helper.make_node(
            "PagedAttention",
            inputs,
            ["out"],
            domain="com.microsoft",
            num_heads=nh,
            kv_num_heads=nkv,
            is_causal=1,
            scale=scale,
        )
        g = helper.make_graph(
            [node],
            "pa_tree",
            [
                helper.make_tensor_value_info("q", TensorProto.FLOAT16, [W, nh * hd]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, [W, nkv * hd]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, [W, nkv * hd]),
                helper.make_tensor_value_info("kc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                helper.make_tensor_value_info("vc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
                helper.make_tensor_value_info("bt", TensorProto.INT32, [1, num_blks]),
                helper.make_tensor_value_info("meta", TensorProto.INT32, [3]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, [W]),
            ],
            [
                helper.make_tensor_value_info("out", TensorProto.FLOAT16, [W, nh * hd]),
            ],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
        feeds = {
            "q": q.reshape(W, nh * hd),
            "k": k_new.reshape(W, nkv * hd),
            "v": v_new.reshape(W, nkv * hd),
            "kc": k_cache,
            "vc": v_cache,
            "cu": np.array([0, W], dtype=np.int32),
            "past": np.array([past_len], dtype=np.int32),
            "bt": np.arange(num_blks, dtype=np.int32).reshape(1, num_blks),
            "meta": np.array([W, past_len + W, past_len], dtype=np.int32),
            "parents": np.array(parents_seq, dtype=np.int32),
        }

        # 1. Force portable paged decode (XQA disabled) and verify SdpaKernel=DECODER_ATTENTION + parity.
        portable_outs, portable_kernel = _run_paged_attention_capture_backend(
            self.ort,
            m,
            {**feeds, "kc": k_cache.copy(), "vc": v_cache.copy()},
            {"ep.cuda.paged_attention_enable_xqa": "0"},
        )
        if portable_outs is None:
            self.skipTest("CUDAExecutionProvider session unavailable")
        self.assertEqual(portable_kernel, "DECODER_ATTENTION")
        np.testing.assert_allclose(portable_outs[0], ref_out, rtol=3e-3, atol=3e-3)

        # 2. Force native-KV XQA speculative decode and verify SdpaKernel=XQA + parity.
        xqa_outs, xqa_kernel = _run_paged_attention_capture_backend(
            self.ort,
            m,
            {**feeds, "kc": k_cache.copy(), "vc": v_cache.copy()},
            {
                "ep.cuda.paged_attention_enable_xqa": "1",
                "ep.cuda.paged_attention_enable_xqa_native_kv": "1",
            },
        )
        self.assertEqual(xqa_kernel, "XQA")
        np.testing.assert_allclose(xqa_outs[0], ref_out, rtol=3e-3, atol=3e-3)

        # 3. XQA enabled without the native-KV opt-in: tree verification alone selects XQA for an FP16 cache.
        tree_xqa_outs, tree_xqa_kernel = _run_paged_attention_capture_backend(
            self.ort,
            m,
            {**feeds, "kc": k_cache.copy(), "vc": v_cache.copy()},
            {
                "ep.cuda.paged_attention_enable_xqa": "1",
                "ep.cuda.paged_attention_enable_xqa_native_kv": "0",
            },
        )
        self.assertEqual(tree_xqa_kernel, "XQA")
        np.testing.assert_allclose(tree_xqa_outs[0], ref_out, rtol=3e-3, atol=3e-3)

    def test_varlen_causal_conv_wide_tree_zero_capacity(self):
        # W=28 (> pad + kConvBodyTokensPerTile = 19) with state_update_capacity=0 must stay on the tree path.
        B, W, C, K = 1, 28, 64, 4
        parents_seq = [-1] + [u // 2 for u in range(W - 1)]
        cu_seqlens = np.array([0, W], dtype=np.int32)

        rng = np.random.default_rng(23)
        x = rng.standard_normal((B * W, C)).astype(np.float16)
        w = (rng.standard_normal((C, 1, K)) * 0.25).astype(np.float16)
        bias = (rng.standard_normal((C,)) * 0.1).astype(np.float16)
        init_state = rng.standard_normal((B, C, K - 1)).astype(np.float16)

        ref_out = np.empty_like(x)
        for u in range(W):
            anc = _ancestors(parents_seq, u)
            taps = []
            need_state = K - len(anc)
            if need_state > 0:
                for s_idx in range(K - 1 - need_state, K - 1):
                    taps.append(init_state[0, :, s_idx].astype(np.float32))
            for node in anc[-K:]:
                taps.append(x[node].astype(np.float32))
            val = (np.stack(taps, axis=-1) * w[:, 0, :].astype(np.float32)).sum(axis=-1) + bias.astype(np.float32)
            ref_out[u] = (val * _sigmoid(val)).astype(np.float16)

        node = helper.make_node(
            "VarlenCausalConvWithState",
            ["x", "w", "cu", "b", "init", "", "", "", "", "", "", "", "", "parents"],
            ["y", "final_state"],
            domain="com.microsoft",
            activation="silu",
            state_update_capacity=0,
        )
        g = helper.make_graph(
            [node],
            "conv_tree_wide",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT16, [W, C]),
                helper.make_tensor_value_info("w", TensorProto.FLOAT16, [C, 1, K]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("b", TensorProto.FLOAT16, [C]),
                helper.make_tensor_value_info("init", TensorProto.FLOAT16, [1, C, K - 1]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, [W]),
            ],
            [
                helper.make_tensor_value_info("y", TensorProto.FLOAT16, [W, C]),
                helper.make_tensor_value_info("final_state", TensorProto.FLOAT16, [1, C, K - 1]),
            ],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
        sess = _make_cuda_session(self.ort, m)
        if sess is None:
            self.skipTest("CUDAExecutionProvider session unavailable")

        y_np, _ = sess.run(
            None,
            {
                "x": x,
                "w": w,
                "cu": cu_seqlens,
                "b": bias,
                "init": init_state,
                "parents": np.array(parents_seq, dtype=np.int32),
            },
        )
        np.testing.assert_allclose(y_np, ref_out, rtol=2e-3, atol=2e-3)

    def test_gated_delta_net_ragged_batch_and_cap32(self):
        # Ragged B=2 where seq 0 is linear S=1 (-2) and seq 1 is a W=32 tree with state_update_capacity=32.
        hq, hk, hv, dk, dv = 16, 16, 48, 128, 128
        W1 = 32
        parents_1 = [-1, *[u // 2 for u in range(W1 - 1)]]
        parents_all = np.array([-2, *parents_1], dtype=np.int32)
        total_tok = 1 + W1
        cap = 32
        scale = 1.0 / math.sqrt(dk)

        rng = np.random.default_rng(29)
        q = rng.standard_normal((total_tok, hq, dk)).astype(np.float16)
        k = rng.standard_normal((total_tok, hk, dk)).astype(np.float16)
        v = rng.standard_normal((total_tok, hv, dv)).astype(np.float16)
        decay_raw = rng.standard_normal((total_tok, hv)).astype(np.float16)
        beta_raw = rng.standard_normal((total_tok, hv)).astype(np.float16)
        s0 = (rng.standard_normal((2, hv, dv, dk)) * 0.1).astype(np.float32)
        a_log = np.zeros((hv,), dtype=np.float32)
        dt_bias = np.zeros((hv,), dtype=np.float32)

        ref_out = np.empty_like(v)
        for b_idx, (t_start, seq_parents) in enumerate([(0, [-1]), (1, parents_1)]):
            states = {-1: s0[b_idx].copy()}
            for u, p_id in enumerate(seq_parents):
                tok = t_start + u
                p_state = states[p_id].copy()
                qu = _l2_normalize(q[tok].astype(np.float32), eps=1e-12)
                ku = _l2_normalize(k[tok].astype(np.float32), eps=1e-12)
                g_u = np.exp(-np.exp(a_log) * _softplus(decay_raw[tok].astype(np.float32) + dt_bias))
                b_u = _sigmoid(beta_raw[tok].astype(np.float32))
                next_s = np.empty_like(p_state)
                for h in range(hv):
                    sh = p_state[h] * g_u[h]
                    pred = sh @ ku[h * hk // hv]
                    delta = b_u[h] * (v[tok, h].astype(np.float32) - pred)
                    sh = sh + np.outer(delta, ku[h * hk // hv])
                    next_s[h] = sh
                    ref_out[tok, h] = (sh @ qu[h * hq // hv] * scale).astype(np.float16)
                states[u] = next_s

        su_width = cap * (hv + hk * dk + hv * dv)
        node = helper.make_node(
            "GatedDeltaNet",
            ["q", "k", "v", "cu", "decay", "beta", "s0", "a_log", "dt_bias", "cap_cnt", "su_act", "", "", "parents"],
            ["out", "s_final", "su"],
            domain="com.microsoft",
            gate_activation="softplus",
            beta_activation="sigmoid",
            update_rule="gated_delta",
            qk_l2_norm=1,
            scale=scale,
            state_update_capacity=cap,
        )
        g = helper.make_graph(
            [node],
            "gdn_ragged_tree",
            [
                helper.make_tensor_value_info("q", TensorProto.FLOAT16, [total_tok, hq, dk]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, [total_tok, hk, dk]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, [total_tok, hv, dv]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [3]),
                helper.make_tensor_value_info("decay", TensorProto.FLOAT16, [total_tok, hv]),
                helper.make_tensor_value_info("beta", TensorProto.FLOAT16, [total_tok, hv]),
                helper.make_tensor_value_info("s0", TensorProto.FLOAT, [2, hv, dv, dk]),
                helper.make_tensor_value_info("a_log", TensorProto.FLOAT, [hv]),
                helper.make_tensor_value_info("dt_bias", TensorProto.FLOAT, [hv]),
                helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("su_act", TensorProto.INT32, [1]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, [total_tok]),
            ],
            [
                helper.make_tensor_value_info("out", TensorProto.FLOAT16, [total_tok, hv, dv]),
                helper.make_tensor_value_info("s_final", TensorProto.FLOAT, [2, hv, dv, dk]),
                helper.make_tensor_value_info("su", TensorProto.FLOAT, [2, su_width]),
            ],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
        sess = _make_cuda_session(self.ort, m)
        if sess is None:
            self.skipTest("CUDAExecutionProvider session unavailable")

        out_np, _, _ = sess.run(
            None,
            {
                "q": q,
                "k": k,
                "v": v,
                "cu": np.array([0, 1, total_tok], dtype=np.int32),
                "decay": decay_raw,
                "beta": beta_raw,
                "s0": s0,
                "a_log": a_log,
                "dt_bias": dt_bias,
                "cap_cnt": np.array([0, W1], dtype=np.int32),
                "su_act": np.array([2], dtype=np.int32),
                "parents": parents_all,
            },
        )
        np.testing.assert_allclose(out_np, ref_out, rtol=2e-3, atol=2e-3)

    def test_paged_attention_portable_fallback_and_sliding_window_tree(self):
        # group_size=4 (nh=16, nkv=4, non-XQA) exercises PagedDecodeSplitKV tree masking across window sizes
        # (including local_win=2 shorter than branch depth 4), omitted attention_metadata, and do_rotary=1.
        nh, nkv, hd = 16, 4, 128
        past_len = 40
        parents_seq = [-1, 0, 0, 2, 3, 4, 1, 6, 7, 2, 9, 10]
        W = len(parents_seq)
        blk_size = 256
        num_blks = 2
        scale = 1.0 / math.sqrt(hd)

        rng = np.random.default_rng(31)
        q = (rng.standard_normal((W, nh, hd)) * 0.2).astype(np.float16)
        k_new = (rng.standard_normal((W, nkv, hd)) * 0.2).astype(np.float16)
        v_new = (rng.standard_normal((W, nkv, hd)) * 0.2).astype(np.float16)
        k_cache = np.zeros((num_blks, blk_size, nkv, hd), dtype=np.float16)
        v_cache = np.zeros((num_blks, blk_size, nkv, hd), dtype=np.float16)
        k_cache[0, :past_len] = (rng.standard_normal((past_len, nkv, hd)) * 0.2).astype(np.float16)
        v_cache[0, :past_len] = (rng.standard_normal((past_len, nkv, hd)) * 0.2).astype(np.float16)

        k_all = np.concatenate([k_cache[0, :past_len], k_new], axis=0).astype(np.float32)
        v_all = np.concatenate([v_cache[0, :past_len], v_new], axis=0).astype(np.float32)
        for local_win, with_meta in ((24, True), (2, True), (-1, False)):
            with self.subTest(local_win=local_win, with_meta=with_meta):
                ref_out = np.empty((W, nh * hd), dtype=np.float16)
                for u in range(W):
                    anc = _ancestors(parents_seq, u)
                    if local_win > 0:
                        kept_anc = anc[-local_win:]
                        past_keep = max(0, local_win - len(anc))
                        allowed = list(range(max(0, past_len - past_keep), past_len)) + [past_len + a for a in kept_anc]
                    else:
                        allowed = list(range(past_len)) + [past_len + a for a in anc]
                    ku = np.repeat(k_all[allowed], nh // nkv, axis=1)
                    vu = np.repeat(v_all[allowed], nh // nkv, axis=1)
                    scores = np.einsum("hd,lhd->hl", q[u].astype(np.float32), ku) * scale
                    probs = _softmax(scores, axis=-1)
                    ref_out[u] = np.einsum("hl,lhd->hd", probs, vu).reshape(-1).astype(np.float16)

                inputs = (
                    ["q", "k", "v", "kc", "vc", "cu", "past", "bt"]
                    + [""] * 8
                    + (["meta"] if with_meta else [""])
                    + [""] * 6
                    + ["parents"]
                )
                node = helper.make_node(
                    "PagedAttention",
                    inputs,
                    ["out"],
                    domain="com.microsoft",
                    num_heads=nh,
                    kv_num_heads=nkv,
                    is_causal=1,
                    local_window_size=local_win,
                    scale=scale,
                )
                graph_inputs = [
                    helper.make_tensor_value_info("q", TensorProto.FLOAT16, [W, nh * hd]),
                    helper.make_tensor_value_info("k", TensorProto.FLOAT16, [W, nkv * hd]),
                    helper.make_tensor_value_info("v", TensorProto.FLOAT16, [W, nkv * hd]),
                    helper.make_tensor_value_info("kc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                    helper.make_tensor_value_info("vc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                    helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                    helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
                    helper.make_tensor_value_info("bt", TensorProto.INT32, [1, num_blks]),
                    helper.make_tensor_value_info("parents", TensorProto.INT32, [W]),
                ]
                if with_meta:
                    graph_inputs.insert(8, helper.make_tensor_value_info("meta", TensorProto.INT32, [3]))
                g = helper.make_graph(
                    [node],
                    "pa_tree_fallback",
                    graph_inputs,
                    [helper.make_tensor_value_info("out", TensorProto.FLOAT16, [W, nh * hd])],
                )
                m = helper.make_model(
                    g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
                )
                sess = _make_cuda_session(self.ort, m)
                if sess is None:
                    self.skipTest("CUDAExecutionProvider session unavailable")

                feeds = {
                    "q": q.reshape(W, nh * hd),
                    "k": k_new.reshape(W, nkv * hd),
                    "v": v_new.reshape(W, nkv * hd),
                    "kc": k_cache.copy(),
                    "vc": v_cache.copy(),
                    "cu": np.array([0, W], dtype=np.int32),
                    "past": np.array([past_len], dtype=np.int32),
                    "bt": np.arange(num_blks, dtype=np.int32).reshape(1, num_blks),
                    "parents": np.array(parents_seq, dtype=np.int32),
                }
                if with_meta:
                    feeds["meta"] = np.array([W, past_len + W, past_len], dtype=np.int32)
                (out_np,) = sess.run(None, feeds)
                np.testing.assert_allclose(out_np, ref_out, rtol=3e-3, atol=3e-3)

        # Verify do_rotary=1 assigns identical rotary position (past_len + 1) to siblings in [-1, 0, 0].
        sib_parents = [-1, 0, 0]
        W_sib = 3
        angles = np.outer(np.arange(128, dtype=np.float32), np.linspace(0.01, 0.2, hd // 2, dtype=np.float32))
        cos_c = np.cos(angles).astype(np.float16)
        sin_c = np.sin(angles).astype(np.float16)
        q_sib = np.tile((rng.standard_normal((1, nh * hd)) * 0.2).astype(np.float16), (W_sib, 1))
        k_sib = np.tile((rng.standard_normal((1, nkv * hd)) * 0.2).astype(np.float16), (W_sib, 1))
        v_sib = np.tile((rng.standard_normal((1, nkv * hd)) * 0.2).astype(np.float16), (W_sib, 1))
        rot_inputs = (
            ["q", "k", "v", "kc", "vc", "cu", "past", "bt", "cos", "sin"] + [""] * 6 + ["meta"] + [""] * 6 + ["parents"]
        )
        rot_node = helper.make_node(
            "PagedAttention",
            rot_inputs,
            ["out"],
            domain="com.microsoft",
            num_heads=nh,
            kv_num_heads=nkv,
            is_causal=1,
            do_rotary=1,
            scale=scale,
        )
        g_rot = helper.make_graph(
            [rot_node],
            "pa_tree_rotary",
            [
                helper.make_tensor_value_info("q", TensorProto.FLOAT16, [W_sib, nh * hd]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, [W_sib, nkv * hd]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, [W_sib, nkv * hd]),
                helper.make_tensor_value_info("kc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                helper.make_tensor_value_info("vc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
                helper.make_tensor_value_info("bt", TensorProto.INT32, [1, num_blks]),
                helper.make_tensor_value_info("cos", TensorProto.FLOAT16, [128, hd // 2]),
                helper.make_tensor_value_info("sin", TensorProto.FLOAT16, [128, hd // 2]),
                helper.make_tensor_value_info("meta", TensorProto.INT32, [3]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, [W_sib]),
            ],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT16, [W_sib, nh * hd])],
        )
        sess_rot = _make_cuda_session(
            self.ort,
            helper.make_model(
                g_rot, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            ),
        )
        if sess_rot is not None:
            (out_rot,) = sess_rot.run(
                None,
                {
                    "q": q_sib,
                    "k": k_sib,
                    "v": v_sib,
                    "kc": k_cache.copy(),
                    "vc": v_cache.copy(),
                    "cu": np.array([0, W_sib], dtype=np.int32),
                    "past": np.array([past_len], dtype=np.int32),
                    "bt": np.arange(num_blks, dtype=np.int32).reshape(1, num_blks),
                    "cos": cos_c,
                    "sin": sin_c,
                    "meta": np.array([W_sib, past_len + W_sib, past_len], dtype=np.int32),
                    "parents": np.array(sib_parents, dtype=np.int32),
                },
            )
            # Identical Q/K/V and identical ancestor chains [0, 1] vs [0, 2] at depth 1 must produce identical outputs!
            np.testing.assert_allclose(out_rot[1], out_rot[2], rtol=1e-3, atol=1e-3)

    def _run_short_gemm_worker(self, short_gemm_env: str | None):
        # The dispatch receipts of ORT_FPA_INTB_DEBUG go to stdout once the flag is read, so run in a subprocess.
        env = os.environ.copy()
        env["ORT_FPA_INTB_DEBUG"] = "1"
        env.pop("ORT_INT4_TC_SHORT_GEMM", None)
        if short_gemm_env is not None:
            env["ORT_INT4_TC_SHORT_GEMM"] = short_gemm_env
        package_root = str(Path(self.ort.__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--short-gemm-worker"],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-4000:])
        lines = result.stdout.splitlines()
        if "SKIP" in lines:
            self.skipTest("CUDAExecutionProvider device unavailable")
        self.assertIn("DONE", lines)
        receipts = {}
        case = None
        for line in lines:
            if line.startswith("CASE "):
                case = line[len("CASE ") :]
                receipts[case] = False
            elif case is not None and _SHORT_GEMM_RECEIPT in line:
                receipts[case] = True
        capability = next(line[len("CAPABILITY ") :] for line in lines if line.startswith("CAPABILITY "))
        return receipts, capability

    def test_matmul_nbits_fp16_and_bf16_short_gemm_m9_to_32(self):
        # FP16 and BF16 INT4 MatMulNBits with 9 <= M <= 32 (both K-warp counts) must match the reference. The
        # Tensor-Core short GEMM covers every case on sm_12x and none elsewhere.
        receipts, capability = self._run_short_gemm_worker(None)
        self.assertEqual(len(receipts), self._short_gemm_case_count(capability))
        if capability != "unknown":
            on_sm12x = capability.startswith("12.")
            self.assertEqual(receipts, dict.fromkeys(receipts, on_sm12x), f"compute capability {capability}")

    def test_matmul_nbits_fp16_and_bf16_short_gemm_disabled_fallback(self):
        # ORT_INT4_TC_SHORT_GEMM=0 sends the same cases to the default dispatch, which must also match the reference.
        receipts, capability = self._run_short_gemm_worker("0")
        self.assertEqual(receipts, dict.fromkeys(receipts, False))
        self.assertEqual(len(receipts), self._short_gemm_case_count(capability))

    @staticmethod
    def _short_gemm_case_count(capability: str) -> int:
        # Two N per dtype; the BF16 cases are skipped only on GPUs without BF16 support.
        dtypes = 1 if capability != "unknown" and int(capability.split(".")[0]) < 8 else 2
        return dtypes * 2 * len(_SHORT_GEMM_ROWS)

    def test_split_swiglu_single_input_fusion_and_vec128_bit_exact(self):
        # Verify Split(axis=-1) + Sigmoid + Mul + Mul fuses to 1-input SwiGLU (eliminating Split)
        # and matches unfused ORT_DISABLE_ALL bit-for-bit across aligned Vec128 and scalar fallback widths.
        ep_devs = [d for d in self.ort.get_ep_devices() if d.ep_name == "CUDAExecutionProvider"]
        if not ep_devs:
            self.skipTest("CUDAExecutionProvider device unavailable")

        rng = np.random.default_rng(77)
        for cols, use_split_input in ((256, False), (256, True), (122, False)):
            nodes = []
            inits = []
            if use_split_input:
                sp_arr = np.array([cols, cols], dtype=np.int64)
                inits.append(helper.make_tensor("sp", TensorProto.INT64, [2], sp_arr.tobytes(), raw=True))
                nodes.append(helper.make_node("Split", ["X", "sp"], ["G", "U"], axis=-1))
            else:
                nodes.append(helper.make_node("Split", ["X"], ["G", "U"], axis=-1, num_outputs=2))
            nodes.extend(
                [
                    helper.make_node("Sigmoid", ["G"], ["S"]),
                    helper.make_node("Mul", ["G", "S"], ["GS"]),
                    helper.make_node("Mul", ["GS", "U"], ["Y"]),
                ]
            )
            g = helper.make_graph(
                nodes,
                "split_swiglu_test",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT16, ["M", 2 * cols])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, ["M", cols])],
                inits,
            )
            m = helper.make_model(
                g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            )

            # Also build the QuickGelu + Mul reference (which Level-2 QuickGeluFusion produces before SwiGluFusion)
            # to verify 0-ULP bit-for-bit identity of 1-input SwiGLU + SwiGLUVec128Kernel.
            qg_nodes = [
                nodes[0],
                helper.make_node("QuickGelu", ["G"], ["GS"], domain="com.microsoft", alpha=1.0),
                nodes[-1],
            ]
            g_qg = helper.make_graph(
                qg_nodes,
                "split_quickgelu_ref",
                [helper.make_tensor_value_info("X", TensorProto.FLOAT16, ["M", 2 * cols])],
                [helper.make_tensor_value_info("Y", TensorProto.FLOAT16, ["M", cols])],
                inits,
            )
            m_qg = helper.make_model(
                g_qg, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            )

            so_ref = self.ort.SessionOptions()
            so_ref.graph_optimization_level = self.ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            so_ref.add_provider_for_devices([ep_devs[0]], {})
            sess_ref = self.ort.InferenceSession(m.SerializeToString(), sess_options=so_ref)
            sess_qg_ref = self.ort.InferenceSession(m_qg.SerializeToString(), sess_options=so_ref)

            with tempfile.TemporaryDirectory() as prof_dir:
                prof_prefix = os.path.join(prof_dir, "swiglu_fus_")
                so_opt = self.ort.SessionOptions()
                so_opt.graph_optimization_level = self.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                so_opt.enable_profiling = True
                so_opt.profile_file_prefix = prof_prefix
                so_opt.add_provider_for_devices([ep_devs[0]], {})
                sess_opt = self.ort.InferenceSession(m.SerializeToString(), sess_options=so_opt)

                for m_rows in (16, 1024):
                    x = rng.uniform(-8.0, 8.0, size=(m_rows, 2 * cols)).astype(np.float16)
                    (y_ref,) = sess_ref.run(None, {"X": x})
                    (y_qg_ref,) = sess_qg_ref.run(None, {"X": x})
                    (y_opt,) = sess_opt.run(None, {"X": x})
                    # 0-ULP bit-for-bit identical to Split + QuickGelu + Mul, and within 1 ULP of decomposed Sigmoid.
                    np.testing.assert_array_equal(y_opt.view(np.uint16), y_qg_ref.view(np.uint16))
                    np.testing.assert_allclose(y_opt, y_ref, rtol=5e-3, atol=5e-3)

                pfile = sess_opt.end_profiling()
                with open(pfile, encoding="utf-8") as f:
                    ev = json.load(f)
            op_names = [
                (e.get("args") or {}).get("op_name") for e in ev if isinstance(e, dict) and e.get("cat") == "Node"
            ]
            self.assertIn("SwiGLU", op_names)
            self.assertNotIn("Split", op_names)

    def _build_paged_attention_append_graph(self, nh, nkv, hd, q_len, blk_size, num_blks, is_causal, with_tree):
        kc_id = helper.make_node("Add", ["kc", "zero"], ["kc_buf"])
        vc_id = helper.make_node("Add", ["vc", "zero"], ["vc_buf"])
        inputs = [
            "qkv",
            "",
            "",
            "kc_buf",
            "vc_buf",
            "cu",
            "past",
            "bt",
            "cos",
            "sin",
            "",
            "",
            "qn",
            "kn",
            "",
            "",
            "meta",
        ]
        graph_inputs = [
            helper.make_tensor_value_info("qkv", TensorProto.FLOAT16, [q_len, (nh + 2 * nkv) * hd]),
            helper.make_tensor_value_info("kc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
            helper.make_tensor_value_info("vc", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
            helper.make_tensor_value_info("zero", TensorProto.FLOAT16, [1]),
            helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
            helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("bt", TensorProto.INT32, [1, num_blks]),
            helper.make_tensor_value_info("cos", TensorProto.FLOAT16, [128, hd // 2]),
            helper.make_tensor_value_info("sin", TensorProto.FLOAT16, [128, hd // 2]),
            helper.make_tensor_value_info("qn", TensorProto.FLOAT16, [hd]),
            helper.make_tensor_value_info("kn", TensorProto.FLOAT16, [hd]),
            helper.make_tensor_value_info("meta", TensorProto.INT32, [3]),
        ]
        if with_tree:
            inputs.extend(["", "", "", "", "", "", "parents"])
            graph_inputs.append(helper.make_tensor_value_info("parents", TensorProto.INT32, [q_len]))
        node = helper.make_node(
            "PagedAttention",
            inputs,
            ["out"],
            domain="com.microsoft",
            num_heads=nh,
            kv_num_heads=nkv,
            is_causal=is_causal,
            do_rotary=1,
            rotary_interleaved=0,
            qk_norm_epsilon=1e-6,
        )
        rsum = helper.make_node("ReduceMean", ["out"], ["out_mean"], keepdims=0)
        dep = helper.make_node("Mul", ["out_mean", "zero"], ["dep"])
        pk_node = helper.make_node("Add", ["kc_buf", "dep"], ["pk"])
        pv_node = helper.make_node("Add", ["vc_buf", "dep"], ["pv"])
        g = helper.make_graph(
            [kc_id, vc_id, node, rsum, dep, pk_node, pv_node],
            "pa_kv_append_only",
            graph_inputs,
            [
                helper.make_tensor_value_info("out", TensorProto.FLOAT16, [q_len, nh * hd]),
                helper.make_tensor_value_info("pk", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
                helper.make_tensor_value_info("pv", TensorProto.FLOAT16, [num_blks, blk_size, nkv, hd]),
            ],
        )
        return helper.make_model(
            g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )

    def _paged_attention_append_feed(self, nh, nkv, hd, past_len, q_len, blk_size, num_blks, seed):
        rng = np.random.default_rng(seed)
        qkv = (rng.standard_normal((q_len, (nh + 2 * nkv) * hd)) * 0.25).astype(np.float16)
        kc0 = np.zeros((num_blks, blk_size, nkv, hd), dtype=np.float16)
        vc0 = np.zeros((num_blks, blk_size, nkv, hd), dtype=np.float16)
        kc0[0, :past_len] = (rng.standard_normal((past_len, nkv, hd)) * 0.2).astype(np.float16)
        vc0[0, :past_len] = (rng.standard_normal((past_len, nkv, hd)) * 0.2).astype(np.float16)
        base_feed = {
            "qkv": qkv,
            "zero": np.zeros((1,), dtype=np.float16),
            "cu": np.array([0, q_len], dtype=np.int32),
            "past": np.array([past_len], dtype=np.int32),
            "bt": np.arange(num_blks, dtype=np.int32).reshape(1, num_blks),
            "cos": np.ones((128, hd // 2), dtype=np.float16),
            "sin": np.zeros((128, hd // 2), dtype=np.float16),
            "qn": np.ones((hd,), dtype=np.float16),
            "kn": np.ones((hd,), dtype=np.float16),
        }
        return base_feed, kc0, vc0

    def test_paged_attention_kv_append_only_metadata(self):
        # PagedAttention with attention_metadata[2] == -2 appends exact normalized/rotated K/V while skipping
        # attention compute and zeroing output, for both causal and non-causal nodes.
        nh, nkv, hd = 8, 4, 64
        past_len, q_len = 12, 16
        blk_size, num_blks = 256, 2
        for is_causal in (0, 1):
            with self.subTest(is_causal=is_causal):
                m = self._build_paged_attention_append_graph(
                    nh, nkv, hd, q_len, blk_size, num_blks, is_causal=is_causal, with_tree=False
                )
                sess = _make_cuda_session(self.ort, m)
                if sess is None:
                    self.skipTest("CUDAExecutionProvider session unavailable")
                base_feed, kc0, vc0 = self._paged_attention_append_feed(
                    nh, nkv, hd, past_len, q_len, blk_size, num_blks, seed=91
                )
                _, pk_ref, pv_ref = sess.run(
                    None,
                    {
                        **base_feed,
                        "kc": kc0.copy(),
                        "vc": vc0.copy(),
                        "meta": np.array([q_len, past_len + q_len, 0], dtype=np.int32),
                    },
                )
                out_fast, pk_fast, pv_fast = sess.run(
                    None,
                    {
                        **base_feed,
                        "kc": kc0.copy(),
                        "vc": vc0.copy(),
                        "meta": np.array([q_len, past_len + q_len, -2], dtype=np.int32),
                    },
                )
                np.testing.assert_array_equal(pk_fast.view(np.uint16), pk_ref.view(np.uint16))
                np.testing.assert_array_equal(pv_fast.view(np.uint16), pv_ref.view(np.uint16))
                np.testing.assert_array_equal(out_fast, np.zeros_like(out_fast))

    def test_paged_attention_all_linear_tree_parent_ids_long_prefill(self):
        # A causal prefill longer than the 32-token tree limit through a tree-capable graph binds
        # tree_parent_ids filled with -2. It must run as ordinary linear attention (FlashAttention stays
        # eligible) and match the same graph without tree_parent_ids.
        nh, nkv, hd = 8, 4, 64
        past_len, q_len = 0, 64
        blk_size, num_blks = 256, 2
        m_tree = self._build_paged_attention_append_graph(
            nh, nkv, hd, q_len, blk_size, num_blks, is_causal=1, with_tree=True
        )
        m_ref = self._build_paged_attention_append_graph(
            nh, nkv, hd, q_len, blk_size, num_blks, is_causal=1, with_tree=False
        )
        sess_tree = _make_cuda_session(self.ort, m_tree)
        sess_ref = _make_cuda_session(self.ort, m_ref)
        if sess_tree is None or sess_ref is None:
            self.skipTest("CUDAExecutionProvider session unavailable")
        base_feed, kc0, vc0 = self._paged_attention_append_feed(
            nh, nkv, hd, past_len, q_len, blk_size, num_blks, seed=92
        )
        meta = np.array([q_len, past_len + q_len, 0], dtype=np.int32)
        out_ref, pk_ref, pv_ref = sess_ref.run(None, {**base_feed, "kc": kc0.copy(), "vc": vc0.copy(), "meta": meta})
        out_tree, pk_tree, pv_tree = sess_tree.run(
            None,
            {
                **base_feed,
                "kc": kc0.copy(),
                "vc": vc0.copy(),
                "meta": meta,
                "parents": np.full((q_len,), -2, dtype=np.int32),
            },
        )
        np.testing.assert_array_equal(out_tree.view(np.uint16), out_ref.view(np.uint16))
        np.testing.assert_array_equal(pk_tree.view(np.uint16), pk_ref.view(np.uint16))
        np.testing.assert_array_equal(pv_tree.view(np.uint16), pv_ref.view(np.uint16))

    def test_paged_attention_revalidates_reused_tree_metadata_buffer(self):
        nh, nkv, hd, q_len = 8, 4, 64, 4
        blk_size, num_blks = 256, 2
        model = self._build_paged_attention_append_graph(
            nh, nkv, hd, q_len, blk_size, num_blks, is_causal=1, with_tree=True
        )
        graph = model.graph
        second_attention = onnx.NodeProto()
        second_attention.CopyFrom(graph.node[2])
        graph.node[2].input[-1] = "first_parents"
        second_attention.input[3] = "second_kc"
        second_attention.input[4] = "second_vc"
        second_attention.input[-1] = "second_parents"
        second_attention.output[0] = "second_out"
        graph.node.insert(0, helper.make_node("Neg", ["parents"], ["first_parents"]))
        graph.node.extend(
            [
                helper.make_node("Cast", ["dep"], ["zero_i32"], to=TensorProto.INT32),
                helper.make_node("Add", ["next_parents", "zero_i32"], ["second_parents"]),
                helper.make_node("Add", ["kc", "zero"], ["second_kc"]),
                helper.make_node("Add", ["vc", "zero"], ["second_vc"]),
                second_attention,
            ]
        )
        graph.input.append(helper.make_tensor_value_info("next_parents", TensorProto.INT32, [q_len]))
        for name in ("first_parents", "second_parents"):
            graph.output.append(helper.make_tensor_value_info(name, TensorProto.INT32, [q_len]))
        graph.output.append(helper.make_tensor_value_info("second_out", TensorProto.FLOAT16, [q_len, nh * hd]))

        sess = _make_cuda_session(self.ort, model)
        if sess is None:
            self.skipTest("CUDAExecutionProvider session unavailable")
        feeds, kc, vc = self._paged_attention_append_feed(nh, nkv, hd, 0, q_len, blk_size, num_blks, seed=95)
        feeds.update(
            kc=kc,
            vc=vc,
            meta=np.array([q_len, q_len, 0], dtype=np.int32),
            parents=np.full(q_len, 2, dtype=np.int32),
            next_parents=np.array([-1, 0, 0, 1], dtype=np.int32),
        )
        # Both intermediates are graph outputs so I/O binding can force the same GPU address. The data dependency
        # through `dep` ensures the second write happens only after the first attention consumes the all-linear IDs.
        storage = self.ort.OrtValue.ortvalue_from_numpy(np.empty(q_len, dtype=np.int32), "cuda", 0)
        io = sess.io_binding()
        for name, value in feeds.items():
            io.bind_cpu_input(name, value)
        for output in graph.output:
            if output.name in ("first_parents", "second_parents"):
                io.bind_ortvalue_output(output.name, storage)
            else:
                io.bind_output(output.name)
        sess.run_with_iobinding(io)
        io.synchronize_outputs()
        outputs = dict(zip((output.name for output in graph.output), io.get_outputs(), strict=True))
        for name in ("first_parents", "second_parents"):
            self.assertEqual(outputs[name].data_ptr(), storage.data_ptr())
        np.testing.assert_array_equal(storage.numpy(), feeds["next_parents"])

        io.bind_cpu_input("next_parents", np.array([0, 0, 1, 2], dtype=np.int32))
        with self.assertRaisesRegex(Exception, "topological order"):
            sess.run_with_iobinding(io)

    def test_paged_attention_rejects_short_tree_row_beside_long_linear_row(self):
        # The tree-capable backends size their launches by the batch's longest row, so a 4-token tree row next to a
        # 40-token linear row exceeds the 32-token tree limit. The step must fail with an explicit error instead of
        # applying the tree limit silently or running the linear row on a tree kernel.
        nh, nkv, hd = 8, 4, 64
        tree_len, linear_len = 4, 40
        q_len = tree_len + linear_len
        blk_size, num_blks = 256, 4
        m = self._build_paged_attention_append_graph(
            nh, nkv, hd, q_len, blk_size, num_blks, is_causal=1, with_tree=True
        )
        for vi in m.graph.input:
            dims = vi.type.tensor_type.shape.dim
            if vi.name == "cu":
                dims[0].dim_param = "batch_plus_one"
            elif vi.name in ("past", "bt"):
                dims[0].dim_param = "batch"
        sess = _make_cuda_session(self.ort, m)
        if sess is None:
            self.skipTest("CUDAExecutionProvider session unavailable")
        base_feed, kc0, vc0 = self._paged_attention_append_feed(nh, nkv, hd, 0, q_len, blk_size, num_blks, seed=93)
        feed = {
            **base_feed,
            "kc": kc0,
            "vc": vc0,
            "cu": np.array([0, tree_len, q_len], dtype=np.int32),
            "past": np.zeros((2,), dtype=np.int32),
            # Each sequence owns two blocks; the unused table entries are never read.
            "bt": np.array([[0, 1, 0, 0], [2, 3, 0, 0]], dtype=np.int32),
            "parents": np.array([-1, 0, 0, 1] + [-2] * linear_len, dtype=np.int32),
        }
        for meta in ([linear_len, linear_len, 0], [0, 0, 0]):
            with self.subTest(meta=meta), self.assertRaisesRegex(Exception, "including linear rows"):
                sess.run(None, {**feed, "meta": np.array(meta, dtype=np.int32)})

    def test_gated_delta_net_non_tree_state_update_capacity_33(self):
        # Non-tree GatedDeltaNet models with state_update_capacity > 32 must still load and execute on both
        # CPU and CUDA providers; binding tree_parent_ids with capacity > 32 must be rejected cleanly.
        hq, hk, hv, dk, dv = 2, 2, 4, 64, 64
        cap = 33
        seq_len = 4
        su_w = cap * (hv + hk * dk + hv * dv)

        def build_model(with_tree: bool):
            ins = ["q", "k", "v", "cu", "decay", "beta", "s0", "a_log", "dt_bias", "cap_cnt", "su_act"]
            vis = [
                helper.make_tensor_value_info("q", TensorProto.FLOAT16, [seq_len, hq, dk]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, [seq_len, hk, dk]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, [seq_len, hv, dv]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("decay", TensorProto.FLOAT16, [seq_len, hv]),
                helper.make_tensor_value_info("beta", TensorProto.FLOAT16, [seq_len, hv]),
                helper.make_tensor_value_info("s0", TensorProto.FLOAT, [1, hv, dv, dk]),
                helper.make_tensor_value_info("a_log", TensorProto.FLOAT, [hv]),
                helper.make_tensor_value_info("dt_bias", TensorProto.FLOAT, [hv]),
                helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, [1]),
                helper.make_tensor_value_info("su_act", TensorProto.INT32, [1]),
            ]
            if with_tree:
                ins.extend(["", "", "parents"])
                vis.append(helper.make_tensor_value_info("parents", TensorProto.INT32, [seq_len]))
            node = helper.make_node(
                "GatedDeltaNet",
                ins,
                ["out", "s_final", "su"],
                domain="com.microsoft",
                update_rule="gated_delta",
                gate_activation="softplus",
                beta_activation="sigmoid",
                qk_l2_norm=1,
                scale=1.0 / math.sqrt(dk),
                state_update_capacity=cap,
            )
            g = helper.make_graph(
                [node],
                "gdn_cap33",
                vis,
                [
                    helper.make_tensor_value_info("out", TensorProto.FLOAT16, [seq_len, hv, dv]),
                    helper.make_tensor_value_info("s_final", TensorProto.FLOAT, [1, hv, dv, dk]),
                    helper.make_tensor_value_info("su", TensorProto.FLOAT, [1, su_w]),
                ],
            )
            return helper.make_model(
                g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            )

        rng = np.random.default_rng(343761)
        feeds = {
            "q": rng.standard_normal((seq_len, hq, dk)).astype(np.float16),
            "k": rng.standard_normal((seq_len, hk, dk)).astype(np.float16),
            "v": rng.standard_normal((seq_len, hv, dv)).astype(np.float16),
            "cu": np.array([0, seq_len], dtype=np.int32),
            "decay": rng.standard_normal((seq_len, hv)).astype(np.float16),
            "beta": rng.standard_normal((seq_len, hv)).astype(np.float16),
            "s0": (rng.standard_normal((1, hv, dv, dk)) * 0.1).astype(np.float32),
            "a_log": np.zeros((hv,), dtype=np.float32),
            "dt_bias": np.zeros((hv,), dtype=np.float32),
            "cap_cnt": np.array([seq_len], dtype=np.int32),
            "su_act": np.array([1], dtype=np.int32),
        }
        m_plain = build_model(False)
        cpu_plain = _make_cpu_session(self.ort, m_plain)
        out_cpu, sf_cpu, su_cpu = cpu_plain.run(None, feeds)

        def captured_entries(su):
            # Each row packs decay [cap, hv], key [cap, hk, dk] and delta [cap, hv, dv]; only the first
            # min(capture_count, cap, seq_len) entries of each section are written.
            n_cap = min(seq_len, cap)
            row = su[0]
            key_start = cap * hv
            delta_start = key_start + cap * hk * dk
            return (
                row[:key_start].reshape(cap, hv)[:n_cap],
                row[key_start:delta_start].reshape(cap, hk, dk)[:n_cap],
                row[delta_start:].reshape(cap, hv, dv)[:n_cap],
            )

        cuda_plain = _make_cuda_session(self.ort, m_plain)
        if cuda_plain is not None:
            out_cuda, sf_cuda, su_cuda = cuda_plain.run(None, feeds)
            np.testing.assert_allclose(out_cuda, out_cpu, rtol=2e-3, atol=2e-3)
            np.testing.assert_allclose(sf_cuda, sf_cpu, rtol=1e-3, atol=1e-3)
            for name, got, ref in zip(
                ("decay", "key", "delta"), captured_entries(su_cuda), captured_entries(su_cpu), strict=True
            ):
                np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-3, err_msg=name)

        # Tree mode with capacity 33 must fail cleanly on both CPU and CUDA.
        m_tree = build_model(True)
        tree_feeds = {**feeds, "parents": np.array([-1, 0, 1, 2], dtype=np.int32)}
        with self.assertRaisesRegex(Exception, r"state_update_capacity (<= 32|must be in \[0, 32\])"):
            _make_cpu_session(self.ort, m_tree).run(None, tree_feeds)
        with self.assertRaisesRegex(Exception, r"state_update_capacity (<= 32|must be in \[0, 32\])"):
            cuda_tree = _make_cuda_session(self.ort, m_tree)
            if cuda_tree is None:
                raise RuntimeError("state_update_capacity <= 32")
            cuda_tree.run(None, tree_feeds)

    def test_tree_parent_ids_topological_validation_leaves_state_and_cache_unchanged(self):
        # Invalid tree_parent_ids (self-parent, forward parent, mid-sequence -2, mixed linear row) must be
        # rejected across VarlenCausalConvWithState, GatedDeltaNet (CPU & CUDA), and PagedAttention (CUDA)
        # before modifying any state or KV cache.
        bad_trees = (
            [0, 0, 1],  # self-parent at t=0
            [-1, 2, 1],  # forward parent at t=1
            [-1, -2, 0],  # -2 sentinel mid-sequence
            [-2, 0, 1],  # mixed linear-mode sequence
        )
        W = 3

        # 1. VarlenCausalConvWithState (CPU & CUDA)
        C, K = 16, 4
        conv_node = helper.make_node(
            "VarlenCausalConvWithState",
            ["x", "w", "cu", "bias", "init_s", "", "", "", "", "", "", "", "", "parents"],
            ["y", "final_s"],
            domain="com.microsoft",
            activation="silu",
        )
        conv_g = helper.make_graph(
            [conv_node],
            "conv_bad_tree",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT16, [W, C]),
                helper.make_tensor_value_info("w", TensorProto.FLOAT16, [C, 1, K]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("bias", TensorProto.FLOAT16, [C]),
                helper.make_tensor_value_info("init_s", TensorProto.FLOAT16, [1, C, K - 1]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, [W]),
            ],
            [
                helper.make_tensor_value_info("y", TensorProto.FLOAT16, [W, C]),
                helper.make_tensor_value_info("final_s", TensorProto.FLOAT16, [1, C, K - 1]),
            ],
        )
        conv_m = helper.make_model(
            conv_g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        conv_sessions = [("CPU", _make_cpu_session(self.ort, conv_m))]
        cuda_conv = _make_cuda_session(self.ort, conv_m)
        if cuda_conv is not None:
            conv_sessions.append(("CUDA", cuda_conv))
        init_s = np.full((1, C, K - 1), 1.5, dtype=np.float16)
        for ep, sess in conv_sessions:
            for bad in bad_trees:
                s_copy = init_s.copy()
                with self.subTest(op="VarlenCausalConvWithState", ep=ep, bad=bad):
                    with self.assertRaisesRegex(Exception, "topological order|linear-mode sequence"):
                        sess.run(
                            None,
                            {
                                "x": np.ones((W, C), dtype=np.float16),
                                "w": np.ones((C, 1, K), dtype=np.float16),
                                "cu": np.array([0, W], dtype=np.int32),
                                "init_s": s_copy,
                                "bias": np.zeros((C,), dtype=np.float16),
                                "parents": np.array(bad, dtype=np.int32),
                            },
                        )
                    np.testing.assert_array_equal(s_copy, init_s)

        # 2. GatedDeltaNet (CPU & CUDA)
        hq, hk, hv, dk, dv = 2, 2, 4, 64, 64
        gdn_node = helper.make_node(
            "GatedDeltaNet",
            ["q", "k", "v", "cu", "decay", "beta", "s0", "a_log", "dt_bias", "", "", "", "", "parents"],
            ["out", "s_final"],
            domain="com.microsoft",
            update_rule="gated_delta",
            gate_activation="softplus",
            beta_activation="sigmoid",
            qk_l2_norm=1,
            scale=1.0 / math.sqrt(dk),
        )
        gdn_g = helper.make_graph(
            [gdn_node],
            "gdn_bad_tree",
            [
                helper.make_tensor_value_info("q", TensorProto.FLOAT16, [W, hq, dk]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, [W, hk, dk]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, [W, hv, dv]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("decay", TensorProto.FLOAT16, [W, hv]),
                helper.make_tensor_value_info("beta", TensorProto.FLOAT16, [W, hv]),
                helper.make_tensor_value_info("s0", TensorProto.FLOAT, [1, hv, dv, dk]),
                helper.make_tensor_value_info("a_log", TensorProto.FLOAT, [hv]),
                helper.make_tensor_value_info("dt_bias", TensorProto.FLOAT, [hv]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, [W]),
            ],
            [
                helper.make_tensor_value_info("out", TensorProto.FLOAT16, [W, hv, dv]),
                helper.make_tensor_value_info("s_final", TensorProto.FLOAT, [1, hv, dv, dk]),
            ],
        )
        gdn_m = helper.make_model(
            gdn_g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        gdn_sessions = [("CPU", _make_cpu_session(self.ort, gdn_m))]
        cuda_gdn = _make_cuda_session(self.ort, gdn_m)
        if cuda_gdn is not None:
            gdn_sessions.append(("CUDA", cuda_gdn))
        s0_orig = np.full((1, hv, dv, dk), 2.25, dtype=np.float32)
        for ep, sess in gdn_sessions:
            for bad in bad_trees:
                s0_copy = s0_orig.copy()
                with self.subTest(op="GatedDeltaNet", ep=ep, bad=bad):
                    with self.assertRaisesRegex(Exception, "topological order|linear-mode sequence"):
                        sess.run(
                            None,
                            {
                                "q": np.ones((W, hq, dk), dtype=np.float16),
                                "k": np.ones((W, hk, dk), dtype=np.float16),
                                "v": np.ones((W, hv, dv), dtype=np.float16),
                                "cu": np.array([0, W], dtype=np.int32),
                                "decay": np.zeros((W, hv), dtype=np.float16),
                                "beta": np.zeros((W, hv), dtype=np.float16),
                                "s0": s0_copy,
                                "a_log": np.zeros((hv,), dtype=np.float32),
                                "dt_bias": np.zeros((hv,), dtype=np.float32),
                                "parents": np.array(bad, dtype=np.int32),
                            },
                        )
                    np.testing.assert_array_equal(s0_copy, s0_orig)

        # 3. PagedAttention (CUDA) — bind KV caches in place via IO binding and assert cache stays unchanged.
        nh, nkv, hd, blk_size = 8, 4, 64, 32
        pa_inputs = ["q", "k", "v", "kc", "vc", "cu", "past", "bt"] + [""] * 8 + ["meta"] + [""] * 6 + ["parents"]
        pa_node = helper.make_node(
            "PagedAttention",
            pa_inputs,
            ["out", "kc_out", "vc_out"],
            domain="com.microsoft",
            num_heads=nh,
            kv_num_heads=nkv,
            is_causal=1,
            scale=1.0 / math.sqrt(hd),
        )
        pa_g = helper.make_graph(
            [pa_node],
            "pa_bad_tree",
            [
                helper.make_tensor_value_info("q", TensorProto.FLOAT16, [W, nh * hd]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, [W, nkv * hd]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, [W, nkv * hd]),
                helper.make_tensor_value_info("kc", TensorProto.FLOAT16, [2, blk_size, nkv, hd]),
                helper.make_tensor_value_info("vc", TensorProto.FLOAT16, [2, blk_size, nkv, hd]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
                helper.make_tensor_value_info("bt", TensorProto.INT32, [1, 2]),
                helper.make_tensor_value_info("meta", TensorProto.INT32, [3]),
                helper.make_tensor_value_info("parents", TensorProto.INT32, [W]),
            ],
            [
                helper.make_tensor_value_info("out", TensorProto.FLOAT16, [W, nh * hd]),
                helper.make_tensor_value_info("kc_out", TensorProto.FLOAT16, [2, blk_size, nkv, hd]),
                helper.make_tensor_value_info("vc_out", TensorProto.FLOAT16, [2, blk_size, nkv, hd]),
            ],
        )
        pa_m = helper.make_model(
            pa_g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        cuda_pa = _make_cuda_session(self.ort, pa_m)
        if cuda_pa is not None:
            kc_orig = np.full((2, blk_size, nkv, hd), 3.0, dtype=np.float16)
            vc_orig = np.full((2, blk_size, nkv, hd), -2.0, dtype=np.float16)
            for bad in bad_trees:
                with self.subTest(op="PagedAttention", bad=bad):
                    kc_dev = self.ort.OrtValue.ortvalue_from_numpy(kc_orig.copy(), "cuda", 0)
                    vc_dev = self.ort.OrtValue.ortvalue_from_numpy(vc_orig.copy(), "cuda", 0)
                    out_dev = self.ort.OrtValue.ortvalue_from_numpy(np.zeros((W, nh * hd), dtype=np.float16), "cuda", 0)
                    io = cuda_pa.io_binding()
                    io.bind_cpu_input("q", np.ones((W, nh * hd), dtype=np.float16))
                    io.bind_cpu_input("k", np.ones((W, nkv * hd), dtype=np.float16))
                    io.bind_cpu_input("v", np.ones((W, nkv * hd), dtype=np.float16))
                    io.bind_ortvalue_input("kc", kc_dev)
                    io.bind_ortvalue_input("vc", vc_dev)
                    io.bind_cpu_input("cu", np.array([0, W], dtype=np.int32))
                    io.bind_cpu_input("past", np.array([0], dtype=np.int32))
                    io.bind_cpu_input("bt", np.array([[0, 1]], dtype=np.int32))
                    io.bind_cpu_input("meta", np.array([W, W, 0], dtype=np.int32))
                    io.bind_cpu_input("parents", np.array(bad, dtype=np.int32))
                    io.bind_ortvalue_output("out", out_dev)
                    io.bind_ortvalue_output("kc_out", kc_dev)
                    io.bind_ortvalue_output("vc_out", vc_dev)
                    with self.assertRaisesRegex(Exception, "topological order|linear-mode sequence"):
                        cuda_pa.run_with_iobinding(io)
                    np.testing.assert_array_equal(kc_dev.numpy(), kc_orig)
                    np.testing.assert_array_equal(vc_dev.numpy(), vc_orig)

    def test_paged_attention_spec_dec_backend_selection_widths_8_9_16(self):
        # Verify separate XQA vs portable speculative-decode width limits on quantized INT8 cache (H256, G=6):
        # - Without tree_parent_ids: width 8 -> XQA, widths 9 & 16 -> DECODER_ATTENTION (portable, NOT FlashAttention).
        # - With tree_parent_ids: widths 8, 9, 16 -> XQA when XQA enabled; DECODER_ATTENTION when XQA disabled.
        nh, nkv, hd, blk_size, num_blks, past_len = 24, 4, 256, 256, 4, 64
        scale = 1.0 / math.sqrt(hd)
        rng = np.random.default_rng(343762)

        def build_int8_pa(w: int, with_tree: bool):
            ins = ["q", "k", "v", "kc", "vc", "cu", "past", "bt", "", "", "", "", "", "", "ks", "vs", "meta"]
            vis = [
                helper.make_tensor_value_info("q", TensorProto.FLOAT16, [w, nh * hd]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, [w, nkv * hd]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, [w, nkv * hd]),
                helper.make_tensor_value_info("kc", TensorProto.INT8, [num_blks, blk_size, nkv, hd]),
                helper.make_tensor_value_info("vc", TensorProto.INT8, [num_blks, blk_size, nkv, hd]),
                helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
                helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
                helper.make_tensor_value_info("bt", TensorProto.INT32, [1, num_blks]),
                helper.make_tensor_value_info("ks", TensorProto.FLOAT, [1]),
                helper.make_tensor_value_info("vs", TensorProto.FLOAT, [1]),
                helper.make_tensor_value_info("meta", TensorProto.INT32, [3]),
            ]
            if with_tree:
                ins.extend([""] * 6 + ["parents"])
                vis.append(helper.make_tensor_value_info("parents", TensorProto.INT32, [w]))
            node = helper.make_node(
                "PagedAttention",
                ins,
                ["out"],
                domain="com.microsoft",
                num_heads=nh,
                kv_num_heads=nkv,
                is_causal=1,
                scale=scale,
                k_quant_type="PER_TENSOR",
                v_quant_type="PER_TENSOR",
            )
            g = helper.make_graph(
                [node], "pa_int8_width", vis, [helper.make_tensor_value_info("out", TensorProto.FLOAT16, [w, nh * hd])]
            )
            return helper.make_model(
                g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            )

        for width in (8, 9, 16):
            base_feeds = {
                "q": (rng.standard_normal((width, nh * hd)) * 0.2).astype(np.float16),
                "k": (rng.standard_normal((width, nkv * hd)) * 0.2).astype(np.float16),
                "v": (rng.standard_normal((width, nkv * hd)) * 0.2).astype(np.float16),
                "kc": rng.integers(-60, 61, size=(num_blks, blk_size, nkv, hd), dtype=np.int8),
                "vc": rng.integers(-60, 61, size=(num_blks, blk_size, nkv, hd), dtype=np.int8),
                "cu": np.array([0, width], dtype=np.int32),
                "past": np.array([past_len], dtype=np.int32),
                "bt": np.arange(num_blks, dtype=np.int32).reshape(1, num_blks),
                "ks": np.array([0.02], dtype=np.float32),
                "vs": np.array([0.02], dtype=np.float32),
                "meta": np.array([width, past_len + width, past_len], dtype=np.int32),
            }
            # Without tree_parent_ids
            m_no_tree = build_int8_pa(width, False)
            outs, kernel = _run_paged_attention_capture_backend(
                self.ort, m_no_tree, base_feeds, {"ep.cuda.paged_attention_enable_xqa": "1"}
            )
            if outs is None:
                self.skipTest("CUDAExecutionProvider session unavailable")
            expected_no_tree = "XQA" if width == 8 else "DECODER_ATTENTION"
            with self.subTest(with_tree=False, width=width):
                self.assertEqual(kernel, expected_no_tree)

            # With tree_parent_ids: both XQA (enabled) and portable (disabled) must dispatch cleanly.
            m_tree = build_int8_pa(width, True)
            tree_feeds = {**base_feeds, "parents": np.array([-1, *range(width - 1)], dtype=np.int32)}
            outs_xqa, kernel_xqa = _run_paged_attention_capture_backend(
                self.ort, m_tree, tree_feeds, {"ep.cuda.paged_attention_enable_xqa": "1"}
            )
            outs_port, kernel_port = _run_paged_attention_capture_backend(
                self.ort, m_tree, tree_feeds, {"ep.cuda.paged_attention_enable_xqa": "0"}
            )
            with self.subTest(with_tree=True, width=width):
                self.assertEqual(kernel_xqa, "XQA")
                self.assertEqual(kernel_port, "DECODER_ATTENTION")
                np.testing.assert_allclose(outs_xqa[0], outs_port[0], rtol=1e-2, atol=1e-2)

    def test_paged_attention_relative_bias_rejects_tree_parent_ids(self):
        # Explicit unsupported-case coverage: relative-position PagedAttention rejects tree_parent_ids.
        blk_size = 32
        inputs = [
            helper.make_tensor_value_info("q", TensorProto.BFLOAT16, [2, 3072]),
            helper.make_tensor_value_info("kv", TensorProto.BFLOAT16, [2, 2048]),
            helper.make_tensor_value_info("kc", TensorProto.FLOAT16, [2, blk_size, 8, 128]),
            helper.make_tensor_value_info("vc", TensorProto.FLOAT16, [2, blk_size, 8, 128]),
            helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
            helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("bt", TensorProto.INT32, [1, 2]),
            helper.make_tensor_value_info("meta", TensorProto.INT32, [3]),
            helper.make_tensor_value_info("r", TensorProto.BFLOAT16, [2, 384]),
            helper.make_tensor_value_info("rb", TensorProto.FLOAT, [16, 1024]),
            helper.make_tensor_value_info("parents", TensorProto.INT32, [2]),
        ]
        node_in = [
            "q",
            "kv",
            "",
            "kc",
            "vc",
            "cu",
            "past",
            "bt",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "meta",
            "r",
            "rb",
            "",
            "",
            "",
            "",
            "parents",
        ]
        node = helper.make_node(
            "PagedAttention",
            node_in,
            ["out", "kc_out", "vc_out"],
            domain="com.microsoft",
            num_heads=24,
            kv_num_heads=8,
            is_causal=1,
        )
        g = helper.make_graph(
            [node],
            "pa_rel_tree_unsupported",
            inputs,
            [
                helper.make_tensor_value_info("out", TensorProto.BFLOAT16, [2, 3072]),
                helper.make_tensor_value_info("kc_out", TensorProto.FLOAT16, [2, blk_size, 8, 128]),
                helper.make_tensor_value_info("vc_out", TensorProto.FLOAT16, [2, blk_size, 8, 128]),
            ],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
        sess = _make_cuda_session(self.ort, m)
        if sess is None:
            self.skipTest("CUDAExecutionProvider session unavailable")

        q_u16 = np.zeros((2, 3072), dtype=np.uint16)
        kv_u16 = np.zeros((2, 2048), dtype=np.uint16)
        r_u16 = np.zeros((2, 384), dtype=np.uint16)
        kc = np.zeros((2, blk_size, 8, 128), dtype=np.float16)
        vc = np.zeros((2, blk_size, 8, 128), dtype=np.float16)
        io = sess.io_binding()
        io.bind_ortvalue_input("q", self.ort.OrtValue.ortvalue_from_numpy_with_onnx_type(q_u16, TensorProto.BFLOAT16))
        io.bind_ortvalue_input("kv", self.ort.OrtValue.ortvalue_from_numpy_with_onnx_type(kv_u16, TensorProto.BFLOAT16))
        kc_dev = self.ort.OrtValue.ortvalue_from_numpy(kc, "cuda", 0)
        vc_dev = self.ort.OrtValue.ortvalue_from_numpy(vc, "cuda", 0)
        out_dev = self.ort.OrtValue.ortvalue_from_numpy_with_onnx_type(q_u16.copy(), TensorProto.BFLOAT16)
        io.bind_ortvalue_input("kc", kc_dev)
        io.bind_ortvalue_input("vc", vc_dev)
        io.bind_cpu_input("cu", np.array([0, 2], dtype=np.int32))
        io.bind_cpu_input("past", np.array([0], dtype=np.int32))
        io.bind_cpu_input("bt", np.array([[0, 1]], dtype=np.int32))
        io.bind_cpu_input("meta", np.array([2, 2, 0], dtype=np.int32))
        io.bind_ortvalue_input("r", self.ort.OrtValue.ortvalue_from_numpy_with_onnx_type(r_u16, TensorProto.BFLOAT16))
        io.bind_cpu_input("rb", np.zeros((16, 1024), dtype=np.float32))
        io.bind_cpu_input("parents", np.array([-1, 0], dtype=np.int32))
        io.bind_ortvalue_output("out", out_dev)
        io.bind_ortvalue_output("kc_out", kc_dev)
        io.bind_ortvalue_output("vc_out", vc_dev)
        with self.assertRaisesRegex(Exception, "relative-position attention does not support 'tree_parent_ids'"):
            sess.run_with_iobinding(io)

    def test_gated_delta_net_cuda_graph_replay_validates_tree_parent_ids(self):
        # Speculative decoding replays one captured graph with a new draft tree on every step, so a replay cannot rely
        # on the host check of eager runs. On replay a malformed sequence returns NaN and leaves its state as an eager
        # rejection would (initial_state with no pending transition folded, nothing captured), while the other
        # sequence and the next valid replay match the reference.
        B, W, cap = 2, 6, 8
        T = B * W
        tree_a = [-1, 0, 1, 0, 3, 1]
        tree_b = [-1, 0, 0, 2, 2, 4]
        bad = [-1, 0, 5, 1, -1, 4]  # forward parent at t=2
        capture = [3, 3]
        sentinel = 7.0
        # head_size 64 runs the warp tree kernel and 128 the staged tree kernel.
        for hq, hk, hv, dk, dv in ((2, 2, 4, 64, 64), (2, 2, 4, 128, 128)):
            with self.subTest(dk=dk):
                su_width = cap * (hv + hk * dk + hv * dv)
                key_off = cap * hv
                del_off = key_off + cap * hk * dk
                node = helper.make_node(
                    "GatedDeltaNet",
                    [
                        "q",
                        "k",
                        "v",
                        "cu",
                        "decay",
                        "beta",
                        "s0",
                        "a_log",
                        "dt_bias",
                        "cap_cnt",
                        "",
                        "pending",
                        "pending_cnt",
                        "parents",
                    ],
                    ["out", "s_final", "su"],
                    domain="com.microsoft",
                    gate_activation="softplus",
                    beta_activation="sigmoid",
                    update_rule="gated_delta",
                    qk_l2_norm=1,
                    scale=1.0 / math.sqrt(dk),
                    state_update_capacity=cap,
                )
                g = helper.make_graph(
                    [node],
                    "gdn_tree_graph_replay",
                    [
                        helper.make_tensor_value_info("q", TensorProto.FLOAT16, [T, hq, dk]),
                        helper.make_tensor_value_info("k", TensorProto.FLOAT16, [T, hk, dk]),
                        helper.make_tensor_value_info("v", TensorProto.FLOAT16, [T, hv, dv]),
                        helper.make_tensor_value_info("cu", TensorProto.INT32, [B + 1]),
                        helper.make_tensor_value_info("decay", TensorProto.FLOAT16, [T, hv]),
                        helper.make_tensor_value_info("beta", TensorProto.FLOAT16, [T, hv]),
                        helper.make_tensor_value_info("s0", TensorProto.FLOAT, [B, hv, dv, dk]),
                        helper.make_tensor_value_info("a_log", TensorProto.FLOAT, [hv]),
                        helper.make_tensor_value_info("dt_bias", TensorProto.FLOAT, [hv]),
                        helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, [B]),
                        helper.make_tensor_value_info("pending", TensorProto.FLOAT, [B, su_width]),
                        helper.make_tensor_value_info("pending_cnt", TensorProto.INT32, [B]),
                        helper.make_tensor_value_info("parents", TensorProto.INT32, [T]),
                    ],
                    [
                        helper.make_tensor_value_info("out", TensorProto.FLOAT16, [T, hv, dv]),
                        helper.make_tensor_value_info("s_final", TensorProto.FLOAT, [B, hv, dv, dk]),
                        helper.make_tensor_value_info("su", TensorProto.FLOAT, [B, su_width]),
                    ],
                )
                m = helper.make_model(
                    g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
                )
                graph_sess = _make_cuda_session(self.ort, m, provider_options={"enable_cuda_graph": "1"})
                if graph_sess is None:
                    self.skipTest("CUDAExecutionProvider session unavailable")
                cpu_sess = _make_cpu_session(self.ort, m)

                rng = np.random.default_rng(29)
                pending = np.zeros((B, su_width), dtype=np.float32)
                pending[:, : 2 * hv] = rng.uniform(0.7, 0.95, (B, 2 * hv))
                pending[:, key_off : key_off + 2 * hk * dk] = rng.standard_normal((B, 2 * hk * dk)) * 0.1
                pending[:, del_off : del_off + 2 * hv * dv] = rng.standard_normal((B, 2 * hv * dv)) * 0.1
                feeds = {
                    "q": rng.standard_normal((T, hq, dk)).astype(np.float16),
                    "k": rng.standard_normal((T, hk, dk)).astype(np.float16),
                    "v": rng.standard_normal((T, hv, dv)).astype(np.float16),
                    "cu": np.array([0, W, T], dtype=np.int32),
                    "decay": rng.standard_normal((T, hv)).astype(np.float16),
                    "beta": rng.standard_normal((T, hv)).astype(np.float16),
                    "s0": (rng.standard_normal((B, hv, dv, dk)) * 0.1).astype(np.float32),
                    "a_log": np.zeros((hv,), dtype=np.float32),
                    "dt_bias": np.zeros((hv,), dtype=np.float32),
                    "cap_cnt": np.array(capture, dtype=np.int32),
                    "pending": pending,
                    "pending_cnt": np.array([2, 2], dtype=np.int32),
                    "parents": np.array(tree_a + tree_b, dtype=np.int32),
                }
                for ep, sess in (("CPU", cpu_sess), ("CUDA", _make_cuda_session(self.ort, m))):
                    with self.assertRaisesRegex(Exception, "topological order", msg=ep):
                        sess.run(None, {**feeds, "parents": np.array(bad + tree_b, dtype=np.int32)})

                binding = _CudaGraphBinding(
                    self.ort,
                    graph_sess,
                    feeds,
                    {
                        "out": ((T, hv, dv), np.float16),
                        "s_final": ((B, hv, dv, dk), np.float32),
                        "su": ((B, su_width), np.float32),
                    },
                )
                # The leading valid runs cover the eager warm-up runs and the capture; the rest are replays.
                replays = [tree_a + tree_b] * 4 + [bad + tree_b, tree_b + tree_a]
                for run_index, parents in enumerate(replays):
                    msg = f"dk={dk} run={run_index}"
                    malformed = parents[:W] == bad
                    got = binding.run(
                        {"parents": np.array(parents, dtype=np.int32)},
                        {"su": np.full((B, su_width), sentinel, dtype=np.float32)},
                    )
                    # Sequences are independent, so the reference swaps the malformed sequence for a valid tree.
                    ref_parents = tree_a + parents[W:] if malformed else parents
                    ref_out, ref_state, ref_su = cpu_sess.run(
                        None, {**feeds, "parents": np.array(ref_parents, dtype=np.int32)}
                    )
                    if malformed:
                        self.assertTrue(np.isnan(got["out"][:W]).all(), msg)
                        np.testing.assert_array_equal(got["s_final"][0], feeds["s0"][0], err_msg=msg)
                        np.testing.assert_array_equal(
                            got["su"][0], np.full(su_width, sentinel, np.float32), err_msg=msg
                        )
                    for b in range(1 if malformed else 0, B):
                        rows = slice(b * W, (b + 1) * W)
                        np.testing.assert_allclose(got["out"][rows], ref_out[rows], rtol=2e-3, atol=2e-3, err_msg=msg)
                        np.testing.assert_allclose(got["s_final"][b], ref_state[b], rtol=1e-3, atol=1e-3, err_msg=msg)
                        np.testing.assert_allclose(
                            _captured_state_update(got["su"][b], capture[b], cap, hv, hk, dk, dv),
                            _captured_state_update(ref_su[b], capture[b], cap, hv, hk, dk, dv),
                            rtol=1e-3,
                            atol=1e-3,
                            err_msg=msg,
                        )

    def test_varlen_causal_conv_cuda_graph_replay_validates_tree_parent_ids(self):
        # See test_gated_delta_net_cuda_graph_replay_validates_tree_parent_ids. A malformed sequence returns NaN, keeps
        # final_state equal to its initial_state (no pending update shifted in) and captures nothing.
        C, K = 64, 4
        sentinel = 7.0
        # Six tokens with capture and pending updates run the general kernel; one token per sequence without them runs
        # the decode kernel.
        cases = (
            (6, 8, [-1, 0, 1, 0, 3, 1], [-1, 0, 0, 2, 2, 4], [-1, 0, 5, 1, -1, 4]),
            (1, 0, [-1], [-2], [0]),
        )
        for W, cap, tree_a, tree_b, bad in cases:
            with self.subTest(W=W):
                B = 2
                T = B * W
                inputs = ["x", "w", "cu", "b", "init", "cap_cnt" if cap else "", "", "", "", "", ""]
                inputs += ["pending", "pending_cnt"] if cap else ["", ""]
                inputs.append("parents")
                node = helper.make_node(
                    "VarlenCausalConvWithState",
                    inputs,
                    ["y", "final_state"] + (["su"] if cap else []),
                    domain="com.microsoft",
                    activation="silu",
                    state_update_capacity=cap,
                )
                graph_inputs = [
                    helper.make_tensor_value_info("x", TensorProto.FLOAT16, [T, C]),
                    helper.make_tensor_value_info("w", TensorProto.FLOAT16, [C, 1, K]),
                    helper.make_tensor_value_info("cu", TensorProto.INT32, [B + 1]),
                    helper.make_tensor_value_info("b", TensorProto.FLOAT16, [C]),
                    helper.make_tensor_value_info("init", TensorProto.FLOAT16, [B, C, K - 1]),
                ]
                graph_outputs = [
                    helper.make_tensor_value_info("y", TensorProto.FLOAT16, [T, C]),
                    helper.make_tensor_value_info("final_state", TensorProto.FLOAT16, [B, C, K - 1]),
                ]
                rng = np.random.default_rng(31)
                feeds = {
                    "x": rng.standard_normal((T, C)).astype(np.float16),
                    "w": (rng.standard_normal((C, 1, K)) * 0.25).astype(np.float16),
                    "cu": np.array([0, W, T], dtype=np.int32),
                    "b": (rng.standard_normal((C,)) * 0.1).astype(np.float16),
                    "init": rng.standard_normal((B, C, K - 1)).astype(np.float16),
                }
                output_shapes = {"y": ((T, C), np.float16), "final_state": ((B, C, K - 1), np.float16)}
                if cap:
                    graph_inputs += [
                        helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, [B]),
                        helper.make_tensor_value_info("pending", TensorProto.FLOAT16, [B, cap, C]),
                        helper.make_tensor_value_info("pending_cnt", TensorProto.INT32, [B]),
                    ]
                    graph_outputs.append(helper.make_tensor_value_info("su", TensorProto.FLOAT16, [B, cap, C]))
                    feeds["cap_cnt"] = np.array([3, 3], dtype=np.int32)
                    feeds["pending"] = rng.standard_normal((B, cap, C)).astype(np.float16)
                    feeds["pending_cnt"] = np.array([2, 2], dtype=np.int32)
                    output_shapes["su"] = ((B, cap, C), np.float16)
                graph_inputs.append(helper.make_tensor_value_info("parents", TensorProto.INT32, [T]))
                feeds["parents"] = np.array(tree_a + tree_b, dtype=np.int32)
                g = helper.make_graph([node], "conv_tree_graph_replay", graph_inputs, graph_outputs)
                m = helper.make_model(
                    g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
                )
                graph_sess = _make_cuda_session(self.ort, m, provider_options={"enable_cuda_graph": "1"})
                if graph_sess is None:
                    self.skipTest("CUDAExecutionProvider session unavailable")
                cpu_sess = _make_cpu_session(self.ort, m)
                for ep, sess in (("CPU", cpu_sess), ("CUDA", _make_cuda_session(self.ort, m))):
                    with self.assertRaisesRegex(Exception, "topological order", msg=ep):
                        sess.run(None, {**feeds, "parents": np.array(bad + tree_b, dtype=np.int32)})

                binding = _CudaGraphBinding(self.ort, graph_sess, feeds, output_shapes)
                prefill = {"su": np.full((B, cap, C), sentinel, dtype=np.float16)} if cap else None
                # The leading valid runs cover the eager warm-up runs and the capture; the rest are replays.
                replays = [tree_a + tree_b] * 4 + [bad + tree_b, tree_b + tree_a]
                for run_index, parents in enumerate(replays):
                    msg = f"W={W} run={run_index}"
                    malformed = parents[:W] == bad
                    got = binding.run({"parents": np.array(parents, dtype=np.int32)}, prefill)
                    ref_parents = tree_a + parents[W:] if malformed else parents
                    ref = cpu_sess.run(None, {**feeds, "parents": np.array(ref_parents, dtype=np.int32)})
                    ref_y, ref_state = ref[0], ref[1]
                    if malformed:
                        self.assertTrue(np.isnan(got["y"][:W]).all(), msg)
                        np.testing.assert_array_equal(got["final_state"][0], feeds["init"][0], err_msg=msg)
                        if cap:
                            # The operator clears state_update before the kernel writes the captured prefix.
                            np.testing.assert_array_equal(got["su"][0], np.zeros((cap, C), np.float16), err_msg=msg)
                    for b in range(1 if malformed else 0, B):
                        rows = slice(b * W, (b + 1) * W)
                        np.testing.assert_allclose(got["y"][rows], ref_y[rows], rtol=2e-3, atol=2e-3, err_msg=msg)
                        np.testing.assert_allclose(
                            got["final_state"][b], ref_state[b], rtol=2e-3, atol=2e-3, err_msg=msg
                        )
                        if cap:
                            count = int(feeds["cap_cnt"][b])
                            np.testing.assert_array_equal(got["su"][b, :count], ref[2][b, :count], err_msg=msg)

    def test_causal_conv_with_state_tree_parent_ids(self):
        # Every tree row must equal the last row of a linear step over its root path, for the Qwen4 layout (kernel 4,
        # state_length 4), a state holding exactly the kernel history and a dilated kernel. Request 1 alternates
        # between a tree and a linear (-2) request. present_state and state_update keep the row order.
        rng = np.random.default_rng(20261)
        B, C, K, rows = 2, 256, 4, 8
        cap = rows - 1
        for dilation, state_length in ((1, 4), (1, 3), (3, 9)):
            tree_sess = _make_cuda_session(
                self.ort, _causal_conv_projection_model(C, K, dilation, state_length, cap, with_tree=True)
            )
            if tree_sess is None:
                self.skipTest("CUDA EP unavailable")
            linear_sess = _make_cuda_session(
                self.ort, _causal_conv_projection_model(C, K, dilation, state_length, cap, with_tree=False)
            )
            w = (rng.standard_normal((C, 1, K)) * 0.5).astype(np.float32)
            past = rng.standard_normal((B, C, state_length)).astype(np.float32)
            x = rng.standard_normal((B, rows, C)).astype(np.float32)
            for trial in range(6):
                tree0 = np.arange(-1, rows - 1, dtype=np.int32) if trial == 0 else _random_tree(rng, rows)
                tree1 = _random_tree(rng, rows) if trial % 2 else np.full(rows, -2, dtype=np.int32)
                y, present, update = tree_sess.run(
                    None, {"x": x, "w": w, "past": past, "parents": np.concatenate([tree0, tree1])}
                )
                for b, parents in enumerate((tree0, tree1)):
                    msg = f"dilation={dilation} state_length={state_length} trial={trial} b={b}"
                    ref_y, ref_present, ref_update = linear_sess.run(
                        None, {"x": x[b : b + 1], "w": w, "past": past[b : b + 1]}
                    )
                    np.testing.assert_array_equal(present[b], ref_present[0], err_msg=msg)
                    np.testing.assert_array_equal(update[b], ref_update[0], err_msg=msg)
                    if parents[0] == -2:
                        np.testing.assert_allclose(y[b], ref_y[0], rtol=1e-5, atol=1e-5, err_msg=msg)
                        continue
                    for r in range(rows):
                        path = _ancestors(parents.tolist(), r)
                        path_y = linear_sess.run(None, {"x": x[b : b + 1, path], "w": w, "past": past[b : b + 1]})[0]
                        np.testing.assert_allclose(y[b, r], path_y[0, -1], rtol=1e-5, atol=1e-5, err_msg=f"{msg} r={r}")

        # A step longer than any tree (a prefill chunk through a tree-capable graph) runs the linear kernels.
        L = 40
        tree_sess = _make_cuda_session(self.ort, _causal_conv_projection_model(C, K, 1, 4, cap, with_tree=True))
        linear_sess = _make_cuda_session(self.ort, _causal_conv_projection_model(C, K, 1, 4, cap, with_tree=False))
        feeds = {
            "x": rng.standard_normal((B, L, C)).astype(np.float32),
            "w": (rng.standard_normal((C, 1, K)) * 0.5).astype(np.float32),
            "past": rng.standard_normal((B, C, 4)).astype(np.float32),
        }
        got = tree_sess.run(None, {**feeds, "parents": np.full(B * L, -2, dtype=np.int32)})
        for name, value, ref in zip(("y", "present", "update"), got, linear_sess.run(None, feeds), strict=True):
            np.testing.assert_array_equal(value, ref, err_msg=f"L={L} {name}")

    def _check_qsa_tree_request(
        self, linear_sess, shared, state, past_length, query, key, parents, selected, counts, cap=None
    ):
        # Row r must select what the linear sequence along its root path selects: linear position past_length + i is tree
        # row path[i], which the attention writes to cache row past_length + path[i]. The two calls can take different
        # kernels, which list the blocks in different orders.
        key_state, kv_buffer, lengths = state
        capacity = len(parents) - 1 if cap is None else cap
        for r in range(len(parents)):
            path = _ancestors(parents.tolist(), r)
            ref_selected, ref_counts = linear_sess.run(
                ["selected", "counts"],
                {
                    **shared,
                    "query": query[path],
                    "key": key[path],
                    "cu": np.array([0, len(path)], dtype=np.int32),
                    "past": np.array([past_length], dtype=np.int32),
                    "past_key_state": key_state[None],
                    "past_kv_buffer": kv_buffer[None],
                    "past_state_lengths": lengths[None],
                    "capture_count": np.array([min(capacity, len(path))], dtype=np.int32),
                },
            )
            expected = sorted(
                int(v) if v < past_length else past_length + path[v - past_length]
                for v in ref_selected[-1][: ref_counts[-1]]
            )
            self.assertEqual(sorted(int(v) for v in selected[r][: counts[r]]), expected, f"past={past_length} row={r}")
            self.assertTrue(np.all(selected[r][counts[r] :] == -1), f"past={past_length} row={r} padding")

    def _qsa_tree_feeds(self, shared, state, past_length, query, key, parents, cap) -> dict:
        depth = np.array([len(_ancestors(parents.tolist(), r)) - 1 for r in range(len(parents))])
        return {
            **shared,
            "query": query,
            "key": key,
            "cu": np.array([0, len(parents)], dtype=np.int32),
            "past": np.array([past_length], dtype=np.int32),
            "past_key_state": state[0][None],
            "past_kv_buffer": state[1][None],
            "past_state_lengths": state[2][None],
            "capture_count": np.array([cap], dtype=np.int32),
            "position_ids": (past_length + depth).astype(np.int64),
            "parents": parents,
        }

    def _qsa_shared_inputs(self, rng: np.random.Generator, max_position: int) -> dict:
        angles = np.arange(max_position)[:, None] * (1e-2 / (1.0 + np.arange(32)[None, :]))
        return {
            "qnorm": (1.0 + 0.1 * rng.standard_normal(_QSA_HEAD_SIZE)).astype(np.float32),
            "knorm": (1.0 + 0.1 * rng.standard_normal(_QSA_HEAD_SIZE)).astype(np.float32),
            "cos": np.cos(angles).astype(np.float32),
            "sin": np.sin(angles).astype(np.float32),
        }

    def _qsa_rows(self, rng: np.random.Generator, rows: int):
        query = rng.standard_normal((rows, _QSA_HEADS * _QSA_HEAD_SIZE)).astype(np.float32)
        # Bias the new keys toward the queries so that path blocks compete for the sparse top-k.
        key = rng.standard_normal((rows, _QSA_HEAD_SIZE)).astype(np.float32) + 0.5 * query[:, :_QSA_HEAD_SIZE]
        return query, key

    def test_packed_sparse_attention_indexer_qsa_tree_parent_ids(self):
        # Dense selection, hierarchical top-k and a small budget, for every committed tail length past % 4.
        rng = np.random.default_rng(20263)
        rows = 8
        cap = rows - 1
        configs = [(past, 2048, 8259) for past in (996, 997, 998, 999)]  # 250 blocks: dense
        configs += [(past, 2048, 8259) for past in (6000, 6001, 6002, 6003)]  # 1500 blocks: hierarchical top-k
        configs += [(past, 32, 128) for past in (200, 203)]  # top 8 of 50 blocks
        for past_length, token_budget, state_capacity in configs:
            max_position = past_length + 64
            tree_sess = _make_cuda_session(
                self.ort, _qsa_indexer_model(state_capacity, token_budget, cap, max_position, with_tree=True)
            )
            if tree_sess is None:
                self.skipTest("CUDA EP unavailable")
            linear_sess = _make_cuda_session(
                self.ort, _qsa_indexer_model(state_capacity, token_budget, cap, max_position, with_tree=False)
            )
            shared = self._qsa_shared_inputs(rng, max_position)
            state = _qsa_request_state(rng, past_length, state_capacity)
            query, key = self._qsa_rows(rng, rows)
            for trial in range(5):
                # A chain, random trees and a forest (several roots, each starting from the committed state).
                parents = (
                    np.arange(-1, rows - 1, dtype=np.int32)
                    if trial == 0
                    else _random_forest(rng, rows)
                    if trial == 4
                    else _random_tree(rng, rows)
                )
                depth = np.array([len(_ancestors(parents.tolist(), r)) - 1 for r in range(rows)])
                selected, counts, update = tree_sess.run(
                    ["selected", "counts", "update"],
                    {
                        **shared,
                        "query": query,
                        "key": key,
                        "cu": np.array([0, rows], dtype=np.int32),
                        "past": np.array([past_length], dtype=np.int32),
                        "past_key_state": state[0][None],
                        "past_kv_buffer": state[1][None],
                        "past_state_lengths": state[2][None],
                        "capture_count": np.array([cap], dtype=np.int32),
                        "position_ids": (past_length + depth).astype(np.int64),
                        "parents": parents,
                    },
                )
                self._check_qsa_tree_request(
                    linear_sess, shared, state, past_length, query, key, parents, selected, counts
                )
                # Capture rows hold raw keys, so a caller can commit any accepted path.
                np.testing.assert_array_equal(update[0], key[:cap], err_msg=f"past={past_length} trial={trial}")

    def test_packed_sparse_attention_indexer_qsa_tree_beside_long_linear_request(self):
        # A long linear (-2) request (a prefill chunk) batched with a tree request: the linear request matches a call
        # without tree_parent_ids and the tree request still selects along its paths, although the step averages more
        # than 32 rows per request. An odd row count with the odd state_capacity makes an odd-sized selection
        # workspace, which the tree's int64 selection positions follow.
        rng = np.random.default_rng(20264)
        linear_rows, rows = 61, 8
        cap = rows - 1
        token_budget, state_capacity = 2048, 8259
        past = (6001, 998)
        max_position = max(past) + linear_rows + 8
        tree_sess = _make_cuda_session(
            self.ort, _qsa_indexer_model(state_capacity, token_budget, cap, max_position, with_tree=True)
        )
        if tree_sess is None:
            self.skipTest("CUDA EP unavailable")
        linear_sess = _make_cuda_session(
            self.ort, _qsa_indexer_model(state_capacity, token_budget, cap, max_position, with_tree=False)
        )
        shared = self._qsa_shared_inputs(rng, max_position)
        states = [_qsa_request_state(rng, p, state_capacity) for p in past]
        query, key = self._qsa_rows(rng, linear_rows + rows)
        parents = _random_tree(rng, rows)
        depth = np.array([len(_ancestors(parents.tolist(), r)) - 1 for r in range(rows)])
        selected, counts, key_state, kv_buffer, lengths, update = tree_sess.run(
            None,
            {
                **shared,
                "query": query,
                "key": key,
                "cu": np.array([0, linear_rows, linear_rows + rows], dtype=np.int32),
                "past": np.array(past, dtype=np.int32),
                "past_key_state": np.stack([s[0] for s in states]),
                "past_kv_buffer": np.stack([s[1] for s in states]),
                "past_state_lengths": np.stack([s[2] for s in states]),
                "capture_count": np.array([cap, cap], dtype=np.int32),
                "position_ids": np.concatenate([past[0] + np.arange(linear_rows), past[1] + depth]).astype(np.int64),
                "parents": np.concatenate([np.full(linear_rows, -2, dtype=np.int32), parents]),
            },
        )
        ref = linear_sess.run(
            None,
            {
                **shared,
                "query": query[:linear_rows],
                "key": key[:linear_rows],
                "cu": np.array([0, linear_rows], dtype=np.int32),
                "past": np.array(past[:1], dtype=np.int32),
                "past_key_state": states[0][0][None],
                "past_kv_buffer": states[0][1][None],
                "past_state_lengths": states[0][2][None],
                "capture_count": np.array([cap], dtype=np.int32),
            },
        )
        np.testing.assert_array_equal(counts[:linear_rows], ref[1])
        for r in range(linear_rows):
            self.assertEqual(set(selected[r][: counts[r]]), set(ref[0][r][: ref[1][r]]), f"linear row={r}")
        for name, value, expected in zip(
            ("present_key_state", "present_kv_buffer", "present_lengths", "update"),
            (key_state, kv_buffer, lengths, update),
            ref[2:],
            strict=True,
        ):
            np.testing.assert_array_equal(value[0], expected[0], err_msg=f"linear request {name}")
        self._check_qsa_tree_request(
            linear_sess,
            shared,
            states[1],
            past[1],
            query[linear_rows:],
            key[linear_rows:],
            parents,
            selected[linear_rows:],
            counts[linear_rows:],
        )
        np.testing.assert_array_equal(update[1], key[linear_rows : linear_rows + cap], err_msg="tree request capture")

    def test_packed_sparse_attention_indexer_qsa_tree_half_precision(self):
        # FP16/FP16, BF16/BF16 and BF16 with a float32 key state: the fixup pools path blocks from T keys and rounds
        # them to the key-state type before scoring, like the key-state update. Inputs are pre-rounded to the op types.
        rng = np.random.default_rng(20265)
        rows = 8
        cap = rows - 1

        def round_fp16(x):
            return x.astype(np.float16).astype(np.float32)

        variants = [(TensorProto.FLOAT16, TensorProto.FLOAT16, round_fp16, round_fp16)]
        capability = _cuda_compute_capability(self.ort)
        if capability is not None and capability >= (8, 0):
            variants.append((TensorProto.BFLOAT16, TensorProto.BFLOAT16, _round_to_bf16, _round_to_bf16))
            variants.append((TensorProto.BFLOAT16, TensorProto.FLOAT, _round_to_bf16, lambda x: x))
        for elem_type, state_type, round_elem, round_state in variants:
            for past_length, token_budget, state_capacity in ((998, 2048, 8259), (203, 32, 128)):
                max_position = past_length + 64
                tree_sess = _make_cuda_session(
                    self.ort,
                    _qsa_indexer_model(
                        state_capacity,
                        token_budget,
                        cap,
                        max_position,
                        True,
                        elem_type=elem_type,
                        state_type=state_type,
                    ),
                )
                if tree_sess is None:
                    self.skipTest("CUDA EP unavailable")
                linear_sess = _make_cuda_session(
                    self.ort,
                    _qsa_indexer_model(
                        state_capacity,
                        token_budget,
                        cap,
                        max_position,
                        False,
                        elem_type=elem_type,
                        state_type=state_type,
                    ),
                )
                shared = {name: round_elem(value) for name, value in self._qsa_shared_inputs(rng, max_position).items()}
                key_state, kv_buffer, lengths = _qsa_request_state(rng, past_length, state_capacity)
                state = (round_state(key_state), round_elem(kv_buffer), lengths)
                query, key = (round_elem(x) for x in self._qsa_rows(rng, rows))
                for trial in range(3):
                    parents = (
                        np.arange(-1, rows - 1, dtype=np.int32)
                        if trial == 0
                        else _random_tree(rng, rows)
                        if trial == 1
                        else _random_forest(rng, rows)
                    )
                    selected, counts, update = tree_sess.run(
                        ["selected", "counts", "update"],
                        self._qsa_tree_feeds(shared, state, past_length, query, key, parents, cap),
                    )
                    self._check_qsa_tree_request(
                        linear_sess, shared, state, past_length, query, key, parents, selected, counts
                    )
                    np.testing.assert_array_equal(
                        update[0], key[:cap], err_msg=f"{elem_type}/{state_type} past={past_length} trial={trial}"
                    )

    def test_packed_sparse_attention_indexer_qsa_tree_deep_chain_small_budget(self):
        # A 32-row chain closes up to 9 blocks while token_budget 4 or 8 keeps only 1 or 2 of them, so the path blocks
        # can evict every committed block of the top-k and compete with each other for its places.
        rng = np.random.default_rng(20266)
        rows, cap, state_capacity = 32, 8, 64
        for token_budget in (4, 8):
            for past_length in (4, 6):
                max_position = past_length + rows + 8
                tree_sess = _make_cuda_session(
                    self.ort, _qsa_indexer_model(state_capacity, token_budget, cap, max_position, with_tree=True)
                )
                if tree_sess is None:
                    self.skipTest("CUDA EP unavailable")
                linear_sess = _make_cuda_session(
                    self.ort, _qsa_indexer_model(state_capacity, token_budget, cap, max_position, with_tree=False)
                )
                shared = self._qsa_shared_inputs(rng, max_position)
                state = _qsa_request_state(rng, past_length, state_capacity)
                query, key = self._qsa_rows(rng, rows)
                for trial in range(2):
                    parents = np.arange(-1, rows - 1, dtype=np.int32) if trial == 0 else _random_tree(rng, rows)
                    selected, counts, update = tree_sess.run(
                        ["selected", "counts", "update"],
                        self._qsa_tree_feeds(shared, state, past_length, query, key, parents, cap),
                    )
                    self._check_qsa_tree_request(
                        linear_sess, shared, state, past_length, query, key, parents, selected, counts, cap=cap
                    )
                    np.testing.assert_array_equal(update[0], key[:cap], err_msg=f"budget={token_budget} trial={trial}")

    def test_packed_sparse_attention_indexer_qsa_tree_budget_above_bounded_topk(self):
        # token_budget 2052 keeps 513 blocks, more than the 512-entry bounded top-k: a tree request still selects
        # along its paths, and an eager call whose requests are all linear (-2) matches a call without tree_parent_ids.
        rng = np.random.default_rng(20267)
        rows = 8
        cap = rows - 1
        token_budget, state_capacity, past_length = 2052, 1024, 2302
        max_position = past_length + 64
        tree_sess = _make_cuda_session(
            self.ort, _qsa_indexer_model(state_capacity, token_budget, cap, max_position, with_tree=True)
        )
        if tree_sess is None:
            self.skipTest("CUDA EP unavailable")
        linear_sess = _make_cuda_session(
            self.ort, _qsa_indexer_model(state_capacity, token_budget, cap, max_position, with_tree=False)
        )
        shared = self._qsa_shared_inputs(rng, max_position)
        state = _qsa_request_state(rng, past_length, state_capacity)
        query, key = self._qsa_rows(rng, rows)
        parents = _random_tree(rng, rows)
        selected, counts = tree_sess.run(
            ["selected", "counts"], self._qsa_tree_feeds(shared, state, past_length, query, key, parents, cap)
        )
        self._check_qsa_tree_request(linear_sess, shared, state, past_length, query, key, parents, selected, counts)

        linear_feeds = self._qsa_tree_feeds(
            shared, state, past_length, query, key, np.full(rows, -2, dtype=np.int32), cap
        )
        linear_feeds["position_ids"] = (past_length + np.arange(rows)).astype(np.int64)
        got = tree_sess.run(None, linear_feeds)
        del linear_feeds["position_ids"], linear_feeds["parents"]
        ref = linear_sess.run(None, linear_feeds)
        for name, value, expected in zip(
            ("selected", "counts", "present_key_state", "present_kv_buffer", "present_lengths", "update"),
            got,
            ref,
            strict=True,
        ):
            np.testing.assert_array_equal(value, expected, err_msg=f"all-linear {name}")

    def test_packed_sparse_attention_indexer_qsa_tree_aliased_kv_buffer(self):
        # One device buffer bound as both past_kv_buffer and present_kv_buffer: the key-state update rewrites the
        # trailing buffer in place, so the tree fixup must pool the committed tail from before the update.
        rng = np.random.default_rng(20268)
        rows = 8
        cap = rows - 1
        token_budget, state_capacity = 32, 128
        output_names = ["selected", "counts", "present_key_state", "present_kv_buffer", "present_lengths", "update"]
        for past_length in (202, 203):
            max_position = past_length + 64
            sess = _make_cuda_session(
                self.ort, _qsa_indexer_model(state_capacity, token_budget, cap, max_position, with_tree=True)
            )
            if sess is None:
                self.skipTest("CUDA EP unavailable")
            shared = self._qsa_shared_inputs(rng, max_position)
            state = _qsa_request_state(rng, past_length, state_capacity)
            query, key = self._qsa_rows(rng, rows)
            parents = _random_tree(rng, rows)
            feeds = self._qsa_tree_feeds(shared, state, past_length, query, key, parents, cap)
            ref = dict(zip(output_names, sess.run(output_names, feeds), strict=True))

            binding = sess.io_binding()
            for name, value in feeds.items():
                if name != "past_kv_buffer":
                    binding.bind_cpu_input(name, np.ascontiguousarray(value))
            kv_buffer = self.ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(feeds["past_kv_buffer"]), "cuda", 0)
            binding.bind_ortvalue_input("past_kv_buffer", kv_buffer)
            binding.bind_ortvalue_output("present_kv_buffer", kv_buffer)
            bound_names = [name for name in output_names if name != "present_kv_buffer"]
            for name in bound_names:
                binding.bind_output(name, "cuda")
            sess.run_with_iobinding(binding)
            got = dict(zip(["present_kv_buffer", *bound_names], binding.copy_outputs_to_cpu(), strict=True))
            for name in output_names:
                np.testing.assert_array_equal(got[name], ref[name], err_msg=f"past={past_length} aliased {name}")

    def test_packed_sparse_attention_indexer_qsa_rejects_invalid_tree_parent_ids(self):
        # An eager run validates tree_parent_ids: at most 32 rows per tree request and -1 <= parent < row.
        rng = np.random.default_rng(20269)
        cap, token_budget, state_capacity, past_length = 8, 32, 128, 8
        max_position = past_length + 64
        sess = _make_cuda_session(
            self.ort, _qsa_indexer_model(state_capacity, token_budget, cap, max_position, with_tree=True)
        )
        if sess is None:
            self.skipTest("CUDA EP unavailable")
        shared = self._qsa_shared_inputs(rng, max_position)
        state = _qsa_request_state(rng, past_length, state_capacity)
        query, key = self._qsa_rows(rng, 33)
        wide = np.arange(-1, 32, dtype=np.int32)
        feeds = self._qsa_tree_feeds(shared, state, past_length, query, key, wide, cap)
        with self.assertRaisesRegex(Exception, "exceeding the maximum supported tree width"):
            sess.run(None, feeds)
        bad = np.array([-1, 0, 1, 3, 2, 4, 5, 6], dtype=np.int32)
        feeds = self._qsa_tree_feeds(
            shared, state, past_length, query[:8], key[:8], np.arange(-1, 7, dtype=np.int32), cap
        )
        feeds["parents"] = bad
        with self.assertRaisesRegex(Exception, "violates topological order"):
            sess.run(None, feeds)

    def _varlen_conv_linear_model(self, C: int, K: int, cap: int, with_tree: bool) -> onnx.ModelProto:
        ins = ["x", "w", "cu", "", "init", "cap_cnt" if cap else ""] + ([""] * 7 + ["parents"] if with_tree else [])
        vis = [
            helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["T", C]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT16, [C, 1, K]),
            helper.make_tensor_value_info("cu", TensorProto.INT32, ["B_plus_1"]),
            helper.make_tensor_value_info("init", TensorProto.FLOAT16, ["B", C, K - 1]),
        ]
        outs = [
            helper.make_tensor_value_info("y", TensorProto.FLOAT16, ["T", C]),
            helper.make_tensor_value_info("final_state", TensorProto.FLOAT16, ["B", C, K - 1]),
        ]
        if cap:
            vis.append(helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, ["B"]))
            outs.append(helper.make_tensor_value_info("su", TensorProto.FLOAT16, ["B", cap, C]))
        if with_tree:
            vis.append(helper.make_tensor_value_info("parents", TensorProto.INT32, ["T"]))
        node = helper.make_node(
            "VarlenCausalConvWithState",
            ins,
            [out.name for out in outs],
            domain="com.microsoft",
            activation="silu",
            state_update_capacity=cap,
        )
        g = helper.make_graph([node], "conv_linear_tree", vis, outs)
        return helper.make_model(
            g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )

    def test_varlen_causal_conv_linear_steps_ignore_tree_parent_ids(self):
        # A tree-capable graph binds tree_parent_ids on prefill chunks too. An eager step whose sequences are all
        # linear (-2) matches a call without the input, on rows short enough for the unified kernel and long enough
        # for the split prefix/body kernels, with and without captured state updates.
        C, K, cap = 64, 4, 16
        rng = np.random.default_rng(20266)
        w = (rng.standard_normal((C, 1, K)) * 0.25).astype(np.float16)

        tree_sess = _make_cuda_session(self.ort, self._varlen_conv_linear_model(C, K, cap, with_tree=True))
        if tree_sess is None:
            self.skipTest("CUDA EP unavailable")
        linear_sess = _make_cuda_session(self.ort, self._varlen_conv_linear_model(C, K, cap, with_tree=False))
        for lengths, captures in (((5, 1), (5, 1)), ((300, 2), (0, 2)), ((1024,), (16,))):
            total = sum(lengths)
            feeds = {
                "x": rng.standard_normal((total, C)).astype(np.float16),
                "w": w,
                "cu": np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32),
                "init": rng.standard_normal((len(lengths), C, K - 1)).astype(np.float16),
                "cap_cnt": np.array(captures, dtype=np.int32),
            }
            got = tree_sess.run(None, {**feeds, "parents": np.full(total, -2, dtype=np.int32)})
            for name, value, ref in zip(("y", "final_state", "su"), got, linear_sess.run(None, feeds), strict=True):
                np.testing.assert_array_equal(value, ref, err_msg=f"lengths={lengths} {name}")

    def test_varlen_causal_conv_linear_steps_with_empty_sequences(self):
        # Long all-linear (-2) steps run the split prefix/body kernels. A 16-token tile of the body kernel can span
        # several sequences, and an empty one inside it must not end the tile. The reference is the CPU kernel, since a
        # CUDA call without tree_parent_ids runs the same kernels. The bound outputs start as NaN, so a row that no
        # kernel writes cannot pass on a stale value.
        C, K = 64, 4
        rng = np.random.default_rng(20267)
        for cap in (0, 4):
            model = self._varlen_conv_linear_model(C, K, cap, with_tree=True)
            cuda_sess = _make_cuda_session(self.ort, model)
            if cuda_sess is None:
                self.skipTest("CUDA EP unavailable")
            cpu_sess = _make_cpu_session(self.ort, model)
            for lengths in ((100, 0, 100), (0, 100, 0, 0, 5, 0, 60, 0)):
                with self.subTest(cap=cap, lengths=lengths):
                    B, T = len(lengths), sum(lengths)
                    feeds = {
                        "x": rng.standard_normal((T, C)).astype(np.float16),
                        "w": (rng.standard_normal((C, 1, K)) * 0.25).astype(np.float16),
                        "cu": np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32),
                        "init": rng.standard_normal((B, C, K - 1)).astype(np.float16),
                        "parents": np.full(T, -2, dtype=np.int32),
                    }
                    shapes = {"y": (T, C), "final_state": (B, C, K - 1)}
                    if cap:
                        feeds["cap_cnt"] = np.full(B, cap, dtype=np.int32)
                        shapes["su"] = (B, cap, C)
                    binding = _CudaGraphBinding(
                        self.ort, cuda_sess, feeds, {name: (shape, np.float16) for name, shape in shapes.items()}
                    )
                    got = binding.run({}, {name: np.full(s, np.nan, dtype=np.float16) for name, s in shapes.items()})
                    for name, ref in zip(shapes, cpu_sess.run(None, feeds), strict=True):
                        np.testing.assert_allclose(got[name], ref, rtol=2e-3, atol=2e-3, err_msg=name)

    def test_gated_delta_net_linear_steps_ignore_tree_parent_ids(self):
        # A tree-capable graph binds tree_parent_ids on prefill chunks too. Equal-length sequences longer than a tree
        # (no cu_seqlens) cannot hold one, so the input is ignored without the host validation (malformed parents
        # included), and an eager ragged batch whose sequences are all linear (-2) runs the linear engines: both
        # match a call without tree_parent_ids.
        hq, hk, hv, dk, dv, cap = 2, 2, 4, 128, 128, 8
        su_w = cap * (hv + hk * dk + hv * dv)
        rng = np.random.default_rng(20265)

        def build_model(ragged: bool, with_tree: bool):
            ins = ["q", "k", "v", "cu" if ragged else "", "decay", "beta", "s0", "a_log", "dt_bias", "cap_cnt"]
            vis = [
                helper.make_tensor_value_info("q", TensorProto.FLOAT16, ["T", hq, dk]),
                helper.make_tensor_value_info("k", TensorProto.FLOAT16, ["T", hk, dk]),
                helper.make_tensor_value_info("v", TensorProto.FLOAT16, ["T", hv, dv]),
                helper.make_tensor_value_info("decay", TensorProto.FLOAT16, ["T", hv]),
                helper.make_tensor_value_info("beta", TensorProto.FLOAT16, ["T", hv]),
                helper.make_tensor_value_info("s0", TensorProto.FLOAT, ["B", hv, dv, dk]),
                helper.make_tensor_value_info("a_log", TensorProto.FLOAT, [hv]),
                helper.make_tensor_value_info("dt_bias", TensorProto.FLOAT, [hv]),
                helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, ["B"]),
            ]
            if ragged:
                vis.append(helper.make_tensor_value_info("cu", TensorProto.INT32, ["B_plus_1"]))
            if with_tree:
                ins.extend(["", "", "", "parents"])
                vis.append(helper.make_tensor_value_info("parents", TensorProto.INT32, ["T"]))
            node = helper.make_node(
                "GatedDeltaNet",
                ins,
                ["out", "s_final", "su"],
                domain="com.microsoft",
                update_rule="gated_delta",
                gate_activation="softplus",
                beta_activation="sigmoid",
                qk_l2_norm=1,
                scale=1.0 / math.sqrt(dk),
                state_update_capacity=cap,
            )
            g = helper.make_graph(
                [node],
                "gdn_linear_tree",
                vis,
                [
                    helper.make_tensor_value_info("out", TensorProto.FLOAT16, ["T", hv, dv]),
                    helper.make_tensor_value_info("s_final", TensorProto.FLOAT, ["B", hv, dv, dk]),
                    helper.make_tensor_value_info("su", TensorProto.FLOAT, ["B", su_w]),
                ],
            )
            return helper.make_model(
                g, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
            )

        for ragged, lengths in ((False, (40, 40)), (True, (72, 8))):
            total = sum(lengths)
            feeds = {
                "q": rng.standard_normal((total, hq, dk)).astype(np.float16),
                "k": rng.standard_normal((total, hk, dk)).astype(np.float16),
                "v": rng.standard_normal((total, hv, dv)).astype(np.float16),
                "decay": rng.standard_normal((total, hv)).astype(np.float16),
                "beta": rng.standard_normal((total, hv)).astype(np.float16),
                "s0": (rng.standard_normal((len(lengths), hv, dv, dk)) * 0.1).astype(np.float32),
                "a_log": np.zeros((hv,), dtype=np.float32),
                "dt_bias": np.zeros((hv,), dtype=np.float32),
                "cap_cnt": np.full(len(lengths), cap, dtype=np.int32),
            }
            if ragged:
                feeds["cu"] = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
            tree_sess = _make_cuda_session(self.ort, build_model(ragged, with_tree=True))
            if tree_sess is None:
                self.skipTest("CUDA EP unavailable")
            linear_sess = _make_cuda_session(self.ort, build_model(ragged, with_tree=False))
            # Equal-length rows get a forward parent, which the host validation of a tree step rejects.
            parents = np.full(total, -2, dtype=np.int32) if ragged else np.tile(np.arange(1, lengths[0] + 1), 2)
            got = tree_sess.run(None, {**feeds, "parents": parents.astype(np.int32)})
            for name, value, ref in zip(("out", "s_final", "su"), got, linear_sess.run(None, feeds), strict=True):
                np.testing.assert_array_equal(value, ref, err_msg=f"ragged={ragged} {name}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--short-gemm-worker"]:
        _short_gemm_worker()
    else:
        unittest.main()
