# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""
Bit-exactness and lifecycle tests for DynamicSparseAttention QSA KV cache streaming
(`ep.cuda.dsa_kv_hot_cache_tokens`): pinned device-mapped host K/V + on-GPU CLOCK hot-block cache
and selective single-layer prefill VRAM staging, including CUDA graph capture/replay, speculative
draft rollback, unaligned prefill chunks, and new-turn self-reset (`dest_start == 0`).
"""

import concurrent.futures
import ctypes
import ctypes.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from cuda_plugin_ep_helper import CUDA_PLUGIN_EP_NAME, ensure_cuda_plugin_ep_registered
from onnx import TensorProto, helper, numpy_helper

import onnxruntime as ort

NUM_HEADS = 24
KV_HEADS = 2
HEAD_SIZE = 256
SOFTMAX_SCALE = 0.0625

_DLL_HANDLES = []


def _ensure_dll_directories():
    if not hasattr(os, "add_dll_directory") or _DLL_HANDLES:
        return
    torch_lib = str(Path(torch.__file__).resolve().parent / "lib")
    cuda_path = os.environ.get("CUDA_PATH", "")
    cudnn_home = os.environ.get("CUDNN_HOME", os.environ.get("CUDNN_PATH", ""))
    plugin_path = os.environ.get("ORT_CUDA_PLUGIN_PATH", "")
    candidates = [
        os.path.dirname(plugin_path) if plugin_path else "",
        torch_lib,
        os.path.join(cuda_path, "bin", "x64") if cuda_path else "",
        os.path.join(cuda_path, "bin") if cuda_path else "",
        os.path.join(cudnn_home, "bin", "x64") if cudnn_home else "",
        os.path.join(cudnn_home, "bin") if cudnn_home else "",
    ]
    seen = set()
    for d in candidates:
        if d and d not in seen and os.path.isdir(d):
            seen.add(d)
            _DLL_HANDLES.append(os.add_dll_directory(d))


def _load_cudart():
    _ensure_dll_directories()
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    cuda_root = Path(os.environ["CUDA_PATH"]) if os.environ.get("CUDA_PATH") else None
    candidates: list[str] = []

    if sys.platform == "win32":
        search_dirs = [torch_lib]
        if cuda_root is not None:
            search_dirs.extend([cuda_root / "bin" / "x64", cuda_root / "bin"])
        for d in search_dirs:
            if d.is_dir():
                candidates.extend(str(p) for p in sorted(d.glob("cudart64_*.dll"), reverse=True))
        found = ctypes.util.find_library("cudart")
        if found:
            candidates.append(found)
        candidates.extend(["cudart64_13.dll", "cudart64_12.dll", "cudart64_110.dll"])
    elif sys.platform == "darwin":
        found = ctypes.util.find_library("cudart")
        if found:
            candidates.append(found)
        candidates.append("libcudart.dylib")
    else:
        search_dirs = [torch_lib]
        if cuda_root is not None:
            search_dirs.extend([cuda_root / "lib64", cuda_root / "lib"])
        for d in search_dirs:
            if d.is_dir():
                candidates.extend(str(p) for p in sorted(d.glob("libcudart.so*"), reverse=True))
        found = ctypes.util.find_library("cudart")
        if found:
            candidates.append(found)
        candidates.extend(["libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0"])

    lib = None
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            lib = None
    if lib is None:
        raise RuntimeError(f"Could not load CUDA runtime library (tried: {candidates})")
    lib.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
    lib.cudaHostAlloc.restype = ctypes.c_int
    lib.cudaFreeHost.argtypes = [ctypes.c_void_p]
    lib.cudaFreeHost.restype = ctypes.c_int
    lib.cudaHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
    lib.cudaHostGetDevicePointer.restype = ctypes.c_int
    return lib


class MappedHostBuffer:
    def __init__(self, cudart, nbytes: int):
        self._cudart = cudart
        self.nbytes = max(16, int(nbytes))
        self.host_ptr = ctypes.c_void_p()
        self.dev_ptr = ctypes.c_void_p()
        # cudaHostAllocPortable (1) | cudaHostAllocMapped (2) = 3
        err = self._cudart.cudaHostAlloc(ctypes.byref(self.host_ptr), self.nbytes, 3)
        if err != 0:
            raise RuntimeError(f"cudaHostAlloc failed with error {err}")
        err = self._cudart.cudaHostGetDevicePointer(ctypes.byref(self.dev_ptr), self.host_ptr, 0)
        if err != 0:
            self._cudart.cudaFreeHost(self.host_ptr)
            self.host_ptr = ctypes.c_void_p()
            raise RuntimeError(f"cudaHostGetDevicePointer failed with error {err}")
        ctypes.memset(self.host_ptr, 0, self.nbytes)

    def numpy_view(self, dtype, shape):
        arr_t = ctypes.c_byte * int(np.prod(shape) * np.dtype(dtype).itemsize)
        buf = arr_t.from_address(self.host_ptr.value)
        return np.frombuffer(buf, dtype=dtype).reshape(shape)

    def close(self):
        if self.host_ptr.value:
            self._cudart.cudaFreeHost(self.host_ptr)
            self.host_ptr = ctypes.c_void_p()
            self.dev_ptr = ctypes.c_void_p()

    def __del__(self):
        self.close()


def _build_dsa_model(
    cache_capacity: int,
    max_selected: int,
    cache_elem_type: int,
    key_scale=None,
    value_scale=None,
    num_heads: int = NUM_HEADS,
    kv_num_heads: int = KV_HEADS,
    output_gate: bool = False,
):
    def vi(name, elem_type, shape):
        return helper.make_tensor_value_info(name, elem_type, shape)

    inputs = [
        "query",
        "key",
        "value",
        "past_key",
        "past_value",
        "",
        "",
        "selected_indices",
        "selected_counts",
        "seqlens_k",
        "total_sequence_length",
    ]
    initializers = [numpy_helper.from_array(np.array(cache_capacity, dtype=np.int32), name="total_sequence_length")]
    if key_scale is not None and value_scale is not None:
        inputs.extend([""] * 7 + ["key_scale", "value_scale"])
        initializers.extend(
            [
                numpy_helper.from_array(key_scale, name="key_scale"),
                numpy_helper.from_array(value_scale, name="value_scale"),
            ]
        )

    cache_shape = [1, kv_num_heads, cache_capacity, HEAD_SIZE]
    gate_inputs = []
    if output_gate:
        inputs.extend([""] * (20 - len(inputs)) + ["output_gate"])
        gate_inputs.append(vi("output_gate", TensorProto.BFLOAT16, [1, "rows", num_heads * HEAD_SIZE]))
    graph = helper.make_graph(
        [
            helper.make_node(
                "DynamicSparseAttention",
                inputs,
                ["output", "present_key", "present_value"],
                name="dsa_node_0",
                domain="com.microsoft",
                num_heads=num_heads,
                kv_num_heads=kv_num_heads,
                scale=SOFTMAX_SCALE,
            )
        ],
        "dsa_kv_stream_test",
        [
            vi("query", TensorProto.BFLOAT16, [1, "rows", num_heads * HEAD_SIZE]),
            vi("key", TensorProto.BFLOAT16, [1, "rows", kv_num_heads * HEAD_SIZE]),
            vi("value", TensorProto.BFLOAT16, [1, "rows", kv_num_heads * HEAD_SIZE]),
            vi("past_key", cache_elem_type, cache_shape),
            vi("past_value", cache_elem_type, cache_shape),
            vi("selected_indices", TensorProto.INT32, ["rows", max_selected]),
            vi("selected_counts", TensorProto.INT32, ["rows"]),
            vi("seqlens_k", TensorProto.INT32, [1]),
            *gate_inputs,
        ],
        [
            vi("output", TensorProto.BFLOAT16, [1, "rows", num_heads * HEAD_SIZE]),
            vi("present_key", cache_elem_type, cache_shape),
            vi("present_value", cache_elem_type, cache_shape),
        ],
        initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    return model.SerializeToString()


def _create_session(model_bytes: bytes, session_entries: dict[str, str], enable_cuda_graph: bool = False):
    _ensure_dll_directories()
    so = ort.SessionOptions()
    for k, v in session_entries.items():
        so.add_session_config_entry(k, v)
    ep_opts = {"enable_cuda_graph": "1"} if enable_cuda_graph else {}
    if ensure_cuda_plugin_ep_registered():
        ep_devs = [d for d in ort.get_ep_devices() if d.ep_name == CUDA_PLUGIN_EP_NAME]
        so.add_provider_for_devices(ep_devs[:1], ep_opts)
        return ort.InferenceSession(model_bytes, sess_options=so)
    return ort.InferenceSession(model_bytes, sess_options=so, providers=[("CUDAExecutionProvider", ep_opts)])


def _pick_sparse_blocks(
    rng: np.random.Generator, rows: int, dest_start: int, max_selected: int
) -> tuple[np.ndarray, np.ndarray]:
    indices = np.full((rows, max_selected), -1, dtype=np.int32)
    counts = np.zeros((rows,), dtype=np.int32)
    for r in range(rows):
        qpos = dest_start + r
        avail_blocks = (qpos // 4) + 1
        max_blocks = max_selected // 4
        # Always include sink block 0 and tail block, plus random historical blocks to stress CLOCK eviction.
        chosen_blocks = {0, qpos // 4}
        if avail_blocks > 2 and len(chosen_blocks) < max_blocks:
            pool = np.array([b for b in range(avail_blocks) if b not in chosen_blocks], dtype=np.int32)
            take = min(len(pool), max_blocks - len(chosen_blocks))
            if take > 0:
                chosen_blocks.update(int(x) for x in rng.choice(pool, size=take, replace=False))
        flat = []
        for b in sorted(chosen_blocks):
            for sub in range(4):
                tok = b * 4 + sub
                if tok <= qpos and len(flat) < max_selected:
                    flat.append(tok)
        counts[r] = len(flat)
        indices[r, : len(flat)] = np.array(flat, dtype=np.int32)
    return indices, counts


class TestDynamicSparseAttentionKvStreaming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 8:
            raise unittest.SkipTest("Requires SM80+ CUDA GPU")
        cls.cudart = _load_cudart()

    def _run_parity_scenario(self, cache_mode: str, decode_tc: bool, enable_cuda_graph: bool, max_selected: int = 512):
        rng = np.random.default_rng(20261115)
        torch.manual_seed(20261115)
        if max_selected > 256:
            # Exercises DynamicSparseAttentionInt8TcKernel / DynamicSparseAttentionFp16TcKernel (max_selected > 256)
            cache_capacity = 8192
            hot_tokens = 4160  # 1,040 slots = 8 * (512/4 + 2) < 2,048 total blocks -> active CLOCK evictions!
            prefill_chunks = [(1024, 0), (37, 1024), (4096, 1061)]  # ends at 5197 > 4160 hot_tokens!
        else:
            # Exercises FusedDynamicSparseAttentionKernel (max_selected <= 256)
            cache_capacity = 1024
            hot_tokens = 640
            prefill_chunks = [(512, 0), (37, 512), (200, 549)]

        if cache_mode == "int8":
            elem_type = TensorProto.INT8
            np_dtype = np.int8
            torch_cache_dtype = torch.int8
            key_scale = rng.uniform(0.005, 0.05, KV_HEADS * HEAD_SIZE).astype(np.float32)
            value_scale = rng.uniform(0.005, 0.03, KV_HEADS * HEAD_SIZE).astype(np.float32)
        else:
            elem_type = TensorProto.FLOAT16
            np_dtype = np.float16
            torch_cache_dtype = torch.float16
            key_scale = None
            value_scale = None

        model_bytes = _build_dsa_model(cache_capacity, max_selected, elem_type, key_scale, value_scale)
        base_entries = {
            "ep.cuda.dsa_decode_int8_tc": "1" if decode_tc else "0",
            "ep.cuda.dsa_kv_hot_cache_tokens": "0",
        }
        stream_entries = {
            "ep.cuda.dsa_decode_int8_tc": "1" if decode_tc else "0",
            "ep.cuda.dsa_kv_hot_cache_tokens": str(hot_tokens),
        }
        ref_sess = _create_session(model_bytes, base_entries, enable_cuda_graph=enable_cuda_graph)
        dut_sess = _create_session(model_bytes, stream_entries, enable_cuda_graph=enable_cuda_graph)

        cache_shape = (1, KV_HEADS, cache_capacity, HEAD_SIZE)
        cache_nbytes = int(np.prod(cache_shape) * np.dtype(np_dtype).itemsize)
        ref_k = torch.zeros(cache_shape, dtype=torch_cache_dtype, device="cuda")
        ref_v = torch.zeros(cache_shape, dtype=torch_cache_dtype, device="cuda")
        dut_k_map = MappedHostBuffer(self.cudart, cache_nbytes)
        dut_v_map = MappedHostBuffer(self.cudart, cache_nbytes)

        def run_step(rows: int, dest_start: int, fixed_buffers=None, graph_run_opts=None):
            total_len = dest_start + rows
            if fixed_buffers is None:
                q = torch.randn((1, rows, NUM_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
                k = torch.randn((1, rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
                v = torch.randn((1, rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
                sel_idx_np, sel_cnt_np = _pick_sparse_blocks(rng, rows, dest_start, max_selected)
                sel_idx = torch.from_numpy(sel_idx_np).to("cuda")
                sel_cnt = torch.from_numpy(sel_cnt_np).to("cuda")
                seqlens = torch.tensor([total_len - 1], dtype=torch.int32, device="cuda")
                ref_out = torch.empty_like(q)
                dut_out = torch.empty_like(q)
            else:
                q, k, v, sel_idx, sel_cnt, seqlens, ref_out, dut_out = fixed_buffers
                q.normal_()
                k.normal_()
                v.normal_()
                sel_idx_np, sel_cnt_np = _pick_sparse_blocks(rng, rows, dest_start, max_selected)
                sel_idx.copy_(torch.from_numpy(sel_idx_np))
                sel_cnt.copy_(torch.from_numpy(sel_cnt_np))
                seqlens.fill_(total_len - 1)

            b_ref = ref_sess.io_binding()
            b_dut = dut_sess.io_binding()
            for b, pk_ptr, pv_ptr, out_t in (
                (b_ref, ref_k.data_ptr(), ref_v.data_ptr(), ref_out),
                (b_dut, dut_k_map.dev_ptr.value, dut_v_map.dev_ptr.value, dut_out),
            ):
                b.bind_input("query", "cuda", 0, TensorProto.BFLOAT16, tuple(q.shape), q.data_ptr())
                b.bind_input("key", "cuda", 0, TensorProto.BFLOAT16, tuple(k.shape), k.data_ptr())
                b.bind_input("value", "cuda", 0, TensorProto.BFLOAT16, tuple(v.shape), v.data_ptr())
                b.bind_input("past_key", "cuda", 0, elem_type, cache_shape, pk_ptr)
                b.bind_input("past_value", "cuda", 0, elem_type, cache_shape, pv_ptr)
                b.bind_input("selected_indices", "cuda", 0, TensorProto.INT32, tuple(sel_idx.shape), sel_idx.data_ptr())
                b.bind_input("selected_counts", "cuda", 0, TensorProto.INT32, tuple(sel_cnt.shape), sel_cnt.data_ptr())
                b.bind_input("seqlens_k", "cuda", 0, TensorProto.INT32, (1,), seqlens.data_ptr())
                b.bind_output("output", "cuda", 0, TensorProto.BFLOAT16, tuple(out_t.shape), out_t.data_ptr())
                b.bind_output("present_key", "cuda", 0, elem_type, cache_shape, pk_ptr)
                b.bind_output("present_value", "cuda", 0, elem_type, cache_shape, pv_ptr)

            ref_sess.run_with_iobinding(b_ref, graph_run_opts)
            dut_sess.run_with_iobinding(b_dut, graph_run_opts)
            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(ref_out.view(torch.uint16), dut_out.view(torch.uint16)),
                f"Output mismatch at rows={rows}, dest_start={dest_start}, mode={cache_mode}, tc={decode_tc}",
            )

        eager_ro = ort.RunOptions()
        eager_ro.add_run_config_entry("gpu_graph_id", "-1")

        # 1. Chunked prefill including an unaligned chunk
        for chunk_rows, chunk_start in prefill_chunks:
            run_step(chunk_rows, chunk_start, graph_run_opts=eager_ro)
        committed_after_prefill = prefill_chunks[-1][0] + prefill_chunks[-1][1]

        # Verify authoritative host KV matches VRAM KV across all committed positions
        np.testing.assert_array_equal(
            ref_k[:, :, :committed_after_prefill, :].cpu().numpy(),
            dut_k_map.numpy_view(np_dtype, cache_shape)[:, :, :committed_after_prefill, :],
        )
        np.testing.assert_array_equal(
            ref_v[:, :, :committed_after_prefill, :].cpu().numpy(),
            dut_v_map.numpy_view(np_dtype, cache_shape)[:, :, :committed_after_prefill, :],
        )

        # 2. Multi-step S=8 speculative verification with partial acceptance (rollback!) & CLOCK evictions
        dec_rows = 8
        fixed = (
            torch.empty((1, dec_rows, NUM_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda"),
            torch.empty((1, dec_rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda"),
            torch.empty((1, dec_rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda"),
            torch.empty((dec_rows, max_selected), dtype=torch.int32, device="cuda"),
            torch.empty((dec_rows,), dtype=torch.int32, device="cuda"),
            torch.empty((1,), dtype=torch.int32, device="cuda"),
            torch.empty((1, dec_rows, NUM_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda"),
            torch.empty((1, dec_rows, NUM_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda"),
        )
        pos = committed_after_prefill
        for step in range(25):
            run_step(dec_rows, pos, fixed_buffers=fixed, graph_run_opts=None if enable_cuda_graph else eager_ro)
            # Accept 1..8 tokens (forcing frequent speculative draft rejections and partial-block overwrites)
            accepted = 1 + (step % 6)
            pos += accepted
            if pos + dec_rows > cache_capacity:
                break

        np.testing.assert_array_equal(
            ref_k[:, :, :pos, :].cpu().numpy(),
            dut_k_map.numpy_view(np_dtype, cache_shape)[:, :, :pos, :],
        )

        # 3. Turn reset (`dest_start == 0`) directly through the captured S=8 decode graph!
        ref_k.zero_()
        ref_v.zero_()
        ctypes.memset(dut_k_map.host_ptr, 0, cache_nbytes)
        ctypes.memset(dut_v_map.host_ptr, 0, cache_nbytes)
        pos = 0
        for step in range(8):
            run_step(dec_rows, pos, fixed_buffers=fixed, graph_run_opts=None if enable_cuda_graph else eager_ro)
            pos += 3 + (step % 4)

        dut_k_map.close()
        dut_v_map.close()

    def test_int8_tc_kv_streaming_with_cuda_graph(self):
        self._run_parity_scenario(cache_mode="int8", decode_tc=True, enable_cuda_graph=True)

    def test_int8_cuda_core_kv_streaming(self):
        self._run_parity_scenario(cache_mode="int8", decode_tc=False, enable_cuda_graph=False)

    def test_fp16_tc_kv_streaming_with_cuda_graph(self):
        self._run_parity_scenario(cache_mode="fp16", decode_tc=True, enable_cuda_graph=True)

    def test_int8_fused_small_budget_kv_streaming(self):
        self._run_parity_scenario(cache_mode="int8", decode_tc=True, enable_cuda_graph=True, max_selected=64)

    def test_device_backed_kv_bypasses_streaming_when_hot_cache_option_set(self):
        rng = np.random.default_rng(42)
        torch.manual_seed(42)
        cache_capacity = 2048
        max_selected = 512
        key_scale = rng.uniform(0.005, 0.05, KV_HEADS * HEAD_SIZE).astype(np.float32)
        value_scale = rng.uniform(0.005, 0.03, KV_HEADS * HEAD_SIZE).astype(np.float32)
        model_bytes = _build_dsa_model(cache_capacity, max_selected, TensorProto.INT8, key_scale, value_scale)
        ref_sess = _create_session(model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": "0"}, enable_cuda_graph=True)
        dut_sess = _create_session(model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": "512"}, enable_cuda_graph=True)

        cache_shape = (1, KV_HEADS, cache_capacity, HEAD_SIZE)
        ref_k = torch.zeros(cache_shape, dtype=torch.int8, device="cuda")
        ref_v = torch.zeros(cache_shape, dtype=torch.int8, device="cuda")
        dut_k = torch.zeros(cache_shape, dtype=torch.int8, device="cuda")
        dut_v = torch.zeros(cache_shape, dtype=torch.int8, device="cuda")
        q = torch.randn((1, 8, NUM_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((1, 8, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((1, 8, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        sel_idx_np, sel_cnt_np = _pick_sparse_blocks(rng, 8, 0, max_selected)
        sel_idx = torch.from_numpy(sel_idx_np).to("cuda")
        sel_cnt = torch.from_numpy(sel_cnt_np).to("cuda")
        seqlens = torch.tensor([7], dtype=torch.int32, device="cuda")
        ref_out = torch.empty_like(q)
        dut_out = torch.empty_like(q)
        for sess, pk, pv, out in ((ref_sess, ref_k, ref_v, ref_out), (dut_sess, dut_k, dut_v, dut_out)):
            b = sess.io_binding()
            b.bind_input("query", "cuda", 0, TensorProto.BFLOAT16, tuple(q.shape), q.data_ptr())
            b.bind_input("key", "cuda", 0, TensorProto.BFLOAT16, tuple(k.shape), k.data_ptr())
            b.bind_input("value", "cuda", 0, TensorProto.BFLOAT16, tuple(v.shape), v.data_ptr())
            b.bind_input("past_key", "cuda", 0, TensorProto.INT8, cache_shape, pk.data_ptr())
            b.bind_input("past_value", "cuda", 0, TensorProto.INT8, cache_shape, pv.data_ptr())
            b.bind_input("selected_indices", "cuda", 0, TensorProto.INT32, tuple(sel_idx.shape), sel_idx.data_ptr())
            b.bind_input("selected_counts", "cuda", 0, TensorProto.INT32, tuple(sel_cnt.shape), sel_cnt.data_ptr())
            b.bind_input("seqlens_k", "cuda", 0, TensorProto.INT32, (1,), seqlens.data_ptr())
            b.bind_output("output", "cuda", 0, TensorProto.BFLOAT16, tuple(out.shape), out.data_ptr())
            b.bind_output("present_key", "cuda", 0, TensorProto.INT8, cache_shape, pk.data_ptr())
            b.bind_output("present_value", "cuda", 0, TensorProto.INT8, cache_shape, pv.data_ptr())
            sess.run_with_iobinding(b)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(ref_out.view(torch.uint16), dut_out.view(torch.uint16)))

    def test_sparse_one_token_per_block_overflow_fallback(self):
        # Disjoint 1-token-per-block selections across S=8, max_selected=512 require 4,098 distinct blocks (> 1,040
        # hot slots for hot_tokens=4160). Verifies bounded miss writes (no metadata corruption) and bit-exact output
        # via the mapped-host fallback for both FP16 and INT8 caches.
        cache_capacity = 32768
        max_selected = 512
        hot_tokens = 4160
        rows = 8
        dest_start = 20000
        for cache_mode in ("fp16", "int8"):
            rng = np.random.default_rng(777 if cache_mode == "fp16" else 888)
            torch.manual_seed(777 if cache_mode == "fp16" else 888)
            if cache_mode == "int8":
                elem_type = TensorProto.INT8
                np_dtype = np.int8
                ks = rng.uniform(0.005, 0.05, KV_HEADS * HEAD_SIZE).astype(np.float32)
                vs = rng.uniform(0.005, 0.03, KV_HEADS * HEAD_SIZE).astype(np.float32)
            else:
                elem_type = TensorProto.FLOAT16
                np_dtype = np.float16
                ks, vs = None, None

            model_bytes = _build_dsa_model(cache_capacity, max_selected, elem_type, ks, vs)
            ref_sess = _create_session(model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": "0"})
            dut_sess = _create_session(model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": str(hot_tokens)})

            cache_shape = (1, KV_HEADS, cache_capacity, HEAD_SIZE)
            cache_nbytes = int(np.prod(cache_shape) * np.dtype(np_dtype).itemsize)
            dut_k_map = MappedHostBuffer(self.cudart, cache_nbytes)
            dut_v_map = MappedHostBuffer(self.cudart, cache_nbytes)
            if cache_mode == "int8":
                init_k = rng.integers(-60, 61, size=cache_shape, dtype=np.int8)
                init_v = rng.integers(-60, 61, size=cache_shape, dtype=np.int8)
            else:
                init_k = rng.normal(0.0, 0.5, size=cache_shape).astype(np.float16)
                init_v = rng.normal(0.0, 0.5, size=cache_shape).astype(np.float16)
            dut_k_map.numpy_view(np_dtype, cache_shape)[:] = init_k
            dut_v_map.numpy_view(np_dtype, cache_shape)[:] = init_v
            ref_k = torch.from_numpy(init_k).to("cuda")
            ref_v = torch.from_numpy(init_v).to("cuda")

            # Row r selects 512 disjoint 4-token blocks: block (r*512 + i), token 0 -> 4,096 distinct historical blocks
            # plus 2 newly appended blocks at dest_start=20000 -> 4,098 distinct blocks (> 1,040 slots).
            sel_idx_np = np.empty((rows, max_selected), dtype=np.int32)
            for r in range(rows):
                sel_idx_np[r] = (r * max_selected + np.arange(max_selected, dtype=np.int32)) * 4
            sel_cnt_np = np.full((rows,), max_selected, dtype=np.int32)

            q = torch.randn((1, rows, NUM_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
            k = torch.randn((1, rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
            v = torch.randn((1, rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
            sel_idx = torch.from_numpy(sel_idx_np).to("cuda")
            sel_cnt = torch.from_numpy(sel_cnt_np).to("cuda")
            seqlens = torch.tensor([dest_start + rows - 1], dtype=torch.int32, device="cuda")
            ref_out = torch.empty_like(q)
            dut_out = torch.empty_like(q)
            for sess, pk_ptr, pv_ptr, out_t in (
                (ref_sess, ref_k.data_ptr(), ref_v.data_ptr(), ref_out),
                (dut_sess, dut_k_map.dev_ptr.value, dut_v_map.dev_ptr.value, dut_out),
            ):
                b = sess.io_binding()
                b.bind_input("query", "cuda", 0, TensorProto.BFLOAT16, tuple(q.shape), q.data_ptr())
                b.bind_input("key", "cuda", 0, TensorProto.BFLOAT16, tuple(k.shape), k.data_ptr())
                b.bind_input("value", "cuda", 0, TensorProto.BFLOAT16, tuple(v.shape), v.data_ptr())
                b.bind_input("past_key", "cuda", 0, elem_type, cache_shape, pk_ptr)
                b.bind_input("past_value", "cuda", 0, elem_type, cache_shape, pv_ptr)
                b.bind_input("selected_indices", "cuda", 0, TensorProto.INT32, tuple(sel_idx.shape), sel_idx.data_ptr())
                b.bind_input("selected_counts", "cuda", 0, TensorProto.INT32, tuple(sel_cnt.shape), sel_cnt.data_ptr())
                b.bind_input("seqlens_k", "cuda", 0, TensorProto.INT32, (1,), seqlens.data_ptr())
                b.bind_output("output", "cuda", 0, TensorProto.BFLOAT16, tuple(out_t.shape), out_t.data_ptr())
                b.bind_output("present_key", "cuda", 0, elem_type, cache_shape, pk_ptr)
                b.bind_output("present_value", "cuda", 0, elem_type, cache_shape, pv_ptr)
                sess.run_with_iobinding(b)
            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(ref_out.view(torch.uint16), dut_out.view(torch.uint16)),
                f"Sparse 1-token-per-block overflow mismatch for cache_mode={cache_mode}",
            )
            dut_k_map.close()
            dut_v_map.close()

    def test_rebind_mapped_value_buffer_invalidates_hot_residency(self):
        # Rebinding only present_value with unchanged geometry and increasing dest_start must invalidate cached
        # hot-cache blocks so attention reads the newly bound value buffer rather than stale hot slots.
        rng = np.random.default_rng(1234)
        torch.manual_seed(1234)
        cache_capacity = 2048
        max_selected = 64
        hot_tokens = 512
        cache_shape = (1, KV_HEADS, cache_capacity, HEAD_SIZE)
        cache_nbytes = int(np.prod(cache_shape) * 2)

        model_bytes = _build_dsa_model(cache_capacity, max_selected, TensorProto.FLOAT16)
        ref_sess = _create_session(model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": "0"})
        dut_sess = _create_session(model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": str(hot_tokens)})

        k_map = MappedHostBuffer(self.cudart, cache_nbytes)
        v1_map = MappedHostBuffer(self.cudart, cache_nbytes)
        v2_map = MappedHostBuffer(self.cudart, cache_nbytes)
        init_k = rng.normal(0.0, 0.5, size=cache_shape).astype(np.float16)
        init_v1 = rng.normal(1.0, 0.2, size=cache_shape).astype(np.float16)
        init_v2 = rng.normal(-2.0, 0.2, size=cache_shape).astype(np.float16)
        k_map.numpy_view(np.float16, cache_shape)[:] = init_k
        v1_map.numpy_view(np.float16, cache_shape)[:] = init_v1
        v2_map.numpy_view(np.float16, cache_shape)[:] = init_v2

        ref_k = torch.from_numpy(init_k).to("cuda")
        ref_v2 = torch.from_numpy(init_v2).to("cuda")

        q = torch.randn((1, 4, NUM_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((1, 4, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((1, 4, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        sel_idx_np = np.tile(np.arange(max_selected, dtype=np.int32), (4, 1))
        sel_cnt_np = np.full((4,), max_selected, dtype=np.int32)
        sel_idx = torch.from_numpy(sel_idx_np).to("cuda")
        sel_cnt = torch.from_numpy(sel_cnt_np).to("cuda")

        def run_one(sess, pk_ptr, pv_ptr, dest_start):
            seqlens = torch.tensor([dest_start + 3], dtype=torch.int32, device="cuda")
            out_t = torch.empty_like(q)
            b = sess.io_binding()
            b.bind_input("query", "cuda", 0, TensorProto.BFLOAT16, tuple(q.shape), q.data_ptr())
            b.bind_input("key", "cuda", 0, TensorProto.BFLOAT16, tuple(k.shape), k.data_ptr())
            b.bind_input("value", "cuda", 0, TensorProto.BFLOAT16, tuple(v.shape), v.data_ptr())
            b.bind_input("past_key", "cuda", 0, TensorProto.FLOAT16, cache_shape, pk_ptr)
            b.bind_input("past_value", "cuda", 0, TensorProto.FLOAT16, cache_shape, pv_ptr)
            b.bind_input("selected_indices", "cuda", 0, TensorProto.INT32, tuple(sel_idx.shape), sel_idx.data_ptr())
            b.bind_input("selected_counts", "cuda", 0, TensorProto.INT32, tuple(sel_cnt.shape), sel_cnt.data_ptr())
            b.bind_input("seqlens_k", "cuda", 0, TensorProto.INT32, (1,), seqlens.data_ptr())
            b.bind_output("output", "cuda", 0, TensorProto.BFLOAT16, tuple(out_t.shape), out_t.data_ptr())
            b.bind_output("present_key", "cuda", 0, TensorProto.FLOAT16, cache_shape, pk_ptr)
            b.bind_output("present_value", "cuda", 0, TensorProto.FLOAT16, cache_shape, pv_ptr)
            sess.run_with_iobinding(b)
            torch.cuda.synchronize()
            return out_t

        # Step 1 populates blocks [0..15] from (k_map, v1_map) at dest_start=128.
        _ = run_one(dut_sess, k_map.dev_ptr.value, v1_map.dev_ptr.value, 128)
        # Step 2 rebinds ONLY present_value -> v2_map with increasing dest_start=136 (would NOT trigger dest_start reset).
        dut_out = run_one(dut_sess, k_map.dev_ptr.value, v2_map.dev_ptr.value, 136)
        ref_out = run_one(ref_sess, ref_k.data_ptr(), ref_v2.data_ptr(), 136)
        self.assertTrue(torch.equal(ref_out.view(torch.uint16), dut_out.view(torch.uint16)))
        k_map.close()
        v1_map.close()
        v2_map.close()

    def test_fallback_kernels_use_physical_hot_cache_addressing(self):
        # Covers two previously non-translated fallback paths when compact hot-cache buffers are bound:
        # 1) BF16 query + INT8 KV, S=8, max_selected=64, dsa_prefill_int8_tc=0
        # 2) Short FP16 decode S=2, num_heads=4, kv_num_heads=2 (group=2), max_selected=64 and max_selected=512
        cases = [
            (
                "int8_prefill_tc_off",
                TensorProto.INT8,
                2048,
                64,
                512,
                8,
                NUM_HEADS,
                KV_HEADS,
                {"ep.cuda.dsa_prefill_int8_tc": "0"},
            ),
            ("fp16_group2_fused", TensorProto.FLOAT16, 2048, 64, 512, 2, 4, 2, {}),
            ("fp16_group2_split", TensorProto.FLOAT16, 4096, 512, 1024, 2, 4, 2, {}),
        ]
        for label, elem_type, cache_capacity, max_selected, hot_tokens, rows, nh, kvh, extra in cases:
            with self.subTest(case=label):
                rng = np.random.default_rng(2026)
                torch.manual_seed(2026)
                is_int8 = elem_type == TensorProto.INT8
                np_dtype = np.int8 if is_int8 else np.float16
                ks = rng.uniform(0.005, 0.05, kvh * HEAD_SIZE).astype(np.float32) if is_int8 else None
                vs = rng.uniform(0.005, 0.03, kvh * HEAD_SIZE).astype(np.float32) if is_int8 else None
                model_bytes = _build_dsa_model(
                    cache_capacity, max_selected, elem_type, ks, vs, num_heads=nh, kv_num_heads=kvh
                )
                ref_opts = dict(extra, **{"ep.cuda.dsa_kv_hot_cache_tokens": "0"})
                dut_opts = dict(extra, **{"ep.cuda.dsa_kv_hot_cache_tokens": str(hot_tokens)})
                ref_sess = _create_session(model_bytes, ref_opts)
                dut_sess = _create_session(model_bytes, dut_opts)

                cache_shape = (1, kvh, cache_capacity, HEAD_SIZE)
                cache_nbytes = int(np.prod(cache_shape) * np.dtype(np_dtype).itemsize)
                dut_k_map = MappedHostBuffer(self.cudart, cache_nbytes)
                dut_v_map = MappedHostBuffer(self.cudart, cache_nbytes)
                if is_int8:
                    init_k = rng.integers(-60, 61, size=cache_shape, dtype=np.int8)
                    init_v = rng.integers(-60, 61, size=cache_shape, dtype=np.int8)
                else:
                    init_k = rng.normal(0.0, 0.5, size=cache_shape).astype(np.float16)
                    init_v = rng.normal(0.0, 0.5, size=cache_shape).astype(np.float16)
                dut_k_map.numpy_view(np_dtype, cache_shape)[:] = init_k
                dut_v_map.numpy_view(np_dtype, cache_shape)[:] = init_v
                ref_k = torch.from_numpy(init_k).to("cuda")
                ref_v = torch.from_numpy(init_v).to("cuda")

                dest_start = cache_capacity - 64
                sel_idx_np, sel_cnt_np = _pick_sparse_blocks(rng, rows, dest_start, max_selected)
                q = torch.randn((1, rows, nh * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
                k = torch.randn((1, rows, kvh * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
                v = torch.randn((1, rows, kvh * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
                sel_idx = torch.from_numpy(sel_idx_np).to("cuda")
                sel_cnt = torch.from_numpy(sel_cnt_np).to("cuda")
                seqlens = torch.tensor([dest_start + rows - 1], dtype=torch.int32, device="cuda")
                ref_out = torch.empty_like(q)
                dut_out = torch.empty_like(q)
                for sess, pk_ptr, pv_ptr, out_t in (
                    (ref_sess, ref_k.data_ptr(), ref_v.data_ptr(), ref_out),
                    (dut_sess, dut_k_map.dev_ptr.value, dut_v_map.dev_ptr.value, dut_out),
                ):
                    b = sess.io_binding()
                    b.bind_input("query", "cuda", 0, TensorProto.BFLOAT16, tuple(q.shape), q.data_ptr())
                    b.bind_input("key", "cuda", 0, TensorProto.BFLOAT16, tuple(k.shape), k.data_ptr())
                    b.bind_input("value", "cuda", 0, TensorProto.BFLOAT16, tuple(v.shape), v.data_ptr())
                    b.bind_input("past_key", "cuda", 0, elem_type, cache_shape, pk_ptr)
                    b.bind_input("past_value", "cuda", 0, elem_type, cache_shape, pv_ptr)
                    b.bind_input(
                        "selected_indices", "cuda", 0, TensorProto.INT32, tuple(sel_idx.shape), sel_idx.data_ptr()
                    )
                    b.bind_input(
                        "selected_counts", "cuda", 0, TensorProto.INT32, tuple(sel_cnt.shape), sel_cnt.data_ptr()
                    )
                    b.bind_input("seqlens_k", "cuda", 0, TensorProto.INT32, (1,), seqlens.data_ptr())
                    b.bind_output("output", "cuda", 0, TensorProto.BFLOAT16, tuple(out_t.shape), out_t.data_ptr())
                    b.bind_output("present_key", "cuda", 0, elem_type, cache_shape, pk_ptr)
                    b.bind_output("present_value", "cuda", 0, elem_type, cache_shape, pv_ptr)
                    sess.run_with_iobinding(b)
                torch.cuda.synchronize()
                if label == "int8_prefill_tc_off":
                    # Reference runs BF16-MMA DynamicSparseAttentionPrefillKernel while hot-cache decode routes to
                    # FP32-accumulating FusedDynamicSparseAttentionKernel (~1 BF16 ULP difference, never OOB garbage).
                    torch.testing.assert_close(dut_out.float(), ref_out.float(), atol=1e-2, rtol=1e-2)
                else:
                    self.assertTrue(
                        torch.equal(ref_out.view(torch.uint16), dut_out.view(torch.uint16)),
                        f"Fallback kernel physical-addressing mismatch for {label}",
                    )
                dut_k_map.close()
                dut_v_map.close()

    def test_captured_replay_ignores_poisoned_inactive_selector_rows(self):
        # On CUDA graph replay with active_rows < S (`ep.cuda.decode_active_rows_ptr`), DsaKvHotResolveKernel must
        # only scan rows [0, active_rows), ignoring poisoned inactive rows that would otherwise consume hot slots.
        rng = np.random.default_rng(31415)
        torch.manual_seed(31415)
        cache_capacity = 32768
        max_selected = 512
        hot_tokens = 4160
        rows = 8
        active_count = 2
        dest_start = 20000

        model_bytes = _build_dsa_model(cache_capacity, max_selected, TensorProto.FLOAT16)
        ref_sess = _create_session(model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": "0"}, enable_cuda_graph=True)
        dut_sess = _create_session(
            model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": str(hot_tokens)}, enable_cuda_graph=True
        )

        cache_shape = (1, KV_HEADS, cache_capacity, HEAD_SIZE)
        cache_nbytes = int(np.prod(cache_shape) * 2)
        init_k = rng.normal(0.0, 0.5, size=cache_shape).astype(np.float16)
        init_v = rng.normal(0.0, 0.5, size=cache_shape).astype(np.float16)
        dut_k_map = MappedHostBuffer(self.cudart, cache_nbytes)
        dut_v_map = MappedHostBuffer(self.cudart, cache_nbytes)
        dut_k_map.numpy_view(np.float16, cache_shape)[:] = init_k
        dut_v_map.numpy_view(np.float16, cache_shape)[:] = init_v
        ref_k = torch.from_numpy(init_k).to("cuda")
        ref_v = torch.from_numpy(init_v).to("cuda")

        q = torch.randn((1, rows, NUM_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((1, rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((1, rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        sel_idx = torch.zeros((rows, max_selected), dtype=torch.int32, device="cuda")
        sel_cnt = torch.full((rows,), max_selected, dtype=torch.int32, device="cuda")
        seqlens = torch.tensor([dest_start + rows - 1], dtype=torch.int32, device="cuda")
        ref_out = torch.empty_like(q)
        dut_out = torch.empty_like(q)
        active_word = torch.tensor([rows], dtype=torch.int64, device="cuda")

        ro = ort.RunOptions()
        ro.add_run_config_entry("ep.cuda.decode_active_rows_ptr", str(active_word.data_ptr()))

        b_ref = ref_sess.io_binding()
        b_dut = dut_sess.io_binding()
        for b, pk_ptr, pv_ptr, out_t in (
            (b_ref, ref_k.data_ptr(), ref_v.data_ptr(), ref_out),
            (b_dut, dut_k_map.dev_ptr.value, dut_v_map.dev_ptr.value, dut_out),
        ):
            b.bind_input("query", "cuda", 0, TensorProto.BFLOAT16, tuple(q.shape), q.data_ptr())
            b.bind_input("key", "cuda", 0, TensorProto.BFLOAT16, tuple(k.shape), k.data_ptr())
            b.bind_input("value", "cuda", 0, TensorProto.BFLOAT16, tuple(v.shape), v.data_ptr())
            b.bind_input("past_key", "cuda", 0, TensorProto.FLOAT16, cache_shape, pk_ptr)
            b.bind_input("past_value", "cuda", 0, TensorProto.FLOAT16, cache_shape, pv_ptr)
            b.bind_input("selected_indices", "cuda", 0, TensorProto.INT32, tuple(sel_idx.shape), sel_idx.data_ptr())
            b.bind_input("selected_counts", "cuda", 0, TensorProto.INT32, tuple(sel_cnt.shape), sel_cnt.data_ptr())
            b.bind_input("seqlens_k", "cuda", 0, TensorProto.INT32, (1,), seqlens.data_ptr())
            b.bind_output("output", "cuda", 0, TensorProto.BFLOAT16, tuple(out_t.shape), out_t.data_ptr())
            b.bind_output("present_key", "cuda", 0, TensorProto.FLOAT16, cache_shape, pk_ptr)
            b.bind_output("present_value", "cuda", 0, TensorProto.FLOAT16, cache_shape, pv_ptr)

        # Warmup + capture with valid indices on all rows.
        clean_idx_np, clean_cnt_np = _pick_sparse_blocks(rng, rows, dest_start, max_selected)
        sel_idx.copy_(torch.from_numpy(clean_idx_np))
        sel_cnt.copy_(torch.from_numpy(clean_cnt_np))
        for _ in range(2):
            ref_sess.run_with_iobinding(b_ref, ro)
            dut_sess.run_with_iobinding(b_dut, ro)
        torch.cuda.synchronize()

        # Replay with active_rows=2 and poisoned inactive rows [2..7] containing 3,072 disjoint blocks (plus garbage).
        active_word.fill_(active_count)
        poisoned_idx = clean_idx_np.copy()
        for r in range(active_count, rows):
            poisoned_idx[r] = (r * max_selected + np.arange(max_selected, dtype=np.int32)) * 4
        sel_idx.copy_(torch.from_numpy(poisoned_idx))
        sel_cnt.fill_(max_selected)
        seqlens.fill_(dest_start + 8 + rows - 1)
        q.normal_()
        k.normal_()
        v.normal_()
        ref_sess.run_with_iobinding(b_ref, ro)
        dut_sess.run_with_iobinding(b_dut, ro)
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(
                ref_out[:, :active_count, :].view(torch.uint16),
                dut_out[:, :active_count, :].view(torch.uint16),
            )
        )
        dut_k_map.close()
        dut_v_map.close()

    def test_int8_decode_replay_zeros_inactive_rows_with_nan_gate(self):
        rows, active_count = 8, 2
        cache_capacity, max_selected = 1024, 512
        scales = np.ones(KV_HEADS * HEAD_SIZE, dtype=np.float32)
        model_bytes = _build_dsa_model(cache_capacity, max_selected, TensorProto.INT8, scales, scales, output_gate=True)
        sess = _create_session(
            model_bytes,
            {"ep.cuda.dsa_decode_int8_tc": "1", "ep.cuda.dsa_decode_int8_tc_tiles_per_split": "1"},
            enable_cuda_graph=True,
        )

        cache_shape = (1, KV_HEADS, cache_capacity, HEAD_SIZE)
        q = torch.zeros((1, rows, NUM_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        kv = torch.zeros((1, rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        pk = torch.zeros(cache_shape, dtype=torch.int8, device="cuda")
        pv = torch.full_like(pk, 8)
        indices = torch.zeros((rows, max_selected), dtype=torch.int32, device="cuda")
        counts = torch.ones(rows, dtype=torch.int32, device="cuda")
        seqlens = torch.tensor([cache_capacity - 1], dtype=torch.int32, device="cuda")
        gate, out = torch.zeros_like(q), torch.empty_like(q)
        active_word = torch.tensor([rows], dtype=torch.int64, device="cuda")
        ro = ort.RunOptions()
        ro.add_run_config_entry("ep.cuda.decode_active_rows_ptr", str(active_word.data_ptr()))
        binding = sess.io_binding()
        for name, tensor, dtype in (
            ("query", q, TensorProto.BFLOAT16),
            ("key", kv, TensorProto.BFLOAT16),
            ("value", kv, TensorProto.BFLOAT16),
            ("past_key", pk, TensorProto.INT8),
            ("past_value", pv, TensorProto.INT8),
            ("selected_indices", indices, TensorProto.INT32),
            ("selected_counts", counts, TensorProto.INT32),
            ("seqlens_k", seqlens, TensorProto.INT32),
            ("output_gate", gate, TensorProto.BFLOAT16),
        ):
            binding.bind_input(name, "cuda", 0, dtype, tuple(tensor.shape), tensor.data_ptr())
        binding.bind_output("output", "cuda", 0, TensorProto.BFLOAT16, tuple(out.shape), out.data_ptr())
        binding.bind_output("present_key", "cuda", 0, TensorProto.INT8, cache_shape, pk.data_ptr())
        binding.bind_output("present_value", "cuda", 0, TensorProto.INT8, cache_shape, pv.data_ptr())
        torch.cuda.synchronize()
        for _ in range(2):
            sess.run_with_iobinding(binding, ro)
        torch.cuda.synchronize()
        self.assertTrue(torch.all(out == 4).item())

        active_word.fill_(active_count)
        gate[:, active_count:, :].fill_(float("nan"))
        torch.cuda.synchronize()
        sess.run_with_iobinding(binding, ro)
        torch.cuda.synchronize()
        self.assertTrue(torch.all(out[:, :active_count, :] == 4).item())
        self.assertTrue(torch.all(out[:, active_count:, :] == 0).item())

    def test_concurrent_runs_share_hot_cache_safely(self):
        rng = np.random.default_rng(9001)
        torch.manual_seed(9001)
        cache_capacity = 8192
        max_selected = 512
        hot_tokens = 4160
        cache_shape = (1, KV_HEADS, cache_capacity, HEAD_SIZE)
        cache_nbytes = int(np.prod(cache_shape) * 2)

        model_bytes = _build_dsa_model(cache_capacity, max_selected, TensorProto.FLOAT16)
        ref_sess = _create_session(model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": "0"})
        dut_sess = _create_session(model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": str(hot_tokens)})

        workers = []
        for idx in range(2):
            k_map = MappedHostBuffer(self.cudart, cache_nbytes)
            v_map = MappedHostBuffer(self.cudart, cache_nbytes)
            init_k = rng.normal(0.0, 0.5, size=cache_shape).astype(np.float16)
            init_v = rng.normal(float(idx * 4 - 2), 0.25, size=cache_shape).astype(np.float16)
            k_map.numpy_view(np.float16, cache_shape)[:] = init_k
            v_map.numpy_view(np.float16, cache_shape)[:] = init_v
            ref_k = torch.from_numpy(init_k).to("cuda")
            ref_v = torch.from_numpy(init_v).to("cuda")
            q = torch.randn((1, 4, NUM_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
            k = torch.randn((1, 4, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
            v = torch.randn((1, 4, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
            sel_idx = torch.from_numpy(np.tile(np.arange(max_selected, dtype=np.int32), (4, 1))).to("cuda")
            sel_cnt = torch.full((4,), max_selected, dtype=torch.int32, device="cuda")
            workers.append((k_map, v_map, ref_k, ref_v, q, k, v, sel_idx, sel_cnt))

        seqlens_steps = [torch.tensor([1024 + step * 8 + 3], dtype=torch.int32, device="cuda") for step in range(4)]
        ref_outs = [[torch.empty_like(w[4]) for w in workers] for _ in range(4)]
        dut_outs = [[torch.empty_like(w[4]) for w in workers] for _ in range(4)]
        torch.cuda.synchronize()

        def run_one(sess, pk_ptr, pv_ptr, q, k, v, sel_idx, sel_cnt, seqlens, out_t):
            b = sess.io_binding()
            b.bind_input("query", "cuda", 0, TensorProto.BFLOAT16, tuple(q.shape), q.data_ptr())
            b.bind_input("key", "cuda", 0, TensorProto.BFLOAT16, tuple(k.shape), k.data_ptr())
            b.bind_input("value", "cuda", 0, TensorProto.BFLOAT16, tuple(v.shape), v.data_ptr())
            b.bind_input("past_key", "cuda", 0, TensorProto.FLOAT16, cache_shape, pk_ptr)
            b.bind_input("past_value", "cuda", 0, TensorProto.FLOAT16, cache_shape, pv_ptr)
            b.bind_input("selected_indices", "cuda", 0, TensorProto.INT32, tuple(sel_idx.shape), sel_idx.data_ptr())
            b.bind_input("selected_counts", "cuda", 0, TensorProto.INT32, tuple(sel_cnt.shape), sel_cnt.data_ptr())
            b.bind_input("seqlens_k", "cuda", 0, TensorProto.INT32, (1,), seqlens.data_ptr())
            b.bind_output("output", "cuda", 0, TensorProto.BFLOAT16, tuple(out_t.shape), out_t.data_ptr())
            b.bind_output("present_key", "cuda", 0, TensorProto.FLOAT16, cache_shape, pk_ptr)
            b.bind_output("present_value", "cuda", 0, TensorProto.FLOAT16, cache_shape, pv_ptr)
            sess.run_with_iobinding(b)

        # Compute deterministic single-threaded references first.
        for step in range(4):
            for idx, w in enumerate(workers):
                _, _, ref_k, ref_v, q, k, v, sel_idx, sel_cnt = w
                run_one(
                    ref_sess,
                    ref_k.data_ptr(),
                    ref_v.data_ptr(),
                    q,
                    k,
                    v,
                    sel_idx,
                    sel_cnt,
                    seqlens_steps[step],
                    ref_outs[step][idx],
                )
        torch.cuda.synchronize()

        # Run both workers concurrently on the same streaming session for 4 steps.
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for step in range(4):
                futs = [
                    pool.submit(
                        run_one,
                        dut_sess,
                        w[0].dev_ptr.value,
                        w[1].dev_ptr.value,
                        w[4],
                        w[5],
                        w[6],
                        w[7],
                        w[8],
                        seqlens_steps[step],
                        dut_outs[step][idx],
                    )
                    for idx, w in enumerate(workers)
                ]
                for f in futs:
                    f.result()
                torch.cuda.synchronize()
                for idx in range(2):
                    self.assertTrue(
                        torch.equal(ref_outs[step][idx].view(torch.uint16), dut_outs[step][idx].view(torch.uint16)),
                        f"Concurrent run mismatch at step={step}, worker={idx}",
                    )

        for w in workers:
            w[0].close()
            w[1].close()

    def test_int_max_hot_cache_tokens_no_overflow(self):
        rng = np.random.default_rng(2027)
        torch.manual_seed(2027)
        cache_capacity = 2048
        max_selected = 64
        cache_shape = (1, KV_HEADS, cache_capacity, HEAD_SIZE)
        cache_nbytes = int(np.prod(cache_shape) * 2)
        model_bytes = _build_dsa_model(cache_capacity, max_selected, TensorProto.FLOAT16)
        ref_sess = _create_session(model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": "0"})
        dut_sess = _create_session(model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": str(2**31 - 1)})

        dut_k_map = MappedHostBuffer(self.cudart, cache_nbytes)
        dut_v_map = MappedHostBuffer(self.cudart, cache_nbytes)
        ref_k = torch.zeros(cache_shape, dtype=torch.float16, device="cuda")
        ref_v = torch.zeros(cache_shape, dtype=torch.float16, device="cuda")
        dut_k_map.numpy_view(np.float16, cache_shape).fill(0)
        dut_v_map.numpy_view(np.float16, cache_shape).fill(0)

        rows = 8
        q = torch.randn((1, rows, NUM_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((1, rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((1, rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        sel_idx_np, sel_cnt_np = _pick_sparse_blocks(rng, rows, 0, max_selected)
        sel_idx = torch.from_numpy(sel_idx_np).to("cuda")
        sel_cnt = torch.from_numpy(sel_cnt_np).to("cuda")
        seqlens = torch.tensor([rows - 1], dtype=torch.int32, device="cuda")
        ref_out = torch.empty_like(q)
        dut_out = torch.empty_like(q)
        for sess, pk_ptr, pv_ptr, out_t in (
            (ref_sess, ref_k.data_ptr(), ref_v.data_ptr(), ref_out),
            (dut_sess, dut_k_map.dev_ptr.value, dut_v_map.dev_ptr.value, dut_out),
        ):
            b = sess.io_binding()
            b.bind_input("query", "cuda", 0, TensorProto.BFLOAT16, tuple(q.shape), q.data_ptr())
            b.bind_input("key", "cuda", 0, TensorProto.BFLOAT16, tuple(k.shape), k.data_ptr())
            b.bind_input("value", "cuda", 0, TensorProto.BFLOAT16, tuple(v.shape), v.data_ptr())
            b.bind_input("past_key", "cuda", 0, TensorProto.FLOAT16, cache_shape, pk_ptr)
            b.bind_input("past_value", "cuda", 0, TensorProto.FLOAT16, cache_shape, pv_ptr)
            b.bind_input("selected_indices", "cuda", 0, TensorProto.INT32, tuple(sel_idx.shape), sel_idx.data_ptr())
            b.bind_input("selected_counts", "cuda", 0, TensorProto.INT32, tuple(sel_cnt.shape), sel_cnt.data_ptr())
            b.bind_input("seqlens_k", "cuda", 0, TensorProto.INT32, (1,), seqlens.data_ptr())
            b.bind_output("output", "cuda", 0, TensorProto.BFLOAT16, tuple(out_t.shape), out_t.data_ptr())
            b.bind_output("present_key", "cuda", 0, TensorProto.FLOAT16, cache_shape, pk_ptr)
            b.bind_output("present_value", "cuda", 0, TensorProto.FLOAT16, cache_shape, pv_ptr)
            sess.run_with_iobinding(b)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(ref_out.view(torch.uint16), dut_out.view(torch.uint16)))
        dut_k_map.close()
        dut_v_map.close()

    def test_bypass_aliasing_captured_kv_invalidates_hot_cache(self):
        # Capture and replay a CUDA graph on mapped (k_map, v_map), then execute an out-of-place bypass
        # (past != present, aliasing the same present k_map/v_map) with fresh KV values, and verify the
        # subsequent replay of the captured graph sees the invalidated/updated KV bit-exact.
        rng = np.random.default_rng(2028)
        torch.manual_seed(2028)
        cache_capacity = 2048
        max_selected = 64
        hot_tokens = 512
        rows = 4
        cache_shape = (1, KV_HEADS, cache_capacity, HEAD_SIZE)
        cache_nbytes = int(np.prod(cache_shape) * 2)

        model_bytes = _build_dsa_model(cache_capacity, max_selected, TensorProto.FLOAT16)
        ref_sess = _create_session(model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": "0"}, enable_cuda_graph=True)
        dut_sess = _create_session(
            model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": str(hot_tokens)}, enable_cuda_graph=True
        )

        k_map = MappedHostBuffer(self.cudart, cache_nbytes)
        v_map = MappedHostBuffer(self.cudart, cache_nbytes)
        k_src_map = MappedHostBuffer(self.cudart, cache_nbytes)
        v_src_map = MappedHostBuffer(self.cudart, cache_nbytes)
        init_k1 = rng.normal(0.0, 0.5, size=cache_shape).astype(np.float16)
        init_v1 = rng.normal(1.5, 0.25, size=cache_shape).astype(np.float16)
        init_k2 = rng.normal(0.0, 0.5, size=cache_shape).astype(np.float16)
        init_v2 = rng.normal(-2.5, 0.25, size=cache_shape).astype(np.float16)
        k_map.numpy_view(np.float16, cache_shape)[:] = init_k1
        v_map.numpy_view(np.float16, cache_shape)[:] = init_v1
        k_src_map.numpy_view(np.float16, cache_shape)[:] = init_k2
        v_src_map.numpy_view(np.float16, cache_shape)[:] = init_v2

        ref_k = torch.from_numpy(init_k1).to("cuda")
        ref_v = torch.from_numpy(init_v1).to("cuda")
        ref_k_src = torch.from_numpy(init_k2).to("cuda")
        ref_v_src = torch.from_numpy(init_v2).to("cuda")

        q = torch.randn((1, rows, NUM_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((1, rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((1, rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        sel_idx = torch.from_numpy(np.tile(np.arange(max_selected, dtype=np.int32), (rows, 1))).to("cuda")
        sel_cnt = torch.full((rows,), max_selected, dtype=torch.int32, device="cuda")
        seqlens = torch.tensor([128 + rows - 1], dtype=torch.int32, device="cuda")
        ref_out = torch.empty_like(q)
        dut_out = torch.empty_like(q)

        def make_binding(sess, past_k_ptr, past_v_ptr, pres_k_ptr, pres_v_ptr, out_t):
            b = sess.io_binding()
            b.bind_input("query", "cuda", 0, TensorProto.BFLOAT16, tuple(q.shape), q.data_ptr())
            b.bind_input("key", "cuda", 0, TensorProto.BFLOAT16, tuple(k.shape), k.data_ptr())
            b.bind_input("value", "cuda", 0, TensorProto.BFLOAT16, tuple(v.shape), v.data_ptr())
            b.bind_input("past_key", "cuda", 0, TensorProto.FLOAT16, cache_shape, past_k_ptr)
            b.bind_input("past_value", "cuda", 0, TensorProto.FLOAT16, cache_shape, past_v_ptr)
            b.bind_input("selected_indices", "cuda", 0, TensorProto.INT32, tuple(sel_idx.shape), sel_idx.data_ptr())
            b.bind_input("selected_counts", "cuda", 0, TensorProto.INT32, tuple(sel_cnt.shape), sel_cnt.data_ptr())
            b.bind_input("seqlens_k", "cuda", 0, TensorProto.INT32, (1,), seqlens.data_ptr())
            b.bind_output("output", "cuda", 0, TensorProto.BFLOAT16, tuple(out_t.shape), out_t.data_ptr())
            b.bind_output("present_key", "cuda", 0, TensorProto.FLOAT16, cache_shape, pres_k_ptr)
            b.bind_output("present_value", "cuda", 0, TensorProto.FLOAT16, cache_shape, pres_v_ptr)
            return b

        b_ref_graph = make_binding(
            ref_sess, ref_k.data_ptr(), ref_v.data_ptr(), ref_k.data_ptr(), ref_v.data_ptr(), ref_out
        )
        b_dut_graph = make_binding(
            dut_sess, k_map.dev_ptr.value, v_map.dev_ptr.value, k_map.dev_ptr.value, v_map.dev_ptr.value, dut_out
        )
        # 1. Warmup + capture + replay on (k_map, v_map).
        for _ in range(2):
            ref_sess.run_with_iobinding(b_ref_graph)
            dut_sess.run_with_iobinding(b_dut_graph)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(ref_out.view(torch.uint16), dut_out.view(torch.uint16)))

        # 2. Out-of-place bypass (past != present) writing new KV into the SAME captured (k_map, v_map).
        eager_ro = ort.RunOptions()
        eager_ro.add_run_config_entry("gpu_graph_id", "-1")
        b_ref_bypass = make_binding(
            ref_sess, ref_k_src.data_ptr(), ref_v_src.data_ptr(), ref_k.data_ptr(), ref_v.data_ptr(), ref_out
        )
        b_dut_bypass = make_binding(
            dut_sess,
            k_src_map.dev_ptr.value,
            v_src_map.dev_ptr.value,
            k_map.dev_ptr.value,
            v_map.dev_ptr.value,
            dut_out,
        )
        seqlens.fill_(136 + rows - 1)
        ref_sess.run_with_iobinding(b_ref_bypass, eager_ro)
        dut_sess.run_with_iobinding(b_dut_bypass, eager_ro)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(ref_out.view(torch.uint16), dut_out.view(torch.uint16)))

        # 3. Replay the captured graph on the aliased (k_map, v_map) with increasing dest_start (no dest_start==0 reset).
        seqlens.fill_(144 + rows - 1)
        ref_sess.run_with_iobinding(b_ref_graph)
        dut_sess.run_with_iobinding(b_dut_graph)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(ref_out.view(torch.uint16), dut_out.view(torch.uint16)))

        k_map.close()
        v_map.close()
        k_src_map.close()
        v_src_map.close()

    def test_eager_update_from_other_thread_then_replay(self):
        # Capture a graph on (k_map, v_map), then run an eager step from another thread that overwrites tokens in a
        # block the captured hot cache already holds, and replay. With per-thread graph streams the eager run is on
        # another stream and must be rejected rather than building a second hot-cache map whose updates the captured
        # map never sees; with one unified stream it shares the captured map. Either way the replay must match.
        rng = np.random.default_rng(2029)
        torch.manual_seed(2029)
        cache_capacity = 2048
        max_selected = 64
        hot_tokens = 512
        rows = 4
        cache_shape = (1, KV_HEADS, cache_capacity, HEAD_SIZE)
        cache_nbytes = int(np.prod(cache_shape) * 2)

        model_bytes = _build_dsa_model(cache_capacity, max_selected, TensorProto.FLOAT16)
        ref_sess = _create_session(model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": "0"}, enable_cuda_graph=True)
        dut_sess = _create_session(
            model_bytes, {"ep.cuda.dsa_kv_hot_cache_tokens": str(hot_tokens)}, enable_cuda_graph=True
        )

        k_map = MappedHostBuffer(self.cudart, cache_nbytes)
        v_map = MappedHostBuffer(self.cudart, cache_nbytes)
        init_k = rng.normal(0.0, 0.5, size=cache_shape).astype(np.float16)
        init_v = rng.normal(0.5, 0.25, size=cache_shape).astype(np.float16)
        k_map.numpy_view(np.float16, cache_shape)[:] = init_k
        v_map.numpy_view(np.float16, cache_shape)[:] = init_v
        ref_k = torch.from_numpy(init_k).to("cuda")
        ref_v = torch.from_numpy(init_v).to("cuda")

        q = torch.randn((1, rows, NUM_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((1, rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((1, rows, KV_HEADS * HEAD_SIZE), dtype=torch.bfloat16, device="cuda")
        # Every row selects tokens [0, max_selected), so the first blocks become hot-cache resident.
        sel_idx = torch.from_numpy(np.tile(np.arange(max_selected, dtype=np.int32), (rows, 1))).to("cuda")
        sel_cnt = torch.full((rows,), max_selected, dtype=torch.int32, device="cuda")
        seqlens = torch.tensor([128 + rows - 1], dtype=torch.int32, device="cuda")
        ref_out = torch.empty_like(q)
        dut_out = torch.empty_like(q)

        def make_binding(sess, pk_ptr, pv_ptr, out_t):
            b = sess.io_binding()
            b.bind_input("query", "cuda", 0, TensorProto.BFLOAT16, tuple(q.shape), q.data_ptr())
            b.bind_input("key", "cuda", 0, TensorProto.BFLOAT16, tuple(k.shape), k.data_ptr())
            b.bind_input("value", "cuda", 0, TensorProto.BFLOAT16, tuple(v.shape), v.data_ptr())
            b.bind_input("past_key", "cuda", 0, TensorProto.FLOAT16, cache_shape, pk_ptr)
            b.bind_input("past_value", "cuda", 0, TensorProto.FLOAT16, cache_shape, pv_ptr)
            b.bind_input("selected_indices", "cuda", 0, TensorProto.INT32, tuple(sel_idx.shape), sel_idx.data_ptr())
            b.bind_input("selected_counts", "cuda", 0, TensorProto.INT32, tuple(sel_cnt.shape), sel_cnt.data_ptr())
            b.bind_input("seqlens_k", "cuda", 0, TensorProto.INT32, (1,), seqlens.data_ptr())
            b.bind_output("output", "cuda", 0, TensorProto.BFLOAT16, tuple(out_t.shape), out_t.data_ptr())
            b.bind_output("present_key", "cuda", 0, TensorProto.FLOAT16, cache_shape, pk_ptr)
            b.bind_output("present_value", "cuda", 0, TensorProto.FLOAT16, cache_shape, pv_ptr)
            return b

        b_ref = make_binding(ref_sess, ref_k.data_ptr(), ref_v.data_ptr(), ref_out)
        b_dut = make_binding(dut_sess, k_map.dev_ptr.value, v_map.dev_ptr.value, dut_out)

        def assert_outputs_match():
            # The device-KV reference and the hot-cache decode path can dispatch different attention kernels that
            # differ by ~1 BF16 ULP on some GPUs; stale hot-cache blocks would produce much larger errors.
            torch.testing.assert_close(dut_out.float(), ref_out.float(), atol=1e-2, rtol=1e-2)

        # 1. Warmup + capture on this thread, after the PyTorch-created inputs are ready. The CUDA EP runs two regular
        # warmup runs before it captures, so the third run captures the graph before the eager update below.
        torch.cuda.synchronize()
        for _ in range(3):
            ref_sess.run_with_iobinding(b_ref)
            dut_sess.run_with_iobinding(b_dut)
        torch.cuda.synchronize()
        assert_outputs_match()

        # 2. Eager step from another thread that overwrites tokens [32, 36) inside a resident block.
        eager_ro = ort.RunOptions()
        eager_ro.add_run_config_entry("gpu_graph_id", "-1")
        seqlens.fill_(32 + rows - 1)
        k.normal_()
        v.normal_()
        torch.cuda.synchronize()

        def eager_dut():
            dut_sess.run_with_iobinding(
                make_binding(dut_sess, k_map.dev_ptr.value, v_map.dev_ptr.value, dut_out), eager_ro
            )

        rejected = False
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            try:
                pool.submit(eager_dut).result()
            except Exception as e:
                self.assertIn("captured on another stream", str(e))
                rejected = True
        torch.cuda.synchronize()
        if not rejected:
            ref_sess.run_with_iobinding(make_binding(ref_sess, ref_k.data_ptr(), ref_v.data_ptr(), ref_out), eager_ro)
            torch.cuda.synchronize()
            assert_outputs_match()

        # 3. Replay on this thread; the selection still covers the overwritten block. The graph sessions run on their
        # own streams and run_with_iobinding does not wait for these PyTorch updates, so finish them first.
        seqlens.fill_(136 + rows - 1)
        q.normal_()
        k.normal_()
        v.normal_()
        torch.cuda.synchronize()
        ref_sess.run_with_iobinding(b_ref)
        dut_sess.run_with_iobinding(b_dut)
        torch.cuda.synchronize()
        assert_outputs_match()

        k_map.close()
        v_map.close()

    def test_prefill_stage_budget_fallback_to_host_backed(self):
        # When ORT_DSA_PREFILL_STAGE_MAX_BYTES caps VRAM staging below the full cache size, prefill must fall back
        # cleanly to host-backed KV reads and still leave hot-cache decode bit-exact on subsequent steps.
        prev_cap = os.environ.get("ORT_DSA_PREFILL_STAGE_MAX_BYTES")
        os.environ["ORT_DSA_PREFILL_STAGE_MAX_BYTES"] = "1"
        try:
            self._run_parity_scenario(cache_mode="fp16", decode_tc=True, enable_cuda_graph=False)
        finally:
            if prev_cap is None:
                os.environ.pop("ORT_DSA_PREFILL_STAGE_MAX_BYTES", None)
            else:
                os.environ["ORT_DSA_PREFILL_STAGE_MAX_BYTES"] = prev_cap


if __name__ == "__main__":
    unittest.main()
