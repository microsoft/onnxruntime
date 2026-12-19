# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import math
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy
import torch
from onnx import TensorProto, helper

from onnxruntime import (
    InferenceSession,
    SessionOptions,
    get_available_providers,
    get_ep_devices,
    register_execution_provider_library,
)

_cuda_plugin_path = os.environ.get("ORT_CUDA_PLUGIN_PATH")
if _cuda_plugin_path and os.path.isfile(_cuda_plugin_path):
    try:
        register_execution_provider_library("CUDAExecutionProvider", _cuda_plugin_path)
    except Exception as exc:
        if "already registered" not in str(exc):
            raise


class _KvSide(NamedTuple):
    """One side of a KV cache format, as an exporter writes it on PagedAttention for head_size 128."""

    spec: str  # k_cache_format / v_cache_format
    cache_type: int
    cache_width: int
    side_type: int | None  # element type of the "<cache>_side" plane, None without one
    side_width: int
    dtype: str  # k_cache_dtype / v_cache_dtype
    quant: str  # k_quant_type / v_quant_type
    group_size: int = 0  # k_quant_group_size / v_quant_group_size for PER_GROUP


_NATIVE_BF16 = _KvSide("native;elem=bf16", TensorProto.BFLOAT16, 128, None, 0, "bfloat16", "NONE")
_NATIVE_FP16 = _KvSide("native;elem=fp16", TensorProto.FLOAT16, 128, None, 0, "float16", "NONE")
_INT8_G64 = _KvSide(
    "linear;elem=int8;bits=8;scale=g64;st=f16", TensorProto.INT8, 128, TensorProto.FLOAT16, 2, "int8", "PER_GROUP", 64
)
_INT8_G64_ROTATED = _INT8_G64._replace(spec=_INT8_G64.spec + ";rot=hd")
_FP8_TOKEN_HEAD = _KvSide(
    "linear;elem=fp8e4m3;bits=8;scale=token_head;st=f16",
    TensorProto.FLOAT8E4M3FN,
    128,
    TensorProto.FLOAT16,
    1,
    "float8e4m3fn",
    "PER_TOKEN_HEAD",
)
_FP8_TOKEN_HEAD_ROTATED = _FP8_TOKEN_HEAD._replace(spec=_FP8_TOKEN_HEAD.spec + ";rot=hd")
_INT8_TOKEN_HEAD = _KvSide(
    "linear;elem=int8;bits=8;scale=token_head;st=f32",
    TensorProto.INT8,
    128,
    TensorProto.FLOAT,
    1,
    "int8",
    "PER_TOKEN_HEAD",
)
_NVFP4_G16 = _KvSide(
    "linear;elem=fp4e2m1;bits=4;scale=g16;st=fp8e4m3;rot=hd",
    TensorProto.UINT8,
    64,
    TensorProto.UINT8,
    8,
    "float4e2m1",
    "PER_GROUP",
    16,
)
# The (K, V) sides of the named format pairs in onnxruntime/core/framework/kv_cache_format.h.
_KV_FORMATS = {
    "k=bf16|v=fp16": (_NATIVE_BF16, _NATIVE_FP16),
    "int8_g64": (_INT8_G64_ROTATED, _INT8_G64),
    "fp8_token_head": (_FP8_TOKEN_HEAD_ROTATED, _FP8_TOKEN_HEAD),
    "int8": (_INT8_TOKEN_HEAD, _INT8_TOKEN_HEAD),
    "nvfp4_g16": (_NVFP4_G16, _NVFP4_G16),
    "k8v4": (_FP8_TOKEN_HEAD_ROTATED, _NVFP4_G16),
}


def _has_sm80_cuda() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        return False
    ep_names = {d.ep_name for d in get_ep_devices()} | set(get_available_providers())
    return "CUDAExecutionProvider" in ep_names


@unittest.skipIf(
    not _has_sm80_cuda(),
    reason="Relative-bias FP16-KV PagedAttention requires SM80+ CUDA.",
)
class TestPagedAttentionRelBiasFp16Kv(unittest.TestCase):
    """Covers BFloat16 activations with Float16 KV cache on the relative-position PagedAttention CUDA path."""

    @staticmethod
    def _create_session(model_bytes: bytes, kv_format: str = "") -> InferenceSession:
        options = SessionOptions()
        ep_devices = [d for d in get_ep_devices() if d.ep_name == "CUDAExecutionProvider"]
        try:
            if ep_devices:
                options.add_provider_for_devices(ep_devices, {})
                return InferenceSession(model_bytes, sess_options=options)
            return InferenceSession(model_bytes, sess_options=options, providers=["CUDAExecutionProvider"])
        except Exception as exc:
            # FP8 and packed 4-bit KV caches are optional CUDA build features without registered kernels.
            optional_types = (TensorProto.FLOAT8E4M3FN, TensorProto.UINT8)
            if (
                kv_format
                and any(side.cache_type in optional_types for side in _KV_FORMATS[kv_format])
                and "Could not find an implementation" in str(exc)
            ):
                raise unittest.SkipTest(f"KV cache format '{kv_format}' is not enabled in this build") from exc
            raise

    @staticmethod
    def _build_rel_model(
        kv_type: int,
        local_window: int,
        log_alpha: float = 0.0,
        clip_kv: bool = True,
        log_floor: float = 8192.0,
        block_size: int = 256,
        kv_format: str = "",
    ) -> bytes:
        k_side, v_side = _KV_FORMATS[kv_format] if kv_format else (None, None)

        def cache_info(name, side):
            return helper.make_tensor_value_info(
                name, side.cache_type if side else kv_type, ["B", block_size, 8, side.cache_width if side else 128]
            )

        inputs = [
            helper.make_tensor_value_info("q", TensorProto.BFLOAT16, ["T", 3072]),
            helper.make_tensor_value_info("kv", TensorProto.BFLOAT16, ["T", 2048]),
            cache_info("kc", k_side),
            cache_info("vc", v_side),
            helper.make_tensor_value_info("cu", TensorProto.INT32, ["bs1"]),
            helper.make_tensor_value_info("past", TensorProto.INT32, ["bs"]),
            helper.make_tensor_value_info("bt", TensorProto.INT32, ["bs", "mb"]),
            helper.make_tensor_value_info("sink", TensorProto.BFLOAT16, ["T", 24]),
            helper.make_tensor_value_info("meta", TensorProto.INT32, [3]),
            helper.make_tensor_value_info("r", TensorProto.BFLOAT16, ["T", 384]),
            helper.make_tensor_value_info("rb", TensorProto.FLOAT, [16, 1024]),
            helper.make_tensor_value_info("gate", TensorProto.BFLOAT16, ["T", 3072]),
            helper.make_tensor_value_info("qcs", TensorProto.FLOAT, [24, 128]),
            helper.make_tensor_value_info("rcs", TensorProto.FLOAT, [24, 16]),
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
            "sink",
            "",
            "",
            "",
            "",
            "meta",
            "r",
            "rb",
            "gate",
            "qcs",
            "rcs",
        ]
        if log_alpha > 0.0:
            inputs.append(helper.make_tensor_value_info("pos", TensorProto.INT64, ["T"]))
            node_in.append("pos")
        outputs = [
            helper.make_tensor_value_info("out", TensorProto.BFLOAT16, ["T", 3072]),
            cache_info("kc_out", k_side),
            cache_info("vc_out", v_side),
        ]
        node_out = ["out", "kc_out", "vc_out", "", ""]
        format_attrs = {"k_quant_type": "NONE", "v_quant_type": "NONE"}
        for prefix, cache, side, scale_input, side_output in (("k", "kc", k_side, 14, 3), ("v", "vc", v_side, 15, 4)):
            if side is None:
                continue
            format_attrs[f"{prefix}_cache_format"] = side.spec
            format_attrs[f"{prefix}_cache_dtype"] = side.dtype
            format_attrs[f"{prefix}_quant_type"] = side.quant
            if side.group_size:
                format_attrs[f"{prefix}_quant_group_size"] = side.group_size
            if side.side_width:
                side_shape = ["B", block_size, 8, side.side_width]
                inputs.append(helper.make_tensor_value_info(f"{cache}_side", side.side_type, side_shape))
                outputs.append(helper.make_tensor_value_info(f"{cache}_out_side", side.side_type, side_shape))
                node_in[scale_input] = f"{cache}_side"
                node_out[side_output] = f"{cache}_out_side"
        while node_out[-1] == "":
            node_out.pop()
        node = helper.make_node(
            "PagedAttention",
            node_in,
            node_out,
            domain="com.microsoft",
            num_heads=24,
            kv_num_heads=8,
            local_window_size=local_window,
            is_causal=1,
            do_rotary=0,
            v_rms_norm_epsilon=1e-6,
            qk_clip=22.6274 if clip_kv else 0.0,
            rel_clip=8.0,
            v_rms_norm=1 if clip_kv else 0,
            log_scale_floor=log_floor if log_alpha > 0 else 0.0,
            log_scale_alpha=log_alpha,
            **format_attrs,
        )
        graph = helper.make_graph([node], "rel_pa_fp16kv", inputs, outputs)
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        return model.SerializeToString()

    def _run_sequence(
        self,
        kv_type: int,
        torch_kv_dtype,
        local_window: int,
        log_alpha: float,
        chunks: list[int],
        clip_kv: bool = True,
        kv_magnitude: float = 0.5,
        kv_format: str = "",
        log_floor: float = 8192.0,
        block_size: int = 256,
        pos_offset: int = 0,
        return_caches: bool = False,
    ):
        sess = self._create_session(
            self._build_rel_model(kv_type, local_window, log_alpha, clip_kv, log_floor, block_size, kv_format),
            kv_format,
        )
        torch.manual_seed(42)
        total_tokens = sum(chunks)
        num_blocks = max(8, (total_tokens + block_size - 1) // block_size)
        q = torch.randn(total_tokens, 3072, device="cuda", dtype=torch.bfloat16) * 0.5
        kv = torch.randn(total_tokens, 2048, device="cuda", dtype=torch.bfloat16) * kv_magnitude
        r = torch.randn(total_tokens, 384, device="cuda", dtype=torch.bfloat16) * 0.5
        sink = torch.randn(total_tokens, 24, device="cuda", dtype=torch.bfloat16) * 0.2
        gate = torch.randn(total_tokens, 3072, device="cuda", dtype=torch.bfloat16) * 0.5
        rb = torch.randn(16, 1024, device="cuda", dtype=torch.float32) * 0.1
        qcs = torch.ones(24, 128, device="cuda", dtype=torch.float32)
        rcs = torch.ones(24, 16, device="cuda", dtype=torch.float32)
        types = {
            "tensor(bfloat16)": (TensorProto.BFLOAT16, torch.bfloat16),
            "tensor(float16)": (TensorProto.FLOAT16, torch.float16),
            "tensor(float)": (TensorProto.FLOAT, torch.float32),
            "tensor(int8)": (TensorProto.INT8, torch.int8),
            "tensor(uint8)": (TensorProto.UINT8, torch.uint8),
            "tensor(float8e4m3fn)": (TensorProto.FLOAT8E4M3FN, torch.uint8),
        }
        caches = {}
        for inp in sess.get_inputs():
            if inp.name in ("kc", "vc") or inp.name.endswith("_side"):
                elem_type, dtype = types[inp.type]
                shape = [num_blocks if isinstance(d, str) or d is None else d for d in inp.shape]
                caches[inp.name] = (elem_type, torch.zeros(shape, device="cuda", dtype=dtype))

        outs = []
        past = 0
        for qlen in chunks:
            io = sess.io_binding()
            qc = q[past : past + qlen].contiguous()
            kvc = kv[past : past + qlen].contiguous()
            rc = r[past : past + qlen].contiguous()
            sc = sink[past : past + qlen].contiguous()
            gc = gate[past : past + qlen].contiguous()
            io.bind_input("q", "cuda", 0, TensorProto.BFLOAT16, tuple(qc.shape), qc.data_ptr())
            io.bind_input("kv", "cuda", 0, TensorProto.BFLOAT16, tuple(kvc.shape), kvc.data_ptr())
            for name, (elem_type, cache) in caches.items():
                io.bind_input(name, "cuda", 0, elem_type, tuple(cache.shape), cache.data_ptr())
            io.bind_cpu_input("cu", numpy.array([0, qlen], dtype=numpy.int32))
            io.bind_cpu_input("past", numpy.array([past], dtype=numpy.int32))
            io.bind_cpu_input("bt", numpy.arange(num_blocks, dtype=numpy.int32).reshape(1, -1))
            io.bind_input("sink", "cuda", 0, TensorProto.BFLOAT16, tuple(sc.shape), sc.data_ptr())
            io.bind_cpu_input("meta", numpy.array([qlen, past + qlen, 1], dtype=numpy.int32))
            io.bind_input("r", "cuda", 0, TensorProto.BFLOAT16, tuple(rc.shape), rc.data_ptr())
            io.bind_input("rb", "cuda", 0, TensorProto.FLOAT, tuple(rb.shape), rb.data_ptr())
            io.bind_input("gate", "cuda", 0, TensorProto.BFLOAT16, tuple(gc.shape), gc.data_ptr())
            io.bind_input("qcs", "cuda", 0, TensorProto.FLOAT, tuple(qcs.shape), qcs.data_ptr())
            io.bind_input("rcs", "cuda", 0, TensorProto.FLOAT, tuple(rcs.shape), rcs.data_ptr())
            if log_alpha > 0.0:
                io.bind_cpu_input("pos", numpy.arange(pos_offset + past, pos_offset + past + qlen, dtype=numpy.int64))
            out = torch.empty(qlen, 3072, device="cuda", dtype=torch.bfloat16)
            io.bind_output("out", "cuda", 0, TensorProto.BFLOAT16, tuple(out.shape), out.data_ptr())
            for name, (elem_type, cache) in caches.items():
                out_name = name.replace("_side", "_out_side") if name.endswith("_side") else name + "_out"
                io.bind_output(out_name, "cuda", 0, elem_type, tuple(cache.shape), cache.data_ptr())
            torch.cuda.synchronize()
            sess.run_with_iobinding(io)
            torch.cuda.synchronize()
            outs.append(out.float())
            past += qlen
        output = torch.cat(outs, dim=0)
        if return_caches:
            return output, {
                name: cache.reshape(-1, *cache.shape[2:])[:total_tokens].clone() for name, (_, cache) in caches.items()
            }
        return output

    def test_relative_runtime_presets_prefill_verify_decode(self):
        for window, alpha in [(-1, 0.1), (32, 0.0)]:
            chunks = [1200, 8, 1]
            reference = self._run_sequence(TensorProto.BFLOAT16, torch.bfloat16, window, alpha, chunks, log_floor=16.0)
            for kv_format, tolerance in [
                ("k=bf16|v=fp16", 0.01),
                ("int8_g64", 0.025),
                ("fp8_token_head", 0.06),
                ("int8", 0.025),
                ("nvfp4_g16", 0.25),
                ("k8v4", 0.2),
            ]:
                with self.subTest(kv_format=kv_format, window=window):
                    actual = self._run_sequence(
                        TensorProto.BFLOAT16, torch.bfloat16, window, alpha, chunks, kv_format=kv_format, log_floor=16.0
                    )
                    self.assertTrue(torch.isfinite(actual).all().item())
                    relative_error = float(((actual - reference).norm() / reference.norm()).item())
                    self.assertLess(relative_error, tolerance)

    def test_dynamic_kv_optimized_matches_reference(self):
        for window, alpha in [(-1, 0.1), (1024, 0.0)]:
            for chunks in ([31, 33, 8, 1], [1200, 8, 1], [16400, 8, 1]):
                for kv_format in ("k8v4", "int8_g64", "fp8_token_head", "int8", "nvfp4_g16"):
                    with self.subTest(window=window, chunks=chunks, kv_format=kv_format):
                        outputs = [
                            self._run_sequence(
                                TensorProto.BFLOAT16,
                                torch.bfloat16,
                                window,
                                alpha,
                                chunks,
                                kv_format=kv_format,
                                log_floor=16.0,
                                block_size=block_size,
                                return_caches=True,
                            )
                            for block_size in (16, 256)
                        ]
                        reference, reference_caches = outputs[0]
                        actual, actual_caches = outputs[1]
                        self.assertEqual(reference_caches.keys(), actual_caches.keys())
                        for name in reference_caches:
                            self.assertTrue(torch.equal(actual_caches[name], reference_caches[name]), name)
                        self.assertTrue(torch.isfinite(actual).all().item())
                        for chunk, (actual_chunk, reference_chunk) in enumerate(
                            zip(actual.split(chunks), reference.split(chunks), strict=True)
                        ):
                            with self.subTest(chunk=chunk):
                                relative_error = (
                                    (actual_chunk - reference_chunk).norm() / reference_chunk.norm()
                                ).item()
                                self.assertLess(relative_error, 0.01)

    def test_rel_bias_fp16_kv_matches_bf16_kv(self):
        cases = [
            ("prefill64_verify8_decode1_full", -1, 0.1, [80, 8, 1, 1], 16384),
            ("prefill32_verify8_decode1_swa", 1024, 0.0, [40, 8, 1, 1], 0),
            ("splitkv_decode_full", -1, 0.1, [600, 8, 1], 24576),
        ]
        for label, local_window, log_alpha, chunks, pos_offset in cases:
            with self.subTest(case=label):
                out_bf16 = self._run_sequence(
                    TensorProto.BFLOAT16, torch.bfloat16, local_window, log_alpha, chunks, pos_offset=pos_offset
                )
                out_fp16 = self._run_sequence(
                    TensorProto.FLOAT16, torch.float16, local_window, log_alpha, chunks, pos_offset=pos_offset
                )
                self.assertTrue(torch.isfinite(out_fp16).all().item())
                rel_l2 = float(((out_fp16 - out_bf16).norm() / out_bf16.norm()).item())
                self.assertLess(rel_l2, 5e-3)

    def test_rel_bias_log_scale_above_floor_matches_reference(self):
        """Positions above log_scale_floor=8192 apply a non-unit tau multiplier matching independent reference."""
        chunks = [32, 8, 1]
        pos_offset = 32768
        log_alpha = 0.25
        out_scaled = self._run_sequence(
            TensorProto.BFLOAT16, torch.bfloat16, -1, log_alpha, chunks, pos_offset=pos_offset
        )
        out_unscaled = self._run_sequence(TensorProto.BFLOAT16, torch.bfloat16, -1, 0.0, chunks, pos_offset=0)
        # Non-unit tau (1 + 0.25 * ln(~4) ≈ 1.346) must produce measurably different outputs from tau=1.
        self.assertGreater(float((out_scaled - out_unscaled).abs().max().item()), 1e-3)

        # Independent PyTorch reference with explicit non-unit tau above floor=8192.
        torch.manual_seed(42)
        total_tokens = sum(chunks)
        q = (torch.randn(total_tokens, 3072, device="cuda", dtype=torch.bfloat16) * 0.5).float()
        kv = (torch.randn(total_tokens, 2048, device="cuda", dtype=torch.bfloat16) * 0.5).float()
        r = (torch.randn(total_tokens, 384, device="cuda", dtype=torch.bfloat16) * 0.5).float()
        sink = (torch.randn(total_tokens, 24, device="cuda", dtype=torch.bfloat16) * 0.2).float()
        gate = (torch.randn(total_tokens, 3072, device="cuda", dtype=torch.bfloat16) * 0.5).float()
        rb = torch.randn(16, 1024, device="cuda", dtype=torch.float32) * 0.1

        q = q.view(total_tokens, 24, 128)
        k = kv[:, :1024].view(total_tokens, 8, 128)
        v = kv[:, 1024:].view(total_tokens, 8, 128)
        r = r.view(total_tokens, 24, 16)
        gate = gate.view(total_tokens, 24, 128)

        pos = torch.arange(pos_offset, pos_offset + total_tokens, device="cuda", dtype=torch.float32)
        tau = (1.0 + log_alpha * torch.log(torch.clamp((pos + 1.0) / 8192.0, min=1.0))).view(total_tokens, 1, 1)

        q_fac = torch.clamp(22.6274 / (q.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
        q_prep = ((q * q_fac).to(torch.bfloat16).float() * tau).to(torch.bfloat16).float()
        r_fac = torch.clamp(8.0 / (r.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
        r_prep = ((r * r_fac).to(torch.bfloat16).float() * tau).to(torch.bfloat16).float()
        k_fac = torch.clamp(22.6274 / (k.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
        k_prep = (k * k_fac).to(torch.bfloat16).float()
        v_rstd = torch.rsqrt((v * v).mean(dim=-1, keepdim=True) + 1e-6)
        v_prep = (v * v_rstd).to(torch.bfloat16).float()

        scale = 1.0 / math.sqrt(128.0)
        ref_rows = []
        for t in range(total_tokens):
            k_vis = k_prep[: t + 1].repeat_interleave(3, dim=1)  # [t+1, 24, 128]
            v_vis = v_prep[: t + 1].repeat_interleave(3, dim=1)
            dists = torch.arange(t, -1, -1, device="cuda", dtype=torch.long)
            rb_vis = rb[:, dists].transpose(0, 1)  # [t+1, 16]
            scores = torch.einsum("hd,khd->hk", q_prep[t] * scale, k_vis) + torch.einsum("hr,kr->hk", r_prep[t], rb_vis)
            lse = torch.logsumexp(scores, dim=-1, keepdim=True)  # [24, 1]
            probs = torch.softmax(scores, dim=-1)
            attn = torch.einsum("hk,khd->hd", probs, v_vis)
            sink_sig = torch.sigmoid(lse - sink[t].unsqueeze(-1))
            out_t = (attn * sink_sig * torch.sigmoid(gate[t])).to(torch.bfloat16).float()
            ref_rows.append(out_t.reshape(3072))
        ref = torch.stack(ref_rows, dim=0)
        rel_err = float(((out_scaled - ref).norm() / ref.norm()).item())
        self.assertLess(rel_err, 5e-3)

    def test_rel_bias_fp16_kv_saturates_out_of_range_kv(self):
        # Without qk_clip / v_rms_norm, BF16 K/V beyond the FP16 range must saturate instead of writing inf.
        for label, chunks in [("prefill_decode", [40, 1]), ("verify", [40, 8])]:
            with self.subTest(case=label):
                out = self._run_sequence(
                    TensorProto.FLOAT16, torch.float16, -1, 0.0, chunks, clip_kv=False, kv_magnitude=1.0e5
                )
                self.assertTrue(torch.isfinite(out).all().item())

    def test_rel_bias_cp_async_block256_matches_sync_block16_exact(self):
        """Verify cp.async double-buffered KV staging (block_size=256) matches synchronous block_size=16 bit-for-bit."""
        for kv_type, td in ((TensorProto.FLOAT16, torch.float16), (TensorProto.BFLOAT16, torch.bfloat16)):
            for chunks in ([96, 8, 1], [600, 8, 1], [16400, 8, 1]):
                with self.subTest(kv_type=kv_type, chunks=chunks):
                    out_async = self._run_sequence(kv_type, td, -1, 0.1, chunks, block_size=256)
                    out_sync = self._run_sequence(kv_type, td, -1, 0.1, chunks, block_size=16)
                    self.assertTrue(torch.equal(out_async, out_sync))

    def test_reject_bf16_activation_fp16_kv_without_rel_query(self):
        inputs = [
            helper.make_tensor_value_info("q", TensorProto.BFLOAT16, [1, 3072]),
            helper.make_tensor_value_info("k", TensorProto.BFLOAT16, [1, 1024]),
            helper.make_tensor_value_info("v", TensorProto.BFLOAT16, [1, 1024]),
            helper.make_tensor_value_info("kc", TensorProto.FLOAT16, [2, 256, 8, 128]),
            helper.make_tensor_value_info("vc", TensorProto.FLOAT16, [2, 256, 8, 128]),
            helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
            helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("bt", TensorProto.INT32, [1, 2]),
        ]
        outputs = [
            helper.make_tensor_value_info("out", TensorProto.BFLOAT16, [1, 3072]),
            helper.make_tensor_value_info("kc_out", TensorProto.FLOAT16, [2, 256, 8, 128]),
            helper.make_tensor_value_info("vc_out", TensorProto.FLOAT16, [2, 256, 8, 128]),
        ]
        node = helper.make_node(
            "PagedAttention",
            ["q", "k", "v", "kc", "vc", "cu", "past", "bt"],
            ["out", "kc_out", "vc_out"],
            domain="com.microsoft",
            num_heads=24,
            kv_num_heads=8,
            is_causal=1,
            do_rotary=0,
        )
        model = helper.make_model(
            helper.make_graph([node], "nonrel_bf16_fp16kv", inputs, outputs),
            opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        )
        sess = self._create_session(model.SerializeToString())
        q = torch.zeros(1, 3072, device="cuda", dtype=torch.bfloat16)
        k = torch.zeros(1, 1024, device="cuda", dtype=torch.bfloat16)
        v = torch.zeros(1, 1024, device="cuda", dtype=torch.bfloat16)
        kc = torch.zeros(2, 256, 8, 128, device="cuda", dtype=torch.float16)
        vc = torch.zeros(2, 256, 8, 128, device="cuda", dtype=torch.float16)
        out = torch.empty(1, 3072, device="cuda", dtype=torch.bfloat16)
        io = sess.io_binding()
        io.bind_input("q", "cuda", 0, TensorProto.BFLOAT16, tuple(q.shape), q.data_ptr())
        io.bind_input("k", "cuda", 0, TensorProto.BFLOAT16, tuple(k.shape), k.data_ptr())
        io.bind_input("v", "cuda", 0, TensorProto.BFLOAT16, tuple(v.shape), v.data_ptr())
        io.bind_input("kc", "cuda", 0, TensorProto.FLOAT16, tuple(kc.shape), kc.data_ptr())
        io.bind_input("vc", "cuda", 0, TensorProto.FLOAT16, tuple(vc.shape), vc.data_ptr())
        io.bind_cpu_input("cu", numpy.array([0, 1], dtype=numpy.int32))
        io.bind_cpu_input("past", numpy.array([0], dtype=numpy.int32))
        io.bind_cpu_input("bt", numpy.array([[0, 1]], dtype=numpy.int32))
        io.bind_output("out", "cuda", 0, TensorProto.BFLOAT16, tuple(out.shape), out.data_ptr())
        io.bind_output("kc_out", "cuda", 0, TensorProto.FLOAT16, tuple(kc.shape), kc.data_ptr())
        io.bind_output("vc_out", "cuda", 0, TensorProto.FLOAT16, tuple(vc.shape), vc.data_ptr())
        torch.cuda.synchronize()
        with self.assertRaisesRegex(Exception, "requires rel_query"):
            sess.run_with_iobinding(io)

    def test_gated_low_rank_update_concurrent_decode(self):
        """Concurrent M=1, D=2304, rank=64 runs must not share a CTA completion counter across invocations."""
        hidden = 2304
        rank = 64
        eps = 1e-6
        inputs = [
            helper.make_tensor_value_info("cur", TensorProto.BFLOAT16, [1, hidden]),
            helper.make_tensor_value_info("msg", TensorProto.BFLOAT16, [1, hidden]),
            helper.make_tensor_value_info("w_down", TensorProto.BFLOAT16, [2 * hidden, rank]),
            helper.make_tensor_value_info("w_gf", TensorProto.BFLOAT16, [rank, 2 * hidden]),
            helper.make_tensor_value_info("out_norm", TensorProto.FLOAT, [hidden]),
        ]
        outputs = [helper.make_tensor_value_info("out", TensorProto.BFLOAT16, [1, hidden])]
        node = helper.make_node(
            "GatedLowRankUpdate",
            ["cur", "msg", "w_down", "w_gf", "out_norm"],
            ["out"],
            domain="com.microsoft",
            epsilon=eps,
            output_norm_epsilon=eps,
        )
        model = helper.make_model(
            helper.make_graph([node], "inkling_loop_concurrent", inputs, outputs),
            opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        )
        sess = self._create_session(model.SerializeToString())

        torch.manual_seed(7)
        w_down = (torch.randn(2 * hidden, rank, device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
        w_gf = (torch.randn(rank, 2 * hidden, device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
        out_norm = (torch.ones(hidden, device="cuda", dtype=torch.float32) * 1.1).contiguous()

        num_workers = 6
        curs = [
            (torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16) * (0.5 + 0.2 * i)).contiguous()
            for i in range(num_workers)
        ]
        msgs = [
            (torch.randn(1, hidden, device="cuda", dtype=torch.bfloat16) * (0.4 + 0.15 * i)).contiguous()
            for i in range(num_workers)
        ]
        torch.cuda.synchronize()

        def run_once(idx: int) -> torch.Tensor:
            out = torch.empty(1, hidden, device="cuda", dtype=torch.bfloat16)
            io = sess.io_binding()
            io.bind_input("cur", "cuda", 0, TensorProto.BFLOAT16, (1, hidden), curs[idx].data_ptr())
            io.bind_input("msg", "cuda", 0, TensorProto.BFLOAT16, (1, hidden), msgs[idx].data_ptr())
            io.bind_input("w_down", "cuda", 0, TensorProto.BFLOAT16, (2 * hidden, rank), w_down.data_ptr())
            io.bind_input("w_gf", "cuda", 0, TensorProto.BFLOAT16, (rank, 2 * hidden), w_gf.data_ptr())
            io.bind_input("out_norm", "cuda", 0, TensorProto.FLOAT, (hidden,), out_norm.data_ptr())
            io.bind_output("out", "cuda", 0, TensorProto.BFLOAT16, (1, hidden), out.data_ptr())
            sess.run_with_iobinding(io)
            return out

        refs = []
        for i in range(num_workers):
            r = run_once(i)
            torch.cuda.synchronize()
            refs.append(r.clone())

        def worker(idx: int):
            for _ in range(16):
                got = run_once(idx)
                torch.cuda.synchronize()
                if not torch.equal(got, refs[idx]):
                    raise AssertionError(f"Concurrent GatedLowRankUpdate mismatch on worker {idx}")

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futs = [pool.submit(worker, i) for i in range(num_workers)]
            for f in futs:
                f.result()

    def test_grouped_tc_int8_decode_masks_unmapped_page(self):
        """Grouped BF16-query/INT8-cache decode must mask unmapped pages (-1) out of softmax."""
        num_heads, kv_heads, head_dim, block_size = 24, 8, 128, 32
        inputs = [
            helper.make_tensor_value_info("q", TensorProto.BFLOAT16, [1, num_heads * head_dim]),
            helper.make_tensor_value_info("k", TensorProto.BFLOAT16, [1, kv_heads * head_dim]),
            helper.make_tensor_value_info("v", TensorProto.BFLOAT16, [1, kv_heads * head_dim]),
            helper.make_tensor_value_info("kc", TensorProto.INT8, [1, block_size, kv_heads, head_dim]),
            helper.make_tensor_value_info("vc", TensorProto.INT8, [1, block_size, kv_heads, head_dim]),
            helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
            helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("bt", TensorProto.INT32, [1, 2]),
            helper.make_tensor_value_info("ks", TensorProto.FLOAT, [kv_heads * head_dim]),
            helper.make_tensor_value_info("vs", TensorProto.FLOAT, [kv_heads * head_dim]),
        ]
        outputs = [
            helper.make_tensor_value_info("out", TensorProto.BFLOAT16, [1, num_heads * head_dim]),
            helper.make_tensor_value_info("kc_out", TensorProto.INT8, [1, block_size, kv_heads, head_dim]),
            helper.make_tensor_value_info("vc_out", TensorProto.INT8, [1, block_size, kv_heads, head_dim]),
        ]
        node = helper.make_node(
            "PagedAttention",
            ["q", "k", "v", "kc", "vc", "cu", "past", "bt", "", "", "", "", "", "", "ks", "vs"],
            ["out", "kc_out", "vc_out"],
            domain="com.microsoft",
            num_heads=num_heads,
            kv_num_heads=kv_heads,
            is_causal=1,
            do_rotary=0,
            k_quant_type="PER_CHANNEL",
            v_quant_type="PER_CHANNEL",
        )
        model = helper.make_model(
            helper.make_graph([node], "grouped_int8_unmapped", inputs, outputs),
            opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        )
        sess = self._create_session(model.SerializeToString())

        q = torch.zeros(1, num_heads * head_dim, device="cuda", dtype=torch.bfloat16)
        k = torch.zeros(1, kv_heads * head_dim, device="cuda", dtype=torch.bfloat16)
        v = torch.ones(1, kv_heads * head_dim, device="cuda", dtype=torch.bfloat16)
        kc = torch.zeros(1, block_size, kv_heads, head_dim, device="cuda", dtype=torch.int8)
        vc = torch.ones(1, block_size, kv_heads, head_dim, device="cuda", dtype=torch.int8)
        ks = torch.ones(kv_heads * head_dim, device="cuda", dtype=torch.float32)
        vs = torch.ones(kv_heads * head_dim, device="cuda", dtype=torch.float32)
        cu = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        past = torch.tensor([63], device="cuda", dtype=torch.int32)
        bt = torch.tensor([[-1, 0]], device="cuda", dtype=torch.int32)
        out = torch.empty_like(q)

        io = sess.io_binding()
        io.bind_input("q", "cuda", 0, TensorProto.BFLOAT16, tuple(q.shape), q.data_ptr())
        io.bind_input("k", "cuda", 0, TensorProto.BFLOAT16, tuple(k.shape), k.data_ptr())
        io.bind_input("v", "cuda", 0, TensorProto.BFLOAT16, tuple(v.shape), v.data_ptr())
        io.bind_input("kc", "cuda", 0, TensorProto.INT8, tuple(kc.shape), kc.data_ptr())
        io.bind_input("vc", "cuda", 0, TensorProto.INT8, tuple(vc.shape), vc.data_ptr())
        io.bind_input("cu", "cuda", 0, TensorProto.INT32, tuple(cu.shape), cu.data_ptr())
        io.bind_input("past", "cuda", 0, TensorProto.INT32, tuple(past.shape), past.data_ptr())
        io.bind_input("bt", "cuda", 0, TensorProto.INT32, tuple(bt.shape), bt.data_ptr())
        io.bind_input("ks", "cuda", 0, TensorProto.FLOAT, tuple(ks.shape), ks.data_ptr())
        io.bind_input("vs", "cuda", 0, TensorProto.FLOAT, tuple(vs.shape), vs.data_ptr())
        io.bind_output("out", "cuda", 0, TensorProto.BFLOAT16, tuple(out.shape), out.data_ptr())
        io.bind_output("kc_out", "cuda", 0, TensorProto.INT8, tuple(kc.shape), kc.data_ptr())
        io.bind_output("vc_out", "cuda", 0, TensorProto.INT8, tuple(vc.shape), vc.data_ptr())
        torch.cuda.synchronize()
        sess.run_with_iobinding(io)
        torch.cuda.synchronize()
        # Unmapped page -1 must be masked out so all softmax mass lands on page 0 (V == 1.0, not 0.5).
        torch.testing.assert_close(out.float(), torch.ones_like(out, dtype=torch.float32), atol=1e-2, rtol=1e-2)

    def test_rel_bias_int8_prologue_tiny_and_zero_scales(self):
        """Relative INT8 prologue must clamp tiny scales to +/-127 and write 0 for zero scales without int32 overflow."""
        block_size = 16
        inputs = [
            helper.make_tensor_value_info("q", TensorProto.BFLOAT16, [1, 3072]),
            helper.make_tensor_value_info("k", TensorProto.BFLOAT16, [1, 1024]),
            helper.make_tensor_value_info("v", TensorProto.BFLOAT16, [1, 1024]),
            helper.make_tensor_value_info("kc", TensorProto.INT8, [1, block_size, 8, 128]),
            helper.make_tensor_value_info("vc", TensorProto.INT8, [1, block_size, 8, 128]),
            helper.make_tensor_value_info("cu", TensorProto.INT32, [2]),
            helper.make_tensor_value_info("past", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("bt", TensorProto.INT32, [1, 1]),
            helper.make_tensor_value_info("ks", TensorProto.FLOAT, [1024]),
            helper.make_tensor_value_info("vs", TensorProto.FLOAT, [1024]),
            helper.make_tensor_value_info("r", TensorProto.BFLOAT16, [1, 384]),
            helper.make_tensor_value_info("rb", TensorProto.FLOAT, [16, 1024]),
        ]
        outputs = [
            helper.make_tensor_value_info("out", TensorProto.BFLOAT16, [1, 3072]),
            helper.make_tensor_value_info("kc_out", TensorProto.INT8, [1, block_size, 8, 128]),
            helper.make_tensor_value_info("vc_out", TensorProto.INT8, [1, block_size, 8, 128]),
        ]
        node = helper.make_node(
            "PagedAttention",
            ["q", "k", "v", "kc", "vc", "cu", "past", "bt", "", "", "", "", "", "", "ks", "vs", "", "r", "rb"],
            ["out", "kc_out", "vc_out"],
            domain="com.microsoft",
            num_heads=24,
            kv_num_heads=8,
            is_causal=1,
            do_rotary=0,
            k_quant_type="PER_CHANNEL",
            v_quant_type="PER_CHANNEL",
            qk_clip=0.0,
            v_rms_norm=0,
        )
        model = helper.make_model(
            helper.make_graph([node], "rel_int8_tiny_scale", inputs, outputs),
            opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        )
        sess = self._create_session(model.SerializeToString())

        q = torch.zeros(1, 3072, device="cuda", dtype=torch.bfloat16)
        k = torch.ones(1, 1024, device="cuda", dtype=torch.bfloat16)
        v = torch.ones(1, 1024, device="cuda", dtype=torch.bfloat16)
        kc = torch.zeros(1, block_size, 8, 128, device="cuda", dtype=torch.int8)
        vc = torch.full((1, block_size, 8, 128), 7, device="cuda", dtype=torch.int8)
        ks = torch.full((1024,), 1e-12, device="cuda", dtype=torch.float32)
        vs = torch.zeros(1024, device="cuda", dtype=torch.float32)
        cu = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        past = torch.tensor([0], device="cuda", dtype=torch.int32)
        bt = torch.tensor([[0]], device="cuda", dtype=torch.int32)
        r = torch.zeros(1, 384, device="cuda", dtype=torch.bfloat16)
        rb = torch.zeros(16, 1024, device="cuda", dtype=torch.float32)
        out = torch.empty_like(q)

        io = sess.io_binding()
        for name, t, dt in (
            ("q", q, TensorProto.BFLOAT16),
            ("k", k, TensorProto.BFLOAT16),
            ("v", v, TensorProto.BFLOAT16),
            ("kc", kc, TensorProto.INT8),
            ("vc", vc, TensorProto.INT8),
            ("cu", cu, TensorProto.INT32),
            ("past", past, TensorProto.INT32),
            ("bt", bt, TensorProto.INT32),
            ("ks", ks, TensorProto.FLOAT),
            ("vs", vs, TensorProto.FLOAT),
            ("r", r, TensorProto.BFLOAT16),
            ("rb", rb, TensorProto.FLOAT),
        ):
            io.bind_input(name, "cuda", 0, dt, tuple(t.shape), t.data_ptr())
        io.bind_output("out", "cuda", 0, TensorProto.BFLOAT16, tuple(out.shape), out.data_ptr())
        io.bind_output("kc_out", "cuda", 0, TensorProto.INT8, tuple(kc.shape), kc.data_ptr())
        io.bind_output("vc_out", "cuda", 0, TensorProto.INT8, tuple(vc.shape), vc.data_ptr())
        torch.cuda.synchronize()
        sess.run_with_iobinding(io)
        torch.cuda.synchronize()
        self.assertTrue((kc[0, 0] == 127).all().item())
        self.assertTrue((vc[0, 0] == 0).all().item())
        self.assertTrue(torch.isfinite(out).all().item())

    def test_attention_residual_parity_and_optional_outputs(self):
        """Numerical parity for AttentionResidual (learned/static, D=2304 & generic D=128, norm on/off, omitted out1)."""
        torch.manual_seed(34371)
        eps = 1e-6
        for hidden in (2304, 128):
            for static_w in (0, 1):
                for use_norm in (False, True):
                    for omit_out1 in (False, True):
                        with self.subTest(hidden=hidden, static_w=static_w, use_norm=use_norm, omit_out1=omit_out1):
                            t_len, num_q, num_srcs = 3, 2, 3
                            q_cols = num_srcs if static_w else hidden
                            q_t = torch.randn(num_q, q_cols, device="cuda", dtype=torch.float32) * 0.5
                            if static_w:
                                q_t = torch.softmax(q_t, dim=-1)
                            srcs = [
                                torch.randn(t_len, hidden, device="cuda", dtype=torch.bfloat16) * 0.5
                                for _ in range(num_srcs)
                            ]
                            nw = (
                                torch.randn(num_q, hidden, device="cuda", dtype=torch.float32) * 0.5 + 1.0
                                if use_norm
                                else None
                            )

                            inputs = [
                                helper.make_tensor_value_info("query", TensorProto.FLOAT, [num_q, q_cols]),
                                *(
                                    [helper.make_tensor_value_info("norm_w", TensorProto.FLOAT, [num_q, hidden])]
                                    if use_norm
                                    else []
                                ),
                                *[
                                    helper.make_tensor_value_info(f"s{i}", TensorProto.BFLOAT16, [t_len, hidden])
                                    for i in range(num_srcs)
                                ],
                            ]
                            node_ins = ["query", "norm_w" if use_norm else "", *[f"s{i}" for i in range(num_srcs)]]
                            node_outs = ["out0"] if omit_out1 else ["out0", "out1"]
                            outputs = [
                                helper.make_tensor_value_info(n, TensorProto.BFLOAT16, [t_len, hidden])
                                for n in node_outs
                            ]
                            node = helper.make_node(
                                "AttentionResidual",
                                node_ins,
                                node_outs,
                                domain="com.microsoft",
                                epsilon=eps,
                                output_norm_epsilon=eps,
                                static_weights=static_w,
                            )
                            model = helper.make_model(
                                helper.make_graph([node], "attn_res", inputs, outputs),
                                opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
                            )
                            sess = self._create_session(model.SerializeToString())
                            out_ts = [
                                torch.empty(t_len, hidden, device="cuda", dtype=torch.bfloat16) for _ in node_outs
                            ]
                            io = sess.io_binding()
                            io.bind_input("query", "cuda", 0, TensorProto.FLOAT, tuple(q_t.shape), q_t.data_ptr())
                            if use_norm:
                                io.bind_input("norm_w", "cuda", 0, TensorProto.FLOAT, tuple(nw.shape), nw.data_ptr())
                            for i, s in enumerate(srcs):
                                io.bind_input(f"s{i}", "cuda", 0, TensorProto.BFLOAT16, tuple(s.shape), s.data_ptr())
                            for n, ot in zip(node_outs, out_ts, strict=True):
                                io.bind_output(n, "cuda", 0, TensorProto.BFLOAT16, tuple(ot.shape), ot.data_ptr())
                            torch.cuda.synchronize()
                            sess.run_with_iobinding(io)
                            torch.cuda.synchronize()

                            # Independent PyTorch reference
                            src_f = [s.float() for s in srcs]
                            for qi, ot in enumerate(out_ts):
                                if static_w:
                                    w = q_t[qi].view(1, num_srcs)
                                    values = src_f
                                else:
                                    # Dynamic mode attends over and mixes the RMS-normalized sources.
                                    values = [
                                        sf * torch.rsqrt((sf * sf).mean(dim=-1, keepdim=True) + eps) for sf in src_f
                                    ]
                                    logits = [(v @ q_t[qi]) / math.sqrt(float(hidden)) for v in values]
                                    w = torch.softmax(torch.stack(logits, dim=-1), dim=-1)
                                mixed = sum(w[:, i : i + 1] * values[i] for i in range(num_srcs))
                                if use_norm:
                                    rstd_o = torch.rsqrt((mixed * mixed).mean(dim=-1, keepdim=True) + eps)
                                    mixed = mixed * rstd_o * nw[qi].unsqueeze(0)
                                torch.testing.assert_close(
                                    ot.float(), mixed.to(torch.bfloat16).float(), atol=2e-2, rtol=2e-2
                                )

    def test_packed_attention_projection_decode_and_prefill_parity(self):
        """Numerical parity for PackedAttentionProjection at M=8 (decode) vs M=9 (prefill), shared vs distinct Q/K/V, conv taps."""
        torch.manual_seed(34372)
        k, n_q, n_kv, n_r, n_gate, n_sink = 128, 64, 32, 32, 64, 16
        # BF16 packed type (30): 2 bytes per element.
        bf16_type = 30

        def pack_bf16(t):
            return t.to(torch.bfloat16).contiguous().view(torch.uint8)

        wq = torch.randn(n_q, k, device="cuda", dtype=torch.bfloat16) * 0.2
        wk = torch.randn(n_kv, k, device="cuda", dtype=torch.bfloat16) * 0.2
        wv = torch.randn(n_kv, k, device="cuda", dtype=torch.bfloat16) * 0.2
        wr = torch.randn(n_r, k, device="cuda", dtype=torch.bfloat16) * 0.2
        wgate = torch.randn(n_gate, k, device="cuda", dtype=torch.bfloat16) * 0.2
        wsink = torch.randn(n_sink, k, device="cuda", dtype=torch.bfloat16) * 0.2
        kc_p = torch.randn(32, k, device="cuda", dtype=torch.bfloat16) * 0.2
        vc_p = torch.randn(32, k, device="cuda", dtype=torch.bfloat16) * 0.2

        for with_conv in (False, True):
            for shared_qkv in (True, False):
                for m in (8, 9):
                    with self.subTest(with_conv=with_conv, shared_qkv=shared_qkv, m=m):
                        in_q = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
                        in_k = in_q if shared_qkv else torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
                        in_v = in_q if shared_qkv else torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5

                        inputs = [
                            helper.make_tensor_value_info("in_q", TensorProto.BFLOAT16, [m, k]),
                            helper.make_tensor_value_info("in_k", TensorProto.BFLOAT16, [m, k]),
                            helper.make_tensor_value_info("in_v", TensorProto.BFLOAT16, [m, k]),
                            helper.make_tensor_value_info("wq", TensorProto.UINT8, [n_q, 2 * k]),
                            helper.make_tensor_value_info("wk", TensorProto.UINT8, [n_kv, 2 * k]),
                            helper.make_tensor_value_info("wv", TensorProto.UINT8, [n_kv, 2 * k]),
                            helper.make_tensor_value_info("wr", TensorProto.UINT8, [n_r, 2 * k]),
                            helper.make_tensor_value_info("wgate", TensorProto.UINT8, [n_gate, 2 * k]),
                            helper.make_tensor_value_info("wsink", TensorProto.UINT8, [n_sink, 2 * k]),
                        ]
                        node_ins = ["in_q", "in_k", "in_v", "wq", "wk", "wv", "wr", "wgate", "wsink"]
                        outputs = [
                            helper.make_tensor_value_info("q_raw", TensorProto.BFLOAT16, [m, n_q]),
                            helper.make_tensor_value_info("kv_cat", TensorProto.BFLOAT16, [m, 2 * n_kv]),
                            helper.make_tensor_value_info("r_raw", TensorProto.BFLOAT16, [m, n_r]),
                            helper.make_tensor_value_info("gate_raw", TensorProto.BFLOAT16, [m, n_gate]),
                            helper.make_tensor_value_info("sink_raw", TensorProto.BFLOAT16, [m, n_sink]),
                        ]
                        node_outs = ["q_raw", "kv_cat", "r_raw", "gate_raw", "sink_raw"]
                        if with_conv:
                            inputs.extend(
                                [
                                    helper.make_tensor_value_info("kc_p", TensorProto.BFLOAT16, [32, k]),
                                    helper.make_tensor_value_info("vc_p", TensorProto.BFLOAT16, [32, k]),
                                ]
                            )
                            node_ins.extend(["kc_p", "vc_p"])
                            outputs.append(helper.make_tensor_value_info("kvd_3d", TensorProto.BFLOAT16, [m, 16, 4]))
                            node_outs.append("kvd_3d")

                        node = helper.make_node(
                            "PackedAttentionProjection",
                            node_ins,
                            node_outs,
                            domain="com.microsoft",
                            K=k,
                            N_q=n_q,
                            N_kv=n_kv,
                            N_r=n_r,
                            N_gate=n_gate,
                            N_sink=n_sink,
                            wq_packed_type=bf16_type,
                            wk_packed_type=bf16_type,
                            wv_packed_type=bf16_type,
                            wr_packed_type=bf16_type,
                            wgate_packed_type=bf16_type,
                            wsink_packed_type=bf16_type,
                        )
                        model = helper.make_model(
                            helper.make_graph([node], "attn_proj", inputs, outputs),
                            opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
                        )
                        sess = self._create_session(model.SerializeToString())

                        q_out = torch.empty(m, n_q, device="cuda", dtype=torch.bfloat16)
                        kv_out = torch.empty(m, 2 * n_kv, device="cuda", dtype=torch.bfloat16)
                        r_out = torch.empty(m, n_r, device="cuda", dtype=torch.bfloat16)
                        g_out = torch.empty(m, n_gate, device="cuda", dtype=torch.bfloat16)
                        s_out = torch.empty(m, n_sink, device="cuda", dtype=torch.bfloat16)
                        kvd_out = torch.empty(m, 16, 4, device="cuda", dtype=torch.bfloat16) if with_conv else None

                        io = sess.io_binding()
                        for name, t, dt in (
                            ("in_q", in_q, TensorProto.BFLOAT16),
                            ("in_k", in_k, TensorProto.BFLOAT16),
                            ("in_v", in_v, TensorProto.BFLOAT16),
                            ("wq", pack_bf16(wq), TensorProto.UINT8),
                            ("wk", pack_bf16(wk), TensorProto.UINT8),
                            ("wv", pack_bf16(wv), TensorProto.UINT8),
                            ("wr", pack_bf16(wr), TensorProto.UINT8),
                            ("wgate", pack_bf16(wgate), TensorProto.UINT8),
                            ("wsink", pack_bf16(wsink), TensorProto.UINT8),
                        ):
                            io.bind_input(name, "cuda", 0, dt, tuple(t.shape), t.data_ptr())
                        if with_conv:
                            io.bind_input("kc_p", "cuda", 0, TensorProto.BFLOAT16, tuple(kc_p.shape), kc_p.data_ptr())
                            io.bind_input("vc_p", "cuda", 0, TensorProto.BFLOAT16, tuple(vc_p.shape), vc_p.data_ptr())
                        for name, ot in (
                            ("q_raw", q_out),
                            ("kv_cat", kv_out),
                            ("r_raw", r_out),
                            ("gate_raw", g_out),
                            ("sink_raw", s_out),
                        ):
                            io.bind_output(name, "cuda", 0, TensorProto.BFLOAT16, tuple(ot.shape), ot.data_ptr())
                        if with_conv:
                            io.bind_output(
                                "kvd_3d", "cuda", 0, TensorProto.BFLOAT16, tuple(kvd_out.shape), kvd_out.data_ptr()
                            )
                        torch.cuda.synchronize()
                        sess.run_with_iobinding(io)
                        torch.cuda.synchronize()

                        torch.testing.assert_close(q_out.float(), (in_q.float() @ wq.float().T), atol=5e-2, rtol=3e-2)
                        ref_kv = torch.cat([in_k.float() @ wk.float().T, in_v.float() @ wv.float().T], dim=-1)
                        torch.testing.assert_close(kv_out.float(), ref_kv, atol=5e-2, rtol=3e-2)
                        torch.testing.assert_close(r_out.float(), (in_q.float() @ wr.float().T), atol=5e-2, rtol=3e-2)
                        torch.testing.assert_close(
                            g_out.float(), (in_q.float() @ wgate.float().T), atol=5e-2, rtol=3e-2
                        )
                        torch.testing.assert_close(
                            s_out.float(), (in_q.float() @ wsink.float().T), atol=5e-2, rtol=3e-2
                        )
                        if with_conv:
                            ref_kvd = torch.cat(
                                [
                                    (in_k.float() @ kc_p.float().T).view(m, 8, 4),
                                    (in_v.float() @ vc_p.float().T).view(m, 8, 4),
                                ],
                                dim=1,
                            )
                            torch.testing.assert_close(kvd_out.float(), ref_kvd, atol=5e-2, rtol=3e-2)

    def test_varlen_causal_conv_extended_unmasked_parity(self):
        """Numerical parity for extended VarlenCausalConvWithState (group_major delta, FP32 weights, skip/scale/residual, packed state)."""
        torch.manual_seed(34373)
        batch, seq_len, channels, ksize = 1, 5, 16, 4
        pad = ksize - 1
        groups, group_size = 4, 4
        slice_off, total_state_ch, cap = 8, 24, 4
        out_scale = 0.5

        x = torch.randn(seq_len, channels, device="cuda", dtype=torch.bfloat16) * 0.5
        w = torch.randn(channels, 1, ksize, device="cuda", dtype=torch.float32) * 0.25
        cu = torch.tensor([0, seq_len], device="cuda", dtype=torch.int32)
        init_state = torch.randn(batch, total_state_ch, pad, device="cuda", dtype=torch.bfloat16) * 0.2
        cap_cnt = torch.tensor([cap], device="cuda", dtype=torch.int32)
        delta = torch.randn(seq_len, groups, ksize, device="cuda", dtype=torch.bfloat16) * 0.1
        residual = torch.randn(seq_len, channels, device="cuda", dtype=torch.bfloat16) * 0.3

        inputs = [
            helper.make_tensor_value_info("x", TensorProto.BFLOAT16, [seq_len, channels]),
            helper.make_tensor_value_info("w", TensorProto.FLOAT, [channels, 1, ksize]),
            helper.make_tensor_value_info("cu", TensorProto.INT32, [batch + 1]),
            helper.make_tensor_value_info("init_state", TensorProto.BFLOAT16, [batch, total_state_ch, pad]),
            helper.make_tensor_value_info("cap_cnt", TensorProto.INT32, [batch]),
            helper.make_tensor_value_info("delta", TensorProto.BFLOAT16, [seq_len, groups, ksize]),
            helper.make_tensor_value_info("residual", TensorProto.BFLOAT16, [seq_len, channels]),
        ]
        outputs = [
            helper.make_tensor_value_info("y", TensorProto.BFLOAT16, [seq_len, channels]),
            helper.make_tensor_value_info("final_state", TensorProto.BFLOAT16, [batch, total_state_ch, pad]),
            helper.make_tensor_value_info("state_upd", TensorProto.BFLOAT16, [batch, cap, total_state_ch]),
        ]
        node = helper.make_node(
            "VarlenCausalConvWithState",
            ["x", "w", "cu", "", "init_state", "cap_cnt", "delta", "", "residual"],
            ["y", "final_state", "state_upd"],
            domain="com.microsoft",
            activation="none",
            dilation=1,
            state_update_capacity=cap,
            group_size=group_size,
            delta_offset=0,
            delta_layout="group_major",
            skip_connection=1,
            output_scale=out_scale,
            state_slice_offset=slice_off,
            total_state_channels=total_state_ch,
        )
        model = helper.make_model(
            helper.make_graph([node], "ext_varlen_conv", inputs, outputs),
            opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
        )
        sess = self._create_session(model.SerializeToString())

        y = torch.empty_like(x)
        final_state = torch.zeros_like(init_state)
        state_upd = torch.zeros(batch, cap, total_state_ch, device="cuda", dtype=torch.bfloat16)
        io = sess.io_binding()
        for name, t, dt in (
            ("x", x, TensorProto.BFLOAT16),
            ("w", w, TensorProto.FLOAT),
            ("cu", cu, TensorProto.INT32),
            ("init_state", init_state, TensorProto.BFLOAT16),
            ("cap_cnt", cap_cnt, TensorProto.INT32),
            ("delta", delta, TensorProto.BFLOAT16),
            ("residual", residual, TensorProto.BFLOAT16),
        ):
            io.bind_input(name, "cuda", 0, dt, tuple(t.shape), t.data_ptr())
        io.bind_output("y", "cuda", 0, TensorProto.BFLOAT16, tuple(y.shape), y.data_ptr())
        io.bind_output("final_state", "cuda", 0, TensorProto.BFLOAT16, tuple(final_state.shape), final_state.data_ptr())
        io.bind_output("state_upd", "cuda", 0, TensorProto.BFLOAT16, tuple(state_upd.shape), state_upd.data_ptr())
        torch.cuda.synchronize()
        sess.run_with_iobinding(io)
        torch.cuda.synchronize()

        # Reference: history + input, dynamic weight = w[c, 0, ksize-1-d] + delta[t, c//group_size, d]
        hist = init_state[0, slice_off : slice_off + channels, :].float()  # [C, pad]
        seq_all = torch.cat([hist.T, x.float()], dim=0)  # [pad + T, C]
        ref_y = torch.zeros_like(x, dtype=torch.float32)
        for t in range(seq_len):
            acc = x[t].float().clone()  # skip_connection=1
            for d in range(ksize):
                w_tap = w[:, 0, ksize - 1 - d] + delta[t, :, d].float().repeat_interleave(group_size)
                acc = acc + seq_all[pad + t - d] * w_tap
            ref_y[t] = acc * out_scale + residual[t].float()
        torch.testing.assert_close(y.float(), ref_y, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(
            final_state[0, slice_off : slice_off + channels, :].float(), seq_all[-pad:].T, atol=1e-3, rtol=1e-3
        )
        torch.testing.assert_close(
            state_upd[0, :cap, slice_off : slice_off + channels].float(), x[:cap].float(), atol=1e-3, rtol=1e-3
        )

    def test_rel_bias_invalid_metadata_and_sanitization_leaves_cache_unchanged(self):
        """Invalid attention_metadata (negative bounds or lower > upper) must fail before writing cache; invalid device seqlens/block_table must sanitize without corrupting cache."""
        torch.manual_seed(34374)
        block_size = 32
        sess = self._create_session(self._build_rel_model(TensorProto.FLOAT16, local_window=-1, block_size=block_size))
        q = torch.randn(1, 3072, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(1, 2048, device="cuda", dtype=torch.bfloat16)
        kc = torch.full((2, block_size, 8, 128), 3.25, device="cuda", dtype=torch.float16)
        vc = torch.full((2, block_size, 8, 128), -1.75, device="cuda", dtype=torch.float16)
        kc_orig = kc.clone()
        vc_orig = vc.clone()
        cu = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        past = torch.tensor([0], device="cuda", dtype=torch.int32)
        bt = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32)
        sink = torch.zeros(1, 24, device="cuda", dtype=torch.bfloat16)
        r = torch.randn(1, 384, device="cuda", dtype=torch.bfloat16)
        rb = torch.zeros(16, 1024, device="cuda", dtype=torch.float32)
        gate = torch.zeros(1, 3072, device="cuda", dtype=torch.bfloat16)
        qcs = torch.ones(24, 128, device="cuda", dtype=torch.float32)
        rcs = torch.ones(24, 16, device="cuda", dtype=torch.float32)
        out = torch.empty(1, 3072, device="cuda", dtype=torch.bfloat16)

        def bind_and_run(meta_np, past_t, bt_t):
            io = sess.io_binding()
            io.bind_input("q", "cuda", 0, TensorProto.BFLOAT16, tuple(q.shape), q.data_ptr())
            io.bind_input("kv", "cuda", 0, TensorProto.BFLOAT16, tuple(kv.shape), kv.data_ptr())
            io.bind_input("kc", "cuda", 0, TensorProto.FLOAT16, tuple(kc.shape), kc.data_ptr())
            io.bind_input("vc", "cuda", 0, TensorProto.FLOAT16, tuple(vc.shape), vc.data_ptr())
            io.bind_input("cu", "cuda", 0, TensorProto.INT32, tuple(cu.shape), cu.data_ptr())
            io.bind_input("past", "cuda", 0, TensorProto.INT32, tuple(past_t.shape), past_t.data_ptr())
            io.bind_input("bt", "cuda", 0, TensorProto.INT32, tuple(bt_t.shape), bt_t.data_ptr())
            io.bind_input("sink", "cuda", 0, TensorProto.BFLOAT16, tuple(sink.shape), sink.data_ptr())
            io.bind_cpu_input("meta", meta_np)
            io.bind_input("r", "cuda", 0, TensorProto.BFLOAT16, tuple(r.shape), r.data_ptr())
            io.bind_input("rb", "cuda", 0, TensorProto.FLOAT, tuple(rb.shape), rb.data_ptr())
            io.bind_input("gate", "cuda", 0, TensorProto.BFLOAT16, tuple(gate.shape), gate.data_ptr())
            io.bind_input("qcs", "cuda", 0, TensorProto.FLOAT, tuple(qcs.shape), qcs.data_ptr())
            io.bind_input("rcs", "cuda", 0, TensorProto.FLOAT, tuple(rcs.shape), rcs.data_ptr())
            io.bind_output("out", "cuda", 0, TensorProto.BFLOAT16, tuple(out.shape), out.data_ptr())
            io.bind_output("kc_out", "cuda", 0, TensorProto.FLOAT16, tuple(kc.shape), kc.data_ptr())
            io.bind_output("vc_out", "cuda", 0, TensorProto.FLOAT16, tuple(vc.shape), vc.data_ptr())
            sess.run_with_iobinding(io)
            torch.cuda.synchronize()

        # 1. Negative metadata entries and lower_bound > upper_bound must fail before appending to cache.
        for bad_meta in (
            torch.tensor([-1, 16, 0], dtype=torch.int32).numpy(),
            torch.tensor([1, -4, 0], dtype=torch.int32).numpy(),
            torch.tensor([1, 16, -2], dtype=torch.int32).numpy(),
            torch.tensor([1, 8, 12], dtype=torch.int32).numpy(),
        ):
            with self.subTest(bad_meta=bad_meta.tolist()):
                with self.assertRaisesRegex(Exception, "attention_metadata"):
                    bind_and_run(bad_meta, past, bt)
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(kc, kc_orig))
                self.assertTrue(torch.equal(vc, vc_orig))

        # 2. Invalid device past_seqlens / out-of-range block_table must sanitize and leave cache unchanged.
        good_meta = torch.tensor([1, 64, 0], dtype=torch.int32).numpy()
        bind_and_run(good_meta, torch.tensor([-5], device="cuda", dtype=torch.int32), bt)
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))
        self.assertTrue(torch.equal(kc, kc_orig))
        self.assertTrue(torch.equal(vc, vc_orig))
        bind_and_run(good_meta, past, torch.tensor([[99, -1]], device="cuda", dtype=torch.int32))
        self.assertTrue(torch.equal(kc, kc_orig))
        self.assertTrue(torch.equal(vc, vc_orig))


if __name__ == "__main__":
    unittest.main(verbosity=2)
