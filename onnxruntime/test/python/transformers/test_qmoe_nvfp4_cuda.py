# --------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
#
# Tests for QMoE NVFP4 quantization on CUDA — W4A16 mode.
#
# NVFP4 format: E2M1 4-bit weights (2 values per byte, same as MXFP4), block
# size 16, per-block scales stored as Float8E4M3FN, per-expert float32 global
# scale (weight_scale_2). Dequant:
#   w = DecodeFp4E2M1(code) * DecodeE4M3(block_scale) * global_scale[expert]
#
# Two decode paths are exercised: the dequant-to-A16 fallback (native block-scaled
# CUTLASS GEMM is Blackwell-only, so this is the general path) and, for small-decode
# SwiGLU shapes, the fused FP4 GEMV kernel (forced on via ORT_ENABLE_FP4_GEMV=1; a
# gemv_mode="0" companion checks the fallback on the same shape). Both paths are
# SM-agnostic; the tests require SM80+ / CUDA / an ENABLE_FP4 + USE_FP4_QMOE build.
# --------------------------------------------------------------------------

import base64
import json
import os
import re
import subprocess
import sys
import unittest

import numpy
import pytest
import torch
import torch.nn.functional as F
from cuda_plugin_ep_helper import resolve_cuda_plugin_ep
from onnx import helper
from parameterized import parameterized

import onnxruntime

try:
    from onnx import TensorProto

    has_onnx = True
except ImportError:
    has_onnx = False

onnxruntime.preload_dlls()

build_info = onnxruntime.get_build_info()
has_fp4_qmoe = ", fp4-qmoe=" in build_info

device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

torch.manual_seed(42)
numpy.random.seed(42)

# ============================================================================
# NVFP4 (E2M1 + E4M3 block scale) quantization utilities
# ============================================================================

# Positive FP4 e2m1 representable values (codes 0-7). Negative uses codes 8-15.
FP4_POS_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
FP4_MAX = 6.0
E4M3_MAX = 448.0
NVFP4_BLOCK_SIZE = 16


def fp4_e2m1_quantize(values):
    """Quantize float values to nearest FP4 e2m1 value; return (quantized, 4-bit codes)."""
    dev = values.device
    pos_vals = FP4_POS_VALUES.to(device=dev, dtype=torch.float32)

    flat = values.float().reshape(-1)
    sign = flat.sign()
    abs_val = flat.abs().clamp(max=FP4_MAX)

    diffs = (abs_val.unsqueeze(-1) - pos_vals.unsqueeze(0)).abs()
    nearest_idx = diffs.argmin(dim=-1)  # code 0-7

    quantized = sign * pos_vals[nearest_idx]

    codes = nearest_idx.to(torch.uint8)
    codes[sign < 0] += 8
    codes[flat == 0] = 0

    return quantized.reshape(values.shape), codes.reshape(values.shape)


def quantize_weight_to_nvfp4(weight, block_size=NVFP4_BLOCK_SIZE, global_scale=None):
    """
    Quantize a per-expert weight matrix [N, K] to NVFP4.

    Two-level scaling: a per-expert float32 global scale (weight_scale_2) plus a
    per-block Float8E4M3FN scale. The kernel reconstructs each element as
        fp4_value * decode_e4m3(block_scale) * global_scale.

    Returns:
        packed_col_major: [K, N//2] uint8 — column-major packed FP4 codes
        block_scale_bytes: [N, K//block_size] uint8 — raw Float8E4M3FN bytes
        global_scale:      float scalar (per expert)
        dequantized:       [N, K] float — reference dequantized weights
    """
    n, k = weight.shape
    assert k % block_size == 0, f"K={k} must be divisible by block_size={block_size}"
    assert n % 2 == 0, f"N={n} must be even for FP4 packing"

    w = weight.float()
    num_blocks = k // block_size
    if global_scale is not None:
        w = w.clone()
        w[0, :block_size] *= (abs(global_scale) * FP4_MAX * E4M3_MAX) / w[0, :block_size].abs().amax()
        global_scale = float(global_scale)
    else:
        global_amax = w.abs().amax().item()
        # Per-expert global scale (weight_scale_2). Chosen so that per-block E4M3
        # scales land within [0, E4M3_MAX].
        global_scale = global_amax / (FP4_MAX * E4M3_MAX)
        if global_scale <= 0:
            global_scale = 1.0

    blocks = w.reshape(n, num_blocks, block_size)
    block_amax = blocks.abs().amax(dim=-1)  # [N, num_blocks]

    # Ideal per-block scale before E4M3 quantization.
    block_scale_f = (block_amax / FP4_MAX / abs(global_scale)).clamp(max=E4M3_MAX)  # [N, num_blocks], all <= E4M3_MAX
    block_scale_e4m3 = block_scale_f.to(torch.float8_e4m3fn)
    block_scale_deq = block_scale_e4m3.float()  # DecodeE4M3(byte)

    # Effective per-element scale (matches the kernel): block_scale_deq * global_scale.
    eff_scale = (block_scale_deq * global_scale).unsqueeze(-1)  # [N, num_blocks, 1]
    eff_scale_safe = torch.where(eff_scale > 0, eff_scale, torch.ones_like(eff_scale))

    scaled = blocks / eff_scale_safe
    quantized_vals, fp4_codes = fp4_e2m1_quantize(scaled)
    quantized_vals = quantized_vals.reshape(n, num_blocks, block_size)
    fp4_codes = fp4_codes.reshape(n, num_blocks, block_size)

    dequantized = (quantized_vals * eff_scale).reshape(n, k)

    # Pack codes [N, K] -> transpose -> [K, N] -> pack pairs along N -> [K, N//2].
    codes_nk = fp4_codes.reshape(n, k)
    codes_kn = codes_nk.T.contiguous()  # [K, N]
    low = codes_kn[:, 0::2].to(torch.uint8)  # even N-index -> low nibble
    high = codes_kn[:, 1::2].to(torch.uint8)  # odd N-index  -> high nibble
    packed = (high << 4) | low  # [K, N//2]

    block_scale_bytes = block_scale_e4m3.view(torch.uint8).contiguous()  # [N, K//block_size]

    return packed, block_scale_bytes, float(global_scale), dequantized


# ============================================================================
# SwiGLU activation reference
# ============================================================================


def swiglu_ref(x, alpha=1.702, limit=7.0):
    """SwiGLU activation matching the QMoE kernel implementation."""
    dim = x.shape[-1]
    x = x.view(-1, dim // 2, 2)
    g, l_val = x[..., 0], x[..., 1]
    if limit is not None:
        g = g.clamp(max=limit)
        l_val = l_val.clamp(min=-limit, max=limit)
    return g * torch.sigmoid(alpha * g) * (l_val + 1)


# ============================================================================
# ONNX graph builder for NVFP4 QMoE
# ============================================================================


def create_nvfp4_moe_onnx_graph(
    num_tokens,
    hidden_size,
    inter_size,
    num_experts,
    top_k,
    onnx_dtype,
    fc1_weights,  # [E, K1, N1/2] uint8 packed FP4 (column-major)
    fc2_weights,  # [E, K2, N2/2] uint8 packed FP4 (column-major)
    fc1_block_scales,  # [E, N1, K1//16] uint8 (Float8E4M3FN bytes)
    fc1_global_scale,  # [E] float32
    fc2_block_scales,  # [E, N2, K2//16] uint8 (Float8E4M3FN bytes)
    fc2_global_scale,  # [E] float32
    block_size=NVFP4_BLOCK_SIZE,
    use_swiglu=False,
    fc1_bias=None,
    fc2_bias=None,
    weights_prepacked=None,
    plain_swiglu=False,
):
    """Build ONNX model with QMoE operator in NVFP4 mode."""
    inputs = [
        "input",  # 0
        "router_probs",  # 1
        "fc1_weights",  # 2: uint8 packed FP4
        "fc1_scales",  # 3: Float8E4M3FN NVFP4 block scales
        "fc1_bias" if fc1_bias is not None else "",  # 4
        "fc2_weights",  # 5: uint8 packed FP4
        "fc2_scales",  # 6: Float8E4M3FN NVFP4 block scales
        "fc2_bias" if fc2_bias is not None else "",  # 7
        "",  # 8:  fc3_weights
        "",  # 9:  fc3_scales
        "",  # 10: fc3_bias
        "",  # 11: fc1_zero_points
        "",  # 12: fc2_zero_points
        "",  # 13: fc3_zero_points
        "",  # 14: router_weights
        "fc1_global_scale",  # 15
        "fc2_global_scale",  # 16
    ]

    activation = "swiglu" if use_swiglu else "silu"

    nodes = [
        helper.make_node(
            "QMoE",
            inputs,
            ["output"],
            "QMoE_NVFP4",
            k=top_k,
            normalize_routing_weights=1,
            activation_type=activation,
            expert_weight_bits=4,
            quant_type="nvfp4",
            block_size=block_size,
            swiglu_fusion=1 if use_swiglu else 0,
            **({} if plain_swiglu else {"swiglu_limit": 7.0, "activation_alpha": 1.702, "activation_beta": 1.0}),
            domain="com.microsoft",
        ),
    ]

    if weights_prepacked is not None:
        nodes[0].attribute.append(helper.make_attribute("weights_prepacked", weights_prepacked))

    initializers = []

    # FC1 / FC2 packed weights [E, K, N/2] uint8
    for name, tensor in [("fc1_weights", fc1_weights), ("fc2_weights", fc2_weights)]:
        arr = numpy.ascontiguousarray(tensor.cpu().numpy().astype(numpy.uint8))
        initializers.append(helper.make_tensor(name, TensorProto.UINT8, list(tensor.shape), arr.tobytes(), raw=True))

    # NVFP4 block scales [E, N, K//16] float8e4m3fn (stored as raw bytes)
    for name, tensor in [("fc1_scales", fc1_block_scales), ("fc2_scales", fc2_block_scales)]:
        arr = numpy.ascontiguousarray(tensor.cpu().numpy().astype(numpy.uint8))
        initializers.append(
            helper.make_tensor(name, TensorProto.FLOAT8E4M3FN, list(tensor.shape), arr.tobytes(), raw=True)
        )

    # Per-expert global scales [E] float32 (T4)
    for name, tensor in [("fc1_global_scale", fc1_global_scale), ("fc2_global_scale", fc2_global_scale)]:
        vals = tensor.cpu().float().flatten().tolist()
        initializers.append(helper.make_tensor(name, TensorProto.FLOAT, list(tensor.shape), vals, raw=False))

    for name, tensor in (("fc1_bias", fc1_bias), ("fc2_bias", fc2_bias)):
        if tensor is not None:
            raw = tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()
            initializers.append(helper.make_tensor(name, onnx_dtype, list(tensor.shape), raw, raw=True))

    graph_inputs = [
        helper.make_tensor_value_info("input", onnx_dtype, [num_tokens, hidden_size]),
        helper.make_tensor_value_info("router_probs", onnx_dtype, [num_tokens, num_experts]),
    ]
    graph_outputs = [
        helper.make_tensor_value_info("output", onnx_dtype, [num_tokens, hidden_size]),
    ]

    graph = helper.make_graph(nodes, "QMoE_NVFP4_Test", graph_inputs, graph_outputs, initializers)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 22), helper.make_opsetid("com.microsoft", 1)],
    )
    return model.SerializeToString()


# ============================================================================
# Test class
# ============================================================================


def _cuda_sm():
    """Return SM version (e.g. 90 for Hopper)."""
    if not torch.cuda.is_available():
        return 0
    cc = torch.cuda.get_device_capability()
    return cc[0] * 10 + cc[1]


def _routes_native_fp4_prefill(num_tokens):
    """Predict whether a run routes to the native block-scaled FP4xFP4 CUTLASS prefill kernel.

    Mirrors the CUDA-side routing in moe_quantization.cc: the native path requires SM120 or SM121,
    the native GEMM to be enabled (ORT_ENABLE_NVFP4_CUTLASS_GEMM, default on), and the token
    count to reach the prefill threshold (ORT_FP4_PREFILL_MIN_TOKENS, default 64). Below the
    threshold the run uses the GEMV-decode / dequant-fallback path instead.
    """
    if _cuda_sm() not in (120, 121):
        return False
    if int(os.environ.get("ORT_ENABLE_NVFP4_CUTLASS_GEMM", "1")) != 1:
        return False
    prefill_min_tokens = int(os.environ.get("ORT_FP4_PREFILL_MIN_TOKENS", "64"))
    return prefill_min_tokens <= 0 or num_tokens >= prefill_min_tokens


@unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
@unittest.skipIf(not has_onnx, "ONNX not available")
@unittest.skipIf(not has_fp4_qmoe, "CUDA QMoE FP4 kernels not enabled in this build")
@unittest.skipIf(not hasattr(torch, "float8_e4m3fn"), "PyTorch build does not expose torch.float8_e4m3fn")
class TestQMoENVFP4(unittest.TestCase):
    """Tests for W4A16 NVFP4 MoE quantization (dequant fallback)."""

    def _skip_if_no_fp4(self):
        # NVFP4 always uses the dequant-to-A16 fallback (native block-scaled CUTLASS GEMM is
        # Blackwell-only). That path is SM-agnostic and runs on any CUDA GEMM-capable GPU, so
        # SM80 (A100) is sufficient here even though the production target is H200/SM90.
        sm = _cuda_sm()
        if sm < 80:
            self.skipTest(f"NVFP4 QMoE requires SM80+, got SM{sm}")

    def _run_nvfp4_moe_test(
        self,
        hidden_size,
        inter_size,
        num_experts,
        top_k,
        num_tokens,
        onnx_dtype,
        use_swiglu=False,
        block_size=NVFP4_BLOCK_SIZE,
        gemv_mode=None,
        disable_prepacking=False,
        input_scale=1.0,
        atol_override=None,
        router_logits_override=None,
        row_tile_size=0,
        use_bias=False,
        rtol_override=0.0,
        offline_prepacked=False,
        enable_cuda_graph=False,
        weights_prepacked=None,
        global_scale=None,
        fc1_global_scale=None,
        fc2_global_scale=None,
        check_active_rows=False,
    ):
        self._skip_if_no_fp4()

        torch.manual_seed(42)
        numpy.random.seed(42)

        torch_dtype = torch.float16 if onnx_dtype == TensorProto.FLOAT16 else torch.bfloat16
        onnx_elem = TensorProto.FLOAT16 if torch_dtype == torch.float16 else TensorProto.BFLOAT16

        fc1_n = 2 * inter_size if use_swiglu else inter_size
        fc1_k = hidden_size
        fc2_n = hidden_size
        fc2_k = inter_size

        fc1_packed, fc1_bs, fc1_gs, fc1_deq = [], [], [], []
        fc2_packed, fc2_bs, fc2_gs, fc2_deq = [], [], [], []
        fc1_scale_override = fc1_global_scale if fc1_global_scale is not None else global_scale
        fc2_scale_override = fc2_global_scale if fc2_global_scale is not None else global_scale

        for _ in range(num_experts):
            w1 = torch.randn(fc1_n, fc1_k, device=device) * 0.1
            p1, b1, g1, d1 = quantize_weight_to_nvfp4(w1, block_size, global_scale=fc1_scale_override)
            fc1_packed.append(p1)
            fc1_bs.append(b1)
            fc1_gs.append(torch.tensor(g1, dtype=torch.float32))
            fc1_deq.append(d1)

            w2 = torch.randn(fc2_n, fc2_k, device=device) * 0.1
            p2, b2, g2, d2 = quantize_weight_to_nvfp4(w2, block_size, global_scale=fc2_scale_override)
            fc2_packed.append(p2)
            fc2_bs.append(b2)
            fc2_gs.append(torch.tensor(g2, dtype=torch.float32))
            fc2_deq.append(d2)

        fc1_weights = torch.stack(fc1_packed, dim=0)  # [E, K, N/2]
        fc2_weights = torch.stack(fc2_packed, dim=0)  # [E, K, N/2]
        if offline_prepacked:
            packed_weights = []
            for weights in (fc1_weights, fc2_weights):
                codes = torch.stack((weights & 15, weights >> 4), dim=-1)
                codes = codes.reshape(weights.shape[0], weights.shape[1], -1).transpose(1, 2)
                packed_weights.append(((codes[..., 0::2] & 15) | (codes[..., 1::2] << 4)).reshape(weights.shape))
            fc1_weights, fc2_weights = packed_weights
        fc1_block_scales = torch.stack(fc1_bs, dim=0)  # [E, N, K//16]
        fc2_block_scales = torch.stack(fc2_bs, dim=0)  # [E, N, K//16]
        fc1_global_scale = torch.stack(fc1_gs)  # [E]
        fc2_global_scale = torch.stack(fc2_gs)  # [E]
        fc1_deq_all = torch.stack(fc1_deq, dim=0)  # [E, N, K]
        fc2_deq_all = torch.stack(fc2_deq, dim=0)  # [E, N, K]

        fc1_bias = torch.randn(num_experts, fc1_n, device=device, dtype=torch_dtype) * 0.5 if use_bias else None
        fc2_bias = torch.randn(num_experts, fc2_n, device=device, dtype=torch_dtype) * 0.5 if use_bias else None

        onnx_model = create_nvfp4_moe_onnx_graph(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            inter_size=inter_size,
            num_experts=num_experts,
            top_k=top_k,
            onnx_dtype=onnx_elem,
            fc1_weights=fc1_weights,
            fc2_weights=fc2_weights,
            fc1_block_scales=fc1_block_scales,
            fc1_global_scale=fc1_global_scale,
            fc2_block_scales=fc2_block_scales,
            fc2_global_scale=fc2_global_scale,
            block_size=block_size,
            use_swiglu=use_swiglu,
            fc1_bias=fc1_bias,
            fc2_bias=fc2_bias,
            weights_prepacked=1 if offline_prepacked else weights_prepacked,
        )

        opts = onnxruntime.SessionOptions()
        opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.add_session_config_entry("ep.cuda.qmoe_row_tile_size", str(row_tile_size))
        if disable_prepacking:
            opts.add_session_config_entry("session.disable_prepacking", "1")
        # gemv_mode toggles the fused FP4 GEMV decode path (read once in the QMoE op ctor during
        # session creation): "1" forces it on, "0" forces the dequant fallback, None leaves the
        # default. Restore the previous value right after the session is built.
        prev_gemv_env = os.environ.get("ORT_ENABLE_FP4_GEMV")
        if gemv_mode is not None:
            os.environ["ORT_ENABLE_FP4_GEMV"] = gemv_mode
        provider = resolve_cuda_plugin_ep("CUDAExecutionProvider")
        if enable_cuda_graph:
            provider_name, provider_options = provider if isinstance(provider, tuple) else (provider, {})
            provider = (provider_name, {**provider_options, "enable_cuda_graph": "1"})
        try:
            session = onnxruntime.InferenceSession(onnx_model, opts, providers=[provider])
        except Exception as e:
            if "ENABLE_FP4" in str(e) or "requires USE_FP4_QMOE" in str(e):
                self.skipTest(f"NVFP4 not supported in this build: {e}")
            raise
        finally:
            if gemv_mode is not None:
                if prev_gemv_env is None:
                    os.environ.pop("ORT_ENABLE_FP4_GEMV", None)
                else:
                    os.environ["ORT_ENABLE_FP4_GEMV"] = prev_gemv_env

        input_tensor = torch.randn(num_tokens, hidden_size, device=device, dtype=torch_dtype) * input_scale
        if router_logits_override is None:
            router_logits = torch.randn(num_tokens, num_experts, device=device, dtype=torch_dtype)
        else:
            router_logits = torch.tensor(router_logits_override, device=device, dtype=torch_dtype)
            self.assertEqual(tuple(router_logits.shape), (num_tokens, num_experts))
        output_tensor = torch.zeros(num_tokens, hidden_size, device=device, dtype=torch_dtype)

        iobinding = session.io_binding()
        iobinding.bind_input("input", "cuda", 0, onnx_elem, input_tensor.shape, input_tensor.data_ptr())
        iobinding.bind_input("router_probs", "cuda", 0, onnx_elem, router_logits.shape, router_logits.data_ptr())
        iobinding.bind_output("output", "cuda", 0, onnx_elem, output_tensor.shape, output_tensor.data_ptr())

        run_options = None
        if check_active_rows:
            eager_options = onnxruntime.RunOptions()
            eager_options.add_run_config_entry("gpu_graph_id", "-1")
            torch.cuda.synchronize()
            session.run_with_iobinding(iobinding, eager_options)
            iobinding.synchronize_outputs()
            eager_output = output_tensor.clone()
            active_word = torch.zeros(1, device=device, dtype=torch.int64)
            run_options = onnxruntime.RunOptions()
            run_options.add_run_config_entry("ep.cuda.decode_active_rows_ptr", str(active_word.data_ptr()))
            torch.cuda.synchronize()

        iobinding.synchronize_inputs()
        try:
            session.run_with_iobinding(iobinding, run_options)
        except Exception as e:
            msg = str(e)
            if "ENABLE_FP4" in msg or "requires USE_FP4_QMOE" in msg or "stubbed out" in msg:
                self.skipTest(f"NVFP4 kernel not available in this build: {e}")
            raise
        iobinding.synchronize_outputs()

        if enable_cuda_graph:
            captured_output = output_tensor.clone()
            # The first call completes warmup and capture; replay with the full window.
            for _ in range(3):
                output_tensor.zero_()
                torch.cuda.synchronize()
                session.run_with_iobinding(iobinding, run_options)
                iobinding.synchronize_outputs()
            self.assertTrue(torch.equal(captured_output, output_tensor), "NVFP4 CUDA graph replay differs from capture")

        ort_output = output_tensor.clone()
        self.assertTrue(torch.isfinite(ort_output).all().item(), "NVFP4 MoE output contains NaN or infinity")

        ref_output = self._compute_reference(
            input_tensor,
            router_logits,
            fc1_deq_all,
            fc2_deq_all,
            num_experts,
            top_k,
            use_swiglu,
            torch_dtype,
            fc1_bias,
            fc2_bias,
        )

        max_diff = (ort_output.float() - ref_output.float()).abs().max().item()
        dtype_tag = "FP16" if torch_dtype == torch.float16 else "BF16"
        act_tag = "SwiGLU" if use_swiglu else "SiLU"
        print(
            f"NVFP4 MoE test: {dtype_tag} {act_tag} "
            f"tokens={num_tokens} experts={num_experts} "
            f"hidden={hidden_size} inter={inter_size} "
            f"max_diff={max_diff:.6f}"
        )

        atol = 0.15 if torch_dtype == torch.bfloat16 else 0.12
        if atol_override is not None:
            atol = atol_override
        # The native block-scaled FP4xFP4 CUTLASS prefill kernel (Blackwell / SM120+, taken
        # only when the per-run token count reaches the prefill threshold) additionally
        # quantizes the *activations* to 4-bit NVFP4 (block-16 with E4M3 block scales). The
        # reference above uses full-precision activations, so that path carries an extra,
        # deterministic quantization error that the dequant-fallback / GEMV-decode paths do
        # not. Allow the corresponding headroom only for shapes that actually route native;
        # every other shape keeps the strict bound. A genuinely broken kernel still produces
        # error far above this (order 1.0+), so gross regressions are still caught.
        if _routes_native_fp4_prefill(num_tokens) and not (offline_prepacked and disable_prepacking):
            atol = 0.25 if torch_dtype == torch.float16 else 0.28
        tolerance = atol + rtol_override * ref_output.float().abs().max().item()
        self.assertLess(
            max_diff,
            tolerance,
            f"NVFP4 MoE parity check failed: max_diff={max_diff:.6f} > tolerance={tolerance:.6f} "
            f"(atol={atol}, normwise rtol={rtol_override})",
        )

        if check_active_rows:
            full_input, full_logits = input_tensor.clone(), router_logits.clone()
            for count, live in (
                (2, 2),
                (5, 5),
                (1, 1),
                (num_tokens, num_tokens),
                (257, num_tokens),
                (-255, num_tokens),
            ):
                with self.subTest(count=count):
                    input_tensor[:live].copy_(full_input[:live])
                    router_logits[:live].copy_(full_logits[:live])
                    input_tensor[live:].fill_(float("nan"))
                    router_logits[live:].fill_(float("nan"))
                    output_tensor.fill_(float("nan"))
                    active_word.fill_(count)
                    torch.cuda.synchronize()
                    session.run_with_iobinding(iobinding, run_options)
                    iobinding.synchronize_outputs()
                    torch.testing.assert_close(output_tensor[:live], eager_output[:live], rtol=2e-2, atol=2e-2)
                    torch.testing.assert_close(output_tensor[live:], torch.zeros_like(output_tensor[live:]))

        return ort_output

    def _assert_invalid_nvfp4_model(
        self,
        block_size=NVFP4_BLOCK_SIZE,
        truncate_fc1_scales=False,
        truncate_fc1_global_scale=False,
        hidden_size=64,
        inter_size=64,
        weights_prepacked=None,
    ):
        self._skip_if_no_fp4()
        num_experts = 2
        fc1_weights = torch.zeros(num_experts, hidden_size, inter_size // 2, dtype=torch.uint8)
        fc2_weights = torch.zeros(num_experts, inter_size, hidden_size // 2, dtype=torch.uint8)
        fc1_scales = torch.zeros(num_experts, inter_size, hidden_size // NVFP4_BLOCK_SIZE, dtype=torch.uint8)
        fc2_scales = torch.zeros(num_experts, hidden_size, inter_size // NVFP4_BLOCK_SIZE, dtype=torch.uint8)
        if truncate_fc1_scales:
            fc1_scales = fc1_scales[:, :, :-1]
        model = create_nvfp4_moe_onnx_graph(
            num_tokens=1,
            hidden_size=hidden_size,
            inter_size=inter_size,
            num_experts=num_experts,
            top_k=1,
            onnx_dtype=TensorProto.FLOAT16,
            fc1_weights=fc1_weights,
            fc2_weights=fc2_weights,
            fc1_block_scales=fc1_scales,
            fc1_global_scale=torch.ones(num_experts - int(truncate_fc1_global_scale), dtype=torch.float32),
            fc2_block_scales=fc2_scales,
            fc2_global_scale=torch.ones(num_experts, dtype=torch.float32),
            block_size=block_size,
            weights_prepacked=weights_prepacked,
        )
        opts = onnxruntime.SessionOptions()
        opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        with self.assertRaisesRegex(Exception, "block_size|fc1_scales|fc1_global_scale|multiple of|weights_prepacked"):
            session = onnxruntime.InferenceSession(
                model, opts, providers=[resolve_cuda_plugin_ep("CUDAExecutionProvider")]
            )
            session.run(
                None,
                {
                    "input": numpy.zeros((1, hidden_size), dtype=numpy.float16),
                    "router_probs": numpy.zeros((1, num_experts), dtype=numpy.float16),
                },
            )

    def test_nvfp4_rejects_wrong_block_size(self):
        self._assert_invalid_nvfp4_model(block_size=32)

    @parameterized.expand([(2,), (-2,)])
    def test_nvfp4_rejects_unknown_weight_layout(self, weights_prepacked):
        self._assert_invalid_nvfp4_model(weights_prepacked=weights_prepacked)

    @parameterized.expand([(None,), (-1,), (0,)])
    def test_nvfp4_legacy_weights_prepacked(self, weights_prepacked):
        self._run_nvfp4_moe_test(
            hidden_size=64,
            inter_size=64,
            num_experts=4,
            top_k=2,
            num_tokens=2,
            onnx_dtype=TensorProto.FLOAT16,
            use_swiglu=True,
            gemv_mode="0",
            weights_prepacked=weights_prepacked,
        )

    def test_nvfp4_rejects_malformed_prepacked_block_scales(self):
        self._assert_invalid_nvfp4_model(truncate_fc1_scales=True)

    def test_nvfp4_rejects_malformed_prepacked_global_scale(self):
        self._assert_invalid_nvfp4_model(truncate_fc1_global_scale=True)

    def test_nvfp4_rejects_non_16_multiple_hidden_size(self):
        # hidden_size=72 is even (packs cleanly) but not a multiple of the NVFP4 block size (16),
        # so the mode-specific block-16 layout invariant must be rejected at session init.
        self._assert_invalid_nvfp4_model(hidden_size=72, inter_size=64)

    def test_nvfp4_rejects_non_16_multiple_inter_size(self):
        # inter_size=72 is even but not a multiple of 16 — the NVFP4 runtime guard must reject it.
        self._assert_invalid_nvfp4_model(hidden_size=64, inter_size=72)

    @staticmethod
    def _compute_reference(
        input_tensor,
        router_logits,
        fc1_deq,
        fc2_deq,
        num_experts,
        top_k,
        use_swiglu,
        torch_dtype,
        fc1_bias=None,
        fc2_bias=None,
    ):
        """Reference MoE forward pass using dequantized weights."""
        num_tokens = input_tensor.shape[0]
        hidden_size = input_tensor.shape[1]

        x = input_tensor.float()
        logits = router_logits.float()

        topk_vals, topk_idx = torch.topk(logits, top_k, dim=-1)
        routing_weights = F.softmax(topk_vals, dim=1)

        output = torch.zeros(num_tokens, hidden_size, device=x.device, dtype=torch.float32)
        expert_mask = F.one_hot(topk_idx, num_classes=num_experts).permute(2, 1, 0)

        for e in topk_idx.unique().tolist():
            idx, top_x = torch.where(expert_mask[e])
            if top_x.shape[0] == 0:
                continue

            tokens = x[top_x]
            w1 = fc1_deq[e].float()
            w2 = fc2_deq[e].float()

            h = tokens @ w1.T
            if fc1_bias is not None:
                h = h + fc1_bias[e].float()
            h = swiglu_ref(h) if use_swiglu else F.silu(h)
            h = h @ w2.T
            if fc2_bias is not None:
                h = h + fc2_bias[e].float()
            h = h * routing_weights[top_x, idx, None]

            output.index_add_(0, top_x, h)

        return output.to(torch_dtype)

    # ================================================================
    # Test cases
    # ================================================================

    def test_nvfp4_fp16_silu_basic(self):
        self._run_nvfp4_moe_test(
            hidden_size=64,
            inter_size=64,
            num_experts=16,
            top_k=2,
            num_tokens=32,
            onnx_dtype=TensorProto.FLOAT16,
        )

    def test_nvfp4_bf16_silu_basic(self):
        self._run_nvfp4_moe_test(
            hidden_size=64,
            inter_size=64,
            num_experts=4,
            top_k=2,
            num_tokens=32,
            onnx_dtype=TensorProto.BFLOAT16,
        )

    def test_nvfp4_fp16_swiglu(self):
        self._run_nvfp4_moe_test(
            hidden_size=64,
            inter_size=64,
            num_experts=4,
            top_k=2,
            num_tokens=32,
            onnx_dtype=TensorProto.FLOAT16,
            use_swiglu=True,
        )

    def test_nvfp4_bf16_swiglu(self):
        self._run_nvfp4_moe_test(
            hidden_size=64,
            inter_size=64,
            num_experts=4,
            top_k=2,
            num_tokens=32,
            onnx_dtype=TensorProto.BFLOAT16,
            use_swiglu=True,
        )

    @parameterized.expand(
        [
            (8,),
            (64,),
            (128,),
        ]
    )
    def test_nvfp4_fp16_token_counts(self, num_tokens):
        self._run_nvfp4_moe_test(
            hidden_size=64,
            inter_size=64,
            num_experts=4,
            top_k=2,
            num_tokens=num_tokens,
            onnx_dtype=TensorProto.FLOAT16,
        )

    def test_nvfp4_fp16_more_experts(self):
        self._run_nvfp4_moe_test(
            hidden_size=64,
            inter_size=64,
            num_experts=8,
            top_k=2,
            num_tokens=32,
            onnx_dtype=TensorProto.FLOAT16,
        )

    def test_nvfp4_fp16_larger_dims(self):
        self._run_nvfp4_moe_test(
            hidden_size=128,
            inter_size=256,
            num_experts=4,
            top_k=2,
            num_tokens=32,
            onnx_dtype=TensorProto.FLOAT16,
        )

    # ================================================================
    # Fused FP4 GEMV decode fast path (block size 16). The GEMV support window requires
    # n, k >= 512 and expanded rows (num_tokens * top_k) <= 64, plus SwiGLU fusion, so these
    # decode-shaped SwiGLU cases route through the NVFP4 GEMV kernel (gemv_mode="1"). The
    # gemv_mode="0" companion forces the dequant fallback on the identical shape; both must
    # match the exact dequantized reference.
    #
    # "MTP" below is multi-token prediction (speculative decode): verifying N speculative
    # tokens runs N+1 tokens at once, so a top_k=8 model expands to (N+1)*8 rows.
    # ================================================================

    @parameterized.expand(
        [
            (TensorProto.FLOAT16, 16, 3),
            (TensorProto.FLOAT16, 16, 10),
            (TensorProto.BFLOAT16, 16, 10),
            (TensorProto.FLOAT16, 512, 2),
            (TensorProto.BFLOAT16, 512, 2),
            (TensorProto.FLOAT16, 512, 10),
            (TensorProto.BFLOAT16, 512, 10),
        ]
    )
    def test_nvfp4_gemv_unfused_expert_maps(self, onnx_dtype, num_experts, top_k):
        self._run_nvfp4_moe_test(
            hidden_size=512,
            inter_size=512,
            num_experts=num_experts,
            top_k=top_k,
            num_tokens=2,
            onnx_dtype=onnx_dtype,
            use_swiglu=True,
            gemv_mode="1",
        )

    @parameterized.expand([(1,), (6,)])
    @unittest.skipUnless(os.getenv("ORT_RUN_LARGE_NVFP4_QMOE_TEST") == "1", "Opt-in large NVFP4 QMoE test")
    def test_nvfp4_gemv_qwen38_official_shape(self, num_tokens):
        self._run_nvfp4_moe_test(
            hidden_size=2560,
            inter_size=640,
            num_experts=512,
            top_k=10,
            num_tokens=num_tokens,
            onnx_dtype=TensorProto.FLOAT16,
            use_swiglu=True,
            gemv_mode="1",
            input_scale=0.05,
        )

    def test_nvfp4_fp16_gemv_decode_swiglu(self):
        self._run_nvfp4_moe_test(
            hidden_size=512,
            inter_size=512,
            num_experts=4,
            top_k=2,
            num_tokens=2,
            onnx_dtype=TensorProto.FLOAT16,
            use_swiglu=True,
            gemv_mode="1",
        )

    def test_nvfp4_fp16_gemv_qwen_flash_decode_shape(self):
        self._run_nvfp4_moe_test(
            hidden_size=2560,
            inter_size=640,
            num_experts=16,
            top_k=10,
            num_tokens=1,
            onnx_dtype=TensorProto.FLOAT16,
            use_swiglu=True,
            gemv_mode="1",
        )

    def test_nvfp4_bf16_gemv_decode_swiglu(self):
        self._run_nvfp4_moe_test(
            hidden_size=512,
            inter_size=512,
            num_experts=4,
            top_k=2,
            num_tokens=2,
            onnx_dtype=TensorProto.BFLOAT16,
            use_swiglu=True,
            gemv_mode="1",
        )

    @parameterized.expand([("fp16", TensorProto.FLOAT16), ("bf16", TensorProto.BFLOAT16)])
    def test_nvfp4_gemv_decode_swiglu_bias(self, _name, onnx_dtype):
        self._run_nvfp4_moe_test(
            hidden_size=512,
            inter_size=512,
            num_experts=4,
            top_k=2,
            num_tokens=2,
            onnx_dtype=onnx_dtype,
            use_swiglu=True,
            gemv_mode="1",
            use_bias=True,
        )

    @parameterized.expand(
        [
            (test_name, raw_layout)
            for test_name in (
                "test_nvfp4_fp16_gemv_decode_swiglu",
                "test_nvfp4_fp16_gemv_qwen_flash_decode_shape",
                "test_nvfp4_gemv_decode_swiglu_bias_0_fp16",
                "test_nvfp4_gemv_decode_swiglu_bias_1_bf16",
                "test_nvfp4_gemv_512_experts",
            )
            for raw_layout in (None, "0", "1")
        ]
    )
    def test_nvfp4_gemv_route_debug(self, test_name, raw_layout):
        # Run in a fresh process because QMoE reads the debug and GEMV env switches when the
        # session constructs the kernel. Each case must use GEMV, including Qwen's top_k=10
        # prologue and both bias-enabled raw-kernel instantiations.
        self._skip_if_no_fp4()
        env = dict(os.environ)
        env["ORT_ENABLE_QMOE_KERNEL_DEBUG_INFO"] = "1"
        env["ORT_ENABLE_FP4_GEMV"] = "1"
        if raw_layout is None:
            env.pop("ORT_NVFP4_GEMV_RAW_LAYOUT", None)
        else:
            env["ORT_NVFP4_GEMV_RAW_LAYOUT"] = raw_layout
        env["ORT_FP4_GEMV_AUTOTUNE"] = "1" if raw_layout == "1" else "0"
        env["ORT_FP4_GEMV_AUTOTUNE_LOG"] = "1"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "unittest",
                "-v",
                f"{os.path.splitext(os.path.basename(__file__))[0]}.TestQMoENVFP4.{test_name}",
            ],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        output = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, output)
        self.assertIn("Operator=QMoE", output)
        expected_layout = "raw" if raw_layout == "1" else "prepacked"
        self.assertIn(f"Route=fp4_gemv_{expected_layout}", output)
        self.assertNotIn("FP4 GEMV autotune", output)

    def test_nvfp4_gemv_512_experts(self):
        self._run_nvfp4_moe_test(
            hidden_size=512,
            inter_size=512,
            num_experts=512,
            top_k=10,
            num_tokens=1,
            onnx_dtype=TensorProto.FLOAT16,
            use_swiglu=True,
            gemv_mode="1",
        )

    def test_nvfp4_fp16_gemv_scales_weights_before_multiply(self):
        # Overflow guard for accumulate_column_tile(): it must apply the group scale to the
        # decoded weight *before* multiplying by the activation. FP4 codes reach 6.0 and the
        # group scales are well below 1, so multiplying first can overflow FP16 (max 65504)
        # even when the scaled product is representable. SwiGLU clamps can hide nonfinite
        # intermediates, so output parity is required in addition to the helper's finiteness check.
        # At input_scale=1e4, FP16 scale/weight rounding can move nearly cancelled FC1 gates
        # across zero; FP32 accumulation does not remove this difference from the FP32 reference.
        # Use a normwise 32-epsilon budget with a small absolute guard: SwiGLU bounds the
        # outputs, so their magnitude is not proportional to input_scale.
        self._run_nvfp4_moe_test(
            hidden_size=512,
            inter_size=512,
            num_experts=4,
            top_k=2,
            num_tokens=1,
            onnx_dtype=TensorProto.FLOAT16,
            use_swiglu=True,
            gemv_mode="1",
            input_scale=10000.0,
            rtol_override=32 * torch.finfo(torch.float16).eps,
        )

    def test_nvfp4_fp16_gemv_disabled_swiglu(self):
        self._run_nvfp4_moe_test(
            hidden_size=512,
            inter_size=512,
            num_experts=4,
            top_k=2,
            num_tokens=2,
            onnx_dtype=TensorProto.FLOAT16,
            use_swiglu=True,
            gemv_mode="0",
        )

    @parameterized.expand(
        [
            (onnx_dtype, disable_prepacking)
            for onnx_dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16)
            for disable_prepacking in (False, True)
        ]
    )
    def test_nvfp4_offline_row_major_fallback(self, onnx_dtype, disable_prepacking):
        self._run_nvfp4_moe_test(
            hidden_size=64,
            inter_size=64,
            num_experts=4,
            top_k=2,
            num_tokens=4,
            onnx_dtype=onnx_dtype,
            gemv_mode="0",
            disable_prepacking=disable_prepacking,
            use_bias=True,
            row_tile_size=2,
            offline_prepacked=True,
        )

    @parameterized.expand(
        [
            (onnx_dtype, disable_prepacking)
            for onnx_dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16)
            for disable_prepacking in (False, True)
        ]
    )
    def test_nvfp4_offline_row_major_gemv(self, onnx_dtype, disable_prepacking):
        self._run_nvfp4_moe_test(
            hidden_size=512,
            inter_size=512,
            num_experts=16,
            top_k=10,
            num_tokens=2,
            onnx_dtype=onnx_dtype,
            use_swiglu=True,
            gemv_mode="1",
            disable_prepacking=disable_prepacking,
            use_bias=True,
            offline_prepacked=True,
        )

    @parameterized.expand(
        [
            (onnx_dtype, num_tokens, use_bias)
            for onnx_dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16)
            for num_tokens in (1, 6)
            for use_bias in (False, True)
        ]
    )
    def test_nvfp4_offline_row_major_gemv_partial_k_blocks(self, onnx_dtype, num_tokens, use_bias):
        shape = dict(
            hidden_size=528,
            inter_size=656,
            num_experts=16,
            top_k=10,
            num_tokens=num_tokens,
            onnx_dtype=onnx_dtype,
            use_swiglu=True,
            use_bias=use_bias,
            row_tile_size=2 if num_tokens > 1 else 0,
            input_scale=0.1,
        )
        packed = self._run_nvfp4_moe_test(
            **shape, gemv_mode="1", offline_prepacked=True, enable_cuda_graph=num_tokens == 1
        )
        legacy = self._run_nvfp4_moe_test(**shape, gemv_mode="1")
        fallback = self._run_nvfp4_moe_test(**shape, gemv_mode="0", offline_prepacked=True)
        tolerance = 0.03 if onnx_dtype == TensorProto.BFLOAT16 else 0.005
        torch.testing.assert_close(packed, legacy, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(packed, fallback, atol=tolerance, rtol=tolerance)

    @parameterized.expand(
        [
            (onnx_dtype, disable_prepacking)
            for onnx_dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16)
            for disable_prepacking in (False, True)
        ]
    )
    def test_nvfp4_offline_row_major_above_gemv_limit(self, onnx_dtype, disable_prepacking):
        shape = dict(
            hidden_size=512,
            inter_size=512,
            num_experts=16,
            top_k=10,
            num_tokens=9,
            onnx_dtype=onnx_dtype,
            use_swiglu=True,
            gemv_mode="1",
            disable_prepacking=disable_prepacking,
            use_bias=True,
            input_scale=0.1,
        )
        packed = self._run_nvfp4_moe_test(**shape, offline_prepacked=True)
        legacy = self._run_nvfp4_moe_test(**shape)
        tolerance = 0.03 if onnx_dtype == TensorProto.BFLOAT16 else 0.005
        torch.testing.assert_close(packed, legacy, atol=tolerance, rtol=tolerance)

    @parameterized.expand(
        [
            (onnx_dtype, disable_prepacking)
            for onnx_dtype in (TensorProto.FLOAT16, TensorProto.BFLOAT16)
            for disable_prepacking in (False, True)
        ]
    )
    def test_nvfp4_offline_row_major_prefill(self, onnx_dtype, disable_prepacking):
        self._run_nvfp4_moe_test(
            hidden_size=512,
            inter_size=512,
            num_experts=4,
            top_k=2,
            num_tokens=64,
            onnx_dtype=onnx_dtype,
            use_swiglu=True,
            gemv_mode="0",
            disable_prepacking=disable_prepacking,
            offline_prepacked=True,
            input_scale=0.1,
        )

    @parameterized.expand([(TensorProto.FLOAT16,), (TensorProto.BFLOAT16,)])
    def test_nvfp4_offline_row_major_cuda_graph(self, onnx_dtype):
        self._run_nvfp4_moe_test(
            hidden_size=512,
            inter_size=512,
            num_experts=16,
            top_k=10,
            num_tokens=2,
            onnx_dtype=onnx_dtype,
            use_swiglu=True,
            gemv_mode="1",
            offline_prepacked=True,
            enable_cuda_graph=True,
        )

    @parameterized.expand(
        [
            (256, 8, TensorProto.FLOAT16),
            (256, 8, TensorProto.BFLOAT16),
            (512, 10, TensorProto.FLOAT16),
            (512, 10, TensorProto.BFLOAT16),
        ]
    )
    def test_nvfp4_fused_routing_cuda_graph_active_rows(self, num_experts, top_k, onnx_dtype):
        if _cuda_sm() < 90:
            self.skipTest("Fused NVFP4 routing requires SM90+")
        num_tokens = 6
        logits = numpy.zeros((num_tokens, num_experts), dtype=numpy.float32)
        ranks = numpy.arange(top_k)
        for row in range(num_tokens):
            # Vary the selected experts across rows, with overlap and no ties at the top-k boundary.
            logits[row, (row * 11 + ranks * 11) % num_experts] = (ranks + 1) / 8.0
        self._run_nvfp4_moe_test(
            hidden_size=128,
            inter_size=128,
            num_experts=num_experts,
            top_k=top_k,
            num_tokens=num_tokens,
            onnx_dtype=onnx_dtype,
            use_swiglu=True,
            gemv_mode="1",
            offline_prepacked=True,
            enable_cuda_graph=True,
            input_scale=0.5,
            global_scale=0.005,
            check_active_rows=True,
            router_logits_override=logits,
        )

    # Decode GEMV parity cases (row-major weights_prepacked=1, fused SwiGLU FC1) as
    # (default_fc1_decode, default_fc2_decode, optin_fc1_decode, optin_fc2_decode, fc1_scale_ok, fc2_scale_ok, shape).
    # - Cases 1-2: Qwen3.8 shapes (FC1 N=1280 K=2560 -> 8 K lanes, FC2 N=2560 K=640 -> 4 K lanes) at 10/20 expanded
    #   rows, inside the default SM90 envelope.
    # - Case 3: Ornith-1.5-122B projection geometry (FC1 N=2048 K=3072, FC2 N=3072 K=1024, top_k=8) at 8 tokens
    #   (64 expanded rows), inside the default SM90 envelope.
    # - Case 4: Qwen3.8 shape at 70 expanded rows; declined by default (ORT_FP4_GEMV_DECODE_KERNEL=1 caps expanded
    #   rows at 64) and enabled by opt-in ORT_FP4_GEMV_DECODE_KERNEL=2 (up to 80 expanded rows).
    # - Case 5: K > 3072 (hidden_size=5120), declined by default and enabled by opt-in ORT_FP4_GEMV_DECODE_KERNEL=2.
    # - Case 6: Partial last K tile (98 and 34 blocks) at 6 expanded rows.
    # - Case 7: Controlled global_scale just below 3.98 / 448 (table-free decode branch, eligible by default).
    # - Case 8: Mixed per-projection scale eligibility (FC1 below 3.98 / 448, FC2 above); default mode runs
    #   MoeGemvFp4DecodeKernel for FC1 and keeps MoeGemvFp4RawKPackedKernel for FC2.
    # - Case 9: Controlled global_scale above 3.98 / 448; default mode keeps MoeGemvFp4RawKPackedKernel for both
    #   projections to avoid the slower generic decoder, while opt-in mode (ORT_FP4_GEMV_DECODE_KERNEL=2) exercises
    #   the generic Fp4I2FConverter branch inside MoeGemvFp4DecodeKernel.
    # - Case 10: K % 32 != 0, declined in all modes in favor of MoeGemvFp4RawKPackedKernel.
    _DECODE_GEMV_CASES = (
        (
            True,
            True,
            True,
            True,
            True,
            True,
            dict(hidden_size=2560, inter_size=640, num_experts=16, top_k=10, num_tokens=1, use_bias=False),
        ),
        (
            True,
            True,
            True,
            True,
            True,
            True,
            dict(hidden_size=2560, inter_size=640, num_experts=16, top_k=10, num_tokens=2, use_bias=True),
        ),
        (
            True,
            True,
            True,
            True,
            True,
            True,
            dict(hidden_size=3072, inter_size=1024, num_experts=16, top_k=8, num_tokens=8, use_bias=False),
        ),
        (
            False,
            False,
            True,
            True,
            True,
            True,
            dict(hidden_size=2560, inter_size=640, num_experts=16, top_k=10, num_tokens=7, use_bias=False),
        ),
        (
            False,
            False,
            True,
            True,
            True,
            True,
            dict(hidden_size=5120, inter_size=640, num_experts=16, top_k=10, num_tokens=2, use_bias=True),
        ),
        (
            True,
            True,
            True,
            True,
            True,
            True,
            dict(hidden_size=512, inter_size=512, num_experts=512, top_k=10, num_tokens=1, use_bias=True),
        ),
        (
            True,
            True,
            True,
            True,
            True,
            True,
            dict(hidden_size=1568, inter_size=544, num_experts=12, top_k=6, num_tokens=1, use_bias=True),
        ),
        (
            True,
            True,
            True,
            True,
            True,
            True,
            dict(
                hidden_size=1568,
                inter_size=544,
                num_experts=12,
                top_k=6,
                num_tokens=1,
                use_bias=True,
                global_scale=3.90 / E4M3_MAX,
            ),
        ),
        (
            True,
            False,
            True,
            True,
            True,
            False,
            dict(
                hidden_size=1568,
                inter_size=544,
                num_experts=12,
                top_k=6,
                num_tokens=1,
                use_bias=True,
                fc1_global_scale=3.90 / E4M3_MAX,
                fc2_global_scale=4.10 / E4M3_MAX,
            ),
        ),
        (
            False,
            False,
            True,
            True,
            False,
            False,
            dict(
                hidden_size=1568,
                inter_size=544,
                num_experts=12,
                top_k=6,
                num_tokens=1,
                use_bias=True,
                global_scale=4.10 / E4M3_MAX,
            ),
        ),
        (
            False,
            False,
            False,
            False,
            True,
            True,
            dict(hidden_size=528, inter_size=656, num_experts=16, top_k=10, num_tokens=6, use_bias=True),
        ),
    )

    _DECODE_GEMV_RUNNER_SCRIPT = """
import base64, json, sys
import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile
from test_qmoe_nvfp4_cuda import TestQMoENVFP4, device

test = TestQMoENVFP4()
onnx_dtype = int(sys.argv[1])
with profile(activities=[ProfilerActivity.CUDA]) as probe_prof:
    _ = torch.zeros(16, device=device) + 1
    torch.cuda.synchronize()
cupti_available = any(e.device_type == DeviceType.CUDA for e in probe_prof.events())
print("DECODE_GEMV_CUPTI", "1" if cupti_available else "0", sep="\\t", flush=True)
for idx, case in enumerate(json.loads(sys.argv[2])):
    print(f"DECODE_GEMV_CASE_BEGIN\\t{idx}", flush=True)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        out = test._run_nvfp4_moe_test(onnx_dtype=onnx_dtype, gemv_mode="1", offline_prepacked=True, **case)
    names = sorted({
        e.name for e in prof.events()
        if "MoeGemvFp4" in e.name or "MoeGemvTcNvfp4" in e.name or "FusedSoftmaxTopKMaps" in e.name
    })
    payload = base64.b64encode(out.view(torch.int16).cpu().numpy().tobytes()).decode()
    print("DECODE_GEMV_RESULT", str(idx), json.dumps(names), payload, sep="\\t", flush=True)
"""

    def _run_decode_gemv_subprocess(self, onnx_dtype, cases, decode_mode, native_scale=0, extra_env=None):
        env = dict(os.environ)
        env["ORT_FP4_GEMV_DECODE_KERNEL"] = str(decode_mode)
        if decode_mode == 0:
            env["ORT_FP4_GEMV_FUSED_ROUTE"] = "0"
            env["ORT_FP4_GEMV_PDL"] = "0"
            env["ORT_FP4_GEMV_FC1_PDL"] = "0"
        env["ORT_NVFP4_GEMV_NATIVE_SCALE"] = str(native_scale)
        env["ORT_ENABLE_QMOE_KERNEL_DEBUG_INFO"] = "1"
        env.pop("ORT_NVFP4_FC1_EXPERT_REUSE", None)
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            [sys.executable, "-c", self._DECODE_GEMV_RUNNER_SCRIPT, str(int(onnx_dtype)), json.dumps(cases)],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"ORT_FP4_GEMV_DECODE_KERNEL={decode_mode} ORT_NVFP4_GEMV_NATIVE_SCALE={native_scale} run failed:\n"
            f"{proc.stdout}\n{proc.stderr}",
        )
        cupti_available = False
        current_idx = None
        case_diags = {}
        results = {}
        for line in proc.stdout.splitlines():
            if line.startswith("DECODE_GEMV_CUPTI\t"):
                cupti_available = line.split("\t")[1] == "1"
            elif line.startswith("DECODE_GEMV_CASE_BEGIN\t"):
                current_idx = int(line.split("\t")[1])
            elif line.startswith("QMoE NVFP4 DecodeImageAvailable=") and current_idx is not None:
                fields = dict(item.split("=", 1) for item in line.split()[2:])
                case_diags[current_idx] = fields
            elif line.startswith("DECODE_GEMV_RESULT\t"):
                _, idx_str, names_json, payload = line.split("\t")
                results[int(idx_str)] = (json.loads(names_json), payload)
        self.assertEqual(len(results), len(cases), proc.stdout)
        self.assertEqual(len(case_diags), len(cases), proc.stdout)
        return cupti_available, [(case_diags[i], results[i][0], results[i][1]) for i in range(len(cases))]

    def _assert_fc1_fc2_gemv_dispatch(
        self,
        case,
        diag,
        kernels,
        cupti_available,
        expected_fc1_scale_ok,
        expected_fc2_scale_ok,
        expected_fc1_decode,
        expected_fc2_decode,
    ):
        self.assertEqual(diag.get("FC1ScaleEligible"), "1" if expected_fc1_scale_ok else "0", (case, diag))
        self.assertEqual(diag.get("FC2ScaleEligible"), "1" if expected_fc2_scale_ok else "0", (case, diag))
        self.assertEqual(diag.get("FC1Kernel"), "decode" if expected_fc1_decode else "kpacked", (case, diag))
        self.assertEqual(diag.get("FC2Kernel"), "decode" if expected_fc2_decode else "kpacked", (case, diag))
        if not cupti_available:
            return
        self.assertTrue(kernels, f"CUPTI is available but no MoeGemvFp4 kernel events were recorded for {case}")
        fc1_decode = any(re.search(r"MoeGemvFp4DecodeKernel<[^,>]+,\s*true\b", name) for name in kernels)
        fc1_kpacked = any(re.search(r"MoeGemvFp4RawKPackedKernel<[^,>]+,\s*true\b", name) for name in kernels)
        fc2_decode = any(re.search(r"MoeGemvFp4DecodeKernel<[^,>]+,\s*false\b", name) for name in kernels)
        fc2_kpacked = any(re.search(r"MoeGemvFp4RawKPackedKernel<[^,>]+,\s*false\b", name) for name in kernels)
        self.assertEqual(fc1_decode, expected_fc1_decode, (case, kernels))
        self.assertEqual(fc1_kpacked, not expected_fc1_decode, (case, kernels))
        self.assertEqual(fc2_decode, expected_fc2_decode, (case, kernels))
        self.assertEqual(fc2_kpacked, not expected_fc2_decode, (case, kernels))

    @parameterized.expand([(TensorProto.FLOAT16,), (TensorProto.BFLOAT16,)])
    def test_nvfp4_offline_row_major_decode_gemv_bit_exact(self, onnx_dtype):
        # The decode GEMV reproduces MoeGemvFp4RawKPackedKernel's summation order, so the QMoE output must be
        # bit-identical across ORT_FP4_GEMV_DECODE_KERNEL=0 (opt-out), 1 (default measured SM90 envelope with
        # per-projection scale eligibility), and 2 (opt-in full SM90+ envelope including generic scale decode).
        self._skip_if_no_fp4()
        cases = [{"use_swiglu": True, "input_scale": 0.1, **spec[-1]} for spec in self._DECODE_GEMV_CASES]
        optout_cupti, optout_runs = self._run_decode_gemv_subprocess(onnx_dtype, cases, decode_mode=0)
        default_cupti, default_runs = self._run_decode_gemv_subprocess(onnx_dtype, cases, decode_mode=1)
        native_cupti, native_runs = self._run_decode_gemv_subprocess(onnx_dtype, cases, decode_mode=1, native_scale=1)
        optin_cupti, optin_runs = self._run_decode_gemv_subprocess(onnx_dtype, cases, decode_mode=2)

        sm = _cuda_sm()
        for (
            (def_fc1, def_fc2, optin_fc1, optin_fc2, fc1_scale_ok, fc2_scale_ok, _),
            case,
            (optout_diag, optout_kernels, optout_payload),
            (default_diag, default_kernels, default_payload),
            (native_diag, native_kernels, native_payload),
            (optin_diag, optin_kernels, optin_payload),
        ) in zip(self._DECODE_GEMV_CASES, cases, optout_runs, default_runs, native_runs, optin_runs, strict=True):
            decode_image_available = default_diag.get("DecodeImageAvailable") == "1"
            self.assertEqual(optout_diag.get("DecodeImageAvailable") == "1", decode_image_available, case)
            self.assertEqual(native_diag.get("DecodeImageAvailable") == "1", decode_image_available, case)
            self.assertEqual(optin_diag.get("DecodeImageAvailable") == "1", decode_image_available, case)
            if sm < 90:
                self.assertFalse(decode_image_available, (case, default_diag))

            self._assert_fc1_fc2_gemv_dispatch(
                case, optout_diag, optout_kernels, optout_cupti, fc1_scale_ok, fc2_scale_ok, False, False
            )
            can_decode_default = sm == 90 and decode_image_available
            self._assert_fc1_fc2_gemv_dispatch(
                case,
                default_diag,
                default_kernels,
                default_cupti,
                fc1_scale_ok,
                fc2_scale_ok,
                def_fc1 and can_decode_default,
                def_fc2 and can_decode_default,
            )
            native_fc1_decode = (
                def_fc1
                and can_decode_default
                and not (onnx_dtype == TensorProto.FLOAT16 and case["hidden_size"] <= 1024)
            )
            native_fc2_decode = (
                def_fc2
                and can_decode_default
                and not (onnx_dtype == TensorProto.FLOAT16 and case["inter_size"] <= 1024)
            )
            self._assert_fc1_fc2_gemv_dispatch(
                case,
                native_diag,
                native_kernels,
                native_cupti,
                fc1_scale_ok,
                fc2_scale_ok,
                native_fc1_decode,
                native_fc2_decode,
            )
            can_decode_optin = sm >= 90 and decode_image_available
            self._assert_fc1_fc2_gemv_dispatch(
                case,
                optin_diag,
                optin_kernels,
                optin_cupti,
                fc1_scale_ok,
                fc2_scale_ok,
                optin_fc1 and can_decode_optin,
                optin_fc2 and can_decode_optin,
            )

            expected = torch.frombuffer(bytearray(base64.b64decode(optout_payload)), dtype=torch.int16)
            default_out = torch.frombuffer(bytearray(base64.b64decode(default_payload)), dtype=torch.int16)
            native_out = torch.frombuffer(bytearray(base64.b64decode(native_payload)), dtype=torch.int16)
            optin_out = torch.frombuffer(bytearray(base64.b64decode(optin_payload)), dtype=torch.int16)
            self.assertTrue(
                torch.equal(default_out, expected),
                f"default decode GEMV output differs bitwise from the KPacked kernel for {case}",
            )
            self.assertTrue(
                torch.equal(native_out, expected),
                f"combined native-scale decode GEMV output differs bitwise from the KPacked kernel for {case}",
            )
            self.assertTrue(
                torch.equal(optin_out, expected),
                f"opt-in decode GEMV output differs bitwise from the KPacked kernel for {case}",
            )

    def test_nvfp4_offline_row_major_gemv_persistent(self):
        # BF16 projections whose inputs are a multiple of 512, with 16 to 64 routes. The persistent kernel walks the work
        # items of the other tensor-core kernel with the same arithmetic, so the output bits agree.
        self._skip_if_no_fp4()
        shape = dict(hidden_size=2048, inter_size=512, use_swiglu=True, input_scale=0.1)
        cases = [
            dict(shape, num_experts=16, top_k=8, num_tokens=num_tokens, use_bias=use_bias)
            for num_tokens in (2, 5, 8)
            for use_bias in (False, True)
        ]
        # Every token takes all four experts, which gives an expert 15 routes: a chunk of eight and one of seven.
        cases.append(dict(shape, num_experts=4, top_k=4, num_tokens=15, use_bias=True))
        runs = {
            persistent: self._run_decode_gemv_subprocess(
                TensorProto.BFLOAT16, cases, decode_mode=1, extra_env={"ORT_NVFP4_TC_PERSISTENT": persistent}
            )
            for persistent in ("1", "0")
        }
        cupti_available = runs["1"][0] and runs["0"][0]
        for case, (_, kernels, output), (_, other_kernels, other_output) in zip(
            cases, runs["1"][1], runs["0"][1], strict=True
        ):
            with self.subTest(**case):
                if cupti_available:
                    if not any("MoeGemvTcNvfp4RowMajorKernel" in name for name in other_kernels):
                        self.skipTest("the build has no tensor-core NVFP4 kernel for this device")
                    self.assertFalse(any("MoeGemvTcNvfp4PersistentKernel" in name for name in other_kernels))
                    # FC1 and FC2. The profiler can report mangled names.
                    for fused_swiglu in (r"(<\s*true\b|ILb1E)", r"(<\s*false\b|ILb0E)"):
                        pattern = "MoeGemvTcNvfp4PersistentKernel" + fused_swiglu
                        self.assertTrue(any(re.search(pattern, name) for name in kernels), kernels)
                self.assertEqual(output, other_output)
        if not cupti_available:
            self.skipTest("CUPTI is unavailable, so the test cannot verify that the persistent kernel ran")

    def test_nvfp4_offline_row_major_gemv_persistent_pdl(self):
        # Programmatic dependent launch only lets a kernel start before its predecessor ends, so the output bits agree
        # with those of plain launches. The first case loads the kernels, which keeps them apart; in the next ones they
        # overlap. The inputs change from case to case, so a kernel that reads too early finds other values in the
        # scratch buffers.
        if _cuda_sm() < 90:
            self.skipTest("programmatic dependent launch requires SM90+")
        shape = dict(inter_size=512, top_k=8, use_swiglu=True, use_bias=False)
        cases = [
            dict(shape, hidden_size=2048, num_experts=16, num_tokens=num_tokens, input_scale=input_scale)
            for input_scale in (0.1, 0.05, 0.2)
            for num_tokens in (2, 5, 8)
        ]
        # FC1 is launched this way only behind the fused routing kernel, which needs 256 or 512 experts.
        cases.append(dict(shape, hidden_size=512, num_experts=256, num_tokens=8, input_scale=0.1))
        runs = {
            pdl: self._run_decode_gemv_subprocess(
                TensorProto.BFLOAT16,
                cases,
                decode_mode=1,
                extra_env={
                    "ORT_NVFP4_TC_PERSISTENT": "1",
                    "ORT_FP4_GEMV_FUSED_ROUTE": "1",
                    "ORT_FP4_GEMV_PDL": pdl,
                    "ORT_FP4_GEMV_FC1_PDL": pdl,
                    # A kernel that expands the inputs between routing and FC1 would keep FC1 from starting early.
                    "ORT_DISABLE_FP4_GEMV_SKIP_EXPAND": "0",
                },
            )
            for pdl in ("1", "0")
        }
        cupti_available = runs["1"][0] and runs["0"][0]
        for case, (_, kernels, output), (_, serial_kernels, serial_output) in zip(
            cases, runs["1"][1], runs["0"][1], strict=True
        ):
            with self.subTest(**case):
                if cupti_available:
                    if not any("MoeGemvTcNvfp4" in name for name in kernels):
                        self.skipTest("the build has no tensor-core NVFP4 kernel for this device")
                    self.assertEqual(kernels, serial_kernels)
                    # FC1 and FC2. The profiler can report mangled names.
                    for fused_swiglu in (r"(<\s*true\b|ILb1E)", r"(<\s*false\b|ILb0E)"):
                        pattern = "MoeGemvTcNvfp4PersistentKernel" + fused_swiglu
                        self.assertTrue(any(re.search(pattern, name) for name in kernels), kernels)
                self.assertEqual(output, serial_output)
                if (
                    cupti_available
                    and case["num_experts"] == 256
                    and not any("FusedSoftmaxTopKMaps256Kernel" in name for name in kernels)
                ):
                    self.skipTest("the build has no fused routing kernel for this device, so FC1 could not start early")
        if not cupti_available:
            self.skipTest("CUPTI is unavailable, so the test cannot verify that the persistent kernel ran")

    @parameterized.expand([(TensorProto.FLOAT16,), (TensorProto.BFLOAT16,)])
    def test_nvfp4_offline_row_major_decode_gemv_fc1_pdl(self, onnx_dtype):
        self._skip_if_no_fp4()
        base_case = dict(
            hidden_size=512,
            inter_size=512,
            num_experts=512,
            top_k=2,
            num_tokens=2,
            use_bias=False,
            use_swiglu=True,
            input_scale=0.1,
        )
        base_case_256 = dict(
            hidden_size=512,
            inter_size=512,
            num_experts=256,
            top_k=8,
            num_tokens=8,
            use_bias=False,
            use_swiglu=True,
            input_scale=0.1,
        )
        cases = [
            {**base_case, "enable_cuda_graph": False},
            {**base_case, "enable_cuda_graph": True},
            *[
                {
                    **base_case_256,
                    "top_k": top_k,
                    "num_tokens": num_tokens,
                    "enable_cuda_graph": enable_cuda_graph,
                }
                for top_k in (1, 2, 4, 6, 8)
                for num_tokens in (1, 8)
                for enable_cuda_graph in (False, True)
            ],
        ]
        _, baseline_runs = self._run_decode_gemv_subprocess(onnx_dtype, cases, decode_mode=0)
        pdl_cupti, pdl_runs = self._run_decode_gemv_subprocess(
            onnx_dtype,
            cases,
            decode_mode=1,
            extra_env={
                "ORT_FP4_GEMV_FUSED_ROUTE": "1",
                "ORT_FP4_GEMV_PDL": "1",
                "ORT_FP4_GEMV_FC1_PDL": "1",
                "ORT_DISABLE_FP4_GEMV_SKIP_EXPAND": "0",
            },
        )
        sm = _cuda_sm()
        for case, (_, _, baseline_payload), (pdl_diag, pdl_kernels, pdl_payload) in zip(
            cases, baseline_runs, pdl_runs, strict=True
        ):
            decode_image_available = pdl_diag.get("DecodeImageAvailable") == "1"
            can_decode_default = sm == 90 and decode_image_available
            self._assert_fc1_fc2_gemv_dispatch(
                case,
                pdl_diag,
                pdl_kernels,
                pdl_cupti,
                True,
                True,
                can_decode_default,
                can_decode_default,
            )
            if pdl_cupti and sm >= 90 and decode_image_available and not case["enable_cuda_graph"]:
                expected_route_kernel = (
                    "FusedSoftmaxTopKMaps256Kernel" if case["num_experts"] == 256 else "FusedSoftmaxTopKMapsKernel"
                )
                self.assertTrue(
                    any(expected_route_kernel in name for name in pdl_kernels),
                    (case, pdl_kernels),
                )
            expected = torch.frombuffer(bytearray(base64.b64decode(baseline_payload)), dtype=torch.int16)
            actual = torch.frombuffer(bytearray(base64.b64decode(pdl_payload)), dtype=torch.int16)
            self.assertTrue(
                torch.equal(actual, expected),
                f"FC1 PDL decode GEMV output differs bitwise from serialized baseline for {case}",
            )

    def test_nvfp4_fp16_prepacking_disabled_uses_raw_fallback(self):
        self._run_nvfp4_moe_test(
            hidden_size=64,
            inter_size=64,
            num_experts=4,
            top_k=2,
            num_tokens=4,
            onnx_dtype=TensorProto.FLOAT16,
            gemv_mode="1",
            disable_prepacking=True,
        )

    @parameterized.expand(
        [
            (TensorProto.FLOAT16, 2),
            (TensorProto.BFLOAT16, 2),
            (TensorProto.FLOAT16, 3),
        ]
    )
    def test_nvfp4_gemv_mtp_swiglu(self, onnx_dtype, num_tokens):
        self._run_nvfp4_moe_test(
            hidden_size=512,
            inter_size=512,
            num_experts=8,
            top_k=8,
            num_tokens=num_tokens,
            onnx_dtype=onnx_dtype,
            use_swiglu=True,
            gemv_mode="1",
        )

    def test_nvfp4_fp16_gemv_mtp_fallback_swiglu(self):
        self._run_nvfp4_moe_test(
            hidden_size=512,
            inter_size=512,
            num_experts=8,
            top_k=8,
            num_tokens=3,
            onnx_dtype=TensorProto.FLOAT16,
            use_swiglu=True,
            gemv_mode="0",
        )

    def test_nvfp4_fp16_gemv_expanded_rows_at_window_limit(self):
        # 8 tokens x top_k 8 = 64 expanded rows, exactly kMaxProfiledExpandedRowsFp4, so this
        # is the largest shape is_moe_gemv_fp4_supported still accepts onto the GEMV path.
        self._run_nvfp4_moe_test(
            hidden_size=512,
            inter_size=512,
            num_experts=8,
            top_k=8,
            num_tokens=8,
            onnx_dtype=TensorProto.FLOAT16,
            use_swiglu=True,
            gemv_mode="1",
        )

    def test_nvfp4_fp16_gemv_expanded_rows_above_window_limit(self):
        # 9 tokens x top_k 8 = 72 > kMaxProfiledExpandedRowsFp4, so the GEMV path is rejected
        # even with gemv_mode="1". Both sessions must dequantize the retained raw initializer;
        # compare them to the Torch reference and directly to each other.
        shape = dict(
            hidden_size=512,
            inter_size=512,
            num_experts=8,
            top_k=8,
            num_tokens=9,
            onnx_dtype=TensorProto.FLOAT16,
            use_swiglu=True,
        )
        enabled_fallback = self._run_nvfp4_moe_test(**shape, gemv_mode="1")
        raw_fallback = self._run_nvfp4_moe_test(**shape, gemv_mode="0")
        max_diff = (enabled_fallback.float() - raw_fallback.float()).abs().max().item()
        self.assertLess(
            max_diff,
            0.12,
            f"NVFP4 enabled fallback diverged from raw-layout fallback: max_diff={max_diff:.6f}",
        )

    def test_nvfp4_fp16_gemv_long_k_tiling(self):
        # Two gaps in one case.
        # (a) Tiling: every other GEMV test uses k = 512 < kDefaultCtaK (StepK 8 * 128 threads),
        #     which only exercises the "idle threads" clause of Fp4MoeGemvDefaultConfig. k = 1024
        #     reaches the second clause, where the choice is driven by blocks-per-SM instead; 64
        #     expanded rows keep the grid large enough to actually take the 64-thread branch.
        # (b) Accumulation order: the GEMV keeps even-k and odd-k partial sums apart until the
        #     epilogue, so it does not sum a column in the same order as the dequant fallback.
        #     Comparing the two ORT outputs directly at twice the K of the other parity test
        #     bounds that reordering drift where it has the most terms to cancel against.
        shape = dict(
            hidden_size=1024,
            inter_size=1024,
            num_experts=8,
            top_k=8,
            num_tokens=8,
            onnx_dtype=TensorProto.FLOAT16,
            use_swiglu=True,
        )
        gemv_out = self._run_nvfp4_moe_test(**shape, gemv_mode="1")
        fallback_out = self._run_nvfp4_moe_test(**shape, gemv_mode="0")
        max_diff = (gemv_out.float() - fallback_out.float()).abs().max().item()
        print(f"NVFP4 GEMV-vs-fallback parity (k=1024): FP16 SwiGLU max_diff={max_diff:.6f}")
        self.assertLess(
            max_diff,
            0.12,
            f"NVFP4 fused GEMV diverged from dequant fallback at k=1024: max_diff={max_diff:.6f}",
        )

    def test_nvfp4_gemv_default_tiling_optout(self):
        # ORT_FP4_GEMV_DEFAULT_TILING=0 restores the fixed kDefault tiling. The kernel latches
        # it in a function-local static on first use, so it can only be exercised in a fresh
        # process; re-run one GEMV test there with the opt-out set.
        self._skip_if_no_fp4()
        env = dict(os.environ)
        env["ORT_FP4_GEMV_DEFAULT_TILING"] = "0"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "unittest",
                "-v",
                f"{os.path.splitext(os.path.basename(__file__))[0]}.TestQMoENVFP4.test_nvfp4_fp16_gemv_long_k_tiling",
            ],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"ORT_FP4_GEMV_DEFAULT_TILING=0 run failed:\n{proc.stdout}\n{proc.stderr}",
        )

    @parameterized.expand(
        [
            (TensorProto.FLOAT16,),
            (TensorProto.BFLOAT16,),
        ]
    )
    def test_nvfp4_gemv_skip_expand_parity(self, onnx_dtype):
        router_logits = [
            [0.1, 3.0, -2.0, 1.0, -3.0, 2.0, -4.0, 4.0],
            [3.0, -4.0, 4.0, -3.0, -2.0, -1.0, 1.0, 2.0],
            [-4.0, 1.0, 3.0, -3.0, 2.0, 4.0, -2.0, -1.0],
        ]
        shape = dict(
            hidden_size=512,
            inter_size=512,
            num_experts=8,
            top_k=4,
            num_tokens=3,
            onnx_dtype=onnx_dtype,
            use_swiglu=True,
            gemv_mode="1",
            router_logits_override=router_logits,
        )
        env_name = "ORT_DISABLE_FP4_GEMV_SKIP_EXPAND"
        previous_value = os.environ.get(env_name)
        try:
            os.environ[env_name] = "1"
            expanded_output = self._run_nvfp4_moe_test(**shape)
            os.environ[env_name] = "0"
            skip_expand_output = self._run_nvfp4_moe_test(**shape)
        finally:
            if previous_value is None:
                os.environ.pop(env_name, None)
            else:
                os.environ[env_name] = previous_value

        # Each helper call has already checked its output against the dequantized PyTorch
        # reference. Exact equality here isolates the activation-row addressing difference.
        self.assertTrue(
            torch.equal(expanded_output, skip_expand_output),
            "FP4 GEMV skip-expand output differs from the expanded-activation path",
        )

    def test_nvfp4_fp16_gemv_vs_fallback_parity(self):
        # Dispatch-equivalence regression: run the identical decode-shaped NVFP4 case twice — once
        # forcing the fused FP4 GEMV path (ORT_ENABLE_FP4_GEMV=1) and once forcing the dequant
        # fallback (ORT_ENABLE_FP4_GEMV=0) — and compare the two ORT outputs directly. Both runs use
        # the same fixed seed (42) inside _run_nvfp4_moe_test, so the weights and inputs are
        # identical and any difference is purely the GEMV-vs-fallback dispatch. This distinguishes
        # "both paths drifted from the reference" from "the GEMV path diverged from the fallback".
        shape = dict(
            hidden_size=512,
            inter_size=512,
            num_experts=4,
            top_k=2,
            num_tokens=2,
            onnx_dtype=TensorProto.FLOAT16,
            use_swiglu=True,
        )
        gemv_out = self._run_nvfp4_moe_test(**shape, gemv_mode="1")
        fallback_out = self._run_nvfp4_moe_test(**shape, gemv_mode="0")
        max_diff = (gemv_out.float() - fallback_out.float()).abs().max().item()
        print(f"NVFP4 GEMV-vs-fallback parity: FP16 SwiGLU max_diff={max_diff:.6f}")
        self.assertLess(
            max_diff,
            0.12,
            f"NVFP4 fused GEMV diverged from dequant fallback: max_diff={max_diff:.6f}",
        )


@pytest.mark.skipif(not torch.cuda.is_available() or not has_fp4_qmoe, reason="CUDA NVFP4 QMoE required")
@pytest.mark.parametrize("onnx_dtype", [TensorProto.FLOAT16, TensorProto.BFLOAT16])
def test_nvfp4_prompt_profiles_the_types_it_multiplies(onnx_dtype, capfd, monkeypatch):
    # The tactic profiler sizes its buffers by these types. The native runner quantizes the activations to NVFP4 as well;
    # the other devices dequantize the weights to the activation type.
    monkeypatch.setenv("ORT_ENABLE_QMOE_KERNEL_DEBUG_INFO", "1")
    monkeypatch.delenv("ORT_FORCE_DETERMINISTIC_MOE", raising=False)
    num_tokens = 64
    TestQMoENVFP4()._run_nvfp4_moe_test(
        hidden_size=64,
        inter_size=64,
        num_experts=4,
        top_k=2,
        num_tokens=num_tokens,
        onnx_dtype=onnx_dtype,
        use_swiglu=True,
    )
    diagnostics = capfd.readouterr().out
    assert "Route=grouped_moe" in diagnostics
    profiled = "fp16" if onnx_dtype == TensorProto.FLOAT16 else "bf16"
    if _routes_native_fp4_prefill(num_tokens):
        profiled = "fp4"
    gemms = re.findall(r"dtype=(\w+) wtype=(\w+) gemm_type=(\d)", diagnostics)
    assert gemms == [(profiled, profiled, "0"), (profiled, profiled, "1")]


@pytest.mark.skipif(not torch.cuda.is_available() or not has_fp4_qmoe, reason="CUDA NVFP4 QMoE required")
@pytest.mark.parametrize("onnx_dtype", [TensorProto.FLOAT16, TensorProto.BFLOAT16])
@pytest.mark.parametrize("num_tokens", list(range(1, 10)))
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("row_tile_size", [0, 2])
def test_nvfp4_kpacked_mtp_window(onnx_dtype, num_tokens, use_bias, row_tile_size, capfd, monkeypatch):
    monkeypatch.setenv("ORT_ENABLE_QMOE_KERNEL_DEBUG_INFO", "1")
    monkeypatch.setenv("ORT_FP4_PREFILL_MIN_TOKENS", "32")
    shape = dict(
        hidden_size=528,
        inter_size=656,
        num_experts=16,
        top_k=10,
        num_tokens=num_tokens,
        onnx_dtype=onnx_dtype,
        use_swiglu=True,
        use_bias=use_bias,
        row_tile_size=row_tile_size,
        offline_prepacked=True,
        input_scale=0.1,
    )
    packed = TestQMoENVFP4()._run_nvfp4_moe_test(**shape, gemv_mode="1", enable_cuda_graph=num_tokens == 8)
    diagnostics = capfd.readouterr().out
    if num_tokens <= 8:
        assert "Route=fp4_gemv_raw" in diagnostics
        assert "DequantWeightBytes=" not in diagnostics
    else:
        assert "Route=grouped_moe" in diagnostics
        assert "DequantWeightBytes=" in diagnostics
    fallback = TestQMoENVFP4()._run_nvfp4_moe_test(**shape, gemv_mode="0")
    tolerance = 0.03 if onnx_dtype == TensorProto.BFLOAT16 else 0.005
    torch.testing.assert_close(packed, fallback, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available() or not has_fp4_qmoe, reason="CUDA NVFP4 QMoE required")
@pytest.mark.parametrize("onnx_dtype", [TensorProto.FLOAT16, TensorProto.BFLOAT16])
@pytest.mark.parametrize("use_swiglu", [False, True])
@pytest.mark.parametrize("row_tile_size", [0, 2])
@pytest.mark.parametrize("disable_prepacking", [False, True])
def test_nvfp4_compact_routing_and_bias(onnx_dtype, use_swiglu, row_tile_size, disable_prepacking):
    selected_experts = [(30, 7), (1, 23), (1, 23), (30, 7), (0, 24), (30, 7), (28, 2)]
    logits = numpy.full((len(selected_experts), 32), -20.0, dtype=numpy.float32)
    for row, selected in enumerate(selected_experts):
        logits[row, selected[0]] = 8.0
        logits[row, selected[1]] = 7.0
    TestQMoENVFP4()._run_nvfp4_moe_test(
        hidden_size=64,
        inter_size=64,
        num_experts=32,
        top_k=2,
        num_tokens=len(selected_experts),
        onnx_dtype=onnx_dtype,
        use_swiglu=use_swiglu,
        gemv_mode="0",
        row_tile_size=row_tile_size,
        disable_prepacking=disable_prepacking,
        use_bias=True,
        router_logits_override=logits,
    )


# A shape that the fused NVFP4 prompt kernel supports.
FUSED_HIDDEN_SIZE, FUSED_INTER_SIZE, FUSED_TOP_K = 2048, 512, 8
# How many of 65 tokens each expert gets. The kernel cuts them into tiles of 64 and computes a tile of up to 32 at half the
# width: these experts have no tile, a partial or a full tile of either width, or a second tile with a single token.
PARTIAL_TILE_ROUTES = [0, 1, 31, 32, 33, 36, 63, 64, 65, 65, 65, 65]


def _create_fused_prefill_model(onnx_dtype, weights_prepacked, num_experts, generator, overflow=False):
    """With `overflow`, FC1 of expert 0 turns a token whose values are all 12 into gates of -88 and infinite linear parts."""
    hidden_size, inter_size = FUSED_HIDDEN_SIZE, FUSED_INTER_SIZE

    def random_bytes(low, high, *shape):
        return torch.randint(low, high, shape, device=device, dtype=torch.uint8, generator=generator)

    fc1_weights = random_bytes(0, 256, num_experts, hidden_size, inter_size)
    fc1_block_scales = random_bytes(0x20, 0x48, num_experts, 2 * inter_size, hidden_size // 16)
    fc1_global_scale = torch.linspace(0.5, 1.5, num_experts) * 1e-2
    if overflow:
        # Weights times 512 and block scales: 341 x -1, -1.5 and otherwise -2 with 1 (gate), 6 with 448 (linear part).
        assert weights_prepacked == 1 and onnx_dtype == TensorProto.FLOAT16
        gate = torch.full((hidden_size,), 12, device=device, dtype=torch.uint8)
        gate[:341] = 10
        gate[341] = 11
        rows = fc1_weights[0].view(2 * inter_size, hidden_size // 2)
        rows[0::2] = gate[0::2] | (gate[1::2] << 4)
        rows[1::2] = 0x77
        fc1_block_scales[0, 0::2] = 0x38
        fc1_block_scales[0, 1::2] = 0x7E
        fc1_global_scale[0] = 1 / 512

    return create_nvfp4_moe_onnx_graph(
        num_tokens="tokens",
        hidden_size=hidden_size,
        inter_size=inter_size,
        num_experts=num_experts,
        top_k=FUSED_TOP_K,
        onnx_dtype=onnx_dtype,
        fc1_weights=fc1_weights,
        fc2_weights=random_bytes(0, 256, num_experts, inter_size, hidden_size // 2),
        fc1_block_scales=fc1_block_scales,
        fc1_global_scale=fc1_global_scale,
        fc2_block_scales=random_bytes(0x20, 0x48, num_experts, hidden_size, inter_size // 16),
        fc2_global_scale=torch.linspace(1.5, 0.5, num_experts) * 1e-2,
        use_swiglu=True,
        weights_prepacked=weights_prepacked,
        plain_swiglu=True,
    )


def _logits_for_routes(routes_per_expert, num_tokens, generator):
    """Router logits that select expert e for exactly routes_per_expert[e] of the tokens."""
    num_experts = len(routes_per_expert)
    counts = torch.tensor(routes_per_expert, device=device)
    experts = torch.repeat_interleave(torch.arange(num_experts, device=device), counts)
    tokens = torch.arange(len(experts), device=device) % num_tokens
    logits = torch.full((num_tokens, num_experts), -20.0, device=device)
    logits[tokens, experts] = torch.rand(len(experts), device=device, generator=generator)
    selected = logits.topk(FUSED_TOP_K).indices.flatten()
    assert torch.bincount(selected, minlength=num_experts).tolist() == routes_per_expert
    return logits


def _check_fused_prefill(
    capfd, monkeypatch, onnx_dtype, weights_prepacked, num_experts, runs, overflow=False, routes_per_expert=None
):
    """The fused kernel rounds where the grouped GEMM path rounds, so the outputs are the same bits. `runs` holds pairs of
    row count and row tile size."""
    monkeypatch.setenv("ORT_ENABLE_QMOE_KERNEL_DEBUG_INFO", "1")
    monkeypatch.delenv("ORT_FORCE_DETERMINISTIC_MOE", raising=False)
    hidden_size = FUSED_HIDDEN_SIZE
    torch_dtype = torch.float16 if onnx_dtype == TensorProto.FLOAT16 else torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(5)
    model = _create_fused_prefill_model(onnx_dtype, weights_prepacked, num_experts, generator, overflow)
    max_tokens = max(num_tokens for num_tokens, _ in runs)
    inputs = torch.randn(max_tokens, hidden_size, device=device, generator=generator)
    inputs *= torch.exp(torch.randn(max_tokens, 1, device=device, generator=generator))
    inputs[5] = 0
    # The slope sends most tokens to the first experts and only a few to the last ones: experts span several tiles, less
    # than half a tile, or nothing.
    logits = torch.randn(max_tokens, num_experts, device=device, generator=generator)
    logits -= torch.linspace(0, 6, num_experts, device=device)
    if overflow:
        inputs[7] = 12
        logits[7, 0] = 20
    if routes_per_expert is not None:
        logits = _logits_for_routes(routes_per_expert, max_tokens, generator)
    inputs, logits = inputs.to(torch_dtype), logits.to(torch_dtype)

    def run(fused, num_tokens, row_tile_size, input_offset=0):
        monkeypatch.setenv("ORT_ENABLE_NVFP4_FUSED_PREFILL", "1" if fused else "0")
        options = onnxruntime.SessionOptions()
        options.add_session_config_entry("ep.cuda.qmoe_row_tile_size", str(row_tile_size))
        session = onnxruntime.InferenceSession(
            model, options, providers=[resolve_cuda_plugin_ep("CUDAExecutionProvider")]
        )
        output = torch.zeros(num_tokens, hidden_size, device=device, dtype=torch_dtype)
        shifted = torch.zeros(num_tokens * hidden_size + input_offset, device=device, dtype=torch_dtype)
        shifted[input_offset:] = inputs[:num_tokens].flatten()
        binding = session.io_binding()
        for name, tensor, pointer in (
            ("input", inputs[:num_tokens], shifted[input_offset:].data_ptr()),
            ("router_probs", logits[:num_tokens], logits.data_ptr()),
        ):
            binding.bind_input(name, "cuda", 0, onnx_dtype, tensor.shape, pointer)
        binding.bind_output("output", "cuda", 0, onnx_dtype, output.shape, output.data_ptr())
        torch.cuda.synchronize()
        session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        route = re.search(r"Route=(\w+)", capfd.readouterr().out).group(1)
        assert route == ("nvfp4_fused_prefill" if fused and input_offset == 0 else "grouped_moe")
        return output

    for num_tokens, row_tile_size in runs:
        fused = run(True, num_tokens, row_tile_size)
        assert fused.abs().max() > 0 and (overflow or torch.isfinite(fused).all())
        grouped = run(False, num_tokens, row_tile_size)
        assert torch.equal(fused.view(torch.int16), grouped.view(torch.int16)), (num_tokens, row_tile_size)
    # The fused kernel loads 16 bytes of the input at once, so an input at an element offset takes the grouped GEMM.
    assert torch.equal(run(True, 64, 0, input_offset=2).view(torch.int16), run(False, 64, 0).view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available() or not has_fp4_qmoe, reason="CUDA NVFP4 QMoE required")
@pytest.mark.skipif(_cuda_sm() not in (120, 121), reason="The NVFP4 prompt kernels require SM120 or SM121")
@pytest.mark.parametrize("onnx_dtype", [TensorProto.FLOAT16, TensorProto.BFLOAT16])
@pytest.mark.parametrize("weights_prepacked", [0, 1])
def test_nvfp4_fused_prefill_matches_grouped_gemm(onnx_dtype, weights_prepacked, capfd, monkeypatch):
    # The grouped runs also tune their tactic for this shape.
    _check_fused_prefill(capfd, monkeypatch, onnx_dtype, weights_prepacked, 64, ((64, 0), (700, 0), (300, 128)))


@pytest.mark.skipif(not torch.cuda.is_available() or not has_fp4_qmoe, reason="CUDA NVFP4 QMoE required")
@pytest.mark.skipif(_cuda_sm() not in (120, 121), reason="The NVFP4 prompt kernels require SM120 or SM121")
def test_nvfp4_fused_prefill_with_many_experts_and_rows(capfd, monkeypatch):
    _check_fused_prefill(capfd, monkeypatch, TensorProto.BFLOAT16, 1, 256, ((8192, 0),))


@pytest.mark.skipif(not torch.cuda.is_available() or not has_fp4_qmoe, reason="CUDA NVFP4 QMoE required")
@pytest.mark.skipif(_cuda_sm() not in (120, 121), reason="The NVFP4 prompt kernels require SM120 or SM121")
def test_nvfp4_fused_prefill_with_overflowing_fc1(capfd, monkeypatch):
    _check_fused_prefill(capfd, monkeypatch, TensorProto.FLOAT16, 1, 16, ((64, 0),), overflow=True)


@pytest.mark.skipif(not torch.cuda.is_available() or not has_fp4_qmoe, reason="CUDA NVFP4 QMoE required")
@pytest.mark.skipif(_cuda_sm() not in (120, 121), reason="The NVFP4 prompt kernels require SM120 or SM121")
@pytest.mark.parametrize("onnx_dtype", [TensorProto.FLOAT16, TensorProto.BFLOAT16])
def test_nvfp4_fused_prefill_with_partial_tiles(onnx_dtype, capfd, monkeypatch):
    num_experts = len(PARTIAL_TILE_ROUTES)
    _check_fused_prefill(
        capfd, monkeypatch, onnx_dtype, 1, num_experts, ((65, 0),), routes_per_expert=PARTIAL_TILE_ROUTES
    )


@pytest.mark.skipif(not torch.cuda.is_available() or not has_fp4_qmoe, reason="CUDA NVFP4 QMoE required")
@pytest.mark.parametrize("onnx_dtype", [TensorProto.FLOAT16, TensorProto.BFLOAT16])
@pytest.mark.parametrize("row_tile_size", [0, 40])
def test_nvfp4_prefill_cuda_graph(onnx_dtype, row_tile_size, capfd, monkeypatch):
    """Replays a captured prompt with other inputs and routes. The expert tiles are planned on the device, so the replay
    must compute those of its own routes."""
    monkeypatch.setenv("ORT_ENABLE_QMOE_KERNEL_DEBUG_INFO", "1")
    monkeypatch.setenv("ORT_ENABLE_NVFP4_FUSED_PREFILL", "1")
    monkeypatch.delenv("ORT_FORCE_DETERMINISTIC_MOE", raising=False)
    fused = _cuda_sm() in (120, 121)
    route = "nvfp4_fused_prefill" if fused else "grouped_moe"
    num_tokens, num_experts = 65, len(PARTIAL_TILE_ROUTES)
    torch_dtype = torch.float16 if onnx_dtype == TensorProto.FLOAT16 else torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(5)
    options = onnxruntime.SessionOptions()
    options.add_session_config_entry("ep.cuda.qmoe_row_tile_size", str(row_tile_size))
    provider = resolve_cuda_plugin_ep("CUDAExecutionProvider")
    provider_name, provider_options = provider if isinstance(provider, tuple) else (provider, {})
    session = onnxruntime.InferenceSession(
        _create_fused_prefill_model(onnx_dtype, 0, num_experts, generator),
        options,
        providers=[(provider_name, {**provider_options, "enable_cuda_graph": "1"})],
    )
    inputs = torch.zeros(num_tokens, FUSED_HIDDEN_SIZE, device=device, dtype=torch_dtype)
    logits = torch.zeros(num_tokens, num_experts, device=device, dtype=torch_dtype)
    output = torch.zeros_like(inputs)
    binding = session.io_binding()
    for name, tensor in (("input", inputs), ("router_probs", logits)):
        binding.bind_input(name, "cuda", 0, onnx_dtype, tensor.shape, tensor.data_ptr())
    binding.bind_output("output", "cuda", 0, onnx_dtype, output.shape, output.data_ptr())
    eager_options = onnxruntime.RunOptions()
    eager_options.add_run_config_entry("gpu_graph_id", "-1")

    def run(run_options=None):
        output.fill_(float("nan"))
        torch.cuda.synchronize()
        session.run_with_iobinding(binding, run_options)
        binding.synchronize_outputs()
        return output.clone(), set(re.findall(r"Route=(\w+)", capfd.readouterr().out))

    for call, routes in enumerate((PARTIAL_TILE_ROUTES, PARTIAL_TILE_ROUTES[::-1], [65] * 8 + [0] * 4)):
        inputs.normal_(generator=generator)
        logits.copy_(_logits_for_routes(routes, num_tokens, generator))
        expected, eager_route = run(eager_options)
        assert eager_route == {route}
        actual, graph_route = run()
        # The first run with the graph captures it. The next ones replay it and do not call the kernel.
        assert graph_route == ({route} if call == 0 else set())
        # On SM90, FC2 can add the experts of a token in the order in which they finish.
        tolerance = 0 if fused else 0.02 * expected.abs().max().item()
        torch.testing.assert_close(actual, expected, rtol=0, atol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available() or not has_fp4_qmoe, reason="CUDA NVFP4 QMoE required")
@pytest.mark.skipif(_cuda_sm() not in (120, 121), reason="The NVFP4 prompt kernels require SM120 or SM121")
@pytest.mark.parametrize("onnx_dtype", [TensorProto.FLOAT16, TensorProto.BFLOAT16])
@pytest.mark.parametrize("hidden_size", [192, 320, 512])
def test_nvfp4_prefill_quantizes_every_token_once(onnx_dtype, hidden_size, capfd, monkeypatch):
    # From 64 rows on, every token is quantized once and its packed row is copied to its experts. Shorter runs quantize the
    # copies, so with a fixed tactic they must give the same bits. The 129 rows of an expert end with a partial group of
    # four rows and a second tile of 128 rows of scaling factors, and two of the experts get no rows. A warp quantizes
    # 256 values per step, so rows of 192 and 320 values end with 24 and 8 of its 32 lanes, and rows of 512 values with
    # whole warps.
    monkeypatch.setenv("ORT_ENABLE_QMOE_KERNEL_DEBUG_INFO", "1")
    monkeypatch.setenv("ORT_FORCE_DETERMINISTIC_MOE", "1")
    monkeypatch.setenv("ORT_FP4_PREFILL_MIN_TOKENS", "1")
    inter_size, num_experts, num_tokens = hidden_size, 4, 129
    torch_dtype = torch.float16 if onnx_dtype == TensorProto.FLOAT16 else torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(11)

    def random_bytes(low, high, *shape):
        return torch.randint(low, high, shape, device=device, dtype=torch.uint8, generator=generator)

    model = create_nvfp4_moe_onnx_graph(
        num_tokens="tokens",
        hidden_size=hidden_size,
        inter_size=inter_size,
        num_experts=num_experts,
        top_k=2,
        onnx_dtype=onnx_dtype,
        fc1_weights=random_bytes(0, 256, num_experts, hidden_size, inter_size),
        fc2_weights=random_bytes(0, 256, num_experts, inter_size, hidden_size // 2),
        fc1_block_scales=random_bytes(0x20, 0x48, num_experts, 2 * inter_size, hidden_size // 16),
        fc1_global_scale=torch.linspace(0.5, 1.5, num_experts) * 1e-2,
        fc2_block_scales=random_bytes(0x20, 0x48, num_experts, hidden_size, inter_size // 16),
        fc2_global_scale=torch.linspace(1.5, 0.5, num_experts) * 1e-2,
        use_swiglu=True,
    )
    session = onnxruntime.InferenceSession(model, providers=[resolve_cuda_plugin_ep("CUDAExecutionProvider")])
    inputs = torch.randn(num_tokens, hidden_size, device=device, generator=generator)
    inputs *= torch.exp(torch.randn(num_tokens, 1, device=device, generator=generator))
    logits = torch.randn(num_tokens, num_experts, device=device, generator=generator)
    logits[:, 0::2] -= 20
    inputs, logits = inputs.to(torch_dtype), logits.to(torch_dtype)

    def run(first, count):
        output = torch.zeros(count, hidden_size, device=device, dtype=torch_dtype)
        binding = session.io_binding()
        for name, tensor in (("input", inputs[first : first + count]), ("router_probs", logits[first : first + count])):
            binding.bind_input(name, "cuda", 0, onnx_dtype, tensor.shape, tensor.data_ptr())
        binding.bind_output("output", "cuda", 0, onnx_dtype, output.shape, output.data_ptr())
        torch.cuda.synchronize()
        session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        return output

    def quantize_once_tiles():
        return re.findall(r"QMoE NVFP4 QuantizeOnceTiles=(\d+/\d+)", capfd.readouterr().out)

    whole = run(0, num_tokens)
    assert quantize_once_tiles() == ["1/1"]
    parts = [run(first, 43) for first in range(0, num_tokens, 43)]
    assert quantize_once_tiles() == ["0/1"] * len(parts)
    assert torch.isfinite(whole).all() and whole.abs().max() > 0
    assert torch.equal(whole, torch.cat(parts))


@pytest.mark.skipif(not torch.cuda.is_available() or not has_fp4_qmoe, reason="CUDA NVFP4 QMoE required")
def test_nvfp4_compact_decode_scratch(capfd, monkeypatch):
    monkeypatch.setenv("ORT_ENABLE_QMOE_KERNEL_DEBUG_INFO", "1")
    logits = numpy.arange(512, dtype=numpy.float32).reshape(1, 512) / 128 - 2
    TestQMoENVFP4()._run_nvfp4_moe_test(
        hidden_size=64,
        inter_size=64,
        num_experts=512,
        top_k=10,
        num_tokens=1,
        onnx_dtype=TensorProto.FLOAT16,
        use_swiglu=True,
        gemv_mode="0",
        disable_prepacking=True,
        router_logits_override=logits,
    )
    assert "QMoE NVFP4 ExpertCapacity=10 DequantWeightBytes=245760" in capfd.readouterr().out


@pytest.mark.skipif(
    os.getenv("ORT_RUN_LARGE_NVFP4_QMOE_TEST") != "1" or not torch.cuda.is_available() or not has_fp4_qmoe,
    reason="Opt-in official 512-expert NVFP4 memory test",
)
@pytest.mark.parametrize("num_tokens", [1, 17])
def test_nvfp4_compact_qwen38_official_shape(num_tokens, capfd, monkeypatch):
    monkeypatch.setenv("ORT_ENABLE_QMOE_KERNEL_DEBUG_INFO", "1")
    logits = numpy.stack(
        [numpy.roll(numpy.arange(512, dtype=numpy.float32), row * 13) / 128 - 2 for row in range(num_tokens)]
    )
    TestQMoENVFP4()._run_nvfp4_moe_test(
        hidden_size=2560,
        inter_size=640,
        num_experts=512,
        top_k=10,
        num_tokens=num_tokens,
        onnx_dtype=TensorProto.FLOAT16,
        use_swiglu=True,
        gemv_mode="0",
        input_scale=0.05,
        disable_prepacking=True,
        router_logits_override=logits,
    )
    capacity = num_tokens * 10
    weight_bytes = capacity * (2 * 640 * 2560 + 2560 * 640) * 2
    assert f"QMoE NVFP4 ExpertCapacity={capacity} DequantWeightBytes={weight_bytes}" in capfd.readouterr().out


@pytest.mark.skipif(
    os.getenv("ORT_RUN_LARGE_NVFP4_QMOE_TEST") != "1" or not torch.cuda.is_available() or not has_fp4_qmoe,
    reason="Opt-in official 512-expert NVFP4 memory test",
)
@pytest.mark.parametrize("onnx_dtype", [TensorProto.FLOAT16, TensorProto.BFLOAT16])
@pytest.mark.parametrize("num_tokens", [7, 8])
def test_nvfp4_kpacked_mtp_qwen38_official_shape(onnx_dtype, num_tokens, capfd, monkeypatch):
    monkeypatch.setenv("ORT_ENABLE_QMOE_KERNEL_DEBUG_INFO", "1")
    monkeypatch.setenv("ORT_FP4_PREFILL_MIN_TOKENS", "32")
    TestQMoENVFP4()._run_nvfp4_moe_test(
        hidden_size=2560,
        inter_size=640,
        num_experts=512,
        top_k=10,
        num_tokens=num_tokens,
        onnx_dtype=onnx_dtype,
        use_swiglu=True,
        gemv_mode="1",
        offline_prepacked=True,
        input_scale=0.05,
    )
    diagnostics = capfd.readouterr().out
    assert "Route=fp4_gemv_raw" in diagnostics
    assert "DequantWeightBytes=" not in diagnostics


if __name__ == "__main__":
    unittest.main()
