# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Numeric check for com.microsoft.HyperConnectionLowRankMix against a torch reference.

The reference is the unfused subgraph the operator replaces,

    [HyperConnectionPostMix] -> BranchwiseRMSNorm -> MatMul(down) -> ScaledSiLU -> MatMul(up) -> Sigmoid
        -> HyperConnectionPreMix, and MatMul(inject) -> Div -> Sigmoid -> Mul,

evaluated with float32 math and rounded to the activation type at the points the standard operators round
(see the schema documentation), with a correctly rounded sigmoid. The fused path (few rows, 16-bit types) and
the cuBLAS based path (many rows, float32, shapes the fused kernels do not support) are both covered, with 16-bit
weights and with the INT8 weights of the opt-in hc8 packing (compared against the dequantized weights).
BF16 cases require a confirmed compute capability of 8.0+; FP32/FP16 cases remain enabled on older GPUs.
"""

# Tensor dimensions keep the upper-case names the schema doc gives them.
# ruff: noqa: N806

import functools
import os
import sys
import unittest
from unittest import mock

import numpy as np
import torch
from onnx import TensorProto as TP  # noqa: N817
from onnx import helper

import onnxruntime as ort

DTYPES = {
    TP.FLOAT: torch.float32,
    TP.FLOAT16: torch.float16,
    TP.BFLOAT16: torch.bfloat16,
}

# (num_branches, hidden, rank): the real Qwen3.8-Flash-Next block first, then small and irregular shapes.
REAL_SHAPE = (4, 2560, 320)
SMALL_SHAPES = [
    (4, 64, 16),
    (2, 32, 8),
    (8, 64, 32),
    (1, 48, 8),
    (4, 1288, 40),  # two K slices per branch in the fused path
    (4, 4096, 512),  # four K slices per branch and two weight chunks in the up kernel
    (3, 40, 12),  # not supported by the fused kernels (odd branch count, rank % 8 != 0)
    (4, 100, 16),  # hidden % 8 != 0
]
ATTRS = dict(epsilon=1e-6, reduction_scale=0.25, silu_alpha=0.25, gate_div=4.0, gate_mul=2.0)


def has_cuda():
    return "CUDAExecutionProvider" in ort.get_available_providers()


def has_bf16_support():
    # The BFloat16 kernels need compute capability 8.0+ (cuBLAS BFloat16 GEMM, cp.async in the fused kernels).
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def has_w8a8_support():
    if not torch.cuda.is_available():
        return False
    capability = torch.cuda.get_device_capability()
    return capability[0] >= 12 or capability == (8, 9)


def has_lazy_norm_support():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


HALF_TYPES = (TP.FLOAT16, TP.BFLOAT16) if has_bf16_support() else (TP.FLOAT16,)
IO_TYPES = (TP.FLOAT, *HALF_TYPES)
HC8_W8A8_OPTION = "ep.cuda.hyper_connection_hc8_w8a8_down_prefill"
WEIGHT_NAMES = ("norm_scale", "down_weight", "up_weight", "inject_weight")
LAZY_NORM_RECEIPT = "HyperConnectionLowRankMix: using the SM 9.0 lazy RMSNorm prefill kernels"


def hc8_session(model, fused_up, w8a8_down, *, deterministic=False):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.use_deterministic_compute = deterministic
    so.add_session_config_entry("ep.cuda.hyper_connection_hc8", "1")
    so.add_session_config_entry("ep.cuda.hyper_connection_hc8_fused_up", fused_up)
    if w8a8_down is not None:
        so.add_session_config_entry(HC8_W8A8_OPTION, w8a8_down)
    return ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])


def lazy_norm_session(model, lazy_norm, fused_up):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.add_session_config_entry("ep.cuda.hyper_connection_hc8", "1")
    if lazy_norm is not None:
        so.add_session_config_entry("ep.cuda.hyper_connection_lazy_norm", lazy_norm)
    if fused_up is not None:
        so.add_session_config_entry("ep.cuda.hyper_connection_hc8_fused_up", fused_up)
    return ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])


def run_with_lazy_norm_receipt(session, feeds):
    """Runs the session; returns the outputs and whether the log of the run says that the lazy pre-norm kernels ran."""
    run_options = ort.RunOptions()
    run_options.log_severity_level = 0
    messages = []
    ort.set_default_logger_callback(lambda *record: messages.append(record[-1]))
    try:
        outputs = session.run(None, feeds, run_options)
    finally:
        ort.set_default_logger_callback(None)
    return outputs, any(LAZY_NORM_RECEIPT in message for message in messages)


@functools.cache
def hc8_fused_up_dispatches():
    """Whether the fused hc8 up kernel (and so the W8A8 down path built on it) runs in the loaded CUDA provider.

    The fused path needs compute capability 8.0+ and an SM80+ kernel image in the provider (a device running pre-SM80
    PTX keeps the cuBLAS path). Comparing with the cuBLAS path detects both, so only ORT's CUDA provider is required;
    the inputs are CPU tensors and PyTorch may be CPU-only. An outlier channel makes the INT8 up activations differ
    visibly from that path.
    """
    if not has_cuda():
        return False
    C, H, R = 4, 2048, 256
    inputs = make_inputs(torch.float16, 64, C, H, R, False, seed=7)
    weights = {k: inputs[k] for k in ("norm_scale", "down_weight", "up_weight", "inject_weight")}
    streams = inputs["streams"].numpy()
    streams[:, 3] = 32.0
    model = build_model(TP.FLOAT16, C, H, R, False, ATTRS, weights=weights).SerializeToString()
    feeds = {"streams": streams}
    cublas = hc8_session(model, "0", "0").run(["pre_output"], feeds)[0]
    fused = hc8_session(model, "1", "0").run(["pre_output"], feeds)[0]
    return not np.array_equal(fused, cublas)


@functools.cache
def provider_has_lazy_norm_kernels():
    """Whether the CUDA provider contains the SM 9.0 lazy pre-norm kernels (only non-MSVC builds that target SM 9.0)."""
    if sys.platform == "win32":
        return False
    hc8_fused_up_dispatches()  # loads the provider
    with open("/proc/self/maps", encoding="utf-8") as maps:
        libraries = {line.split()[-1] for line in maps if "onnxruntime" in line and line.rstrip().endswith(".so")}
    for library in libraries:
        with open(library, "rb") as binary:
            if b"HcLazyDownKernel" in binary.read():
                return True
    return False


def make_initializer(name, io_elem, tensor):
    dtype = DTYPES[io_elem]
    raw = tensor.to(dtype).contiguous().view(torch.uint8).numpy().tobytes()
    return helper.make_tensor(name, io_elem, list(tensor.shape), raw, raw=True)


def build_model(
    io_elem, C, H, R, prologue, attrs, weights=None, dynamic=(), include_streams_out=True, native_pre_output=False
):
    """Graph with float32 inputs/outputs; Casts move the activations to the type under test.

    With `weights`, the weights not named in `dynamic` are initializers of the type under test.
    `native_pre_output` exposes the kernel output directly for I/O binding."""
    F = TP.FLOAT
    K = C * H
    weight_shapes = {"norm_scale": [K], "down_weight": [K, R], "up_weight": [R, K], "inject_weight": [K, C]}
    constant = [n for n in weight_shapes if weights is not None and n not in dynamic]
    node_inputs = ["streams"] + [n if n in constant else n + "_t" for n in weight_shapes]
    graph_inputs = [("streams", ["rows", K])] + [(n, s) for n, s in weight_shapes.items() if n not in constant]
    initializers = [make_initializer(n, io_elem, weights[n]) for n in constant]
    if prologue:
        node_inputs += ["prev_block_output_t", "prev_post_gate_t"]
        graph_inputs += [("prev_block_output", ["rows", H]), ("prev_post_gate", ["rows", C])]
    outputs = ["pre_output", "post_gate", "streams_out"] if include_streams_out else ["pre_output", "post_gate"]
    cast_outputs = outputs[1:] if native_pre_output else outputs

    nodes = [helper.make_node("Cast", [n], [n + "_t"], to=io_elem, name=n + "/cast") for n, _ in graph_inputs]
    node_inputs[0] = "streams_t"
    nodes.append(
        helper.make_node(
            "HyperConnectionLowRankMix",
            node_inputs,
            [n + "_t" if n in cast_outputs else n for n in outputs],
            domain="com.microsoft",
            num_branches=C,
            **attrs,
        )
    )
    nodes += [helper.make_node("Cast", [n + "_t"], [n], to=F, name=n + "/castback") for n in cast_outputs]
    graph_outputs = [
        helper.make_tensor_value_info("pre_output", io_elem if native_pre_output else F, ["rows", H]),
        helper.make_tensor_value_info("post_gate", F, ["rows", C]),
    ]
    if include_streams_out:
        graph_outputs.append(helper.make_tensor_value_info("streams_out", F, ["rows", K]))
    graph = helper.make_graph(
        nodes,
        "hc_low_rank_mix",
        [helper.make_tensor_value_info(n, F, shape) for n, shape in graph_inputs],
        graph_outputs,
        initializer=initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
    )
    model.ir_version = 10
    return model


def without_streams_out(model):
    """Drops the node's optional streams_out output, not only the graph output."""
    graph = model.graph
    node = next(n for n in graph.node if n.op_type == "HyperConnectionLowRankMix")
    cast = next(n for n in graph.node if n.input[0] == node.output[2])
    graph.node.remove(cast)
    graph.output.remove(next(o for o in graph.output if o.name == cast.output[0]))
    del node.output[2]
    return model


def make_inputs(dtype, rows, C, H, R, prologue, seed):
    g = torch.Generator().manual_seed(seed)
    K = C * H

    def rnd(*shape, scale=1.0, shift=0.0):
        return (torch.randn(*shape, generator=g) * scale + shift).to(dtype).float()

    inputs = {
        "streams": rnd(rows, K),
        "norm_scale": rnd(K, scale=0.1, shift=1.0),
        "down_weight": rnd(K, R, scale=K**-0.5),
        "up_weight": rnd(R, K, scale=2.0 * R**-0.5),
        "inject_weight": rnd(K, C, scale=K**-0.5),
    }
    if prologue:
        inputs["prev_block_output"] = rnd(rows, H)
        inputs["prev_post_gate"] = (torch.rand(rows, C, generator=g) * 2.0).to(dtype).float()
    return inputs


def reference(inputs, dtype, C, H, attrs):
    def rd(t):
        return t.to(dtype).float()

    def sigmoid(t):
        return torch.sigmoid(t.double()).float()

    x = inputs["streams"]
    rows = x.shape[0]
    s = x.view(rows, C, H)
    if "prev_block_output" in inputs:
        s = rd(s + inputs["prev_post_gate"][:, :, None] * inputs["prev_block_output"][:, None, :])
    inv_rms = torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + attrs["epsilon"])
    hn = rd(s * inv_rms * inputs["norm_scale"].view(C, H))
    hn_flat = hn.view(rows, C * H)

    down = rd(hn_flat @ inputs["down_weight"])
    z = rd(down * attrs["silu_alpha"])
    hidden = rd(z * rd(sigmoid(z)))
    up = rd(hidden @ inputs["up_weight"])
    g = rd(sigmoid(up)).view(rows, C, H)
    pre = rd(attrs["reduction_scale"] * (hn * g).sum(1))
    inject = rd(hn_flat @ inputs["inject_weight"])
    gate = rd(rd(sigmoid(rd(inject / attrs["gate_div"]))) * attrs["gate_mul"])
    return pre, gate, s.reshape(rows, C * H)


def hc8_dequantized(weight):
    """The values of an hc8 packed weight: INT8 per group of 32 rows of a column, with the FP16 scale amax / 127."""
    rows, cols = weight.shape
    groups = weight.view(rows // 32, 32, cols)
    scale = (groups.abs().amax(1, keepdim=True) / 127.0).half().float()
    inv_scale = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    # torch.round rounds half to even, like the kernel's __float2int_rn.
    q = torch.round((groups * inv_scale).clamp(-127.0, 127.0))
    return (q * scale).view(rows, cols)


def fp64_terms(streams, weights, C, attrs):
    """For hc8 weights and without rounding the activations: the branch terms of pre_output, their gate inputs, post_gate."""
    w = {k: v.to(torch.bfloat16).float() for k, v in weights.items()}
    down, up = (hc8_dequantized(w[k]).to(torch.bfloat16).double() for k in ("down_weight", "up_weight"))
    s = streams.double().view(streams.shape[0], C, -1)
    hn = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + attrs["epsilon"]) * w["norm_scale"].double().view(C, -1)
    z = hn.flatten(1) @ down * attrs["silu_alpha"]
    gate_input = ((z * torch.sigmoid(z)) @ up).view_as(hn)
    post_gate = attrs["gate_mul"] * torch.sigmoid(hn.flatten(1) @ w["inject_weight"].double() / attrs["gate_div"])
    return attrs["reduction_scale"] * hn * torch.sigmoid(gate_input), gate_input, post_gate


class SessionCache:
    def __init__(self):
        self.sessions = {}

    def get(self, io_elem, C, H, R, prologue, attrs):
        key = (io_elem, C, H, R, prologue, tuple(sorted(attrs.items())))
        if key not in self.sessions:
            model = build_model(io_elem, C, H, R, prologue, attrs)
            so = ort.SessionOptions()
            so.log_severity_level = 3
            self.sessions[key] = ort.InferenceSession(
                model.SerializeToString(), so, providers=["CUDAExecutionProvider"]
            )
        return self.sessions[key]


def tolerances(io_elem):
    # One ulp of the output type plus slack for the different fp32 accumulation order flipping a rounding.
    return {TP.FLOAT: (1e-3, 1e-5), TP.FLOAT16: (4e-3, 2e-3), TP.BFLOAT16: (3e-2, 8e-3)}[io_elem]


class TestCudaCapabilities(unittest.TestCase):
    def test_bf16_requires_sm80(self):
        for capability, expected in (((7, 5), False), ((8, 0), True), ((9, 0), True)):
            with (
                self.subTest(capability=capability),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=capability),
            ):
                self.assertEqual(has_bf16_support(), expected)

    def test_bf16_without_cuda(self):
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            mock.patch.object(torch.cuda, "get_device_capability") as get_capability,
        ):
            self.assertFalse(has_bf16_support())
            get_capability.assert_not_called()


@unittest.skipUnless(has_cuda(), "HyperConnectionLowRankMix is a CUDA-only kernel")
class TestHyperConnectionLowRankMix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = SessionCache()

    def _check(self, io_elem, rows, shape, prologue, attrs=ATTRS, seed=0):
        C, H, R = shape
        dtype = DTYPES[io_elem]
        inputs = make_inputs(dtype, rows, C, H, R, prologue, seed)
        session = self.cache.get(io_elem, C, H, R, prologue, attrs)
        pre, gate, streams_out = session.run(None, {k: v.numpy() for k, v in inputs.items()})
        exp_pre, exp_gate, exp_streams = reference(inputs, dtype, C, H, attrs)
        rtol, atol = tolerances(io_elem)
        msg = f"dtype={dtype} rows={rows} shape={shape} prologue={prologue}"
        np.testing.assert_allclose(pre, exp_pre.numpy(), rtol=rtol, atol=atol, err_msg="pre_output " + msg)
        np.testing.assert_allclose(gate, exp_gate.numpy(), rtol=rtol, atol=atol, err_msg="post_gate " + msg)
        # The prologue is a single fp32 operation with one rounding: it matches exactly (up to fma contraction).
        np.testing.assert_allclose(streams_out, exp_streams.numpy(), rtol=rtol, atol=atol, err_msg="streams_out " + msg)
        return pre, gate, streams_out

    def _run_lazy_norm(self, session, feeds, expected=True):
        """Runs the session and checks that the lazy pre-norm kernels ran, or with expected=False that they did not."""
        outputs, ran = run_with_lazy_norm_receipt(session, feeds)
        self.assertEqual(ran, expected, "the lazy pre-norm kernels " + ("did not run" if expected else "ran"))
        return outputs

    def test_real_shape(self):
        for io_elem in IO_TYPES:
            for rows in (1, 2, 4, 16, 128):
                for prologue in (False, True):
                    with self.subTest(io_elem=io_elem, rows=rows, prologue=prologue):
                        self._check(io_elem, rows, REAL_SHAPE, prologue)

    def test_small_shapes(self):
        for io_elem in IO_TYPES:
            for shape in SMALL_SHAPES:
                for rows in (1, 2, 16):
                    for prologue in (False, True):
                        with self.subTest(io_elem=io_elem, shape=shape, rows=rows, prologue=prologue):
                            self._check(io_elem, rows, shape, prologue, seed=1)

    def test_default_attributes(self):
        attrs = dict(epsilon=1e-5, reduction_scale=1.0, silu_alpha=1.0, gate_div=1.0, gate_mul=1.0)
        for io_elem in IO_TYPES:
            for rows in (1, 3):
                with self.subTest(io_elem=io_elem, rows=rows):
                    self._check(io_elem, rows, (4, 64, 16), True, attrs=attrs, seed=2)

    def test_other_gate_constants(self):
        attrs = dict(epsilon=1e-6, reduction_scale=0.5, silu_alpha=0.75, gate_div=3.0, gate_mul=1.5)
        for io_elem in HALF_TYPES:
            for rows in (1, 2):
                with self.subTest(io_elem=io_elem, rows=rows):
                    self._check(io_elem, rows, REAL_SHAPE, True, attrs=attrs, seed=3)

    def test_chain_of_blocks(self):
        """Two consecutive blocks in the same graph equal the explicit post-mix between them."""
        C, H, R = REAL_SHAPE
        weight_names = ("norm_scale", "down_weight", "up_weight", "inject_weight")
        for io_elem in HALF_TYPES:
            dtype = DTYPES[io_elem]
            with self.subTest(io_elem=io_elem):
                inputs0 = make_inputs(dtype, 2, C, H, R, False, seed=4)
                inputs1 = make_inputs(dtype, 2, C, H, R, True, seed=8)
                block_out = inputs1["prev_block_output"]
                initializers = [make_initializer(f"w0_{k}", io_elem, inputs0[k]) for k in weight_names] + [
                    make_initializer(f"w1_{k}", io_elem, inputs1[k]) for k in weight_names
                ]
                nodes = [
                    helper.make_node("Cast", ["streams"], ["streams_t"], to=io_elem),
                    helper.make_node("Cast", ["block_out"], ["block_out_t"], to=io_elem),
                    helper.make_node(
                        "HyperConnectionLowRankMix",
                        ["streams_t", *[f"w0_{k}" for k in weight_names]],
                        ["pre0_t", "gate0_t", "streams0_t"],
                        domain="com.microsoft",
                        num_branches=C,
                        **ATTRS,
                    ),
                    helper.make_node(
                        "HyperConnectionLowRankMix",
                        ["streams0_t", *[f"w1_{k}" for k in weight_names], "block_out_t", "gate0_t"],
                        ["pre_output_t", "post_gate_t", "streams_out_t"],
                        domain="com.microsoft",
                        num_branches=C,
                        **ATTRS,
                    ),
                    helper.make_node("Cast", ["pre_output_t"], ["pre_output"], to=TP.FLOAT),
                    helper.make_node("Cast", ["post_gate_t"], ["post_gate"], to=TP.FLOAT),
                ]
                graph = helper.make_graph(
                    nodes,
                    "hc_chain",
                    [
                        helper.make_tensor_value_info("streams", TP.FLOAT, [2, C * H]),
                        helper.make_tensor_value_info("block_out", TP.FLOAT, [2, H]),
                    ],
                    [
                        helper.make_tensor_value_info("pre_output", TP.FLOAT, [2, H]),
                        helper.make_tensor_value_info("post_gate", TP.FLOAT, [2, C]),
                    ],
                    initializer=initializers,
                )
                model = helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
                )
                model.ir_version = 10
                so = ort.SessionOptions()
                so.log_severity_level = 3
                session = ort.InferenceSession(model.SerializeToString(), so, providers=["CUDAExecutionProvider"])
                out = session.run(None, {"streams": inputs0["streams"].numpy(), "block_out": block_out.numpy()})

                _, gate0, streams0 = reference(inputs0, dtype, C, H, ATTRS)
                chained = dict(inputs1)
                chained["streams"] = streams0
                chained["prev_block_output"] = block_out
                chained["prev_post_gate"] = gate0
                exp = reference(chained, dtype, C, H, ATTRS)
                rtol, atol = tolerances(io_elem)
                np.testing.assert_allclose(out[0], exp[0].numpy(), rtol=rtol, atol=atol)
                np.testing.assert_allclose(out[1], exp[1].numpy(), rtol=rtol, atol=atol)

    def test_same_graph_computed_weight(self):
        """A fused producer's [8, 8] pre_output used as a weight by a second fused node must not race under PDL."""
        rows = 8
        prod_C, H, prod_R = 8, 8, 512
        cons_C, cons_R = 1, 8
        weight_names = ("norm_scale", "down_weight", "up_weight", "inject_weight")
        for io_elem in HALF_TYPES:
            dtype = DTYPES[io_elem]
            for dynamic_weight in ("down_weight", "up_weight"):
                with self.subTest(io_elem=io_elem, dynamic_weight=dynamic_weight):
                    prod_in = make_inputs(dtype, rows, prod_C, H, prod_R, False, seed=10)
                    cons_in = make_inputs(dtype, rows, cons_C, H, cons_R, False, seed=11)
                    initializers = [make_initializer(f"p_{k}", io_elem, prod_in[k]) for k in weight_names] + [
                        make_initializer(f"c_{k}", io_elem, cons_in[k]) for k in weight_names if k != dynamic_weight
                    ]
                    cons_weights = ["p_pre_t" if k == dynamic_weight else f"c_{k}" for k in weight_names]
                    nodes = [
                        helper.make_node("Cast", ["p_streams"], ["p_streams_t"], to=io_elem),
                        helper.make_node("Cast", ["c_streams"], ["c_streams_t"], to=io_elem),
                        helper.make_node(
                            "HyperConnectionLowRankMix",
                            ["p_streams_t", *[f"p_{k}" for k in weight_names]],
                            ["p_pre_t", "p_gate_t"],
                            domain="com.microsoft",
                            num_branches=prod_C,
                            **ATTRS,
                        ),
                        helper.make_node(
                            "HyperConnectionLowRankMix",
                            ["c_streams_t", *cons_weights],
                            ["pre_output_t", "post_gate_t"],
                            domain="com.microsoft",
                            num_branches=cons_C,
                            **ATTRS,
                        ),
                        helper.make_node("Cast", ["pre_output_t"], ["pre_output"], to=TP.FLOAT),
                        helper.make_node("Cast", ["post_gate_t"], ["post_gate"], to=TP.FLOAT),
                    ]
                    graph = helper.make_graph(
                        nodes,
                        "hc_computed_weight",
                        [
                            helper.make_tensor_value_info("p_streams", TP.FLOAT, [rows, prod_C * H]),
                            helper.make_tensor_value_info("c_streams", TP.FLOAT, [rows, cons_C * H]),
                        ],
                        [
                            helper.make_tensor_value_info("pre_output", TP.FLOAT, [rows, H]),
                            helper.make_tensor_value_info("post_gate", TP.FLOAT, [rows, cons_C]),
                        ],
                        initializer=initializers,
                    )
                    model = helper.make_model(
                        graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
                    )
                    model.ir_version = 10
                    so = ort.SessionOptions()
                    so.log_severity_level = 3
                    session = ort.InferenceSession(model.SerializeToString(), so, providers=["CUDAExecutionProvider"])
                    pre, gate = session.run(
                        None,
                        {
                            "p_streams": prod_in["streams"].numpy(),
                            "c_streams": cons_in["streams"].numpy(),
                        },
                    )
                    prod_pre, _, _ = reference(prod_in, dtype, prod_C, H, ATTRS)
                    ref_cons = dict(cons_in)
                    ref_cons[dynamic_weight] = prod_pre
                    exp_pre, exp_gate, _ = reference(ref_cons, dtype, cons_C, H, ATTRS)
                    rtol, atol = tolerances(io_elem)
                    np.testing.assert_allclose(pre, exp_pre.numpy(), rtol=rtol, atol=atol)
                    np.testing.assert_allclose(gate, exp_gate.numpy(), rtol=rtol, atol=atol)

    def test_fused_rows_are_independent(self):
        """The fused kernels use a fixed reduction order: a row gives the same bits at any batch size."""
        C, H, R = REAL_SHAPE
        for io_elem in HALF_TYPES:
            dtype = DTYPES[io_elem]
            with self.subTest(io_elem=io_elem):
                inputs = make_inputs(dtype, 4, C, H, R, True, seed=5)
                batch = self.cache.get(io_elem, C, H, R, True, ATTRS).run(
                    None, {k: v.numpy() for k, v in inputs.items()}
                )
                for r in range(4):
                    row_inputs = {
                        k: (v[r : r + 1] if k in ("streams", "prev_block_output", "prev_post_gate") else v).numpy()
                        for k, v in inputs.items()
                    }
                    single = self.cache.get(io_elem, C, H, R, True, ATTRS).run(None, row_inputs)
                    for b, s in zip(batch, single, strict=True):
                        np.testing.assert_array_equal(b[r : r + 1], s)

    def test_no_prologue_streams_out_is_passthrough(self):
        C, H, R = 4, 64, 16
        io_elem = HALF_TYPES[-1]
        inputs = make_inputs(DTYPES[io_elem], 2, C, H, R, False, seed=6)
        session = self.cache.get(io_elem, C, H, R, False, ATTRS)
        _, _, streams_out = session.run(None, {k: v.numpy() for k, v in inputs.items()})
        np.testing.assert_array_equal(streams_out, inputs["streams"].numpy())

    def test_cuda_graph_capture_and_replay(self):
        """No host synchronization or unmanaged allocation: the op can be captured and replayed."""
        C, H, R = REAL_SHAPE
        for io_elem in HALF_TYPES:
            for rows in (1, 2):
                with self.subTest(io_elem=io_elem, rows=rows):
                    dtype = DTYPES[io_elem]
                    inputs = make_inputs(dtype, rows, C, H, R, True, seed=9)
                    model = build_model(io_elem, C, H, R, True, ATTRS, weights=inputs)
                    so = ort.SessionOptions()
                    so.log_severity_level = 3
                    graph_session = ort.InferenceSession(
                        model.SerializeToString(),
                        so,
                        providers=[("CUDAExecutionProvider", {"enable_cuda_graph": "1"})],
                    )
                    binding = graph_session.io_binding()
                    keep = []
                    shapes = {"pre_output": (rows, H), "post_gate": (rows, C), "streams_out": (rows, C * H)}
                    outputs = {}
                    use_dlpack = torch.cuda.is_available()
                    if use_dlpack:
                        for name in ("streams", "prev_block_output", "prev_post_gate"):
                            dev_in = inputs[name].cuda().contiguous()
                            ortvalue = ort.OrtValue.from_dlpack(dev_in.__dlpack__())
                            keep.extend((dev_in, ortvalue))
                            binding.bind_ortvalue_input(name, ortvalue)
                        for name, shape in shapes.items():
                            dev_out = torch.empty(shape, dtype=torch.float32, device="cuda")
                            ort_out = ort.OrtValue.from_dlpack(dev_out.__dlpack__())
                            keep.extend((dev_out, ort_out))
                            outputs[name] = dev_out
                            binding.bind_ortvalue_output(name, ort_out)
                    else:
                        for name in ("streams", "prev_block_output", "prev_post_gate"):
                            ortvalue = ort.OrtValue.ortvalue_from_numpy(inputs[name].numpy(), "cuda", 0)
                            keep.append(ortvalue)
                            binding.bind_ortvalue_input(name, ortvalue)
                        for name, shape in shapes.items():
                            outputs[name] = ort.OrtValue.ortvalue_from_shape_and_type(shape, np.float32, "cuda", 0)
                            binding.bind_ortvalue_output(name, outputs[name])
                    graph_session.run_with_iobinding(binding)  # captures
                    graph_session.run_with_iobinding(binding)  # replays
                    expected = self.cache.get(io_elem, C, H, R, True, ATTRS).run(
                        None, {k: v.numpy() for k, v in inputs.items()}
                    )
                    for name, exp in zip(shapes, expected, strict=True):
                        actual = outputs[name].cpu().numpy() if use_dlpack else outputs[name].numpy()
                        np.testing.assert_array_equal(actual, exp, err_msg=name)

    def test_hc8_packed_weights(self):
        """ep.cuda.hyper_connection_hc8 packs the constant down/up weights as INT8 with FP16 group scales.

        Decode rows run the fused hc8 kernels when both weights are packed. More rows, or a single packed weight next
        to a dynamic one, dequantize the packed weights (whose initializers were released) for the cuBLAS path.
        """
        C, H, R = REAL_SHAPE
        weight_names = ("norm_scale", "down_weight", "up_weight", "inject_weight")
        for io_elem in HALF_TYPES:
            dtype = DTYPES[io_elem]
            rtol, atol = tolerances(io_elem)
            weights = make_inputs(dtype, 1, C, H, R, False, seed=13)
            weights = {k: weights[k] for k in weight_names}
            for dynamic in ((), ("up_weight",), ("down_weight",)):
                model = build_model(io_elem, C, H, R, True, ATTRS, weights=weights, dynamic=dynamic)
                so = ort.SessionOptions()
                so.log_severity_level = 3
                so.add_session_config_entry("ep.cuda.hyper_connection_hc8", "1")
                session = ort.InferenceSession(model.SerializeToString(), so, providers=["CUDAExecutionProvider"])
                unpacked = ort.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider"])
                for rows in (1, 8, 9, 32):
                    with self.subTest(io_elem=io_elem, dynamic=dynamic, rows=rows):
                        inputs = {**make_inputs(dtype, rows, C, H, R, True, seed=20 + rows), **weights}
                        feeds = {k: v.numpy() for k, v in inputs.items() if k not in weight_names or k in dynamic}
                        pre, gate, streams_out = session.run(None, feeds)
                        fused = not dynamic and rows <= 8

                        # The cuBLAS path and BF16 rows=8 hc8 Tensor Core kernels round dequantized weights to dtype;
                        # scalar fused decode multiplies unrounded FP32 weights. When BF16 rows=8 may take either TC
                        # or scalar fallback depending on compiled device images, accept parity with either arithmetic.
                        def _ref_for(round_weights, inputs=inputs, dynamic=dynamic, weights=weights, dtype=dtype):
                            ref_in = dict(inputs)
                            for name in ("down_weight", "up_weight"):
                                if name not in dynamic:
                                    value = hc8_dequantized(weights[name])
                                    ref_in[name] = value.to(dtype).float() if round_weights else value
                            return reference(ref_in, dtype, C, H, ATTRS)

                        if fused and io_elem == TP.BFLOAT16 and rows == 8:
                            exp_rounded = _ref_for(True)
                            exp_fp32 = _ref_for(False)
                            for actual, ref_r, ref_f in zip(
                                (pre, gate, streams_out), exp_rounded, exp_fp32, strict=True
                            ):
                                if not np.allclose(actual, ref_r.numpy(), rtol=rtol, atol=atol):
                                    np.testing.assert_allclose(actual, ref_f.numpy(), rtol=rtol, atol=atol)
                        else:
                            exp_pre, exp_gate, exp_streams = _ref_for(not fused)
                            np.testing.assert_allclose(pre, exp_pre.numpy(), rtol=rtol, atol=atol)
                            np.testing.assert_allclose(gate, exp_gate.numpy(), rtol=rtol, atol=atol)
                            np.testing.assert_allclose(streams_out, exp_streams.numpy(), rtol=rtol, atol=atol)
                        # The INT8 weights change the result: the session did pack them.
                        self.assertFalse(np.array_equal(pre, unpacked.run(None, feeds)[0]))

        so = ort.SessionOptions()
        so.add_session_config_entry("ep.cuda.hyper_connection_hc8", "yes")
        model = build_model(HALF_TYPES[0], C, H, R, True, ATTRS, weights=weights)
        with self.assertRaisesRegex(Exception, "ep.cuda.hyper_connection_hc8"):
            ort.InferenceSession(model.SerializeToString(), so, providers=["CUDAExecutionProvider"])

    def test_hc8_decode_rank256(self):
        """Rows = 8, C = 4, H = 2048, R = 256 decode: covers SM 8.x split hc8 kernels and FP16/BF16 fused variants.

        Checks both packed hc8 (down + up fused, and single-weight dynamic fallback) and unpacked fused decode across
        prologue modes and optional streams_out presence.
        """
        C, H, R = 4, 2048, 256
        rows = 8
        weight_names = ("norm_scale", "down_weight", "up_weight", "inject_weight")
        for io_elem in HALF_TYPES:
            dtype = DTYPES[io_elem]
            rtol, atol = tolerances(io_elem)
            weights = make_inputs(dtype, 1, C, H, R, False, seed=17)
            weights = {k: weights[k] for k in weight_names}
            for prologue in (False, True):
                inputs = {**make_inputs(dtype, rows, C, H, R, prologue, seed=31 + int(prologue)), **weights}
                for include_streams_out in (True, False):
                    for dynamic in ((), ("down_weight",), ("up_weight",)):
                        if dynamic and not include_streams_out:
                            continue
                        with self.subTest(
                            io_elem=io_elem,
                            prologue=prologue,
                            include_streams_out=include_streams_out,
                            dynamic=dynamic,
                        ):
                            model = build_model(
                                io_elem,
                                C,
                                H,
                                R,
                                prologue,
                                ATTRS,
                                weights=weights,
                                dynamic=dynamic,
                                include_streams_out=include_streams_out,
                            ).SerializeToString()
                            so_hc8 = ort.SessionOptions()
                            so_hc8.log_severity_level = 3
                            so_hc8.add_session_config_entry("ep.cuda.hyper_connection_hc8", "1")
                            hc8_sess = ort.InferenceSession(model, so_hc8, providers=["CUDAExecutionProvider"])
                            feeds = {k: v.numpy() for k, v in inputs.items() if k not in weight_names or k in dynamic}
                            outputs = hc8_sess.run(None, feeds)

                            fused = not dynamic

                            def _ref_for(
                                round_weights,
                                inputs=inputs,
                                dynamic=dynamic,
                                weights=weights,
                                dtype=dtype,
                                include_streams_out=include_streams_out,
                            ):
                                ref_in = dict(inputs)
                                for name in ("down_weight", "up_weight"):
                                    if name not in dynamic:
                                        value = hc8_dequantized(weights[name])
                                        ref_in[name] = value.to(dtype).float() if round_weights else value
                                exp = reference(ref_in, dtype, C, H, ATTRS)
                                return exp if include_streams_out else exp[:2]

                            if fused and io_elem == TP.BFLOAT16:
                                exp_rounded = _ref_for(True)
                                exp_fp32 = _ref_for(False)
                                for actual, ref_r, ref_f in zip(outputs, exp_rounded, exp_fp32, strict=True):
                                    if not np.allclose(actual, ref_r.numpy(), rtol=rtol, atol=atol):
                                        np.testing.assert_allclose(actual, ref_f.numpy(), rtol=rtol, atol=atol)
                            else:
                                for actual, expected in zip(outputs, _ref_for(not fused), strict=True):
                                    np.testing.assert_allclose(actual, expected.numpy(), rtol=rtol, atol=atol)

                            # Repeat run must be bit-identical (deterministic reduction order).
                            for first, second in zip(outputs, hc8_sess.run(None, feeds), strict=True):
                                np.testing.assert_array_equal(first, second)

                            if not dynamic:
                                so_plain = ort.SessionOptions()
                                so_plain.log_severity_level = 3
                                so_plain.add_session_config_entry("ep.cuda.hyper_connection_hc8", "0")
                                plain_sess = ort.InferenceSession(model, so_plain, providers=["CUDAExecutionProvider"])
                                plain_out = plain_sess.run(None, feeds)
                                exp_plain = reference(inputs, dtype, C, H, ATTRS)
                                exp_plain = exp_plain if include_streams_out else exp_plain[:2]
                                for actual, expected in zip(plain_out, exp_plain, strict=True):
                                    np.testing.assert_allclose(actual, expected.numpy(), rtol=rtol, atol=atol)
                                self.assertFalse(np.array_equal(outputs[0], plain_out[0]))

    def test_hc8_split_decode_rounding_and_alignment(self):
        if not has_bf16_support() or torch.cuda.get_device_capability()[0] != 8:
            self.skipTest("Split HC8 decode requires CUDA SM 8.x")

        rows, C, H, R = 8, 4, 2048, 256
        dtype = torch.bfloat16
        inputs = make_inputs(dtype, rows, C, H, R, False, seed=17)
        inputs["streams"][:, ::2] = 1.0
        inputs["streams"][:, 1::2] = 1.5
        inputs["norm_scale"].fill_(1.0)
        inputs["inject_weight"][::2] = 3.0
        inputs["inject_weight"][1::2] = -2.0
        weights = {k: v for k, v in inputs.items() if k != "streams"}
        model = build_model(
            TP.BFLOAT16, C, H, R, False, ATTRS, weights=weights, native_pre_output=True
        ).SerializeToString()
        feeds = {"streams": inputs["streams"].numpy()}
        require_split = "ORT_TEST_ONLY_HC_REQUIRE_HC8_SPLIT"

        def session():
            so = ort.SessionOptions()
            so.add_session_config_entry("ep.cuda.hyper_connection_hc8", "1")
            return ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])

        def bind_pre_output(sess, output):
            binding = sess.io_binding()
            binding.bind_cpu_input("streams", feeds["streams"])
            binding.bind_output("pre_output", "cuda", output.device.index, TP.BFLOAT16, output.shape, output.data_ptr())
            return binding

        with mock.patch.dict(os.environ, {"ORT_HC8_NONCLUSTER": "0", require_split: "1"}):
            split = session()
            (gate,) = split.run(["post_gate"], feeds)
            _, expected_gate, _ = reference(inputs, dtype, C, H, ATTRS)
            np.testing.assert_allclose(gate, expected_gate.numpy(), rtol=0, atol=1e-3)

            # Shift by one BF16 element so the split kernel cannot make its packed output stores.
            storage = torch.empty(rows * H + 2, dtype=dtype, device="cuda")
            storage[[0, -1]] = 42
            output = storage[1:-1].view(rows, H)
            self.assertEqual(output.data_ptr() % 4, 2)
            binding = bind_pre_output(split, output)
            with self.assertRaisesRegex(Exception, "takes the Tc8Hc8 fallback"):
                split.run_with_iobinding(binding)

            os.environ[require_split] = "0"
            split.run_with_iobinding(binding)
            binding.synchronize_outputs()
            torch.testing.assert_close(storage[[0, -1]], torch.full_like(storage[:2], 42))

        with mock.patch.dict(os.environ, {"ORT_HC8_NONCLUSTER": "1", require_split: "0"}):
            tc8 = session()
            aligned = torch.empty_like(output)
            binding = bind_pre_output(tc8, aligned)
            tc8.run_with_iobinding(binding)
            binding.synchronize_outputs()
            torch.testing.assert_close(output, aligned, rtol=0, atol=0)
            os.environ[require_split] = "1"
            with self.assertRaisesRegex(Exception, "takes the Tc8Hc8 fallback"):
                tc8.run_with_iobinding(binding)

    def test_hc8_split_decode_with_prologue_and_omitted_streams_out(self):
        if not has_bf16_support() or torch.cuda.get_device_capability()[0] != 8:
            self.skipTest("Split HC8 decode requires CUDA SM 8.x")

        rows, C, H, R = 8, 4, 2048, 256
        dtype = torch.bfloat16
        inputs = make_inputs(dtype, rows, C, H, R, True, seed=71)
        weight_names = ("norm_scale", "down_weight", "up_weight", "inject_weight")
        weights = {name: inputs[name] for name in weight_names}
        model = build_model(
            TP.BFLOAT16, C, H, R, True, ATTRS, weights=weights, include_streams_out=False
        ).SerializeToString()
        feeds = {name: value.numpy() for name, value in inputs.items() if name not in weight_names}
        so = ort.SessionOptions()
        so.add_session_config_entry("ep.cuda.hyper_connection_hc8", "1")
        ref_inputs = dict(inputs)
        for name in ("down_weight", "up_weight"):
            ref_inputs[name] = hc8_dequantized(weights[name]).to(dtype).float()
        expected = reference(ref_inputs, dtype, C, H, ATTRS)

        with mock.patch.dict(os.environ, {"ORT_TEST_ONLY_HC_REQUIRE_HC8_SPLIT": "1"}):
            session = ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])
            actual = session.run(None, feeds)
        for output, reference_output in zip(actual, expected[:2], strict=True):
            np.testing.assert_allclose(output, reference_output.numpy(), rtol=0, atol=1e-3)

    @unittest.skipUnless(has_lazy_norm_support(), "the lazy pre-norm prefill needs compute capability 9.0")
    def test_hc8_lazy_norm_prefill(self):
        """From 1024 rows, SM 9.0 fuses the norm and the pre-mix into BF16 GEMMs over the hc8 weights on request.

        Covers both prologue modes and row counts that end inside a tile of 64, 128 and 256 rows. The streams must equal
        the cuBLAS path's bit for bit and the other outputs must match the reference.
        """
        if not provider_has_lazy_norm_kernels():
            self.skipTest("the CUDA provider was built without the SM 9.0 lazy pre-norm kernels")
        C, H, R = 4, 2048, 256
        dtype = DTYPES[TP.BFLOAT16]
        rtol, atol = tolerances(TP.BFLOAT16)
        weights = make_inputs(dtype, 1, C, H, R, False, seed=29)
        weights = {k: weights[k] for k in WEIGHT_NAMES}
        ref_weights = {
            k: hc8_dequantized(v).to(dtype).float() if k in ("down_weight", "up_weight") else v
            for k, v in weights.items()
        }
        for prologue in (False, True):
            model = build_model(TP.BFLOAT16, C, H, R, prologue, ATTRS, weights=weights)
            serialized = model.SerializeToString()
            lazy, off, over_fused_up = (
                lazy_norm_session(serialized, lazy_norm, fused_up)
                for lazy_norm, fused_up in (("1", None), (None, None), ("1", "1"))
            )
            for rows in (1023, 1024, 1025, 1217, 2049):
                with self.subTest(prologue=prologue, rows=rows):
                    inputs = {**make_inputs(dtype, rows, C, H, R, prologue, seed=rows), **weights}
                    feeds = {k: v.numpy() for k, v in inputs.items() if k not in WEIGHT_NAMES}
                    expected = reference({**inputs, **ref_weights}, dtype, C, H, ATTRS)
                    actual = self._run_lazy_norm(lazy, feeds, expected=rows >= 1024)
                    cublas = self._run_lazy_norm(off, feeds, expected=False)
                    for a, e in zip(actual, expected, strict=True):
                        np.testing.assert_allclose(a, e.numpy(), rtol=rtol, atol=atol)
                    np.testing.assert_array_equal(actual[2], cublas[2])
                    if rows >= 1024:
                        for a, e in zip(self._run_lazy_norm(over_fused_up, feeds), actual, strict=True):
                            np.testing.assert_array_equal(a, e)

            # The kernels need the post-mixed streams even when the node does not output them.
            two_outputs = lazy_norm_session(without_streams_out(model).SerializeToString(), "1", None)
            for a, e in zip(self._run_lazy_norm(two_outputs, feeds), actual[:2], strict=True):
                np.testing.assert_array_equal(a, e)

        with self.assertRaisesRegex(Exception, "ep.cuda.hyper_connection_lazy_norm"):
            lazy_norm_session(serialized, "yes", None)

    @unittest.skipUnless(has_lazy_norm_support(), "the lazy pre-norm prefill needs compute capability 9.0")
    def test_hc8_lazy_norm_nonfinite_rows_stay_local(self):
        """NaN and infinite rows propagate as on the cuBLAS path and leave the other rows of their tile alone."""
        if not provider_has_lazy_norm_kernels():
            self.skipTest("the CUDA provider was built without the SM 9.0 lazy pre-norm kernels")
        C, H, R = 4, 2048, 256
        dtype = DTYPES[TP.BFLOAT16]
        rtol, atol = tolerances(TP.BFLOAT16)
        weights = make_inputs(dtype, 1, C, H, R, False, seed=29)
        weights = {k: weights[k] for k in WEIGHT_NAMES}
        model = build_model(TP.BFLOAT16, C, H, R, False, ATTRS, weights=weights).SerializeToString()
        streams = make_inputs(dtype, 1024, C, H, R, False, seed=50)["streams"].numpy()
        streams[5, 0] = np.nan
        streams[70, 3000] = np.inf
        streams[1023, 8191] = -np.inf
        streams[9] = 0.0
        actual = self._run_lazy_norm(lazy_norm_session(model, "1", None), {"streams": streams})
        cublas = lazy_norm_session(model, "0", None).run(None, {"streams": streams})
        for a, e in zip(actual, cublas, strict=True):
            np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, equal_nan=True)
        self.assertEqual(np.unique(np.nonzero(~np.isfinite(actual[0]))[0]).tolist(), [5, 70, 1023])

    @unittest.skipUnless(has_lazy_norm_support(), "the lazy pre-norm prefill needs compute capability 9.0")
    def test_hc8_lazy_norm_overflowing_squares(self):
        """A branch whose squares overflow float32 is normalized to zeros, or to NaN where it is infinite.

        The cuBLAS path normalizes it first. The lazy path multiplies it by the weights first, which overflows, too.
        """
        if not provider_has_lazy_norm_kernels():
            self.skipTest("the CUDA provider was built without the SM 9.0 lazy pre-norm kernels")
        C, H, R = 4, 2048, 256
        dtype = DTYPES[TP.BFLOAT16]
        rtol, atol = tolerances(TP.BFLOAT16)
        largest = torch.finfo(dtype).max
        weights = make_inputs(dtype, 1, C, H, R, False, seed=29)
        weights = {k: weights[k] for k in WEIGHT_NAMES}
        for prologue in (False, True):
            with self.subTest(prologue=prologue):
                inputs = make_inputs(dtype, 1100, C, H, R, prologue, seed=54)
                streams = inputs["streams"].view(-1, C, H)
                streams[3, 1] = largest
                streams[64] = -largest
                streams[65, 2, 9] = 2.0**64
                streams[66] *= 2.0**50  # in range
                streams[130, 0] = largest
                streams[130, 0, 7] = np.inf
                streams[1099, 3] = largest  # in the partial last tile
                nan_rows = [130]
                if prologue:
                    # The post-mix makes these rows large and infinite.
                    inputs["prev_post_gate"][200:202] = 2.0
                    inputs["prev_block_output"][200] = largest / 4
                    inputs["prev_block_output"][201] = largest
                    nan_rows.append(201)
                model = build_model(TP.BFLOAT16, C, H, R, prologue, ATTRS, weights=weights).SerializeToString()
                feeds = {k: v.numpy() for k, v in inputs.items() if k not in WEIGHT_NAMES}
                actual = self._run_lazy_norm(lazy_norm_session(model, "1", None), feeds)
                cublas = lazy_norm_session(model, "0", None).run(None, feeds)
                for a, e in zip(actual, cublas, strict=True):
                    np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, equal_nan=True)
                for a in actual[:2]:
                    self.assertEqual(np.unique(np.nonzero(~np.isfinite(a))[0]).tolist(), nan_rows)
                np.testing.assert_array_equal(actual[0][64], np.float32(0.0))
                np.testing.assert_array_equal(actual[1][64], np.float32(ATTRS["gate_mul"] * 0.5))

    @unittest.skipUnless(has_lazy_norm_support(), "the lazy pre-norm prefill needs compute capability 9.0")
    def test_hc8_lazy_norm_closed_gates(self):
        """A nearly closed gate keeps its relative precision, and a large branch behind one does not absorb the others.

        The large branch is the last one, so that adding it before its gate would round the sum of the others away. All
        activations of the bottleneck are equal, so the up weights prescribe the gate inputs, from -80 to -2 over the
        features. Both paths must match FP64 up to the rounding of a stream, a gate and a gate input to BF16.
        """
        if not provider_has_lazy_norm_kernels():
            self.skipTest("the CUDA provider was built without the SM 9.0 lazy pre-norm kernels")
        C, H, R = 4, 2048, 256
        dtype = DTYPES[TP.BFLOAT16]
        closed, opened = torch.linspace(-80.0, -2.0, H), torch.full((H,), 2.0)
        for name, last_scale, others in (("large_closed_branch", 2.0**30, opened), ("all_closed", 1.0, closed)):
            with self.subTest(name=name):
                streams = make_inputs(dtype, 1024, C, H, R, False, seed=56)["streams"].view(-1, C, H)
                streams[:, 0] = 1.0  # normalized to ones: every down projection is 1 / silu_alpha
                down_weight = torch.zeros(C, H, R)
                down_weight[0] = 1.0 / (H * ATTRS["silu_alpha"])
                activation = torch.sigmoid(torch.tensor(1.0))
                up = torch.cat((others, others, others, closed)) / (R * activation)
                weights = {
                    "norm_scale": torch.tensor([1.0, 1.0, 1.0, last_scale])[:, None].repeat(1, H).view(-1),
                    "down_weight": down_weight.view(-1, R),
                    "up_weight": up[None].repeat(R, 1),
                    "inject_weight": torch.zeros(C * H, C),
                }
                model = build_model(TP.BFLOAT16, C, H, R, False, ATTRS, weights=weights).SerializeToString()
                feeds = {"streams": streams.reshape(-1, C * H).numpy()}

                terms, gate_input, _ = fp64_terms(streams, weights, C, ATTRS)
                bound = 2.0**-7 * (terms.abs() * (3.0 + gate_input.abs())).sum(1)
                for path, outputs in (
                    ("lazy", self._run_lazy_norm(lazy_norm_session(model, "1", None), feeds)),
                    ("cuBLAS", lazy_norm_session(model, "0", None).run(None, feeds)),
                ):
                    error = (torch.from_numpy(outputs[0]).double() - terms.sum(1)).abs() / bound
                    self.assertLessEqual(error.max().item(), 1.0, path)

    @unittest.skipUnless(has_lazy_norm_support(), "the lazy pre-norm prefill needs compute capability 9.0")
    def test_hc8_lazy_norm_keeps_inject_precision(self):
        """norm_scale * inject_weight keeps all its bits, so products that cancel give the reference's gate exactly."""
        if not provider_has_lazy_norm_kernels():
            self.skipTest("the CUDA provider was built without the SM 9.0 lazy pre-norm kernels")
        C, H, R = 4, 2048, 256
        dtype = DTYPES[TP.BFLOAT16]
        attrs = {**ATTRS, "epsilon": 1e-30, "gate_div": 1.0, "gate_mul": 1.0}
        weights = make_inputs(dtype, 1, C, H, R, False, seed=29)
        weights = {k: weights[k] for k in WEIGHT_NAMES}
        even = torch.arange(C * H) % 2 == 0
        weights["norm_scale"] = torch.where(even, 129 / 128, 1.0)
        weights["inject_weight"] = torch.where(even, 129 / 128, -130 / 128)[:, None].repeat(1, C)
        model = build_model(TP.BFLOAT16, C, H, R, False, attrs, weights=weights).SerializeToString()
        streams = make_inputs(dtype, 1024, C, H, R, False, seed=51)["streams"].numpy()
        streams[:512] = 1.0
        actual = self._run_lazy_norm(lazy_norm_session(model, "1", None), {"streams": streams})
        # Each pair of features adds (129/128)^2 - 130/128 = 2^-14 to the gate input, which is 0.25 in all; rounding
        # norm_scale * inject_weight to BF16 would lose these terms and give sigmoid(0).
        np.testing.assert_array_equal(actual[1][:512], np.float32(0.5625))  # BF16 sigmoid(0.25)

    @unittest.skipUnless(has_lazy_norm_support(), "the lazy pre-norm prefill needs compute capability 9.0")
    def test_hc8_lazy_norm_out_of_range_weights_fall_back(self):
        """Weights whose folded values or raw products could overflow float32 keep the norm-first path.

        The lazy path multiplies the raw streams by norm_scale * weight and normalizes afterwards. It also needs the
        weights as constant initializers, whose range PrePack checks.
        """
        if not provider_has_lazy_norm_kernels():
            self.skipTest("the CUDA provider was built without the SM 9.0 lazy pre-norm kernels")
        C, H, R = 4, 2048, 256
        K = C * H
        dtype = DTYPES[TP.BFLOAT16]
        rtol, atol = tolerances(TP.BFLOAT16)
        base = make_inputs(dtype, 1, C, H, R, False, seed=29)
        base = {k: base[k] for k in WEIGHT_NAMES}
        zeros = np.zeros((1024, K), np.float32)
        cases = (
            # Zero streams: norm_scale * inject_weight = 2^200 would turn the zero gate input into NaN.
            ("inject_fold", {"norm_scale": torch.full((K,), 2.0**100), "inject_weight": torch.full((K, C), 2.0**100)}),
            # Zero streams: norm_scale * down_weight overflows, and NaN would reach pre_output.
            ("down_fold", {"norm_scale": torch.full((K,), 2.0**120), "down_weight": base["down_weight"] * 2.0**16}),
            # Streams 2^50 normalize to 1, so the gate input is 1, but the raw inject product 2^141 overflows.
            ("inject_product", {"norm_scale": torch.ones(K), "inject_weight": torch.full((K, C), 2.0**80)}),
            # Zero streams with norm_scale = reduction_scale = 2^100: pre_output is zero.
            ("reduction_scale", {"norm_scale": torch.full((K,), 2.0**100)}),
        )
        for name, overrides in cases:
            with self.subTest(name=name):
                attrs = dict(ATTRS)
                streams = zeros
                if name == "inject_product":
                    attrs["gate_div"] = 2.0**93
                    streams = np.full((1024, K), 2.0**50, np.float32)
                elif name == "reduction_scale":
                    attrs["reduction_scale"] = 2.0**100
                weights = {**base, **overrides}
                model = build_model(TP.BFLOAT16, C, H, R, False, attrs, weights=weights).SerializeToString()
                actual = self._run_lazy_norm(lazy_norm_session(model, "1", None), {"streams": streams}, expected=False)
                cublas = lazy_norm_session(model, "0", None).run(None, {"streams": streams})
                for a, e in zip(actual, cublas, strict=True):
                    np.testing.assert_array_equal(a, e)
                ref_weights = {
                    k: hc8_dequantized(v).to(dtype).float() if k in ("down_weight", "up_weight") else v
                    for k, v in weights.items()
                }
                expected = reference({"streams": torch.from_numpy(streams), **ref_weights}, dtype, C, H, attrs)
                for a, e in zip(actual[:2], expected[:2], strict=True):
                    self.assertTrue(np.isfinite(a).all())
                    np.testing.assert_allclose(a, e.numpy(), rtol=rtol, atol=atol)

        # Squares that underflow without an epsilon: normalizing first gives infinities whose products are NaN.
        model = build_model(TP.BFLOAT16, C, H, R, False, {**ATTRS, "epsilon": 0.0}, weights=base).SerializeToString()
        streams = make_inputs(dtype, 1024, C, H, R, False, seed=55)["streams"].numpy() * np.float32(2.0**-90)
        actual = self._run_lazy_norm(lazy_norm_session(model, "1", None), {"streams": streams}, expected=False)
        self.assertTrue(np.isnan(actual[1]).all())
        for a, e in zip(actual, lazy_norm_session(model, "0", None).run(None, {"streams": streams}), strict=True):
            np.testing.assert_array_equal(a, e)

        # norm_scale as a graph input: PrePack cannot check it.
        model = build_model(TP.BFLOAT16, C, H, R, False, ATTRS, weights=base, dynamic=("norm_scale",))
        feeds = {
            "streams": make_inputs(dtype, 1024, C, H, R, False, seed=53)["streams"].numpy(),
            "norm_scale": base["norm_scale"].numpy(),
        }
        serialized = model.SerializeToString()
        actual = self._run_lazy_norm(lazy_norm_session(serialized, "1", None), feeds, expected=False)
        for a, e in zip(actual, lazy_norm_session(serialized, "0", None).run(None, feeds), strict=True):
            np.testing.assert_array_equal(a, e)

    @unittest.skipUnless(has_lazy_norm_support(), "the lazy pre-norm prefill needs compute capability 9.0")
    def test_hc8_lazy_norm_underflowing_weights(self):
        """norm_scale * weight = 2^-134 vanishes in BF16, and a tiny gate_div or a huge silu_alpha would amplify the loss.

        The lazy path therefore has a limit for both. Beyond, just outside and at the limit both paths must match FP64.
        """
        if not provider_has_lazy_norm_kernels():
            self.skipTest("the CUDA provider was built without the SM 9.0 lazy pre-norm kernels")
        C, H, R = 4, 2048, 256
        rtol, _ = tolerances(TP.BFLOAT16)
        streams = (2.0 ** (torch.arange(1024) % 32))[:, None].repeat(1, C * H)  # normalized to ones
        even = torch.arange(C * H) % 2 == 0
        weights = {
            "down_weight": torch.full((C * H, R), 2.0**-7),
            "up_weight": torch.full((R, C * H), 2.0**-7),
            "inject_weight": torch.full((C * H, C), 2.0**-54),
        }
        below, above = (float(np.nextafter(np.float32(v), np.float32(to))) for v, to in ((2.0**-40, 0), (2.0**8, 1e9)))
        # norm_scale of the even and of the odd features, whose products always vanish. Without the loss, all products
        # together give inject / gate_div = 0.5 or 1 in the first three cases and down * silu_alpha = 1 in the others.
        cases = (
            ("tiny_gate_div", 2.0**-80, 2.0**-80, {"gate_div": 2.0**-120}, False),
            ("gate_div_below_limit", 4.0, 2.0**-80, {"gate_div": below}, False),
            ("gate_div_at_limit", 4.0, 2.0**-80, {"gate_div": 2.0**-40}, True),
            ("huge_silu_alpha", 2.0**-127, 2.0**-127, {"silu_alpha": 2.0**121, "reduction_scale": 2.0**125}, False),
            ("silu_alpha_above_limit", 2.0**-13, 2.0**-127, {"silu_alpha": above, "reduction_scale": 2.0**11}, False),
            ("silu_alpha_at_limit", 2.0**-13, 2.0**-127, {"silu_alpha": 2.0**8, "reduction_scale": 2.0**11}, True),
        )
        for name, scale_even, scale_odd, overrides, expected in cases:
            with self.subTest(name=name):
                attrs = {**ATTRS, **overrides}
                weights["norm_scale"] = torch.where(even, scale_even, scale_odd)
                model = build_model(TP.BFLOAT16, C, H, R, False, attrs, weights=weights).SerializeToString()
                terms, _, post_gate = fp64_terms(streams, weights, C, attrs)
                for lazy_norm, lazy in (("1", expected), ("0", False)):
                    session = lazy_norm_session(model, lazy_norm, None)
                    outputs = self._run_lazy_norm(session, {"streams": streams.numpy()}, expected=lazy)
                    np.testing.assert_allclose(outputs[0], terms.sum(1).numpy(), rtol=rtol)
                    np.testing.assert_allclose(outputs[1], post_gate.numpy(), rtol=rtol)

    @unittest.skipUnless(has_lazy_norm_support(), "the lazy pre-norm prefill needs compute capability 9.0")
    def test_hc8_lazy_norm_premix_scales_in_order(self):
        """The pre-mix normalizes each stream before applying norm_scale, and reduction_scale after the branch sum.

        Multiplying by norm_scale * reduction_scale first would overflow constant streams of 1024 for
        reduction_scale = 2^120, and turn zero streams into NaN where norm_scale * reduction_scale overflows.
        """
        if not provider_has_lazy_norm_kernels():
            self.skipTest("the CUDA provider was built without the SM 9.0 lazy pre-norm kernels")
        C, H, R = 4, 2048, 256
        K = C * H
        dtype = DTYPES[TP.BFLOAT16]
        rtol, atol = tolerances(TP.BFLOAT16)
        base = make_inputs(dtype, 1, C, H, R, False, seed=29)
        base = {k: base[k] for k in WEIGHT_NAMES}
        large = torch.ones(K)
        large[::512] = 2.0**30
        streams = make_inputs(dtype, 1024, C, H, R, False, seed=52)["streams"].numpy()
        streams[:256] = 0.0
        streams[256:512] = 1024.0
        for norm_scale, reduction_scale in ((torch.ones(K), 2.0**120), (large, 2.0**100)):
            with self.subTest(reduction_scale=reduction_scale):
                attrs = {**ATTRS, "reduction_scale": reduction_scale}
                weights = {**base, "norm_scale": norm_scale}
                model = build_model(TP.BFLOAT16, C, H, R, False, attrs, weights=weights).SerializeToString()
                actual = self._run_lazy_norm(lazy_norm_session(model, "1", None), {"streams": streams})
                cublas = lazy_norm_session(model, "0", None).run(None, {"streams": streams})
                np.testing.assert_array_equal(actual[0][:256], np.float32(0.0))
                np.testing.assert_allclose(actual[0][256:512], cublas[0][256:512], rtol=rtol, atol=atol)
                self.assertFalse(np.isnan(actual[0]).any())

    def test_hc8_fused_up_prefill(self):
        """ep.cuda.hyper_connection_hc8_fused_up opts prefill rows (>= 64) into the fused hc8 up kernel.

        The fused kernel quantizes the down activations to INT8, so it is off by default: without the option the
        result matches the cuBLAS path over the dequantized weights; with it the result stays close to that path.
        Both prologue modes are covered, and the last row of the partial 65-row case carries an outlier activation.
        """
        C, H, R = 4, 2048, 256
        weight_names = ("norm_scale", "down_weight", "up_weight", "inject_weight")
        for io_elem in HALF_TYPES:
            dtype = DTYPES[io_elem]
            rtol, atol = tolerances(io_elem)
            weights = make_inputs(dtype, 1, C, H, R, False, seed=29)
            weights = {k: weights[k] for k in weight_names}
            ref_weights = dict(weights)
            for name in ("down_weight", "up_weight"):
                ref_weights[name] = hc8_dequantized(weights[name]).to(dtype).float()
            for prologue in (False, True):
                model = build_model(io_elem, C, H, R, prologue, ATTRS, weights=weights).SerializeToString()
                sessions = {}
                for fused_up in (None, "0", "1"):
                    so = ort.SessionOptions()
                    so.log_severity_level = 3
                    so.use_deterministic_compute = True
                    so.add_session_config_entry("ep.cuda.hyper_connection_hc8", "1")
                    if fused_up is not None:
                        so.add_session_config_entry("ep.cuda.hyper_connection_hc8_fused_up", fused_up)
                    sessions[fused_up] = ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])
                for rows in (64, 65, 129):
                    with self.subTest(io_elem=io_elem, prologue=prologue, rows=rows):
                        inputs = {**make_inputs(dtype, rows, C, H, R, prologue, seed=40 + rows), **weights}
                        if rows == 65:
                            # One large channel widens that row's activation range, coarsening its INT8 steps.
                            inputs["streams"][-1, 3] = 32.0
                        feeds = {k: v.numpy() for k, v in inputs.items() if k not in weight_names}
                        exp_pre, exp_gate, exp_streams = reference({**inputs, **ref_weights}, dtype, C, H, ATTRS)
                        default = sessions[None].run(None, feeds)
                        np.testing.assert_allclose(default[0], exp_pre.numpy(), rtol=rtol, atol=atol)
                        np.testing.assert_allclose(default[1], exp_gate.numpy(), rtol=rtol, atol=atol)
                        np.testing.assert_allclose(default[2], exp_streams.numpy(), rtol=rtol, atol=atol)
                        for actual, expected in zip(sessions["0"].run(None, feeds), default, strict=True):
                            np.testing.assert_array_equal(actual, expected)

                        pre, gate, streams_out = sessions["1"].run(None, feeds)
                        # INT8 activations perturb only the up projection, which feeds pre_output through a sigmoid.
                        np.testing.assert_allclose(pre, exp_pre.numpy(), rtol=5e-2, atol=3e-2)
                        np.testing.assert_allclose(gate, exp_gate.numpy(), rtol=rtol, atol=atol)
                        np.testing.assert_allclose(streams_out, exp_streams.numpy(), rtol=rtol, atol=atol)
                        if not hc8_fused_up_dispatches():
                            # Older devices and pre-SM80 kernel images fall back to the cuBLAS path.
                            for actual, expected in zip((pre, gate, streams_out), default, strict=True):
                                np.testing.assert_array_equal(actual, expected)
                        elif rows == 65:
                            self.assertFalse(np.array_equal(pre, default[0]), "fused up did not dispatch")
                            for actual, expected in zip(
                                sessions["1"].run(None, feeds), (pre, gate, streams_out), strict=True
                            ):
                                np.testing.assert_array_equal(actual, expected)

        so = ort.SessionOptions()
        so.add_session_config_entry("ep.cuda.hyper_connection_hc8", "1")
        so.add_session_config_entry("ep.cuda.hyper_connection_hc8_fused_up", "yes")
        with self.assertRaisesRegex(Exception, "ep.cuda.hyper_connection_hc8_fused_up"):
            ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])

    def test_hc8_fused_up_propagates_nan(self):
        """A NaN activation row stays NaN through the fused hc8 up kernel's INT8 quantization, as on the cuBLAS path."""
        C, H, R = 4, 2048, 256
        weight_names = ("norm_scale", "down_weight", "up_weight", "inject_weight")
        for io_elem in HALF_TYPES:
            dtype = DTYPES[io_elem]
            use_w8a8 = has_w8a8_support()
            weights = make_inputs(dtype, 1, C, H, R, False, seed=29)
            weights = {k: weights[k] for k in weight_names}
            model = build_model(io_elem, C, H, R, False, ATTRS, weights=weights).SerializeToString()
            unfused_session = hc8_session(model, "0", "0")
            # Fused up alone, and on SM120+ and SM 8.9 also with the W8A8 down path.
            w8a8_modes = ("0", "1") if use_w8a8 else ("0",)
            rows = 257 if use_w8a8 else 64
            streams = make_inputs(dtype, rows, C, H, R, False, seed=50)["streams"].numpy()
            streams[5, 0] = np.nan  # The row's norm, and so its whole down activation row, become NaN.
            unfused = unfused_session.run(None, {"streams": streams})
            for w8a8_mode in w8a8_modes:
                with self.subTest(io_elem=io_elem, w8a8_mode=w8a8_mode):
                    fused_session = hc8_session(model, "1", w8a8_mode)
                    pre, gate, streams_out = fused_session.run(None, {"streams": streams})
                    self.assertTrue(np.isnan(unfused[0][5]).all())
                    self.assertTrue(np.isnan(pre[5]).all())
                    self.assertTrue(np.isfinite(np.delete(pre, 5, axis=0)).all())
                    self.assertTrue(np.isnan(gate[5]).all())
                    np.testing.assert_allclose(pre, unfused[0], rtol=5e-2, atol=3e-2)
                    rtol, atol = tolerances(io_elem)
                    if w8a8_mode == "1":
                        # The injection reads the INT8 normalized streams.
                        np.testing.assert_allclose(gate, unfused[1], rtol=3e-2, atol=2e-2)
                    else:
                        np.testing.assert_allclose(gate, unfused[1], rtol=rtol, atol=atol)
                    np.testing.assert_allclose(streams_out, unfused[2], rtol=rtol, atol=atol)

    def test_hc8_fused_up_preserves_infinities(self):
        C, H, R = 4, 2048, 256
        use_w8a8 = has_w8a8_support()
        rows = 257 if use_w8a8 else 64
        streams = np.ones((rows, C * H), dtype=np.float32)
        streams[5] = 0.0
        streams[5, :512] = 1.0
        weights = {
            "norm_scale": torch.ones(C * H),
            "down_weight": torch.zeros(C * H, R),
            "up_weight": torch.ones(R, C * H),
            "inject_weight": torch.zeros(C * H, C),
        }
        # Only row 5 has a small enough RMS to overflow the first two FP16 down outputs.
        weights["down_weight"][:512, :2] = 72.0
        for second_weight in (-0.5, 0.5):
            weights["up_weight"][1] = second_weight
            model = build_model(TP.FLOAT16, C, H, R, False, ATTRS, weights=weights).SerializeToString()
            unfused = hc8_session(model, "0", "0").run(None, {"streams": streams})
            if second_weight < 0:
                self.assertTrue(np.isnan(unfused[0][5]).all())
            else:
                self.assertTrue(np.isfinite(unfused[0]).all())
            for w8a8_mode in ("0", "1") if use_w8a8 else ("0",):
                with self.subTest(second_weight=second_weight, w8a8_mode=w8a8_mode):
                    fused = hc8_session(model, "1", w8a8_mode).run(None, {"streams": streams})
                    self.assertTrue(np.isfinite(np.delete(fused[0], 5, axis=0)).all())
                    np.testing.assert_allclose(fused[0], unfused[0], rtol=5e-2, atol=3e-2, equal_nan=True)
                    np.testing.assert_allclose(fused[1], unfused[1], rtol=5e-2, atol=3e-2, equal_nan=True)

    def test_hc8_w8a8_down_prefill(self):
        if not has_w8a8_support():
            self.skipTest("W8A8 down prefill needs CUDA SM120+ or SM 8.9")
        for hidden in (2048, 2560):
            with self.subTest(hidden=hidden):
                self._check_hc8_w8a8_down_prefill(hidden)

    def _check_hc8_w8a8_down_prefill(self, hidden):
        C, H, R = 4, hidden, 256
        weight_names = ("norm_scale", "down_weight", "up_weight", "inject_weight")
        for io_elem in HALF_TYPES:
            dtype = DTYPES[io_elem]
            inputs = make_inputs(dtype, 1, C, H, R, False, seed=29)
            weights = {k: inputs[k] for k in weight_names}
            for prologue in (False, True):
                model = build_model(io_elem, C, H, R, prologue, ATTRS, weights=weights).SerializeToString()
                with mock.patch.dict(os.environ):
                    os.environ.pop("ORT_HC8_W8A8_DOWN_PREFILL", None)
                    fallback = hc8_session(model, "1", None, deterministic=True)
                w8a8 = hc8_session(model, "1", "1", deterministic=True)
                for rows in (256, 257):
                    with self.subTest(io_elem=io_elem, prologue=prologue, rows=rows):
                        inputs = make_inputs(dtype, rows, C, H, R, prologue, seed=rows)
                        feeds = {k: v.numpy() for k, v in inputs.items() if k not in weight_names}
                        expected = fallback.run(None, feeds)
                        actual = w8a8.run(None, feeds)
                        if hc8_fused_up_dispatches():
                            self.assertFalse(np.array_equal(actual[0], expected[0]), "W8A8 down did not dispatch")
                        else:
                            np.testing.assert_array_equal(actual[0], expected[0])
                        np.testing.assert_allclose(actual[0], expected[0], rtol=5e-2, atol=3e-2)
                        np.testing.assert_allclose(actual[1], expected[1], rtol=3e-2, atol=2e-2)
                        np.testing.assert_array_equal(actual[2], expected[2])
                        for result, first in zip(w8a8.run(None, feeds), actual, strict=True):
                            np.testing.assert_array_equal(result, first)
                        if prologue:
                            # A NaN from the post-mix makes the row's normalized streams non-finite, so W8A8
                            # recomputes the row from the inputs after the post-mix.
                            feeds["prev_block_output"][3, 0] = np.nan
                            expected = fallback.run(None, feeds)
                            actual = w8a8.run(None, feeds)
                            self.assertTrue(np.isnan(actual[0][3]).all())
                            self.assertTrue(np.isfinite(np.delete(actual[0], 3, axis=0)).all())
                            np.testing.assert_allclose(actual[0], expected[0], rtol=5e-2, atol=3e-2, equal_nan=True)
                            np.testing.assert_allclose(actual[1], expected[1], rtol=3e-2, atol=2e-2, equal_nan=True)
                            np.testing.assert_array_equal(actual[2], expected[2])
        for bad in ("yes", "2"):
            with self.assertRaisesRegex(Exception, HC8_W8A8_OPTION):
                hc8_session(model, "1", bad)

    def test_hc8_w8a8_down_prefill_row_chunks(self):
        """Rows beyond one 8192-row scratch chunk give the same per-row results as separate shorter runs."""
        if not has_w8a8_support():
            self.skipTest("W8A8 down prefill needs CUDA SM120+ or SM 8.9")
        C, H, R = 4, 2560, 256
        chunk_rows = 8192
        rows = chunk_rows + 257
        weight_names = ("norm_scale", "down_weight", "up_weight", "inject_weight")
        inputs = make_inputs(torch.float16, rows, C, H, R, True, seed=31)
        weights = {k: inputs[k] for k in weight_names}
        model = build_model(TP.FLOAT16, C, H, R, True, ATTRS, weights=weights).SerializeToString()
        session = hc8_session(model, "1", "1", deterministic=True)
        feeds = {k: v.numpy() for k, v in inputs.items() if k not in weight_names}
        full = session.run(None, feeds)
        for start, stop in ((0, chunk_rows), (chunk_rows, rows)):
            part = session.run(None, {k: v[start:stop] for k, v in feeds.items()})
            for actual, expected in zip(full, part, strict=True):
                np.testing.assert_array_equal(actual[start:stop], expected)
        fallback = hc8_session(model, "1", "0", deterministic=True).run(None, feeds)
        np.testing.assert_allclose(full[0], fallback[0], rtol=5e-2, atol=3e-2)
        np.testing.assert_allclose(full[1], fallback[1], rtol=3e-2, atol=2e-2)
        np.testing.assert_array_equal(full[2], fallback[2])

    def test_hc8_w8a8_normalized_outlier(self):
        """A row whose FP16 normalized streams overflow is recomputed exactly, including signed infinities.

        The other rows show the trade-off of the INT8 normalized streams: the 2000x norm weight of channel 0 sets the
        row scale, so the much smaller channels lose precision (W8A8 still dispatches for them).
        """
        if not has_w8a8_support():
            self.skipTest("W8A8 down prefill needs CUDA SM120+ or SM 8.9")
        C, H, R = 4, 2048, 256
        K = C * H
        weights = {
            "norm_scale": torch.ones(K),
            "down_weight": torch.full((K, R), 0.001),
            "up_weight": torch.full((R, K), 0.000125),
            "inject_weight": torch.zeros(K, C),
        }
        weights["inject_weight"][0] = 0.001
        weights["inject_weight"][1] = 4.0
        weights["norm_scale"][0] = 2000.0
        streams = np.ones((257, K), dtype=np.float32)
        # This row overflows only when hn is rounded to FP16, not in the FP32 norm calculation.
        streams[-1] = 0.0
        streams[-1, 0] = 1.0
        model = build_model(TP.FLOAT16, C, H, R, False, ATTRS, weights=weights).SerializeToString()
        feeds = {"streams": streams}
        expected = hc8_session(model, "1", "0").run(None, feeds)
        actual = hc8_session(model, "1", "1").run(None, feeds)
        if hc8_fused_up_dispatches():
            self.assertFalse(np.array_equal(actual[0][:-1], expected[0][:-1]), "W8A8 down did not dispatch")
        self.assertTrue(np.isposinf(expected[0][-1, 0]))
        np.testing.assert_array_equal(expected[1][-1], np.full(C, 2.0))
        np.testing.assert_array_equal(actual[0][-1], expected[0][-1])
        np.testing.assert_array_equal(actual[1][-1], expected[1][-1])
        np.testing.assert_array_equal(actual[2], expected[2])

    def test_hc8_w8a8_preserves_small_weight_groups(self):
        if not has_w8a8_support():
            self.skipTest("W8A8 down prefill needs CUDA SM120+ or SM 8.9")
        C, H, R = 4, 2048, 256
        K = C * H
        weights = {
            "norm_scale": torch.ones(K),
            "down_weight": torch.full((K, R), 0.001),
            "up_weight": torch.full((R, K), 0.01),
            "inject_weight": torch.zeros(K, C),
        }
        weights["down_weight"][:32] = 1.0
        streams = np.ones((256, K), dtype=np.float32)
        streams[:, :32] = 0.0
        model = build_model(TP.FLOAT16, C, H, R, False, ATTRS, weights=weights).SerializeToString()
        feeds = {"streams": streams}
        expected = hc8_session(model, "1", "0").run(None, feeds)
        actual = hc8_session(model, "1", "1").run(None, feeds)
        self.assertGreater(float(expected[0][0, 100]), 0.95)
        np.testing.assert_array_equal(actual[0], expected[0])

    def test_hc8_w8a8_bf16_range(self):
        if not has_w8a8_support():
            self.skipTest("W8A8 down prefill needs CUDA SM120+ or SM 8.9")
        C, H, R = 4, 2048, 256
        streams = np.ones((256, C * H), dtype=np.float32)
        for exponent in (-125, -120, -110, 120):
            with self.subTest(exponent=exponent):
                wide_down = exponent > 0
                gate_div = 1.0 if wide_down else 2.0 ** (exponent + 120 + 13)
                weights = {
                    "norm_scale": torch.full((C * H,), 2.0**exponent),
                    "down_weight": torch.full((C * H, R), 1.0 / 128 if wide_down else 0.0),
                    "up_weight": torch.zeros(R, C * H),
                    "inject_weight": torch.full((C * H, C), 0.0 if wide_down else 2.0**120),
                }
                attrs = {**ATTRS, "gate_div": gate_div}
                if exponent == -120:
                    attrs["reduction_scale"] = 2.0**127
                model = build_model(TP.BFLOAT16, C, H, R, False, attrs, weights=weights).SerializeToString()
                pre, gate, _ = hc8_session(model, "1", "1").run(None, {"streams": streams})
                np.testing.assert_allclose(pre, 2.0 ** (exponent + 1) * attrs["reduction_scale"], rtol=1e-2, atol=0)
                np.testing.assert_allclose(gate, 1.0 if wide_down else 2.0 / (1.0 + np.exp(-1.0)), rtol=1e-2, atol=0)

    def test_hc8_w8a8_wide_pre_scale(self):
        """hn_amax * reduction_scale / 127 exceeds FP32 while the PreMix output does not; the scale stays double."""
        if not has_w8a8_support():
            self.skipTest("W8A8 down prefill needs CUDA SM120+ or SM 8.9")
        C, H, R = 4, 2048, 256
        K = C * H
        feeds = {"streams": np.ones((256, K), dtype=np.float32)}
        # (norm_scale, down, up, reduction_scale). In the first case the up logits are about -2^132, so every gate and
        # the PreMix output are 0. In the second the normalized streams are 2^20 and the down outputs -16, so the
        # ScaledSiLU outputs are about -0.072 and the up logits about -16: the PreMix output is about
        # 2^120 * 4 * 2^20 * sigmoid(-16), or 6e35, though the INT8 scale 2^140 / 127 is not a float.
        sparse_down = torch.zeros(K, R)
        sparse_down[0] = -(2.0**-16)
        cases = (
            (2.0**120, torch.full((K, R), 1.0 / 128), -1.0, 2.0**20),
            (2.0**20, sparse_down, 0.875, 2.0**120),
        )
        for norm, down, up, reduction_scale in cases:
            weights = {
                "norm_scale": torch.full((K,), norm),
                "down_weight": down,
                "up_weight": torch.full((R, K), up),
                "inject_weight": torch.zeros(K, C),
            }
            attrs = {**ATTRS, "reduction_scale": reduction_scale}
            model = build_model(TP.BFLOAT16, C, H, R, False, attrs, weights=weights).SerializeToString()
            expected = hc8_session(model, "0", "0").run(["pre_output"], feeds)[0]
            if norm > 2.0**64:
                np.testing.assert_array_equal(expected, np.zeros_like(expected))
            else:
                self.assertTrue(((expected > 1e35) & (expected < 1e36)).all())
            for w8a8 in ("0", "1"):
                with self.subTest(norm=norm, w8a8=w8a8):
                    pre = hc8_session(model, "1", w8a8).run(["pre_output"], feeds)[0]
                    np.testing.assert_allclose(pre, expected, rtol=5e-2, atol=0)

    def test_hc8_w8a8_fp16_decode_overflow_falls_back(self):
        """W8A8 keeps the grouped weights when an FP16 group decode q * scale overflows (NaN from 0 * Inf)."""
        if not has_w8a8_support():
            self.skipTest("W8A8 down prefill needs CUDA SM120+ or SM 8.9")
        C, H, R = 4, 2048, 256
        K = C * H
        feeds = {"streams": np.zeros((256, K), dtype=np.float32)}
        # 65504 packs as q = 127 with scale 516, whose product rounds to +Inf; 65000 decodes to 64992.
        for value, overflows in ((65504.0, True), (65000.0, False)):
            weights = {
                "norm_scale": torch.ones(K),
                "down_weight": torch.full((K, R), value),
                "up_weight": torch.ones(R, K),
                "inject_weight": torch.zeros(K, C),
            }
            model = build_model(TP.FLOAT16, C, H, R, False, ATTRS, weights=weights).SerializeToString()
            expected = hc8_session(model, "1", "0").run(["pre_output"], feeds)[0]
            with self.subTest(value=value):
                self.assertEqual(bool(np.isnan(expected).all()), overflows)
                actual = hc8_session(model, "1", "1").run(["pre_output"], feeds)[0]
                np.testing.assert_array_equal(actual, expected)

    def test_hc8_w8a8_nonfinite_weight_scale(self):
        if not has_w8a8_support():
            self.skipTest("W8A8 down prefill needs CUDA SM120+ or SM 8.9")
        C, H, R = 4, 2048, 256
        K = C * H
        weights = {
            "norm_scale": torch.ones(K),
            "down_weight": torch.full((K, R), 2.0**30),
            "up_weight": torch.ones(R, K),
            "inject_weight": torch.zeros(K, C),
        }
        model = build_model(TP.BFLOAT16, C, H, R, False, ATTRS, weights=weights).SerializeToString()
        feeds = {"streams": np.ones((256, K), dtype=np.float32)}
        expected = hc8_session(model, "1", "0").run(["pre_output"], feeds)[0]
        actual = hc8_session(model, "1", "1").run(["pre_output"], feeds)[0]
        self.assertTrue(np.isnan(expected).all())
        np.testing.assert_array_equal(actual, expected)

    def test_zero_rows(self):
        C, H, R = 4, 64, 16
        inputs = make_inputs(torch.float16, 0, C, H, R, False, seed=7)
        session = self.cache.get(TP.FLOAT16, C, H, R, False, ATTRS)
        pre, gate, streams_out = session.run(None, {k: v.numpy() for k, v in inputs.items()})
        self.assertEqual(pre.shape, (0, H))
        self.assertEqual(gate.shape, (0, C))
        self.assertEqual(streams_out.shape, (0, C * H))

    def test_unfused_prologue_without_streams_out(self):
        """When streams_out is omitted on the unfused path with a prologue, pre_output and post_gate stay exact."""
        C, H, R = 4, 64, 16
        rows = 16
        K = C * H
        weight_names = ("norm_scale", "down_weight", "up_weight", "inject_weight")
        for io_elem in HALF_TYPES:
            dtype = DTYPES[io_elem]
            with self.subTest(io_elem=io_elem):
                inputs = make_inputs(dtype, rows, C, H, R, True, seed=12)
                initializers = [make_initializer(k, io_elem, inputs[k]) for k in weight_names]
                nodes = [
                    helper.make_node("Cast", ["streams"], ["streams_t"], to=io_elem),
                    helper.make_node("Cast", ["prev_block_output"], ["prev_block_output_t"], to=io_elem),
                    helper.make_node("Cast", ["prev_post_gate"], ["prev_post_gate_t"], to=io_elem),
                    helper.make_node(
                        "HyperConnectionLowRankMix",
                        ["streams_t", *weight_names, "prev_block_output_t", "prev_post_gate_t"],
                        ["pre_output_t", "post_gate_t"],
                        domain="com.microsoft",
                        num_branches=C,
                        **ATTRS,
                    ),
                    helper.make_node("Cast", ["pre_output_t"], ["pre_output"], to=TP.FLOAT),
                    helper.make_node("Cast", ["post_gate_t"], ["post_gate"], to=TP.FLOAT),
                ]
                graph = helper.make_graph(
                    nodes,
                    "hc_unfused_no_streams_out",
                    [
                        helper.make_tensor_value_info("streams", TP.FLOAT, [rows, K]),
                        helper.make_tensor_value_info("prev_block_output", TP.FLOAT, [rows, H]),
                        helper.make_tensor_value_info("prev_post_gate", TP.FLOAT, [rows, C]),
                    ],
                    [
                        helper.make_tensor_value_info("pre_output", TP.FLOAT, [rows, H]),
                        helper.make_tensor_value_info("post_gate", TP.FLOAT, [rows, C]),
                    ],
                    initializer=initializers,
                )
                model = helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
                )
                model.ir_version = 10
                so = ort.SessionOptions()
                so.log_severity_level = 3
                session = ort.InferenceSession(model.SerializeToString(), so, providers=["CUDAExecutionProvider"])
                pre, gate = session.run(
                    None,
                    {
                        "streams": inputs["streams"].numpy(),
                        "prev_block_output": inputs["prev_block_output"].numpy(),
                        "prev_post_gate": inputs["prev_post_gate"].numpy(),
                    },
                )
                exp_pre, exp_gate, _ = reference(inputs, dtype, C, H, ATTRS)
                rtol, atol = tolerances(io_elem)
                np.testing.assert_allclose(pre, exp_pre.numpy(), rtol=rtol, atol=atol)
                np.testing.assert_allclose(gate, exp_gate.numpy(), rtol=rtol, atol=atol)

    def test_unfused_fp16_cancelling_dot_products(self):
        """FP16 general-path GEMMs must disallow reduced-precision split-K reductions that would overflow FP16."""
        C, H = 4, 5120
        K = C * H
        half_k = K // 2
        attrs = dict(ATTRS, epsilon=0.0)
        for rows, R in ((9, 6), (9, 8)):
            with self.subTest(rows=rows, R=R):
                down = torch.zeros(K, R, dtype=torch.float32)
                down[: half_k - 1, :] = 32.0
                down[half_k : K - 1, :] = -32.0
                for j in range(R):
                    down[half_k - 1, j] = 0.0625 * ((j % 4) - 1)

                inject = torch.zeros(K, C, dtype=torch.float32)
                inject[: half_k - 1, :] = 32.0
                inject[half_k : K - 1, :] = -32.0
                for c in range(C):
                    inject[half_k - 1, c] = 0.0625 * (c - 1)

                inputs = {
                    "streams": torch.ones(rows, K, dtype=torch.float32),
                    "norm_scale": torch.full((K,), 16.0, dtype=torch.float32),
                    "down_weight": down,
                    "up_weight": torch.full((R, K), 0.125, dtype=torch.float32),
                    "inject_weight": inject,
                }
                session = self.cache.get(TP.FLOAT16, C, H, R, False, attrs)
                pre, gate, streams_out = session.run(None, {k: v.numpy() for k, v in inputs.items()})
                exp_pre, exp_gate, exp_streams = reference(inputs, torch.float16, C, H, attrs)
                rtol, atol = tolerances(TP.FLOAT16)
                np.testing.assert_allclose(pre, exp_pre.numpy(), rtol=rtol, atol=atol)
                np.testing.assert_allclose(gate, exp_gate.numpy(), rtol=rtol, atol=atol)
                np.testing.assert_allclose(streams_out, exp_streams.numpy(), rtol=rtol, atol=atol)


if __name__ == "__main__":
    unittest.main()
