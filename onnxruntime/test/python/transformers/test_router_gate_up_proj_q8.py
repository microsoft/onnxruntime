# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""RouterGateUpProj with the opt-in shared-expert Q8 weights (session config ep.cuda.router_gate_up_shexp_q8).

PrePack keeps the router columns of a constant W in 16 bits and quantizes the shared-expert gate/up columns to INT8
with one FP16 scale (amax / 127) per 32 rows of a column. Up to 8 rows run the fused kernel on the packed columns;
more rows dequantize them to the activation type (W's initializer is released by then) for the cuBLAS path. Both
must equal MatMul + Split + SwiGLU on the dequantized weight, up to the rounding of the 16-bit outputs.
"""

import unittest

import numpy as np
from onnx import TensorProto, helper

import onnxruntime as ort

try:
    import torch
except ImportError:
    torch = None

Q8_OPTION = "ep.cuda.router_gate_up_shexp_q8"
# A shape the fused kernel supports (K % 512 == 0 and K <= 2560, router % 128 == 0, inter % 64 == 0).
K, ROUTER, INTER = 2560, 256, 512
N = ROUTER + 2 * INTER
DTYPES = {TensorProto.FLOAT16: "float16", TensorProto.BFLOAT16: "bfloat16"}
# One ulp of the output type plus slack for a different fp32 accumulation order flipping a rounding.
TOLERANCES = {TensorProto.FLOAT16: (4e-3, 2e-3), TensorProto.BFLOAT16: (3e-2, 8e-3)}


def has_fused_kernel_device():
    # The packing only applies where the fused kernel runs, which needs compute capability 9.0+.
    return (
        torch is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 9
        and "CUDAExecutionProvider" in ort.get_available_providers()
    )


def build_model(io_elem, weight, dtype):
    raw = weight.to(dtype).contiguous().view(torch.uint8).numpy().tobytes()
    nodes = [
        helper.make_node("Cast", ["x"], ["x_t"], to=io_elem),
        helper.make_node(
            "RouterGateUpProj", ["x_t", "w"], ["router_t", "act_t"], domain="com.microsoft", router_size=ROUTER
        ),
        helper.make_node("Cast", ["router_t"], ["router"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["act_t"], ["act"], to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes,
        "router_gate_up_q8",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["rows", K])],
        [
            helper.make_tensor_value_info("router", TensorProto.FLOAT, ["rows", ROUTER]),
            helper.make_tensor_value_info("act", TensorProto.FLOAT, ["rows", INTER]),
        ],
        initializer=[helper.make_tensor("w", io_elem, [K, N], raw, raw=True)],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
    )
    model.ir_version = 10
    return model.SerializeToString()


def q8_dequantized(weight):
    """INT8 per group of 32 rows of a column with the FP16 scale amax / 127, as the packing rounds it."""
    groups = weight.reshape(K // 32, 32, -1)
    scale = (groups.abs().amax(1, keepdim=True) / 127.0).half().float()
    inv_scale = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    # torch.round rounds half to even, like the kernel's __float2int_rn.
    q = torch.round((groups * inv_scale).clamp(-127.0, 127.0))
    return (q * scale).reshape(K, -1)


def reference(x, weight, dtype):
    def rd(t):
        return t.to(dtype).float()

    y = (x.double() @ weight.double()).float()
    gate = rd(y[:, ROUTER : ROUTER + INTER])
    up = rd(y[:, ROUTER + INTER :])
    # SwiGLU with the default attributes: gate * sigmoid(gate) * up.
    act = rd(gate * torch.sigmoid(gate.double()).float() * up)
    return rd(y[:, :ROUTER]), act


@unittest.skipIf(not has_fused_kernel_device(), reason="the shared-expert Q8 packing needs CUDA sm_90+ and torch")
class TestRouterGateUpProjShexpQ8(unittest.TestCase):
    def test_q8_packed_weight(self):
        g = torch.Generator().manual_seed(7)
        for io_elem, dtype_name in DTYPES.items():
            dtype = getattr(torch, dtype_name)
            weight = (torch.randn(K, N, generator=g) * K**-0.5).to(dtype).float()
            dequantized = torch.cat([weight[:, :ROUTER], q8_dequantized(weight[:, ROUTER:])], dim=1)
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.add_session_config_entry(Q8_OPTION, "1")
            session = ort.InferenceSession(build_model(io_elem, weight, dtype), so, providers=["CUDAExecutionProvider"])
            unpacked = ort.InferenceSession(build_model(io_elem, weight, dtype), providers=["CUDAExecutionProvider"])
            rtol, atol = TOLERANCES[io_elem]
            # The decode rows run the fused kernel, then the same session takes the cuBLAS path.
            # On SM90+ hardware with an older PTX image, PrePack leaves weights unpacked and falls back cleanly.
            for rows in (1, 8, 9, 32):
                with self.subTest(dtype=dtype_name, rows=rows):
                    x = torch.randn(rows, K, generator=g).to(dtype).float()
                    router, act = session.run(None, {"x": x.numpy()})
                    unpacked_router, unpacked_act = unpacked.run(None, {"x": x.numpy()})
                    if np.array_equal(act, unpacked_act):
                        # Unquantized fallback (e.g. build without sm_90 PTX image): must match full-precision weight.
                        exp_router, exp_act = reference(x, weight, dtype)
                        np.testing.assert_allclose(router, exp_router.numpy(), rtol=rtol, atol=atol)
                        np.testing.assert_allclose(act, exp_act.numpy(), rtol=rtol, atol=atol)
                    else:
                        # Both the fused decode kernel (ToBits2) and the cuBLAS path round dequantized weights to dtype.
                        w = dequantized.to(dtype).float()
                        exp_router, exp_act = reference(x, w, dtype)
                        np.testing.assert_allclose(router, exp_router.numpy(), rtol=rtol, atol=atol)
                        np.testing.assert_allclose(act, exp_act.numpy(), rtol=rtol, atol=atol)
                        np.testing.assert_allclose(
                            unpacked_router, reference(x, weight, dtype)[0].numpy(), rtol=rtol, atol=atol
                        )

    def test_q8_disabled_uses_unquantized_weights(self):
        g = torch.Generator().manual_seed(11)
        for io_elem, dtype_name in DTYPES.items():
            dtype = getattr(torch, dtype_name)
            weight = (torch.randn(K, N, generator=g) * K**-0.5).to(dtype).float()
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.add_session_config_entry(Q8_OPTION, "0")
            session = ort.InferenceSession(build_model(io_elem, weight, dtype), so, providers=["CUDAExecutionProvider"])
            rtol, atol = TOLERANCES[io_elem]
            x = torch.randn(4, K, generator=g).to(dtype).float()
            router, act = session.run(None, {"x": x.numpy()})
            exp_router, exp_act = reference(x, weight, dtype)
            np.testing.assert_allclose(router, exp_router.numpy(), rtol=rtol, atol=atol)
            np.testing.assert_allclose(act, exp_act.numpy(), rtol=rtol, atol=atol)

    def test_invalid_option(self):
        so = ort.SessionOptions()
        so.add_session_config_entry(Q8_OPTION, "on")
        model = build_model(TensorProto.FLOAT16, torch.zeros(K, N), torch.float16)
        with self.assertRaisesRegex(Exception, Q8_OPTION):
            ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])


if __name__ == "__main__":
    unittest.main()
