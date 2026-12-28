# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""RouterGateUpProj with the opt-in shared-expert Q8 weights (session config ep.cuda.router_gate_up_shexp_q8).

PrePack keeps the router columns of a constant W in 16 bits and quantizes the shared-expert gate/up columns to INT8
with one FP16 scale (amax / 127) per 32 rows of a column. Up to 8 rows run the fused kernel on the packed columns;
larger inputs normally dequantize them for the cuBLAS path. On SM120+ and SM 8.9, ep.cuda.router_gate_up_w8a8_prefill
opts prefill at 256 rows or more into W8A8 for the shared expert, retaining 16-bit router weights and activations.
"""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import numpy as np
from onnx import TensorProto, helper

import onnxruntime as ort

try:
    import torch
except ImportError:
    torch = None

Q8_OPTION = "ep.cuda.router_gate_up_shexp_q8"
W8A8_OPTION = "ep.cuda.router_gate_up_w8a8_prefill"
# A shape the fused kernel supports (K % 512 == 0 and K <= 2560, router % 128 == 0, inter % 64 == 0).
K, ROUTER, INTER = 2560, 256, 512
N = ROUTER + 2 * INTER
DTYPES = {TensorProto.FLOAT16: "float16", TensorProto.BFLOAT16: "bfloat16"}
# One ulp of the output type plus slack for a different fp32 accumulation order flipping a rounding.
TOLERANCES = {TensorProto.FLOAT16: (4e-3, 2e-3), TensorProto.BFLOAT16: (3e-2, 8e-3)}


def has_fused_kernel_device():
    # The packing only applies where a fused kernel runs: the cluster kernel on SM90+, the SM80 kernels on SM 8.x.
    return (
        torch is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 8
        and "CUDAExecutionProvider" in ort.get_available_providers()
    )


def has_w8a8_prefill_device():
    capability = torch.cuda.get_device_capability()
    return capability[0] >= 12 or capability == (8, 9)


def build_model(io_elem, weight, dtype, router=ROUTER, constant=True, **attrs):
    """W is a constant initializer, or with constant=False an FP32 graph input "w" cast to the I/O type."""
    k, n = weight.shape
    inter = (n - router) // 2
    raw = weight.to(dtype).contiguous().view(torch.uint8).numpy().tobytes()
    nodes = [
        helper.make_node("Cast", ["x"], ["x_t"], to=io_elem),
        helper.make_node(
            "RouterGateUpProj",
            ["x_t", "w" if constant else "w_t"],
            ["router_t", "act_t"],
            domain="com.microsoft",
            router_size=router,
            **attrs,
        ),
        helper.make_node("Cast", ["router_t"], ["router"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["act_t"], ["act"], to=TensorProto.FLOAT),
    ]
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["rows", k])]
    initializers = [helper.make_tensor("w", io_elem, [k, n], raw, raw=True)]
    if not constant:
        nodes.insert(0, helper.make_node("Cast", ["w"], ["w_t"], to=io_elem))
        inputs.append(helper.make_tensor_value_info("w", TensorProto.FLOAT, [k, n]))
        initializers = []
    graph = helper.make_graph(
        nodes,
        "router_gate_up_q8",
        inputs,
        [
            helper.make_tensor_value_info("router", TensorProto.FLOAT, ["rows", router]),
            helper.make_tensor_value_info("act", TensorProto.FLOAT, ["rows", inter]),
        ],
        initializer=initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)]
    )
    model.ir_version = 10
    return model.SerializeToString()


def q8_dequantized(weight):
    """INT8 per group of 32 rows of a column with the FP16 scale amax / 127, as the packing rounds it."""
    k = weight.shape[0]
    groups = weight.reshape(k // 32, 32, -1)
    scale = (groups.abs().amax(1, keepdim=True) / 127.0).half().float()
    inv_scale = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    # torch.round rounds half to even, like the kernel's __float2int_rn.
    q = torch.round((groups * inv_scale).clamp(-127.0, 127.0))
    return (q * scale).reshape(k, -1)


def reference(x, weight, dtype, router=ROUTER):
    def rd(t):
        return t.to(dtype).float()

    y = (x.double() @ weight.double()).float()
    inter = (y.shape[1] - router) // 2
    gate = rd(y[:, router : router + inter])
    up = rd(y[:, router + inter :])
    # SwiGLU with the default attributes: gate * sigmoid(gate) * up.
    act = rd(gate * torch.sigmoid(gate.double()).float() * up)
    return rd(y[:, :router]), act


def q8_packs_weights(model, x):
    """Whether PrePack packs W: a provider with a pre-SM90 kernel image leaves it unpacked and falls back cleanly."""

    def short_act(q8):
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.add_session_config_entry(Q8_OPTION, q8)
        session = ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])
        return session.run(["act"], {"x": x})[0]

    return not np.array_equal(short_act("1"), short_act("0"), equal_nan=True)


@unittest.skipIf(not has_fused_kernel_device(), reason="the shared-expert Q8 packing needs CUDA sm_80+ and torch")
class TestRouterGateUpProjShexpQ8(unittest.TestCase):
    def test_q8_packed_weight(self):
        g = torch.Generator().manual_seed(7)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.add_session_config_entry(Q8_OPTION, "1")
        # A grid of 80 wide CTAs is replaced by 160 narrow CTAs. At 128 and 136 CTAs, the wide kernel partially preloads K.
        # The first shape also uses the same packed weights with the cuBLAS path for rows > 8.
        shapes = ((ROUTER, INTER, (1, 8, 9, 32)), (1024, 512, (8,)), (1024, 576, (8,)))
        for io_elem, dtype_name in DTYPES.items():
            dtype = getattr(torch, dtype_name)
            rtol, atol = TOLERANCES[io_elem]
            for router, inter, row_counts in shapes:
                weight = (torch.randn(K, router + 2 * inter, generator=g) * K**-0.5).to(dtype).float()
                dequantized = torch.cat(
                    [weight[:, :router], q8_dequantized(weight[:, router:]).to(dtype).float()], dim=1
                )
                model = build_model(io_elem, weight, dtype, router)
                session = ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])
                unpacked = ort.InferenceSession(model, providers=["CUDAExecutionProvider"])
                for rows in row_counts:
                    with self.subTest(dtype=dtype_name, rows=rows, router=router, inter=inter):
                        x = torch.randn(rows, K, generator=g).to(dtype).float()
                        router_out, act = session.run(None, {"x": x.numpy()})
                        unpacked_router, unpacked_act = unpacked.run(None, {"x": x.numpy()})
                        # A build without an SM90+ image may leave weights unpacked.
                        w = weight if np.array_equal(act, unpacked_act) else dequantized
                        exp_router, exp_act = reference(x, w, dtype, router)
                        np.testing.assert_allclose(router_out, exp_router.numpy(), rtol=rtol, atol=atol)
                        np.testing.assert_allclose(unpacked_router, exp_router.numpy(), rtol=rtol, atol=atol)
                        np.testing.assert_allclose(act, exp_act.numpy(), rtol=rtol, atol=atol)

    def test_q8_fused_decode_k2048(self):
        # K = 2048 also takes the split-K SM80 kernel (K % 1024 == 0) and its cross-CTA reduction on SM 8.x.
        k = 2048
        g = torch.Generator().manual_seed(13)
        for io_elem, dtype_name in DTYPES.items():
            dtype = getattr(torch, dtype_name)
            weight = (torch.randn(k, N, generator=g) * k**-0.5).to(dtype).float()
            model = build_model(io_elem, weight, dtype)
            if not q8_packs_weights(model, torch.randn(1, k, generator=g).to(dtype).float().numpy()):
                self.skipTest("CUDA provider image does not pack shared-expert Q8 weights")
            w = torch.cat([weight[:, :ROUTER], q8_dequantized(weight[:, ROUTER:])], dim=1).to(dtype).float()
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.add_session_config_entry(Q8_OPTION, "1")
            session = ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])
            rtol, atol = TOLERANCES[io_elem]
            # Repeating a row count reuses the self-resetting reduction counters of the previous run.
            for rows in (1, 3, 8, 3):
                with self.subTest(dtype=dtype_name, rows=rows):
                    x = torch.randn(rows, k, generator=g).to(dtype).float()
                    router, act = session.run(None, {"x": x.numpy()})
                    exp_router, exp_act = reference(x, w, dtype)
                    np.testing.assert_allclose(router, exp_router.numpy(), rtol=rtol, atol=atol)
                    np.testing.assert_allclose(act, exp_act.numpy(), rtol=rtol, atol=atol)

    def test_fused_decode_small_and_fallback_shapes(self):
        # The SM80 kernels admit K % 256 == 0, router % 16 == 0, and inter % 8 == 0, below the SM90 kernel's sizes.
        # inter = 12 and K = 320 are nearby shapes that take the cuBLAS path.
        g = torch.Generator().manual_seed(17)
        shapes = ((256, 16, 8), (512, 48, 24), (256, 16, 12), (320, 16, 8))
        for io_elem, dtype_name in DTYPES.items():
            dtype = getattr(torch, dtype_name)
            rtol, atol = TOLERANCES[io_elem]
            for k, router, inter in shapes:
                weight = (torch.randn(k, router + 2 * inter, generator=g) * k**-0.5).to(dtype).float()
                for constant in (True, False):
                    model = build_model(io_elem, weight, dtype, router, constant=constant)
                    session = ort.InferenceSession(model, providers=["CUDAExecutionProvider"])
                    for rows in (1, 5, 8):
                        with self.subTest(
                            dtype=dtype_name, k=k, router=router, inter=inter, constant=constant, rows=rows
                        ):
                            x = torch.randn(rows, k, generator=g).to(dtype).float()
                            feeds = {"x": x.numpy()} if constant else {"x": x.numpy(), "w": weight.numpy()}
                            router_out, act = session.run(None, feeds)
                            exp_router, exp_act = reference(x, weight, dtype, router)
                            np.testing.assert_allclose(router_out, exp_router.numpy(), rtol=rtol, atol=atol)
                            np.testing.assert_allclose(act, exp_act.numpy(), rtol=rtol, atol=atol)

    def _split_k_q8_case(self, seed):
        """A bfloat16 model with packed Q8 weights at K = 2048 (the split-K shape on SM 8.x) and its reference W."""
        k = 2048
        g = torch.Generator().manual_seed(seed)
        weight = (torch.randn(k, N, generator=g) * k**-0.5).to(torch.bfloat16).float()
        model = build_model(TensorProto.BFLOAT16, weight, torch.bfloat16)
        if not q8_packs_weights(model, torch.randn(1, k, generator=g).to(torch.bfloat16).float().numpy()):
            self.skipTest("CUDA provider image does not pack shared-expert Q8 weights")
        w = torch.cat([weight[:, :ROUTER], q8_dequantized(weight[:, ROUTER:])], dim=1).to(torch.bfloat16).float()
        return model, w, g

    def test_split_k_cuda_graph_replay(self):
        # Fixed-address capture and replay with new inputs each step: replays reuse the captured partials buffer and
        # the stream's self-resetting counters.
        model, w, g = self._split_k_q8_case(19)
        rows, k = 4, w.shape[0]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.add_session_config_entry(Q8_OPTION, "1")
        try:
            session = ort.InferenceSession(model, so, providers=[("CUDAExecutionProvider", {"enable_cuda_graph": "1"})])
        except Exception as e:
            raise unittest.SkipTest(f"Could not create a CUDA-graph-enabled CUDA EP session: {e}") from e
        # Fixed device buffers bound by address work with both the in-tree and the plugin CUDA EP.
        x_dev = torch.zeros(rows, k, dtype=torch.float32, device="cuda")
        router_dev = torch.zeros(rows, ROUTER, dtype=torch.float32, device="cuda")
        act_dev = torch.zeros(rows, INTER, dtype=torch.float32, device="cuda")
        binding = session.io_binding()
        for name, tensor in (("x", x_dev), ("router", router_dev), ("act", act_dev)):
            bind = binding.bind_input if name == "x" else binding.bind_output
            bind(name, "cuda", 0, np.float32, list(tensor.shape), tensor.data_ptr())
        rtol, atol = TOLERANCES[TensorProto.BFLOAT16]
        for step in range(4):
            with self.subTest(step=step):
                x = torch.randn(rows, k, generator=g).to(torch.bfloat16).float()
                x_dev.copy_(x)
                torch.cuda.synchronize()
                session.run_with_iobinding(binding)
                torch.cuda.synchronize()
                exp_router, exp_act = reference(x, w, torch.bfloat16)
                np.testing.assert_allclose(router_dev.cpu().numpy(), exp_router.numpy(), rtol=rtol, atol=atol)
                np.testing.assert_allclose(act_dev.cpu().numpy(), exp_act.numpy(), rtol=rtol, atol=atol)

    def test_split_k_overlapping_runs(self):
        # Runs of one session overlap from several threads: each run must reduce only its own split-K partials.
        model, w, g = self._split_k_q8_case(29)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.add_session_config_entry(Q8_OPTION, "1")
        session = ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])
        inputs = [torch.randn(rows, w.shape[0], generator=g).to(torch.bfloat16).float() for rows in (1, 3, 8, 5)]
        expected = [reference(x, w, torch.bfloat16) for x in inputs]
        rtol, atol = TOLERANCES[TensorProto.BFLOAT16]

        def worker(i):
            for _ in range(25):
                router_out, act = session.run(None, {"x": inputs[i].numpy()})
                np.testing.assert_allclose(router_out, expected[i][0].numpy(), rtol=rtol, atol=atol)
                np.testing.assert_allclose(act, expected[i][1].numpy(), rtol=rtol, atol=atol)

        with ThreadPoolExecutor(max_workers=len(inputs)) as pool:
            for future in [pool.submit(worker, i) for i in range(len(inputs))]:
                future.result()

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

    def test_q8_w8a8_prefill_rows(self):
        if not has_w8a8_prefill_device():
            self.skipTest("W8A8 prefill needs CUDA SM120+ or SM 8.9")
        g = torch.Generator().manual_seed(23)
        for io_elem, dtype_name in DTYPES.items():
            dtype = getattr(torch, dtype_name)
            weight = (torch.randn(K, N, generator=g) * K**-0.5).to(dtype).float()
            model = build_model(io_elem, weight, dtype)
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.add_session_config_entry(Q8_OPTION, "1")
            with mock.patch.dict(os.environ):
                os.environ.pop("ORT_ROUTER_GATE_UP_W8A8_PREFILL", None)
                exact_session = ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])
            so.add_session_config_entry(W8A8_OPTION, "1")
            session = ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])
            rtol, atol = TOLERANCES[io_elem]
            x = torch.randn(300, K, generator=g).to(dtype).float()
            if not q8_packs_weights(model, x[:16].numpy()):
                self.skipTest("CUDA provider image does not pack shared-expert Q8 weights")
            router, act = session.run(None, {"x": x.numpy()})
            exp_router, exp_act = reference(x, weight, dtype)
            # Router logits stay exact BF16/FP16 on the hybrid prefill path.
            np.testing.assert_allclose(router, exp_router.numpy(), rtol=rtol, atol=atol)
            a0 = exp_act.numpy().ravel()
            a1 = act.ravel()
            cos = float(np.dot(a0, a1) / (np.linalg.norm(a0) * np.linalg.norm(a1) + 1e-12))
            self.assertGreater(cos, 0.998)
            self.assertLess(float(np.mean(np.abs(a0 - a1))), 0.01)

            # Compare at the same shape: a silent fallback must not satisfy the accuracy checks above.
            _, exact = exact_session.run(None, {"x": x.numpy()})
            self.assertGreater(float(np.max(np.abs(act - exact))), 0.02)

            repeated = x.repeat(7, 1)[:-1]
            repeated[-2, 3] = float("nan")
            repeated[-1, 7] = float("inf")
            long_router, long_act = session.run(None, {"x": repeated.numpy()})
            # The 51-row tail exercises both GEMM destinations and the exceptional row offsets. The router logits
            # are checked against the reference: another row count may change the GEMM's accumulation order.
            np.testing.assert_allclose(long_router[:-2], np.tile(exp_router.numpy(), (7, 1))[:-3], rtol=rtol, atol=atol)
            np.testing.assert_allclose(long_act[:-2], np.tile(act, (7, 1))[:-3], rtol=rtol, atol=atol)
            _, exact = exact_session.run(None, {"x": repeated[-16:].numpy()})
            self.assertTrue(np.isnan(exact[-2]).all())
            np.testing.assert_array_equal(long_act[-2:], exact[-2:])

    def test_q8_w8a8_preserves_small_weight_groups(self):
        if not has_w8a8_prefill_device():
            self.skipTest("W8A8 prefill needs CUDA SM120+ or SM 8.9")
        weight = torch.zeros(K, N)
        weight[:, ROUTER:] = 0.001
        weight[:32, ROUTER:] = 1.0
        streams = np.ones((256, K), dtype=np.float32)
        streams[:, :32] = 0.0
        model = build_model(TensorProto.FLOAT16, weight, torch.float16)

        def run(w8a8):
            so = ort.SessionOptions()
            so.add_session_config_entry(Q8_OPTION, "1")
            so.add_session_config_entry(W8A8_OPTION, w8a8)
            session = ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])
            return session.run(["act"], {"x": streams})[0]

        expected = run("0")
        actual = run("1")
        self.assertGreater(float(expected[0, 0]), 5.0)
        np.testing.assert_array_equal(actual, expected)

    def test_q8_w8a8_prefill_bf16_range(self):
        if not has_w8a8_prefill_device():
            self.skipTest("W8A8 prefill needs CUDA SM120+ or SM 8.9")
        so = ort.SessionOptions()
        so.add_session_config_entry(Q8_OPTION, "1")
        so.add_session_config_entry(W8A8_OPTION, "1")
        weight = torch.zeros(K, N)
        weight[:, ROUTER : ROUTER + INTER] = 1.0 / 128
        for value, beta in ((2.0**-125, 2.0**30), (2.0**120, 0.0)):
            with self.subTest(value=value):
                model = build_model(TensorProto.BFLOAT16, weight, torch.bfloat16, activation_beta=beta)
                session = ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])
                _, act = session.run(None, {"x": np.full((256, K), value, dtype=np.float32)})
                expected = K * value * beta / 256
                np.testing.assert_allclose(act, expected, rtol=0.02, atol=0)

    def test_q8_w8a8_nonfinite_weight_scale(self):
        if not has_w8a8_prefill_device():
            self.skipTest("W8A8 prefill needs CUDA SM120+ or SM 8.9")
        weight = torch.zeros(K, N)
        weight[:, ROUTER:] = 2.0**30
        model = build_model(TensorProto.BFLOAT16, weight, torch.bfloat16)
        feeds = {"x": np.ones((256, K), dtype=np.float32)}
        if not q8_packs_weights(model, feeds["x"][:16]):
            self.skipTest("CUDA provider image does not pack shared-expert Q8 weights")
        for w8a8 in ("0", "1"):
            with self.subTest(w8a8=w8a8):
                so = ort.SessionOptions()
                so.add_session_config_entry(Q8_OPTION, "1")
                so.add_session_config_entry(W8A8_OPTION, w8a8)
                session = ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])
                self.assertTrue(np.isnan(session.run(["act"], feeds)[0]).all())

    def test_q8_w8a8_fp16_decode_overflow_falls_back(self):
        """W8A8 keeps the grouped weights when an FP16 group decode q * scale overflows (NaN from 0 * Inf)."""
        if not has_w8a8_prefill_device():
            self.skipTest("W8A8 prefill needs CUDA SM120+ or SM 8.9")
        probe = (torch.randn(K, N, generator=torch.Generator().manual_seed(3)) * K**-0.5).to(torch.float16).float()
        if not q8_packs_weights(build_model(TensorProto.FLOAT16, probe, torch.float16), np.ones((16, K), np.float32)):
            self.skipTest("CUDA provider image does not pack shared-expert Q8 weights")
        feeds = {"x": np.zeros((256, K), dtype=np.float32)}
        # 65504 packs as q = 127 with scale 516, whose product rounds to +Inf; 65000 decodes to 64992.
        for value, overflows in ((65504.0, True), (65000.0, False)):
            weight = torch.zeros(K, N)
            weight[:, ROUTER:] = value
            model = build_model(TensorProto.FLOAT16, weight, torch.float16)
            for w8a8 in ("0", "1"):
                with self.subTest(value=value, w8a8=w8a8):
                    so = ort.SessionOptions()
                    so.add_session_config_entry(Q8_OPTION, "1")
                    so.add_session_config_entry(W8A8_OPTION, w8a8)
                    session = ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])
                    act = session.run(["act"], feeds)[0]
                    if overflows:
                        self.assertTrue(np.isnan(act).all())
                    else:
                        np.testing.assert_array_equal(act, np.zeros_like(act))

    def test_invalid_option(self):
        model = build_model(TensorProto.FLOAT16, torch.zeros(K, N), torch.float16)
        for option in (Q8_OPTION, W8A8_OPTION):
            so = ort.SessionOptions()
            so.add_session_config_entry(option, "on")
            with self.assertRaisesRegex(Exception, option):
                ort.InferenceSession(model, so, providers=["CUDAExecutionProvider"])


if __name__ == "__main__":
    unittest.main()
