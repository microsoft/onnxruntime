# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# -------------------------------------------------------------------------
"""NVFP4 QMoE on CUDA with a Qwen4 expert geometry: decode windows and prompts against a NumPy reference, and the shared
expert inputs against the MatMulNBits and GatedAdd they replace. Needs no PyTorch."""

import os
import unittest
from unittest import mock

import numpy as np
from onnx import TensorProto, helper
from test_gated_delta_net_mixer import _has_cuda, _round_bf16

import onnxruntime

_HIDDEN, _INTER, _EXPERTS, _TOP_K = 2048, 512, 16, 8
_FP4_VALUES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
_BF16 = TensorProto.BFLOAT16


def _bf16_tensor(name, value):
    bits = (_round_bf16(value).view(np.uint32) >> 16).astype(np.uint16)
    return helper.make_tensor(name, _BF16, value.shape, bits.tobytes(), raw=True)


class _Projection:
    """Random NVFP4 weights [E, N, K] with power-of-two block scales, which E4M3 holds exactly."""

    def __init__(self, rng, n, k):
        codes = rng.integers(0, 16, (_EXPERTS, n, k), dtype=np.uint8)
        exponents = rng.integers(5, 8, (_EXPERTS, n, k // 16), dtype=np.uint8)
        columns = codes.transpose(0, 2, 1)
        self.packed = (columns[..., 1::2] << 4) | columns[..., 0::2]
        self.block_scales = exponents << 3
        self.global_scale = rng.uniform(0.5, 2.0, _EXPERTS).astype(np.float32) / np.float32(4 * np.sqrt(k))
        scales = np.exp2(exponents.astype(np.float32) - 7) * self.global_scale[:, None, None]
        self.dense = _FP4_VALUES[codes] * np.repeat(scales, 16, axis=-1)


class _Model:
    def __init__(self):
        rng = np.random.default_rng(0)
        self.fc1 = _Projection(rng, 2 * _INTER, _HIDDEN)
        self.fc2 = _Projection(rng, _HIDDEN, _INTER)
        self.shared_weight = rng.integers(0, 256, (_HIDDEN, _INTER // 32, 32), dtype=np.uint8)
        self.shared_scales = (rng.uniform(0.5, 1.5, (_HIDDEN, _INTER // 32)) * 2e-4).astype(np.float32)
        self.gate_weight = (rng.standard_normal((_HIDDEN, 1)) * 0.02).astype(np.float32)

    def session(self, shared=None):
        """shared: None, "fused" (the QMoE inputs) or "separate" (the nodes they replace)."""
        inputs = ["x", "router", "fc1", "fc1_scales", "", "fc2", "fc2_scales", *[""] * 8, "fc1_global", "fc2_global"]
        attributes = {}
        if shared == "fused":
            inputs += ["", "", "", "", "shared", "shared_weight", "shared_scales", "gate_weight"]
            attributes = {
                "shared_expert_weight_bits": 8,
                "shared_expert_block_size": 32,
                "shared_expert_weight_prepacked": 1,
            }
        nodes = [
            helper.make_node("Cast", ["x_f32"], ["x"], to=_BF16),
            helper.make_node("Cast", ["router_f32"], ["router"], to=_BF16),
            helper.make_node(
                "QMoE",
                inputs,
                ["routed" if shared == "separate" else "y"],
                domain="com.microsoft",
                k=_TOP_K,
                normalize_routing_weights=1,
                activation_type="swiglu",
                swiglu_fusion=1,
                activation_alpha=1.0,
                activation_beta=0.0,
                expert_weight_bits=4,
                quant_type="nvfp4",
                block_size=16,
                **attributes,
            ),
            helper.make_node("Cast", ["y"], ["y_f32"], to=TensorProto.FLOAT),
        ]
        initializers = [
            helper.make_tensor("fc1_global", TensorProto.FLOAT, [_EXPERTS], self.fc1.global_scale),
            helper.make_tensor("fc2_global", TensorProto.FLOAT, [_EXPERTS], self.fc2.global_scale),
        ]
        for name, projection in (("fc1", self.fc1), ("fc2", self.fc2)):
            for suffix, value, dtype in (
                ("", projection.packed, TensorProto.UINT8),
                ("_scales", projection.block_scales, TensorProto.FLOAT8E4M3FN),
            ):
                raw = np.ascontiguousarray(value).tobytes()
                initializers.append(helper.make_tensor(name + suffix, dtype, value.shape, raw, raw=True))
        graph_inputs = [
            helper.make_tensor_value_info("x_f32", TensorProto.FLOAT, ["rows", _HIDDEN]),
            helper.make_tensor_value_info("router_f32", TensorProto.FLOAT, ["rows", _EXPERTS]),
        ]
        if shared is not None:
            graph_inputs.append(helper.make_tensor_value_info("shared_f32", TensorProto.FLOAT, ["rows", _INTER]))
            nodes.insert(0, helper.make_node("Cast", ["shared_f32"], ["shared"], to=_BF16))
            initializers += [
                helper.make_tensor(
                    "shared_weight", TensorProto.UINT8, self.shared_weight.shape, self.shared_weight.tobytes(), raw=True
                ),
                _bf16_tensor("shared_scales", self.shared_scales),
                _bf16_tensor("gate_weight", self.gate_weight),
            ]
        if shared == "separate":
            nodes[-1:-1] = [
                helper.make_node(
                    "MatMulNBits",
                    ["shared", "shared_weight", "shared_scales"],
                    ["shared_output"],
                    domain="com.microsoft",
                    K=_INTER,
                    N=_HIDDEN,
                    bits=8,
                    block_size=32,
                    weight_prepacked=1,
                ),
                helper.make_node(
                    "GatedAdd", ["routed", "shared_output", "x", "gate_weight"], ["y"], domain="com.microsoft"
                ),
            ]
        graph = helper.make_graph(
            nodes,
            "qmoe_nvfp4",
            graph_inputs,
            [helper.make_tensor_value_info("y_f32", TensorProto.FLOAT, ["rows", _HIDDEN])],
            initializers,
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        model.ir_version = 10
        return onnxruntime.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider"])

    def reference(self, x, router):
        output = np.zeros_like(x)
        for row in range(x.shape[0]):
            chosen = np.argsort(-router[row], kind="stable")[:_TOP_K]
            weights = np.exp(router[row] - router[row].max())
            weights = weights[chosen] / weights[chosen].sum()
            for expert, weight in zip(chosen, weights, strict=True):
                h = self.fc1.dense[expert] @ x[row]
                gate, value = h[0::2], h[1::2]
                output[row] += weight * (self.fc2.dense[expert] @ (gate / (1 + np.exp(-gate)) * value))
        return output


def _feeds(rng, rows):
    return {
        "x_f32": _round_bf16(rng.standard_normal((rows, _HIDDEN)).astype(np.float32)),
        "router_f32": _round_bf16((rng.standard_normal((rows, _EXPERTS)) * 2).astype(np.float32)),
    }


@unittest.skipUnless(_has_cuda(), "CUDA execution provider is not available")
class TestQMoENvfp4Prefill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # As GenAI runs these models: no timing of candidate GEMMs, whose choice would also change the rounding.
        cls.environment = mock.patch.dict(os.environ, {"ORT_FORCE_DETERMINISTIC_MOE": "1"})
        cls.environment.start()
        cls.addClassCleanup(cls.environment.stop)
        cls.model = _Model()

    def test_rows_match_reference(self):
        # 5 rows run the decode kernels, 64 rows and more the grouped products with NVFP4 activations, whose rounding error
        # reaches a fifth of a row for these random weights. A row that goes to the wrong expert or gets the scaling factors
        # of another row is off by about its own norm.
        session = self.model.session()
        for rows in (5, 64, 301):
            with self.subTest(rows=rows):
                feeds = _feeds(np.random.default_rng(rows), rows)
                got = session.run(None, feeds)[0]
                want = self.model.reference(feeds["x_f32"], feeds["router_f32"])
                error = np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1)
                self.assertLess(error.max(), 0.03 if rows < 64 else 0.3)

    def test_shared_expert_matches_separate_nodes(self):
        fused, separate = self.model.session("fused"), self.model.session("separate")
        for rows in (1, 5, 8, 20, 100):
            with self.subTest(rows=rows):
                rng = np.random.default_rng(rows)
                feeds = _feeds(rng, rows)
                feeds["shared_f32"] = _round_bf16(rng.standard_normal((rows, _INTER)).astype(np.float32))
                got = fused.run(None, feeds)[0]
                want = separate.run(None, feeds)[0]
                routed = self.model.session().run(None, {k: feeds[k] for k in ("x_f32", "router_f32")})[0]
                self.assertGreater(np.linalg.norm(want - routed), 0.05 * np.linalg.norm(want))
                np.testing.assert_allclose(got, want, rtol=0, atol=2.0**-7 * np.abs(want).max())


if __name__ == "__main__":
    unittest.main()
