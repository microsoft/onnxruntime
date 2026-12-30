# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# -------------------------------------------------------------------------
"""NVFP4 QMoE on CUDA with a Qwen4 expert geometry: decode windows and prompts against a NumPy reference, and the shared
expert inputs, also with INT4 experts, against the MatMulNBits and GatedAdd they replace. Needs no PyTorch."""

import functools
import os
import types
import unittest
import unittest.mock

import numpy as np
from onnx import TensorProto, helper
from test_gated_delta_net_mixer import _cuda_value, _cuda_value_to_numpy, _has_cuda, _round_bf16

import onnxruntime

_TOP_K = 8
_FP4_VALUES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
_BF16 = TensorProto.BFLOAT16


def _bf16_tensor(name, value):
    bits = (_round_bf16(value).view(np.uint32) >> 16).astype(np.uint16)
    return helper.make_tensor(name, _BF16, value.shape, bits.tobytes(), raw=True)


class _Projection:
    """Random NVFP4 weights [E, N, K] with power-of-two block scales, which E4M3 holds exactly."""

    attributes = types.MappingProxyType({"quant_type": "nvfp4", "block_size": 16})

    def __init__(self, rng, experts, n, k):
        codes = rng.integers(0, 16, (experts, n, k), dtype=np.uint8)
        exponents = rng.integers(5, 8, (experts, n, k // 16), dtype=np.uint8)
        columns = codes.transpose(0, 2, 1)
        self.packed = (columns[..., 1::2] << 4) | columns[..., 0::2]
        self.prepacked = ((codes[..., 1::2] << 4) | codes[..., 0::2]).reshape(self.packed.shape)
        self.block_scales = exponents << 3
        self.global_scale = rng.uniform(0.5, 2.0, experts).astype(np.float32) / np.float32(4 * np.sqrt(k))
        self.codes = codes
        self.scales = np.exp2(exponents.astype(np.float32) - 7) * self.global_scale[:, None, None]

    @functools.cached_property
    def dense(self):
        return _FP4_VALUES[self.codes] * np.repeat(self.scales, 16, axis=-1)

    def initializers(self, name, prepacked):
        tensors = [helper.make_tensor(f"{name}_global", TensorProto.FLOAT, self.global_scale.shape, self.global_scale)]
        for suffix, value, dtype in (
            ("", self.prepacked if prepacked else self.packed, TensorProto.UINT8),
            ("_scales", self.block_scales, TensorProto.FLOAT8E4M3FN),
        ):
            raw = np.ascontiguousarray(value).tobytes()
            tensors.append(helper.make_tensor(name + suffix, dtype, value.shape, raw, raw=True))
        return tensors


class _Int4Projection:
    """Random prepacked INT4 weights [E, N, K] with one scale per 32 weights."""

    attributes = types.MappingProxyType({"block_size": 32})

    def __init__(self, rng, experts, n, k):
        self.prepacked = rng.integers(0, 256, (experts, k, n // 2), dtype=np.uint8)
        self.scales = rng.uniform(0.1, 0.3, (experts, n, k // 32)).astype(np.float32) / np.float32(np.sqrt(k))

    def initializers(self, name, prepacked):
        assert prepacked
        weights = helper.make_tensor(name, TensorProto.UINT8, self.prepacked.shape, self.prepacked.tobytes(), raw=True)
        return [weights, _bf16_tensor(f"{name}_scales", self.scales)]


class _Model:
    def __init__(self, hidden, inter, experts, projection=_Projection):
        rng = np.random.default_rng(0)
        self.hidden, self.inter, self.experts = hidden, inter, experts
        self.fc1 = projection(rng, experts, 2 * inter, hidden)
        self.fc2 = projection(rng, experts, hidden, inter)
        self.shared_weight = rng.integers(0, 256, (hidden, inter // 32, 32), dtype=np.uint8)
        self.shared_scales = (rng.uniform(0.5, 1.5, (hidden, inter // 32)) * 2e-4).astype(np.float32)
        self.gate_weight = (rng.standard_normal((hidden, 1)) * 0.02).astype(np.float32)

    def session(self, shared=None, bf16_output=False, leading=("rows",), flat_scales=False, empty_slots=False):
        """shared: None, "fused" (the QMoE inputs) or "separate" (the nodes they replace). leading: the dimensions of x in
        front of the hidden size. empty_slots: name the inputs of the shared expert, but leave them out.

        The models with a shared expert have prepacked weights, which the decode kernel that adds it needs."""
        prepacked = shared is not None or isinstance(self.fc1, _Int4Projection)
        initializers = self.fc1.initializers("fc1", prepacked) + self.fc2.initializers("fc2", prepacked)
        inputs = ["x", "router", "fc1", "fc1_scales", "", "fc2", "fc2_scales", *[""] * 8, "fc1_global", "fc2_global"]
        inputs = [name if name in ("x", "router", *(t.name for t in initializers)) else "" for name in inputs]
        attributes = {**self.fc1.attributes, "weights_prepacked": int(prepacked)}
        if shared == "fused":
            inputs += ["", "", "", "", "shared", "shared_weight", "shared_scales", "gate_weight"]
            attributes |= {
                "shared_expert_weight_bits": 8,
                "shared_expert_block_size": 32,
                "shared_expert_weight_prepacked": 1,
            }
        elif empty_slots:
            inputs += [""] * 8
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
                **attributes,
            ),
            helper.make_node("Cast", ["y"], ["y_f32"], to=TensorProto.FLOAT),
        ]
        graph_inputs = [
            helper.make_tensor_value_info("x_f32", TensorProto.FLOAT, [*leading, self.hidden]),
            helper.make_tensor_value_info("router_f32", TensorProto.FLOAT, ["rows", self.experts]),
        ]
        if shared is not None:
            shared_leading = [f"shared_{name}" for name in leading]
            graph_inputs.append(
                helper.make_tensor_value_info("shared_f32", TensorProto.FLOAT, [*shared_leading, self.inter])
            )
            nodes.insert(0, helper.make_node("Cast", ["shared_f32"], ["shared"], to=_BF16))
            initializers += [
                helper.make_tensor(
                    "shared_weight", TensorProto.UINT8, self.shared_weight.shape, self.shared_weight.tobytes(), raw=True
                ),
                _bf16_tensor("shared_scales", self.shared_scales.reshape(-1) if flat_scales else self.shared_scales),
                _bf16_tensor("gate_weight", self.gate_weight),
            ]
        if shared == "separate":
            nodes[-1:-1] = [
                helper.make_node(
                    "MatMulNBits",
                    ["shared", "shared_weight", "shared_scales"],
                    ["shared_output"],
                    domain="com.microsoft",
                    K=self.inter,
                    N=self.hidden,
                    bits=8,
                    block_size=32,
                    weight_prepacked=1,
                ),
                helper.make_node(
                    "GatedAdd", ["routed", "shared_output", "x", "gate_weight"], ["y"], domain="com.microsoft"
                ),
            ]
        if bf16_output:
            nodes.pop()
        name, elem_type = ("y", _BF16) if bf16_output else ("y_f32", TensorProto.FLOAT)
        graph = helper.make_graph(
            nodes,
            "qmoe_nvfp4",
            graph_inputs,
            [helper.make_tensor_value_info(name, elem_type, [*leading, self.hidden])],
            initializers,
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        model.ir_version = 10
        return onnxruntime.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider"])

    def feeds(self, rows, shared=False):
        rng = np.random.default_rng(rows)
        feeds = {
            "x_f32": _round_bf16(rng.standard_normal((rows, self.hidden)).astype(np.float32)),
            "router_f32": _round_bf16((rng.standard_normal((rows, self.experts)) * 2).astype(np.float32)),
        }
        if shared:
            feeds["shared_f32"] = _round_bf16(rng.standard_normal((rows, self.inter)).astype(np.float32))
        return feeds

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


@unittest.skipUnless(_has_cuda(), "CUDA execution provider is not available")
@unittest.skipUnless("fp4-qmoe=" in onnxruntime.get_build_info(), "the build has no FP4 kernels for QMoE")
class TestQMoENvfp4Prefill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # As GenAI runs these models: no timing of candidate GEMMs, whose choice would also change the rounding.
        cls.environment = unittest.mock.patch.dict(os.environ, {"ORT_FORCE_DETERMINISTIC_MOE": "1"})
        cls.environment.start()
        cls.addClassCleanup(cls.environment.stop)
        # The decode kernel that adds the shared expert follows a routing kernel for 256 experts.
        cls.shared_model = _Model(hidden=512, inter=512, experts=256)

    def test_rows_match_reference(self):
        # Up to 64 rows (512 routes) run the decode kernels, more rows the grouped products with NVFP4 activations, whose
        # rounding error reaches a fifth of a row for these random weights. A row that goes to the wrong expert or gets the
        # scaling factors of another row is off by about its own norm.
        model = _Model(hidden=2048, inter=512, experts=16)
        session = model.session()
        for rows in (5, 20, 64, 301):
            with self.subTest(rows=rows):
                feeds = model.feeds(rows)
                got = session.run(None, feeds)[0]
                want = model.reference(feeds["x_f32"], feeds["router_f32"])
                error = np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1)
                self.assertLess(error.max(), 0.03 if rows <= 64 else 0.3)

    def test_shared_expert_matches_separate_nodes(self):
        self._check_shared_expert(self.shared_model)

    def test_shared_expert_of_int4_experts_matches_separate_nodes(self):
        self._check_shared_expert(_Model(hidden=512, inter=512, experts=256, projection=_Int4Projection))

    def _check_shared_expert(self, model):
        prompts = {rows: model.feeds(rows, shared=True) for rows in (1, 5, 8, 20, 100, 600)}

        def outputs(shared):
            # One session at a time: each can take more than 1 GB for dequantized weights.
            session = model.session(shared)
            names = [value.name for value in session.get_inputs()]
            return {rows: session.run(None, {k: feeds[k] for k in names})[0] for rows, feeds in prompts.items()}

        fused, separate, experts_only = outputs("fused"), outputs("separate"), outputs(None)
        for rows, want in separate.items():
            with self.subTest(rows=rows):
                self.assertGreater(np.linalg.norm(want - experts_only[rows]), 0.05 * np.linalg.norm(want))
                # Below SM 9.0 the decode kernel of MatMulNBits sums in 16 bits, which the shared expert inputs do not.
                np.testing.assert_allclose(fused[rows], want, rtol=0, atol=2.0**-6 * np.abs(want).max())

    def test_shared_expert_with_unaligned_output(self):
        # The decode kernel stores 16 bytes at a time; for another address the shared expert is added by other kernels.
        feeds = self.shared_model.feeds(5, shared=True)
        want = self.shared_model.session("separate").run(None, feeds)[0]
        padded = np.zeros(want.size + 4, np.uint16)
        buffer = _cuda_value(padded)
        session = self.shared_model.session("fused", bf16_output=True)
        binding = session.io_binding()
        for name, value in feeds.items():
            binding.bind_cpu_input(name, value)
        binding.bind_output("y", "cuda", 0, _BF16, want.shape, buffer.data_ptr() + 8)
        session.run_with_iobinding(binding)
        bits = _cuda_value_to_numpy(buffer, padded)[4:].reshape(want.shape)
        got = (bits.astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_allclose(got, want, rtol=0, atol=2.0**-7 * np.abs(want).max())

    def test_shared_expert_with_flat_scales(self):
        feeds = self.shared_model.feeds(5, shared=True)
        got = self.shared_model.session("fused", flat_scales=True).run(None, feeds)[0]
        np.testing.assert_array_equal(got, self.shared_model.session("fused").run(None, feeds)[0])

    def test_empty_slots_are_no_shared_expert(self):
        feeds = self.shared_model.feeds(5)
        got = self.shared_model.session(empty_slots=True).run(None, feeds)[0]
        np.testing.assert_array_equal(got, self.shared_model.session().run(None, feeds)[0])

    def test_shared_expert_rejects_other_activation_shapes(self):
        feeds = self.shared_model.feeds(6, shared=True)
        fewer_rows = {**feeds, "shared_f32": feeds["shared_f32"][:4]}
        with self.assertRaisesRegex(Exception, "shared_expert_activation"):
            self.shared_model.session("fused").run(None, fewer_rows)
        # The same number of rows in another shape would mix up the tokens.
        session = self.shared_model.session("fused", leading=("batch", "tokens"))
        hidden, inter = self.shared_model.hidden, self.shared_model.inter
        batched = {**feeds, "x_f32": feeds["x_f32"].reshape(2, 3, hidden)}
        want = self.shared_model.session("fused").run(None, feeds)[0]
        got = session.run(None, {**batched, "shared_f32": feeds["shared_f32"].reshape(2, 3, inter)})[0]
        np.testing.assert_array_equal(got.reshape(want.shape), want)
        with self.assertRaisesRegex(Exception, "shared_expert_activation"):
            session.run(None, {**batched, "shared_f32": feeds["shared_f32"].reshape(3, 2, inter)})


if __name__ == "__main__":
    unittest.main()
