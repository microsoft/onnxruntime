# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# -------------------------------------------------------------------------
"""Verify steps of several requests have more rows than one thread block of the decode kernels takes. A row must not depend on the rows next to
it, so a pass over all of them equals passes over eight at a time."""

import unittest

import numpy as np
from onnx import TensorProto, helper
from test_gated_delta_net_mixer import _cuda_sm, _has_cuda, _round_bf16

import onnxruntime

_BF16, _FLOAT, _UINT8 = TensorProto.BFLOAT16, TensorProto.FLOAT, TensorProto.UINT8


def _tensor(name, value, elem_type=_BF16):
    if elem_type == _UINT8:
        return helper.make_tensor(name, elem_type, value.shape, value.tobytes(), raw=True)
    bits = (_round_bf16(value.astype(np.float32)).view(np.uint32) >> 16).astype(np.uint16)
    return helper.make_tensor(name, elem_type, value.shape, bits.tobytes(), raw=True)


def _session(op, inputs, constants, outputs, attributes, config):
    """inputs: names in order, "" for an absent one; the ones in `constants` are initializers and the others BF16 rows."""
    rows = [name for name in inputs if name and name not in constants]
    casts = [helper.make_node("Cast", [name + "_f32"], [name], to=_BF16) for name in rows]
    node = helper.make_node(op, inputs, outputs, domain="com.microsoft", **attributes)
    back = [helper.make_node("Cast", [name], [name + "_f32"], to=_FLOAT) for name in outputs]
    graph = helper.make_graph(
        [*casts, node, *back],
        op,
        [helper.make_tensor_value_info(name + "_f32", _FLOAT, None) for name in rows],
        [helper.make_tensor_value_info(name + "_f32", _FLOAT, None) for name in outputs],
        [_tensor(name, value, _UINT8 if value.dtype == np.uint8 else _BF16) for name, value in constants.items()],
    )
    opsets = [helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    model = helper.make_model(graph, opset_imports=opsets, ir_version=10)
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    for key, value in config.items():
        options.add_session_config_entry(key, value)
    return onnxruntime.InferenceSession(model.SerializeToString(), options, providers=["CUDAExecutionProvider"])


@unittest.skipUnless(
    _has_cuda() and _cuda_sm() >= 90, "the kernels that take groups of rows need compute capability 9.0"
)
class TestMultiRequestRows(unittest.TestCase):
    def _check(self, session, rows, tolerance=0.0):
        def run(picks):
            return session.run(None, {name + "_f32": value[picks] for name, value in rows.items()})

        total = len(next(iter(rows.values())))
        for count in (total, total - 4, 13):
            together = run(np.arange(count))
            # Fewer than eight rows take other kernels: the last pass repeats its last row.
            apart = [run(np.minimum(np.arange(start, start + 8), count - 1)) for start in range(0, count, 8)]
            for index, got in enumerate(together):
                want = np.concatenate([part[index] for part in apart])[:count]
                self.assertGreater(np.abs(want).max(), 0)
                np.testing.assert_allclose(
                    got, want, rtol=0, atol=tolerance * np.abs(want).max(), err_msg=f"{count} rows"
                )

    def test_hyper_connection(self):
        rng = np.random.default_rng(1)
        hidden, rank, branches, total = 2048, 256, 4, 64
        width = branches * hidden

        def normal(*shape, scale=1.0):
            return _round_bf16((rng.standard_normal(shape) * scale).astype(np.float32))

        constants = {
            "norm_scale": 1 + normal(width, scale=0.1),
            "down": normal(width, rank, scale=width**-0.5),
            "up": normal(rank, width, scale=2 * rank**-0.5),
            "inject": normal(width, branches, scale=width**-0.5),
        }
        attributes = {"num_branches": branches, "epsilon": 1e-6, "silu_alpha": 0.25, "gate_div": 4.0, "gate_mul": 2.0}
        attributes["reduction_scale"] = 0.25
        for prologue in (True, False):
            with self.subTest(prologue=prologue):
                names = ["streams", "norm_scale", "down", "up", "inject"] + (["block", "gate"] if prologue else [])
                rows = {"streams": normal(total, width)}
                if prologue:
                    rows |= {"block": normal(total, hidden), "gate": normal(total, branches)}
                outputs = ["pre_output", "post_gate", "streams_out"]
                config = {"ep.cuda.hyper_connection_hc8": "1"}
                self._check(_session("HyperConnectionLowRankMix", names, constants, outputs, attributes, config), rows)

    def test_router(self):
        rng = np.random.default_rng(2)
        hidden, router, inter, total = 2048, 256, 512, 64
        weight = _round_bf16((rng.standard_normal((hidden, router + 2 * inter)) * hidden**-0.5).astype(np.float32))
        attributes = {"activation": "swiglu", "router_size": router}
        config = {"ep.cuda.router_gate_up_shexp_q8": "1"}
        session = _session("RouterGateUpProj", ["x", "w"], {"w": weight}, ["router", "act"], attributes, config)
        self._check(session, {"x": rng.standard_normal((total, hidden)).astype(np.float32)})

    def test_int4_experts(self):
        rng = np.random.default_rng(3)
        experts, hidden, inter, k, total = 256, 512, 512, 8, 64

        def scales(*shape):
            return (rng.uniform(0.5, 1.5, shape) * 0.004).astype(np.float32)

        # The experts of a row follow a few favorites, so that some get more than eight rows and many none.
        favorites = 3 * np.exp(-np.arange(experts) / 8)
        constants = {
            "fc1": rng.integers(0, 256, (experts, hidden, inter), dtype=np.uint8),
            "fc1_scales": scales(experts, 2 * inter, hidden // 32),
            "fc2": rng.integers(0, 256, (experts, inter, hidden // 2), dtype=np.uint8),
            "fc2_scales": scales(experts, hidden, inter // 32),
            "shared": rng.integers(0, 256, (hidden, inter // 32, 32), dtype=np.uint8),
            "shared_scales": scales(hidden, inter // 32) / 16,
            "shared_gate": rng.standard_normal((hidden, 1)).astype(np.float32) * hidden**-0.5,
        }
        names = ["x", "router", "fc1", "fc1_scales", "", "fc2", "fc2_scales", *[""] * 14]
        names += ["act", "shared", "shared_scales", "shared_gate"]
        attributes = {"activation_type": "swiglu", "swiglu_fusion": 1, "k": k, "normalize_routing_weights": 1}
        attributes |= {"block_size": 32, "expert_weight_bits": 4, "weights_prepacked": 1}
        attributes |= {
            "shared_expert_weight_bits": 8,
            "shared_expert_block_size": 32,
            "shared_expert_weight_prepacked": 1,
        }
        rows = {
            "x": rng.standard_normal((total, hidden)).astype(np.float32),
            "router": (rng.standard_normal((total, experts)) + favorites).astype(np.float32),
            "act": rng.standard_normal((total, inter)).astype(np.float32),
        }
        # Up to eight rows one kernel adds the shared expert to the sum, else several do: a last bit may round differently.
        self._check(_session("QMoE", names, constants, ["output"], attributes, {}), rows, tolerance=2.0**-7)


if __name__ == "__main__":
    unittest.main()
