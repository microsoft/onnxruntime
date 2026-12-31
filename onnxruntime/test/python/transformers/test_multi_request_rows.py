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

_BF16, _FLOAT = TensorProto.BFLOAT16, TensorProto.FLOAT


def _tensor(name, value):
    bits = (_round_bf16(value.astype(np.float32)).view(np.uint32) >> 16).astype(np.uint16)
    return helper.make_tensor(name, _BF16, value.shape, bits.tobytes(), raw=True)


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
        [_tensor(name, value) for name, value in constants.items()],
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

    def test_router(self):
        rng = np.random.default_rng(2)
        hidden, router, inter, total = 2048, 256, 512, 64
        weight = _round_bf16((rng.standard_normal((hidden, router + 2 * inter)) * hidden**-0.5).astype(np.float32))
        attributes = {"activation": "swiglu", "router_size": router}
        config = {"ep.cuda.router_gate_up_shexp_q8": "1"}
        session = _session("RouterGateUpProj", ["x", "w"], {"w": weight}, ["router", "act"], attributes, config)
        self._check(session, {"x": rng.standard_normal((total, hidden)).astype(np.float32)})


if __name__ == "__main__":
    unittest.main()
