# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# -------------------------------------------------------------------------
"""EngramInjection on CUDA against the separate operators that it replaces."""

import unittest

import numpy as np
from onnx import TensorProto, helper, numpy_helper
from test_gated_delta_net_mixer import _cuda_sm, _has_cuda, _round

import onnxruntime

_MS = "com.microsoft"
_BRANCHES, _DILATION, _STATE = 4, 3, 9
_DIVISOR = 50.59644256269407


def _node(op, inputs, outputs, domain=_MS, **attributes):
    return helper.make_node(op, inputs, outputs, domain=domain, **attributes)


def _fused_nodes(feeds, capacity, score_divisor=_DIVISOR, include_state_update=True):
    names = ["streams", "block_output", "post_gate", "memory", "key_scale", "query_scale", "value_scale", "conv_weight"]
    names += ["past_state", "tree_parent_ids"]
    outputs = ["output", "present_state", "state_update" if include_state_update else ""]
    return [
        _node(
            "EngramInjection",
            [name if name in feeds else "" for name in names],
            outputs,
            num_branches=_BRANCHES,
            epsilon=1e-6,
            score_divisor=score_divisor,
            score_epsilon=1e-6,
            dilation=_DILATION,
            state_length=_STATE,
            state_update_capacity=capacity,
        )
    ]


def _separate_nodes(feeds, capacity, hidden, score_divisor=_DIVISOR):
    channels = _BRANCHES * hidden
    constants = {
        "split": np.array([channels, hidden], np.int64),
        "to_4d": np.array([0, 0, _BRANCHES, hidden], np.int64),
        "to_3d": np.array([0, 0, -1], np.int64),
        "last": np.array([-1], np.int64),
        "before_last": np.array([-2], np.int64),
        "divisor_f32": np.array(score_divisor, np.float32),
        "score_epsilon_f32": np.array(1e-6, np.float32),
    }

    def onnx_node(op, inputs, outputs, **attributes):
        return _node(op, inputs, outputs, domain="", **attributes)

    def norm(x, scale, y):
        return _node("BranchwiseRMSNorm", [x, scale], [y], epsilon=1e-6, num_branches=_BRANCHES)

    x = "streams"
    nodes = []
    if "block_output" in feeds:
        x = "x"
        nodes = [
            onnx_node("Reshape", ["streams", "to_4d"], ["streams_4d"]),
            onnx_node("Unsqueeze", ["post_gate", "last"], ["post_gate_4d"]),
            onnx_node("Unsqueeze", ["block_output", "before_last"], ["block_4d"]),
            onnx_node("Mul", ["post_gate_4d", "block_4d"], ["gated_block"]),
            onnx_node("Add", ["streams_4d", "gated_block"], ["x_4d"]),
            onnx_node("Reshape", ["x_4d", "to_3d"], ["x"]),
        ]
    nodes += [
        onnx_node("Split", ["memory", "split"], ["key", "value"], axis=-1),
        norm("key", "key_scale", "key_n"),
        onnx_node("Reshape", ["key_n", "to_4d"], ["key_4d"]),
        norm(x, "query_scale", "query_n"),
        onnx_node("Reshape", ["query_n", "to_4d"], ["query_4d"]),
        onnx_node("Mul", ["key_4d", "query_4d"], ["product"]),
        onnx_node("ReduceSum", ["product", "last"], ["sum"], keepdims=1),
        onnx_node("CastLike", ["divisor_f32", "sum"], ["divisor"]),
        onnx_node("Div", ["sum", "divisor"], ["score"]),
        onnx_node("Sign", ["score"], ["sign"]),
        onnx_node("Abs", ["score"], ["magnitude"]),
        onnx_node("CastLike", ["score_epsilon_f32", "score"], ["score_epsilon"]),
        onnx_node("Max", ["magnitude", "score_epsilon"], ["clamped"]),
        onnx_node("Sqrt", ["clamped"], ["root"]),
        onnx_node("Mul", ["sign", "root"], ["logit"]),
        onnx_node("Sigmoid", ["logit"], ["gate"]),
        onnx_node("Unsqueeze", ["value", "before_last"], ["value_4d"]),
        onnx_node("Mul", ["gate", "value_4d"], ["gated_4d"]),
        onnx_node("Reshape", ["gated_4d", "to_3d"], ["gated"]),
        norm("gated", "value_scale", "normed"),
        _node(
            "CausalConvWithState",
            [
                "normed",
                "conv_weight",
                "",
                "past_state" if "past_state" in feeds else "",
                "tree_parent_ids" if "tree_parent_ids" in feeds else "",
            ],
            ["conv", "present_state", "state_update"],
            activation="silu",
            channels_last=1,
            dilation=_DILATION,
            input_channels=channels,
            ndim=1,
            state_channels_last=0,
            state_length=_STATE,
            state_update_capacity=capacity,
        ),
        onnx_node("Add", ["gated", "conv"], ["added"]),
        onnx_node("Add", [x, "added"], ["output"]),
    ]
    return nodes, [numpy_helper.from_array(value, name) for name, value in constants.items()]


def _run(
    nodes,
    initializers,
    feeds,
    elem_type,
    constant_weights,
    include_state_update=True,
    enable_cuda_graph=False,
    replay_count=1,
):
    inputs, casts, run_feeds, initializers = [], [], {}, list(initializers)
    for name, value in feeds.items():
        weight = name.endswith("_scale") or name == "conv_weight"
        if name == "tree_parent_ids":
            inputs.append(helper.make_tensor_value_info(name, TensorProto.INT32, value.shape))
            run_feeds[name] = value
        elif weight and constant_weights:
            if name.endswith("_scale"):
                initializers.append(numpy_helper.from_array(value, name))
            else:
                half = elem_type == TensorProto.FLOAT16
                raw = value.astype(np.float16) if half else (value.view(np.uint32) >> 16).astype(np.uint16)
                initializers.append(helper.make_tensor(name, elem_type, value.shape, raw.tobytes(), raw=True))
        elif name.endswith("_scale"):
            inputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, value.shape))
            run_feeds[name] = value
        else:
            inputs.append(helper.make_tensor_value_info(name + "_f32", TensorProto.FLOAT, value.shape))
            casts.append(helper.make_node("Cast", [name + "_f32"], [name], to=elem_type))
            run_feeds[name + "_f32"] = value
    outputs = ["output", "present_state"] + (["state_update"] if include_state_update else [])
    casts_back = [helper.make_node("Cast", [name], [name + "_f32"], to=TensorProto.FLOAT) for name in outputs]
    graph = helper.make_graph(
        casts + nodes + casts_back,
        "engram_injection",
        inputs,
        [helper.make_tensor_value_info(name + "_f32", TensorProto.FLOAT, None) for name in outputs],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(_MS, 1)])
    model.ir_version = 10
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    provider = (
        ("CUDAExecutionProvider", {"enable_cuda_graph": "1", "min_num_runs_before_cuda_graph_capture": "2"})
        if enable_cuda_graph
        else "CUDAExecutionProvider"
    )
    session = onnxruntime.InferenceSession(model.SerializeToString(), options, providers=[provider])
    results = None
    for _ in range(replay_count):
        results = session.run(None, run_feeds)
    return results


@unittest.skipUnless(_has_cuda(), "CUDA execution provider is not available")
class TestEngramInjection(unittest.TestCase):
    def test_schema_rejects_non_four_tap_convolution(self):
        hidden = 4
        channels = _BRANCHES * hidden
        feeds = {
            "streams": np.zeros((1, 1, channels), np.float16),
            "memory": np.zeros((1, 1, channels + hidden), np.float16),
            "conv_weight": np.zeros((channels, 1, 3), np.float16),
            "key_scale": np.ones(channels, np.float32),
            "query_scale": np.ones(channels, np.float32),
            "value_scale": np.ones(channels, np.float32),
        }
        with self.assertRaisesRegex(Exception, "exactly four taps"):
            _run(_fused_nodes(feeds, 0), [], feeds, TensorProto.FLOAT16, constant_weights=False)

    def test_matches_separate_operators(self):
        rng = np.random.default_rng(0)
        chain = np.arange(-1, 7, dtype=np.int32)
        bushy = np.array([-1, 0, 0, 1, 3, 4, 2, 5], np.int32)
        sequence = np.full(8, -2, np.int32)
        for elem_type in (TensorProto.BFLOAT16, TensorProto.FLOAT16):
            for hidden, batch, length, parents, block, past, constant in (
                (2048, 1, 8, bushy, True, True, True),
                (2048, 1, 8, chain, True, True, True),
                (2048, 1, 8, sequence, True, True, False),
                (2048, 1, 40, np.full(40, -2, np.int32), True, True, True),  # a prompt
                (512, 1, 1, None, True, True, True),  # shorter than the state and its update
                (512, 2, 8, np.concatenate([bushy, chain]), False, True, True),
                (24, 3, 5, None, False, False, False),
            ):
                with self.subTest(elem_type=elem_type, hidden=hidden, batch=batch, length=length, parents=parents):
                    channels = _BRANCHES * hidden

                    def value(*shape, scale=1.0, elem_type=elem_type):
                        return _round((rng.standard_normal(shape) * scale).astype(np.float32), elem_type)

                    feeds = {
                        "streams": value(batch, length, channels),
                        "memory": value(batch, length, channels + hidden),
                        "conv_weight": value(channels, 1, 4, scale=0.3),
                    }
                    for name in ("key_scale", "query_scale", "value_scale"):
                        feeds[name] = (1 + 0.2 * rng.standard_normal(channels)).astype(np.float32)
                    # The queries resemble the keys, so that the gates are not all one half.
                    feeds["streams"] = _round(feeds["streams"] + 0.2 * feeds["memory"][..., :channels], elem_type)
                    if block:
                        feeds["block_output"] = value(batch, length, hidden)
                        feeds["post_gate"] = value(batch, length, _BRANCHES)
                    if past:
                        feeds["past_state"] = value(batch, channels, _STATE)
                    if parents is not None:
                        feeds["tree_parent_ids"] = parents
                    want = _run(*_separate_nodes(feeds, 8, hidden), feeds, elem_type, constant)
                    got = _run(_fused_nodes(feeds, 8), [], feeds, elem_type, constant)
                    # The sums over a branch add up in another order, so a value next to a rounding boundary can differ
                    # by one unit in the last place.
                    ulp = 2.0**-7 if elem_type == TensorProto.BFLOAT16 else 2.0**-10
                    for name, x, y in zip(("output", "present_state", "state_update"), got, want, strict=True):
                        self.assertEqual(x.shape, y.shape, name)
                        self.assertGreater(np.abs(y).max(), 0, name)
                        np.testing.assert_allclose(x, y, rtol=0, atol=2 * ulp * np.abs(y).max(), err_msg=name)
                        self.assertLess(np.mean(x != y), 0.02, name)

    def test_zero_state_update_capacity_keeps_requested_output(self):
        elem_type = TensorProto.FLOAT16
        hidden = 4
        channels = _BRANCHES * hidden
        feeds = {
            "streams": np.zeros((1, 1, channels), np.float16),
            "memory": np.zeros((1, 1, channels + hidden), np.float16),
            "conv_weight": np.zeros((channels, 1, 4), np.float16),
            "key_scale": np.ones(channels, np.float32),
            "query_scale": np.ones(channels, np.float32),
            "value_scale": np.ones(channels, np.float32),
        }
        got = _run(_fused_nodes(feeds, 0), [], feeds, elem_type, constant_weights=False)
        self.assertEqual(got[2].shape, (1, 0, channels))
        omitted = _run(
            _fused_nodes(feeds, 0, include_state_update=False),
            [],
            feeds,
            elem_type,
            constant_weights=False,
            include_state_update=False,
        )
        self.assertEqual(len(omitted), 2)

    def test_nan_score_matches_separate_operators_when_half_divisor_underflows(self):
        hidden = 4
        channels = _BRANCHES * hidden
        for elem_type, divisor in ((TensorProto.FLOAT16, 1e-8), (TensorProto.BFLOAT16, 1e-41)):
            feeds = {
                "streams": np.zeros((1, 1, channels), np.float32),
                "memory": np.zeros((1, 1, channels + hidden), np.float32),
                "conv_weight": np.zeros((channels, 1, 4), np.float32),
                "key_scale": np.ones(channels, np.float32),
                "query_scale": np.ones(channels, np.float32),
                "value_scale": np.ones(channels, np.float32),
            }
            want = _run(*_separate_nodes(feeds, 1, hidden, divisor), feeds, elem_type, constant_weights=False)
            got = _run(_fused_nodes(feeds, 1, divisor), [], feeds, elem_type, constant_weights=False)
            for actual, expected in zip(got, want, strict=True):
                np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))

    def test_producer_chain_cuda_graph_replay(self):
        rng = np.random.default_rng(3)
        hidden = 4
        channels = _BRANCHES * hidden
        for elem_type in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
            feeds = {
                "streams": rng.standard_normal((1, 1, channels)).astype(np.float32),
                "block_output": rng.standard_normal((1, 1, hidden)).astype(np.float32),
                "post_gate": rng.standard_normal((1, 1, _BRANCHES)).astype(np.float32),
                "memory": rng.standard_normal((1, 1, channels + hidden)).astype(np.float32),
                "conv_weight": rng.standard_normal((channels, 1, 4)).astype(np.float32),
                "key_scale": np.ones(channels, np.float32),
                "query_scale": np.ones(channels, np.float32),
                "value_scale": np.ones(channels, np.float32),
                "past_state": rng.standard_normal((1, channels, _STATE)).astype(np.float32),
            }
            expected = _run(_fused_nodes(feeds, 2), [], feeds, elem_type, constant_weights=True)
            replayed = _run(
                _fused_nodes(feeds, 2),
                [],
                feeds,
                elem_type,
                constant_weights=True,
                enable_cuda_graph=True,
                replay_count=4,
            )
            for actual, want in zip(replayed, expected, strict=True):
                np.testing.assert_array_equal(actual, want)


if __name__ == "__main__":
    unittest.main()
