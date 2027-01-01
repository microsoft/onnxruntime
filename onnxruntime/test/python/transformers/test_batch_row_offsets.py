# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# -------------------------------------------------------------------------
"""Decode steps whose requests have different numbers of rows (row_offsets), against one run per request."""

import unittest

import numpy as np
from onnx import TensorProto, helper
from test_gated_delta_net_mixer import _cuda_sm, _has_cuda, _round_bf16

import onnxruntime

_BF16, _FLOAT, _INT8, _INT32, _INT64 = (
    TensorProto.BFLOAT16,
    TensorProto.FLOAT,
    TensorProto.INT8,
    TensorProto.INT32,
    TensorProto.INT64,
)
_NUMPY = {_FLOAT: np.float32, _INT8: np.int8, _INT32: np.int32, _INT64: np.int64}
_WIDTHS = [8, 1, 5, 2]  # 16 rows in tensors of 4 x 4


def _offsets(widths):
    return np.cumsum([0, *widths]).astype(np.int32)


def _run(op, inputs, outputs, attributes, feeds, config=None):
    """Runs one operator. inputs has (name, element type) in order, a name of None for an absent input; BF16 tensors enter
    and leave as float32."""
    graph_inputs, casts, names, run_feeds = [], [], [], {}
    for name, elem_type in inputs:
        if name is None or name not in feeds:
            names.append("")
            continue
        names.append(name)
        value = feeds[name]
        if elem_type == _BF16:
            graph_inputs.append(helper.make_tensor_value_info(name + "_f32", _FLOAT, value.shape))
            casts.append(helper.make_node("Cast", [name + "_f32"], [name], to=_BF16))
            run_feeds[name + "_f32"] = value.astype(np.float32)
        else:
            graph_inputs.append(helper.make_tensor_value_info(name, elem_type, value.shape))
            run_feeds[name] = value.astype(_NUMPY[elem_type])
    node = helper.make_node(op, names, [name for name, _ in outputs], domain="com.microsoft", **attributes)
    graph_outputs, casts_back = [], []
    for name, elem_type in outputs:
        if elem_type == _BF16:
            casts_back.append(helper.make_node("Cast", [name], [name + "_f32"], to=_FLOAT))
            graph_outputs.append(helper.make_tensor_value_info(name + "_f32", _FLOAT, None))
        else:
            graph_outputs.append(helper.make_tensor_value_info(name, elem_type, None))
    graph = helper.make_graph([*casts, node, *casts_back], op, graph_inputs, graph_outputs)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )
    model.ir_version = 10
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    for key, value in (config or {}).items():
        options.add_session_config_entry(key, value)
    session = onnxruntime.InferenceSession(model.SerializeToString(), options, providers=["CUDAExecutionProvider"])
    return dict(zip([name for name, _ in outputs], session.run(None, run_feeds), strict=True))


def _tree(rng, rows):
    return np.array([-1, *(rng.integers(0, row) for row in range(1, rows))], np.int32)


@unittest.skipUnless(_has_cuda() and _cuda_sm() >= 90, "needs a CUDA device with the fused decode kernels")
class TestBatchRowOffsets(unittest.TestCase):
    def _check(self, run, by_row, by_request, widths, tolerances):
        """run(widths, row_offsets, requests) returns the outputs for some requests. The rows of by_row outputs and the
        entries of by_request outputs must be those of the requests on their own."""
        offsets = _offsets(widths)
        together = run(widths, offsets, range(len(widths)))
        for b, rows in enumerate(widths):
            alone = run([rows], None, [b])
            for name in by_row:
                got = together[name].reshape(sum(widths), -1)[offsets[b] : offsets[b + 1]]
                want = alone[name].reshape(rows, -1)
                self.assertGreater(np.abs(want).max(), 0, name)
                np.testing.assert_allclose(got, want, rtol=0, atol=tolerances[name], err_msg=f"{name} of request {b}")
            for name in by_request:
                np.testing.assert_allclose(
                    together[name][b], alone[name][0], rtol=0, atol=tolerances[name], err_msg=f"{name} of request {b}"
                )

    def test_recurrence(self):
        rng = np.random.default_rng(1)
        heads_qk, heads_v, dim, capacity = 2, 4, 128, 8
        key_width, value_width = heads_qk * dim, heads_v * dim
        channels = 2 * key_width + value_width
        batch, total = len(_WIDTHS), sum(_WIDTHS)

        def normal(*shape, scale=0.5):
            return _round_bf16((rng.standard_normal(shape) * scale).astype(np.float32))

        rows = {
            "projected": normal(total, channels + value_width),
            "gates": normal(total, 2 * heads_v),
            "tree_parent_ids": np.concatenate([_tree(rng, width) for width in _WIDTHS]),
        }
        requests = {
            "past_conv": normal(batch, channels, 4),
            "past_recurrent": rng.standard_normal((batch, heads_v, dim, dim)).astype(np.float32) * 0.05,
            "capture_count": np.array(_WIDTHS, np.int32),
        }
        transition = heads_v + key_width + value_width
        pending = {
            "pending_conv": normal(batch, capacity, channels),
            "pending_recurrent": rng.uniform(0.2, 0.9, (batch, capacity * transition)).astype(np.float32) * 0.1,
            "pending_count": np.array([3, 0, 8, -1], np.int32),  # -1: nothing pending, and the states are not deferred
        }
        shared = {
            "conv_weight": normal(channels, 1, 4, scale=0.4),
            "a_log": rng.uniform(-1, 1, heads_v).astype(np.float32),
            "dt_bias": rng.uniform(-0.5, 0.5, heads_v).astype(np.float32),
            "norm_weight": _round_bf16(rng.uniform(0.5, 1.5, dim).astype(np.float32)),
        }
        inputs = [("projected", _BF16), (None, 0), ("gates", _BF16), (None, 0), ("conv_weight", _BF16), (None, 0)]
        inputs += [("past_conv", _BF16), ("past_recurrent", _FLOAT), ("a_log", _FLOAT), ("dt_bias", _FLOAT)]
        inputs += [("norm_weight", _BF16), ("capture_count", _INT32)]
        inputs += [("pending_conv", _BF16), ("pending_recurrent", _FLOAT), ("pending_count", _INT32)]
        inputs += [("tree_parent_ids", _INT32), ("row_offsets", _INT32)]
        outputs = [("output", _BF16), ("present_conv", _BF16), ("present_recurrent", _FLOAT)]
        outputs += [("conv_update", _BF16), ("recurrent_update", _FLOAT)]
        attributes = {"epsilon": 1e-6, "norm_activation": "sigmoid", "scale": 0.0, "state_length": 4}
        attributes |= {"state_update_capacity": capacity, "transpose_value_heads": 0}
        all_offsets = _offsets(_WIDTHS)

        def run(widths, row_offsets, which):
            pick = np.concatenate([np.arange(all_offsets[b], all_offsets[b + 1]) for b in which])
            feeds = {name: value[pick] for name, value in rows.items()}
            for name in ("projected", "gates"):
                feeds[name] = feeds[name].reshape(len(widths), -1, feeds[name].shape[-1])
            feeds |= {name: value[list(which)] for name, value in requests.items()} | shared
            if row_offsets is not None:
                feeds["row_offsets"] = row_offsets
            result = _run("GatedDeltaNetMixer", inputs, outputs, attributes, feeds)
            # Only the captured transitions are specified.
            update = result.pop("recurrent_update")
            sections = np.split(update, np.cumsum([capacity * heads_v, capacity * key_width]), axis=1)
            for index, section in enumerate(sections):
                section = section.reshape(len(widths), capacity, -1)
                for b, width in enumerate(widths):
                    section[b, width:] = 0
                result[f"transition_{index}"] = section
            return result

        names = ["present_conv", "present_recurrent", "conv_update", "transition_0", "transition_1", "transition_2"]
        for name, extra in (("states applied", {}), ("states deferred", pending)):
            with self.subTest(name):
                requests |= extra
                self._check(run, ["output"], names, _WIDTHS, dict.fromkeys(["output", *names], 0))

    def test_ngram_injection(self):
        rng = np.random.default_rng(2)
        branches, hidden, state = 4, 512, 9
        channels, batch, total = branches * hidden, len(_WIDTHS), sum(_WIDTHS)

        def normal(*shape, scale=1.0):
            return _round_bf16((rng.standard_normal(shape) * scale).astype(np.float32))

        rows = {
            "streams": normal(total, channels),
            "block_output": normal(total, hidden),
            "post_gate": normal(total, branches),
            "memory": normal(total, channels + hidden),
            "tree_parent_ids": np.concatenate([_tree(rng, width) for width in _WIDTHS]),
        }
        past = normal(batch, channels, state)
        shared = {"conv_weight": normal(channels, 1, 4, scale=0.3)}
        for name in ("key_scale", "query_scale", "value_scale"):
            shared[name] = (1 + 0.2 * rng.standard_normal(channels)).astype(np.float32)
        inputs = [("streams", _BF16), ("block_output", _BF16), ("post_gate", _BF16), ("memory", _BF16)]
        inputs += [("key_scale", _FLOAT), ("query_scale", _FLOAT), ("value_scale", _FLOAT), ("conv_weight", _BF16)]
        inputs += [("past_state", _BF16), ("tree_parent_ids", _INT32), ("row_offsets", _INT32)]
        outputs = [("output", _BF16), ("present_state", _BF16), ("state_update", _BF16)]
        attributes = {"num_branches": branches, "epsilon": 1e-6, "score_divisor": 45.25, "score_epsilon": 1e-6}
        attributes |= {"dilation": 3, "state_length": state, "state_update_capacity": 8}
        all_offsets = _offsets(_WIDTHS)

        def run(widths, row_offsets, which, capacity=8):
            pick = np.concatenate([np.arange(all_offsets[b], all_offsets[b + 1]) for b in which])
            feeds = {name: value[pick] for name, value in rows.items()}
            for name in ("streams", "block_output", "post_gate", "memory"):
                feeds[name] = feeds[name].reshape(len(widths), -1, feeds[name].shape[-1])
            feeds |= {"past_state": past[list(which)]} | shared
            if row_offsets is not None:
                feeds["row_offsets"] = row_offsets
            return _run("EngramInjection", inputs, outputs, attributes | {"state_update_capacity": capacity}, feeds)

        names = ["present_state", "state_update"]
        self._check(run, ["output"], names, _WIDTHS, dict.fromkeys(["output", *names], 0))
        with self.assertRaisesRegex(Exception, "state_update_capacity of at most 32"):
            run(_WIDTHS, all_offsets, range(batch), capacity=40)

    def test_sparse_attention(self):
        rng = np.random.default_rng(3)
        heads, kv_heads, dim, capacity, selected = 16, 2, 256, 2048, 1024
        batch, total = len(_WIDTHS), sum(_WIDTHS)
        committed = np.array([1500, 1100, 700, 2040], np.int32)
        committed[3] = capacity - _WIDTHS[3]  # ends at the last position of the cache
        all_offsets = _offsets(_WIDTHS)

        def normal(*shape, scale=1.0):
            return _round_bf16((rng.standard_normal(shape) * scale).astype(np.float32))

        indices, counts = np.full((total, selected), -1, np.int32), np.zeros(total, np.int32)
        for b, width in enumerate(_WIDTHS):
            for s in range(width):
                row, visible = all_offsets[b] + s, committed[b] + s + 1
                counts[row] = min(selected, visible) - 7 * s
                older = np.sort(rng.choice(visible - 1, counts[row] - 1, replace=False))
                indices[row, : counts[row]] = [*older, visible - 1]  # every row sees itself
        rows = {
            "query": normal(total, heads * dim),
            "key": normal(total, kv_heads * dim),
            "value": normal(total, kv_heads * dim),
            "selected_indices": indices,
            "selected_counts": counts,
            "position_ids": np.concatenate([committed[b] + np.arange(w) for b, w in enumerate(_WIDTHS)]),
        }
        past = {
            name: rng.integers(-127, 128, (batch, kv_heads, capacity, dim), dtype=np.int8)
            for name in ("past_key", "past_value")
        }
        angles = np.outer(np.arange(capacity), 10000.0 ** (-np.arange(32) / 32)).astype(np.float32)
        shared = {
            "total_length": np.array([capacity], np.int32),
            "cos_cache": np.cos(angles),
            "sin_cache": np.sin(angles),
            "q_norm": np.ones(dim, np.float32),
            "k_norm": np.ones(dim, np.float32),
            "key_scale": rng.uniform(0.01, 0.03, kv_heads * dim).astype(np.float32),
            "value_scale": rng.uniform(0.01, 0.03, kv_heads * dim).astype(np.float32),
        }
        inputs = [("query", _BF16), ("key", _BF16), ("value", _BF16), ("past_key", _INT8), ("past_value", _INT8)]
        inputs += [(None, 0), (None, 0), ("selected_indices", _INT32), ("selected_counts", _INT32)]
        inputs += [("seqlens_k", _INT32), ("total_length", _INT32), ("cos_cache", _FLOAT), ("sin_cache", _FLOAT)]
        inputs += [("position_ids", _INT64), ("q_norm", _FLOAT), ("k_norm", _FLOAT), (None, 0)]
        inputs += [("committed_length", _INT32), ("key_scale", _FLOAT), ("value_scale", _FLOAT), (None, 0)]
        inputs += [("row_offsets", _INT32)]
        outputs = [("output", _BF16), ("present_key", _INT8), ("present_value", _INT8), ("status", _INT32)]
        attributes = {"num_heads": heads, "kv_num_heads": kv_heads, "scale": 0.0625, "do_rotary": 1}
        attributes |= {"qk_norm_epsilon": 1e-6}
        config = {"ep.cuda.dsa_decode_int8_tc": "1"}

        def run(widths, row_offsets, which, positions=True, config=config, status=0):
            which = list(which)
            pick = np.concatenate([np.arange(all_offsets[b], all_offsets[b + 1]) for b in which])
            feeds = {name: value[pick] for name, value in rows.items()}
            for name in ("query", "key", "value"):
                feeds[name] = feeds[name].reshape(len(widths), -1, feeds[name].shape[-1])
            feeds["position_ids"] = feeds["position_ids"].reshape(len(widths), -1)
            if not positions:
                del feeds["position_ids"]
            feeds |= {name: value[which] for name, value in past.items()} | shared
            feeds["committed_length"] = committed[which]
            feeds["seqlens_k"] = committed[which] + np.array(widths, np.int32) - 1
            if row_offsets is not None:
                feeds["row_offsets"] = row_offsets
            result = _run("DynamicSparseAttention", inputs, outputs, attributes, feeds, config)
            code = result.pop("status").item()
            if status is not None:
                self.assertEqual(code, status)
            return result

        # The kernel may split the candidates of a row differently for another number of rows.
        tolerances = {"output": 2e-2, "present_key": 0, "present_value": 0}
        self._check(run, ["output"], ["present_key", "present_value"], _WIDTHS, tolerances)
        together = run(_WIDTHS, all_offsets, range(batch))
        for name, value in run(_WIDTHS, all_offsets, range(batch), positions=False).items():
            np.testing.assert_array_equal(value, together[name], err_msg=f"{name} without position_ids")
        # Padding rows that the offsets leave out belong to the last request: nobody else's cache changes.
        short = [8, 1, 5, 0]
        padded = run(_WIDTHS, _offsets(short), range(batch), status=None)
        for name in ("present_key", "present_value"):
            np.testing.assert_array_equal(padded[name][:3], together[name][:3], err_msg=f"{name} with padding rows")
        np.testing.assert_allclose(
            padded["output"].reshape(total, -1)[:14], together["output"].reshape(total, -1)[:14], rtol=0, atol=2e-2
        )
        with self.assertRaisesRegex(Exception, "row_offsets need the tensor-core decode kernel"):
            run(_WIDTHS, all_offsets, range(batch), config={"ep.cuda.dsa_decode_int8_tc": "0"})


if __name__ == "__main__":
    unittest.main()
