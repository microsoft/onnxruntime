# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# -------------------------------------------------------------------------
"""DraftCandidateScores on CUDA against a NumPy implementation of its schema."""

import unittest

import numpy as np
from onnx import TensorProto, helper, numpy_helper
from test_gated_delta_net_mixer import _cuda_sm, _has_cuda, _round

import onnxruntime


def _reference(feeds, top_k, elem_type):
    drafts = feeds["unary_scale"].size
    rows = len(feeds["logits"])
    batch = rows // drafts
    order = np.argsort(-feeds["logits"], axis=1, kind="stable")[:, :top_k]
    values = np.take_along_axis(feeds["logits"], order, 1).reshape(batch, drafts, 1, top_k)
    ids = feeds["token_ids"][order] if "token_ids" in feeds else order
    ids = ids.reshape(batch, drafts, top_k)
    anchors = feeds["input_ids"].reshape(batch, -1)[:, 0]
    previous = np.concatenate([np.repeat(anchors[:, None, None], top_k, axis=2), ids[:, :-1]], axis=1)
    hidden = feeds["hidden"].reshape(batch, drafts, 1, -1)

    def gather(codebook, indices):
        indices = indices.copy()
        negative = indices < 0
        indices[negative] += len(codebook)
        valid = (indices >= 0) & (indices < len(codebook))
        rows = np.zeros((*indices.shape, codebook.shape[1]), dtype=codebook.dtype)
        rows[valid] = codebook[indices[valid]]
        return rows

    left = _round((gather(feeds["predecessors"], previous) * hidden).astype(np.float32), elem_type).astype(np.float64)
    right = gather(feeds["successors"], ids).astype(np.float64)
    pairs = left @ right.transpose(0, 1, 3, 2)
    pairs = _round(pairs.astype(np.float32), elem_type)
    pair_scale, unary_scale = (feeds[name].reshape(1, drafts, 1, 1) for name in ("pair_scale", "unary_scale"))
    output_ids = np.where(
        (ids >= np.iinfo(np.int32).min) & (ids <= np.iinfo(np.int32).max), ids, -1
    ).astype(np.int32)
    return output_ids, pairs * pair_scale + values * unary_scale


def _run(feeds, top_k, elem_type, enable_cuda_graph=False, replay_count=1):
    names = ["logits", "hidden", "input_ids", "predecessors", "successors", "unary_scale", "pair_scale", "token_ids"]
    if "token_ids" not in feeds:
        names.pop()
    nodes, inputs, initializers, run_feeds = [], [], [], {}
    for name in names:
        value = feeds[name]
        if name in ("unary_scale", "pair_scale", "token_ids"):
            initializers.append(numpy_helper.from_array(value, name))
        elif name == "input_ids":
            inputs.append(helper.make_tensor_value_info(name, TensorProto.INT64, value.shape))
            run_feeds[name] = value
        else:
            inputs.append(helper.make_tensor_value_info(name + "_f32", TensorProto.FLOAT, value.shape))
            nodes.append(helper.make_node("Cast", [name + "_f32"], [name], to=elem_type))
            run_feeds[name + "_f32"] = value
    nodes.append(
        helper.make_node(
            "DraftCandidateScores", names, ["candidate_ids", "scores"], domain="com.microsoft", top_k=top_k
        )
    )
    graph = helper.make_graph(
        nodes,
        "draft_candidate_scores",
        inputs,
        [
            helper.make_tensor_value_info("candidate_ids", TensorProto.INT32, None),
            helper.make_tensor_value_info("scores", TensorProto.FLOAT, None),
        ],
        initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
    )
    model.ir_version = 10
    provider = (
        ("CUDAExecutionProvider", {"enable_cuda_graph": "1", "min_num_runs_before_cuda_graph_capture": "2"})
        if enable_cuda_graph
        else "CUDAExecutionProvider"
    )
    session = onnxruntime.InferenceSession(model.SerializeToString(), providers=[provider])
    results = None
    for _ in range(replay_count):
        results = session.run(None, run_feeds)
    return results


@unittest.skipUnless(_has_cuda() and _cuda_sm() >= 80, "DraftCandidateScores requires an SM80+ CUDA device")
class TestDraftCandidateScores(unittest.TestCase):
    def test_matches_reference(self):
        rng = np.random.default_rng(0)
        for elem_type in (TensorProto.BFLOAT16, TensorProto.FLOAT16):
            for batch, drafts, vocab, codes, rank, top_k, mapped in (
                (1, 7, 98624, 120000, 256, 16, True),
                (1, 7, 98624, 98624, 256, 32, False),
                (2, 3, 5000, 7001, 64, 16, True),
                (1, 1, 40, 40, 16, 32, False),
                (1, 2, 20000, 20000, 1024, 16, False),
            ):
                with self.subTest(elem_type=elem_type, batch=batch, vocab=vocab, rank=rank, top_k=top_k):

                    def value(*shape, elem_type=elem_type):
                        return _round(rng.standard_normal(shape).astype(np.float32), elem_type)

                    feeds = {
                        # Rounded to 16 bits, some of the largest logits are equal.
                        "logits": value(batch * drafts, vocab),
                        "hidden": value(batch * drafts, rank),
                        "input_ids": rng.integers(0, codes, batch * (drafts + 1)),
                        "predecessors": value(codes, rank),
                        "successors": value(codes, rank),
                        "unary_scale": rng.uniform(0.5, 1, (1, drafts, 1, 1)).astype(np.float32),
                        "pair_scale": rng.uniform(0.5, 1, (1, drafts, 1, 1)).astype(np.float32),
                    }
                    if mapped:
                        feeds["token_ids"] = np.sort(rng.choice(codes, vocab, replace=False)).astype(np.int64)
                    ids, scores = _run(feeds, top_k, elem_type)
                    want_ids, want_scores = _reference(feeds, top_k, elem_type)
                    np.testing.assert_array_equal(ids, want_ids)
                    ulp = 2.0**-7 if elem_type == TensorProto.BFLOAT16 else 2.0**-10
                    np.testing.assert_allclose(scores, want_scores, rtol=0, atol=ulp * np.abs(want_scores).max())
                    # The product is exact but for the order of the additions.
                    self.assertGreater(np.mean(np.isclose(scores, want_scores, rtol=1e-6, atol=1e-6)), 0.98)

    def test_threshold_overflow_keeps_stable_topk_order(self):
        rng = np.random.default_rng(1)
        batch, drafts, vocab, codes, rank, top_k = 1, 1, 8192, 8192, 16, 32
        logits = np.zeros((batch * drafts, vocab), np.float16)
        logits[:, :512] = 1
        logits[:, 512:] = -1
        feeds = {
            "logits": logits,
            "hidden": _round(rng.standard_normal((batch * drafts, rank)).astype(np.float32), TensorProto.FLOAT16),
            "input_ids": np.array([0, 1], np.int64),
            "predecessors": _round(rng.standard_normal((codes, rank)).astype(np.float32), TensorProto.FLOAT16),
            "successors": _round(rng.standard_normal((codes, rank)).astype(np.float32), TensorProto.FLOAT16),
            "unary_scale": np.ones((1, drafts, 1, 1), np.float32),
            "pair_scale": np.ones((1, drafts, 1, 1), np.float32),
            "token_ids": rng.permutation(codes).astype(np.int64),
        }
        got_ids, got_scores = _run(feeds, top_k, TensorProto.FLOAT16)
        want_ids, want_scores = _reference(feeds, top_k, TensorProto.FLOAT16)
        np.testing.assert_array_equal(got_ids, want_ids)
        np.testing.assert_allclose(got_scores, want_scores, rtol=0, atol=2**-10 * np.abs(want_scores).max())

    def test_invalid_token_ids_use_zero_codebook_rows(self):
        rng = np.random.default_rng(2)
        batch, drafts, vocab, codes, rank, top_k = 1, 2, 64, 40, 16, 16
        logits = np.zeros((batch * drafts, vocab), np.float16)
        logits[:, :top_k] = 4
        token_ids = np.arange(vocab, dtype=np.int64) % codes
        token_ids[:top_k] = codes + np.arange(top_k)
        token_ids[0] = np.iinfo(np.int64).max
        feeds = {
            "logits": logits,
            "hidden": _round(rng.standard_normal((batch * drafts, rank)).astype(np.float32), TensorProto.FLOAT16),
            "input_ids": np.array([codes + 1, 0, 1], np.int64),
            "predecessors": _round(rng.standard_normal((codes, rank)).astype(np.float32), TensorProto.FLOAT16),
            "successors": _round(rng.standard_normal((codes, rank)).astype(np.float32), TensorProto.FLOAT16),
            "unary_scale": np.ones((1, drafts, 1, 1), np.float32),
            "pair_scale": np.ones((1, drafts, 1, 1), np.float32),
            "token_ids": token_ids,
        }
        got_ids, got_scores = _run(feeds, top_k, TensorProto.FLOAT16)
        want_ids, want_scores = _reference(feeds, top_k, TensorProto.FLOAT16)
        np.testing.assert_array_equal(got_ids, want_ids)
        np.testing.assert_allclose(got_scores, want_scores, rtol=0, atol=2**-10 * np.abs(want_scores).max())

    def test_rejects_rows_exceeding_cuda_grid_limit(self):
        rows, vocab, codes, rank = 65536, 16, 16, 16
        feeds = {
            "logits": np.zeros((rows, vocab), np.float16),
            "hidden": np.zeros((rows, rank), np.float16),
            "input_ids": np.zeros((rows * 2,), np.int64),
            "predecessors": np.zeros((codes, rank), np.float16),
            "successors": np.zeros((codes, rank), np.float16),
            "unary_scale": np.ones((1, 1, 1, 1), np.float32),
            "pair_scale": np.ones((1, 1, 1, 1), np.float32),
        }
        with self.assertRaises(Exception):
            _run(feeds, 16, TensorProto.FLOAT16)

    def test_producer_chain_cuda_graph_replay(self):
        rng = np.random.default_rng(3)
        batch, drafts, vocab, codes, rank, top_k = 1, 2, 8192, 64, 16, 32
        feeds = {
            "logits": _round(rng.standard_normal((batch * drafts, vocab)).astype(np.float32), TensorProto.FLOAT16),
            "hidden": _round(rng.standard_normal((batch * drafts, rank)).astype(np.float32), TensorProto.FLOAT16),
            "input_ids": np.array([0, 1, 2], np.int64),
            "predecessors": _round(rng.standard_normal((codes, rank)).astype(np.float32), TensorProto.FLOAT16),
            "successors": _round(rng.standard_normal((codes, rank)).astype(np.float32), TensorProto.FLOAT16),
            "unary_scale": np.ones((1, drafts, 1, 1), np.float32),
            "pair_scale": np.ones((1, drafts, 1, 1), np.float32),
        }
        got_ids, got_scores = _run(feeds, top_k, TensorProto.FLOAT16, enable_cuda_graph=True, replay_count=4)
        want_ids, want_scores = _reference(feeds, top_k, TensorProto.FLOAT16)
        np.testing.assert_array_equal(got_ids, want_ids)
        np.testing.assert_allclose(got_scores, want_scores, rtol=0, atol=2**-10 * np.abs(want_scores).max())


if __name__ == "__main__":
    unittest.main()
