# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Numeric checks of the CUDA-only com.microsoft operators SquaredRelu, GatedGroupRMSNorm, WideResidualNorm,
Fp8BlockRoundTrip and PackedDsaIndexer against NumPy references of their schema documentation."""

import unittest

import numpy as np
from onnx import TensorProto, helper

import onnxruntime as ort


def has_cuda():
    return "CUDAExecutionProvider" in ort.get_available_providers()


def make_session(op_type, inputs, outputs, attrs=None):
    node = helper.make_node(
        op_type,
        [name for name, _, _ in inputs],
        [name for name, _, _ in outputs],
        domain="com.microsoft",
        **(attrs or {}),
    )
    graph = helper.make_graph(
        [node],
        op_type,
        [helper.make_tensor_value_info(name, dtype, shape) for name, dtype, shape in inputs if name],
        [helper.make_tensor_value_info(name, dtype, shape) for name, dtype, shape in outputs if name],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)], ir_version=8
    )
    return ort.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider"])


def rms_norm(x, epsilon):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + epsilon)


def e4m3_round(y):
    """Round float32 values with |y| <= 448 to float8 E4M3 (round to nearest even), returned as float32."""
    y = y.astype(np.float32)
    mag = np.abs(y)
    _, exponent = np.frexp(np.maximum(mag, np.float32(2.0**-6)))
    step = np.ldexp(np.float32(1.0), exponent - 1 - 3).astype(np.float32)
    return (np.round(y / step) * step).astype(np.float32)


def fp8_block_round_trip(x, block_size):
    blocks = x.astype(np.float32).reshape(-1, block_size)
    out = np.zeros_like(blocks)
    for i, block in enumerate(blocks):
        ratio = np.float32(np.max(np.abs(block))) / np.float32(448.0)
        if ratio == 0:
            continue
        mantissa, exponent = np.frexp(ratio)
        scale = ratio if mantissa == 0.5 else np.float32(np.ldexp(np.float32(1.0), exponent))
        out[i] = e4m3_round(block / scale) * scale
    return out.reshape(x.shape)


@unittest.skipUnless(has_cuda(), "CUDAExecutionProvider is required")
class TestNemoChonkCudaOps(unittest.TestCase):
    def test_squared_relu(self):
        rng = np.random.default_rng(1)
        x = rng.normal(0, 3, (4, 96)).astype(np.float32)
        for clamp in (0.0, 2.5):
            with self.subTest(clamp=clamp):
                sess = make_session(
                    "SquaredRelu",
                    [("X", TensorProto.FLOAT, list(x.shape))],
                    [("Y", TensorProto.FLOAT, list(x.shape))],
                    {"clamp": clamp},
                )
                clamped = clamp * np.tanh(x / clamp) if clamp > 0 else x
                expected = np.maximum(clamped, 0) ** 2
                np.testing.assert_allclose(sess.run(None, {"X": x})[0], expected, rtol=1e-5, atol=1e-6)
                if clamp > 0:
                    self.assertLessEqual(float(sess.run(None, {"X": x})[0].max()), clamp * clamp)

    def test_gated_group_rms_norm(self):
        rng = np.random.default_rng(2)
        rows = 3
        for group_size, width in ((64, 384), (96, 384), (160, 320), (192, 384), (224, 448), (256, 512)):
            with self.subTest(group_size=group_size):
                x = rng.normal(0, 1, (rows, width)).astype(np.float32)
                z = rng.normal(0, 1, (rows, width)).astype(np.float32)
                scale = rng.uniform(0.5, 1.5, width).astype(np.float32)
                sess = make_session(
                    "GatedGroupRMSNorm",
                    [
                        ("X", TensorProto.FLOAT, [rows, width]),
                        ("Z", TensorProto.FLOAT, [rows, width]),
                        ("S", TensorProto.FLOAT, [width]),
                    ],
                    [("Y", TensorProto.FLOAT, [rows, width])],
                    {"group_size": group_size, "epsilon": 1e-5},
                )
                gated = x * z / (1 + np.exp(-z))
                expected = rms_norm(gated.reshape(rows, -1, group_size), 1e-5).reshape(rows, width) * scale
                got = sess.run(None, {"X": x, "Z": z, "S": scale})[0]
                np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-5)

    def test_gated_group_rms_norm_empty(self):
        sess = make_session(
            "GatedGroupRMSNorm",
            [
                ("X", TensorProto.FLOAT, ["N", "D"]),
                ("Z", TensorProto.FLOAT, ["N", "D"]),
                ("S", TensorProto.FLOAT, ["D"]),
            ],
            [("Y", TensorProto.FLOAT, ["N", "D"])],
            {"group_size": 64},
        )
        for shape in ((0, 128), (2, 0)):
            with self.subTest(shape=shape):
                empty = np.zeros(shape, dtype=np.float32)
                got = sess.run(None, {"X": empty, "Z": empty, "S": np.ones(shape[1], dtype=np.float32)})[0]
                self.assertEqual(got.shape, shape)

    def test_gated_group_rms_norm_rejects_unsupported_group(self):
        sess = make_session(
            "GatedGroupRMSNorm",
            [("X", TensorProto.FLOAT, [1, 96]), ("Z", TensorProto.FLOAT, [1, 96]), ("S", TensorProto.FLOAT, [96])],
            [("Y", TensorProto.FLOAT, [1, 96])],
            {"group_size": 48},
        )
        ones = np.ones((1, 96), dtype=np.float32)
        with self.assertRaisesRegex(Exception, "group_size must be a multiple of 32"):
            sess.run(None, {"X": ones, "Z": ones, "S": np.ones(96, dtype=np.float32)})

    def test_wide_residual_norm(self):
        rng = np.random.default_rng(4)
        n, c, h = 3, 4, 256
        streams = rng.normal(0, 1, (n, c, h)).astype(np.float32)
        read_weights = rng.normal(0, 1, (2, c)).astype(np.float32)
        norm_weights = rng.uniform(0.5, 1.5, (2, h)).astype(np.float32)
        update = rng.normal(0, 1, (n, h)).astype(np.float32)
        update_1 = rng.normal(0, 1, (n, h)).astype(np.float32)
        retain = rng.uniform(0.5, 1.0, c).astype(np.float32)
        write = rng.uniform(0.0, 1.0, c).astype(np.float32)
        sess = make_session(
            "WideResidualNorm",
            [
                ("S", TensorProto.FLOAT, [n, c, h]),
                ("RW", TensorProto.FLOAT, [2, c]),
                ("NW", TensorProto.FLOAT, [2, h]),
                ("U", TensorProto.FLOAT, [n, h]),
                ("RET", TensorProto.FLOAT, [c]),
                ("WR", TensorProto.FLOAT, [c]),
                ("U1", TensorProto.FLOAT, [n, h]),
            ],
            [
                ("SO", TensorProto.FLOAT, [n, c, h]),
                ("Y0", TensorProto.FLOAT, [n, h]),
                ("Y1", TensorProto.FLOAT, [n, h]),
            ],
            {"epsilon": 1e-6},
        )
        feeds = {
            "S": streams,
            "RW": read_weights,
            "NW": norm_weights,
            "U": update,
            "RET": retain,
            "WR": write,
            "U1": update_1,
        }
        streams_out, y0, y1 = sess.run(None, feeds)
        expected_streams = retain[None, :, None] * streams + write[None, :, None] * (update + update_1)[:, None, :]
        np.testing.assert_allclose(streams_out, expected_streams, rtol=1e-5, atol=1e-5)
        for r, got in enumerate((y0, y1)):
            z = np.einsum("c,nch->nh", read_weights[r], expected_streams)
            np.testing.assert_allclose(got, rms_norm(z, 1e-6) * norm_weights[r], rtol=1e-4, atol=1e-4)

    def test_fp8_block_round_trip(self):
        rng = np.random.default_rng(5)
        x = (rng.normal(0, 1, (3, 256)) * np.array([[1e-3], [1.0], [300.0]])).astype(np.float32)
        x[1, 128:] = 0.0  # an all-zero block stays zero
        sess = make_session(
            "Fp8BlockRoundTrip",
            [("X", TensorProto.FLOAT, [3, 256])],
            [("Y", TensorProto.FLOAT, [3, 256])],
            {"block_size": 128},
        )
        got = sess.run(None, {"X": x})[0]
        np.testing.assert_array_equal(got, fp8_block_round_trip(x, 128))
        np.testing.assert_array_equal(got[1, 128:], 0.0)

    def test_packed_dsa_indexer(self):
        # Keys are multiples of e0 and queries are positive multiples of e0, so scores are exact and ordered by the
        # key value; negative values tie at score 0 and the earlier position must win.
        num_heads, head_size, capacity, topk = 2, 128, 8, 4
        cu = np.array([0, 3, 5, 7], dtype=np.int32)
        past = np.array([5, 0, 7], dtype=np.int32)
        batch, tokens = 3, 7
        state_values = np.zeros((batch, capacity), dtype=np.float32)
        state_values[0, :5] = [3, -1, 7, -2, 5]
        state_values[2, :7] = [1, 6, -2, 6, -3, 1, 0]
        new_key_values = np.array([2, 9, -4, 1, 2, 1, 3], dtype=np.float32)
        key_state = np.zeros((batch, capacity, head_size), dtype=np.float16)
        key_state[:, :, 0] = state_values
        key = np.zeros((tokens, head_size), dtype=np.float16)
        key[:, 0] = new_key_values
        query = np.zeros((tokens, num_heads * head_size), dtype=np.float16)
        query[:, 0] = 1.0
        query[:, head_size] = 0.5
        head_weights = np.full((tokens, num_heads), 0.25, dtype=np.float16)

        f16, i32 = TensorProto.FLOAT16, TensorProto.INT32
        sess = make_session(
            "PackedDsaIndexer",
            [
                ("Q", f16, [tokens, num_heads * head_size]),
                ("K", f16, [tokens, head_size]),
                ("W", f16, [tokens, num_heads]),
                ("CU", i32, [batch + 1]),
                ("PAST", i32, [batch]),
                ("KS", f16, [batch, capacity, head_size]),
            ],
            [
                ("SEL", i32, [tokens, topk]),
                ("CNT", i32, [tokens]),
                ("KS_OUT", f16, [batch, capacity, head_size]),
                ("", f16, None),
                ("LEN", i32, [batch, 2]),
            ],
            {"index_topk": topk, "state_capacity": capacity},
        )
        feeds = {"Q": query, "K": key, "W": head_weights, "CU": cu, "PAST": past, "KS": key_state}
        selected, counts, key_state_out, lengths = sess.run(None, feeds)

        # Reference: append keys below capacity, then select per query over min(pos + 1, capacity) visible keys.
        expected_state = key_state.copy()
        positions, requests = [], []
        for b in range(batch):
            for i in range(cu[b + 1] - cu[b]):
                pos = past[b] + i
                positions.append(pos)
                requests.append(b)
                if pos < capacity:
                    expected_state[b, pos] = key[cu[b] + i]
        np.testing.assert_array_equal(key_state_out, expected_state)
        np.testing.assert_array_equal(lengths, np.stack([past + np.diff(cu), np.zeros(batch, np.int32)], axis=1))
        for t, (pos, b) in enumerate(zip(positions, requests, strict=True)):
            visible = min(pos + 1, capacity)
            keys = expected_state[b, :visible, 0].astype(np.float32)
            if visible <= topk:
                expected = list(range(visible))
            else:
                scores = 0.25 * (np.maximum(keys, 0) * 1.0 + np.maximum(keys, 0) * 0.5)
                order = sorted(range(visible), key=lambda j, s=scores: (-s[j], j))
                expected = sorted(order[:topk])
            with self.subTest(token=t):
                self.assertEqual(counts[t], len(expected))
                np.testing.assert_array_equal(selected[t], expected + [-1] * (topk - len(expected)))

    def test_packed_dsa_indexer_tensor_core_pass(self):
        # A pass of at least 16 queries scores on the tensor cores. Integer-valued inputs keep every score exact in any
        # summation order, so the selection must match the reference exactly, ties (earliest position wins) included.
        # The packed batch mixes requests within a CTA, crosses state_capacity and ends with a short scalar pass.
        head_size, capacity, topk, scale = 128, 640, 8, 0.5
        cu = np.array([0, 37, 40, 75], dtype=np.int32)
        past = np.array([620, 2, 0], dtype=np.int32)
        batch, tokens = 3, 75
        rng = np.random.default_rng(7)
        f32, i32 = TensorProto.FLOAT, TensorProto.INT32
        for elem_type in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
            for num_heads in (1, 2, 4, 8):
                key_state = rng.integers(-3, 4, (batch, capacity, head_size)).astype(np.float32)
                key = rng.integers(-3, 4, (tokens, head_size)).astype(np.float32)
                query = rng.integers(-3, 4, (tokens, num_heads * head_size)).astype(np.float32)
                head_weights = rng.choice([0.25, 0.5, 1.0, 2.0], (tokens, num_heads)).astype(np.float32)
                nodes = [helper.make_node("Cast", [n], [n + "_t"], to=elem_type) for n in ("Q", "K", "W", "KS")]
                nodes.append(
                    helper.make_node(
                        "PackedDsaIndexer",
                        ["Q_t", "K_t", "W_t", "CU", "PAST", "KS_t"],
                        ["SEL", "CNT", "KS_OUT_t"],
                        domain="com.microsoft",
                        index_topk=topk,
                        state_capacity=capacity,
                        scale=scale,
                    )
                )
                nodes.append(helper.make_node("Cast", ["KS_OUT_t"], ["KS_OUT"], to=f32))
                graph = helper.make_graph(
                    nodes,
                    "dsa_tc",
                    [
                        helper.make_tensor_value_info("Q", f32, [tokens, num_heads * head_size]),
                        helper.make_tensor_value_info("K", f32, [tokens, head_size]),
                        helper.make_tensor_value_info("W", f32, [tokens, num_heads]),
                        helper.make_tensor_value_info("CU", i32, [batch + 1]),
                        helper.make_tensor_value_info("PAST", i32, [batch]),
                        helper.make_tensor_value_info("KS", f32, [batch, capacity, head_size]),
                    ],
                    [
                        helper.make_tensor_value_info("SEL", i32, [tokens, topk]),
                        helper.make_tensor_value_info("CNT", i32, [tokens]),
                        helper.make_tensor_value_info("KS_OUT", f32, [batch, capacity, head_size]),
                    ],
                )
                model = helper.make_model(
                    graph,
                    opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
                    ir_version=8,
                )
                sess = ort.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider"])
                feeds = {"Q": query, "K": key, "W": head_weights, "CU": cu, "PAST": past, "KS": key_state}
                selected, counts, key_state_out = sess.run(None, feeds)

                expected_state = key_state.copy()
                positions, requests = [], []
                for b in range(batch):
                    for i in range(cu[b + 1] - cu[b]):
                        pos = past[b] + i
                        positions.append(pos)
                        requests.append(b)
                        if pos < capacity:
                            expected_state[b, pos] = key[cu[b] + i]
                with self.subTest(elem_type=elem_type, num_heads=num_heads):
                    np.testing.assert_array_equal(key_state_out, expected_state)
                for t, (pos, b) in enumerate(zip(positions, requests, strict=True)):
                    visible = min(pos + 1, capacity)
                    if visible <= topk:
                        expected = list(range(visible))
                    else:
                        dots = query[t].reshape(num_heads, head_size) @ expected_state[b, :visible].T
                        scores = scale * (head_weights[t][:, None] * np.maximum(dots, 0)).sum(axis=0)
                        expected = sorted(np.lexsort((np.arange(visible), -scores))[:topk].tolist())
                    with self.subTest(elem_type=elem_type, num_heads=num_heads, token=t):
                        self.assertEqual(counts[t], len(expected))
                        np.testing.assert_array_equal(selected[t], expected + [-1] * (topk - len(expected)))


if __name__ == "__main__":
    unittest.main()
