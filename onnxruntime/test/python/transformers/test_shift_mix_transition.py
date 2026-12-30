# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# -------------------------------------------------------------------------
"""ShiftMixTransition on CUDA against a NumPy implementation of its schema."""

import unittest

import numpy as np
from onnx import TensorProto, helper
from test_gated_delta_net_mixer import _cuda_value, _cuda_value_to_numpy, _has_cuda, _round

import onnxruntime

_EPSILON = 1e-6


def _shift(x, block):
    shifted = np.zeros_like(x)
    shifted[1:] = x[:-1]
    shifted[::block] = 0
    return shifted


def _reference(feeds, elem_type, block):
    def rounded(x):
        return _round(x.astype(np.float32), elem_type)

    def mix(x, c0, c1):
        return rounded(rounded(x * c0) + rounded(_shift(x, block) * c1))

    residual = feeds["residual"]
    rows, hidden = residual.shape
    if "block_output" in feeds:
        y = mix(feeds["block_output"], feeds["finish_mix"][:, 0], feeds["finish_mix"][:, 1])
        residual = rounded(residual + y)
    r64 = residual.astype(np.float64)
    normed = rounded(r64 / np.sqrt(np.mean(r64 * r64, axis=-1, keepdims=True) + _EPSILON) * feeds["norm_weight"])
    if "mix_weight" not in feeds:
        return normed, residual, None
    groups = feeds["mix_weight"].shape[1] // 4
    projection = rounded(normed.astype(np.float64) @ feeds["mix_weight"].astype(np.float64))
    c = rounded(projection.reshape(rows, 4, groups, 1) + feeds["base_mix"].reshape(1, 4, groups, hidden // groups))
    c = c.reshape(rows, 4, hidden)
    return mix(normed, c[:, 0], c[:, 1]), residual, c[:, 2:]


@unittest.skipUnless(_has_cuda(), "CUDA execution provider is not available")
class TestShiftMixTransition(unittest.TestCase):
    def _run(self, feeds, elem_type, block, constant_weights, rows_per_block=None):
        names = ["block_output", "finish_mix", "residual", "norm_weight", "mix_weight", "base_mix"]
        while names[-1] not in feeds:
            names.pop()
        outputs = ["output", "residual_out"] + (["finish_mix_out"] if "mix_weight" in feeds else [])
        nodes, inputs, initializers, run_feeds = [], [], [], {}
        for name in names:
            if name not in feeds:
                continue
            value = feeds[name]
            if constant_weights and name in ("norm_weight", "mix_weight", "base_mix"):
                # Exact: the values are already rounded to the element type.
                if elem_type == TensorProto.BFLOAT16:
                    raw = (value.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
                else:
                    raw = value.astype(np.float16).tobytes()
                initializers.append(helper.make_tensor(name, elem_type, value.shape, raw, raw=True))
            else:
                inputs.append(helper.make_tensor_value_info(name + "_f32", TensorProto.FLOAT, value.shape))
                nodes.append(helper.make_node("Cast", [name + "_f32"], [name], to=elem_type))
                run_feeds[name + "_f32"] = value
        op_inputs = [name if name in feeds else "" for name in names]
        if rows_per_block is not None:
            op_inputs += [""] * (6 - len(op_inputs)) + ["rows_per_block"]
            inputs.append(helper.make_tensor_value_info("rows_per_block", TensorProto.INT64, [1]))
            run_feeds["rows_per_block"] = np.array([rows_per_block], dtype=np.int64)
        nodes.append(
            helper.make_node(
                "ShiftMixTransition",
                op_inputs,
                outputs,
                domain="com.microsoft",
                block_length=block,
                epsilon=_EPSILON,
            )
        )
        nodes += [helper.make_node("Cast", [name], [name + "_f32"], to=TensorProto.FLOAT) for name in outputs]
        graph_outputs = [helper.make_tensor_value_info(name + "_f32", TensorProto.FLOAT, None) for name in outputs]
        graph = helper.make_graph(nodes, "shift_mix_transition", inputs, graph_outputs, initializers)
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        model.ir_version = 10
        session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider"])
        return session.run(None, run_feeds)

    def test_matches_reference(self):
        rng = np.random.default_rng(0)
        for elem_type in (TensorProto.BFLOAT16, TensorProto.FLOAT16):
            for hidden, groups, rows, block, first, last, constant in (
                (2048, 32, 8, 8, True, False, True),
                (2048, 32, 8, 8, False, False, True),
                (2048, 32, 16, 8, False, False, True),  # two blocks: the shift restarts
                (2048, 32, 16, 16, False, True, True),
                (2048, 32, 8, 8, False, False, False),
                (6656, 416, 16, 16, False, False, True),  # more vectors than the kernels for up to 4096 channels hold
            ):
                with self.subTest(
                    elem_type=elem_type,
                    hidden=hidden,
                    rows=rows,
                    block=block,
                    first=first,
                    last=last,
                    constant=constant,
                ):

                    def value(*shape, scale=1.0, elem_type=elem_type):
                        return _round((rng.standard_normal(shape) * scale).astype(np.float32), elem_type)

                    feeds = {"residual": value(rows, hidden), "norm_weight": value(hidden)}
                    if not first:
                        feeds["block_output"] = value(rows, hidden)
                        feeds["finish_mix"] = value(rows, 2, hidden)
                    if not last:
                        feeds["mix_weight"] = value(hidden, 4 * groups, scale=0.02)
                        feeds["base_mix"] = value(1, 1, 4, groups, hidden // groups)
                    got = self._run(feeds, elem_type, block, constant)
                    want = _reference(feeds, elem_type, block)
                    np.testing.assert_array_equal(got[1], want[1], err_msg="residual_out")
                    # The products are rounded before they are added, so where they cancel a different rounding of the
                    # projection shows as one unit in the last place of the products.
                    ulp = 2.0**-7 if elem_type == TensorProto.BFLOAT16 else 2.0**-10
                    for index, name in enumerate(("output", "residual_out", "finish_mix_out")[: len(got)]):
                        atol = ulp * np.abs(want[index]).max()
                        np.testing.assert_allclose(got[index], want[index], rtol=0, atol=atol, err_msg=name)

    def test_narrow_groups_and_many_rows(self):
        # A constant mix_weight is transposed at session creation, and one thread block handles up to 16 rows of a group. More than
        # 32 rows and a mix_weight that is not constant take the separate kernels; all have to agree.
        rng = np.random.default_rng(3)
        elem_type = TensorProto.BFLOAT16
        for rows, block, hidden, groups in (
            (16, 16, 2048, 128),
            (32, 16, 2048, 128),
            (16, 4, 1536, 96),
            (20, 4, 2048, 128),
            (24, 24, 512, 64),
            (48, 6, 512, 64),
        ):
            with self.subTest(rows=rows, block=block, hidden=hidden, groups=groups):

                def value(*shape, scale=1.0):
                    return _round((rng.standard_normal(shape) * scale).astype(np.float32), elem_type)

                feeds = {
                    "residual": value(rows, hidden),
                    "norm_weight": value(hidden),
                    "block_output": value(rows, hidden),
                    "finish_mix": value(rows, 2, hidden),
                    "mix_weight": value(hidden, 4 * groups, scale=0.02),
                    "base_mix": value(1, 1, 4, groups, hidden // groups),
                }
                want = _reference(feeds, elem_type, block)
                for constant in (True, False):
                    got = self._run(feeds, elem_type, block, constant)
                    np.testing.assert_array_equal(got[1], want[1], err_msg="residual_out")
                    for index, name in ((0, "output"), (2, "finish_mix_out")):
                        atol = 2.0**-7 * np.abs(want[index]).max()
                        np.testing.assert_allclose(got[index], want[index], rtol=0, atol=atol, err_msg=name)

    def test_rows_per_block_overrides_the_attribute(self):
        rng = np.random.default_rng(2)
        hidden, groups, elem_type = 512, 8, TensorProto.BFLOAT16

        def value(*shape, scale=1.0):
            return _round((rng.standard_normal(shape) * scale).astype(np.float32), elem_type)

        shared = {"norm_weight": value(hidden)}
        middle = {
            "mix_weight": value(hidden, 4 * groups, scale=0.02),
            "base_mix": value(1, 1, 4, groups, hidden // groups),
        }
        for weights in (shared | middle, shared):  # the last transition of a graph has no mix
            feeds = {"residual": value(8, hidden), "block_output": value(8, hidden), "finish_mix": value(8, 2, hidden)}
            feeds |= weights
            got = self._run(feeds, elem_type, 16, constant_weights=True, rows_per_block=4)
            want = self._run(feeds, elem_type, 4, constant_weights=True)
            for x, y in zip(got, want, strict=True):
                np.testing.assert_array_equal(x, y)

    def test_large_norm_weights(self):
        # The normalized row times these weights fits in bfloat16; the row times the weights would overflow float32.
        feeds = {
            "residual": np.full((8, 64), 1024, dtype=np.float32),
            "norm_weight": np.full(64, 2.0**120, dtype=np.float32),
        }
        got = self._run(feeds, TensorProto.BFLOAT16, 8, constant_weights=True)
        np.testing.assert_allclose(got[0], _reference(feeds, TensorProto.BFLOAT16, 8)[0], rtol=2.0**-7)

    def test_tensors_at_an_element_offset(self):
        # The kernels read and write 16 bytes at a time, which needs aligned tensors. Others must give the same bits. This
        # does not include mix_weight: cuBLAS selects its kernel by the alignment of the weights.
        rng = np.random.default_rng(1)
        rows, hidden, groups = 8, 512, 8
        names = ("block_output", "finish_mix", "residual", "norm_weight", "mix_weight", "base_mix")
        shapes = ((rows, hidden), (rows, 2, hidden), (rows, hidden), (hidden,), (hidden, 4 * groups), (4, hidden))
        feeds = {
            name: (rng.standard_normal(shape) * (0.02 if name == "mix_weight" else 1)).astype(np.float16)
            for name, shape in zip(names, shapes, strict=True)
        }
        outputs = {"output": (rows, hidden), "residual_out": (rows, hidden), "finish_mix_out": (rows, 2, hidden)}
        node = helper.make_node(
            "ShiftMixTransition", names, list(outputs), domain="com.microsoft", block_length=rows, epsilon=_EPSILON
        )
        graph = helper.make_graph(
            [node],
            "shift_mix_transition_at_an_offset",
            [helper.make_tensor_value_info(name, TensorProto.FLOAT16, value.shape) for name, value in feeds.items()],
            [helper.make_tensor_value_info(name, TensorProto.FLOAT16, shape) for name, shape in outputs.items()],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
        )
        model.ir_version = 10
        session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CUDAExecutionProvider"])

        def run(offset):
            binding = session.io_binding()
            buffers = {}
            for name, value in feeds.items():
                start = 0 if name == "mix_weight" else offset
                buffers[name] = _cuda_value(np.concatenate([np.zeros(start, np.float16), value.ravel()]))
                binding.bind_input(name, "cuda", 0, np.float16, value.shape, buffers[name].data_ptr() + 2 * start)
            for name, shape in outputs.items():
                buffers[name] = _cuda_value(np.zeros(offset + int(np.prod(shape)), np.float16))
                binding.bind_output(name, "cuda", 0, np.float16, shape, buffers[name].data_ptr() + 2 * offset)
            session.run_with_iobinding(binding)
            return [
                _cuda_value_to_numpy(buffers[name], np.zeros(offset + int(np.prod(shape)), np.float16))[offset:]
                for name, shape in outputs.items()
            ]

        for name, got, want in zip(outputs, run(1), run(0), strict=True):
            self.assertGreater(np.abs(want).max(), 0)
            np.testing.assert_array_equal(got, want, err_msg=name)


if __name__ == "__main__":
    unittest.main()
