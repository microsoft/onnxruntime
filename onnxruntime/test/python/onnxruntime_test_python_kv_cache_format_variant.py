# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from onnxruntime.capi import _pybind_state as C
from onnxruntime.tools import kv_cache_format_variant as variant_tool

_HEAD_DIM = 128


def _paged_attention_model():
    """One PagedAttention layer with BF16 caches, plus a weight that is saved as external data."""
    cache_shape = ["num_blocks", 16, 2, _HEAD_DIM]
    inputs = [
        helper.make_tensor_value_info("q", TensorProto.BFLOAT16, ["num_tokens", 8 * _HEAD_DIM]),
        helper.make_tensor_value_info("k", TensorProto.BFLOAT16, ["num_tokens", 2 * _HEAD_DIM]),
        helper.make_tensor_value_info("v", TensorProto.BFLOAT16, ["num_tokens", 2 * _HEAD_DIM]),
        helper.make_tensor_value_info("past_key_values.0.key", TensorProto.BFLOAT16, cache_shape),
        helper.make_tensor_value_info("past_key_values.0.value", TensorProto.BFLOAT16, cache_shape),
        helper.make_tensor_value_info("cumulative_seqlens_q", TensorProto.INT32, ["batch_plus_1"]),
        helper.make_tensor_value_info("past_seqlens", TensorProto.INT32, ["batch"]),
        helper.make_tensor_value_info("block_table", TensorProto.INT32, ["batch", "max_blocks"]),
    ]
    outputs = [
        helper.make_tensor_value_info("out", TensorProto.BFLOAT16, ["num_tokens", 8 * _HEAD_DIM]),
        helper.make_tensor_value_info("present.0.key", TensorProto.BFLOAT16, cache_shape),
        helper.make_tensor_value_info("present.0.value", TensorProto.BFLOAT16, cache_shape),
        helper.make_tensor_value_info("weight_out", TensorProto.FLOAT, [1024]),
    ]
    nodes = [
        helper.make_node(
            "PagedAttention",
            [i.name for i in inputs],
            ["out", "present.0.key", "present.0.value"],
            domain="com.microsoft",
            num_heads=8,
            kv_num_heads=2,
        ),
        helper.make_node("Identity", ["weight"], ["weight_out"]),
    ]
    weight = numpy_helper.from_array(np.arange(1024, dtype=np.float32), "weight")
    graph = helper.make_graph(nodes, "kv_variant", inputs, outputs, [weight])
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 19), helper.make_opsetid("com.microsoft", 1)]
    )


class TestKvCacheFormatVariant(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.model_path = os.path.join(self._dir.name, "model.onnx")
        self.data_path = os.path.join(self._dir.name, "model.onnx.data")
        onnx.save_model(
            _paged_attention_model(),
            self.model_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="model.onnx.data",
            size_threshold=0,
        )
        with open(self.data_path, "rb") as f:
            self.data = f.read()

    def tearDown(self):
        self._dir.cleanup()

    def _read_model(self):
        with open(self.model_path, "rb") as f:
            return f.read()

    def test_variant_rewrites_only_the_graph(self):
        variant = onnx.load_model_from_string(
            variant_tool.make_kv_cache_format_variant(self._read_model(), kv_format="k8v4")
        )
        node = next(n for n in variant.graph.node if n.op_type == "PagedAttention")
        attrs = {a.name: a.s.decode() for a in node.attribute if a.type == onnx.AttributeProto.STRING}
        self.assertIn("k_cache_format", attrs)
        self.assertIn("v_cache_format", attrs)
        self.assertNotEqual(attrs["k_cache_format"], attrs["v_cache_format"])
        types = {i.name: i.type.tensor_type.elem_type for i in variant.graph.input}
        self.assertEqual(types["past_key_values.0.key"], TensorProto.FLOAT8E4M3FN)
        self.assertEqual(types["past_key_values.0.value"], TensorProto.UINT8)
        self.assertIn("past_key_values.0.key_side", types)
        self.assertIn("past_key_values.0.value_side", types)
        self.assertIn("present.0.key_side", {o.name for o in variant.graph.output})

        weight = next(t for t in variant.graph.initializer if t.name == "weight")
        self.assertEqual(weight.data_location, TensorProto.EXTERNAL)
        self.assertFalse(weight.HasField("raw_data"))
        self.assertEqual({e.key: e.value for e in weight.external_data}["location"], "model.onnx.data")

    def test_cli_writes_variant_that_reads_the_source_weights(self):
        output = os.path.join(self._dir.name, "model_k8v4.onnx")
        self.assertEqual(variant_tool.main(["--input", self.model_path, "--output", output, "--kv-format", "k8v4"]), 0)
        with open(self.data_path, "rb") as f:
            self.assertEqual(f.read(), self.data)
        loaded = onnx.load_model(output)
        weight = next(t for t in loaded.graph.initializer if t.name == "weight")
        np.testing.assert_array_equal(numpy_helper.to_array(weight), np.arange(1024, dtype=np.float32))

    def test_layer_format_overrides_global_pair(self):
        variant = onnx.load_model_from_string(
            variant_tool.make_kv_cache_format_variant(
                self._read_model(), kv_format="k8v4", layer_formats={"past_key_values.0.key": "nvfp4_g16"}
            )
        )
        types = {i.name: i.type.tensor_type.elem_type for i in variant.graph.input}
        self.assertEqual(types["past_key_values.0.key"], TensorProto.UINT8)

    def test_unchanged_model_returns_none(self):
        self.assertIsNone(variant_tool.make_kv_cache_format_variant(self._read_model(), kv_format="auto"))

    def test_invalid_options_raise(self):
        with self.assertRaisesRegex(C.Fail, "not_a_format"):
            variant_tool.make_kv_cache_format_variant(self._read_model(), kv_format="not_a_format")
        with self.assertRaises(ValueError):
            variant_tool.make_kv_cache_format_variant(self._read_model())

    def test_cli_rejects_output_outside_the_model_directory(self):
        with tempfile.TemporaryDirectory() as other, self.assertRaises(SystemExit):
            variant_tool.main(
                ["--input", self.model_path, "--output", os.path.join(other, "model.onnx"), "--kv-format", "k8v4"]
            )

    def test_cli_requires_a_format(self):
        with self.assertRaises(SystemExit):
            variant_tool.main(["--input", self.model_path, "--output", os.path.join(self._dir.name, "variant.onnx")])


if __name__ == "__main__":
    unittest.main()
