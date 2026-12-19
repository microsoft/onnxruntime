# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os
import tempfile
import unittest

import numpy as np
from onnx import (
    AttributeProto,
    TensorProto,
    helper,
    load_model,
    load_model_from_string,
    numpy_helper,
    save_model,
)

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
        save_model(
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
        variant = load_model_from_string(
            variant_tool.make_kv_cache_format_variant(self._read_model(), kv_format="k8v4")
        )
        node = next(n for n in variant.graph.node if n.op_type == "PagedAttention")
        attrs = {a.name: a.s.decode() for a in node.attribute if a.type == AttributeProto.STRING}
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
        loaded = load_model(output)
        weight = next(t for t in loaded.graph.initializer if t.name == "weight")
        np.testing.assert_array_equal(numpy_helper.to_array(weight), np.arange(1024, dtype=np.float32))

    def test_layer_format_overrides_global_pair(self):
        variant = load_model_from_string(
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

    def test_cli_never_overwrites_an_existing_file(self):
        existing = os.path.join(self._dir.name, "model_k8v4.onnx")
        with open(existing, "wb") as f:
            f.write(b"existing")
        for output in (self.data_path, existing, self.model_path):
            with self.subTest(output=os.path.basename(output)), self.assertRaises(SystemExit):
                variant_tool.main(["--input", self.model_path, "--output", output, "--kv-format", "k8v4"])
        with open(self.data_path, "rb") as f:
            self.assertEqual(f.read(), self.data)
        with open(existing, "rb") as f:
            self.assertEqual(f.read(), b"existing")

    def test_cli_writes_beside_a_symlinked_model(self):
        # A Hugging Face snapshot links model.onnx to a blob; its external data resolves next to the link.
        blobs = os.path.join(self._dir.name, "blobs")
        snapshot = os.path.join(self._dir.name, "snapshot")
        os.makedirs(blobs)
        os.makedirs(snapshot)
        blob = os.path.join(blobs, "model_blob")
        os.replace(self.model_path, blob)
        link = os.path.join(snapshot, "model.onnx")
        try:
            os.symlink(blob, link)
        except (OSError, NotImplementedError) as e:
            self.skipTest(f"cannot create a symlink: {e}")
        os.replace(self.data_path, os.path.join(snapshot, "model.onnx.data"))

        output = os.path.join(snapshot, "model_k8v4.onnx")
        self.assertEqual(variant_tool.main(["--input", link, "--output", output, "--kv-format", "k8v4"]), 0)
        weight = next(t for t in load_model(output).graph.initializer if t.name == "weight")
        np.testing.assert_array_equal(numpy_helper.to_array(weight), np.arange(1024, dtype=np.float32))
        with self.assertRaises(SystemExit):
            variant_tool.main(
                ["--input", link, "--output", os.path.join(blobs, "model_k8v4.onnx"), "--kv-format", "k8v4"]
            )

    def test_resolution_reads_external_data_next_to_the_model(self):
        # Resolving the graph propagates shape values through Gather, which reads its constant index; that index is
        # stored externally here, so it must be found next to the source model, not in the working directory.
        model = _paged_attention_model()
        model.graph.node.extend(
            [
                helper.make_node("Shape", ["weight"], ["weight_shape"]),
                helper.make_node("Gather", ["weight_shape", "index"], ["weight_rows"], axis=0),
                helper.make_node("Reshape", ["weight", "weight_rows"], ["weight_flat"]),
            ]
        )
        model.graph.initializer.append(numpy_helper.from_array(np.array([0], dtype=np.int64), "index"))
        model.graph.output.append(helper.make_tensor_value_info("weight_flat", TensorProto.FLOAT, None))
        save_model(
            model,
            self.model_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="model.onnx.data",
            size_threshold=0,
        )
        output = os.path.join(self._dir.name, "model_k8v4.onnx")
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as elsewhere:
            os.chdir(elsewhere)
            try:
                self.assertIsNotNone(
                    variant_tool.make_kv_cache_format_variant(
                        self._read_model(), kv_format="k8v4", model_path=self.model_path
                    )
                )
                self.assertEqual(
                    variant_tool.main(["--input", self.model_path, "--output", output, "--kv-format", "k8v4"]), 0
                )
            finally:
                os.chdir(cwd)

    def test_cli_requires_a_format(self):
        with self.assertRaises(SystemExit):
            variant_tool.main(["--input", self.model_path, "--output", os.path.join(self._dir.name, "variant.onnx")])


if __name__ == "__main__":
    unittest.main()
