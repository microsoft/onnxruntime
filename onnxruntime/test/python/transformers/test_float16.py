#!/usr/bin/env python
# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------

"""Tests for float16 conversion (convert_float_to_float16)."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from parameterized import parameterized
from parity_utilities import find_transformers_source

import onnxruntime

if find_transformers_source():
    from float16 import convert_float_to_float16
    from onnx_model import OnnxModel
else:
    from onnxruntime.transformers.float16 import convert_float_to_float16
    from onnxruntime.transformers.onnx_model import OnnxModel


def _make_resize_model_opset11(num_resize_nodes=2, use_empty_names=True, share_scales=False):
    """Create a minimal ONNX model with multiple Resize nodes (opset 11+).

    Resize opset 11+: inputs are [X, roi, scales, sizes].
    Scales (index 2) must stay float32 per ALWAYS_FLOAT_INPUTS; roi (index 1) allows fp16.
    """
    graph_input = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 4, 4])
    graph_output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 8, 8])

    nodes = []
    prev_output = "input"
    for idx in range(num_resize_nodes):
        roi_name = f"roi_{idx}"
        scales_name = "scales" if share_scales else f"scales_{idx}"
        output_name = f"resize_out_{idx}" if idx < num_resize_nodes - 1 else "output"

        node = helper.make_node(
            "Resize",
            inputs=[prev_output, roi_name, scales_name],
            outputs=[output_name],
            name="" if use_empty_names else f"Resize_{idx}",
            mode="nearest",
        )
        nodes.append(node)
        prev_output = output_name

    initializers = []
    for idx in range(num_resize_nodes):
        roi = numpy_helper.from_array(np.array([], dtype=np.float32), name=f"roi_{idx}")
        initializers.append(roi)
        if not share_scales or idx == 0:
            scales = numpy_helper.from_array(
                np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), name="scales" if share_scales else f"scales_{idx}"
            )
            initializers.append(scales)

    value_info = [helper.make_tensor_value_info("scales", TensorProto.FLOAT, [4])] if share_scales else None
    graph = helper.make_graph(
        nodes, "resize_test", [graph_input], [graph_output], initializer=initializers, value_info=value_info
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    model = onnx.shape_inference.infer_shapes(model)
    return model


def _make_resize_model_opset10(num_resize_nodes=1, use_empty_names=True):
    """Create a minimal ONNX model with Resize nodes using opset 10.

    Resize opset 10: inputs are [X, scales].
    Scales (index 1) must stay float32.
    """
    graph_input = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 4, 4])
    graph_output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 8, 8])

    nodes = []
    prev_output = "input"
    initializers = []
    for idx in range(num_resize_nodes):
        scales_name = f"scales_{idx}"
        output_name = f"resize_out_{idx}" if idx < num_resize_nodes - 1 else "output"

        node = helper.make_node(
            "Resize",
            inputs=[prev_output, scales_name],
            outputs=[output_name],
            name="" if use_empty_names else f"Resize_{idx}",
            mode="nearest",
        )
        nodes.append(node)
        prev_output = output_name

        scales = numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), name=scales_name)
        initializers.append(scales)

    graph = helper.make_graph(nodes, "resize_opset10_test", [graph_input], [graph_output], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 10)])
    model = onnx.shape_inference.infer_shapes(model)
    return model


def _make_blocked_node_model(num_nodes=2, use_empty_names=True):
    """Create a model with multiple blocked op nodes (using Upsample, which is in DEFAULT_OP_BLOCK_LIST).

    Tests that Cast nodes for blocked ops also get unique names.
    """
    graph_input = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 4, 4])
    graph_output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 16, 16])

    nodes = []
    prev_output = "input"
    for idx in range(num_nodes):
        scales_name = f"scales_{idx}"
        output_name = f"upsample_out_{idx}" if idx < num_nodes - 1 else "output"

        node = helper.make_node(
            "Upsample",
            inputs=[prev_output, scales_name],
            outputs=[output_name],
            name="" if use_empty_names else f"Upsample_{idx}",
            mode="nearest",
        )
        nodes.append(node)
        prev_output = output_name

    initializers = []
    for idx in range(num_nodes):
        scales = numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), name=f"scales_{idx}")
        initializers.append(scales)

    graph = helper.make_graph(nodes, "blocked_node_test", [graph_input], [graph_output], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)])
    model = onnx.shape_inference.infer_shapes(model)
    return model


def _make_mixed_float_bfloat16_model():
    """Create a model where one value feeds both a FLOAT and a BFLOAT16 cast."""
    data_input = helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 1, 2, 2])
    shared_input = helper.make_tensor_value_info("shared", TensorProto.FLOAT, [4])
    resize_output = helper.make_tensor_value_info("resize_output", TensorProto.FLOAT, [1, 1, 4, 4])
    upsample_output = helper.make_tensor_value_info("upsample_output", TensorProto.FLOAT, [1, 1, 4, 4])
    nodes = [
        helper.make_node("Resize", ["data", "roi", "shared"], ["resize_output"], mode="nearest"),
        helper.make_node("Upsample", ["data", "shared"], ["upsample_output"], mode="nearest"),
    ]
    roi = numpy_helper.from_array(np.array([], dtype=np.float32), name="roi")
    graph = helper.make_graph(
        nodes,
        "mixed_float_bfloat16_test",
        [data_input, shared_input],
        [resize_output, upsample_output],
        initializer=[roi],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])


def _make_constant_of_shape_model():
    """Create a model with a ConstantOfShape node that omits its optional value attribute."""
    graph_input = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])
    graph_output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4])
    nodes = [
        helper.make_node("Shape", ["input"], ["shape"]),
        helper.make_node("ConstantOfShape", ["shape"], ["constant"]),
        helper.make_node("Add", ["input", "constant"], ["output"]),
    ]
    graph = helper.make_graph(nodes, "constant_of_shape_test", [graph_input], [graph_output])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8)


def _make_control_flow_model(nodes, initializers=(), cond_input=False, scales_input=False):
    """Create a model with float input "x" [2, 6], optional inputs "cond" and "scales" [2], and float output "y"."""
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 6])]
    if cond_input:
        inputs.append(helper.make_tensor_value_info("cond", TensorProto.BOOL, []))
    if scales_input:
        inputs.append(helper.make_tensor_value_info("scales", TensorProto.FLOAT, [2]))
    graph = helper.make_graph(
        nodes,
        "control_flow_test",
        inputs,
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, None])],
        initializers,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def _make_loop_body(nodes, initializers=()):
    """Create a Loop body with carried float "carry" [2, 1] that returns "carry_out"."""
    return helper.make_graph(
        [*nodes, helper.make_node("Identity", ["cond_in"], ["cond_out"])],
        "loop_body",
        [
            helper.make_tensor_value_info("iteration", TensorProto.INT64, []),
            helper.make_tensor_value_info("cond_in", TensorProto.BOOL, []),
            helper.make_tensor_value_info("carry", TensorProto.FLOAT, [2, 1]),
        ],
        [
            helper.make_tensor_value_info("cond_out", TensorProto.BOOL, []),
            helper.make_tensor_value_info("carry_out", TensorProto.FLOAT, [2, 1]),
        ],
        initializers,
    )


def _make_loop_node(body):
    initializers = [
        numpy_helper.from_array(np.array(3, dtype=np.int64), "trip_count"),
        numpy_helper.from_array(np.array(True), "loop_cond"),
        numpy_helper.from_array(np.zeros((2, 1), dtype=np.float32), "carry_init"),
    ]
    return helper.make_node("Loop", ["trip_count", "loop_cond", "carry_init"], ["y"], body=body), initializers


def _make_branch(name, nodes, output):
    return helper.make_graph(nodes, name, [], [helper.make_tensor_value_info(output, TensorProto.FLOAT, [2, None])])


def _run_model(model, feeds):
    session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(None, feeds)[0]


def _value_info_names_not_defined_in_own_graph(graph):
    defined = {value.name for value in [*graph.input, *graph.initializer]}
    defined.update(output for node in graph.node for output in node.output)
    names = [value_info.name for value_info in graph.value_info if value_info.name not in defined]
    for node in graph.node:
        for attribute in node.attribute:
            for subgraph in [attribute.g] if attribute.HasField("g") else attribute.graphs:
                names += _value_info_names_not_defined_in_own_graph(subgraph)
    return names


def _sort_main_graph_casts(model):
    """Conversion appends main graph Casts after their readers; move each one after the producer of its input."""
    checked = copy.deepcopy(model)
    graph_values = {value.name for value in [*checked.graph.input, *checked.graph.initializer]}
    nodes = [node for node in checked.graph.node if node.op_type != "Cast"]
    pending = [node for node in checked.graph.node if node.op_type == "Cast"]
    while pending:
        for cast in pending:
            producer = next((i for i, node in enumerate(nodes) if cast.input[0] in node.output), None)
            if producer is not None or cast.input[0] in graph_values:
                nodes.insert(0 if producer is None else producer + 1, cast)
                pending.remove(cast)
                break
        else:
            raise AssertionError(f"Cast inputs are never produced: {[cast.input[0] for cast in pending]}")
    nodes = copy.deepcopy(nodes)
    checked.graph.ClearField("node")
    checked.graph.node.extend(nodes)
    return checked


class TestFloat16Conversion(unittest.TestCase):
    """Tests for convert_float_to_float16 correctness."""

    def _get_all_node_names(self, model):
        """Return all node names in the model graph."""
        return [n.name for n in model.graph.node]

    def _get_all_output_names(self, model):
        """Return all output tensor names from all nodes."""
        names = []
        for n in model.graph.node:
            names.extend(n.output)
        return names

    def _get_initializer(self, model, name):
        """Find an initializer by name."""
        for init in model.graph.initializer:
            if init.name == name:
                return init
        return None

    def test_resize_opset11_cast_naming_unique(self):
        """Multiple unnamed Resize nodes should produce uniquely named Cast nodes."""
        model = _make_resize_model_opset11(num_resize_nodes=3, use_empty_names=True)
        converted = convert_float_to_float16(model, keep_io_types=True)

        node_names = self._get_all_node_names(converted)
        # Filter to only non-empty names (original nodes may have empty names)
        cast_names = [n for n in node_names if n and "cast" in n.lower()]
        self.assertEqual(len(cast_names), len(set(cast_names)), f"Duplicate Cast node names found: {cast_names}")

        output_names = self._get_all_output_names(converted)
        cast_outputs = [n for n in output_names if "cast" in n.lower()]
        self.assertEqual(
            len(cast_outputs), len(set(cast_outputs)), f"Duplicate Cast output names found: {cast_outputs}"
        )

    def test_resize_opset11_shared_scales_reuses_cast(self):
        """A shared Resize scales input should use one Cast node for all consumers."""
        model = _make_resize_model_opset11(num_resize_nodes=2, use_empty_names=False, share_scales=True)
        converted = convert_float_to_float16(model, keep_io_types=True)

        scales_casts = [n for n in converted.graph.node if n.op_type == "Cast" and n.input[0] == "scales"]
        self.assertEqual(len(scales_casts), 1)

        resize_nodes = [n for n in converted.graph.node if n.op_type == "Resize"]
        self.assertEqual([n.input[2] for n in resize_nodes], [scales_casts[0].output[0]] * len(resize_nodes))

    def test_resize_opset11_scales_initializer_stays_fp32(self):
        """Resize scales initializer (input index 2) should stay float32 after conversion.

        When scales is an initializer and ALWAYS_FLOAT_INPUTS protects index 2,
        the initializer should not be converted to float16.
        Roi (index 1) is NOT protected for opset 11+ and may be converted to fp16.
        """
        model = _make_resize_model_opset11(num_resize_nodes=1, use_empty_names=False)
        converted = convert_float_to_float16(model, keep_io_types=True)

        # The scales initializer should remain float32 (not converted to fp16)
        scales_init = self._get_initializer(converted, "scales_0")
        self.assertIsNotNone(scales_init, "scales_0 initializer not found")
        self.assertEqual(
            scales_init.data_type,
            TensorProto.FLOAT,
            "Resize scales initializer should stay float32",
        )

        # Roi (index 1) is NOT protected for opset 11+ — the ONNX spec allows fp16 roi.
        # The initializer may be converted to fp16 (it is not in always_float_inputs).
        roi_init = self._get_initializer(converted, "roi_0")
        self.assertIsNotNone(roi_init, "roi_0 initializer not found")
        self.assertIn(
            roi_init.data_type,
            (TensorProto.FLOAT, TensorProto.FLOAT16),
            "Opset 11+ Resize roi is not protected — may be fp32 or fp16",
        )

    def test_resize_opset10_scales_initializer_stays_fp32(self):
        """Resize opset 10 scales initializer (input index 1) should stay float32.

        Before the fix, ALWAYS_FLOAT_INPUTS only protected index 2, so opset 10
        Resize (where scales is at index 1) would incorrectly convert scales to fp16.
        """
        model = _make_resize_model_opset10()
        converted = convert_float_to_float16(model, keep_io_types=True)

        # The scales initializer should remain float32
        scales_init = self._get_initializer(converted, "scales_0")
        self.assertIsNotNone(scales_init, "scales_0 initializer not found")
        self.assertEqual(
            scales_init.data_type,
            TensorProto.FLOAT,
            "Opset 10 Resize scales initializer should stay float32 (index 1 protected)",
        )

    def test_resize_opset10_multiple_unnamed_unique_names(self):
        """Multiple unnamed opset 10 Resize nodes should produce uniquely named Cast nodes."""
        model = _make_resize_model_opset10(num_resize_nodes=3, use_empty_names=True)
        converted = convert_float_to_float16(model, keep_io_types=True)

        node_names = self._get_all_node_names(converted)
        cast_names = [n for n in node_names if n and "cast" in n.lower()]
        self.assertEqual(len(cast_names), len(set(cast_names)), f"Duplicate Cast node names found: {cast_names}")

    def test_blocked_node_cast_naming_unique(self):
        """Multiple unnamed blocked-op nodes should produce uniquely named Cast nodes."""
        model = _make_blocked_node_model(num_nodes=2, use_empty_names=True)
        converted = convert_float_to_float16(model, keep_io_types=True)

        node_names = self._get_all_node_names(converted)
        cast_names = [n for n in node_names if n and "cast" in n.lower()]
        self.assertEqual(len(cast_names), len(set(cast_names)), f"Duplicate Cast node names found: {cast_names}")

        output_names = self._get_all_output_names(converted)
        cast_outputs = [n for n in output_names if "cast" in n.lower()]
        self.assertEqual(
            len(cast_outputs), len(set(cast_outputs)), f"Duplicate Cast output names found: {cast_outputs}"
        )

    def test_mixed_float_bfloat16_cast_naming_unique(self):
        """A shared input for FLOAT and BFLOAT16 consumers should get distinct Cast names."""
        model = _make_mixed_float_bfloat16_model()
        converted = convert_float_to_float16(
            model, keep_io_types=False, use_bfloat16_as_blocked_nodes_dtype=True, disable_shape_infer=True
        )

        shared_casts = [n for n in converted.graph.node if n.op_type == "Cast" and n.input[0] == "shared"]
        cast_types = {next(a.i for a in n.attribute if a.name == "to") for n in shared_casts}
        self.assertEqual(cast_types, {TensorProto.FLOAT, TensorProto.BFLOAT16})
        self.assertEqual(len({n.name for n in shared_casts}), 2)
        self.assertEqual(len({n.output[0] for n in shared_casts}), 2)

    def test_resize_with_op_block_list(self):
        """When Resize is in op_block_list, Cast nodes should have unique names."""
        model = _make_resize_model_opset11(num_resize_nodes=2, use_empty_names=True)
        converted = convert_float_to_float16(model, keep_io_types=True, op_block_list=["Resize"])

        # All Cast node names should be unique
        node_names = self._get_all_node_names(converted)
        cast_names = [n for n in node_names if n and "cast" in n.lower()]
        self.assertEqual(len(cast_names), len(set(cast_names)), f"Duplicate Cast node names found: {cast_names}")

    def test_data_input_converted_to_fp16(self):
        """Resize data input (index 0) should be converted to float16."""
        model = _make_resize_model_opset11(num_resize_nodes=1, use_empty_names=False)
        converted = convert_float_to_float16(model, keep_io_types=False)

        # Graph input should be float16
        graph_input = converted.graph.input[0]
        self.assertEqual(graph_input.type.tensor_type.elem_type, TensorProto.FLOAT16)

    def test_force_fp16_initializers(self):
        """With force_fp16_initializers=True, scales should be converted to fp16."""
        model = _make_resize_model_opset11(num_resize_nodes=1, use_empty_names=False)
        converted = convert_float_to_float16(model, keep_io_types=True, force_fp16_initializers=True)

        # With force_fp16_initializers, even protected initializers get converted
        # but Cast nodes are inserted to feed them back as fp32
        scales_init = self._get_initializer(converted, "scales_0")
        self.assertIsNotNone(scales_init)
        self.assertEqual(
            scales_init.data_type,
            TensorProto.FLOAT16,
            "With force_fp16_initializers, scales should be converted to fp16",
        )

    def test_constant_of_shape_without_value_gets_fp16_value(self):
        """ConstantOfShape without value should get an explicit float16 zero."""
        model = _make_constant_of_shape_model()
        converted = convert_float_to_float16(model, keep_io_types=True)

        constant_of_shape = next(node for node in converted.graph.node if node.op_type == "ConstantOfShape")
        value = next((attribute.t for attribute in constant_of_shape.attribute if attribute.name == "value"), None)
        self.assertIsNotNone(value)
        self.assertEqual(value.data_type, TensorProto.FLOAT16)
        np.testing.assert_array_equal(numpy_helper.to_array(value), np.array([0], dtype=np.float16))


class TestFloat16ControlFlowConversion(unittest.TestCase):
    """Casts for blocked nodes in Loop/If bodies must be placed in the graph that owns the node."""

    def _assert_converted_model_matches(
        self, model, cond=None, scales=None, use_onnx_model=False, disable_shape_infer=False
    ):
        feeds = {"x": np.random.default_rng(0).standard_normal((2, 6)).astype(np.float32)}
        if cond is not None:
            feeds["cond"] = np.array(cond)
        if scales is not None:
            feeds["scales"] = np.array(scales, dtype=np.float32)
        expected = _run_model(model, feeds)
        for keep_io_types in (True, False):
            with self.subTest(keep_io_types=keep_io_types):
                if use_onnx_model:
                    onnx_model = OnnxModel(copy.deepcopy(model))
                    onnx_model.convert_float_to_float16(keep_io_types=keep_io_types)
                    converted = onnx_model.model
                else:
                    converted = convert_float_to_float16(
                        copy.deepcopy(model), keep_io_types=keep_io_types, disable_shape_infer=disable_shape_infer
                    )
                    onnx.checker.check_model(_sort_main_graph_casts(converted))
                    self.assertEqual(
                        _value_info_names_not_defined_in_own_graph(converted.graph),
                        _value_info_names_not_defined_in_own_graph(model.graph),
                    )
                converted_feeds = dict(feeds)
                if not keep_io_types:
                    for name in ("x", "scales"):
                        if name in feeds:
                            converted_feeds[name] = feeds[name].astype(np.float16)
                actual = _run_model(converted, converted_feeds)
                self.assertEqual(actual.shape, expected.shape)
                np.testing.assert_allclose(actual.astype(np.float32), expected, rtol=1e-2, atol=1e-2)

    def test_convert_float_to_float16_casts_inside_loop_body_when_body_has_topk(self):
        body = _make_loop_body(
            [
                helper.make_node("Add", ["x", "carry"], ["scores"]),
                helper.make_node("TopK", ["scores", "k"], ["top_values", "top_indices"], axis=-1),
                helper.make_node("ReduceSum", ["top_values"], ["top_sum"], keepdims=1),
                helper.make_node("Add", ["carry", "top_sum"], ["carry_out"]),
            ],
            [numpy_helper.from_array(np.array([2], dtype=np.int64), "k")],
        )
        loop, initializers = _make_loop_node(body)
        self._assert_converted_model_matches(_make_control_flow_model([loop], initializers))

    def test_convert_float_to_float16_casts_inside_if_branch_when_branch_output_is_max(self):
        then_branch = _make_branch(
            "then",
            [
                helper.make_node("Add", ["x", "limit"], ["shifted"]),
                helper.make_node("Max", ["shifted", "limit"], ["then_out"]),
            ],
            "then_out",
        )
        then_branch.initializer.append(numpy_helper.from_array(np.full((2, 6), 0.5, dtype=np.float32), "limit"))
        else_branch = _make_branch("else", [helper.make_node("Abs", ["x"], ["else_out"])], "else_out")
        model = _make_control_flow_model(
            [helper.make_node("If", ["cond"], ["y"], then_branch=then_branch, else_branch=else_branch)],
            cond_input=True,
        )
        self._assert_converted_model_matches(model, cond=True)

    def test_convert_float_to_float16_casts_inside_each_graph_when_bodies_are_nested(self):
        then_branch = _make_branch(
            "then",
            [
                helper.make_node("Min", ["x", "clipped"], ["bounded"]),
                helper.make_node("TopK", ["bounded", "k"], ["top_values", "top_indices"], axis=-1),
                helper.make_node("ReduceMax", ["top_values"], ["top_sum"], axes=[1]),
            ],
            "top_sum",
        )
        else_branch = _make_branch("else", [helper.make_node("ReduceMax", ["x"], ["x_max"], axes=[1])], "x_max")
        body = _make_loop_body(
            [
                helper.make_node("Max", ["x", "carry"], ["clipped"]),
                helper.make_node("If", ["cond_in"], ["branch_out"], then_branch=then_branch, else_branch=else_branch),
                helper.make_node("ReduceMean", ["clipped"], ["clipped_mean"], axes=[1]),
                helper.make_node("Add", ["clipped_mean", "branch_out"], ["carry_out"]),
            ],
            [numpy_helper.from_array(np.array([2], dtype=np.int64), "k")],
        )
        loop, initializers = _make_loop_node(body)
        self._assert_converted_model_matches(_make_control_flow_model([loop], initializers))

    def test_convert_float_to_float16_keeps_casts_apart_when_sibling_branches_share_local_name(self):
        then_branch = _make_branch(
            "then",
            [helper.make_node("Abs", ["x"], ["local"]), helper.make_node("Max", ["local", "x"], ["branch_out"])],
            "branch_out",
        )
        else_branch = _make_branch(
            "else",
            [helper.make_node("Neg", ["x"], ["local"]), helper.make_node("Min", ["local", "x"], ["branch_out"])],
            "branch_out",
        )
        model = _make_control_flow_model(
            [helper.make_node("If", ["cond"], ["y"], then_branch=then_branch, else_branch=else_branch)],
            cond_input=True,
        )
        for cond in (True, False):
            with self.subTest(cond=cond):
                self._assert_converted_model_matches(model, cond=cond)

    def test_convert_float_to_float16_skips_cast_when_branch_local_name_is_reused_later_in_main_graph(self):
        axis = numpy_helper.from_array(np.array(1, dtype=np.int64))
        then_branch = _make_branch(
            "then",
            [
                helper.make_node("Constant", [], ["local"], value=axis),
                helper.make_node("CumSum", ["x", "local"], ["out"]),
            ],
            "out",
        )
        else_branch = _make_branch("else", [helper.make_node("Abs", ["x"], ["out"])], "out")
        model = _make_control_flow_model(
            [
                helper.make_node("If", ["cond"], ["branch_out"], then_branch=then_branch, else_branch=else_branch),
                helper.make_node("Neg", ["branch_out"], ["local"]),
                helper.make_node("Max", ["local", "x"], ["y"]),
            ],
            cond_input=True,
        )
        self._assert_converted_model_matches(model, cond=True)

    def test_convert_float_to_float16_keeps_branch_local_value_named_like_main_graph_output(self):
        then_branch = _make_branch(
            "then",
            [helper.make_node("Abs", ["x"], ["y"]), helper.make_node("Max", ["y", "x"], ["out"])],
            "out",
        )
        # ONNX shape inference does not annotate a branch value that shares its name with an outer value.
        then_branch.value_info.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, None]))
        else_branch = _make_branch("else", [helper.make_node("Neg", ["x"], ["out"])], "out")
        model = _make_control_flow_model(
            [
                helper.make_node("If", ["cond"], ["branch_out"], then_branch=then_branch, else_branch=else_branch),
                helper.make_node("Neg", ["branch_out"], ["y"]),
            ],
            cond_input=True,
        )
        for cond in (True, False):
            self._assert_converted_model_matches(model, cond=cond)

    def test_convert_float_to_float16_keeps_branch_output_named_like_main_graph_output(self):
        then_branch = _make_branch("then", [helper.make_node("Max", ["x", "x"], ["y"])], "y")
        else_branch = _make_branch("else", [helper.make_node("Neg", ["x"], ["y"])], "y")
        model = _make_control_flow_model(
            [helper.make_node("If", ["cond"], ["y"], then_branch=then_branch, else_branch=else_branch)],
            cond_input=True,
        )
        for cond in (True, False):
            self._assert_converted_model_matches(model, cond=cond)

    def test_convert_float_to_float16_keeps_main_graph_cast_names_when_branch_reads_same_outer_tensor(self):
        then_branch = _make_branch(
            "then", [helper.make_node("Resize", ["x", "", "scales"], ["out"], mode="nearest")], "out"
        )
        else_branch = _make_branch("else", [helper.make_node("Abs", ["x"], ["out"])], "out")
        model = _make_control_flow_model(
            [
                helper.make_node("Abs", ["scales_init"], ["scales"]),
                helper.make_node("If", ["cond"], ["branch_out"], then_branch=then_branch, else_branch=else_branch),
                helper.make_node("Max", ["scales", "scales"], ["max_scales"]),
                helper.make_node("Resize", ["branch_out", "", "max_scales"], ["y"], mode="nearest"),
            ],
            [numpy_helper.from_array(np.ones(2, dtype=np.float32), "scales_init")],
            cond_input=True,
        )
        self._assert_converted_model_matches(model, cond=True)

    def _make_branch_resize_model(self, scales_nodes, initializers=(), resize_node_name=""):
        """Main graph nodes produce "s"; the then branch resizes "x" with it."""
        then_branch = _make_branch(
            "then",
            [helper.make_node("Resize", ["x", "", "s"], ["out"], mode="nearest", name=resize_node_name)],
            "out",
        )
        else_branch = _make_branch("else", [helper.make_node("Abs", ["x"], ["out"])], "out")
        return _make_control_flow_model(
            [*scales_nodes, helper.make_node("If", ["cond"], ["y"], then_branch=then_branch, else_branch=else_branch)],
            initializers,
            cond_input=True,
            scales_input=True,
        )

    def test_convert_float_to_float16_casts_in_main_graph_when_branch_resize_reads_main_graph_scales(self):
        divisor = numpy_helper.from_array(np.array([1, 3], dtype=np.float32), "divisor")
        model = self._make_branch_resize_model([helper.make_node("Div", ["scales", "divisor"], ["s"])], [divisor])
        self._assert_converted_model_matches(model, cond=True, scales=[1, 2])
        converted = convert_float_to_float16(copy.deepcopy(model), keep_io_types=True)
        if_node = next(node for node in converted.graph.node if node.op_type == "If")
        then_branch = next(attribute.g for attribute in if_node.attribute if attribute.name == "then_branch")
        self.assertEqual([node.op_type for node in then_branch.node], ["Resize"])

    def test_convert_float_to_float16_loads_through_onnx_model_when_branch_resize_reads_blocked_node_output(self):
        floor = numpy_helper.from_array(np.ones(2, dtype=np.float32), "floor")
        model = self._make_branch_resize_model([helper.make_node("Max", ["scales", "floor"], ["s"])], [floor])
        self._assert_converted_model_matches(model, cond=True, scales=[1, 1], use_onnx_model=True)

    def test_convert_float_to_float16_renames_cast_node_when_branch_node_has_same_name(self):
        then_branch = _make_branch(
            "then",
            [
                helper.make_node("Abs", ["x"], ["local"]),
                helper.make_node("Max", ["local", "x"], ["out"], name="local_cast_to_fp32_node"),
            ],
            "out",
        )
        else_branch = _make_branch("else", [helper.make_node("Neg", ["x"], ["out"])], "out")
        model = _make_control_flow_model(
            [helper.make_node("If", ["cond"], ["y"], then_branch=then_branch, else_branch=else_branch)],
            cond_input=True,
        )
        self._assert_converted_model_matches(model, cond=True)

    def test_convert_float_to_float16_renames_cast_output_when_branch_defines_same_name(self):
        cases = {
            "input": [
                helper.make_node("Abs", ["x"], ["x_cast_to_fp32"]),
                helper.make_node("Max", ["x", "x_cast_to_fp32"], ["out"]),
            ],
            "output": [
                helper.make_node("Abs", ["x"], ["out_cast_to_fp16"]),
                helper.make_node("Max", ["out_cast_to_fp16", "x"], ["out"]),
            ],
        }
        for case, nodes in cases.items():
            with self.subTest(case=case):
                then_branch = _make_branch("then", nodes, "out")
                else_branch = _make_branch("else", [helper.make_node("Neg", ["x"], ["out"])], "out")
                model = _make_control_flow_model(
                    [helper.make_node("If", ["cond"], ["y"], then_branch=then_branch, else_branch=else_branch)],
                    cond_input=True,
                )
                self._assert_converted_model_matches(model, cond=True)

    def test_convert_float_to_float16_casts_branch_local_scales_inside_branch(self):
        then_branch = _make_branch(
            "then",
            [
                helper.make_node("Abs", ["ones"], ["local_scales"]),
                helper.make_node("Resize", ["x", "", "local_scales"], ["out"], mode="nearest"),
            ],
            "out",
        )
        then_branch.initializer.append(numpy_helper.from_array(np.ones(2, dtype=np.float32), "ones"))
        else_branch = _make_branch("else", [helper.make_node("Neg", ["x"], ["out"])], "out")
        model = _make_control_flow_model(
            [helper.make_node("If", ["cond"], ["y"], then_branch=then_branch, else_branch=else_branch)],
            cond_input=True,
        )
        self._assert_converted_model_matches(model, cond=True)

    def test_convert_float_to_float16_casts_main_graph_scales_annotated_only_in_branch(self):
        model = self._make_branch_resize_model([helper.make_node("Abs", ["scales"], ["s"])])
        then_branch = next(
            attribute.g for attribute in model.graph.node[-1].attribute if attribute.name == "then_branch"
        )
        then_branch.value_info.append(helper.make_tensor_value_info("s", TensorProto.FLOAT, [2]))
        self._assert_converted_model_matches(model, cond=True, scales=[1, 2], disable_shape_infer=True)

    def test_convert_float_to_float16_finds_value_info_written_in_another_graph_than_the_blocked_node(self):
        # Only the else branch annotates the main graph values; a blocked Max reads or writes them in another graph.
        cases = {
            "main": ([helper.make_node("Max", ["s", "x"], ["m"])], [helper.make_node("Add", ["m", "x"], ["out"])]),
            "then": ([], [helper.make_node("Max", ["s", "x"], ["out"])]),
        }
        for reader, (main_nodes, then_nodes) in cases.items():
            with self.subTest(reader=reader):
                else_branch = _make_branch("else", [helper.make_node("Neg", ["s"], ["out"])], "out")
                else_branch.value_info.extend(
                    helper.make_tensor_value_info(name, TensorProto.FLOAT, [2, 6])
                    for name in ["s", *(node.output[0] for node in main_nodes)]
                )
                if_node = helper.make_node(
                    "If", ["cond"], ["y"], then_branch=_make_branch("then", then_nodes, "out"), else_branch=else_branch
                )
                model = _make_control_flow_model(
                    [helper.make_node("Abs", ["x"], ["s"]), *main_nodes, if_node], cond_input=True
                )
                for cond in (True, False):
                    self._assert_converted_model_matches(model, cond=cond, disable_shape_infer=True)


class TestFloat16ModelPathConversion(unittest.TestCase):
    def _save_model(self, directory, external_data=False):
        graph = helper.make_graph(
            [
                helper.make_node("Mul", ["input", "weight"], ["product"]),
                helper.make_node("Identity", ["product"], ["output"]),
            ],
            "model_path_test",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2])],
            [numpy_helper.from_array(np.array([0.5, 2.0], dtype=np.float32), "weight")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8)
        model_path = directory / "model with spaces.onnx"
        onnx.save_model(
            model,
            model_path,
            save_as_external_data=external_data,
            all_tensors_to_one_file=True,
            location=f"{directory.name}.weights.bin",
            size_threshold=0,
        )
        return model_path

    @parameterized.expand([(False,), (True,)])
    def test_model_path_matches_model_proto(self, external_data):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model_path = self._save_model(directory, external_data)
            original_files = {path.name: path.read_bytes() for path in directory.iterdir()}
            for keep_io_types in (False, True, ["input"]):
                with self.subTest(keep_io_types=keep_io_types):
                    expected = convert_float_to_float16(onnx.load(model_path), keep_io_types=keep_io_types)
                    for _ in range(2):
                        converted = convert_float_to_float16(str(model_path), keep_io_types=keep_io_types)
                        self.assertEqual(converted, expected)
                        self.assertEqual({path.name: path.read_bytes() for path in directory.iterdir()}, original_files)

    @parameterized.expand([("infer_shapes_path",), ("onnx.load",)])
    def test_model_path_removes_temporary_file_on_error(self, operation):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model_path = self._save_model(directory)
            original_files = {path.name: path.read_bytes() for path in directory.iterdir()}
            error = RuntimeError("model path conversion failed")
            with (
                patch(f"{convert_float_to_float16.__module__}.{operation}", side_effect=error),
                self.assertRaises(RuntimeError) as raised,
            ):
                convert_float_to_float16(str(model_path))
            self.assertIs(raised.exception, error)
            self.assertEqual({path.name: path.read_bytes() for path in directory.iterdir()}, original_files)


if __name__ == "__main__":
    unittest.main()
