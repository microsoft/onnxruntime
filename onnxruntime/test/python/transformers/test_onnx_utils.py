# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
import unittest

import numpy
from onnx import ModelProto, TensorProto, helper, numpy_helper
from onnx.external_data_helper import set_external_data

from onnxruntime.transformers.fusion_utils import FusionUtils
from onnxruntime.transformers.onnx_model import OnnxModel
from onnxruntime.transformers.onnx_utils import extract_raw_data_from_model, has_external_data


class TestOnnxUtils(unittest.TestCase):
    def test_extract_raw_data_from_model(self):
        model = self._get_model_proto_with_raw_data(False)
        external_names, external_values = extract_raw_data_from_model(model)
        self.assertEqual(list(external_names), ["inputs"])
        self.assertEqual(len(external_values), 1)
        self.assertEqual(external_values[0].numpy(), [0.0])

    def test_has_external_data(self):
        model = self._get_model_proto_with_raw_data()
        self.assertTrue(has_external_data(model))

    def test_has_external_data_with_no_external_data(self):
        model = self._get_model_proto_with_raw_data(False)
        self.assertFalse(has_external_data(model))

    def _get_model_proto_with_raw_data(self, has_external_data: bool = True) -> ModelProto:
        input = helper.make_tensor_value_info("inputs", TensorProto.FLOAT, [None])
        output = helper.make_tensor_value_info("outputs", TensorProto.FLOAT, [None])
        raw_data = numpy.array([0.0], dtype=numpy.float32).tobytes()
        tensor = helper.make_tensor("inputs", TensorProto.FLOAT, [1], raw_data, True)
        if has_external_data:
            set_external_data(tensor, location="foo.bin")
        node = helper.make_node("Identity", inputs=["inputs"], outputs=["outputs"])
        return helper.make_model(helper.make_graph([node], "graph", [input], [output], initializer=[tensor]))


class TestCheckQdqNodeForFusion(unittest.TestCase):
    def _make_qdq_model(
        self,
        op_type: str,
        scale: numpy.ndarray | None,
        zero_point: numpy.ndarray | None,
        include_zp: bool = True,
    ):
        x_type = TensorProto.FLOAT if op_type == "QuantizeLinear" else TensorProto.UINT8
        y_type = TensorProto.UINT8 if op_type == "QuantizeLinear" else TensorProto.FLOAT

        inputs = [helper.make_tensor_value_info("x", x_type, [1, 4])]
        initializers = []
        node_inputs = ["x", "scale"]

        if scale is None:
            inputs.append(helper.make_tensor_value_info("scale", TensorProto.FLOAT, []))
        else:
            initializers.append(numpy_helper.from_array(scale, name="scale"))

        if include_zp:
            node_inputs.append("zp")
            if zero_point is None:
                inputs.append(helper.make_tensor_value_info("zp", TensorProto.UINT8, []))
            else:
                initializers.append(numpy_helper.from_array(zero_point, name="zp"))

        output = helper.make_tensor_value_info("y", y_type, [1, 4])
        node = helper.make_node(op_type, inputs=node_inputs, outputs=["y"])
        graph = helper.make_graph([node], "qdq_test", inputs, [output], initializer=initializers)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        return node, OnnxModel(model)

    def test_non_constant_zero_point_returns_false(self):
        for op_type in ("QuantizeLinear", "DequantizeLinear"):
            with self.subTest(op_type=op_type):
                node, onnx_model = self._make_qdq_model(
                    op_type,
                    scale=numpy.array(0.5, dtype=numpy.float32),
                    zero_point=None,
                    include_zp=True,
                )
                self.assertFalse(FusionUtils.check_qdq_node_for_fusion(node, onnx_model))

    def test_constant_zero_point_controls(self):
        # Constant scalar zero_point == 0 -> True
        node, onnx_model = self._make_qdq_model(
            "QuantizeLinear",
            scale=numpy.array(0.5, dtype=numpy.float32),
            zero_point=numpy.array(0, dtype=numpy.uint8),
        )
        self.assertTrue(FusionUtils.check_qdq_node_for_fusion(node, onnx_model))

        # Constant non-zero zero_point -> False
        node, onnx_model = self._make_qdq_model(
            "QuantizeLinear",
            scale=numpy.array(0.5, dtype=numpy.float32),
            zero_point=numpy.array(3, dtype=numpy.uint8),
        )
        self.assertFalse(FusionUtils.check_qdq_node_for_fusion(node, onnx_model))

        # Mismatched ndim between constant scale and constant zero_point -> False
        node, onnx_model = self._make_qdq_model(
            "DequantizeLinear",
            scale=numpy.array(0.5, dtype=numpy.float32),
            zero_point=numpy.array([0], dtype=numpy.uint8),
        )
        self.assertFalse(FusionUtils.check_qdq_node_for_fusion(node, onnx_model))

        # Omitted zero_point (2-input Q/DQ) -> True
        node, onnx_model = self._make_qdq_model(
            "DequantizeLinear",
            scale=numpy.array(0.5, dtype=numpy.float32),
            zero_point=None,
            include_zp=False,
        )
        self.assertTrue(FusionUtils.check_qdq_node_for_fusion(node, onnx_model))

        # Non-constant scale -> False
        node, onnx_model = self._make_qdq_model(
            "QuantizeLinear",
            scale=None,
            zero_point=numpy.array(0, dtype=numpy.uint8),
        )
        self.assertFalse(FusionUtils.check_qdq_node_for_fusion(node, onnx_model))
