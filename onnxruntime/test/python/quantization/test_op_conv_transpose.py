#!/usr/bin/env python
# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------

"""
Tests quantization of ConvTranspose operator.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from op_test_utils import TestDataFeeds, check_model_correctness, check_op_type_count, check_qtype_by_node_type

from onnxruntime import InferenceSession
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static


class TestOpConvTranspose(unittest.TestCase):
    """
    Class with test_* methods that test quantization of the ConvTranspose operator.
    """

    def input_feeds(self, num_test_inputs, name2shape, dtype):
        """
        Returns a data reader of input test data.

        :param num_test_inputs: The number of testing inputs to generate.
        :param name2shape: A dictionary mapping the name of an input to its shape.

        :return: A data reader.
        """
        input_data_list = []
        for _ in range(num_test_inputs):
            inputs = {}
            for name, shape in name2shape.items():
                inputs.update({name: np.random.randint(-1, 2, shape).astype(dtype)})
            input_data_list.extend([inputs])
        data_reader = TestDataFeeds(input_data_list)
        return data_reader

    def construct_model(self, output_model_path, onnx_type=TensorProto.FLOAT, opset=13, ir_version=7):
        """
        Constructs an ONNX model containing a single ConvTranspose node, and saves
        the model to the specified output path.

        :param output_model_path: The output filepath in which to save the model.
        """

        input_tensor = helper.make_tensor_value_info("input", onnx_type, [1, 1, 7, 7])
        output_tensor = helper.make_tensor_value_info("output", onnx_type, [1, 1, 8, 8])
        ini_w = helper.make_tensor("weight", onnx_type, [1, 1, 2, 2], [1.0, 1.0, 1.0, 1.0])
        ini_b = helper.make_tensor("bias", onnx_type, [1], [0.17])
        conv_tranpose_node = onnx.helper.make_node(
            "ConvTranspose",
            ["input", "weight", "bias"],
            ["output"],
            kernel_shape=[2, 2],
            output_padding=[0, 0],
            pads=[0, 0, 0, 0],
            strides=[1, 1],
            dilations=[1, 1],
            group=1,
        )
        graph = helper.make_graph(
            [conv_tranpose_node],
            "conv_transpose_test",
            [input_tensor],
            [output_tensor],
            initializer=[ini_w, ini_b],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
        model.ir_version = ir_version  # use stable onnx ir version

        onnx.save(model, output_model_path)

    def static_quant_test_qdq(
        self,
        model_fp32_path,
        data_reader,
        activation_type,
        weight_type,
        extra_options=None,
    ):
        """
        Quantizes an FP32 model and checks various properties about the generated quantized model.

        :param model_fp32_path: The path to the FP32 ONNX model to quantize and test.
        :param data_reader: Data reader that generates input data.
        :param activation_type: The quantized type for activations. One of QuantType.QUInt8 or QuantType.QInt8.
        :param weight_type: The quantized type for weights. One of QuantType.QUInt8 or QuantType.QInt8.
        :param extra_options: Dictionary of extra options for the quantize_static() function.
        """

        activation_proto_qtype = TensorProto.UINT8 if activation_type == QuantType.QUInt8 else TensorProto.INT8
        activation_type_str = "u8" if (activation_type == QuantType.QUInt8) else "s8"
        weight_type_str = "u8" if (weight_type == QuantType.QUInt8) else "s8"
        model_int8_path = f"conv_transpose_fp32.quant_dqd_{activation_type_str}{weight_type_str}.onnx"

        data_reader.rewind()
        quantize_static(
            model_fp32_path,
            model_int8_path,
            data_reader,
            quant_format=QuantFormat.QDQ,
            activation_type=activation_type,
            weight_type=weight_type,
            extra_options=extra_options,
        )

        # Check node counts in quantized model.
        quant_node_counts = {"ConvTranspose": 1, "QuantizeLinear": 2, "DequantizeLinear": 4}
        check_op_type_count(self, model_int8_path, **quant_node_counts)

        # Check input/output types for QuantizeLinear nodes.
        qnode_io_qtypes = {
            "QuantizeLinear": [
                ["i", 2, activation_proto_qtype],
                ["o", 0, activation_proto_qtype],
            ]
        }
        check_qtype_by_node_type(self, model_int8_path, qnode_io_qtypes)

        # Check model correctness.
        data_reader.rewind()
        check_model_correctness(self, model_fp32_path, model_int8_path, data_reader.get_next())

    def quantize_conv_transpose_u8u8(self, onnx_type, opset, ir_version):
        """
        Unit test that quantizes (uint8) an ONNX model containing an ConvTranspose operator.
        """

        np.random.seed(1)
        model_fp32_path = "conv_transpose_fp32.onnx"
        self.construct_model(model_fp32_path, onnx_type, opset, ir_version)
        dtype = onnx.helper.tensor_dtype_to_np_dtype(onnx_type)
        data_reader = self.input_feeds(1, {"input": [1, 1, 7, 7]}, dtype)

        self.static_quant_test_qdq(
            model_fp32_path,
            data_reader,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QUInt8,
        )

    def test_quantize_conv_transpose_u8u8(self):
        self.quantize_conv_transpose_u8u8(TensorProto.FLOAT, 13, 7)

    def test_quantize_conv_transpose_u8u8_fp16(self):
        self.quantize_conv_transpose_u8u8(TensorProto.FLOAT16, 19, 9)

    def quantize_conv_transpose_s8s8(self, onnx_type, opset, ir_version):
        """
        Unit test that quantizes (int8) an ONNX model containing an ConvTranspose operator.
        """

        np.random.seed(1)
        model_fp32_path = "conv_transpose_fp32.onnx"
        self.construct_model(model_fp32_path, onnx_type, opset, ir_version)
        dtype = onnx.helper.tensor_dtype_to_np_dtype(onnx_type)
        data_reader = self.input_feeds(1, {"input": [1, 1, 7, 7]}, dtype)

        self.static_quant_test_qdq(
            model_fp32_path,
            data_reader,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            extra_options={"ActivationSymmetric": True},
        )

    def test_quantize_conv_transpose_s8s8(self):
        self.quantize_conv_transpose_s8s8(TensorProto.FLOAT, 13, 7)

    def test_quantize_conv_transpose_s8s8_fp16(self):
        self.quantize_conv_transpose_s8s8(TensorProto.FLOAT16, 19, 9)

    def test_quantize_depthwise_conv_transpose_per_channel(self):
        # A depthwise ConvTranspose weight is [C, 1, kH, kW] with group == C. Quantizing
        # per channel along axis 1 would collapse the weight scales to a single value
        # and leave bias channels 1..C-1 out of the int32 bias scale adjustment, which
        # let large bias values saturate to INT32_MAX. The weight must instead be
        # quantized along axis 0, which holds one filter per output channel here.
        with tempfile.TemporaryDirectory() as directory:
            weights = np.full((4, 1, 1, 1), 1e-4, dtype=np.float32)
            bias = np.array([0.0, 10.0, 20.0, 30.0], dtype=np.float32)
            inputs = {"input": np.full((1, 4, 2, 2), 1e-4, dtype=np.float32)}
            model = helper.make_model(
                helper.make_graph(
                    [
                        helper.make_node(
                            "ConvTranspose", ["input", "weight", "bias"], ["output"], group=4, kernel_shape=[1, 1]
                        )
                    ],
                    "depthwise_conv_transpose",
                    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4, 2, 2])],
                    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 2, 2])],
                    [
                        onnx.numpy_helper.from_array(weights, "weight"),
                        onnx.numpy_helper.from_array(bias, "bias"),
                    ],
                ),
                opset_imports=[helper.make_opsetid("", 19)],
                ir_version=9,
            )
            output_path = Path(directory) / "quantized.onnx"
            quantize_static(
                model,
                output_path,
                TestDataFeeds([inputs]),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
            )
            quantized = onnx.load(output_path)
            onnx.checker.check_model(quantized)

            weight_dq = next(
                node
                for node in quantized.graph.node
                if node.op_type == "DequantizeLinear" and "weight" in node.input[0]
            )
            axis = next((attr.i for attr in weight_dq.attribute if attr.name == "axis"), None)
            self.assertEqual(axis, 0)

            initializers = {t.name: onnx.numpy_helper.to_array(t) for t in quantized.graph.initializer}
            self.assertEqual(len(initializers["weight_scale"]), 4)
            self.assertTrue((np.abs(initializers["bias_quantized"]) < np.iinfo(np.int32).max).all())

            result = InferenceSession(str(output_path), providers=["CPUExecutionProvider"]).run(None, inputs)[0]
            expected = InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(
                None, inputs
            )[0]
            np.testing.assert_allclose(result, expected, rtol=0.05, atol=0.05)

    def test_quantize_shared_weight_conflicting_axes(self):
        # One [4, 1, 1, 1] weight shared by a group=1 ConvTranspose (per-channel
        # axis 1, one output channel, bias of length 1) and a depthwise group=4
        # ConvTranspose (per-channel axis 0, bias of length 4). A single quantized
        # weight cannot serve both axes: registering the second consumer's axis
        # over the first one's made the int32 bias scale adjustment index the
        # 1-element bias with 4 weight scales and quantize_static raised
        # IndexError. The weight must be duplicated so each consumer keeps its
        # own axis.
        with tempfile.TemporaryDirectory() as directory:
            weights = np.array([[[[0.5]]], [[[-1.0]]], [[[2.0]]], [[[0.25]]]], dtype=np.float32)
            bias_group1 = np.array([0.1], dtype=np.float32)
            bias_depthwise = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
            inputs = {
                "input1": (np.arange(16, dtype=np.float32).reshape(1, 4, 2, 2) - 8) / 16,
                "input2": (np.arange(16, dtype=np.float32).reshape(1, 4, 2, 2)[::-1] - 8) / 16,
            }
            model = helper.make_model(
                helper.make_graph(
                    [
                        helper.make_node(
                            "ConvTranspose",
                            ["input1", "weight", "bias_group1"],
                            ["output1"],
                            group=1,
                            kernel_shape=[1, 1],
                            name="ct_group1",
                        ),
                        helper.make_node(
                            "ConvTranspose",
                            ["input2", "weight", "bias_depthwise"],
                            ["output2"],
                            group=4,
                            kernel_shape=[1, 1],
                            name="ct_depthwise",
                        ),
                    ],
                    "shared_weight_conv_transpose",
                    [
                        helper.make_tensor_value_info("input1", TensorProto.FLOAT, [1, 4, 2, 2]),
                        helper.make_tensor_value_info("input2", TensorProto.FLOAT, [1, 4, 2, 2]),
                    ],
                    [
                        helper.make_tensor_value_info("output1", TensorProto.FLOAT, [1, 1, 2, 2]),
                        helper.make_tensor_value_info("output2", TensorProto.FLOAT, [1, 4, 2, 2]),
                    ],
                    [
                        onnx.numpy_helper.from_array(weights, "weight"),
                        onnx.numpy_helper.from_array(bias_group1, "bias_group1"),
                        onnx.numpy_helper.from_array(bias_depthwise, "bias_depthwise"),
                    ],
                ),
                opset_imports=[helper.make_opsetid("", 19)],
                ir_version=9,
            )
            output_path = Path(directory) / "quantized.onnx"
            quantize_static(
                model,
                output_path,
                TestDataFeeds([inputs]),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
            )
            quantized = onnx.load(output_path)
            onnx.checker.check_model(quantized)

            weight_dq_axes = {
                next((attr.i for attr in node.attribute if attr.name == "axis"), None)
                for node in quantized.graph.node
                if node.op_type == "DequantizeLinear" and "weight" in node.input[0] and "bias" not in node.input[0]
            }
            self.assertEqual(weight_dq_axes, {0, 1})

            results = InferenceSession(str(output_path), providers=["CPUExecutionProvider"]).run(None, inputs)
            expected = InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, inputs)
            for result, expect in zip(results, expected, strict=True):
                np.testing.assert_allclose(result, expect, rtol=0.05, atol=0.05)

    def test_quantize_shared_weight_conflicting_axes_unnamed_nodes(self):
        # Same shared-weight model as above, but both consumers are unnamed.
        # Duplicating the weight for the second consumer must retarget only
        # that node: matching consumers by name ({""}) rewires both of them
        # to the duplicate, so one consumer ends up quantized along the
        # other consumer's axis. Check both consumer orders: whichever node
        # registers second, the group=1 node must keep axis 1 and the
        # depthwise group=4 node must keep axis 0.
        weights = np.array([[[[0.5]]], [[[-1.0]]], [[[2.0]]], [[[0.25]]]], dtype=np.float32)
        bias_group1 = np.array([0.1], dtype=np.float32)
        bias_depthwise = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
        inputs = {
            "input1": (np.arange(16, dtype=np.float32).reshape(1, 4, 2, 2) - 8) / 16,
            "input2": (np.arange(16, dtype=np.float32).reshape(1, 4, 2, 2)[::-1] - 8) / 16,
        }
        for order in [(1, 4), (4, 1)]:
            with self.subTest(order=order), tempfile.TemporaryDirectory() as directory:
                nodes = {
                    1: helper.make_node(
                        "ConvTranspose",
                        ["input1", "weight", "bias_group1"],
                        ["output1"],
                        group=1,
                        kernel_shape=[1, 1],
                    ),
                    4: helper.make_node(
                        "ConvTranspose",
                        ["input2", "weight", "bias_depthwise"],
                        ["output2"],
                        group=4,
                        kernel_shape=[1, 1],
                    ),
                }
                model = helper.make_model(
                    helper.make_graph(
                        [nodes[group] for group in order],
                        "unnamed_shared_weight_conv_transpose",
                        [
                            helper.make_tensor_value_info("input1", TensorProto.FLOAT, [1, 4, 2, 2]),
                            helper.make_tensor_value_info("input2", TensorProto.FLOAT, [1, 4, 2, 2]),
                        ],
                        [
                            helper.make_tensor_value_info("output1", TensorProto.FLOAT, [1, 1, 2, 2]),
                            helper.make_tensor_value_info("output2", TensorProto.FLOAT, [1, 4, 2, 2]),
                        ],
                        [
                            onnx.numpy_helper.from_array(weights, "weight"),
                            onnx.numpy_helper.from_array(bias_group1, "bias_group1"),
                            onnx.numpy_helper.from_array(bias_depthwise, "bias_depthwise"),
                        ],
                    ),
                    opset_imports=[helper.make_opsetid("", 19)],
                    ir_version=9,
                )
                output_path = Path(directory) / "quantized.onnx"
                quantize_static(
                    model,
                    output_path,
                    TestDataFeeds([inputs]),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                )
                quantized = onnx.load(output_path)
                onnx.checker.check_model(quantized)

                dq_axis_by_output = {
                    node.output[0]: next((attr.i for attr in node.attribute if attr.name == "axis"), None)
                    for node in quantized.graph.node
                    if node.op_type == "DequantizeLinear"
                }
                axis_by_group = {
                    next(attr.i for attr in node.attribute if attr.name == "group"): dq_axis_by_output[node.input[1]]
                    for node in quantized.graph.node
                    if node.op_type == "ConvTranspose"
                }
                self.assertEqual(axis_by_group, {1: 1, 4: 0})

                results = InferenceSession(str(output_path), providers=["CPUExecutionProvider"]).run(None, inputs)
                expected = InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(
                    None, inputs
                )
                for result, expect in zip(results, expected, strict=True):
                    np.testing.assert_allclose(result, expect, rtol=0.05, atol=0.05)


if __name__ == "__main__":
    unittest.main()
