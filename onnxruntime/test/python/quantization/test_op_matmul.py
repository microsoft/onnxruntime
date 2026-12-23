#!/usr/bin/env python
# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from numpy.testing import assert_almost_equal
from onnx import TensorProto, helper
from onnxruntime.capi.onnxruntime_pybind11_state import Fail
from onnxruntime.capi.onnxruntime_pybind11_state import NotImplemented as OrtNotImplemented
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_dynamic, quantize_static
from onnxruntime.quantization.calibrate import entropy
from op_test_utils import TestDataFeeds, check_model_correctness, check_op_type_count, check_qtype_by_node_type

from onnxruntime import GraphOptimizationLevel, InferenceSession, SessionOptions


def skip_if_new_opset_exception_raised(func):
    def wrapper(*args, **kwargs):
        try:
            func(*args, **kwargs)
        except Fail as e:
            if "is under development and support for this is limited" in str(e):
                raise unittest.SkipTest(f"Skipped {func} due to opset under development.")  # noqa: B904
            raise

    return wrapper


class TestOpMatMul(unittest.TestCase):
    def test_quantize_matmul_large_finite_range(self):
        for dtype, tensor_type, magnitude in (
            (np.float16, TensorProto.FLOAT16, 40000),
            (np.float32, TensorProto.FLOAT, 3e38),
        ):
            for per_channel in (False, True):
                with self.subTest(dtype=dtype, per_channel=per_channel), tempfile.TemporaryDirectory() as directory:
                    weights = np.array([[-magnitude, -magnitude / 2], [magnitude, magnitude / 2]], dtype=dtype)
                    inputs = {"input": np.eye(2, dtype=dtype)}
                    model = helper.make_model(
                        helper.make_graph(
                            [helper.make_node("MatMul", ["input", "weight"], ["output"])],
                            "large_finite_range",
                            [helper.make_tensor_value_info("input", tensor_type, [2, 2])],
                            [helper.make_tensor_value_info("output", tensor_type, [2, 2])],
                            [onnx.numpy_helper.from_array(weights, "weight")],
                        ),
                        opset_imports=[helper.make_opsetid("", 21)],
                        ir_version=10,
                    )
                    options = SessionOptions()
                    options.graph_optimization_level = GraphOptimizationLevel.ORT_DISABLE_ALL
                    options.intra_op_num_threads = 1
                    if dtype == np.float16:
                        # Calibration also requires a CPU kernel for the original FP16 MatMul.
                        try:
                            InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
                        except OrtNotImplemented as e:
                            if "Could not find an implementation for MatMul" in str(e):
                                self.skipTest("CPU FP16 MatMul kernel is unavailable.")
                            raise
                    output_path = Path(directory) / "quantized.onnx"
                    quantize_static(
                        model,
                        output_path,
                        TestDataFeeds([inputs]),
                        quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8,
                        per_channel=per_channel,
                        extra_options={"WeightSymmetric": True},
                    )
                    quantized = onnx.load(output_path)
                    onnx.checker.check_model(quantized)
                    scales = [
                        onnx.numpy_helper.to_array(t) for t in quantized.graph.initializer if t.name.endswith("_scale")
                    ]
                    self.assertTrue(scales)
                    for scale in scales:
                        self.assertTrue(np.isfinite(scale).all())
                        self.assertTrue((scale > 0).all())

                    result = InferenceSession(str(output_path), options, providers=["CPUExecutionProvider"]).run(
                        None, inputs
                    )[0]
                    self.assertTrue(np.isfinite(result).all())
                    # Identity input preserves the weights, up to INT8 quantization error.
                    np.testing.assert_allclose(result.astype(np.float64), weights.astype(np.float64), rtol=0.02)

    def test_quantize_matmul_float16_small_range(self):
        for absmax in (0.002, 0.005):
            for per_channel in (False, True):
                with self.subTest(absmax=absmax, per_channel=per_channel), tempfile.TemporaryDirectory() as directory:
                    weights = np.array([[-absmax, -absmax / 2], [absmax, absmax / 2]], dtype=np.float16)
                    inputs = {"input": np.eye(2, dtype=np.float16)}
                    model = helper.make_model(
                        helper.make_graph(
                            [helper.make_node("MatMul", ["input", "weight"], ["output"])],
                            "float16_small_range",
                            [helper.make_tensor_value_info("input", TensorProto.FLOAT16, [2, 2])],
                            [helper.make_tensor_value_info("output", TensorProto.FLOAT16, [2, 2])],
                            [onnx.numpy_helper.from_array(weights, "weight")],
                        ),
                        opset_imports=[helper.make_opsetid("", 21)],
                        ir_version=10,
                    )
                    options = SessionOptions()
                    options.graph_optimization_level = GraphOptimizationLevel.ORT_DISABLE_ALL
                    options.intra_op_num_threads = 1
                    try:
                        InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
                    except OrtNotImplemented as e:
                        if "Could not find an implementation for MatMul" in str(e):
                            self.skipTest("CPU FP16 MatMul kernel is unavailable.")
                        raise

                    output_path = Path(directory) / "quantized.onnx"
                    quantize_static(
                        model,
                        output_path,
                        TestDataFeeds([inputs]),
                        quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8,
                        per_channel=per_channel,
                        extra_options={"WeightSymmetric": True},
                    )
                    quantized = onnx.load(output_path)
                    onnx.checker.check_model(quantized)
                    initializers = {t.name: onnx.numpy_helper.to_array(t) for t in quantized.graph.initializer}
                    scales = initializers["weight_scale"]
                    self.assertEqual(scales.dtype, np.float16)
                    self.assertTrue((scales > 0).all())
                    self.assertTrue((scales < np.finfo(np.float16).tiny).all())
                    self.assertTrue((initializers["weight_quantized"] != initializers["weight_zero_point"]).all())
                    dequantized = (
                        initializers["weight_quantized"].astype(np.float32) - initializers["weight_zero_point"]
                    ) * scales.astype(np.float32)
                    np.testing.assert_allclose(
                        dequantized, weights.astype(np.float32), atol=float(scales.max()), rtol=0
                    )
                    result = InferenceSession(str(output_path), options, providers=["CPUExecutionProvider"]).run(
                        None, inputs
                    )[0]
                    np.testing.assert_allclose(result.astype(np.float32), weights.astype(np.float32), rtol=0.02)

    def test_entropy(self):
        try:
            from scipy.stats import entropy as scipy_entropy  # noqa: PLC0415
        except ImportError:
            raise unittest.SkipTest("scipy not installed.")  # noqa: B904
        pk = (np.arange(10) - 5).astype(np.float32) / 10
        qk = -(np.arange(10) - 5).astype(np.float32) / 10
        ent = scipy_entropy(pk, qk)
        get = entropy(pk, qk)
        assert_almost_equal(ent, get)

    def input_feeds(self, n, name2shape, dtype):
        input_data_list = []
        for _i in range(n):
            inputs = {}
            for name, shape in name2shape.items():
                inputs.update({name: np.random.randint(-1, 2, shape).astype(dtype)})
            input_data_list.extend([inputs])
        dr = TestDataFeeds(input_data_list)
        return dr

    def construct_model_matmul(
        self, output_model_path, add_clip=True, tensor_type=onnx.TensorProto.FLOAT, opset=18, ir_version=8
    ):
        #      (input)
        #         |
        #        MatMul
        #         |
        #        Clip
        #         |
        #        MatMul
        #         |
        #      (output)
        dtype = np.float32 if tensor_type == onnx.TensorProto.FLOAT else np.float16
        input_name = "input"
        output_name = "output"
        initializers = []

        def make_matmul(input_name, weight_shape, weight_name, output_name):
            weight_data = np.random.normal(0, 0.1, weight_shape).astype(dtype)
            initializers.append(onnx.numpy_helper.from_array(weight_data, name=weight_name))
            return onnx.helper.make_node("MatMul", [input_name, weight_name], [output_name])

        # make mm1 node
        mm1_output_name = "mm1_output"
        mm1_node = make_matmul(
            input_name,
            [10, 100],
            "linear1.weight",
            mm1_output_name,
        )

        if add_clip:
            # make Clip
            clip_min_name = "clip_min"
            clip_max_name = "clip_max"
            clip_output_name = "clip_output"
            clip_inputs = [mm1_output_name, clip_min_name, clip_max_name]
            clip_outputs = [clip_output_name]
            initializers.append(onnx.numpy_helper.from_array(np.array(-1.0, dtype=dtype), name=clip_min_name))
            initializers.append(onnx.numpy_helper.from_array(np.array(1.0, dtype=dtype), name=clip_max_name))
            clip_node = onnx.helper.make_node("Clip", clip_inputs, clip_outputs)

        else:
            clip_output_name = "clip_output"
            clip_node = onnx.helper.make_node("Identity", [mm1_output_name], [clip_output_name])

        # make mm2 node
        mm2_node = make_matmul(
            clip_output_name,
            [100, 10],
            "linear2.weight",
            output_name,
        )

        # make graph
        input_tensor = helper.make_tensor_value_info(input_name, tensor_type, [-1, 10])
        output_tensor = helper.make_tensor_value_info(output_name, tensor_type, [-1, 10])
        graph_name = "matmul_test"
        graph = helper.make_graph(
            [mm1_node, clip_node, mm2_node],
            graph_name,
            [input_tensor],
            [output_tensor],
            initializer=initializers,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
        model.ir_version = ir_version

        onnx.save(model, output_model_path)

    @staticmethod
    def str_type(qtype):
        if qtype == QuantType.QUInt8:
            return "u8"
        if qtype == QuantType.QInt8:
            return "s8"
        if qtype == QuantType.QFLOAT8E4M3FN:
            return "f8e4m3fn"
        raise ValueError(f"Unexpected value for qtype={qtype}")

    def static_quant_test(
        self,
        model_fp_path,
        data_reader,
        activation_type,
        weight_type,
        extra_options={},  # noqa: B006
        calibrate_method=CalibrationMethod.MinMax,
    ):
        activation_proto_qtype = activation_type.tensor_type
        activation_type_str = self.str_type(activation_type)
        weight_type_str = self.str_type(weight_type)
        model_qtype_path = f"matmul_fp.quant_{activation_type_str}{weight_type_str}.onnx"

        data_reader.rewind()
        quantize_static(
            model_fp_path,
            model_qtype_path,
            data_reader,
            quant_format=QuantFormat.QOperator,
            activation_type=activation_type,
            weight_type=weight_type,
            extra_options=extra_options,
            calibrate_method=calibrate_method,
        )

        if activation_type == QuantType.QFLOAT8E4M3FN or weight_type == QuantType.QFLOAT8E4M3FN:
            quant_nodes = {"QLinearMatMul": 2, "QuantizeLinear": 2, "DequantizeLinear": 2, "Identity": 1}
            qnode_io_qtypes = {
                "QuantizeLinear": [
                    ["i", 2, activation_proto_qtype],
                    ["o", 0, activation_proto_qtype],
                ]
            }
        else:
            qdq_count = 1 if activation_type != QuantType.QInt8 else 2
            clip_count = 0 if activation_type != QuantType.QInt8 else 1
            quant_nodes = {
                "QLinearMatMul": 2,
                "QuantizeLinear": qdq_count,
                "DequantizeLinear": qdq_count,
                "Clip": clip_count,
            }
            qnode_io_qtypes = {
                "QuantizeLinear": [
                    ["i", 2, activation_proto_qtype],
                    ["o", 0, activation_proto_qtype],
                ]
            }

        if activation_type_str == "f8e4m3fn" and weight_type_str == "f8e4m3fn":
            with open(model_qtype_path, "rb") as f:
                onx = onnx.load(f)

            nf8 = 0
            for init in onx.graph.initializer:
                if init.data_type not in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.FLOAT8E4M3FN):
                    raise AssertionError(f"Unexpected data_type={init.data_type} for initializer {init.name!r}.")
                if init.data_type == TensorProto.FLOAT8E4M3FN:
                    nf8 += 1
            if nf8 < 4:
                raise AssertionError(f"Unexpected low number of float 8 initializer ({nf8}).")

        check_op_type_count(self, model_qtype_path, **quant_nodes)
        qnode_io_qtypes.update({"DequantizeLinear": [["i", 2, activation_proto_qtype]]})
        if activation_type_str != "f8e4m3fn":
            # QLinearMatMul belongs to domain com.microsoft for this type and shape inference does not work
            check_qtype_by_node_type(self, model_qtype_path, qnode_io_qtypes)
        data_reader.rewind()
        if activation_type_str == "f8e4m3fn" and weight_type_str == "f8e4m3fn":
            check_model_correctness(
                self,
                model_fp_path,
                model_qtype_path,
                data_reader.get_next(),
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                is_gemm=True,
                op_matmul=True,
            )
        else:
            check_model_correctness(
                self, model_fp_path, model_qtype_path, data_reader.get_next(), is_gemm=True, op_matmul=True
            )

    def static_quant_test_qdq(
        self,
        model_fp_path,
        data_reader,
        activation_type,
        weight_type,
        extra_options={},  # noqa: B006
        calibrate_method=CalibrationMethod.MinMax,
    ):
        activation_proto_qtype = activation_type.tensor_type
        activation_type_str = self.str_type(activation_type)
        weight_type_str = self.str_type(weight_type)
        model_qtype_path = f"matmul_fp.quant_dqd_{activation_type_str}{weight_type_str}.onnx"

        data_reader.rewind()
        quantize_static(
            model_fp_path,
            model_qtype_path,
            data_reader,
            quant_format=QuantFormat.QDQ,
            activation_type=activation_type,
            weight_type=weight_type,
            extra_options=extra_options,
            calibrate_method=calibrate_method,
        )

        if activation_type == QuantType.QUInt8:
            clip_count = 0
            q_count = 3
            dq_count = 5
            cast_count = 0
        elif activation_type == QuantType.QInt8:
            clip_count = 1
            q_count = 4
            dq_count = 6
            cast_count = 0
        elif activation_type == QuantType.QFLOAT8E4M3FN:
            clip_count = 0
            q_count = 4
            dq_count = 6
            cast_count = 0
        else:
            raise AssertionError(f"Test not implemented for activation_type={activation_type}.")

        quant_nodes = {
            "MatMul": 2,
            "QuantizeLinear": q_count,
            "DequantizeLinear": dq_count,
            "Clip": clip_count,
            "Cast": cast_count,
        }
        check_op_type_count(self, model_qtype_path, **quant_nodes)
        qnode_io_qtypes = {
            "QuantizeLinear": [
                ["i", 2, activation_proto_qtype],
                ["o", 0, activation_proto_qtype],
            ]
        }
        check_qtype_by_node_type(self, model_qtype_path, qnode_io_qtypes)
        data_reader.rewind()
        check_model_correctness(
            self, model_fp_path, model_qtype_path, data_reader.get_next(), is_gemm=True, op_matmul=True
        )

    def dynamic_quant_test(
        self,
        model_fp_path,
        data_reader,
        activation_type,
        weight_type,
        extra_options={},  # noqa: B006
    ):
        activation_proto_qtype = TensorProto.UINT8 if activation_type == QuantType.QUInt8 else TensorProto.INT8
        activation_type_str = "u8" if (activation_type == QuantType.QUInt8) else "s8"
        weight_type_str = "u8" if (weight_type == QuantType.QUInt8) else "s8"
        model_qtype_path = f"matmul_fp.quant_dynamic_{activation_type_str}{weight_type_str}.onnx"

        quantize_dynamic(
            model_fp_path,
            model_qtype_path,
            weight_type=weight_type,
            extra_options=extra_options,
        )
        quant_nodes = {"MatMulInteger": 2}
        check_op_type_count(self, model_qtype_path, **quant_nodes)
        qnode_io_qtypes = {"MatMulInteger": [["i", 2, activation_proto_qtype]]}
        check_qtype_by_node_type(self, model_qtype_path, qnode_io_qtypes)
        data_reader.rewind()
        onx = onnx.load(model_fp_path)
        tt = onx.graph.input[0].type.tensor_type.elem_type
        check_model_correctness(
            self,
            model_fp_path,
            model_qtype_path,
            {"input": np.random.rand(5, 10).astype(np.float32 if tt == onnx.TensorProto.FLOAT else np.float16)},
            dynamic=True,
            is_gemm=True,
            op_matmul=True,
        )

    def quantize_matmul_u8u8(self, tt, opset, ir_version):
        np.random.seed(1)
        model_fp_path = "matmul_fp.onnx"
        self.construct_model_matmul(model_fp_path, tensor_type=tt, opset=opset, ir_version=ir_version)
        data_reader = self.input_feeds(
            1, {"input": [5, 10]}, np.float32 if tt == onnx.TensorProto.FLOAT else np.float16
        )

        self.static_quant_test(
            model_fp_path,
            data_reader,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QUInt8,
        )
        self.static_quant_test_qdq(
            model_fp_path,
            data_reader,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QUInt8,
        )
        self.dynamic_quant_test(
            model_fp_path,
            data_reader,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QUInt8,
        )

    def test_quantize_matmul_u8u8(self):
        self.quantize_matmul_u8u8(onnx.TensorProto.FLOAT, 18, 8)

    @unittest.skip(reason="QLinearMatMul(21), which supports float16, is not implemented in ORT.")
    @skip_if_new_opset_exception_raised
    def test_quantize_matmul_u8u8_f16(self):
        self.quantize_matmul_u8u8(onnx.TensorProto.FLOAT16, 21, 9)

    def quantize_matmul_s8s8(self, tt, opset, ir_version, calibrate_method=CalibrationMethod.MinMax):
        np.random.seed(1)
        model_fp_path = "matmul_fp.onnx"
        self.construct_model_matmul(model_fp_path, tensor_type=tt, opset=opset, ir_version=ir_version)
        data_reader = self.input_feeds(
            1, {"input": [5, 10]}, np.float32 if tt == onnx.TensorProto.FLOAT else np.float16
        )

        self.static_quant_test(
            model_fp_path,
            data_reader,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            extra_options={"ActivationSymmetric": True},
            calibrate_method=calibrate_method,
        )
        self.static_quant_test_qdq(
            model_fp_path,
            data_reader,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            extra_options={"ActivationSymmetric": True},
            calibrate_method=calibrate_method,
        )

        # dynamic quantization doesn't support activation:int8
        # self.dynamic_quant_test(model_fp_path, data_reader, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
        #                        extra_options={'ActivationSymmetric': True})

    def test_quantize_matmul_s8s8(self):
        self.quantize_matmul_s8s8(onnx.TensorProto.FLOAT, 18, 8)

    def test_quantize_matmul_s8s8_entropy(self):
        self.quantize_matmul_s8s8(onnx.TensorProto.FLOAT, 18, 8, calibrate_method=CalibrationMethod.Entropy)

    def test_quantize_matmul_s8s8_percentile(self):
        self.quantize_matmul_s8s8(onnx.TensorProto.FLOAT, 18, 8, calibrate_method=CalibrationMethod.Percentile)

    def test_quantize_matmul_s8s8_distribution(self):
        self.quantize_matmul_s8s8(onnx.TensorProto.FLOAT, 18, 8, calibrate_method=CalibrationMethod.Distribution)

    @unittest.skip(reason="QLinearMatMul(21), which supports float16, is not implemented in ORT.")
    @skip_if_new_opset_exception_raised
    def test_quantize_matmul_s8s8_f16(self):
        self.quantize_matmul_s8s8(onnx.TensorProto.FLOAT16, 21, 9)

    @unittest.skip(reason="QLinearMatMul(21), which supports float16, is not implemented in ORT.")
    @skip_if_new_opset_exception_raised
    def test_quantize_matmul_s8s8_f16_entropy(self):
        self.quantize_matmul_s8s8(onnx.TensorProto.FLOAT16, 21, 9, calibrate_method=CalibrationMethod.Entropy)

    @unittest.skip(reason="QLinearMatMul(21), which supports float16, is not implemented in ORT.")
    @skip_if_new_opset_exception_raised
    def test_quantize_matmul_s8s8_f16_percentile(self):
        self.quantize_matmul_s8s8(onnx.TensorProto.FLOAT16, 21, 9, calibrate_method=CalibrationMethod.Percentile)

    @unittest.skip(reason="QLinearMatMul(21), which supports float16, is not implemented in ORT.")
    @skip_if_new_opset_exception_raised
    def test_quantize_matmul_s8s8_f16_distribution(self):
        self.quantize_matmul_s8s8(onnx.TensorProto.FLOAT16, 21, 9, calibrate_method=CalibrationMethod.Distribution)

    def quantize_matmul_e4m3fn_same(self, tt, opset, ir_version):
        np.random.seed(1)
        model_fp_path = "matmul_fp.onnx"
        self.construct_model_matmul(model_fp_path, add_clip=False, tensor_type=tt, opset=opset, ir_version=ir_version)
        data_reader = self.input_feeds(
            1, {"input": [5, 10]}, np.float32 if tt == onnx.TensorProto.FLOAT else np.float16
        )

        self.static_quant_test_qdq(
            model_fp_path,
            data_reader,
            activation_type=QuantType.QFLOAT8E4M3FN,
            weight_type=QuantType.QFLOAT8E4M3FN,
            extra_options={"scenario": "same"},
            calibrate_method=CalibrationMethod.Distribution,
        )
        self.static_quant_test(
            model_fp_path,
            data_reader,
            activation_type=QuantType.QFLOAT8E4M3FN,
            weight_type=QuantType.QFLOAT8E4M3FN,
            extra_options={"scenario": "same"},
            calibrate_method=CalibrationMethod.Distribution,
        )

    def test_quantize_matmul_e4m3fn_same(self):
        self.quantize_matmul_e4m3fn_same(onnx.TensorProto.FLOAT, 18, 8)

    @unittest.skip(reason="Too many bins for data range.")
    def test_quantize_matmul_e4m3fn_same_f16(self):
        self.quantize_matmul_e4m3fn_same(onnx.TensorProto.FLOAT16, 19, 9)

    def quantize_matmul_e4m3fn_p3(self, tt, opset, ir_version):
        np.random.seed(1)
        model_fp_path = "matmul_fp.onnx"
        self.construct_model_matmul(model_fp_path, add_clip=False, tensor_type=tt, opset=opset, ir_version=ir_version)
        data_reader = self.input_feeds(
            1, {"input": [5, 10]}, np.float32 if tt == onnx.TensorProto.FLOAT else np.float16
        )

        self.static_quant_test_qdq(
            model_fp_path,
            data_reader,
            activation_type=QuantType.QFLOAT8E4M3FN,
            weight_type=QuantType.QFLOAT8E4M3FN,
            extra_options={"scenario": "p3"},
            calibrate_method=CalibrationMethod.Distribution,
        )
        self.static_quant_test(
            model_fp_path,
            data_reader,
            activation_type=QuantType.QFLOAT8E4M3FN,
            weight_type=QuantType.QFLOAT8E4M3FN,
            extra_options={"scenario": "p3"},
            calibrate_method=CalibrationMethod.Distribution,
        )

    def test_quantize_matmul_e4m3fn_p3(self):
        self.quantize_matmul_e4m3fn_p3(onnx.TensorProto.FLOAT, 18, 8)

    @unittest.skip(reason="Too many bins for data range.")
    def test_quantize_matmul_e4m3fn_p3_f16(self):
        self.quantize_matmul_e4m3fn_p3(onnx.TensorProto.FLOAT16, 19, 9)

    def test_quantize_matmul_nd_weight_per_channel_dq_axis(self):
        # Regression test for issue #34512: for a MatMul weight of rank > 2 (e.g. [B, K, N]),
        # per-channel weight quantization must default to the output-channel axis N (the last
        # dimension) instead of axis 1, which is the reduction axis K for 3D weights.
        # Note: running such a QDQ model through ORT fuses it into QLinearMatMul, whose kernel
        # does not currently support 3D B tensors with per-channel scales (independent,
        # pre-existing limitation on both the old and the new axis). This test checks the
        # emitted graph only.
        def weight_dq_axis(model_path, weight_name):
            quantized_model = onnx.load(model_path)
            weight_dq = next(
                n for n in quantized_model.graph.node if n.op_type == "DequantizeLinear" and weight_name in n.input[0]
            )
            return next((attr.i for attr in weight_dq.attribute if attr.name == "axis"), None)

        with tempfile.TemporaryDirectory() as directory:
            # 3D weight [B=1, K=3, N=5]: K != N to catch axis mix-ups. Expected DQ axis = 2 (= N).
            weight_3d = np.arange(1.0, 16.0, dtype=np.float32).reshape(1, 3, 5) / 15.0
            model_3d = helper.make_model(
                helper.make_graph(
                    [helper.make_node("MatMul", ["input", "weight"], ["output"])],
                    "matmul_3d_weight",
                    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2, 3])],
                    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2, 5])],
                    [onnx.numpy_helper.from_array(weight_3d, "weight")],
                ),
                opset_imports=[helper.make_opsetid("", 19)],
                ir_version=9,
            )
            model_3d_fp32_path = str(Path(directory) / "model_3d.onnx")
            model_3d_qdq_path = str(Path(directory) / "model_3d_qdq.onnx")
            onnx.save(model_3d, model_3d_fp32_path)
            quantize_static(
                model_3d_fp32_path,
                model_3d_qdq_path,
                TestDataFeeds([{"input": np.ones((1, 2, 3), dtype=np.float32) * 0.5}]),
                quant_format=QuantFormat.QDQ,
                per_channel=True,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
            )
            self.assertEqual(weight_dq_axis(model_3d_qdq_path, "weight"), 2)
            quantized_model = onnx.load(model_3d_qdq_path)
            weight_scale = next(
                onnx.numpy_helper.to_array(init)
                for init in quantized_model.graph.initializer
                if "weight" in init.name and init.name.endswith("scale")
            )
            self.assertEqual(weight_scale.size, 5)

            # 2D weight [K=3, N=5] must keep axis=1 (backward compatibility).
            model_2d = helper.make_model(
                helper.make_graph(
                    [helper.make_node("MatMul", ["input", "weight"], ["output"])],
                    "matmul_2d_weight",
                    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3])],
                    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 5])],
                    [onnx.numpy_helper.from_array(weight_3d.reshape(3, 5), "weight")],
                ),
                opset_imports=[helper.make_opsetid("", 19)],
                ir_version=9,
            )
            model_2d_fp32_path = str(Path(directory) / "model_2d.onnx")
            model_2d_qdq_path = str(Path(directory) / "model_2d_qdq.onnx")
            onnx.save(model_2d, model_2d_fp32_path)
            quantize_static(
                model_2d_fp32_path,
                model_2d_qdq_path,
                TestDataFeeds([{"input": np.ones((2, 3), dtype=np.float32) * 0.5}]),
                quant_format=QuantFormat.QDQ,
                per_channel=True,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
            )
            self.assertEqual(weight_dq_axis(model_2d_qdq_path, "weight"), 1)

    def test_quantize_matmul_rank1_weight_keeps_per_tensor(self):
        # Regression test for the review of issue #34512: a rank-1 MatMul weight B=[K] must keep
        # the historical per-tensor default. The pre-fix default_axis=1 was out of bounds for
        # rank 1 (silently falling back to per-tensor), while a per-channel default valid for
        # rank 1 would emit K-element scales that the MatMulIntegerToFloat fusion rejects
        # ("MatmulInteger : b zero point is not valid").
        with tempfile.TemporaryDirectory() as directory:
            weight_1d = np.array([0.25, -0.5, 1.0], dtype=np.float32)
            model = helper.make_model(
                helper.make_graph(
                    [helper.make_node("MatMul", ["input", "weight"], ["output"])],
                    "matmul_rank1_weight",
                    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3])],
                    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2])],
                    [onnx.numpy_helper.from_array(weight_1d, "weight")],
                ),
                opset_imports=[helper.make_opsetid("", 19)],
                ir_version=9,
            )
            model_fp32_path = str(Path(directory) / "model.onnx")
            model_qdq_path = str(Path(directory) / "model_qdq.onnx")
            onnx.save(model, model_fp32_path)
            quantize_static(
                model_fp32_path,
                model_qdq_path,
                TestDataFeeds([{"input": np.eye(2, 3, dtype=np.float32) * 0.5}]),
                quant_format=QuantFormat.QDQ,
                per_channel=True,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                extra_options={"OpTypesToExcludeOutputQuantization": ["MatMul"]},
            )

            quantized_model = onnx.load(model_qdq_path)
            weight_scale = next(
                onnx.numpy_helper.to_array(init)
                for init in quantized_model.graph.initializer
                if "weight" in init.name and init.name.endswith("scale")
            )
            self.assertEqual(weight_scale.size, 1)

            # Exercise the default-optimization path (MatMulIntegerToFloat fusion).
            session = InferenceSession(model_qdq_path, providers=["CPUExecutionProvider"])
            reference = InferenceSession(model_fp32_path, providers=["CPUExecutionProvider"])
            feeds = [{"input": np.eye(2, 3, dtype=np.float32) * 0.5}]
            for feed in feeds:
                expected = reference.run(None, feed)[0]
                actual = session.run(None, feed)[0]
                assert_almost_equal(actual, expected, decimal=1)

    def test_quantize_matmul_left_weight_per_channel_dq_axis(self):
        # Regression test for the review of PR #34731 (issue #34512): when the initializer is
        # the LEFT operand (W @ x), the last axis is the reduction dim K, so the per-channel
        # axis must default to the second-to-last axis (-2), not -1. Reviewer's config:
        # W = [[[1024, -1024], [1, 1], [2, 2]]], x = ones((1, 2, 1)) -> fp32 [0, 2, 4];
        # the wrong axis=-1 gave [0, 0, 0]. The transposed graph (x^T @ W^T, weight on the
        # right, axis=-1) must produce the same numbers.
        def weight_dq_axis(model_path, weight_name):
            quantized_model = onnx.load(model_path)
            weight_dq = next(
                n for n in quantized_model.graph.node if n.op_type == "DequantizeLinear" and weight_name in n.input[0]
            )
            return next((attr.i for attr in weight_dq.attribute if attr.name == "axis"), None)

        def run_no_fusion(model_path, feeds):
            # Match the reviewer's protocol: disable graph optimizations so the QDQ graph is
            # not fused into QLinearMatMul (whose 3D per-channel support is a separate issue).
            options = SessionOptions()
            options.graph_optimization_level = GraphOptimizationLevel.ORT_DISABLE_ALL
            return InferenceSession(model_path, options, providers=["CPUExecutionProvider"]).run(None, feeds)[0]

        weight = np.array([[[1024.0, -1024.0], [1.0, 1.0], [2.0, 2.0]]], dtype=np.float32)  # [1, K=3, M=2]
        x = np.ones((1, 2, 1), dtype=np.float32)
        expected_fp32 = weight @ x  # [[0, 2, 4]]

        with tempfile.TemporaryDirectory() as directory:
            model_path = str(Path(directory) / "model.onnx")
            model_qdq_path = str(Path(directory) / "model_qdq.onnx")
            onnx.save(
                helper.make_model(
                    helper.make_graph(
                        [helper.make_node("MatMul", ["weight", "input"], ["output"])],
                        "matmul_left_weight",
                        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2, 1])],
                        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 1])],
                        [onnx.numpy_helper.from_array(weight, "weight")],
                    ),
                    opset_imports=[helper.make_opsetid("", 19)],
                    ir_version=9,
                ),
                model_path,
            )
            quantize_static(
                model_path,
                model_qdq_path,
                TestDataFeeds([{"input": x}]),
                quant_format=QuantFormat.QDQ,
                per_channel=True,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                extra_options={"OpTypesToExcludeOutputQuantization": ["MatMul"]},
            )
            # Left operand: per-channel axis = -2 (normalized to 1 for rank 3; the last axis is K).
            self.assertEqual(weight_dq_axis(model_qdq_path, "weight"), 1)
            scale = next(
                onnx.numpy_helper.to_array(init)
                for init in onnx.load(model_qdq_path).graph.initializer
                if "weight" in init.name and init.name.endswith("scale")
            )
            self.assertEqual(scale.size, 3)
            actual = run_no_fusion(model_qdq_path, {"input": x})
            assert_almost_equal(actual, expected_fp32, decimal=1)

            # Transposed graph: x^T @ W^T (weight on the right, axis=-1) must agree.
            weight_t = np.transpose(weight, (0, 2, 1)).copy()  # [1, 2, 3]
            x_t = np.transpose(x, (0, 2, 1)).copy()  # [1, 1, 2]
            model_t_path = str(Path(directory) / "model_t.onnx")
            model_t_qdq_path = str(Path(directory) / "model_t_qdq.onnx")
            onnx.save(
                helper.make_model(
                    helper.make_graph(
                        [helper.make_node("MatMul", ["input", "weight"], ["output"])],
                        "matmul_right_weight",
                        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 2])],
                        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 3])],
                        [onnx.numpy_helper.from_array(weight_t, "weight")],
                    ),
                    opset_imports=[helper.make_opsetid("", 19)],
                    ir_version=9,
                ),
                model_t_path,
            )
            quantize_static(
                model_t_path,
                model_t_qdq_path,
                TestDataFeeds([{"input": x_t}]),
                quant_format=QuantFormat.QDQ,
                per_channel=True,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                extra_options={"OpTypesToExcludeOutputQuantization": ["MatMul"]},
            )
            self.assertEqual(weight_dq_axis(model_t_qdq_path, "weight"), 2)  # -1 normalized for rank 3
            actual_t = run_no_fusion(model_t_qdq_path, {"input": x_t})
            assert_almost_equal(actual_t.reshape(expected_fp32.shape), expected_fp32, decimal=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
