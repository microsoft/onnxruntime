import os
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto
from op_test_utils import TestDataFeeds

import onnxruntime
from onnxruntime.quantization import QuantFormat, QuantizationMode, QuantType, quantize_static
from onnxruntime.quantization.calibrate import CalibrationMethod, TensorData, TensorsData
from onnxruntime.quantization.onnx_quantizer import ONNXQuantizer
from onnxruntime.quantization.quant_utils import add_infer_metadata

# QLinearConv / QGemm input indices of (x_scale, w_scale, bias).
_BIAS_INPUTS = {"QLinearConv": (1, 4, 8), "QGemm": (1, 4, 6)}
# x1 has a wider range than x0, so the two inputs get different scales.
_INPUT_RANGES = {"x0": 1.0, "x1": 8.0}
_CONV_INPUT_SHAPES = {"x0": [1, 4, 8, 8], "x1": [1, 4, 4, 4]}


class TestQOperatorSharedBias(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp_model_dir = tempfile.TemporaryDirectory(prefix="ort.qop.shared_bias_")
        cls._tmp_dir_path = cls._tmp_model_dir.name

    @classmethod
    def tearDownClass(cls):
        cls._tmp_model_dir.cleanup()

    def quantize(self, label, nodes, input_shapes, initializers, per_channel, feeds=None, **kwargs):
        """Quantizes a graph of `nodes` whose outputs are out0, out1, ... and returns the model paths and feeds."""
        graph = onnx.helper.make_graph(
            nodes,
            label,
            [onnx.helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in input_shapes.items()],
            [onnx.helper.make_tensor_value_info(f"out{i}", TensorProto.FLOAT, None) for i in range(len(nodes))],
            [onnx.numpy_helper.from_array(v, k) for k, v in initializers.items()],
        )
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
        float_path = os.path.join(self._tmp_dir_path, f"{label}_pc{per_channel}.float.onnx")
        qop_path = os.path.join(self._tmp_dir_path, f"{label}_pc{per_channel}.qop.onnx")
        onnx.save_model(onnx.shape_inference.infer_shapes(model), float_path)

        if feeds is None:
            rng = np.random.default_rng(1)
            feeds = [
                {n: (_INPUT_RANGES[n] * rng.standard_normal(s)).astype(np.float32) for n, s in input_shapes.items()}
                for _ in range(4)
            ]
        quantize_static(
            float_path,
            qop_path,
            TestDataFeeds(feeds),
            quant_format=QuantFormat.QOperator,
            per_channel=per_channel,
            **kwargs,
        )
        return float_path, qop_path, feeds

    def check_biases_decode_to_float_bias(self, qop_path, float_bias):
        """Each consumer's int32 bias times its own x_scale * w_scale must give back the float bias."""
        model = onnx.load_model(qop_path)
        inits = {i.name: onnx.numpy_helper.to_array(i) for i in model.graph.initializer}
        bias_names = {}
        for node in model.graph.node:
            if node.op_type in _BIAS_INPUTS:
                x_scale, w_scale, bias = (node.input[i] for i in _BIAS_INPUTS[node.op_type])
                step = inits[x_scale] * inits[w_scale]
                np.testing.assert_allclose(inits[bias] * step, float_bias, atol=np.max(step), err_msg=node.name)
                bias_names[node.name] = bias
        return bias_names

    def check_outputs_close(self, float_path, qop_path, feeds, output_names=None):
        float_sess = onnxruntime.InferenceSession(float_path, providers=["CPUExecutionProvider"])
        qop_sess = onnxruntime.InferenceSession(qop_path, providers=["CPUExecutionProvider"])
        expected_outputs = float_sess.run(output_names, feeds[0])
        for expected, actual in zip(expected_outputs, qop_sess.run(output_names, feeds[0]), strict=True):
            self.assertLess(np.abs(expected - actual).max() / np.abs(expected).max(), 0.05)

    @staticmethod
    def conv_nodes_sharing_weight_and_bias(conv_inputs):
        return [
            onnx.helper.make_node("Conv", [x, "W", "B"], [f"out{i}"], name=f"conv{i}", pads=[1, 1, 1, 1])
            for i, x in enumerate(conv_inputs)
        ]

    def test_quantize_static_gives_each_conv_its_own_bias_when_input_scales_differ(self):
        rng = np.random.default_rng(0)
        bias = rng.standard_normal(4).astype(np.float32)
        initializers = {"W": (0.2 * rng.standard_normal((4, 4, 3, 3))).astype(np.float32), "B": bias}
        nodes = self.conv_nodes_sharing_weight_and_bias(["x0", "x1"])
        for per_channel in (False, True):
            with self.subTest(per_channel=per_channel):
                float_path, qop_path, feeds = self.quantize(
                    "conv", nodes, _CONV_INPUT_SHAPES, initializers, per_channel
                )
                bias_names = self.check_biases_decode_to_float_bias(qop_path, bias)
                self.assertEqual(bias_names, {"conv0_quant": "B_quantized", "conv1_quant": "B_quantized_1"})
                self.check_outputs_close(float_path, qop_path, feeds)

    def test_quantize_static_gives_each_gemm_its_own_bias_when_input_scales_differ(self):
        rng = np.random.default_rng(0)
        bias = rng.standard_normal(4).astype(np.float32)
        initializers = {f"W{i}": (0.2 * rng.standard_normal((8, 4))).astype(np.float32) for i in range(2)}
        initializers["B"] = bias
        nodes = [onnx.helper.make_node("Gemm", [f"x{i}", f"W{i}", "B"], [f"out{i}"], name=f"gemm{i}") for i in range(2)]
        input_shapes = {"x0": [2, 8], "x1": [2, 8]}
        for per_channel in (False, True):
            with self.subTest(per_channel=per_channel):
                float_path, qop_path, feeds = self.quantize("gemm", nodes, input_shapes, initializers, per_channel)
                bias_names = self.check_biases_decode_to_float_bias(qop_path, bias)
                self.assertEqual(bias_names, {"gemm0_quant": "B_quantized", "gemm1_quant": "B_quantized_1"})
                self.check_outputs_close(float_path, qop_path, feeds)

    def test_quantize_static_supports_shared_2d_gemm_bias_with_uint8_weights(self):
        rng = np.random.default_rng(0)
        input_shapes = {"x0": [2, 8], "x1": [2, 8]}
        nodes = [onnx.helper.make_node("Gemm", [f"x{i}", f"W{i}", "B"], [f"out{i}"], name=f"gemm{i}") for i in range(2)]
        for rows in (1, 2):
            bias = rng.standard_normal((rows, 4)).astype(np.float32)
            initializers = {f"W{i}": (0.2 * rng.standard_normal((8, 4))).astype(np.float32) for i in range(2)}
            initializers["B"] = bias
            for per_channel in (False, True):
                with self.subTest(rows=rows, per_channel=per_channel):
                    float_path, qop_path, feeds = self.quantize(
                        f"gemm_2d_{rows}",
                        nodes,
                        input_shapes,
                        initializers,
                        per_channel,
                        activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QUInt8,
                    )
                    self.check_biases_decode_to_float_bias(qop_path, bias)
                    self.check_outputs_close(float_path, qop_path, feeds)

    def test_quantize_static_keeps_first_bias_when_a_copy_would_need_another_shape(self):
        # Per channel, W1 has four scales, but the shared bias has one element.
        rng = np.random.default_rng(0)
        initializers = {
            "W0": (0.2 * rng.standard_normal((8, 1))).astype(np.float32),
            "W1": (0.2 * rng.standard_normal((8, 4))).astype(np.float32),
            "B": np.array([0.001], np.float32),
        }
        for beta in (0.0, 1.0):
            nodes = [
                onnx.helper.make_node("Gemm", ["x0", "W0", "B"], ["out0"], name="gemm0"),
                onnx.helper.make_node("Gemm", ["x1", "W1", "B"], ["out1"], name="gemm1", beta=beta),
            ]
            with self.subTest(beta=beta):
                _, qop_path, _ = self.quantize(
                    f"gemm_shape_{beta}", nodes, {"x0": [2, 8], "x1": [2, 8]}, initializers, True
                )
                gemms = [n for n in onnx.load_model(qop_path).graph.node if n.op_type == "QGemm"]
                self.assertEqual([n.input[6] for n in gemms], ["B_quantized", "B_quantized"])

    def test_quantize_static_keeps_first_bias_when_later_gemm_has_beta(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((2, 8)).astype(np.float32)
        initializers = {
            "W": (0.2 * rng.standard_normal((8, 4))).astype(np.float32),
            "B": rng.standard_normal(4).astype(np.float32),
        }
        for betas in ((2.0, 0.5), (1.0, 0.5)):
            nodes = [
                onnx.helper.make_node("Gemm", [f"x{i}", "W", "B"], [f"out{i}"], name=f"gemm{i}", beta=beta)
                for i, beta in enumerate(betas)
            ]
            with self.subTest(betas=betas):
                _, qop_path, _ = self.quantize(
                    f"gemm_beta_{betas[0]}",
                    nodes,
                    {"x0": [2, 8], "x1": [2, 8]},
                    initializers,
                    False,
                    [{"x0": data, "x1": data}],
                )
                gemms = [n for n in onnx.load_model(qop_path).graph.node if n.op_type == "QGemm"]
                self.assertEqual([n.input[6] for n in gemms], ["B_quantized", "B_quantized"])

    def test_quantize_static_avoids_existing_names_for_the_copy(self):
        rng = np.random.default_rng(0)
        bias = rng.standard_normal(4).astype(np.float32)
        initializers = {"W": (0.2 * rng.standard_normal((4, 4, 3, 3))).astype(np.float32), "B": bias}
        for suffix in ("", "_scale", "_zero_point"):
            with self.subTest(suffix=suffix):
                nodes = self.conv_nodes_sharing_weight_and_bias(["x0", "x1"])
                taken = f"B_quantized_1{suffix}"
                nodes.append(onnx.helper.make_node("Identity", [taken], ["out2"], name="identity"))
                shapes = {**_CONV_INPUT_SHAPES, taken: [1]}
                rng_feeds = np.random.default_rng(1)
                feeds = [
                    {
                        n: (_INPUT_RANGES.get(n, 1.0) * rng_feeds.standard_normal(s)).astype(np.float32)
                        for n, s in shapes.items()
                    }
                    for _ in range(4)
                ]
                float_path, qop_path, _ = self.quantize(f"clash{suffix}", nodes, shapes, initializers, False, feeds)
                bias_names = self.check_biases_decode_to_float_bias(qop_path, bias)
                self.assertEqual(bias_names, {"conv0_quant": "B_quantized", "conv1_quant": "B_quantized_2"})
                self.check_outputs_close(float_path, qop_path, feeds)

    def quantize_if_with_shared_bias(self, label, later_inputs, transposed=None):
        """Quantizes a graph with an If whose then branch has two Conv sharing a bias, and returns their bias names.

        The second Conv reads `later_inputs`. `transposed` names a parent tensor that the branch transposes to "t" first.
        """
        rng = np.random.default_rng(0)
        shape = [1, 4, 4, 4]

        def initializer(name, dims, scale=0.2):
            return onnx.numpy_helper.from_array((scale * rng.standard_normal(dims)).astype(np.float32), name)

        def value_infos(names):
            return [onnx.helper.make_tensor_value_info(n, TensorProto.FLOAT, shape) for n in names]

        def conv(inputs, output):
            return onnx.helper.make_node("Conv", inputs, [output], name=f"conv_{output}", pads=[1, 1, 1, 1])

        then_nodes = [conv(["x0", "W0", "B"], "then0"), conv([*later_inputs, "B"], "then1")]
        if transposed:
            then_nodes.insert(0, onnx.helper.make_node("Transpose", [transposed], ["t"], name="t", perm=[0, 1, 3, 2]))
        then_initializers = [initializer("W0", (4, 4, 3, 3)), initializer("W1", (4, 4, 3, 3)), initializer("B", 4, 1.0)]
        then_graph = onnx.helper.make_graph(then_nodes, "then", [], value_infos(["then0", "then1"]), then_initializers)
        else_nodes = [onnx.helper.make_node("Identity", [f"x{i}"], [f"else{i}"]) for i in range(2)]
        else_graph = onnx.helper.make_graph(else_nodes, "else", [], value_infos(["else0", "else1"]))
        if_node = onnx.helper.make_node(
            "If", ["cond"], ["out0", "out1"], name="if", then_branch=then_graph, else_branch=else_graph
        )
        graph = onnx.helper.make_graph(
            [conv(["x0", "W_parent"], "out2"), conv(["x1", "W_parent"], "out3"), if_node],
            label,
            [onnx.helper.make_tensor_value_info("cond", TensorProto.BOOL, []), *value_infos(["x0", "x1"])],
            value_infos(["out0", "out1", "out2", "out3"]),
            [initializer("W_parent", (4, 4, 3, 3)), initializer("K_parent", shape, 8.0)],
        )
        model = onnx.shape_inference.infer_shapes(
            onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
        )
        add_infer_metadata(model)
        # Calibration does not reach tensors inside a subgraph, so the ranges are given here.
        ranges = {"x0": 4, "x1": 32, "t": 32, "then0": 8, "then1": 40, "else0": 4, "else1": 32}
        ranges.update({"out0": 8, "out1": 40, "out2": 8, "out3": 40})
        tensors_range = TensorsData(
            CalibrationMethod.MinMax,
            {n: TensorData(lowest=np.float32(-r), highest=np.float32(r)) for n, r in ranges.items()},
        )
        quantizer = ONNXQuantizer(
            model,
            False,
            False,
            QuantizationMode.QLinearOps,
            True,
            QuantType.QInt8,
            QuantType.QInt8,
            tensors_range,
            [],
            [],
            ["Conv", "Transpose"],
            {"EnableSubgraph": True},
        )
        quantizer.quantize_model()
        qop_path = os.path.join(self._tmp_dir_path, f"{label}.qop.onnx")
        onnx.save_model(quantizer.model.model, qop_path)
        session = onnxruntime.InferenceSession(qop_path, providers=["CPUExecutionProvider"])
        x = np.ones(shape, np.float32)
        session.run(None, {"cond": np.array(True), "x0": x, "x1": x})
        if_node = next(n for n in quantizer.model.model.graph.node if n.op_type == "If")
        then_branch = next(a.g for a in if_node.attribute if a.name == "then_branch")
        return [n.input[8] for n in then_branch.node if n.op_type == "QLinearConv"]

    def test_quantizer_keeps_first_bias_when_a_scale_is_in_the_parent_graph(self):
        cases = {
            "weight": (["x1", "W_parent"], None),
            "transposed_weight": (["x1", "t"], "W_parent"),
            "transposed_input": (["t", "W1"], "x1"),
            "constant_input": (["K_parent", "W1"], None),
        }
        for label, (later_inputs, transposed) in cases.items():
            with self.subTest(case=label):
                bias_names = self.quantize_if_with_shared_bias(label, later_inputs, transposed)
                self.assertEqual(bias_names, ["B_quantized", "B_quantized"])

    def test_quantizer_gives_each_conv_its_own_bias_in_a_subgraph(self):
        bias_names = self.quantize_if_with_shared_bias("own_bias", ["x1", "W1"])
        self.assertEqual(bias_names, ["B_quantized", "B_quantized_1"])

    def test_quantize_static_shares_bias_when_input_scales_match(self):
        rng = np.random.default_rng(0)
        bias = rng.standard_normal(4).astype(np.float32)
        initializers = {"W": (0.2 * rng.standard_normal((4, 4, 3, 3))).astype(np.float32), "B": bias}
        nodes = self.conv_nodes_sharing_weight_and_bias(["x0", "x1", "x0"])
        _, qop_path, _ = self.quantize("conv_reuse", nodes, _CONV_INPUT_SHAPES, initializers, False)
        bias_names = self.check_biases_decode_to_float_bias(qop_path, bias)
        expected = {"conv0_quant": "B_quantized", "conv1_quant": "B_quantized_1", "conv2_quant": "B_quantized"}
        self.assertEqual(bias_names, expected)
        int32_inits = {i.name for i in onnx.load_model(qop_path).graph.initializer if i.data_type == TensorProto.INT32}
        self.assertEqual(int32_inits, {"B_quantized", "B_quantized_1"})

    def test_quantize_static_keeps_first_bias_when_later_consumer_needs_larger_weight_scale(self):
        # With this tiny weight, the int32 bias for x1 fits only after the weight scale is raised.
        data = {n: np.array([-r, 0, r], np.float32).reshape(1, 1, 1, 3) for n, r in (("x8", 8), ("x1", 1), ("x1b", 1))}
        initializers = {
            "W": np.array([1e-7, -1e-7], np.float32).reshape(2, 1, 1, 1),
            "B": np.array([1, 0.25], np.float32),
        }
        for label, inputs in {"later_needs_larger_scale": ["x8", "x1"], "equal_scales": ["x1", "x1b"]}.items():
            nodes = self.conv_nodes_sharing_weight_and_bias(inputs)
            feeds = [{x: data[x] for x in inputs}]
            for per_channel in (False, True):
                with self.subTest(case=label, per_channel=per_channel):
                    float_path, qop_path, _ = self.quantize(
                        label, nodes, {x: [1, 1, 1, 3] for x in inputs}, initializers, per_channel, feeds
                    )
                    model = onnx.load_model(qop_path)
                    self.assertEqual(
                        {n.input[8] for n in model.graph.node if n.op_type == "QLinearConv"}, {"B_quantized"}
                    )
                    checked_outputs = ["out0"] if label == "later_needs_larger_scale" else None
                    self.check_outputs_close(float_path, qop_path, feeds, checked_outputs)


if __name__ == "__main__":
    unittest.main()
