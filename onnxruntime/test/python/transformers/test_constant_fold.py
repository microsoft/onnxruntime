# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------

import os
import unittest

import numpy as np
import onnx
from bert_model_generator import float_tensor
from onnx import TensorProto, helper, numpy_helper
from parity_utilities import find_transformers_source

import onnxruntime

if find_transformers_source():
    from fusion_constant_fold import FusionConstantFold
    from fusion_options import FusionOptions
    from onnx_model import OnnxModel
    from optimizer import optimize_model
else:
    from onnxruntime.transformers.fusion_constant_fold import FusionConstantFold
    from onnxruntime.transformers.fusion_options import FusionOptions
    from onnxruntime.transformers.onnx_model import OnnxModel
    from onnxruntime.transformers.optimizer import optimize_model


class TestConstantFoldFusion(unittest.TestCase):
    def setUp(self):
        self.hidden_size = 4
        self.inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch_size", self.hidden_size])]
        self.outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch_size", self.hidden_size])]

    def verify_fusion(self, expected_model_path, original_model_path):
        expected_model = OnnxModel(onnx.load(expected_model_path))
        expected_model.topological_sort(is_deterministic=True)

        options = FusionOptions("")
        optimized_model = optimize_model(original_model_path, optimization_options=options, opt_level=0)
        optimized_model.topological_sort(is_deterministic=True)

        nodes = optimized_model.model.graph.node
        self.assertEqual(len(nodes), len(expected_model.model.graph.node))

        for i in range(len(nodes)):
            self.assertEqual(nodes[i], expected_model.model.graph.node[i])

        for expected_initializer in expected_model.model.graph.initializer:
            self.assertTrue(
                OnnxModel.has_same_value(
                    optimized_model.get_initializer(expected_initializer.name), expected_initializer
                )
            )

    def tearDown(self):
        names = [
            "test_folding_initializer_data_original",
            "test_folding_initializer_data_expected",
            "test_folding_transpose_transpose_original",
            "test_folding_transpose_transpose_expected",
        ]
        for name in names:
            path = os.path.join(os.path.dirname(__file__), f"{name}.onnx")
            if os.path.exists(path):
                os.remove(path)

    def make_model(self, name, nodes, initializers):
        graph = helper.make_graph(nodes, "graph", self.inputs, self.outputs, initializers)
        opsetid = helper.make_opsetid("ai.onnx", min(onnx.defs.onnx_opset_version(), 16))
        model = helper.make_model(graph, opset_imports=(opsetid,))
        onnx.save_model(model, os.path.join(os.path.dirname(__file__), f"{name}.onnx"))

    def test_folding_initializer_data(self):
        # Create original model
        initializers = [float_tensor("w", [self.hidden_size, self.hidden_size], random=True)]
        nodes = [
            helper.make_node("Transpose", inputs=["w"], outputs=["w.T"], name="Transpose_0", perm=[1, 0]),
            helper.make_node("MatMul", inputs=["x", "w.T"], outputs=["y"], name="MatMul_0"),
        ]
        original_name = "test_folding_initializer_data_original"
        self.make_model(original_name, nodes, initializers)

        # Create expected model
        data = numpy_helper.to_array(initializers[0])
        data = data.T
        initializers = [
            helper.make_tensor("w", initializers[0].data_type, dims=[data.shape[0], data.shape[1]], vals=data)
        ]
        nodes = [
            helper.make_node("MatMul", inputs=["x", "w"], outputs=["y"], name="MatMul_0"),
        ]
        expected_name = "test_folding_initializer_data_expected"
        self.make_model(expected_name, nodes, initializers)

        # Compare models
        self.verify_fusion(
            os.path.join(os.path.dirname(__file__), f"{expected_name}.onnx"),
            os.path.join(os.path.dirname(__file__), f"{original_name}.onnx"),
        )

    def test_folding_transpose_transpose(self):
        # Create original model
        initializers = [helper.make_tensor("unit_offset", TensorProto.FLOAT, dims=[1], vals=[1.0])]
        nodes = [
            helper.make_node("Transpose", inputs=["x"], outputs=["x.T"], name="Transpose_0", perm=[0, 1]),
            helper.make_node("Transpose", inputs=["x.T"], outputs=["x.T.T"], name="Transpose_1", perm=[0, 1]),
            helper.make_node("Add", inputs=["x.T.T", "unit_offset"], outputs=["y"], name="Add_0"),
        ]
        original_name = "test_folding_transpose_transpose_original"
        self.make_model(original_name, nodes, initializers)

        # Create expected model
        nodes = [
            helper.make_node("Add", inputs=["x", "unit_offset"], outputs=["y"], name="Add_0"),
        ]
        expected_name = "test_folding_transpose_transpose_expected"
        self.make_model(expected_name, nodes, initializers)

        # Compare models
        self.verify_fusion(
            os.path.join(os.path.dirname(__file__), f"{expected_name}.onnx"),
            os.path.join(os.path.dirname(__file__), f"{original_name}.onnx"),
        )

    def verify_outputs(self, nodes, input_shape, output_shapes, expected_transposes, initializers=()):
        inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape)]
        outputs = [helper.make_tensor_value_info(k, TensorProto.FLOAT, v) for k, v in output_shapes.items()]
        graph = helper.make_graph(nodes, "graph", inputs, outputs, initializers)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)], ir_version=8)
        feed = {"x": np.random.default_rng(0).random(input_shape, dtype=np.float32)}

        def run():
            session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
            return session.run(None, feed)

        expected = run()
        fusion_model = OnnxModel(model)
        FusionConstantFold(fusion_model).apply()
        fusion_model.topological_sort()
        actual = run()

        for expected_output, actual_output in zip(expected, actual, strict=True):
            np.testing.assert_allclose(actual_output, expected_output, rtol=1e-5)
        self.assertEqual(len(fusion_model.get_nodes_by_op_type("Transpose")), expected_transposes)

    def test_fuse_transpose_transpose_preserves_outputs(self):
        for perm_a, perm_b, output_shape, expected_transposes in (
            ([0, 2, 3, 1], [0, 2, 3, 1], [2, 5, 3, 4], 2),  # same perm, but not the inverse
            ([0, 2, 3, 1], [0, 3, 1, 2], [2, 3, 4, 5], 0),
            ([0, 1, 3, 2], [0, 1, 3, 2], [2, 3, 4, 5], 0),
            (None, None, [2, 3, 4, 5], 0),
            (None, [3, 2, 1, 0], [2, 3, 4, 5], 0),
            ([0, 1, 3, 2], None, [4, 5, 3, 2], 2),
        ):
            with self.subTest(perm_a=perm_a, perm_b=perm_b):
                nodes = [
                    helper.make_node("Transpose", ["x"], ["a"], "Transpose_0", perm=perm_a),
                    helper.make_node("Transpose", ["a"], ["b"], "Transpose_1", perm=perm_b),
                    helper.make_node("Neg", ["b"], ["y"], "Neg_0"),
                ]
                self.verify_outputs(nodes, [2, 3, 4, 5], {"y": output_shape}, expected_transposes)

    def test_fuse_transpose_transpose_scalar(self):
        # helper.make_node drops the type of an empty list, so set it explicitly
        for perm_a, perm_b in ((None, []), ([], None), ([], [])):
            with self.subTest(perm_a=perm_a, perm_b=perm_b):
                nodes = [
                    helper.make_node("Transpose", ["x"], ["a"], "Transpose_0"),
                    helper.make_node("Transpose", ["a"], ["b"], "Transpose_1"),
                    helper.make_node("Neg", ["b"], ["y"], "Neg_0"),
                ]
                for node, perm in zip(nodes, (perm_a, perm_b), strict=False):
                    if perm is not None:
                        node.attribute.append(helper.make_attribute("perm", perm, attr_type=onnx.AttributeProto.INTS))
                self.verify_outputs(nodes, [], {"y": []}, 0)

    def test_fuse_transpose_transpose_keeps_parent_when_used_elsewhere(self):
        nodes = [
            helper.make_node("Transpose", ["x"], ["a"], "Transpose_0", perm=[1, 0]),
            helper.make_node("Transpose", ["a"], ["b"], "Transpose_1", perm=[1, 0]),
            helper.make_node("Neg", ["b"], ["y"], "Neg_0"),
            helper.make_node("Abs", ["a"], ["z"], "Abs_0"),
        ]
        self.verify_outputs(nodes, [2, 3], {"y": [2, 3], "z": [3, 2]}, 1)
        self.verify_outputs(nodes[:3], [2, 3], {"y": [2, 3], "a": [3, 2]}, 1)
        self.verify_outputs(nodes[:2], [2, 3], {"b": [2, 3]}, 2)

    def test_fuse_initializer_preserves_outputs(self):
        weight = [float_tensor("w", [4, 4], random=True)]
        for perm, trans_b, expected_transposes in (([1, 0], 0, 0), ([1, 0], 1, 0), (None, 1, 0), ([0, 1], 0, 1)):
            with self.subTest(perm=perm, trans_b=trans_b):
                nodes = [
                    helper.make_node("Transpose", ["w"], ["w.T"], "Transpose_0", perm=perm),
                    helper.make_node("Gemm", ["x", "w.T"], ["y"], "Gemm_0", transB=trans_b),
                ]
                self.verify_outputs(nodes, [2, 4], {"y": [2, 4]}, expected_transposes, weight)

    def test_fuse_initializer_preserves_outputs_when_shared(self):
        nodes = [
            helper.make_node("Transpose", ["w"], ["w.T0"], "Transpose_0", perm=[1, 0]),
            helper.make_node("Transpose", ["w"], ["w.T1"], "Transpose_1", perm=[1, 0]),
            helper.make_node("MatMul", ["x", "w.T0"], ["y"], "MatMul_0"),
            helper.make_node("MatMul", ["x", "w.T1"], ["z"], "MatMul_1"),
        ]
        weight = [float_tensor("w", [4, 4], random=True)]
        self.verify_outputs(nodes, [2, 4], {"y": [2, 4], "z": [2, 4]}, 2, weight)


if __name__ == "__main__":
    unittest.main()
