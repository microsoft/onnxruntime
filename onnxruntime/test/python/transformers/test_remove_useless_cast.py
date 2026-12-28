# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See License.txt in the project root for
# license information.
# -------------------------------------------------------------------------
import sys
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

source_dir = Path(__file__).resolve().parents[3] / "python" / "tools" / "transformers"
if source_dir.is_dir():
    sys.path.insert(0, str(source_dir))
    from onnx_model import OnnxModel
else:
    from onnxruntime.transformers.onnx_model import OnnxModel


class TestRemoveUselessCast(unittest.TestCase):
    @staticmethod
    def _value(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [2])

    @staticmethod
    def _cast(input_name, output_name):
        return helper.make_node("Cast", [input_name], [output_name], to=TensorProto.FLOAT)

    def _check(self, nodes, outputs, *, initializer=False, expected_casts):
        graph = helper.make_graph(
            nodes,
            "cast_cleanup",
            [self._value("x")],
            [self._value(name) for name in outputs],
            [numpy_helper.from_array(np.array([1.5, -2], dtype=np.float32), "c")] if initializer else [],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        onnx.checker.check_model(model, full_check=True)
        feeds = {"x": np.array([1, 1], dtype=np.float32)}
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1

        def run():
            session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
            self.assertEqual([value.name for value in session.get_outputs()], outputs)
            return session.run(None, feeds)

        expected = run()
        OnnxModel(model).remove_useless_cast_nodes()
        onnx.checker.check_model(model, full_check=True)
        self.assertEqual([value.name for value in model.graph.output], outputs)
        self.assertEqual(sum(node.op_type == "Cast" for node in model.graph.node), expected_casts)
        actual = run()
        for before, after in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(before, after)

    def test_initializer_to_graph_output(self):
        self._check(
            [self._cast("c", "y"), helper.make_node("Add", ["x", "y"], ["z"])],
            ["y", "z"],
            initializer=True,
            expected_casts=1,
        )

    def test_graph_output_to_graph_output(self):
        self._check([helper.make_node("Neg", ["x"], ["y"]), self._cast("y", "z")], ["y", "z"], expected_casts=1)

    def test_graph_input_to_graph_output(self):
        self._check([self._cast("x", "y")], ["y"], expected_casts=1)

    def test_internal_value_to_graph_output(self):
        self._check([helper.make_node("Neg", ["x"], ["y"]), self._cast("y", "z")], ["z"], expected_casts=0)

    def test_shared_value_to_graph_output(self):
        self._check(
            [helper.make_node("Neg", ["x"], ["y"]), self._cast("y", "z"), helper.make_node("Abs", ["y"], ["w"])],
            ["z", "w"],
            expected_casts=1,
        )

    def test_internal_cast(self):
        self._check(
            [helper.make_node("Neg", ["x"], ["y"]), self._cast("y", "z"), helper.make_node("Abs", ["z"], ["w"])],
            ["w"],
            expected_casts=0,
        )

    def test_cast_chain(self):
        self._check(
            [helper.make_node("Neg", ["x"], ["y"]), self._cast("y", "z"), self._cast("z", "w")],
            ["w"],
            expected_casts=0,
        )


if __name__ == "__main__":
    unittest.main()
