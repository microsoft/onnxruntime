# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

import unittest

import onnx
from onnx import TensorProto, helper
from parity_utilities import find_transformers_source

if find_transformers_source():
    from onnx_model import OnnxModel
else:
    from onnxruntime.transformers.onnx_model import OnnxModel


def _output(name):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, [2])


def _branch(name):
    def leaf(op):
        output = f"{name}_{op}"
        node = helper.make_node(op, ["w"], [output])
        return helper.make_graph([node], output, [], [_output(output)])

    inner = helper.make_node("If", ["cond"], [name], then_branch=leaf("Abs"), else_branch=leaf("Neg"))
    return helper.make_graph([inner], name, [], [_output(name)])


class TestNestedGraphInputs(unittest.TestCase):
    def test_update_graph_keeps_initializer_used_only_in_nested_if(self):
        cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
        node = helper.make_node("If", ["cond"], ["y"], then_branch=_branch("a"), else_branch=_branch("b"))
        weights = helper.make_tensor("w", TensorProto.FLOAT, [2], [-3, 4])
        unused = helper.make_tensor("unused", TensorProto.FLOAT, [2], [1, 2])
        graph = helper.make_graph([], "main", [cond], [_output("y")], [weights, unused])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        optimizer = OnnxModel(model)
        optimizer.nodes()  # Populate the graph cache before adding the branches.
        optimizer.add_node(node)
        onnx.checker.check_model(model, full_check=True)

        optimizer.update_graph()

        self.assertEqual([tensor.name for tensor in model.graph.initializer], ["w"])
        onnx.checker.check_model(model, full_check=True)
