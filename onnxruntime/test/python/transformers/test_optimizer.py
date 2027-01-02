#!/usr/bin/env python
# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------

# For live logging, use the following command:
#   pytest -o log_cli=true --log-cli-level=DEBUG test_optimizer.py

import unittest

from model_loader import get_fusion_test_model, get_test_data_path
from onnx import TensorProto, checker, helper, load_model
from parity_utilities import find_transformers_source

if find_transformers_source():
    from fusion_options import FusionOptions
    from onnx_model import OnnxModel
    from optimizer import optimize_model
else:
    from onnxruntime.transformers.fusion_options import FusionOptions
    from onnxruntime.transformers.onnx_model import OnnxModel
    from onnxruntime.transformers.optimizer import optimize_model

TEST_MODELS = {
    "bert_keras_0": (
        "models",
        "TFBertForSequenceClassification_1.onnx",
    ),  # bert_mrpc_tensorflow2.1_opset10
    "bert_keras_squad": (
        "models",
        "TFBertForQuestionAnswering.onnx",
    ),  # bert_squad_tensorflow2.1_keras2onnx_opset11
    "gpt2_past": ("models", "gpt2_past.onnx"),  # gpt2_pytorch1.5_opset11
    "gpt2_past_mask": ("FUSION", "gpt2_past_mask_one_layer.onnx"),
    "multiple_embed": ("FUSION", "embed_layer_norm_multiple.onnx"),
    "bert_tf2onnx_0": ("models", "bert_tf2onnx_0.onnx"),
}


def _get_test_model_path(name):
    sub_dir, file = TEST_MODELS[name]
    if sub_dir == "FUSION":
        return get_fusion_test_model(file)
    else:
        return get_test_data_path(sub_dir, file)


class TestModelOptimization(unittest.TestCase):
    def verify_node_count(self, onnx_model, expected_node_count, test_name):
        for op_type, count in expected_node_count.items():
            if len(onnx_model.get_nodes_by_op_type(op_type)) != count:
                print(f"Counters is not expected in test: {test_name}")
                for op, counter in expected_node_count.items():
                    print(f"{op}: {len(onnx_model.get_nodes_by_op_type(op))} expected={counter}")

                self.assertEqual(len(onnx_model.get_nodes_by_op_type(op_type)), count)

    def test_prune_graph_if_output_named_like_branch_output(self):
        # Merged decoders exported by Optimum use the same names for the outputs of If and of its branches.
        def make_branch(name, op_type):
            return helper.make_graph(
                [helper.make_node(op_type, ["x"], ["logits"])],
                name,
                [],
                [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 4])],
            )

        graph = helper.make_graph(
            [
                helper.make_node(
                    "If",
                    ["use_cache"],
                    ["logits"],
                    then_branch=make_branch("then", "Relu"),
                    else_branch=make_branch("else", "Neg"),
                ),
                helper.make_node("Abs", ["x"], ["unused"]),
            ],
            "graph",
            [
                helper.make_tensor_value_info("use_cache", TensorProto.BOOL, []),
                helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 4]),
            ],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 4])],
        )
        model = OnnxModel(helper.make_model(graph))

        model.prune_graph()

        self.assertEqual([node.op_type for node in model.model.graph.node], ["If"])
        self.assertEqual([i.name for i in model.model.graph.input], ["use_cache", "x"])

    def test_prune_graph_keeps_tensors_read_by_branches(self):
        def make_if(input_name, output_name):
            def make_branch(name, op_type):
                return helper.make_graph(
                    [helper.make_node(op_type, [input_name], [output_name])],
                    name,
                    [],
                    [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, ["batch", 4])],
                )

            return helper.make_node(
                "If",
                ["cond"],
                [output_name],
                then_branch=make_branch("then", "Identity"),
                else_branch=make_branch("else", "Neg"),
            )

        # The branches read "hidden" and "middle", which also have a consumer in the main graph that is pruned.
        graph = helper.make_graph(
            [
                helper.make_node("Abs", ["x"], ["hidden"]),
                helper.make_node("Identity", ["hidden"], ["unused_hidden"]),
                make_if("hidden", "middle"),
                helper.make_node("Identity", ["middle"], ["unused_middle"]),
                make_if("middle", "y"),
            ],
            "graph",
            [
                helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
                helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 4]),
            ],
            [
                helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 4]),
                helper.make_tensor_value_info("hidden", TensorProto.FLOAT, ["batch", 4]),
            ],
        )
        for outputs in (None, ["y"]):
            with self.subTest(outputs=outputs):
                model = OnnxModel(helper.make_model(graph))

                model.prune_graph(outputs)

                self.assertEqual([node.op_type for node in model.model.graph.node], ["Abs", "If", "If"])
                self.assertEqual([o.name for o in model.model.graph.output], outputs or ["y", "hidden"])
                checker.check_model(model.model)

    def test_prune_graph_removes_unused_if(self):
        # The branches read a tensor of their own, which may have the same name as the output of If.
        for local_name in ("hidden", "logits"):
            with self.subTest(local_name=local_name):

                def make_branch(name, op_type, local_name=local_name):
                    return helper.make_graph(
                        [
                            helper.make_node(op_type, ["y_abs"], [local_name]),
                            helper.make_node("Abs", [local_name], ["result"]),
                        ],
                        name,
                        [],
                        [helper.make_tensor_value_info("result", TensorProto.FLOAT, ["batch", 4])],
                    )

                graph = helper.make_graph(
                    [
                        helper.make_node("Identity", ["x"], ["keep"]),
                        helper.make_node("Abs", ["y"], ["y_abs"]),
                        helper.make_node(
                            "If",
                            ["cond"],
                            ["logits"],
                            then_branch=make_branch("then", "Relu"),
                            else_branch=make_branch("else", "Neg"),
                        ),
                    ],
                    "graph",
                    [
                        helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 4]),
                        helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 4]),
                        helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
                    ],
                    [
                        helper.make_tensor_value_info("keep", TensorProto.FLOAT, ["batch", 4]),
                        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 4]),
                    ],
                )
                model = OnnxModel(helper.make_model(graph))

                model.prune_graph(["keep"])

                self.assertEqual([node.op_type for node in model.model.graph.node], ["Identity"])
                self.assertEqual([i.name for i in model.model.graph.input], ["x"])
                checker.check_model(model.model)

    def test_prune_graph_keeps_tensors_read_by_nested_branches(self):
        def make_if(output_name, depth):
            def make_branch(name, op_type):
                if depth > 1:
                    nodes = [make_if(name, depth - 1)]
                else:
                    nodes = [
                        helper.make_node(op_type, ["hidden"], [name + "_local"]),
                        helper.make_node("Add", [name + "_local", "weight"], [name]),
                    ]
                return helper.make_graph(
                    nodes, name, [], [helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", 4])]
                )

            return helper.make_node(
                "If",
                ["cond"],
                [output_name],
                then_branch=make_branch(output_name + "_then", "Identity"),
                else_branch=make_branch(output_name + "_else", "Neg"),
            )

        # Only the innermost branches read "hidden" and "weight". An unused If that reads them too makes no difference.
        for depth in (1, 2, 3):
            for has_unused_if in (False, True):
                with self.subTest(depth=depth, has_unused_if=has_unused_if):
                    graph = helper.make_graph(
                        [
                            helper.make_node("Abs", ["x"], ["hidden"]),
                            *([make_if("unused", 1)] if has_unused_if else []),
                            make_if("y", depth),
                        ],
                        "graph",
                        [
                            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
                            helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 4]),
                        ],
                        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 4])],
                        [
                            helper.make_tensor("weight", TensorProto.FLOAT, [4], [1, 2, 3, 4]),
                            helper.make_tensor("unused_weight", TensorProto.FLOAT, [4], [1, 2, 3, 4]),
                        ],
                    )
                    model = OnnxModel(helper.make_model(graph))
                    checker.check_model(model.model)

                    model.prune_graph()

                    self.assertEqual([node.output[0] for node in model.model.graph.node], ["hidden", "y"])
                    self.assertEqual([i.name for i in model.model.graph.initializer], ["weight"])
                    checker.check_model(model.model)

    def test_gpt2_past(self):
        for enable_skip_layer_norm_fusion in [False, True]:
            input_path = _get_test_model_path("gpt2_past")

            options = FusionOptions("gpt2")
            options.enable_skip_layer_norm = enable_skip_layer_norm_fusion

            model = optimize_model(
                input_path,
                "gpt2",
                num_heads=2,
                hidden_size=4,
                optimization_options=options,
            )

            expected_node_count = {
                "EmbedLayerNormalization": 0,
                "Attention": 12,
                "Gelu": 0,
                "FastGelu": 12,
                "BiasGelu": 0,
                # First LayerNorm is never fused to SkipLayerNorm as it doesn't meet the requirements
                "LayerNormalization": 25 if not enable_skip_layer_norm_fusion else 1,
                "SkipLayerNormalization": 0 if not enable_skip_layer_norm_fusion else 24,
            }
            self.verify_node_count(model, expected_node_count, "test_gpt2_past")

    def test_gpt2_past_fp16(self):
        input_model_path = _get_test_model_path("gpt2_past")
        model = OnnxModel(load_model(input_model_path, format=None, load_external_data=True))
        model.convert_float_to_float16(keep_io_types=False, use_symbolic_shape_infer=False)
        for input in model.graph().input[1:]:
            self.assertEqual(input.type.tensor_type.elem_type, TensorProto.FLOAT16)
        for output in model.graph().output:
            self.assertEqual(output.type.tensor_type.elem_type, TensorProto.FLOAT16)

    def test_gpt2_past_mask(self):
        for enable_skip_layer_norm_fusion in [False, True]:
            input_path = _get_test_model_path("gpt2_past_mask")

            options = FusionOptions("gpt2")
            options.enable_skip_layer_norm = enable_skip_layer_norm_fusion

            model = optimize_model(
                input_path,
                "gpt2",
                num_heads=2,
                hidden_size=4,
                optimization_options=options,
            )

            expected_node_count = {
                "EmbedLayerNormalization": 1,
                "Attention": 1,
                "Gelu": 0,
                "FastGelu": 1,
                "BiasGelu": 0,
                "LayerNormalization": 1 if not enable_skip_layer_norm_fusion else 0,
                "SkipLayerNormalization": 0 if not enable_skip_layer_norm_fusion else 1,
            }
            self.verify_node_count(model, expected_node_count, "test_gpt2_past_mask")

    def test_multiple_embed(self):
        input_model_path = _get_test_model_path("multiple_embed")
        model = optimize_model(input_model_path, "bert", num_heads=2, hidden_size=4)
        expected_node_count = {
            "EmbedLayerNormalization": 2,
            "Attention": 2,
            "Gelu": 0,
            "FastGelu": 0,
            "BiasGelu": 0,
            "LayerNormalization": 0,
            "SkipLayerNormalization": 0,
        }
        self.verify_node_count(model, expected_node_count, "test_multiple_embed")

    def test_embed_layer_norm_fusion(self):
        onnx_files = []
        for i in [3, 8, 9]:
            onnx_files.append(f"embed_layer_norm_format{i}.onnx")
            onnx_files.append(f"embed_layer_norm_format{i}_opset13.onnx")
        onnx_files.append("embed_layer_norm_format3_no_cast.onnx")
        onnx_files.append("embed_layer_norm_format3_no_cast_opset13.onnx")

        options = FusionOptions("bert")
        options.use_raw_attention_mask(False)

        for file in onnx_files:
            input_model_path = get_fusion_test_model(file)
            model = optimize_model(input_model_path, "bert", optimization_options=options)
            expected_node_count = {
                "EmbedLayerNormalization": 1,
                "Attention": 1,
                "ReduceSum": 0,
            }
            self.verify_node_count(model, expected_node_count, file)


if __name__ == "__main__":
    unittest.main()
