# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os

import numpy

# -*- coding: UTF-8 -*-
import onnx
from onnx import AttributeProto, GraphProto, TensorProto, helper, numpy_helper  # noqa: F401

if os.path.exists(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "python",
        "tools",
        "symbolic_shape_infer.py",
    )
):
    # Allow running this test script without installing onnxruntime package.
    import sys

    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "python", "tools"))
    from symbolic_shape_infer import SymbolicShapeInference
else:
    from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

import unittest


def unique_element(lst):
    assert len(lst) == 1
    return lst[0]


skipped_models = ["SSD-MobilenetV1", "SSD-int8", "Inception-1-int8"]


class TestSymbolicShapeInference(unittest.TestCase):
    def test_shape_preserving_hyper_connection_ops(self):
        cases = {
            "BranchwiseRMSNorm": (
                ["input"],
                [helper.make_tensor_value_info("input", TensorProto.FLOAT16, ["batch", "sequence", "hidden"])],
            ),
            "HyperConnectionPostMix": (
                ["input", "block_output", "post_mix"],
                [
                    helper.make_tensor_value_info("input", TensorProto.FLOAT16, ["batch", "sequence", "hidden"]),
                    helper.make_tensor_value_info("block_output", TensorProto.FLOAT16, ["batch", "hidden"]),
                    helper.make_tensor_value_info("post_mix", TensorProto.FLOAT16, ["batch", "sequence"]),
                ],
            ),
            "ScaledSiLU": (
                ["input"],
                [helper.make_tensor_value_info("input", TensorProto.FLOAT16, ["batch", "sequence", "hidden"])],
            ),
        }
        for op_type, (node_inputs, graph_inputs) in cases.items():
            with self.subTest(op_type=op_type):
                graph = helper.make_graph(
                    [helper.make_node(op_type, node_inputs, ["output"], domain="com.microsoft")],
                    op_type,
                    graph_inputs,
                    [helper.make_tensor_value_info("output", TensorProto.FLOAT16, None)],
                )
                model = helper.make_model(
                    graph,
                    opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
                )
                inferred = SymbolicShapeInference.infer_shapes(
                    model, auto_merge=True, int_max=100000, guess_output_rank=False
                )
                output = inferred.graph.output[0].type.tensor_type
                self.assertEqual(output.elem_type, TensorProto.FLOAT16)
                self.assertEqual(
                    [dimension.dim_param for dimension in output.shape.dim],
                    ["batch", "sequence", "hidden"],
                )

    def test_hyper_connection_pre_mix(self):
        for flattened in (False, True):
            with self.subTest(flattened=flattened):
                input_shape = ["batch", 64] if flattened else ["batch", 4, "hidden"]
                attributes = {"num_branches": 4} if flattened else {}
                graph = helper.make_graph(
                    [
                        helper.make_node(
                            "HyperConnectionPreMix",
                            ["streams", "pre_mix"],
                            ["output"],
                            domain="com.microsoft",
                            **attributes,
                        )
                    ],
                    "hyper_connection_pre_mix",
                    [
                        helper.make_tensor_value_info("streams", TensorProto.FLOAT, input_shape),
                        helper.make_tensor_value_info("pre_mix", TensorProto.FLOAT, ["batch", 4]),
                    ],
                    [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
                )
                model = helper.make_model(
                    graph,
                    opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
                )
                inferred = SymbolicShapeInference.infer_shapes(
                    model, auto_merge=True, int_max=100000, guess_output_rank=False
                )
                dimensions = inferred.graph.output[0].type.tensor_type.shape.dim
                if flattened:
                    self.assertEqual(dimensions[0].dim_param, "batch")
                    self.assertEqual(dimensions[1].dim_value, 16)
                else:
                    self.assertEqual([dimension.dim_param for dimension in dimensions], ["batch", "hidden"])

    def test_hyper_connection_low_rank_mix(self):
        cases = [
            ([16], [8], [2]),
            (["batch", 16], ["batch", 8], ["batch", 2]),
            (["batch", "sequence", 16], ["batch", "sequence", 8], ["batch", "sequence", 2]),
            (["batch", "width"], ["batch", "width/2"], ["batch", 2]),
        ]
        for elem_type in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.BFLOAT16):
            for input_shape, pre_shape, gate_shape in cases:
                for streams_output in (None, "streams_out", ""):
                    with self.subTest(elem_type=elem_type, input_shape=input_shape, streams_output=streams_output):
                        outputs = ["pre_output", "post_gate"]
                        expected_shapes = [pre_shape, gate_shape]
                        if streams_output is not None:
                            outputs.append(streams_output)
                        if streams_output:
                            expected_shapes.append(input_shape)
                        graph = helper.make_graph(
                            [
                                helper.make_node(
                                    "HyperConnectionLowRankMix",
                                    ["streams", "norm_scale", "down_weight", "up_weight", "inject_weight"],
                                    outputs,
                                    domain="com.microsoft",
                                    num_branches=2,
                                )
                            ],
                            "hyper_connection_low_rank_mix",
                            [
                                helper.make_tensor_value_info("streams", elem_type, input_shape),
                                helper.make_tensor_value_info("norm_scale", elem_type, [16]),
                                helper.make_tensor_value_info("down_weight", elem_type, [16, 8]),
                                helper.make_tensor_value_info("up_weight", elem_type, [8, 16]),
                                helper.make_tensor_value_info("inject_weight", elem_type, [16, 2]),
                            ],
                            [helper.make_empty_tensor_value_info(name) for name in outputs if name],
                        )
                        model = helper.make_model(
                            graph,
                            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
                        )
                        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
                        self.assertEqual(len(inferred.graph.output), len(expected_shapes))
                        for output, expected_shape in zip(inferred.graph.output, expected_shapes, strict=True):
                            tensor_type = output.type.tensor_type
                            self.assertEqual(tensor_type.elem_type, elem_type)
                            self.assertEqual(
                                [
                                    dim.dim_param if dim.HasField("dim_param") else dim.dim_value
                                    for dim in tensor_type.shape.dim
                                ],
                                expected_shape,
                            )

    def test_hyper_connection_low_rank_mix_invalid_stream_shape(self):
        cases = [
            ([16], None, "num_branches must be positive"),
            ([16], 0, "num_branches must be positive"),
            ([16], -2, "num_branches must be positive"),
            ([], 2, "flattened streams must have rank at least 1"),
            ([0], 2, "flattened stream width must be positive and divisible by num_branches"),
            ([15], 2, "flattened stream width must be positive and divisible by num_branches"),
        ]
        for input_shape, branches, error in cases:
            with self.subTest(input_shape=input_shape, branches=branches):
                attributes = {} if branches is None else {"num_branches": branches}
                graph = helper.make_graph(
                    [
                        helper.make_node(
                            "HyperConnectionLowRankMix",
                            ["streams", "norm_scale", "down_weight", "up_weight", "inject_weight"],
                            ["pre_output", "post_gate"],
                            domain="com.microsoft",
                            **attributes,
                        )
                    ],
                    "hyper_connection_low_rank_mix_invalid",
                    [
                        helper.make_tensor_value_info("streams", TensorProto.FLOAT, input_shape),
                        helper.make_tensor_value_info("norm_scale", TensorProto.FLOAT, [16]),
                        helper.make_tensor_value_info("down_weight", TensorProto.FLOAT, [16, 8]),
                        helper.make_tensor_value_info("up_weight", TensorProto.FLOAT, [8, 16]),
                        helper.make_tensor_value_info("inject_weight", TensorProto.FLOAT, [16, 2]),
                    ],
                    [
                        helper.make_tensor_value_info(name, TensorProto.FLOAT, None)
                        for name in ("pre_output", "post_gate")
                    ],
                )
                model = helper.make_model(
                    graph,
                    opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
                )
                with self.assertRaisesRegex(AssertionError, error):
                    SymbolicShapeInference.infer_shapes(model, auto_merge=True)

    def test_hyper_connection_pre_mix_invalid_stream_shape(self):
        cases = [
            ("non_positive_branches", [10], -1, "num_branches must be positive"),
            ("flattened_scalar", [], 4, "flattened streams must have rank at least 1"),
            ("non_divisible_width", [10], 4, "flattened stream width must be positive and divisible by num_branches"),
            ("grouped_rank_one", [10], None, "grouped streams must have rank at least 2"),
        ]
        for name, input_shape, num_branches, error in cases:
            with self.subTest(name=name):
                attributes = {} if num_branches is None else {"num_branches": num_branches}
                graph = helper.make_graph(
                    [
                        helper.make_node(
                            "HyperConnectionPreMix",
                            ["streams", "pre_mix"],
                            ["output"],
                            domain="com.microsoft",
                            **attributes,
                        )
                    ],
                    "invalid_hyper_connection_pre_mix",
                    [
                        helper.make_tensor_value_info("streams", TensorProto.FLOAT, input_shape),
                        helper.make_tensor_value_info("pre_mix", TensorProto.FLOAT, [4]),
                    ],
                    [helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
                )
                model = helper.make_model(
                    graph,
                    opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
                )
                with self.assertRaisesRegex(AssertionError, error):
                    SymbolicShapeInference.infer_shapes(model, auto_merge=True, int_max=100000, guess_output_rank=False)

    def test_symbolic_shape_infer(self):
        from pathlib import Path  # noqa: PLC0415

        cwd = os.getcwd()
        test_model_dir = os.path.join(cwd, "..", "models")
        for filename in Path(test_model_dir).rglob("*.onnx"):
            if filename.name.startswith("."):
                continue  # skip some bad model files

            # https://github.com/onnx/models/issues/562
            if any(model_name in str(filename) for model_name in skipped_models):
                print(f"Skip symbolic shape inference on : {filename!s}")
                continue

            print("Running symbolic shape inference on : " + str(filename))
            SymbolicShapeInference.infer_shapes(
                in_mp=onnx.load(str(filename)),
                auto_merge=True,
                int_max=100000,
                guess_output_rank=True,
            )

    def test_mismatched_types(self):
        graph = helper.make_graph(
            [
                helper.make_node(
                    "If",
                    ["x"],
                    ["out"],
                    name="if_node",
                    then_branch=helper.make_graph(
                        [
                            helper.make_node(
                                "Constant",
                                [],
                                ["one_float"],
                                value=helper.make_tensor("one_float_value", TensorProto.FLOAT, [], [1]),
                            )
                        ],
                        "then",
                        [],
                        [helper.make_tensor_value_info("one_float", TensorProto.FLOAT, [])],
                    ),
                    else_branch=helper.make_graph(
                        [
                            helper.make_node(
                                "Constant",
                                [],
                                ["one_double"],
                                value=helper.make_tensor("one_double", TensorProto.DOUBLE, [], [1]),
                            )
                        ],
                        "else",
                        [],
                        [helper.make_tensor_value_info("one_double", TensorProto.DOUBLE, [])],
                    ),
                )
            ],
            "graph",
            [helper.make_tensor_value_info("x", TensorProto.BOOL, [])],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT, [])],
        )
        model = helper.make_model(graph, producer_name="test_mismatched_types")

        with self.assertRaisesRegex(ValueError, r"if_node.*FLOAT.*DOUBLE"):
            SymbolicShapeInference.infer_shapes(model, auto_merge=True)


class TestSymbolicShapeInferenceForOperators(unittest.TestCase):
    def _check_shapes(self, graph, inferred_graph, vis):  # type: (GraphProto, GraphProto, List[ValueInfoProto]) -> None
        names_in_vis = {x.name for x in vis}
        vis = [x for x in graph.value_info if x.name not in names_in_vis] + vis
        inferred_vis = list(inferred_graph.value_info)
        vis = sorted(vis, key=lambda x: x.name)
        inferred_vis = sorted(inferred_vis, key=lambda x: x.name)
        if vis == inferred_vis:
            return
        # otherwise some custom logic to give a nicer diff
        vis_names = {x.name for x in vis}
        inferred_vis_names = {x.name for x in inferred_vis}
        assert vis_names == inferred_vis_names, (vis_names, inferred_vis_names)
        for vi, inferred_vi in zip(vis, inferred_vis, strict=False):
            assert vi == inferred_vi, f"\n{vi}\n{inferred_vi}\n"
        raise AssertionError()

    def _infer_sparse_attention_indexer(self, node, inputs):
        outputs = [helper.make_tensor_value_info(name, TensorProto.UNDEFINED, None) for name in node.output if name]
        graph = helper.make_graph([node], "SparseAttentionIndexer_Test", inputs, outputs)
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        )
        return SymbolicShapeInference.infer_shapes(model, auto_merge=True)

    @staticmethod
    def _tensor_shape(value_info):
        return [
            dimension.dim_param if dimension.dim_param else dimension.dim_value
            for dimension in value_info.type.tensor_type.shape.dim
        ]

    def test_paged_attention_packed_output_gate(self):
        # Packed QKV with output_gate_packed=1 carries num_heads gate heads after V: the query width is
        # (num_heads + 2 * kv_num_heads + num_heads) * head_size and the output is num_heads * head_size.
        num_heads, kv_num_heads, head_size = 4, 2, 8
        for gate_packed, query_width in ((0, (num_heads + 2 * kv_num_heads) * head_size), (1, 12 * head_size)):
            with self.subTest(output_gate_packed=gate_packed):
                node = helper.make_node(
                    "PagedAttention",
                    ["query", "", "", "key_cache", "value_cache"],
                    ["output", "key_cache_out", "value_cache_out"],
                    domain="com.microsoft",
                    num_heads=num_heads,
                    kv_num_heads=kv_num_heads,
                    output_gate_packed=gate_packed,
                )
                inputs = [
                    helper.make_tensor_value_info("query", TensorProto.FLOAT16, ["tokens", query_width]),
                    helper.make_tensor_value_info(
                        "key_cache", TensorProto.FLOAT16, ["blocks", 16, kv_num_heads * head_size]
                    ),
                    helper.make_tensor_value_info(
                        "value_cache", TensorProto.FLOAT16, ["blocks", 16, kv_num_heads * head_size]
                    ),
                ]
                outputs = [helper.make_tensor_value_info(name, TensorProto.UNDEFINED, None) for name in node.output]
                graph = helper.make_graph([node], "PagedAttention_Test", inputs, outputs)
                model = helper.make_model(
                    graph,
                    opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
                )
                inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
                inferred_outputs = {output.name: output for output in inferred.graph.output}
                self.assertEqual(self._tensor_shape(inferred_outputs["output"]), ["tokens", num_heads * head_size])

    def test_sparse_attention_indexer_qsa(self):
        node = helper.make_node(
            "SparseAttentionIndexer",
            [
                "query",
                "key",
                "query_norm_weight",
                "key_norm_weight",
                "cos_cache",
                "sin_cache",
                "mask",
                "past_key",
            ],
            ["selected_indices", "present_key"],
            domain="com.microsoft",
            policy_mode="qsa",
            compress_ratio=4,
            token_budget=8,
        )
        inputs = [
            helper.make_tensor_value_info("query", TensorProto.FLOAT16, ["batch", "sequence", 16]),
            helper.make_tensor_value_info("key", TensorProto.FLOAT16, ["batch", "sequence", 8]),
            helper.make_tensor_value_info("query_norm_weight", TensorProto.FLOAT16, [8]),
            helper.make_tensor_value_info("key_norm_weight", TensorProto.FLOAT16, [8]),
            helper.make_tensor_value_info("cos_cache", TensorProto.FLOAT16, ["batch", "total", 8]),
            helper.make_tensor_value_info("sin_cache", TensorProto.FLOAT16, ["batch", "total", 8]),
            helper.make_tensor_value_info("mask", TensorProto.INT64, ["batch", "total"]),
            helper.make_tensor_value_info("past_key", TensorProto.FLOAT16, ["batch", "past", 8]),
        ]

        inferred = self._infer_sparse_attention_indexer(node, inputs)
        outputs = {output.name: output for output in inferred.graph.output}
        self.assertEqual(self._tensor_shape(outputs["selected_indices"]), ["batch", "sequence", 11])
        self.assertEqual(outputs["selected_indices"].type.tensor_type.elem_type, TensorProto.INT32)
        self.assertEqual(self._tensor_shape(outputs["present_key"]), ["batch", "past + sequence", 8])
        self.assertEqual(outputs["present_key"].type.tensor_type.elem_type, TensorProto.FLOAT16)

    def test_sparse_attention_indexer_qsa_shared_cache(self):
        node = helper.make_node(
            "SparseAttentionIndexer",
            [
                "query",
                "key",
                "query_norm_weight",
                "key_norm_weight",
                "cos_cache",
                "sin_cache",
                "mask",
                "past_key",
                "",
                "",
                "",
                "",
                "past_sequence_length",
            ],
            ["selected_indices", "present_key"],
            domain="com.microsoft",
            policy_mode="qsa",
            compress_ratio=4,
            token_budget=8,
        )
        inputs = [
            helper.make_tensor_value_info("query", TensorProto.FLOAT16, ["batch", "sequence", 16]),
            helper.make_tensor_value_info("key", TensorProto.FLOAT16, ["batch", "sequence", 8]),
            helper.make_tensor_value_info("query_norm_weight", TensorProto.FLOAT16, [8]),
            helper.make_tensor_value_info("key_norm_weight", TensorProto.FLOAT16, [8]),
            helper.make_tensor_value_info("cos_cache", TensorProto.FLOAT16, ["batch", "total", 8]),
            helper.make_tensor_value_info("sin_cache", TensorProto.FLOAT16, ["batch", "total", 8]),
            helper.make_tensor_value_info("mask", TensorProto.INT64, ["batch", "total"]),
            helper.make_tensor_value_info("past_key", TensorProto.FLOAT16, ["batch", "capacity", 8]),
            helper.make_tensor_value_info("past_sequence_length", TensorProto.INT32, [1]),
        ]

        inferred = self._infer_sparse_attention_indexer(node, inputs)
        outputs = {output.name: output for output in inferred.graph.output}
        self.assertEqual(self._tensor_shape(outputs["present_key"]), ["batch", "capacity", 8])

    def test_sparse_attention_indexer_csa_static(self):
        node = helper.make_node(
            "SparseAttentionIndexer",
            [
                "query",
                "key",
                "query_norm_weight",
                "key_norm_weight",
                "cos_cache",
                "sin_cache",
                "",
                "past_key",
                "gate",
                "position_bias",
                "head_weights",
                "position_ids",
                "",
                "past_proj_buffer",
            ],
            ["selected_indices", "present_key", "present_proj_buffer"],
            domain="com.microsoft",
            policy_mode="csa",
            compress_ratio=4,
            index_topk=3,
        )
        inputs = [
            helper.make_tensor_value_info("query", TensorProto.FLOAT, [2, 5, 16]),
            helper.make_tensor_value_info("key", TensorProto.FLOAT, [2, 5, 16]),
            helper.make_tensor_value_info("query_norm_weight", TensorProto.FLOAT, [8]),
            helper.make_tensor_value_info("key_norm_weight", TensorProto.FLOAT, [8]),
            helper.make_tensor_value_info("cos_cache", TensorProto.FLOAT, [2, 64, 4]),
            helper.make_tensor_value_info("sin_cache", TensorProto.FLOAT, [2, 64, 4]),
            helper.make_tensor_value_info("gate", TensorProto.FLOAT, [2, 5, 16]),
            helper.make_tensor_value_info("position_bias", TensorProto.FLOAT, [4, 16]),
            helper.make_tensor_value_info("head_weights", TensorProto.FLOAT, [2, 5, 2]),
            helper.make_tensor_value_info("position_ids", TensorProto.INT64, [2, 5]),
            helper.make_tensor_value_info("past_key", TensorProto.FLOAT, [2, 6, 8]),
            helper.make_tensor_value_info("past_proj_buffer", TensorProto.FLOAT, [2, 2, 5, 16]),
        ]

        inferred = self._infer_sparse_attention_indexer(node, inputs)
        outputs = {output.name: output for output in inferred.graph.output}
        self.assertEqual(list(inferred.graph.node[0].output), list(node.output))
        self.assertEqual(self._tensor_shape(outputs["selected_indices"]), [2, 5, 3])
        self.assertEqual(self._tensor_shape(outputs["present_key"]), [2, 7, 8])
        self.assertEqual(self._tensor_shape(outputs["present_proj_buffer"]), [2, 2, 6, 16])

    def test_sparse_attention_indexer_csa_shared_cache(self):
        node = helper.make_node(
            "SparseAttentionIndexer",
            [
                "query",
                "key",
                "query_norm_weight",
                "key_norm_weight",
                "cos_cache",
                "sin_cache",
                "",
                "past_key",
                "gate",
                "position_bias",
                "head_weights",
                "position_ids",
                "past_sequence_length",
                "past_proj_buffer",
            ],
            ["selected_indices", "present_key", "present_proj_buffer"],
            domain="com.microsoft",
            policy_mode="csa",
            compress_ratio=4,
            index_topk=3,
        )
        inputs = [
            helper.make_tensor_value_info("query", TensorProto.FLOAT, [2, 5, 16]),
            helper.make_tensor_value_info("key", TensorProto.FLOAT, [2, 5, 16]),
            helper.make_tensor_value_info("query_norm_weight", TensorProto.FLOAT, [8]),
            helper.make_tensor_value_info("key_norm_weight", TensorProto.FLOAT, [8]),
            helper.make_tensor_value_info("cos_cache", TensorProto.FLOAT, [2, 64, 4]),
            helper.make_tensor_value_info("sin_cache", TensorProto.FLOAT, [2, 64, 4]),
            helper.make_tensor_value_info("gate", TensorProto.FLOAT, [2, 5, 16]),
            helper.make_tensor_value_info("position_bias", TensorProto.FLOAT, [4, 16]),
            helper.make_tensor_value_info("head_weights", TensorProto.FLOAT, [2, 5, 2]),
            helper.make_tensor_value_info("position_ids", TensorProto.INT64, [2, 5]),
            helper.make_tensor_value_info("past_key", TensorProto.FLOAT, [2, 32, 8]),
            helper.make_tensor_value_info("past_sequence_length", TensorProto.INT32, [1]),
            helper.make_tensor_value_info("past_proj_buffer", TensorProto.FLOAT, [2, 2, 5, 16]),
        ]

        inferred = self._infer_sparse_attention_indexer(node, inputs)
        outputs = {output.name: output for output in inferred.graph.output}
        self.assertEqual(self._tensor_shape(outputs["present_key"]), [2, 32, 8])

    def test_sparse_attention_indexer_csa_symbolic_fallback(self):
        node = helper.make_node(
            "SparseAttentionIndexer",
            [
                "query",
                "key",
                "query_norm_weight",
                "key_norm_weight",
                "cos_cache",
                "sin_cache",
                "",
                "past_key",
                "gate",
                "position_bias",
                "head_weights",
                "position_ids",
                "",
                "past_proj_buffer",
            ],
            ["selected_indices", "present_key", "present_proj_buffer"],
            domain="com.microsoft",
            policy_mode="csa",
            compress_ratio=4,
            index_topk=3,
        )
        inputs = [
            helper.make_tensor_value_info("query", TensorProto.FLOAT, ["batch", "sequence", 16]),
            helper.make_tensor_value_info("key", TensorProto.FLOAT, ["batch", "sequence", 16]),
            helper.make_tensor_value_info("query_norm_weight", TensorProto.FLOAT, [8]),
            helper.make_tensor_value_info("key_norm_weight", TensorProto.FLOAT, [8]),
            helper.make_tensor_value_info("cos_cache", TensorProto.FLOAT, ["batch", 64, 4]),
            helper.make_tensor_value_info("sin_cache", TensorProto.FLOAT, ["batch", 64, 4]),
            helper.make_tensor_value_info("gate", TensorProto.FLOAT, ["batch", "sequence", 16]),
            helper.make_tensor_value_info("position_bias", TensorProto.FLOAT, [4, 16]),
            helper.make_tensor_value_info("head_weights", TensorProto.FLOAT, ["batch", "sequence", 2]),
            helper.make_tensor_value_info("position_ids", TensorProto.INT64, ["batch", "sequence"]),
            helper.make_tensor_value_info("past_key", TensorProto.FLOAT, ["batch", "compressed", 8]),
            helper.make_tensor_value_info("past_proj_buffer", TensorProto.FLOAT, [2, "batch", "buffer", 16]),
        ]

        inferred = self._infer_sparse_attention_indexer(node, inputs)
        outputs = {output.name: output for output in inferred.graph.output}
        compressed_shape = self._tensor_shape(outputs["present_key"])
        buffer_shape = self._tensor_shape(outputs["present_proj_buffer"])
        self.assertEqual(compressed_shape[::2], ["batch", 8])
        self.assertEqual(buffer_shape[::3], [2, 16])
        self.assertEqual(buffer_shape[1], "batch")
        self.assertTrue(compressed_shape[1].startswith("SparseAttentionIndexer_"))
        self.assertTrue(buffer_shape[2].startswith("SparseAttentionIndexer_"))

    def _infer_packed_sparse_attention_indexer(self, node, inputs):
        outputs = [helper.make_tensor_value_info(name, TensorProto.UNDEFINED, None) for name in node.output if name]
        graph = helper.make_graph([node], "PackedSparseAttentionIndexer_Test", inputs, outputs)
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)],
        )
        return SymbolicShapeInference.infer_shapes(model, auto_merge=True)

    def test_packed_sparse_attention_indexer_qsa(self):
        node = helper.make_node(
            "PackedSparseAttentionIndexer",
            [
                "query_key",
                "",
                "query_norm_weight",
                "key_norm_weight",
                "cos_cache",
                "sin_cache",
                "cumulative_sequence_lengths",
                "past_sequence_lengths",
                "",
                "",
                "",
                "",
                "past_key_state",
                "past_kv_buffer",
                "",
                "past_state_lengths",
                "state_update_capture_count",
                "state_update_active",
            ],
            [
                "selected_indices",
                "selected_counts",
                "present_key_state",
                "present_kv_buffer",
                "",
                "present_state_lengths",
                "state_update",
                "",
                "state_status",
            ],
            domain="com.microsoft",
            policy_mode="qsa",
            compress_ratio=4,
            state_capacity=5,
            token_budget=8,
            state_update_capacity=4,
        )
        inputs = [
            helper.make_tensor_value_info("query_key", TensorProto.FLOAT16, ["total_tokens", 24]),
            helper.make_tensor_value_info("query_norm_weight", TensorProto.FLOAT16, [8]),
            helper.make_tensor_value_info("key_norm_weight", TensorProto.FLOAT16, [8]),
            helper.make_tensor_value_info("cos_cache", TensorProto.FLOAT16, [64, 8]),
            helper.make_tensor_value_info("sin_cache", TensorProto.FLOAT16, [64, 8]),
            helper.make_tensor_value_info("cumulative_sequence_lengths", TensorProto.INT32, [3]),
            helper.make_tensor_value_info("past_sequence_lengths", TensorProto.INT32, [2]),
            helper.make_tensor_value_info("past_key_state", TensorProto.FLOAT16, [2, 5, 8]),
            helper.make_tensor_value_info("past_kv_buffer", TensorProto.FLOAT16, [2, 7, 8]),
            helper.make_tensor_value_info("past_state_lengths", TensorProto.INT32, [2, 2]),
            helper.make_tensor_value_info("state_update_capture_count", TensorProto.INT32, [2]),
            helper.make_tensor_value_info("state_update_active", TensorProto.INT32, [1]),
        ]

        inferred = self._infer_packed_sparse_attention_indexer(node, inputs)
        outputs = {output.name: output for output in inferred.graph.output}
        self.assertEqual(self._tensor_shape(outputs["selected_indices"]), ["total_tokens", 11])
        self.assertEqual(outputs["selected_indices"].type.tensor_type.elem_type, TensorProto.INT32)
        self.assertEqual(self._tensor_shape(outputs["selected_counts"]), ["total_tokens"])
        self.assertEqual(outputs["selected_counts"].type.tensor_type.elem_type, TensorProto.INT32)
        self.assertEqual(self._tensor_shape(outputs["present_key_state"]), [2, 5, 8])
        self.assertEqual(outputs["present_key_state"].type.tensor_type.elem_type, TensorProto.FLOAT16)
        self.assertEqual(self._tensor_shape(outputs["present_kv_buffer"]), [2, 7, 8])
        self.assertEqual(self._tensor_shape(outputs["present_state_lengths"]), [2, 2])
        self.assertEqual(outputs["present_state_lengths"].type.tensor_type.elem_type, TensorProto.INT32)
        self.assertEqual(self._tensor_shape(outputs["state_update"]), [2, 4, 8])
        self.assertEqual(outputs["state_update"].type.tensor_type.elem_type, TensorProto.FLOAT16)
        self.assertEqual(self._tensor_shape(outputs["state_status"]), [2])
        self.assertEqual(outputs["state_status"].type.tensor_type.elem_type, TensorProto.INT32)

    def test_packed_sparse_attention_indexer_csa(self):
        node = helper.make_node(
            "PackedSparseAttentionIndexer",
            [
                "query",
                "key",
                "query_norm_weight",
                "key_norm_weight",
                "cos_cache",
                "sin_cache",
                "cumulative_sequence_lengths",
                "past_sequence_lengths",
                "gate",
                "position_bias",
                "head_weights",
                "position_ids",
                "past_key_state",
                "past_kv_buffer",
                "past_gate_buffer",
                "past_state_lengths",
            ],
            [
                "selected_indices",
                "selected_counts",
                "present_key_state",
                "present_kv_buffer",
                "present_gate_buffer",
                "present_state_lengths",
            ],
            domain="com.microsoft",
            policy_mode="csa",
            compress_ratio=4,
            state_capacity=6,
            index_topk=3,
        )
        inputs = [
            helper.make_tensor_value_info("query", TensorProto.FLOAT, ["total_tokens", 16]),
            helper.make_tensor_value_info("key", TensorProto.FLOAT, ["total_tokens", 16]),
            helper.make_tensor_value_info("query_norm_weight", TensorProto.FLOAT, [8]),
            helper.make_tensor_value_info("key_norm_weight", TensorProto.FLOAT, [8]),
            helper.make_tensor_value_info("cos_cache", TensorProto.FLOAT, [2, 64, 4]),
            helper.make_tensor_value_info("sin_cache", TensorProto.FLOAT, [2, 64, 4]),
            helper.make_tensor_value_info("cumulative_sequence_lengths", TensorProto.INT32, [3]),
            helper.make_tensor_value_info("past_sequence_lengths", TensorProto.INT32, [2]),
            helper.make_tensor_value_info("gate", TensorProto.FLOAT, ["total_tokens", 16]),
            helper.make_tensor_value_info("position_bias", TensorProto.FLOAT, [4, 16]),
            helper.make_tensor_value_info("head_weights", TensorProto.FLOAT, ["total_tokens", 2]),
            helper.make_tensor_value_info("position_ids", TensorProto.INT64, ["total_tokens"]),
            helper.make_tensor_value_info("past_key_state", TensorProto.FLOAT, [2, 6, 8]),
            helper.make_tensor_value_info("past_kv_buffer", TensorProto.FLOAT, [2, 7, 16]),
            helper.make_tensor_value_info("past_gate_buffer", TensorProto.FLOAT, [2, 7, 16]),
            helper.make_tensor_value_info("past_state_lengths", TensorProto.INT32, [2, 2]),
        ]

        inferred = self._infer_packed_sparse_attention_indexer(node, inputs)
        outputs = {output.name: output for output in inferred.graph.output}
        self.assertEqual(self._tensor_shape(outputs["selected_indices"]), ["total_tokens", 3])
        self.assertEqual(self._tensor_shape(outputs["selected_counts"]), ["total_tokens"])
        self.assertEqual(self._tensor_shape(outputs["present_key_state"]), [2, 6, 8])
        self.assertEqual(self._tensor_shape(outputs["present_kv_buffer"]), [2, 7, 16])
        self.assertEqual(self._tensor_shape(outputs["present_gate_buffer"]), [2, 7, 16])
        self.assertEqual(self._tensor_shape(outputs["present_state_lengths"]), [2, 2])

    def test_dynamic_sparse_attention_separate_qkv_with_past(self):
        inputs = [
            helper.make_tensor_value_info("query", TensorProto.FLOAT16, ["b", "s", 32]),
            helper.make_tensor_value_info("key", TensorProto.FLOAT16, ["b", "s", 16]),
            helper.make_tensor_value_info("value", TensorProto.FLOAT16, ["b", "s", 16]),
            helper.make_tensor_value_info("past_key", TensorProto.FLOAT16, ["b", 2, "c", 8]),
            helper.make_tensor_value_info("past_value", TensorProto.FLOAT16, ["b", 2, "c", 8]),
            helper.make_tensor_value_info("selected_indices", TensorProto.INT32, ["b*s", "k"]),
            helper.make_tensor_value_info("selected_counts", TensorProto.INT32, ["b*s"]),
            helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, ["b"]),
        ]
        node = helper.make_node(
            "DynamicSparseAttention",
            [
                "query",
                "key",
                "value",
                "past_key",
                "past_value",
                "",
                "",
                "selected_indices",
                "selected_counts",
                "seqlens_k",
                "total_sequence_length",
            ],
            ["output", "present_key", "present_value"],
            domain="com.microsoft",
            num_heads=4,
            kv_num_heads=2,
        )
        outputs = [
            helper.make_tensor_value_info("output", TensorProto.FLOAT16, None),
            helper.make_tensor_value_info("present_key", TensorProto.FLOAT16, None),
            helper.make_tensor_value_info("present_value", TensorProto.FLOAT16, None),
        ]
        graph = helper.make_graph(
            [node],
            "DynamicSparseAttentionSeparate",
            inputs,
            outputs,
            [helper.make_tensor("total_sequence_length", TensorProto.INT32, [], [12])],
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_operatorsetid("", 18), helper.make_operatorsetid("com.microsoft", 1)],
        )

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
        expected_shapes = [
            helper.make_tensor_value_info("output", TensorProto.FLOAT16, ["b", "s", 32]),
            helper.make_tensor_value_info("present_key", TensorProto.FLOAT16, ["b", 2, "c", 8]),
            helper.make_tensor_value_info("present_value", TensorProto.FLOAT16, ["b", 2, "c", 8]),
        ]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def test_dynamic_sparse_attention_packed_qkv_without_past(self):
        inputs = [
            helper.make_tensor_value_info("query", TensorProto.FLOAT16, ["b", "s", 64]),
            helper.make_tensor_value_info("selected_indices", TensorProto.INT32, ["b*s", "k"]),
            helper.make_tensor_value_info("selected_counts", TensorProto.INT32, ["b*s"]),
            helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, ["b"]),
        ]
        node = helper.make_node(
            "DynamicSparseAttention",
            [
                "query",
                "",
                "",
                "",
                "",
                "",
                "",
                "selected_indices",
                "selected_counts",
                "seqlens_k",
                "total_sequence_length",
            ],
            ["output", "present_key", "present_value"],
            domain="com.microsoft",
            num_heads=4,
            kv_num_heads=2,
        )
        outputs = [
            helper.make_tensor_value_info("output", TensorProto.FLOAT16, None),
            helper.make_tensor_value_info("present_key", TensorProto.FLOAT16, None),
            helper.make_tensor_value_info("present_value", TensorProto.FLOAT16, None),
        ]
        graph = helper.make_graph(
            [node],
            "DynamicSparseAttentionPacked",
            inputs,
            outputs,
            [helper.make_tensor("total_sequence_length", TensorProto.INT32, [], [12])],
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_operatorsetid("", 18), helper.make_operatorsetid("com.microsoft", 1)],
        )

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
        expected_shapes = [
            helper.make_tensor_value_info("output", TensorProto.FLOAT16, ["b", "s", 32]),
            helper.make_tensor_value_info("present_key", TensorProto.FLOAT16, ["b", 2, 12, 8]),
            helper.make_tensor_value_info("present_value", TensorProto.FLOAT16, ["b", 2, 12, 8]),
        ]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def test_dynamic_sparse_attention_unshaped_past_keeps_capacity_unknown(self):
        inputs = [
            helper.make_tensor_value_info("query", TensorProto.FLOAT16, ["b", "s", 32]),
            helper.make_tensor_value_info("key", TensorProto.FLOAT16, ["b", "s", 16]),
            helper.make_tensor_value_info("value", TensorProto.FLOAT16, ["b", "s", 16]),
            helper.make_tensor_value_info("past_key", TensorProto.FLOAT16, None),
            helper.make_tensor_value_info("past_value", TensorProto.FLOAT16, None),
            helper.make_tensor_value_info("selected_indices", TensorProto.INT32, ["b*s", "k"]),
            helper.make_tensor_value_info("selected_counts", TensorProto.INT32, ["b*s"]),
            helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, ["b"]),
        ]
        node = helper.make_node(
            "DynamicSparseAttention",
            [
                "query",
                "key",
                "value",
                "past_key",
                "past_value",
                "",
                "",
                "selected_indices",
                "selected_counts",
                "seqlens_k",
                "total_sequence_length",
            ],
            ["output", "present_key", "present_value"],
            domain="com.microsoft",
            num_heads=4,
            kv_num_heads=2,
        )
        graph = helper.make_graph(
            [node],
            "DynamicSparseAttentionUnshapedPast",
            inputs,
            [
                helper.make_tensor_value_info("output", TensorProto.FLOAT16, None),
                helper.make_tensor_value_info("present_key", TensorProto.FLOAT16, None),
                helper.make_tensor_value_info("present_value", TensorProto.FLOAT16, None),
            ],
            [helper.make_tensor("total_sequence_length", TensorProto.INT32, [], [2])],
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_operatorsetid("", 18), helper.make_operatorsetid("com.microsoft", 1)],
        )

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
        for output in inferred.graph.output[1:]:
            dims = output.type.tensor_type.shape.dim
            self.assertEqual(len(dims), 4)
            self.assertEqual(dims[0].dim_param, "b")
            self.assertEqual(dims[1].dim_value, 2)
            self.assertFalse(dims[2].HasField("dim_value"))
            self.assertEqual(dims[3].dim_value, 8)

    def test_dynamic_sparse_attention_invalid_widths_are_not_truncated(self):
        def infer(query_width, packed):
            input_names = ["query", "", ""]
            inputs = [helper.make_tensor_value_info("query", TensorProto.FLOAT16, ["b", "s", query_width])]
            if not packed:
                input_names[1:] = ["key", "value"]
                inputs.extend(
                    [
                        helper.make_tensor_value_info("key", TensorProto.FLOAT16, ["b", "s", 16]),
                        helper.make_tensor_value_info("value", TensorProto.FLOAT16, ["b", "s", 16]),
                    ]
                )
            inputs.extend(
                [
                    helper.make_tensor_value_info("selected_indices", TensorProto.INT32, ["b*s", "k"]),
                    helper.make_tensor_value_info("selected_counts", TensorProto.INT32, ["b*s"]),
                    helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, ["b"]),
                ]
            )
            node = helper.make_node(
                "DynamicSparseAttention",
                [
                    *input_names,
                    "",
                    "",
                    "",
                    "",
                    "selected_indices",
                    "selected_counts",
                    "seqlens_k",
                    "total_sequence_length",
                ],
                ["output", "present_key", "present_value"],
                domain="com.microsoft",
                num_heads=4,
                kv_num_heads=2,
            )
            graph = helper.make_graph(
                [node],
                "DynamicSparseAttentionInvalidWidth",
                inputs,
                [
                    helper.make_tensor_value_info("output", TensorProto.FLOAT16, None),
                    helper.make_tensor_value_info("present_key", TensorProto.FLOAT16, None),
                    helper.make_tensor_value_info("present_value", TensorProto.FLOAT16, None),
                ],
                [helper.make_tensor("total_sequence_length", TensorProto.INT32, [], [12])],
            )
            model = helper.make_model(
                graph,
                opset_imports=[helper.make_operatorsetid("", 18), helper.make_operatorsetid("com.microsoft", 1)],
            )
            return SymbolicShapeInference.infer_shapes(model, auto_merge=True).graph

        packed_graph = infer(65, True)
        self.assertTrue(packed_graph.output[0].type.tensor_type.shape.dim[2].dim_param)
        self.assertFalse(packed_graph.output[1].type.tensor_type.HasField("shape"))

        symbolic_packed_graph = infer("packed_width", True)
        inferred_width = symbolic_packed_graph.output[0].type.tensor_type.shape.dim[2].dim_param
        self.assertTrue(inferred_width)
        self.assertNotEqual(inferred_width, "packed_width")
        self.assertFalse(symbolic_packed_graph.output[1].type.tensor_type.HasField("shape"))

        separate_graph = infer(33, False)
        self.assertEqual(separate_graph.output[0].type.tensor_type.shape.dim[2].dim_value, 33)
        self.assertFalse(separate_graph.output[1].type.tensor_type.HasField("shape"))

    def _infer_multihead_latent_attention(self, batch, sequence, past_length, total_length):
        # num_heads = 4, head_size = 12, v_head_size = 8. total_length None makes total_sequence_length a graph input.
        inputs = [
            helper.make_tensor_value_info("query", TensorProto.FLOAT16, [batch, sequence, 48]),
            helper.make_tensor_value_info("key", TensorProto.FLOAT16, [batch, sequence, 12]),
            helper.make_tensor_value_info("seqlens_k", TensorProto.INT32, [batch]),
        ]
        if past_length is not None:
            inputs.append(helper.make_tensor_value_info("past_kv", TensorProto.FLOAT16, [batch, 1, past_length, 12]))
        initializers = []
        if total_length is None:
            inputs.append(helper.make_tensor_value_info("total_sequence_length", TensorProto.INT32, []))
        else:
            initializers.append(helper.make_tensor("total_sequence_length", TensorProto.INT32, [], [total_length]))
        node = helper.make_node(
            "MultiHeadLatentAttention",
            ["query", "key", "" if past_length is None else "past_kv", "seqlens_k", "total_sequence_length"],
            ["output", "present_kv"],
            domain="com.microsoft",
            num_heads=4,
            v_head_size=8,
            scale=0.25,
        )
        graph = helper.make_graph(
            [node],
            "MultiHeadLatentAttention",
            inputs,
            [
                helper.make_tensor_value_info("output", TensorProto.FLOAT16, None),
                helper.make_tensor_value_info("present_kv", TensorProto.FLOAT16, None),
            ],
            initializers,
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_operatorsetid("", 18), helper.make_operatorsetid("com.microsoft", 1)],
        )
        output, present_kv = SymbolicShapeInference.infer_shapes(model, auto_merge=True).graph.output
        return self._tensor_shape(output), self._tensor_shape(present_kv)

    def test_multihead_latent_attention_with_past(self):
        # A preallocated cache keeps its length, a growing one takes total_sequence_length.
        self.assertEqual(self._infer_multihead_latent_attention(1, 3, 64, 10), ([1, 3, 32], [1, 1, 64, 12]))
        self.assertEqual(self._infer_multihead_latent_attention(1, 3, 7, 10), ([1, 3, 32], [1, 1, 10, 12]))

    def test_multihead_latent_attention_without_past(self):
        self.assertEqual(self._infer_multihead_latent_attention(2, 5, None, 5), ([2, 5, 32], [2, 1, 5, 12]))

    def test_multihead_latent_attention_symbolic_dims(self):
        self.assertEqual(
            self._infer_multihead_latent_attention("batch", "seq", 64, 10), (["batch", "seq", 32], ["batch", 1, 64, 12])
        )
        self.assertEqual(
            self._infer_multihead_latent_attention("batch", "seq", None, None),
            (["batch", "seq", 32], ["batch", 1, "seq", 12]),
        )
        # Without a constant total_sequence_length the present length is a new dimension, not the past one.
        output, present_kv = self._infer_multihead_latent_attention("batch", "seq", "past_seq", None)
        self.assertEqual(output, ["batch", "seq", 32])
        self.assertEqual([present_kv[0], present_kv[1], present_kv[3]], ["batch", 1, 12])
        self.assertIsInstance(present_kv[2], str)
        self.assertNotIn(present_kv[2], ["", "seq", "past_seq"])

    def test_unsqueeze_opset_11(self):
        graph = helper.make_graph(
            [
                helper.make_node("Unsqueeze", ["input"], ["temp"], axes=[0]),
                helper.make_node("Identity", ["temp"], ["output"]),
            ],
            "Unsqueeze_Test",
            [
                helper.make_tensor_value_info("input", TensorProto.FLOAT, ["b", "s"]),
            ],
            [
                helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, "b", "s"]),
            ],
        )
        model = helper.make_model(graph, producer_name="Unsqueeze_Test_Model")
        model.opset_import[0].version = 11

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
        expected_shapes = [
            helper.make_tensor_value_info("temp", TensorProto.FLOAT, [1, "b", "s"]),
            helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, "b", "s"]),
        ]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def test_unsqueeze_opset_13(self):
        graph = helper.make_graph(
            [
                helper.make_node("Unsqueeze", ["input", "axes"], ["temp"]),
                helper.make_node("Identity", ["temp"], ["output"]),
            ],
            "Unsqueeze_Test",
            [
                helper.make_tensor_value_info("input", TensorProto.FLOAT, ["b", "s"]),
            ],
            [
                helper.make_tensor_value_info("output", TensorProto.FLOAT, ["b", "s", 1]),
            ],
            [
                helper.make_tensor("axes", TensorProto.INT64, [1], [-1]),
            ],
        )
        model = helper.make_model(graph, producer_name="Unsqueeze_Test_Model")
        model.opset_import[0].version = 13

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
        expected_shapes = [
            helper.make_tensor_value_info("temp", TensorProto.FLOAT, ["b", "s", 1]),
            helper.make_tensor_value_info("output", TensorProto.FLOAT, ["b", "s", 1]),
        ]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def test_shape_start_end(self):
        graph = helper.make_graph(
            [
                helper.make_node("Shape", ["input"], ["tail"], start=1),
                helper.make_node("Shape", ["input"], ["head"], end=-1),
                helper.make_node("ConstantOfShape", ["tail"], ["tail_output"]),
                helper.make_node("ConstantOfShape", ["head"], ["head_output"]),
            ],
            "Shape_Test",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["b", "s", 8])],
            [
                helper.make_tensor_value_info("tail_output", TensorProto.FLOAT, None),
                helper.make_tensor_value_info("head_output", TensorProto.FLOAT, None),
            ],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15)])

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
        output_shapes = {output.name: self._tensor_shape(output) for output in inferred.graph.output}
        self.assertEqual(output_shapes["tail_output"], ["s", 8])
        self.assertEqual(output_shapes["head_output"], ["b", "s"])

    def test_gather_indices(self):
        graph = helper.make_graph(
            [
                helper.make_node(
                    "Constant",
                    [],
                    ["data"],
                    "constant",
                    value=helper.make_tensor("input", TensorProto.FLOAT, [5], [0.0, 1.0, 2.0, 3.0, 4.0]),
                ),
                helper.make_node("Gather", ["data", "indices"], ["output"], axis=0),
            ],
            "Gather_Test",
            [
                helper.make_tensor_value_info("indices", TensorProto.INT64, ["b"]),
            ],
            [
                helper.make_tensor_value_info("output", TensorProto.FLOAT, ["b"]),
            ],
        )
        model = helper.make_model(graph, producer_name="Gather_Test_Model")
        model.opset_import[0].version = 13

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
        expected_shapes = [
            helper.make_tensor_value_info("data", TensorProto.FLOAT, [5]),
            helper.make_tensor_value_info("output", TensorProto.FLOAT, ["b"]),
        ]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def test_embed_layer_norm(self):
        hidden_size = 32
        initializers = [
            helper.make_tensor(
                "word_embedding",
                TensorProto.FLOAT,
                [100, hidden_size],
                [1.0] * (100 * hidden_size),
            ),
            helper.make_tensor(
                "position_embedding",
                TensorProto.FLOAT,
                [20, hidden_size],
                [1.0] * (20 * hidden_size),
            ),
            helper.make_tensor(
                "segment_embedding",
                TensorProto.FLOAT,
                [2, hidden_size],
                [1.0] * (2 * hidden_size),
            ),
            helper.make_tensor("gamma", TensorProto.FLOAT, [hidden_size], [1.0] * hidden_size),
            helper.make_tensor("beta", TensorProto.FLOAT, [hidden_size], [1.0] * hidden_size),
        ]

        nodes = [
            helper.make_node(
                "EmbedLayerNormalization",
                inputs=[
                    "input_ids",
                    "segment_ids",
                    "word_embedding",
                    "position_embedding",
                    "segment_embedding",
                    "gamma",
                    "beta",
                ],
                outputs=["output", "mask_index"],
                domain="com.microsoft",
            ),
        ]

        inputs = [
            helper.make_tensor_value_info("input_ids", TensorProto.FLOAT, ["b", "s"]),
            helper.make_tensor_value_info("segment_ids", TensorProto.FLOAT, ["b", "s"]),
        ]

        outputs = [
            helper.make_tensor_value_info("output", TensorProto.FLOAT, None),
            helper.make_tensor_value_info("mask_index", TensorProto.INT32, None),
        ]

        graph = helper.make_graph(nodes, "Unsqueeze_Test", inputs, outputs, initializers)
        model = helper.make_model(graph)

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
        expected_shapes = [
            helper.make_tensor_value_info("output", TensorProto.FLOAT, ["b", "s", hidden_size]),
            helper.make_tensor_value_info("mask_index", TensorProto.INT32, ["b"]),
        ]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def test_softmax_cross_entropy_loss(self):
        hidden_size = 1024

        nodes = [
            helper.make_node("SoftmaxCrossEntropyLoss", inputs=["logits", "labels"], outputs=["loss"]),
        ]

        inputs = [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["b", "s", hidden_size]),
            helper.make_tensor_value_info("labels", TensorProto.INT32, ["b", "s"]),
        ]

        outputs = [
            helper.make_tensor_value_info("loss", TensorProto.FLOAT, None),
        ]

        graph = helper.make_graph(nodes, "SoftmaxCrossEntropyLoss_Test", inputs, outputs, [])
        model = helper.make_model(graph)

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
        expected_shapes = [helper.make_tensor_value_info("loss", TensorProto.FLOAT, [])]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def _test_einsum_one_input_impl(self, input_0_shape, output_0_shape, eqn):
        nodes = [
            helper.make_node("Einsum", ["input_0"], ["output_0"], "einsum_0", equation=eqn),
        ]
        inputs = [
            helper.make_tensor_value_info("input_0", TensorProto.FLOAT, input_0_shape),
        ]
        outputs = [
            helper.make_tensor_value_info("output_0", TensorProto.FLOAT, None),
        ]
        graph = helper.make_graph(nodes, "Einsum_Test", inputs, outputs, [])
        model = helper.make_model(graph)

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
        expected_shapes = [helper.make_tensor_value_info("output_0", TensorProto.FLOAT, output_0_shape)]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def _test_einsum_two_inputs_impl(self, input_0_shape, input_1_shape, output_0_shape, eqn):
        nodes = [
            helper.make_node("Einsum", ["input_0", "input_1"], ["output_0"], "einsum_0", equation=eqn),
        ]
        inputs = [
            helper.make_tensor_value_info("input_0", TensorProto.FLOAT, input_0_shape),
            helper.make_tensor_value_info("input_1", TensorProto.FLOAT, input_1_shape),
        ]
        outputs = [
            helper.make_tensor_value_info("output_0", TensorProto.FLOAT, None),
        ]
        graph = helper.make_graph(nodes, "Einsum_Test", inputs, outputs, [])
        model = helper.make_model(graph)

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
        expected_shapes = [helper.make_tensor_value_info("output_0", TensorProto.FLOAT, output_0_shape)]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def test_einsum_matmul(self):
        self._test_einsum_two_inputs_impl([1, "b", 8], [2, 12, "n"], [1, "b", 12, "n"], "abc, cde -> abde")

    def test_einsum_batch_matmul(self):
        self._test_einsum_two_inputs_impl([5, 2, 3], [5, 3, 4], [5, 2, 4], "bij, bjk -> bik")

    def test_einsum_inner_prod(self):
        self._test_einsum_two_inputs_impl([5], [5], [], "i, i")

    def test_einsum_batch_diagonal(self):
        self._test_einsum_one_input_impl([3, 5, 5], [3, 5], "...ii ->...i")

    def test_einsum_sum(self):
        self._test_einsum_one_input_impl(["a", "b"], ["a"], "ij -> i")

    def test_einsum_transpose(self):
        self._test_einsum_one_input_impl(["a", "b"], ["b", "a"], "ij -> ji")

    @staticmethod
    def _make_floating_arithmetic_model(data_type, values, operations, source="initializer", numeric_output=False):
        dtype = helper.tensor_dtype_to_np_dtype(data_type)
        initializers = []
        nodes = []
        shapes = {name: numpy.asarray(value).shape for name, value in values.items()}
        for name, value in values.items():
            tensor = numpy_helper.from_array(numpy.asarray(value, dtype=dtype), name=name)
            if source == "constant":
                nodes.append(helper.make_node("Constant", [], [name], value=tensor))
            else:
                initializers.append(tensor)
        for op_type, inputs, output in operations:
            nodes.append(helper.make_node(op_type, inputs, [output]))
            shapes[output] = numpy.broadcast_shapes(*(shapes[name] for name in inputs))
        result = operations[-1][2]
        if numeric_output:
            output = helper.make_tensor_value_info(result, data_type, shapes[result])
        else:
            nodes.append(helper.make_node("Cast", [result], ["target"], to=TensorProto.INT64))
            target = "target"
            if not shapes[result]:
                initializers.append(helper.make_tensor("axes", TensorProto.INT64, [1], [0]))
                nodes.append(helper.make_node("Unsqueeze", [target, "axes"], ["vector_target"]))
                target = "vector_target"
            nodes.append(helper.make_node("ConstantOfShape", [target], ["output"]))
            rank = shapes[result][0] if shapes[result] else 1
            output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [None] * rank)
        return helper.make_model(
            helper.make_graph(nodes, "floating_arithmetic", [], [output], initializers),
            opset_imports=[helper.make_opsetid("", 13)],
            ir_version=8,
        )

    def test_floating_arithmetic_keeps_fractional_intermediates(self):
        cases = [
            ({"a": [0.5], "b": [1.5]}, [("Add", ["a", "b"], "sum")], [2]),
            (
                {"a": [3.5], "b": [1.25], "four": [4]},
                [("Sub", ["a", "b"], "difference"), ("Mul", ["difference", "four"], "scaled")],
                [9],
            ),
            ({"a": [1.25], "two": [2]}, [("Mul", ["a", "two"], "first"), ("Mul", ["first", "two"], "second")], [5]),
            (
                {"a": [5], "two": [2]},
                [("Div", ["a", "two"], "quotient"), ("Mul", ["quotient", "two"], "restored")],
                [5],
            ),
            ({"a": [-1.25], "four": [4]}, [("Neg", ["a"], "positive"), ("Mul", ["positive", "four"], "scaled")], [5]),
            ({"a": [-1.25]}, [("Floor", ["a"], "floor"), ("Neg", ["floor"], "positive")], [2]),
            ({"a": [0.5, 1.5], "b": 1.5}, [("Add", ["a", "b"], "sum")], [2, 3]),
            (
                {"a": [1.25, 1.75], "two": 2},
                [("Mul", ["a", "two"], "first"), ("Mul", ["first", "two"], "second")],
                [5, 7],
            ),
        ]
        for data_type in (TensorProto.FLOAT16, TensorProto.FLOAT, TensorProto.DOUBLE):
            for source in ("initializer", "constant"):
                for values, operations, expected in cases:
                    with self.subTest(data_type=data_type, source=source, operations=operations):
                        inferred = SymbolicShapeInference.infer_shapes(
                            self._make_floating_arithmetic_model(data_type, values, operations, source)
                        )
                        self.assertEqual(self._tensor_shape(inferred.graph.output[0]), expected)

    def test_floating_arithmetic_scalar_values(self):
        for data_type in (TensorProto.FLOAT16, TensorProto.FLOAT, TensorProto.DOUBLE):
            for source in ("initializer", "constant"):
                with self.subTest(data_type=data_type, source=source):
                    inferred = SymbolicShapeInference.infer_shapes(
                        self._make_floating_arithmetic_model(
                            data_type,
                            {"a": 0.5, "b": 1.5},
                            [("Add", ["a", "b"], "sum")],
                            source,
                        )
                    )
                    self.assertEqual(self._tensor_shape(inferred.graph.output[0]), [2])

    def test_floating_arithmetic_rounds_each_intermediate_to_tensor_dtype(self):
        for data_type, threshold in (
            (TensorProto.FLOAT16, 2**11),
            (TensorProto.FLOAT, 2**24),
            (TensorProto.DOUBLE, 2**53),
        ):
            for source in ("initializer", "constant"):
                with self.subTest(data_type=data_type, source=source):
                    model = self._make_floating_arithmetic_model(
                        data_type,
                        {"large": [threshold], "one": [1]},
                        [
                            ("Add", ["large", "one"], "rounded"),
                            ("Sub", ["rounded", "large"], "difference"),
                            ("Add", ["difference", "one"], "positive"),
                        ],
                        source,
                    )
                    inferred = SymbolicShapeInference.infer_shapes(model)
                    if data_type == TensorProto.FLOAT16:
                        # Native CPU may promote this chain to FP32 and produce 2,
                        # while per-node FP16 rounding produces 1. Keep it unknown.
                        dimensions = inferred.graph.output[0].type.tensor_type.shape.dim
                        self.assertEqual(len(dimensions), 1)
                        self.assertTrue(dimensions[0].HasField("dim_param"))
                    else:
                        self.assertEqual(self._tensor_shape(inferred.graph.output[0]), [1])

    def test_floating_arithmetic_empty_broadcast(self):
        for data_type in (TensorProto.FLOAT16, TensorProto.FLOAT, TensorProto.DOUBLE):
            for op_type in ("Add", "Sub", "Mul", "Div"):
                for empty_first in (False, True):
                    with self.subTest(data_type=data_type, op_type=op_type, empty_first=empty_first):
                        inputs = ["empty", "scalar"] if empty_first else ["scalar", "empty"]
                        inferred = SymbolicShapeInference.infer_shapes(
                            self._make_floating_arithmetic_model(
                                data_type,
                                {"empty": [], "scalar": 1.5},
                                [(op_type, inputs, "empty_result")],
                            )
                        )
                        self.assertEqual(self._tensor_shape(inferred.graph.output[0]), [])

    def test_floating_arithmetic_nonfinite_remains_safe(self):
        for data_type in (TensorProto.FLOAT16, TensorProto.FLOAT, TensorProto.DOUBLE):
            for op_type, values in (
                ("Add", {"a": [numpy.nan], "b": [1]}),
                ("Sub", {"a": [numpy.inf], "b": [numpy.inf]}),
                ("Mul", {"a": [numpy.finfo(helper.tensor_dtype_to_np_dtype(data_type)).max], "b": [2]}),
                ("Div", {"a": [0], "b": [0]}),
            ):
                with self.subTest(data_type=data_type, op_type=op_type):
                    inferred = SymbolicShapeInference.infer_shapes(
                        self._make_floating_arithmetic_model(
                            data_type,
                            values,
                            [(op_type, ["a", "b"], "result")],
                            numeric_output=True,
                        )
                    )
                    self.assertEqual(self._tensor_shape(inferred.graph.output[0]), [1])

    def test_floating_arithmetic_overridable_input_stays_unknown(self):
        for source_name in ("a", "b"):
            with self.subTest(source_name=source_name):
                model = self._make_floating_arithmetic_model(
                    TensorProto.FLOAT,
                    {"a": [0.5], "b": [1.5]},
                    [("Add", ["a", "b"], "sum")],
                )
                model.graph.input.append(helper.make_tensor_value_info(source_name, TensorProto.FLOAT, [1]))
                inferred = SymbolicShapeInference.infer_shapes(model)
                dimensions = inferred.graph.output[0].type.tensor_type.shape.dim
                self.assertEqual(len(dimensions), 1)
                self.assertTrue(dimensions[0].HasField("dim_param"))

    def test_floating_arithmetic_symbolic_value_stays_unknown(self):
        for op_type in ("Add", "Sub", "Mul", "Div"):
            with self.subTest(op_type=op_type):
                graph = helper.make_graph(
                    [
                        helper.make_node("Shape", ["input"], ["input_shape"]),
                        helper.make_node("Cast", ["input_shape"], ["float_shape"], to=TensorProto.FLOAT),
                        helper.make_node(op_type, ["float_shape", "value"], ["result"]),
                        helper.make_node("Cast", ["result"], ["target"], to=TensorProto.INT64),
                        helper.make_node("ConstantOfShape", ["target"], ["output"]),
                    ],
                    "symbolic_floating_arithmetic",
                    [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N"])],
                    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [None])],
                    [helper.make_tensor("value", TensorProto.FLOAT, [1], [0.5])],
                )
                inferred = SymbolicShapeInference.infer_shapes(
                    helper.make_model(
                        graph,
                        opset_imports=[helper.make_opsetid("", 13)],
                        ir_version=8,
                    )
                )
                dimensions = inferred.graph.output[0].type.tensor_type.shape.dim
                self.assertEqual(len(dimensions), 1)
                self.assertTrue(dimensions[0].HasField("dim_param"))

    def test_floating_arithmetic_unloaded_external_values_stay_unknown(self):
        for source_name in ("a", "b"):
            with self.subTest(source_name=source_name):
                model = self._make_floating_arithmetic_model(
                    TensorProto.FLOAT,
                    {"a": [0.5], "b": [1.5]},
                    [("Add", ["a", "b"], "sum")],
                )
                tensor = next(tensor for tensor in model.graph.initializer if tensor.name == source_name)
                onnx.external_data_helper.set_external_data(tensor, location="unavailable_float_data.bin")
                tensor.ClearField("raw_data")
                inferred = SymbolicShapeInference.infer_shapes(model)
                dimensions = inferred.graph.output[0].type.tensor_type.shape.dim
                self.assertEqual(len(dimensions), 1)
                self.assertTrue(dimensions[0].HasField("dim_param"))

    def _check_floating_cache_chain(
        self, values, nodes, result, expected, source="initializer", unknown=False, inputs=None, result_type=None
    ):
        initializers = []
        prefix = []
        for name, value in values.items():
            tensor = numpy_helper.from_array(numpy.asarray(value), name)
            if source == "constant":
                prefix.append(helper.make_node("Constant", [], [name], value=tensor))
            else:
                initializers.append(tensor)
        expected = numpy.asarray(expected)
        result_type = result_type or helper.np_dtype_to_tensor_dtype(expected.dtype)
        suffix = [helper.make_node("Cast", [result], ["target"], to=TensorProto.INT64)]
        target = "target"
        if expected.ndim == 0:
            initializers.append(helper.make_tensor("target_axes", TensorProto.INT64, [1], [0]))
            suffix.append(helper.make_node("Unsqueeze", [target, "target_axes"], ["vector_target"]))
            target = "vector_target"
        suffix.append(helper.make_node("ConstantOfShape", [target], ["output"]))
        model = helper.make_model(
            helper.make_graph(
                prefix + nodes + suffix,
                "floating_cache_chain",
                inputs or [],
                [
                    helper.make_tensor_value_info("output", TensorProto.FLOAT, [None] * expected.size),
                    helper.make_tensor_value_info(result, result_type, list(expected.shape)),
                ],
                initializers,
            ),
            opset_imports=[helper.make_opsetid("", 13)],
            ir_version=8,
        )
        inferred = SymbolicShapeInference.infer_shapes(model)
        dimensions = inferred.graph.output[0].type.tensor_type.shape.dim
        self.assertEqual(len(dimensions), expected.size)
        if unknown:
            self.assertTrue(all(dimension.HasField("dim_param") for dimension in dimensions))
        else:
            self.assertEqual(self._tensor_shape(inferred.graph.output[0]), [int(value) for value in expected.flat])

    def test_floating_arithmetic_cache_through_casts(self):
        for source in ("initializer", "constant"):
            for first, middle in ((TensorProto.FLOAT, TensorProto.DOUBLE), (TensorProto.DOUBLE, TensorProto.FLOAT)):
                dtype = helper.tensor_dtype_to_np_dtype(first)
                with self.subTest(source=source, first=first, middle=middle):
                    self._check_floating_cache_chain(
                        {"a": numpy.array([1.25], dtype=dtype), "two": numpy.array([2], dtype=dtype)},
                        [
                            helper.make_node("Mul", ["a", "two"], ["fraction"]),
                            helper.make_node("Cast", ["fraction"], ["middle"], to=middle),
                            helper.make_node("Cast", ["middle"], ["restored"], to=first),
                            helper.make_node("Mul", ["restored", "two"], ["result"]),
                        ],
                        "result",
                        numpy.array([5], dtype=dtype),
                        source,
                    )
            with self.subTest(source=source, conversion="double_to_float_rounding"):
                self._check_floating_cache_chain(
                    {
                        "a": numpy.array([1.99999999]),
                        "zero": numpy.array([0.0]),
                        "two": numpy.array([2], numpy.float32),
                    },
                    [
                        helper.make_node("Add", ["a", "zero"], ["fraction"]),
                        helper.make_node("Cast", ["fraction"], ["rounded"], to=TensorProto.FLOAT),
                        helper.make_node("Mul", ["rounded", "two"], ["result"]),
                    ],
                    "result",
                    numpy.array([4], numpy.float32),
                    source,
                )

    def test_floating_arithmetic_cache_through_views(self):
        for dtype in (numpy.float16, numpy.float32, numpy.float64):
            for source in ("initializer", "constant"):
                for operation in ("Reshape", "Squeeze", "Unsqueeze", "matrix_roundtrip"):
                    with self.subTest(dtype=dtype, source=source, operation=operation):
                        scalar = operation == "Unsqueeze"
                        values = {
                            "a": numpy.array(1.25 if scalar else [1.25], dtype=dtype),
                            "two": numpy.array(2, dtype=dtype),
                            "axes": numpy.array([0], numpy.int64),
                        }
                        nodes = [helper.make_node("Mul", ["a", "two"], ["fraction"])]
                        if operation == "Reshape":
                            values["shape"] = numpy.array([], numpy.int64)
                            nodes.append(helper.make_node("Reshape", ["fraction", "shape"], ["view"]))
                        elif operation == "matrix_roundtrip":
                            values["shape"] = numpy.array([1, 1], numpy.int64)
                            nodes.extend(
                                [
                                    helper.make_node("Reshape", ["fraction", "shape"], ["matrix"]),
                                    helper.make_node("Squeeze", ["matrix", "axes"], ["view"]),
                                ]
                            )
                        else:
                            nodes.append(helper.make_node(operation, ["fraction", "axes"], ["view"]))
                        nodes.append(helper.make_node("Mul", ["view", "two"], ["result"]))
                        expected = 5 if operation in ("Reshape", "Squeeze") else [5]
                        self._check_floating_cache_chain(
                            values, nodes, "result", numpy.array(expected, dtype=dtype), source
                        )

    def test_floating_arithmetic_cache_through_gather(self):
        for dtype in (numpy.float16, numpy.float32, numpy.float64):
            for source in ("initializer", "constant"):
                for indices in (0, 1, -1, [2, 0], []):
                    with self.subTest(dtype=dtype, source=source, indices=indices):
                        expected = numpy.take(numpy.array([5, 7, 9], dtype=dtype), numpy.array(indices, numpy.int64))
                        self._check_floating_cache_chain(
                            {
                                "a": numpy.array([1.25, 1.75, 2.25], dtype=dtype),
                                "two": numpy.array(2, dtype=dtype),
                                "indices": numpy.array(indices, numpy.int64),
                            },
                            [
                                helper.make_node("Mul", ["a", "two"], ["fraction"]),
                                helper.make_node("Gather", ["fraction", "indices"], ["selected"]),
                                helper.make_node("Mul", ["selected", "two"], ["result"]),
                            ],
                            "result",
                            expected,
                            source,
                        )

    def test_floating_arithmetic_cache_through_slice(self):
        for dtype in (numpy.float16, numpy.float32, numpy.float64):
            for source in ("initializer", "constant"):
                for start, end, step in ((0, 2, 1), (1, 4, 2), (2, 2, 1)):
                    with self.subTest(dtype=dtype, source=source, start=start, end=end, step=step):
                        expected = numpy.array([5, 7, 9, 11], dtype=dtype)[start:end:step]
                        self._check_floating_cache_chain(
                            {
                                "a": numpy.array([1.25, 1.75, 2.25, 2.75], dtype=dtype),
                                "two": numpy.array(2, dtype=dtype),
                                "starts": numpy.array([start], numpy.int64),
                                "ends": numpy.array([end], numpy.int64),
                                "axes": numpy.array([0], numpy.int64),
                                "steps": numpy.array([step], numpy.int64),
                            },
                            [
                                helper.make_node("Mul", ["a", "two"], ["fraction"]),
                                helper.make_node(
                                    "Slice", ["fraction", "starts", "ends", "axes", "steps"], ["selected"]
                                ),
                                helper.make_node("Mul", ["selected", "two"], ["result"]),
                            ],
                            "result",
                            expected,
                            source,
                        )

    def test_floating_arithmetic_cache_through_concat_and_transpose(self):
        for dtype in (numpy.float16, numpy.float32, numpy.float64):
            for source in ("initializer", "constant"):
                for operation in ("Concat", "Transpose", "scalar_transpose", "matrix_transpose"):
                    with self.subTest(dtype=dtype, source=source, operation=operation):
                        scalar = operation == "scalar_transpose"
                        values = {
                            "a": numpy.array(1.25 if scalar else [1.25], dtype=dtype),
                            "two": numpy.array(2, dtype=dtype),
                        }
                        nodes = [helper.make_node("Mul", ["a", "two"], ["fraction"])]
                        if operation == "Concat":
                            values["other"] = numpy.array([3.5], dtype=dtype)
                            nodes.append(helper.make_node("Concat", ["fraction", "other"], ["view"], axis=0))
                            expected = [5, 7]
                        elif operation == "matrix_transpose":
                            values["a"] = numpy.array([1.25, 1.75, 2.25, 2.75], dtype=dtype)
                            values["shape"] = numpy.array([2, 2], numpy.int64)
                            values["vector"] = numpy.array([4], numpy.int64)
                            nodes.extend(
                                [
                                    helper.make_node("Reshape", ["fraction", "shape"], ["matrix"]),
                                    helper.make_node("Transpose", ["matrix"], ["transposed"], perm=[1, 0]),
                                    helper.make_node("Reshape", ["transposed", "vector"], ["view"]),
                                ]
                            )
                            expected = [5, 9, 7, 11]
                        else:
                            nodes.append(helper.make_node("Transpose", ["fraction"], ["view"]))
                            expected = 5 if scalar else [5]
                        nodes.append(helper.make_node("Mul", ["view", "two"], ["result"]))
                        self._check_floating_cache_chain(
                            values, nodes, "result", numpy.array(expected, dtype=dtype), source
                        )

    def test_floating_arithmetic_cache_legacy_consumers_stay_unknown(self):
        for dtype in (numpy.float32, numpy.float64):
            for operation in ("Equal", "Where", "Min", "Max"):
                with self.subTest(dtype=dtype, operation=operation):
                    values = {
                        "a": numpy.array([1.25], dtype=dtype),
                        "two": numpy.array(2, dtype=dtype),
                        "other": numpy.array([2.25], dtype=dtype),
                        "condition": numpy.array([True]),
                        "yes": numpy.array([3], numpy.int64),
                        "no": numpy.array([5], numpy.int64),
                    }
                    nodes = [helper.make_node("Mul", ["a", "two"], ["fraction"])]
                    if operation == "Equal":
                        nodes.extend(
                            [
                                helper.make_node("Equal", ["fraction", "other"], ["condition_result"]),
                                helper.make_node("Where", ["condition_result", "yes", "no"], ["result"]),
                            ]
                        )
                        expected = numpy.array([5], numpy.int64)
                    else:
                        args = ["condition", "fraction", "other"] if operation == "Where" else ["fraction", "other"]
                        nodes.extend(
                            [
                                helper.make_node(operation, args, ["selected"]),
                                helper.make_node("Mul", ["selected", "two"], ["result"]),
                            ]
                        )
                        expected = numpy.array([4.5 if operation == "Min" else 5], dtype=dtype)
                    self._check_floating_cache_chain(values, nodes, "result", expected, unknown=True)

    def test_floating_arithmetic_cache_cast_boolean_and_integer_boundaries(self):
        for data_type, value, expected in (
            (TensorProto.BOOL, 2.5, True),
            (TensorProto.BOOL, 0.0, False),
            (TensorProto.INT8, 127.9, 127),
            (TensorProto.INT8, -128.9, -128),
            (TensorProto.UINT8, 255.9, 255),
            (TensorProto.INT64, numpy.nextafter(float(2**63), 0), 2**63 - 1024),
            (TensorProto.UINT64, numpy.nextafter(float(2**64), 0), 2**64 - 2048),
        ):
            with self.subTest(data_type=data_type, value=value):
                self._check_floating_cache_chain(
                    {
                        "a": numpy.array([value]),
                        "zero": numpy.array([0.0]),
                        "expected": numpy.array([expected], dtype=helper.tensor_dtype_to_np_dtype(data_type)),
                        "yes": numpy.array([2], numpy.int64),
                        "no": numpy.array([3], numpy.int64),
                    },
                    [
                        helper.make_node("Add", ["a", "zero"], ["fraction"]),
                        helper.make_node("Cast", ["fraction"], ["converted"], to=data_type),
                        helper.make_node("Equal", ["converted", "expected"], ["equal"]),
                        helper.make_node("Where", ["equal", "yes", "no"], ["result"]),
                    ],
                    "result",
                    numpy.array([2], numpy.int64),
                )

    def test_floating_arithmetic_cache_unsafe_narrowing_stays_unknown(self):
        for data_type, value in (
            (TensorProto.INT8, 128.0),
            (TensorProto.UINT8, -1.0),
            (TensorProto.INT64, float(2**63)),
            (TensorProto.UINT64, float(2**64)),
            (TensorProto.FLOAT16, 1.5001),
        ):
            with self.subTest(data_type=data_type, value=value):
                self._check_floating_cache_chain(
                    {
                        "a": numpy.array([value]),
                        "zero": numpy.array([0.0]),
                        "expected": numpy.array([0], dtype=helper.tensor_dtype_to_np_dtype(data_type)),
                        "yes": numpy.array([2], numpy.int64),
                        "no": numpy.array([3], numpy.int64),
                    },
                    [
                        helper.make_node("Add", ["a", "zero"], ["fraction"]),
                        helper.make_node("Cast", ["fraction"], ["converted"], to=data_type),
                        helper.make_node("Equal", ["converted", "expected"], ["equal"]),
                        helper.make_node("Where", ["equal", "yes", "no"], ["result"]),
                    ],
                    "result",
                    numpy.array([3], numpy.int64),
                    unknown=True,
                )

    def test_floating_arithmetic_cache_dynamic_view_and_concat_stay_unknown(self):
        for operation in ("Reshape", "Concat"):
            with self.subTest(operation=operation):
                argument_type = TensorProto.INT64 if operation == "Reshape" else TensorProto.FLOAT
                view = helper.make_node(operation, ["fraction", "argument"], ["view"])
                if operation == "Concat":
                    view.attribute.append(helper.make_attribute("axis", 0))
                values = {"a": numpy.array([1.25], numpy.float32), "two": numpy.array(2, numpy.float32)}
                nodes = [helper.make_node("Mul", ["a", "two"], ["fraction"]), view]
                operand = "view"
                if operation == "Reshape":
                    # Restore a known target-vector length without recovering the
                    # value discarded at the preceding unknown-shape view.
                    values["fixed_shape"] = numpy.array([1], numpy.int64)
                    nodes.append(helper.make_node("Reshape", ["view", "fixed_shape"], ["fixed_view"]))
                    operand = "fixed_view"
                nodes.append(helper.make_node("Mul", [operand, "two"], ["result"]))
                self._check_floating_cache_chain(
                    values,
                    nodes,
                    "result",
                    numpy.array([5] if operation == "Reshape" else [5, 7], numpy.float32),
                    unknown=True,
                    inputs=[helper.make_tensor_value_info("argument", argument_type, [1])],
                )

    def test_mul_precision(self):
        graph_input = onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1024])
        graph_output = onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)

        # initializers
        value = numpy.array([0.5], dtype=numpy.float32)
        constant = numpy_helper.from_array(value, name="constant")

        nodes = [
            # Get the shape of the input tensor: `input_tensor_shape = [1024]`.
            onnx.helper.make_node("Shape", ["input"], ["input_shape"]),
            # mul(1024, 0.5) => 512
            onnx.helper.make_node("Mul", ["input_shape", "constant"], ["output_shape"]),
            # Resize input
            onnx.helper.make_node(
                "Resize", inputs=["input", "", "", "output_shape"], outputs=["output"], mode="nearest"
            ),
        ]

        graph_def = onnx.helper.make_graph(nodes, "TestMulPrecision", [graph_input], [graph_output], [constant])
        model = SymbolicShapeInference.infer_shapes(onnx.helper.make_model(graph_def))
        output_dims = unique_element(model.graph.output).type.tensor_type.shape.dim
        self.assertEqual(len(output_dims), 1)
        self.assertEqual(output_dims[0].dim_value, 512)

    def test_div_precision(self):
        graph_input = onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [768])
        graph_output = onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)

        # initializers
        value = numpy.array([1.5], dtype=numpy.float32)
        constant = numpy_helper.from_array(value, name="constant")

        nodes = [
            # Get the shape of the input tensor: `input_tensor_shape = [768]`.
            onnx.helper.make_node("Shape", ["input"], ["input_shape"]),
            # div(768, 1.5) => 512
            onnx.helper.make_node("Div", ["input_shape", "constant"], ["output_shape"]),
            # Resize input
            onnx.helper.make_node(
                "Resize", inputs=["input", "", "", "output_shape"], outputs=["output"], mode="nearest"
            ),
        ]

        graph_def = onnx.helper.make_graph(nodes, "TestDivPrecision", [graph_input], [graph_output], [constant])
        model = SymbolicShapeInference.infer_shapes(onnx.helper.make_model(graph_def))
        output_dims = unique_element(model.graph.output).type.tensor_type.shape.dim
        self.assertEqual(len(output_dims), 1)
        self.assertEqual(output_dims[0].dim_value, 512)

    def test_quantize_linear(self):
        """
        Test ONNX QuantizeLinear op.
        Check that the output shape is propagated from the first input and that the output data
        type comes from the zero-point input.
        """
        initializers = [
            helper.make_tensor(
                "scale",
                TensorProto.FLOAT,
                [],
                [1.0],
            ),
            helper.make_tensor(
                "zero_point",
                TensorProto.INT8,
                [],
                [16],
            ),
        ]

        nodes = [
            helper.make_node(
                "QuantizeLinear",
                inputs=[
                    "input_f32",
                    "scale",
                    "zero_point",
                ],
                outputs=["output_s8"],
            ),
        ]

        inputs = [
            helper.make_tensor_value_info("input_f32", TensorProto.FLOAT, ["b", 2, 3, 4]),
        ]

        outputs = [
            helper.make_tensor_value_info("output_s8", TensorProto.UNDEFINED, None),
        ]

        graph = helper.make_graph(nodes, "QuantizeLinear_Test", inputs, outputs, initializers)
        model = helper.make_model(graph)

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)

        expected_shapes = [
            helper.make_tensor_value_info("output_s8", TensorProto.INT8, ["b", 2, 3, 4]),
        ]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def test_quantize_linear_ms_domain(self):
        """
        Test QuantizeLinear op ('com.microsoft' domain).
        Check that the output shape is propagated from the first input and that the output data
        type comes from the zero-point input.
        """
        initializers = [
            helper.make_tensor(
                "scale",
                TensorProto.FLOAT,
                [],
                [1.0],
            ),
            helper.make_tensor(
                "zero_point",
                TensorProto.UINT16,
                [],
                [16],
            ),
        ]

        nodes = [
            helper.make_node(
                "QuantizeLinear",
                inputs=[
                    "input_f32",
                    "scale",
                    "zero_point",
                ],
                outputs=["output_u16"],
                domain="com.microsoft",
            ),
        ]

        inputs = [
            helper.make_tensor_value_info("input_f32", TensorProto.FLOAT, ["b", 2, 3, 4]),
        ]

        outputs = [
            helper.make_tensor_value_info("output_u16", TensorProto.UNDEFINED, None),
        ]

        graph = helper.make_graph(nodes, "QuantizeLinear_MSDomain_Test", inputs, outputs, initializers)
        model = helper.make_model(graph)

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)

        expected_shapes = [
            helper.make_tensor_value_info("output_u16", TensorProto.UINT16, ["b", 2, 3, 4]),
        ]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def test_quantize_linear_no_zp_input(self):
        """
        Test QuantizeLinear op ('com.microsoft' domain).
        Check that the output shape is propagated from the first input.
        The zero-point input is missing, so the output data type should default to uint8.
        """
        initializers = [
            helper.make_tensor(
                "scale",
                TensorProto.FLOAT,
                [],
                [1.0],
            ),
        ]

        nodes = [
            helper.make_node(
                "QuantizeLinear",
                inputs=[
                    "input_f32",
                    "scale",
                ],
                outputs=["output_u8"],
                domain="com.microsoft",
            ),
        ]

        inputs = [
            helper.make_tensor_value_info("input_f32", TensorProto.FLOAT, ["b", 2, 3, 4]),
        ]

        outputs = [
            helper.make_tensor_value_info("output_u8", TensorProto.UNDEFINED, None),
        ]

        graph = helper.make_graph(nodes, "QuantizeLinear_NoZP_Test", inputs, outputs, initializers)
        model = helper.make_model(graph)

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)

        # Check that the output shape is propagated from the first input and that the
        # output data type comes from the zero-point input.
        expected_shapes = [
            helper.make_tensor_value_info("output_u8", TensorProto.UINT8, ["b", 2, 3, 4]),
        ]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def test_dequantize_linear_ms_domain(self):
        """
        Test DequantizeLinear operator ('com.microsoft' domain).
        Check that the output shape is propagated from the first input and that the output data
        type comes from the scale input.
        """
        initializers = [
            helper.make_tensor(
                "scale",
                TensorProto.FLOAT,
                [],
                [1.0],
            ),
            helper.make_tensor(
                "zero_point",
                TensorProto.UINT16,
                [],
                [16],
            ),
        ]

        nodes = [
            helper.make_node(
                "DequantizeLinear",
                inputs=[
                    "input_u16",
                    "scale",
                    "zero_point",
                ],
                outputs=["output_f32"],
                domain="com.microsoft",
            ),
        ]

        inputs = [
            helper.make_tensor_value_info("input_u16", TensorProto.UINT16, ["b", 2, 3, 4]),
        ]

        outputs = [
            helper.make_tensor_value_info("output_f32", TensorProto.UNDEFINED, None),
        ]

        graph = helper.make_graph(nodes, "DequantizeLinear_MSDomain_Test", inputs, outputs, initializers)
        model = helper.make_model(graph)

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)

        expected_shapes = [
            helper.make_tensor_value_info("output_f32", TensorProto.FLOAT, ["b", 2, 3, 4]),
        ]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def test_matmulnbits(self):
        """
        Test ORT MatMulNBits op.
        Check that the output shape is propagated from the inputs and that the output data
        type comes from the first input.
        """
        b_np = numpy.random.randint(0, 255, (4, 1, 8), numpy.uint8)
        b = numpy_helper.from_array(b_np, name="b")
        scale_np = numpy.random.rand(4).astype(numpy.float32)
        scale = numpy_helper.from_array(scale_np, name="scale")
        zero_point_np = numpy.random.randint(0, 255, (4), numpy.uint8)
        zero_point = numpy_helper.from_array(zero_point_np, name="zero_point")

        initializers = [b, scale, zero_point]

        kwargs = {"K": 10, "N": 4, "block_size": 16}

        nodes = [
            helper.make_node(
                "MatMulNBits",
                inputs=[
                    "input_f32",
                    "b",
                    "scale",
                    "zero_point",
                ],
                outputs=["output_f32"],
                **kwargs,
            ),
        ]

        inputs = [
            helper.make_tensor_value_info("input_f32", TensorProto.FLOAT, ["x", 2, 3, 10]),
        ]

        outputs = [
            helper.make_tensor_value_info("output_f32", TensorProto.UNDEFINED, None),
        ]

        graph = helper.make_graph(nodes, "MatMulNBits_Test", inputs, outputs, initializers)
        model = helper.make_model(graph)

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)

        expected_shapes = [
            helper.make_tensor_value_info("output_f32", TensorProto.FLOAT, ["x", 2, 3, 4]),
        ]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def test_matmulnbits_swiglu(self):
        """
        Test ORT MatMulNBits op with activation="swiglu", whose output has N / 2 columns.
        """
        initializers = [
            numpy_helper.from_array(numpy.zeros((16, 1, 8), numpy.uint8), name="b"),
            numpy_helper.from_array(numpy.ones(16, numpy.float32), name="scale"),
        ]
        nodes = [
            helper.make_node(
                "MatMulNBits",
                inputs=["input_f32", "b", "scale"],
                outputs=["output_f32"],
                K=10,
                N=16,
                block_size=16,
                activation="swiglu",
            ),
        ]
        inputs = [helper.make_tensor_value_info("input_f32", TensorProto.FLOAT, ["x", 2, 10])]
        outputs = [helper.make_tensor_value_info("output_f32", TensorProto.UNDEFINED, None)]
        graph = helper.make_graph(nodes, "MatMulNBits_SwiGLU_Test", inputs, outputs, initializers)

        inferred = SymbolicShapeInference.infer_shapes(helper.make_model(graph), auto_merge=True)

        expected_shapes = [helper.make_tensor_value_info("output_f32", TensorProto.FLOAT, ["x", 2, 8])]
        self._check_shapes(graph, inferred.graph, expected_shapes)

    def test_qlinear_binary(self):
        """
        Test ONNX QLinearAdd op ('com.microsoft' domain). .
        Check that the output shape is propagated from the inputs to the op with broadcasting.
        """
        initializers = [
            helper.make_tensor(
                "A_scale",
                TensorProto.FLOAT,
                [],
                [0.7],
            ),
            helper.make_tensor(
                "A_zero_point",
                TensorProto.UINT8,
                [],
                [158],
            ),
            helper.make_tensor(
                "B_scale",
                TensorProto.FLOAT,
                [],
                [0.02],
            ),
            helper.make_tensor(
                "B_zero_point",
                TensorProto.UINT8,
                [],
                [5],
            ),
            helper.make_tensor(
                "C_scale",
                TensorProto.FLOAT,
                [],
                [0.26],
            ),
            helper.make_tensor(
                "C_zero_point",
                TensorProto.UINT8,
                [],
                [0],
            ),
        ]

        nodes = [
            helper.make_node(
                "QLinearAdd",
                inputs=[
                    "A",
                    "A_scale",
                    "A_zero_point",
                    "B",
                    "B_scale",
                    "B_zero_point",
                    "C_scale",
                    "C_zero_point",
                ],
                outputs=["C"],
                domain="com.microsoft",
            ),
        ]

        inputs = [
            helper.make_tensor_value_info("A", TensorProto.UINT8, ["b", 4, 128]),
            helper.make_tensor_value_info("B", TensorProto.UINT8, ["b", 1, 4, 1, 128]),
        ]

        outputs = [
            helper.make_tensor_value_info("C", TensorProto.UNDEFINED, None),
        ]

        graph = helper.make_graph(nodes, "QLinearAdd_Test", inputs, outputs, initializers)
        model = helper.make_model(graph)

        inferred = SymbolicShapeInference.infer_shapes(model, auto_merge=True)

        expected_shapes = [
            helper.make_tensor_value_info("C", TensorProto.UINT8, ["b", 1, 4, 4, 128]),
        ]
        self._check_shapes(graph, inferred.graph, expected_shapes)


class TestSymbolicShapeInferenceForSlice(unittest.TestCase):
    def check_slice_of_concat(self, input_dims, start, end, step, expected_output_dim):
        _dimstrmap = {dim: f"dim{i}" for i, dim in enumerate(input_dims)}

        def dimstrmap(dim):
            return _dimstrmap.get(dim, dim)

        def get_initializer(name):
            valuemap = {"zero": 0, "one": 1, "two": 2, "ten": 10, "intmax": 2**32}
            value = -valuemap[name[4:]] if name.startswith("neg_") else valuemap[name]
            return onnx.helper.make_tensor(name, TensorProto.INT64, [1], [value])

        initializers = [
            get_initializer(name)
            for name in [
                "zero",
                "one",
                "two",
                "ten",
                "intmax",
                "neg_intmax",
                "neg_one",
                "neg_ten",
            ]
        ]
        inputs = []
        nodes = []
        for i, dim in enumerate(input_dims):
            inputs.append(onnx.helper.make_tensor_value_info(f"t{i}", TensorProto.FLOAT, ["B", dim]))
            nodes.extend(
                [
                    onnx.helper.make_node("Shape", [f"t{i}"], [f"shape{i}"]),
                    onnx.helper.make_node("Slice", [f"shape{i}", "one", "two", "zero", "one"], [f"dim{i}"]),
                    onnx.helper.make_node("Neg", [f"dim{i}"], [f"neg_dim{i}"]),
                ]
            )

        def make_concat_dims(concat_name, dims):
            dims = [f"neg_{dimstrmap(dim[1:])}" if dim.startswith("-") else dimstrmap(dim) for dim in dims]
            return onnx.helper.make_node("Concat", dims, [concat_name], axis=0)

        nodes.extend(
            [
                onnx.helper.make_node("Concat", [inp.name for inp in inputs], ["concat"], axis=1),
                make_concat_dims("starts", ["zero", start]),
                make_concat_dims("ends", ["intmax", end]),
                make_concat_dims("axes", ["zero", "one"]),
                make_concat_dims("steps", ["one", step]),
                onnx.helper.make_node("Slice", ["concat", "starts", "ends", "axes", "steps"], ["output"]),
            ]
        )
        output = onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, ["d1", "d2"])
        graph_def = onnx.helper.make_graph(nodes, "graph", inputs, [output], initializer=initializers)
        model = SymbolicShapeInference.infer_shapes(onnx.helper.make_model(graph_def))
        output = unique_element(model.graph.output)
        shape = [d.dim_param if d.dim_param else d.dim_value for d in output.type.tensor_type.shape.dim]
        self.assertEqual(shape, ["B", expected_output_dim])

    def test_numeric_negative_indices_forward(self):
        self.check_slice_of_concat(["M"], "-ten", "-one", "one", 9)

    def test_numeric_negative_indices_backward(self):
        self.check_slice_of_concat(["M"], "-one", "-ten", "-one", 9)

    def test_symbolic_end_index(self):
        self.check_slice_of_concat(["M", "N"], "zero", "M", "one", "M")

    def test_symbolic_negative_start_index(self):
        self.check_slice_of_concat(["M", "N"], "-N", "intmax", "one", "N")

    def test_non_unit_step(self):
        self.check_slice_of_concat(["N", "N"], "zero", "intmax", "two", "N")

    def test_symbolic_step(self):
        self.check_slice_of_concat(["N", "N"], "zero", "intmax", "N", "floor(-1/N) + 3")

    def test_symbolic_negative_step(self):
        self.check_slice_of_concat(["N", "N"], "-one", "-intmax", "-N", "floor(-1/N) + 3")

    def test_flip(self):
        self.check_slice_of_concat(["N"], "-one", "-intmax", "-one", "N")

    def test_flip_of_concat(self):
        self.check_slice_of_concat(["N", "N", "N"], "-one", "-intmax", "-one", "3*N")

    def test_slice_of_min(self):
        graph_input = onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N"])
        graph_output = onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)
        const_size = 42
        half_const_size = const_size // 2
        initializers = [
            onnx.helper.make_tensor("const_tensor", TensorProto.FLOAT, [const_size], [42.0] * const_size),
            onnx.helper.make_tensor("half_const_size", TensorProto.INT64, [], [half_const_size]),
            onnx.helper.make_tensor("zeros", TensorProto.INT64, [1], [0]),
            onnx.helper.make_tensor("ones", TensorProto.INT64, [1], [1]),
        ]

        nodes = [
            # Get the shape of the input tensor: `input_tensor_shape = [N]`.
            onnx.helper.make_node("Shape", ["input"], ["input_tensor_shape"]),
            # The starts of the const tensor slice: `starts = [21 - N + 1]`.
            onnx.helper.make_node("Sub", ["half_const_size", "input_tensor_shape"], ["starts_aux"]),
            onnx.helper.make_node("Add", ["ones", "starts_aux"], ["starts"]),
            # The ends of the const tensor slice: `ends = [21 + N]`.
            onnx.helper.make_node("Add", ["half_const_size", "input_tensor_shape"], ["ends"]),
            # Slice the const tensor: `slice_out = const_tensor[starts:ends]`.
            onnx.helper.make_node("Slice", ["const_tensor", "starts", "ends", "zeros", "ones"], ["slice_out"]),
            # Crop the const tensor slice using the shape of the input tensor: `slice_out_cropped = slice_out[0:input_tensor_shape]`.
            onnx.helper.make_node(
                "Slice", ["slice_out", "zeros", "input_tensor_shape", "zeros", "ones"], ["slice_out_cropped"]
            ),
            # Add the const tensor slice to the input tensor: `output = input + slice_out_cropped`.
            onnx.helper.make_node("Add", ["slice_out_cropped", "input"], ["output"]),
        ]

        graph_def = onnx.helper.make_graph(nodes, "SliceOfMin", [graph_input], [graph_output], initializer=initializers)
        model = SymbolicShapeInference.infer_shapes(onnx.helper.make_model(graph_def))
        output_dims = unique_element(model.graph.output).type.tensor_type.shape.dim
        self.assertEqual(len(output_dims), 1)
        self.assertEqual(output_dims[0].dim_param, "N")


if __name__ == "__main__":
    unittest.main()
