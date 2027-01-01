# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------

import os
import tempfile
import unittest

import numpy as np
import onnx

import onnxruntime
from onnxruntime.quantization import quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer


def _make_merged_decoder_like_model():
    """Builds a minimal model shaped like a merged (with-past/without-past) decoder.

    A single float initializer ("shared.weight_merged_0") lives on the top-level graph and is
    consumed by a Gather node inside each branch of an If node, mirroring the structure of the
    merged T5 decoder model that this test used to download from Hugging Face. This keeps the
    test deterministic and avoids any network dependency, while still exercising the same
    subgraph-quantization behavior: hoisting the quantized initializer (and its scale) for an
    outer-scope weight back up to the top-level graph.
    """
    shared_weight_name = "shared.weight_merged_0"
    shared_weight = onnx.numpy_helper.from_array(
        (np.arange(32, dtype=np.float32) / 10.0).reshape(8, 4), shared_weight_name
    )

    input_ids = onnx.helper.make_tensor_value_info("input_ids", onnx.TensorProto.INT64, [3])
    use_cache_branch = onnx.helper.make_tensor_value_info("use_cache_branch", onnx.TensorProto.BOOL, [])
    output = onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [3, 4])

    def make_branch(name):
        gather_output = f"{name}_gather_out"
        # Gather references outer-scope tensors ("shared.weight_merged_0" and "input_ids")
        # directly, as merged decoder models with a with-past/without-past If node do.
        gather_node = onnx.helper.make_node("Gather", [shared_weight_name, "input_ids"], [gather_output], axis=0)
        branch_output = onnx.helper.make_tensor_value_info(gather_output, onnx.TensorProto.FLOAT, [3, 4])
        return onnx.helper.make_graph([gather_node], name, [], [branch_output])

    if_node = onnx.helper.make_node(
        "If",
        ["use_cache_branch"],
        ["output"],
        then_branch=make_branch("then_branch"),
        else_branch=make_branch("else_branch"),
    )

    graph = onnx.helper.make_graph(
        [if_node],
        "decoder_model_merged_like",
        [input_ids, use_cache_branch],
        [output],
        initializer=[shared_weight],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    return model


def _make_greedy_search_model():
    """Builds a minimal generation model: a com.microsoft GreedySearch node with a decoder subgraph."""
    vocab_size, hidden_size, head_size = 8, 16, 4
    rng = np.random.default_rng(0)

    def weight(name, shape):
        return onnx.numpy_helper.from_array(rng.random(shape, dtype=np.float32), name)

    def value_info(name, elem_type, shape):
        return onnx.helper.make_tensor_value_info(name, elem_type, shape)

    decoder = onnx.helper.make_graph(
        [
            onnx.helper.make_node("Gather", ["embedding", "input_ids"], ["hidden"]),
            onnx.helper.make_node("MatMul", ["hidden", "logits_weight"], ["logits"], name="logits_matmul"),
            onnx.helper.make_node("MatMul", ["hidden", "key_value_weight"], ["key_value"], name="key_value_matmul"),
            onnx.helper.make_node("Reshape", ["key_value", "key_value_shape"], ["key_value_5d"]),
            onnx.helper.make_node("Transpose", ["key_value_5d"], ["new_key_value"], perm=[3, 0, 2, 1, 4]),
            onnx.helper.make_node("Concat", ["past_0", "new_key_value"], ["present_0"], axis=3),
        ],
        "decoder",
        [
            value_info("input_ids", onnx.TensorProto.INT32, ["batch", "sequence"]),
            value_info("position_ids", onnx.TensorProto.INT32, ["batch", "sequence"]),
            value_info("attention_mask", onnx.TensorProto.INT32, ["batch", "total"]),
            value_info("past_0", onnx.TensorProto.FLOAT, [2, "batch", 1, "past", head_size]),
        ],
        [
            value_info("logits", onnx.TensorProto.FLOAT, ["batch", "sequence", vocab_size]),
            value_info("present_0", onnx.TensorProto.FLOAT, [2, "batch", 1, "total", head_size]),
        ],
        [
            weight("embedding", (vocab_size, hidden_size)),
            weight("logits_weight", (hidden_size, vocab_size)),
            weight("key_value_weight", (hidden_size, 2 * head_size)),
            onnx.numpy_helper.from_array(np.array([0, 0, 1, 2, head_size], dtype=np.int64), "key_value_shape"),
        ],
    )
    greedy_search = onnx.helper.make_node(
        "GreedySearch",
        ["input_ids", "max_length", "min_length"],
        ["sequences"],
        domain="com.microsoft",
        decoder=decoder,
        eos_token_id=vocab_size - 1,
        pad_token_id=vocab_size - 1,
        model_type=0,
    )
    graph = onnx.helper.make_graph(
        [greedy_search],
        "generation",
        [value_info("input_ids", onnx.TensorProto.INT32, [1, 2])],
        [value_info("sequences", onnx.TensorProto.INT32, [1, "max_length"])],
        [
            onnx.numpy_helper.from_array(np.array([5], dtype=np.int32), "max_length"),
            onnx.numpy_helper.from_array(np.array([1], dtype=np.int32), "min_length"),
        ],
    )
    opset_imports = [onnx.helper.make_opsetid("", 17), onnx.helper.make_opsetid("com.microsoft", 1)]
    return onnx.helper.make_model(graph, opset_imports=opset_imports, ir_version=8)


class TestDynamicQuantizationSubgraph(unittest.TestCase):
    def test_dynamic_quantization_subgraph(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = os.path.join(tmpdir, "decoder_model_merged.onnx")
            quantized_onnx_path = os.path.join(tmpdir, "decoder_model_merged_quantized.onnx")
            onnx.save(_make_merged_decoder_like_model(), onnx_path)

            quantize_dynamic(
                model_input=onnx_path,
                model_output=quantized_onnx_path,
                per_channel=True,
                op_types_to_quantize=[
                    "Conv",
                    "MatMul",
                    "Attention",
                    "LSTM",
                    "Gather",
                    "Transpose",
                    "EmbedLayerNormalization",
                ],
                extra_options={"EnableSubgraph": True},
            )
            model = onnx.load(quantized_onnx_path)

            # The initializer `shared.weight_merged_0` is attached to the top-level graph, and used in a Gather node in each subgraphs.
            # We expect the quantized Gather (after which a DequantizeLinear is attached) initializer to also be attached to the top-level graph.
            found_gather_quantized = False
            for initializer in model.graph.initializer:
                if initializer.name == "shared.weight_merged_0_quantized":
                    found_gather_quantized = True
                    break
            self.assertTrue(found_gather_quantized)

            found_gather_scale = False
            for initializer in model.graph.initializer:
                if initializer.name == "shared.weight_merged_0_scale":
                    found_gather_scale = True
                    break
            self.assertTrue(found_gather_scale)

            # No initializers related to the Gather node should be attached to the subgraphs.
            for node in model.graph.node:
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH:
                        for initializer in attr.g.initializer:
                            self.assertTrue("shared.weight" not in initializer.name)

    def _check_greedy_search(self, model, expected_op_type):
        (node,) = model.graph.node
        self.assertEqual((node.domain, node.op_type), ("com.microsoft", "GreedySearch"))
        (decoder,) = [attr.g for attr in node.attribute if attr.name == "decoder"]
        self.assertIn(expected_op_type, [n.op_type for n in decoder.node])

        session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        (sequences,) = session.run(None, {"input_ids": np.array([[1, 2]], dtype=np.int32)})
        self.assertEqual(sequences.shape, (1, 5))

    def test_contrib_op_with_subgraph_keeps_its_domain(self):
        for enable_subgraph, expected_op_type in ((True, "MatMulInteger"), (False, "MatMul")):
            with self.subTest(enable_subgraph=enable_subgraph), tempfile.TemporaryDirectory() as tmpdir:
                model_path = os.path.join(tmpdir, "model.onnx")
                quantized_path = os.path.join(tmpdir, "quantized.onnx")
                onnx.save(_make_greedy_search_model(), model_path)
                quantize_dynamic(model_path, quantized_path, extra_options={"EnableSubgraph": enable_subgraph})
                self._check_greedy_search(onnx.load(quantized_path), expected_op_type)

    def test_contrib_op_with_subgraph_keeps_its_domain_nbits(self):
        quantizer = MatMulNBitsQuantizer(_make_greedy_search_model(), block_size=16)
        quantizer.process()
        self._check_greedy_search(quantizer.model.model, "MatMulNBits")


if __name__ == "__main__":
    unittest.main(verbosity=2)
