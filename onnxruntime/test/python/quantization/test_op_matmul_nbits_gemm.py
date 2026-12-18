#!/usr/bin/env python
# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------

import copy
import unittest

import numpy as np
import onnx

import onnxruntime as ort
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
)
from onnxruntime.quantization.quant_utils import QuantFormat


def _build_gemm_model(
    m: int = 8,
    k: int = 64,
    n: int = 48,
    trans_a: int = 0,
    trans_b: int = 1,
    alpha: float = 1.0,
    beta: float = 1.0,
    bias_mode: str = "1d",
    shared_weight: bool = False,
) -> tuple[onnx.ModelProto, dict[str, np.ndarray]]:
    rng = np.random.default_rng(0)
    a_shape = (k, m) if trans_a else (m, k)
    b_shape = (n, k) if trans_b else (k, n)
    a_val = rng.standard_normal(a_shape).astype(np.float32)
    b_val = (rng.standard_normal(b_shape) * 0.2).astype(np.float32)

    inputs = [onnx.helper.make_tensor_value_info("A", onnx.TensorProto.FLOAT, list(a_shape))]
    inits = [onnx.numpy_helper.from_array(b_val, "B")]
    feed = {"A": a_val}

    gemm_inputs = ["A", "B"]
    if bias_mode == "1d":
        c_val = (rng.standard_normal((n,)) * 0.1).astype(np.float32)
        inits.append(onnx.numpy_helper.from_array(c_val, "C"))
        gemm_inputs.append("C")
    elif bias_mode == "2d":
        c_val = (rng.standard_normal((1, n)) * 0.1).astype(np.float32)
        inits.append(onnx.numpy_helper.from_array(c_val, "C"))
        gemm_inputs.append("C")
    elif bias_mode == "dynamic":
        c_val = (rng.standard_normal((m, n)) * 0.1).astype(np.float32)
        inputs.append(onnx.helper.make_tensor_value_info("C", onnx.TensorProto.FLOAT, [m, n]))
        feed["C"] = c_val
        gemm_inputs.append("C")

    attrs = {"alpha": alpha, "beta": beta, "transA": trans_a, "transB": trans_b}
    if not shared_weight:
        nodes = [onnx.helper.make_node("Gemm", gemm_inputs, ["Y"], name="gemm_0", **attrs)]
    else:
        nodes = [
            onnx.helper.make_node("Gemm", gemm_inputs, ["Y0"], name="gemm_0", **attrs),
            onnx.helper.make_node(
                "Gemm",
                gemm_inputs,
                ["Y1"],
                name="gemm_1",
                alpha=alpha * 0.5,
                beta=beta,
                transA=trans_a,
                transB=trans_b,
            ),
            onnx.helper.make_node("Add", ["Y0", "Y1"], ["Y"], name="add_out"),
        ]

    outputs = [onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [m, n])]
    graph = onnx.helper.make_graph(nodes, "gemm_matmul_nbits_test", inputs, outputs, initializer=inits)
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 21)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    return model, feed


def _run(
    model: onnx.ModelProto, feed: dict[str, np.ndarray], output_names: list[str] | None = None
) -> list[np.ndarray]:
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    names = output_names if output_names is not None else ["Y"]
    return sess.run(names, feed)


class TestMatMulNBitsGemm(unittest.TestCase):
    def _verify(
        self,
        model: onnx.ModelProto,
        feed: dict[str, np.ndarray],
        *,
        quant_format=QuantFormat.QOperator,
        bits: int = 4,
        is_symmetric: bool = False,
        expected_op: str = "MatMulNBits",
        expected_gemm_left: int = 0,
        atol: float = 0.25,
    ) -> onnx.ModelProto:
        ref = _run(model, feed)[0]
        config = DefaultWeightOnlyQuantConfig(
            block_size=32,
            is_symmetric=is_symmetric,
            bits=bits,
            quant_format=quant_format,
            op_types_to_quantize=("MatMul", "Gemm"),
        )
        quantizer = MatMulNBitsQuantizer(copy.deepcopy(model), algo_config=config)
        quantizer.process()
        qmodel = quantizer.model.model
        onnx.checker.check_model(qmodel)

        ops = [n.op_type for n in qmodel.graph.node]
        self.assertEqual(ops.count("Gemm"), expected_gemm_left, f"Unexpected Gemm count in {ops}")
        if expected_gemm_left == 0:
            self.assertIn(expected_op, ops, f"Expected {expected_op} in {ops}")

        actual = _run(qmodel, feed)[0]
        mae = float(np.mean(np.abs(ref - actual)))
        self.assertLess(mae, atol, f"MAE {mae:.5f} exceeded {atol}")
        return qmodel

    def test_qop_transb1_1d_bias(self):
        model, feed = _build_gemm_model(trans_b=1, bias_mode="1d")
        self._verify(model, feed)

    def test_qop_transb0_no_bias_symmetric(self):
        model, feed = _build_gemm_model(trans_b=0, bias_mode="none")
        self._verify(model, feed, is_symmetric=True)

    def test_qop_alpha_beta_const_2d_bias(self):
        model, feed = _build_gemm_model(trans_b=1, alpha=0.5, beta=2.0, bias_mode="2d")
        self._verify(model, feed)

    def test_qop_alpha_beta_dynamic_bias(self):
        model, feed = _build_gemm_model(trans_b=1, alpha=1.5, beta=0.75, bias_mode="dynamic")
        qmodel = self._verify(model, feed)
        self.assertIn("Mul", [n.op_type for n in qmodel.graph.node])

    def test_qop_beta_zero_drops_bias(self):
        model, feed = _build_gemm_model(trans_b=1, alpha=1.0, beta=0.0, bias_mode="1d")
        qmodel = self._verify(model, feed)
        self.assertNotIn("Add", [n.op_type for n in qmodel.graph.node])

    def test_qop_transa1_skipped(self):
        model, feed = _build_gemm_model(trans_a=1, trans_b=1, bias_mode="1d")
        self._verify(model, feed, expected_gemm_left=1, atol=1e-5)

    def test_qop_shared_weight_different_alpha(self):
        model, feed = _build_gemm_model(trans_b=1, alpha=1.0, beta=1.0, bias_mode="1d", shared_weight=True)
        qmodel = self._verify(model, feed, atol=0.35)
        self.assertEqual([n.op_type for n in qmodel.graph.node].count("MatMulNBits"), 2)

    def test_qdq_transb1_1d_bias(self):
        model, feed = _build_gemm_model(trans_b=1, bias_mode="1d")
        self._verify(model, feed, quant_format=QuantFormat.QDQ, expected_op="DequantizeLinear")

    def test_qop_8bit_transb1(self):
        model, feed = _build_gemm_model(trans_b=1, bias_mode="1d")
        self._verify(model, feed, bits=8, atol=0.05)

    def test_overridable_default_bias_preserves_input(self):
        m, k, n = 4, 64, 32
        rng = np.random.default_rng(1)
        b_val = (rng.standard_normal((n, k)) * 0.2).astype(np.float32)
        c_default = np.ones((n,), dtype=np.float32)
        c_override = np.full((n,), 3.0, dtype=np.float32)
        a_zeros = np.zeros((m, k), dtype=np.float32)

        inputs = [
            onnx.helper.make_tensor_value_info("A", onnx.TensorProto.FLOAT, [m, k]),
            onnx.helper.make_tensor_value_info("C", onnx.TensorProto.FLOAT, [n]),
        ]
        inits = [
            onnx.numpy_helper.from_array(b_val, "B"),
            onnx.numpy_helper.from_array(c_default, "C"),
        ]
        nodes = [onnx.helper.make_node("Gemm", ["A", "B", "C"], ["Y"], name="gemm_0", transB=1, beta=2.0)]
        outputs = [onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [m, n])]
        graph = onnx.helper.make_graph(nodes, "gemm_overridable_bias", inputs, outputs, initializer=inits)
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 21)])
        model.ir_version = 10
        onnx.checker.check_model(model)

        for quant_format, expected_op in [
            (QuantFormat.QOperator, "MatMulNBits"),
            (QuantFormat.QDQ, "DequantizeLinear"),
        ]:
            with self.subTest(quant_format=quant_format):
                qmodel = self._verify(
                    model, {"A": a_zeros}, quant_format=quant_format, expected_op=expected_op, atol=1e-5
                )
                np.testing.assert_allclose(_run(qmodel, {"A": a_zeros})[0], 2.0, atol=1e-5)
                np.testing.assert_allclose(_run(qmodel, {"A": a_zeros, "C": c_override})[0], 6.0, atol=1e-5)

    def test_derived_name_collisions_do_not_substitute_tensors(self):
        m, k, n = 4, 64, 32
        rng = np.random.default_rng(2)
        a_val = rng.standard_normal((m, k)).astype(np.float32)
        b_val = np.full((n, k), 0.25, dtype=np.float32)
        b_t_unrelated = np.full((k, n), -0.5, dtype=np.float32)
        c_val = np.full((n,), 1.0, dtype=np.float32)
        c_beta2_unrelated = np.full((n,), -10.0, dtype=np.float32)

        inputs = [onnx.helper.make_tensor_value_info("A", onnx.TensorProto.FLOAT, [m, k])]
        inits = [
            onnx.numpy_helper.from_array(b_val, "B"),
            onnx.numpy_helper.from_array(b_t_unrelated, "B_T"),
            onnx.numpy_helper.from_array(c_val, "C"),
            onnx.numpy_helper.from_array(c_beta2_unrelated, "C_beta2"),
        ]
        nodes = [
            onnx.helper.make_node("Gemm", ["A", "B", "C"], ["Y0"], name="gemm_0", transB=1, beta=2.0),
            onnx.helper.make_node("Gemm", ["A", "B_T", "C_beta2"], ["Y1"], name="gemm_1", transB=0, beta=1.0),
            onnx.helper.make_node("Add", ["Y0", "Y1"], ["Y"], name="add_out"),
        ]
        outputs = [onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [m, n])]
        graph = onnx.helper.make_graph(nodes, "gemm_name_collision", inputs, outputs, initializer=inits)
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 21)])
        model.ir_version = 10
        onnx.checker.check_model(model)

        self._verify(model, {"A": a_val}, quant_format=QuantFormat.QOperator, atol=0.1)
        self._verify(model, {"A": a_val}, quant_format=QuantFormat.QDQ, expected_op="DequantizeLinear", atol=0.1)

    def test_unnamed_gemms_shared_weight_qdq_ssa_valid(self):
        m, k, n = 4, 64, 32
        rng = np.random.default_rng(3)
        a_val = rng.standard_normal((m, k)).astype(np.float32)
        b_val = (rng.standard_normal((n, k)) * 0.2).astype(np.float32)

        inputs = [onnx.helper.make_tensor_value_info("A", onnx.TensorProto.FLOAT, [m, k])]
        inits = [onnx.numpy_helper.from_array(b_val, "B")]
        nodes = [
            onnx.helper.make_node("Gemm", ["A", "B"], ["Y0"], transB=1),
            onnx.helper.make_node("Gemm", ["A", "B"], ["Y1"], transB=1),
            onnx.helper.make_node("Add", ["Y0", "Y1"], ["Y"]),
        ]
        outputs = [onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [m, n])]
        graph = onnx.helper.make_graph(nodes, "gemm_unnamed_shared_qdq", inputs, outputs, initializer=inits)
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 21)])
        model.ir_version = 10
        onnx.checker.check_model(model)

        self._verify(model, {"A": a_val}, quant_format=QuantFormat.QDQ, expected_op="DequantizeLinear", atol=0.3)

    def test_unnamed_gemms_dynamic_bias_mixed_dtypes(self):
        m, k, n = 4, 64, 32
        rng = np.random.default_rng(4)
        a32 = rng.standard_normal((m, k)).astype(np.float32)
        b32 = (rng.standard_normal((n, k)) * 0.2).astype(np.float32)
        c32 = (rng.standard_normal((m, n)) * 0.1).astype(np.float32)
        a16 = rng.standard_normal((m, k)).astype(np.float16)
        b16 = (rng.standard_normal((n, k)) * 0.2).astype(np.float16)
        c16 = (rng.standard_normal((m, n)) * 0.1).astype(np.float16)

        inputs = [
            onnx.helper.make_tensor_value_info("A32", onnx.TensorProto.FLOAT, [m, k]),
            onnx.helper.make_tensor_value_info("C32", onnx.TensorProto.FLOAT, [m, n]),
            onnx.helper.make_tensor_value_info("A16", onnx.TensorProto.FLOAT16, [m, k]),
            onnx.helper.make_tensor_value_info("C16", onnx.TensorProto.FLOAT16, [m, n]),
        ]
        inits = [
            onnx.numpy_helper.from_array(b32, "B32"),
            onnx.numpy_helper.from_array(b16, "B16"),
        ]
        nodes = [
            onnx.helper.make_node("Gemm", ["A32", "B32", "C32"], ["Y32"], transB=1, beta=0.5),
            onnx.helper.make_node("Gemm", ["A16", "B16", "C16"], ["Y16"], transB=1, beta=0.5),
        ]
        outputs = [
            onnx.helper.make_tensor_value_info("Y32", onnx.TensorProto.FLOAT, [m, n]),
            onnx.helper.make_tensor_value_info("Y16", onnx.TensorProto.FLOAT16, [m, n]),
        ]
        graph = onnx.helper.make_graph(nodes, "gemm_mixed_dtype_beta", inputs, outputs, initializer=inits)
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 21)])
        model.ir_version = 10
        onnx.checker.check_model(model)

        feed = {"A32": a32, "C32": c32, "A16": a16, "C16": c16}
        ref32, ref16 = _run(model, feed, ["Y32", "Y16"])

        config = DefaultWeightOnlyQuantConfig(
            block_size=32,
            bits=4,
            quant_format=QuantFormat.QOperator,
            op_types_to_quantize=("MatMul", "Gemm"),
        )
        quantizer = MatMulNBitsQuantizer(model, algo_config=config)
        quantizer.process()
        qmodel = quantizer.model.model
        onnx.checker.check_model(qmodel)

        out32, out16 = _run(qmodel, feed, ["Y32", "Y16"])
        self.assertLess(float(np.mean(np.abs(ref32 - out32))), 0.25)
        self.assertLess(float(np.mean(np.abs(ref16.astype(np.float32) - out16.astype(np.float32)))), 0.25)


if __name__ == "__main__":
    unittest.main(verbosity=2)
