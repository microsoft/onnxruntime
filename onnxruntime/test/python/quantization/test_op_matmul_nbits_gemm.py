#!/usr/bin/env python
# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------

import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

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

    inputs = [helper.make_tensor_value_info("A", TensorProto.FLOAT, list(a_shape))]
    inits = [numpy_helper.from_array(b_val, "B")]
    feed = {"A": a_val}

    gemm_inputs = ["A", "B"]
    if bias_mode == "1d":
        c_val = (rng.standard_normal((n,)) * 0.1).astype(np.float32)
        inits.append(numpy_helper.from_array(c_val, "C"))
        gemm_inputs.append("C")
    elif bias_mode == "2d":
        c_val = (rng.standard_normal((1, n)) * 0.1).astype(np.float32)
        inits.append(numpy_helper.from_array(c_val, "C"))
        gemm_inputs.append("C")
    elif bias_mode == "dynamic":
        c_val = (rng.standard_normal((m, n)) * 0.1).astype(np.float32)
        inputs.append(helper.make_tensor_value_info("C", TensorProto.FLOAT, [m, n]))
        feed["C"] = c_val
        gemm_inputs.append("C")

    attrs = {"alpha": alpha, "beta": beta, "transA": trans_a, "transB": trans_b}
    if not shared_weight:
        nodes = [helper.make_node("Gemm", gemm_inputs, ["Y"], name="gemm_0", **attrs)]
    else:
        nodes = [
            helper.make_node("Gemm", gemm_inputs, ["Y0"], name="gemm_0", **attrs),
            helper.make_node(
                "Gemm",
                gemm_inputs,
                ["Y1"],
                name="gemm_1",
                alpha=alpha * 0.5,
                beta=beta,
                transA=trans_a,
                transB=trans_b,
            ),
            helper.make_node("Add", ["Y0", "Y1"], ["Y"], name="add_out"),
        ]

    outputs = [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m, n])]
    graph = helper.make_graph(nodes, "gemm_matmul_nbits_test", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    return model, feed


def _run(model: onnx.ModelProto, feed: dict[str, np.ndarray]) -> np.ndarray:
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return sess.run(["Y"], feed)[0]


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
        ref = _run(model, feed)
        config = DefaultWeightOnlyQuantConfig(
            block_size=32,
            is_symmetric=is_symmetric,
            bits=bits,
            quant_format=quant_format,
            op_types_to_quantize=("MatMul", "Gemm"),
        )
        quantizer = MatMulNBitsQuantizer(model, algo_config=config)
        quantizer.process()
        qmodel = quantizer.model.model
        onnx.checker.check_model(qmodel)

        ops = [n.op_type for n in qmodel.graph.node]
        self.assertEqual(ops.count("Gemm"), expected_gemm_left, f"Unexpected Gemm count in {ops}")
        if expected_gemm_left == 0:
            self.assertIn(expected_op, ops, f"Expected {expected_op} in {ops}")

        actual = _run(qmodel, feed)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
