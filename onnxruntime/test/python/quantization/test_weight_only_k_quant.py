#!/usr/bin/env python
# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------

import unittest
from importlib.util import find_spec

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from onnxruntime import InferenceSession
from onnxruntime.quantization.neural_compressor.weight_only import (
    make_matmul_weight_only_node,
    quant_tensor,
    quant_tensor_k_quant_cpu,
    quant_tensor_k_quant_cuda,
)

GROUP_SIZE = 32


def dequantize(q_weight, scale, zero_point):
    return (q_weight - zero_point.astype(np.float64)) * scale


def squared_error(quantized, data):
    return np.sum((dequantize(*quantized) - data.reshape(-1, GROUP_SIZE)) ** 2)


class TestWeightOnlyKQuant(unittest.TestCase):
    @staticmethod
    def weights():
        # Heavy-tailed, like the weights of a trained transformer.
        return (np.random.default_rng(0).standard_t(4, size=(256, 512)) * 0.02).astype(np.float32)

    def test_matmul_nbits_4bit_zero_points_are_packed_per_output_channel(self):
        zero_points = np.array([[1, 2, 3], [4, 5, 6], [9, 10, 11]], dtype=np.uint8)
        node = helper.make_node("MatMul", ["x", "weight"], ["y"])
        for width, packed in (
            (32, [[0x81], [0x84]]),
            (64, [[0x21], [0x54]]),
            (96, [[0x21, 0x83], [0x54, 0x86]]),
            (65, [[0x21, 0x83], [0x54, 0x86], [0xA9, 0x8B]]),
        ):
            channels = len(packed)
            with self.subTest(width=width, channels=channels):
                k_blocks = (width + GROUP_SIZE - 1) // GROUP_SIZE
                zps = zero_points[:channels, :k_blocks]
                codes = np.full((channels * k_blocks, GROUP_SIZE), 8, dtype=np.uint8)
                scales = np.full((channels * k_blocks, 1), 0.125, dtype=np.float32)
                quantized, initializers = make_matmul_weight_only_node(
                    node, (width, channels), 4, GROUP_SIZE, k_blocks, codes, scales, zps.reshape(-1, 1)
                )
                actual = numpy_helper.to_array(next(t for t in initializers if t.name == quantized.input[3]))
                np.testing.assert_array_equal(actual, np.array(packed, dtype=np.uint8))

                graph = helper.make_graph(
                    [quantized],
                    "matmul_nbits_zero_point_layout",
                    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, width])],
                    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, channels])],
                    initializers,
                )
                model = helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]
                )
                runtime = InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
                (output,) = runtime.run(None, {"x": np.ones((1, width), dtype=np.float32)})
                # Only the first K weights are valid, even if the packed last block is full.
                weights = np.repeat((8 - zps.astype(np.float32)) * 0.125, GROUP_SIZE, axis=1)
                expected = weights[:, :width].sum(axis=1)
                np.testing.assert_array_equal(output, expected[None, :])

    def test_quant_tensor_k_quant_cpu_returns_valid_codes(self):
        data = self.weights()
        groups = data.size // GROUP_SIZE
        for num_bits in (4, 8):
            with self.subTest(num_bits=num_bits):
                q_weight, scale, zero_point = quant_tensor_k_quant_cpu(data, num_bits, GROUP_SIZE)
                self.assertEqual(q_weight.shape, (groups, GROUP_SIZE))
                self.assertEqual(scale.shape, (groups, 1))
                self.assertEqual(zero_point.shape, (groups, 1))
                self.assertEqual(zero_point.dtype, np.uint8)
                self.assertTrue(np.all(q_weight == np.round(q_weight)))
                self.assertTrue(np.all((q_weight >= 0) & (q_weight <= 2**num_bits - 1)))
                self.assertTrue(np.all(zero_point <= 2**num_bits - 1))
                self.assertTrue(np.all(scale > 0))

    def test_quant_tensor_k_quant_cpu_beats_min_max_rounding(self):
        data = self.weights()
        for num_bits in (4, 8):
            with self.subTest(num_bits=num_bits):
                k_quant_error = squared_error(quant_tensor_k_quant_cpu(data, num_bits, GROUP_SIZE), data)
                rtn_error = squared_error(quant_tensor(data, num_bits, GROUP_SIZE, "asym", "uint"), data)
                self.assertLess(k_quant_error, 0.97 * rtn_error)

    def test_quant_tensor_k_quant_cpu_fits_scale_to_stored_codes(self):
        data = self.weights()
        x = data.reshape(-1, GROUP_SIZE).astype(np.float64)
        # k_quant weights each value by the group's RMS plus its magnitude.
        weights = np.sqrt(np.mean(x**2, axis=1, keepdims=True)) + np.abs(x)
        for num_bits in (4, 8):
            with self.subTest(num_bits=num_bits):
                q_weight, scale, zero_point = quant_tensor_k_quant_cpu(data, num_bits, GROUP_SIZE)
                levels = q_weight - zero_point
                sum_xl = np.sum(weights * levels * x, axis=1, keepdims=True)
                sum_l2 = np.sum(weights * levels**2, axis=1, keepdims=True)
                np.testing.assert_allclose(scale, sum_xl / sum_l2, rtol=1e-5)

    def test_quant_tensor_k_quant_cpu_does_not_clip_when_group_is_one_signed(self):
        data = np.stack([np.linspace(0.5, 1.0, GROUP_SIZE), -np.linspace(0.5, 1.0, GROUP_SIZE), np.zeros(GROUP_SIZE)])
        data = data.astype(np.float32)
        q_weight, scale, zero_point = quant_tensor_k_quant_cpu(data, 4, GROUP_SIZE)
        error = np.abs(dequantize(q_weight, scale, zero_point) - data)
        self.assertTrue(np.all(error <= scale / 2 + 1e-6))

    def test_quant_tensor_k_quant_cpu_does_not_overflow_when_group_is_large(self):
        data = np.linspace(-1, 1, GROUP_SIZE, dtype=np.float32).reshape(1, GROUP_SIZE) * np.float32(1e14)
        error = squared_error(quant_tensor_k_quant_cpu(data, 4, GROUP_SIZE), data)
        self.assertLess(error / np.sum(data.astype(np.float64) ** 2), 0.01)

    def test_quant_tensor_k_quant_cpu_is_scale_invariant(self):
        data = self.weights()
        q_weight, scale, zero_point = quant_tensor_k_quant_cpu(data, 4, GROUP_SIZE)
        # Scaling by a power of 2 is exact, so very large or tiny groups must get the same codes.
        for exponent in (-64, 64):
            with self.subTest(exponent=exponent):
                scaled = quant_tensor_k_quant_cpu(data * np.float32(2.0**exponent), 4, GROUP_SIZE)
                np.testing.assert_array_equal(scaled[0], q_weight)
                np.testing.assert_array_equal(scaled[2], zero_point)
                np.testing.assert_array_equal(scaled[1], scale * 2.0**exponent)

    def test_quant_tensor_k_quant_cpu_quantizes_groups_too_small_for_a_normal_scale_as_zeros(self):
        tiny = np.finfo(np.float32).tiny
        # Subnormal weights, normal weights too small for a normal scale, and normal weights big enough for one.
        data = np.stack(
            [np.tile([3.2e-39, -3.2e-39], GROUP_SIZE // 2), np.full(GROUP_SIZE, tiny), np.full(GROUP_SIZE, 512 * tiny)]
        ).astype(np.float32)
        for num_bits in (4, 8):
            with self.subTest(num_bits=num_bits):
                q_weight, scale, zero_point = quant_tensor_k_quant_cpu(data, num_bits, GROUP_SIZE)
                self.assertTrue(np.all(scale.astype(np.float32) >= tiny))
                dequantized = dequantize(q_weight, scale, zero_point)
                np.testing.assert_array_equal(dequantized[:2], 0)
                np.testing.assert_allclose(dequantized[2], data[2], rtol=1e-6)

    @unittest.skipUnless(find_spec("cupy") and find_spec("torch"), "requires cupy and torch")
    def test_quant_tensor_k_quant_cuda_matches_cpu(self):
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        data = self.weights()
        for num_bits in (4, 8):
            with self.subTest(num_bits=num_bits):
                cpu = quant_tensor_k_quant_cpu(data, num_bits, GROUP_SIZE)
                cuda = quant_tensor_k_quant_cuda(data, num_bits, GROUP_SIZE)
                # Float32 sums may round differently on the GPU and flip a near-tie between two candidates.
                same_groups = np.mean(np.all(cuda[0] == cpu[0], axis=1) & (cuda[2] == cpu[2])[:, 0])
                self.assertGreater(same_groups, 0.99)
                self.assertAlmostEqual(squared_error(cuda, data) / squared_error(cpu, data), 1.0, delta=1e-3)


if __name__ == "__main__":
    unittest.main()
