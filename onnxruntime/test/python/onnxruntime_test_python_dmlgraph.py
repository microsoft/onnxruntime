# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import unittest

import numpy as np
from helper import get_name
from onnx import TensorProto
from onnx import helper as onnx_helper

import onnxruntime as onnxrt


class DmlGraphHelper:
    def __init__(
        self,
        ort_session: onnxrt.InferenceSession,
        input_and_output_shape: dict[str, list[int]],
        device_id: int = 0,
    ):
        self.input_names = [input.name for input in ort_session.get_inputs()]
        self.output_names = [output.name for output in ort_session.get_outputs()]

        self.input_and_output_shape = input_and_output_shape
        self.io_numpy_type = self.get_io_numpy_type_map(ort_session)
        self.io_binding = ort_session.io_binding()
        self.io_ort_value = {}

        for name in self.input_names + self.output_names:
            ort_value = onnxrt.OrtValue.ortvalue_from_shape_and_type(
                input_and_output_shape[name], self.io_numpy_type[name], "dml", device_id
            )
            self.io_ort_value[name] = ort_value
            if name in self.input_names:
                self.io_binding.bind_ortvalue_input(name, ort_value)
            else:
                self.io_binding.bind_ortvalue_output(name, ort_value)

    def get_io_numpy_type_map(self, ort_session: onnxrt.InferenceSession):
        ort_type_to_numpy_type = {
            "tensor(int64)": np.longlong,
            "tensor(int32)": np.intc,
            "tensor(float)": np.float32,
            "tensor(float16)": np.float16,
        }

        name_to_numpy_type = {}
        for _input in ort_session.get_inputs():
            name_to_numpy_type[_input.name] = ort_type_to_numpy_type[_input.type]

        for output in ort_session.get_outputs():
            name_to_numpy_type[output.name] = ort_type_to_numpy_type[output.type]

        return name_to_numpy_type

    def update_inputs(self, inputs: dict[str, np.ndarray]):
        for input_name in self.input_names:
            self.io_ort_value[input_name].update_inplace(inputs[input_name])

    def get_output(self, output_name: str):
        return self.io_ort_value[output_name].numpy()


class TestInferenceSessionWithDmlGraph(unittest.TestCase):
    def test_ort_value_update_in_place(self):
        x0 = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        ortvalue_cpu = onnxrt.OrtValue.ortvalue_from_numpy(x0)
        np.testing.assert_allclose(ortvalue_cpu.numpy(), x0)

        x1 = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]], dtype=np.float32)
        ortvalue_cpu.update_inplace(x1)
        np.testing.assert_allclose(ortvalue_cpu.numpy(), x1)

        if "DmlExecutionProvider" in onnxrt.get_available_providers():
            ortvalue_gpu = onnxrt.OrtValue.ortvalue_from_numpy(x0, "dml", 0)
            np.testing.assert_allclose(ortvalue_gpu.numpy(), x0)

            ortvalue_gpu.update_inplace(x1)
            np.testing.assert_allclose(ortvalue_gpu.numpy(), x1)

    def test_select_ep_to_run_dml_graph(self):
        if "DmlExecutionProvider" in onnxrt.get_available_providers():
            providers = ["DmlExecutionProvider"]
            self.run_model_with_dml_graph(providers)
            self.run_model_with_dml_graph_annotation(providers)

    def run_model_with_dml_graph(self, providers):
        INPUT_SIZE = 1280  # noqa: N806
        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]] * INPUT_SIZE, dtype=np.float32)
        y = np.array([[0.0], [0.0], [0.0]] * INPUT_SIZE, dtype=np.float32)
        x_ortvalue = onnxrt.OrtValue.ortvalue_from_numpy(x, "dml", 0)
        y_ortvalue = onnxrt.OrtValue.ortvalue_from_numpy(y, "dml", 0)

        onnxrt.set_default_logger_severity(0)
        sess_options = onnxrt.SessionOptions()
        sess_options.add_session_config_entry("ep.dml.enable_graph_capture", "1")
        session = onnxrt.InferenceSession(get_name("matmul_2.onnx"), providers=providers, sess_options=sess_options)
        io_binding = session.io_binding()

        # Bind the input and output
        io_binding.bind_ortvalue_input("X", x_ortvalue)
        io_binding.bind_ortvalue_output("Y", y_ortvalue)

        ro = onnxrt.RunOptions()

        # One regular run for the necessary memory allocation and dml graph capturing
        session.run_with_iobinding(io_binding, ro)
        expected_y = np.array([[5.0], [11.0], [17.0]] * INPUT_SIZE, dtype=np.float32)
        np.testing.assert_allclose(y_ortvalue.numpy(), expected_y, rtol=1e-05, atol=1e-05)

        # After capturing, DML graph replay happens from this Run onwards
        session.run_with_iobinding(io_binding, ro)
        np.testing.assert_allclose(y_ortvalue.numpy(), expected_y, rtol=1e-05, atol=1e-05)

        # Update input and then replay DML graph
        x_ortvalue.update_inplace(
            np.array(
                [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]] * INPUT_SIZE,
                dtype=np.float32,
            )
        )
        session.run_with_iobinding(io_binding, ro)
        np.testing.assert_allclose(
            y_ortvalue.numpy(),
            np.array([[50.0], [110.0], [170.0]] * INPUT_SIZE, dtype=np.float32),
            rtol=1e-05,
            atol=1e-05,
        )

    def run_model_with_dml_graph_annotation(self, providers):
        INPUT_SIZE = 1280  # noqa: N806

        x_base = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
        y_base = [[0.0], [0.0], [0.0], [0.0]]
        expected_y_base = [[5.0], [11.0], [17.0], [23.0]]

        x_base_mul_10 = [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0], [70.0, 80.0]]
        expected_y_base_mul_10 = [[50.0], [110.0], [170.0], [230.0]]

        test_num = 4

        x_ortvalues = []
        y_ortvalues = []
        for i in range(test_num):
            x = np.array(x_base[: i + 1][:] * INPUT_SIZE, dtype=np.float32)
            y = np.array(y_base[: i + 1][:] * INPUT_SIZE, dtype=np.float32)
            x_ortvalues.append(onnxrt.OrtValue.ortvalue_from_numpy(x, "dml", 0))
            y_ortvalues.append(onnxrt.OrtValue.ortvalue_from_numpy(y, "dml", 0))

        onnxrt.set_default_logger_severity(0)
        sess_options = onnxrt.SessionOptions()
        sess_options.add_session_config_entry("ep.dml.enable_graph_capture", "1")
        session = onnxrt.InferenceSession(get_name("matmul_2.onnx"), providers=providers, sess_options=sess_options)
        io_bindings = [session.io_binding()] * test_num
        ro = onnxrt.RunOptions()

        # Regular run to capture DML graph
        for i in range(test_num):
            io_bindings[i].bind_ortvalue_input("X", x_ortvalues[i])
            io_bindings[i].bind_ortvalue_output("Y", y_ortvalues[i])
            # TODO: Temporarily remove the default dml graph capture test for the first regular run
            # because it fails on a training CI. Need to investigate the root cause.
            ro.add_run_config_entry("gpu_graph_id", str(i + 1))
            io_bindings[i].synchronize_inputs()
            session.run_with_iobinding(io_bindings[i], ro)
            io_bindings[i].synchronize_outputs()
            expected_y = np.array(expected_y_base[: i + 1][:] * INPUT_SIZE, dtype=np.float32)
            np.testing.assert_allclose(y_ortvalues[i].numpy(), expected_y, rtol=1e-05, atol=1e-05)

        del ro
        ro = onnxrt.RunOptions()

        # After capturing, DML graph replay happens from this Run onwards
        for i in range(test_num):
            # Update input and then replay DML graph
            x_ortvalues[i].update_inplace(np.array(x_base_mul_10[: i + 1][:] * INPUT_SIZE, dtype=np.float32))
            ro.add_run_config_entry("gpu_graph_id", str(i + 1))
            io_bindings[i].synchronize_inputs()
            session.run_with_iobinding(io_bindings[i], ro)
            io_bindings[i].synchronize_outputs()
            expected_y = np.array(expected_y_base_mul_10[: i + 1][:] * INPUT_SIZE, dtype=np.float32)
            np.testing.assert_allclose(y_ortvalues[i].numpy(), expected_y, rtol=1e-05, atol=1e-05)


def _make_split_sigmoid_mul_model(num_chunks: int, index: int, sigmoid_first: bool) -> bytes:
    names = [f"c{i}" for i in range(num_chunks)]
    mul_inputs = ["sig", names[index]] if sigmoid_first else [names[index], "sig"]
    nodes = [
        onnx_helper.make_node("Split", ["x"], names, axis=1),
        onnx_helper.make_node("Sigmoid", [names[-1]], ["sig"]),
        onnx_helper.make_node("Mul", mul_inputs, ["y"]),
    ]
    graph = onnx_helper.make_graph(
        nodes,
        "split_sigmoid_mul",
        [onnx_helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4 * num_chunks, 4])],
        [onnx_helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 4])],
    )
    model = onnx_helper.make_model(graph, opset_imports=[onnx_helper.make_opsetid("", 17)], ir_version=8)
    return model.SerializeToString()


@unittest.skipUnless("DmlExecutionProvider" in onnxrt.get_available_providers(), "DML EP is not available")
class TestDmlSplitSigmoidMul(unittest.TestCase):
    def test_split_sigmoid_mul_output_identity(self):
        for num_chunks in (2, 3):
            ramp = (np.arange(4 * num_chunks * 4, dtype=np.float32).reshape(1, 4 * num_chunks, 4) - 7.0) / 5.0
            zeros_vs_ramp = ramp.copy()
            zeros_vs_ramp[:, : 4 * (num_chunks - 1), :] = 0.0
            datasets = (("ramp", ramp), ("zeros_vs_ramp", zeros_vs_ramp))
            for index in range(num_chunks):
                for sigmoid_first in (False, True):
                    so = onnxrt.SessionOptions()
                    so.graph_optimization_level = onnxrt.GraphOptimizationLevel.ORT_DISABLE_ALL
                    so.enable_mem_pattern = False
                    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
                    sess = onnxrt.InferenceSession(
                        _make_split_sigmoid_mul_model(num_chunks, index, sigmoid_first),
                        sess_options=so,
                        providers=["DmlExecutionProvider"],
                    )
                    for data_name, x in datasets:
                        with self.subTest(k=num_chunks, data=data_name, index=index, sigmoid_first=sigmoid_first):
                            chunks = np.split(x, num_chunks, axis=1)
                            sig = 1.0 / (1.0 + np.exp(-chunks[-1]))
                            expected = chunks[index] * sig
                            (actual,) = sess.run(None, {"x": x})
                            self.assertTrue(np.isfinite(actual).all(), "output y has non-finite values")
                            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5, equal_nan=False)


def _make_topk_consumer_model() -> bytes:
    initializers = [
        onnx_helper.make_tensor("k", TensorProto.INT64, [1], [4]),
        onnx_helper.make_tensor("axes", TensorProto.INT64, [1], [2]),
        onnx_helper.make_tensor("w", TensorProto.FLOAT, [1, 1, 4], [1.0, 2.0, 3.0, 4.0]),
    ]
    nodes = [
        onnx_helper.make_node("TopK", ["x", "k"], ["v", "i"], axis=2),
        onnx_helper.make_node("Cast", ["i"], ["fi"], to=TensorProto.FLOAT),
        onnx_helper.make_node("Mul", ["fi", "w"], ["wi"]),
        onnx_helper.make_node("ReduceSum", ["v", "axes"], ["sv"], keepdims=0),
        onnx_helper.make_node("ReduceSum", ["wi", "axes"], ["si"], keepdims=0),
    ]
    graph = onnx_helper.make_graph(
        nodes,
        "topk_consumer",
        [onnx_helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 6, 8])],
        [
            onnx_helper.make_tensor_value_info("sv", TensorProto.FLOAT, [1, 6]),
            onnx_helper.make_tensor_value_info("si", TensorProto.FLOAT, [1, 6]),
        ],
        initializer=initializers,
    )
    model = onnx_helper.make_model(graph, opset_imports=[onnx_helper.make_opsetid("", 17)], ir_version=8)
    return model.SerializeToString()


# Guards that patching multi-output producers does not corrupt a producer whose outputs have
# different element types (float values, int64 indices). Both outputs are consumed here, so the
# DML EP adds an identity per output, and each identity must keep the element type of its output.
@unittest.skipUnless("DmlExecutionProvider" in onnxrt.get_available_providers(), "DML EP is not available")
class TestDmlTopKConsumer(unittest.TestCase):
    def test_topk_outputs_are_not_swapped(self):
        x = np.random.default_rng(12).normal(size=(1, 6, 8)).astype(np.float32)
        so = onnxrt.SessionOptions()
        so.graph_optimization_level = onnxrt.GraphOptimizationLevel.ORT_DISABLE_ALL
        so.enable_mem_pattern = False
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        sess = onnxrt.InferenceSession(
            _make_topk_consumer_model(),
            sess_options=so,
            providers=["DmlExecutionProvider"],
        )
        self.assertEqual(sess.get_providers()[0], "DmlExecutionProvider")
        sv, si = sess.run(None, {"x": x})

        order = np.argsort(-x, axis=2, kind="stable")[:, :, :4]
        values = np.take_along_axis(x, order, axis=2)
        expected_sv = values.sum(axis=2)
        expected_si = (order * np.arange(1, 5)).sum(axis=2).astype(np.float32)

        self.assertTrue(np.isfinite(sv).all() and np.isfinite(si).all())
        np.testing.assert_allclose(sv, expected_sv, rtol=0, atol=1e-5)
        np.testing.assert_allclose(si, expected_si, rtol=0, atol=1e-5)


def _dml_only_session(model: bytes):
    so = onnxrt.SessionOptions()
    so.graph_optimization_level = onnxrt.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.enable_mem_pattern = False
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    return onnxrt.InferenceSession(model, sess_options=so, providers=["DmlExecutionProvider"])


def _make_split_model(num_chunks: int, graph_outputs: list[str], consumer_nodes: list) -> bytes:
    names = [f"c{i}" for i in range(num_chunks)]
    nodes = [onnx_helper.make_node("Split", ["x"], names, axis=1, num_outputs=num_chunks)] + consumer_nodes
    graph = onnx_helper.make_graph(
        nodes,
        "split_multi_output",
        [onnx_helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4 * num_chunks, 4])],
        [onnx_helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 4, 4]) for name in graph_outputs],
    )
    model = onnx_helper.make_model(graph, opset_imports=[onnx_helper.make_opsetid("", 18)], ir_version=8)
    return model.SerializeToString()


# Neighbouring shapes for the multi-output workaround: the producer wired to several consumers, to a
# single consumer plus a graph output, and to two consumers of the same output. The first and last
# are the shapes that decide the gate, so they are checked here rather than only in the reported repro.
@unittest.skipUnless("DmlExecutionProvider" in onnxrt.get_available_providers(), "DML EP is not available")
class TestDmlMultiOutputEdges(unittest.TestCase):
    def test_single_consumed_output_with_graph_output(self):
        # Only c0 is consumed; c1 is only a graph output, so no identity is inserted for c1.
        x = np.random.default_rng(41).normal(size=(1, 8, 4)).astype(np.float32)
        model = _make_split_model(
            2,
            ["y", "c1"],
            [
                onnx_helper.make_node("Sigmoid", ["c0"], ["s"]),
                onnx_helper.make_node("Mul", ["s", "s"], ["y"]),
            ],
        )
        sess = _dml_only_session(model)
        self.assertEqual(sess.get_providers()[0], "DmlExecutionProvider")
        y, c1 = sess.run(None, {"x": x})
        sigmoid = 1.0 / (1.0 + np.exp(-x[:, :4].astype(np.float64)))
        np.testing.assert_allclose(y, sigmoid * sigmoid, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(c1, x[:, 4:], rtol=1e-5, atol=1e-5)

    def test_three_outputs_consumed_by_different_nodes(self):
        x = np.random.default_rng(42).normal(size=(1, 12, 4)).astype(np.float32)
        model = _make_split_model(
            3,
            ["y"],
            [
                onnx_helper.make_node("Sigmoid", ["c2"], ["s"]),
                onnx_helper.make_node("Mul", ["c0", "s"], ["m"]),
                onnx_helper.make_node("Neg", ["c1"], ["n"]),
                onnx_helper.make_node("Add", ["m", "n"], ["y"]),
            ],
        )
        sess = _dml_only_session(model)
        self.assertEqual(sess.get_providers()[0], "DmlExecutionProvider")
        (y,) = sess.run(None, {"x": x})
        sigmoid = 1.0 / (1.0 + np.exp(-x[:, 8:12].astype(np.float64)))
        np.testing.assert_allclose(y, x[:, :4] * sigmoid - x[:, 4:8], rtol=1e-5, atol=1e-5)

    def test_several_consumers_share_one_producer_output(self):
        x = np.random.default_rng(43).normal(size=(1, 8, 4)).astype(np.float32)
        model = _make_split_model(
            2,
            ["y"],
            [
                onnx_helper.make_node("Relu", ["c0"], ["r"]),
                onnx_helper.make_node("Neg", ["c0"], ["n"]),
                onnx_helper.make_node("Add", ["r", "n"], ["t"]),
                onnx_helper.make_node("Sigmoid", ["c1"], ["s"]),
                onnx_helper.make_node("Add", ["t", "s"], ["y"]),
            ],
        )
        sess = _dml_only_session(model)
        self.assertEqual(sess.get_providers()[0], "DmlExecutionProvider")
        (y,) = sess.run(None, {"x": x})
        sigmoid = 1.0 / (1.0 + np.exp(-x[:, 4:].astype(np.float64)))
        np.testing.assert_allclose(y, np.maximum(x[:, :4], 0) - x[:, :4] + sigmoid, rtol=1e-5, atol=1e-5)

    def test_consumer_and_graph_output_of_the_same_producer(self):
        # c1 is consumed by Sigmoid and is also a graph output; only consumer edges are redirected.
        x = np.random.default_rng(44).normal(size=(1, 8, 4)).astype(np.float32)
        model = _make_split_model(
            2,
            ["y", "c1"],
            [
                onnx_helper.make_node("Sigmoid", ["c1"], ["s"]),
                onnx_helper.make_node("Mul", ["c0", "s"], ["y"]),
            ],
        )
        sess = _dml_only_session(model)
        self.assertEqual(sess.get_providers()[0], "DmlExecutionProvider")
        y, c1 = sess.run(None, {"x": x})
        sigmoid = 1.0 / (1.0 + np.exp(-x[:, 4:].astype(np.float64)))
        np.testing.assert_allclose(y, x[:, :4] * sigmoid, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(c1, x[:, 4:], rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
