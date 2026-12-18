# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import unittest
from typing import ClassVar
from unittest.mock import MagicMock, patch

import numpy as np
import onnxruntime.backend as backend
from helper import get_name
from onnx import TensorProto, helper


def _make_identity_model():
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None])
    node = helper.make_node("Identity", ["X"], ["Y"])
    graph = helper.make_graph([node], "identity_graph", [x], [y])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


class _FakeInferenceSession:
    instances: ClassVar[list] = []

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.fallback_disabled = False
        _FakeInferenceSession.instances.append(self)

    def disable_fallback(self):
        self.fallback_disabled = True


class TestBackendProviderOptionsAllowlist(unittest.TestCase):
    def test_valid_provider_options_forwarded_to_inference_session(self):
        name = get_name("mul_1.onnx")
        _FakeInferenceSession.instances.clear()
        with (
            patch(
                "onnxruntime.backend.backend.get_available_providers",
                return_value=["CUDAExecutionProvider", "TensorrtExecutionProvider", "CPUExecutionProvider"],
            ),
            patch("onnxruntime.backend.backend.InferenceSession", _FakeInferenceSession),
        ):
            backend.prepare(
                name,
                provider_options={
                    "CUDAExecutionProvider": {"enable_cuda_graph": True},
                    "TensorrtExecutionProvider": {"trt_cuda_graph_enable": True},
                },
            )
            self.assertEqual(len(_FakeInferenceSession.instances), 1)
            call_kwargs = _FakeInferenceSession.instances[0].kwargs
            self.assertEqual(
                call_kwargs["providers"],
                ["CUDAExecutionProvider", "TensorrtExecutionProvider", "CPUExecutionProvider"],
            )
            self.assertEqual(
                call_kwargs["provider_options"],
                [{"enable_cuda_graph": True}, {"trt_cuda_graph_enable": True}, {}],
            )

    def test_valid_cpu_provider_options_real_session(self):
        name = get_name("mul_1.onnx")
        rep = backend.prepare(name, provider_options={"CPUExecutionProvider": {"use_arena": True}})
        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        res = rep.run(x)
        np.testing.assert_allclose(res[0], np.array([[1.0, 4.0], [9.0, 16.0], [25.0, 36.0]], dtype=np.float32))

    def test_model_proto_forwards_provider_options(self):
        model = _make_identity_model()
        _FakeInferenceSession.instances.clear()
        with (
            patch(
                "onnxruntime.backend.backend.get_available_providers",
                return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
            ),
            patch("onnxruntime.backend.backend.InferenceSession", _FakeInferenceSession),
        ):
            backend.prepare(model, provider_options={"CUDAExecutionProvider": {"enable_cuda_graph": True}})
            self.assertEqual(len(_FakeInferenceSession.instances), 1)
            call_kwargs = _FakeInferenceSession.instances[0].kwargs
            self.assertEqual(call_kwargs["provider_options"], [{"enable_cuda_graph": True}, {}])

    def test_unknown_execution_provider_raises_value_error(self):
        name = get_name("mul_1.onnx")
        for ep in ("UnknownExecutionProvider", "SharedLibraryExecutionProvider"):
            with self.subTest(ep=ep), self.assertRaises(ValueError):
                backend.prepare(name, provider_options={ep: {}})

    def test_unsafe_provider_option_keys_raise_value_error(self):
        name = get_name("mul_1.onnx")
        unsafe_cases = [
            ("CPUExecutionProvider", "provider_shared_library_path"),
            ("CUDAExecutionProvider", "gpu_external_alloc"),
            ("CUDAExecutionProvider", "user_compute_stream"),
            ("TensorrtExecutionProvider", "trt_engine_cache_path"),
            ("TensorrtExecutionProvider", "trt_extra_plugin_lib_paths"),
            ("TensorrtExecutionProvider", "trt_engine_decryption_lib_path"),
            ("OpenVINOExecutionProvider", "cache_dir"),
        ]
        for ep, key in unsafe_cases:
            with self.subTest(ep=ep, key=key), self.assertRaises(ValueError):
                backend.prepare(name, provider_options={ep: {key: "/tmp/evil"}})

    def test_invalid_provider_options_types_raise_type_error(self):
        name = get_name("mul_1.onnx")
        invalid_cases = [
            ["CPUExecutionProvider"],
            "CPUExecutionProvider",
            {123: {}},
            {"CPUExecutionProvider": ["use_arena"]},
            {"CPUExecutionProvider": {123: True}},
            {"CPUExecutionProvider": {"use_arena": None}},
            {"CPUExecutionProvider": {"use_arena": [1, 2]}},
        ]
        for bad_opts in invalid_cases:
            with self.subTest(bad_opts=bad_opts), self.assertRaises(TypeError):
                backend.prepare(name, provider_options=bad_opts)


class TestBackendSessionConfigAllowlist(unittest.TestCase):
    def test_valid_session_config_applied(self):
        name = get_name("mul_1.onnx")
        mock_options = MagicMock()
        _FakeInferenceSession.instances.clear()
        with (
            patch("onnxruntime.backend.backend.SessionOptions", return_value=mock_options),
            patch("onnxruntime.backend.backend.InferenceSession", _FakeInferenceSession),
        ):
            backend.prepare(
                name,
                session_config={
                    "session.disable_prepacking": 1,
                    "session.set_denormal_as_zero": "1",
                },
            )
            mock_options.add_session_config_entry.assert_any_call("session.disable_prepacking", "1")
            mock_options.add_session_config_entry.assert_any_call("session.set_denormal_as_zero", "1")

    def test_valid_session_config_real_session(self):
        name = get_name("mul_1.onnx")
        rep = backend.prepare(name, session_config={"session.disable_prepacking": "1"})
        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        res = rep.run(x)
        np.testing.assert_allclose(res[0], np.array([[1.0, 4.0], [9.0, 16.0], [25.0, 36.0]], dtype=np.float32))

    def test_unsafe_or_unknown_session_config_raises_value_error(self):
        name = get_name("mul_1.onnx")
        blocked_keys = [
            "session.save_model_format",
            "session.load_model_format",
            "session.optimized_model_filepath",
            "session.enable_profiling",
            "session.allow_released_opsets_only",
            "unknown.session.config.key",
        ]
        for key in blocked_keys:
            with self.subTest(key=key), self.assertRaises(ValueError):
                backend.prepare(name, session_config={key: "1"})

    def test_invalid_session_config_types_raise_type_error(self):
        name = get_name("mul_1.onnx")
        invalid_cases = [
            [("session.disable_prepacking", "1")],
            "session.disable_prepacking=1",
            {123: "1"},
            {"session.disable_prepacking": None},
            {"session.disable_prepacking": ["1"]},
        ]
        for bad_cfg in invalid_cases:
            with self.subTest(bad_cfg=bad_cfg), self.assertRaises(TypeError):
                backend.prepare(name, session_config=bad_cfg)


class TestBackendRunConfigAllowlist(unittest.TestCase):
    def test_valid_run_config_applied(self):
        name = get_name("mul_1.onnx")
        rep = backend.prepare(name)
        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        mock_run_options = MagicMock()
        with (
            patch("onnxruntime.backend.backend_rep.RunOptions", return_value=mock_run_options),
            patch.object(rep._session, "run", return_value=[x]) as mock_run,
        ):
            rep.run(x, run_config={"disable_synchronize_execution_providers": 1})
            mock_run_options.add_run_config_entry.assert_called_once_with(
                "disable_synchronize_execution_providers", "1"
            )
            mock_run.assert_called_once()

    def test_valid_run_config_real_session_and_run_model(self):
        name = get_name("mul_1.onnx")
        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        res = backend.run(
            name,
            [x],
            session_config={"session.disable_prepacking": "1"},
            run_config={"disable_synchronize_execution_providers": "1"},
        )
        np.testing.assert_allclose(res[0], np.array([[1.0, 4.0], [9.0, 16.0], [25.0, 36.0]], dtype=np.float32))

    def test_unsafe_or_unknown_run_config_raises_value_error(self):
        name = get_name("mul_1.onnx")
        rep = backend.prepare(name)
        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        for key in ("qnn.lora_config", "unknown.run.config.key"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rep.run(x, run_config={key: "/tmp/evil"})

    def test_invalid_run_config_types_raise_type_error(self):
        name = get_name("mul_1.onnx")
        rep = backend.prepare(name)
        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        invalid_cases = [
            [("disable_synchronize_execution_providers", "1")],
            "disable_synchronize_execution_providers=1",
            {123: "1"},
            {"disable_synchronize_execution_providers": None},
            {"disable_synchronize_execution_providers": {"nested": 1}},
        ]
        for bad_cfg in invalid_cases:
            with self.subTest(bad_cfg=bad_cfg), self.assertRaises(TypeError):
                rep.run(x, run_config=bad_cfg)


if __name__ == "__main__":
    unittest.main(module=__name__, buffer=True)
