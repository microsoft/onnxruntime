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
                    "CUDAExecutionProvider": {"device_id": 0, "use_tf32": 1},
                    "TensorrtExecutionProvider": {"trt_fp16_enable": True},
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
                [{"device_id": 0, "use_tf32": 1}, {"trt_fp16_enable": True}, {}],
            )
            self.assertFalse(call_kwargs["enable_fallback"])

    def test_cuda_graph_options_rejected(self):
        name = get_name("mul_1.onnx")
        for ep, key in (
            ("CUDAExecutionProvider", "enable_cuda_graph"),
            ("CUDAExecutionProvider", "min_num_runs_before_cuda_graph_capture"),
            ("TensorrtExecutionProvider", "trt_cuda_graph_enable"),
        ):
            with self.subTest(ep=ep, key=key), self.assertRaisesRegex(ValueError, "CUDA graph replay"):
                backend.prepare(name, provider_options={ep: {key: True}})

    def test_rocm_provider_rejected(self):
        name = get_name("mul_1.onnx")
        with self.assertRaises(ValueError):
            backend.prepare(name, provider_options={"ROCMExecutionProvider": {"device_id": 0}})

    def test_prepare_rejects_config_on_existing_session_and_rep(self):
        name = get_name("mul_1.onnx")
        rep = backend.prepare(name)
        existing_session = rep._session
        for target_name, target in (("rep", rep), ("session", existing_session)):
            with self.subTest(target=target_name, opt="session_config"), self.assertRaises(ValueError):
                backend.prepare(target, session_config={"session.disable_prepacking": "1"})
            with self.subTest(target=target_name, opt="provider_options"), self.assertRaises(ValueError):
                backend.prepare(target, provider_options={"CUDAExecutionProvider": {"device_id": 0}})

    def test_run_existing_session_and_rep_allows_logging_kwargs(self):
        name = get_name("mul_1.onnx")
        rep = backend.prepare(name)
        existing_session = rep._session
        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        expected = np.array([[1.0, 4.0], [9.0, 16.0], [25.0, 36.0]], dtype=np.float32)
        np.testing.assert_allclose(backend.run(rep, [x], log_severity_level=3)[0], expected)
        np.testing.assert_allclose(backend.run(existing_session, [x], logid="a")[0], expected)

    def test_cpu_provider_use_arena_rejected(self):
        name = get_name("mul_1.onnx")
        with self.assertRaisesRegex(ValueError, "enable_cpu_mem_arena"):
            backend.prepare(name, provider_options={"CPUExecutionProvider": {"use_arena": True}})

    def test_coreml_booleans_normalized_and_dml_bool_preserved(self):
        name = get_name("mul_1.onnx")
        _FakeInferenceSession.instances.clear()
        with (
            patch(
                "onnxruntime.backend.backend.get_available_providers",
                return_value=["CoreMLExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"],
            ),
            patch("onnxruntime.backend.backend.InferenceSession", _FakeInferenceSession),
        ):
            backend.prepare(
                name,
                provider_options={
                    "CoreMLExecutionProvider": {"RequireStaticInputShapes": True, "EnableOnSubgraphs": False},
                    "DmlExecutionProvider": {"disable_metacommands": True},
                },
            )
            call_kwargs = _FakeInferenceSession.instances[0].kwargs
            self.assertEqual(
                call_kwargs["provider_options"],
                [
                    {"RequireStaticInputShapes": "1", "EnableOnSubgraphs": "0"},
                    {"disable_metacommands": True},
                    {},
                ],
            )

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
            backend.prepare(model, provider_options={"CUDAExecutionProvider": {"device_id": 0}})
            self.assertEqual(len(_FakeInferenceSession.instances), 1)
            call_kwargs = _FakeInferenceSession.instances[0].kwargs
            self.assertEqual(call_kwargs["provider_options"], [{"device_id": 0}, {}])
            self.assertFalse(call_kwargs["enable_fallback"])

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
            ("DmlExecutionProvider", "enable_dynamic_graph_fusion"),
            ("DmlExecutionProvider", "enable_graph_capture"),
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
            {"CUDAExecutionProvider": {"device_id": None}},
            {"CUDAExecutionProvider": {"device_id": [1, 2]}},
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

    def test_session_config_booleans_normalized(self):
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
                    "session.disable_prepacking": True,
                    "session.set_denormal_as_zero": False,
                },
            )
            mock_options.add_session_config_entry.assert_any_call("session.disable_prepacking", "1")
            mock_options.add_session_config_entry.assert_any_call("session.set_denormal_as_zero", "0")

    def test_unsafe_or_unknown_session_config_raises_value_error(self):
        name = get_name("mul_1.onnx")
        blocked_keys = [
            "ep.cuda.use_arena",
            "session.save_model_format",
            "session.load_model_format",
            "session.optimized_model_filepath",
            "session.enable_profiling",
            "session.allow_released_opsets_only",
            "session.intra_op_num_threads",
            "session.inter_op_num_threads",
            "session.enable_cpu_mem_arena",
            "session.enable_mem_pattern",
            "session.log_id",
            "session.log_severity_level",
            "session.log_verbosity_level",
            "session.graph_optimization_level",
            "session.execution_mode",
            "session.use_per_session_threads",
            "session.use_deterministic_compute",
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

    def test_run_config_booleans_normalized(self):
        name = get_name("mul_1.onnx")
        rep = backend.prepare(name)
        x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        mock_run_options = MagicMock()
        with (
            patch("onnxruntime.backend.backend_rep.RunOptions", return_value=mock_run_options),
            patch.object(rep._session, "run", return_value=[x]) as mock_run,
        ):
            rep.run(x, run_config={"disable_synchronize_execution_providers": False})
            mock_run_options.add_run_config_entry.assert_called_once_with(
                "disable_synchronize_execution_providers", "0"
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
