#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

build = importlib.import_module("build")
build_args = importlib.import_module("build_args")

_RELEASED_OPSET_ENVIRONMENT = {
    "ALLOW_RELEASED_ONNX_OPSET_ONLY": "1",
    "ORT_BACKEND_TEST_ALLOW_UNRELEASED_OPSETS": "0",
}


class BuildArgsTest(unittest.TestCase):
    def _parse(self, *arguments: str, platform_name: str, machine: str = "x86_64"):
        argv = ["build.py", "--build_dir", "build/test", *arguments]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(build_args, "is_linux", return_value=platform_name == "linux"),
            mock.patch.object(build_args, "is_windows", return_value=platform_name == "windows"),
            mock.patch.object(build_args, "is_macOS", return_value=platform_name == "macos"),
            mock.patch.object(build_args.platform, "machine", return_value=machine),
        ):
            return build_args.parse_arguments()

    def test_native_supported_targets_enable_telemetry_by_default(self):
        for platform_name in ("linux", "windows", "macos"):
            with self.subTest(platform_name=platform_name):
                args = self._parse(platform_name=platform_name)
                self.assertTrue(args.use_telemetry)
                self.assertFalse(args.use_windows_telemetry)

    def test_no_telemetry_disables_supported_target(self):
        args = self._parse("--no_telemetry", platform_name="linux")
        self.assertFalse(args.use_telemetry)

    def test_windows_telemetry_backend_is_explicit(self):
        args = self._parse("--use_windows_telemetry", platform_name="windows")
        self.assertTrue(args.use_telemetry)
        self.assertTrue(args.use_windows_telemetry)

    def test_legacy_use_telemetry_retains_windows_backend(self):
        with self.assertWarnsRegex(FutureWarning, "--use_telemetry is deprecated"):
            args = self._parse("--use_telemetry", platform_name="windows")

        self.assertTrue(args.use_telemetry)
        self.assertTrue(args.use_windows_telemetry)

    def test_legacy_use_telemetry_retains_1ds_elsewhere(self):
        with self.assertWarnsRegex(FutureWarning, "--use_telemetry is deprecated"):
            args = self._parse("--use_telemetry", platform_name="linux")

        self.assertTrue(args.use_telemetry)
        self.assertFalse(args.use_windows_telemetry)

    def test_legacy_use_telemetry_selects_1ds_for_android_on_every_host(self):
        for platform_name in ("windows", "linux", "macos"):
            with (
                self.subTest(platform_name=platform_name),
                self.assertWarnsRegex(FutureWarning, "--use_telemetry is deprecated"),
            ):
                args = self._parse("--android", "--use_telemetry", platform_name=platform_name)
                self.assertTrue(args.use_telemetry)
                self.assertFalse(args.use_windows_telemetry)

    def test_windows_telemetry_backend_is_rejected_elsewhere(self):
        with self.assertRaises(SystemExit):
            self._parse("--use_windows_telemetry", platform_name="linux")

    def test_windows_telemetry_backend_is_rejected_for_unsupported_targets(self):
        for arguments in (
            ("--android",),
            ("--build_wasm",),
            ("--minimal_build", "--disable_exceptions"),
        ):
            with self.subTest(arguments=arguments), self.assertRaises(SystemExit):
                self._parse("--use_windows_telemetry", *arguments, platform_name="windows")

    def test_telemetry_backend_and_opt_out_are_mutually_exclusive(self):
        with self.assertRaises(SystemExit):
            self._parse("--use_windows_telemetry", "--no_telemetry", platform_name="windows")
        with self.assertRaises(SystemExit):
            self._parse("--use_telemetry", "--no_telemetry", platform_name="windows")

    def test_unsupported_targets_disable_telemetry(self):
        cases = (
            (("--build_wasm",), "linux", "x86_64"),
            (("--minimal_build", "--disable_exceptions"), "linux", "x86_64"),
            (("--disable_exceptions",), "linux", "x86_64"),
            (("--rv64",), "linux", "riscv64"),
            (("--visionos",), "macos", "arm64"),
            (("--tvos",), "macos", "arm64"),
            (("--macos", "Catalyst", "--build_apple_framework"), "macos", "arm64"),
            ((), "linux", "riscv64"),
        )
        for arguments, platform_name, machine in cases:
            with self.subTest(arguments=arguments, platform_name=platform_name, machine=machine):
                args = self._parse(*arguments, platform_name=platform_name, machine=machine)
                self.assertFalse(args.use_telemetry)

    def test_wasm_disable_exceptions_requires_minimal_build(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            self._parse("--build_wasm", "--disable_exceptions", platform_name="linux")
        self._parse("--build_wasm", "--disable_exceptions", "--minimal_build", platform_name="linux")

    def test_android_enables_telemetry_by_default(self):
        args = self._parse("--android", platform_name="linux")
        self.assertTrue(args.use_telemetry)

    def _parse_clang_cl(self, *arguments: str, generator: str = "Visual Studio 17 2022"):
        return self._parse(
            "--use_clang_cl", "--cmake_generator", generator, *arguments, platform_name="windows", machine="AMD64"
        )

    def test_use_clang_cl_selects_clangcl_toolset(self):
        args = self._parse_clang_cl("--msvc_toolset", "14.44")
        self.assertEqual(build.get_visual_studio_toolset(args, "x64"), "ClangCL,host=x64,version=14.44")
        args = self._parse("--cmake_generator", "Visual Studio 17 2022", platform_name="windows", machine="AMD64")
        self.assertEqual(build.get_visual_studio_toolset(args, "x64"), "host=x64")

    def test_use_clang_cl_rejects_unsupported_builds(self):
        cases = (
            ({"generator": "Ninja"}, ()),
            ({}, ("--build_wasm",)),
            ({}, ("--android",)),
        )
        for kwargs, arguments in cases:
            with (
                self.subTest(kwargs=kwargs, arguments=arguments),
                mock.patch("sys.stderr"),
                self.assertRaises(SystemExit),
            ):
                self._parse_clang_cl(*arguments, **kwargs)

    def test_clang_cl_address_sanitizer_rejects_unsupported_builds(self):
        for arguments in (
            (),  # The default configuration is Debug.
            ("--config", "RelWithDebInfo", "Debug"),
            ("--config", "RelWithDebInfo", "--enable_msvc_static_runtime"),
            ("--config", "RelWithDebInfo", "--use_vcpkg"),
        ):
            with self.subTest(arguments=arguments), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                self._parse_clang_cl("--enable_address_sanitizer", *arguments)

    def test_clang_cl_address_sanitizer_rejects_packages_that_relocate_dlls(self):
        for option in ("--build_wheel", "--enable_pybind", "--build_java", "--build_nodejs", "--build_nuget"):
            args = self._parse_clang_cl("--enable_address_sanitizer", "--config", "RelWithDebInfo", option)
            with (
                self.subTest(option=option),
                mock.patch.object(build, "parse_arguments", return_value=args),
                mock.patch.object(build, "is_windows", return_value=True),
                mock.patch.object(build, "is_linux", return_value=False),
                mock.patch.object(build, "is_macOS", return_value=False),
                mock.patch.object(build, "generate_build_tree") as configure,
                mock.patch("sys.stdout"),
                self.assertRaisesRegex(
                    build.BuildError, "does not support the Python, Java or Node.js bindings or --build_nuget"
                ),
            ):
                build.main()
            configure.assert_not_called()

    def test_clang_cl_address_sanitizer_allows_csharp_build(self):
        # The C# tests copy every DLL from the native build output, including the ASan runtime DLL.
        args = self._parse_clang_cl(
            "--enable_address_sanitizer",
            "--config",
            "RelWithDebInfo",
            "--build_csharp",
            "--update",
            "--skip_submodule_sync",
        )
        with (
            mock.patch.object(build, "parse_arguments", return_value=args),
            mock.patch.object(build, "is_windows", return_value=True),
            mock.patch.object(build, "is_linux", return_value=False),
            mock.patch.object(build, "is_macOS", return_value=False),
            mock.patch.object(build.platform, "machine", return_value="AMD64"),
            mock.patch.object(build, "generate_build_tree") as configure,
            mock.patch.object(build, "run_subprocess"),
            mock.patch("sys.stdout"),
        ):
            build.main()
        configure.assert_called_once()

    def test_address_sanitizer_bindings_are_allowed_without_windows_arguments(self):
        # Windows-only arguments such as --use_clang_cl are not defined on other hosts.
        args = self._parse("--enable_address_sanitizer", "--build_wheel", "--update", platform_name="linux")
        self.assertFalse(hasattr(args, "use_clang_cl"))
        with (
            mock.patch.object(build, "parse_arguments", return_value=args),
            mock.patch.object(build, "is_windows", return_value=False),
            mock.patch.object(build, "is_linux", return_value=True),
            mock.patch.object(build, "is_macOS", return_value=False),
            mock.patch.object(build.os, "geteuid", create=True, return_value=1000),
            mock.patch.object(build, "update_submodules"),
            mock.patch.object(build, "generate_build_tree") as configure,
            mock.patch.object(build, "run_subprocess"),
            mock.patch("sys.stdout"),
        ):
            build.main()
        configure.assert_called_once()

    def _generate_windows_build_tree(self, *arguments: str) -> list[str]:
        args = self._parse(
            "--cmake_generator", "Visual Studio 17 2022", *arguments, platform_name="windows", machine="AMD64"
        )
        with (
            tempfile.TemporaryDirectory() as build_dir,
            mock.patch.object(build, "is_windows", return_value=True),
            mock.patch.object(build, "is_linux", return_value=False),
            mock.patch.object(build, "is_macOS", return_value=False),
            mock.patch.object(build, "run_subprocess") as run,
        ):
            build.generate_build_tree(
                cmake_path="cmake",
                source_dir=str(Path(__file__).resolve().parents[2]),
                build_dir=build_dir,
                cuda_home="",
                cudnn_home="",
                nccl_home="",
                tensorrt_home="",
                migraphx_home="",
                qnn_home="",
                snpe_root="",
                cann_home="",
                path_to_protoc_exe="",
                configs=args.config,
                cmake_extra_defines=[],
                args=args,
                cmake_extra_args=[],
            )
        run.assert_called_once()
        return run.call_args.args[0]

    def test_clang_cl_address_sanitizer_is_configured_by_cmake(self):
        for use_clang_cl in (True, False):
            with self.subTest(use_clang_cl=use_clang_cl):
                arguments = ["--config", "RelWithDebInfo", "--enable_address_sanitizer"]
                if use_clang_cl:
                    arguments.append("--use_clang_cl")
                command = self._generate_windows_build_tree(*arguments)
                cxx_flags = next(arg for arg in command if arg.startswith("-DCMAKE_CXX_FLAGS="))
                # MSVC ASan keeps getting its flag from this script; CMake adds clang-cl's with its runtime.
                self.assertEqual("/fsanitize=address" in cxx_flags.split(), not use_clang_cl)
                self.assertIn(
                    f"-Donnxruntime_ENABLE_CLANG_CL_ADDRESS_SANITIZER={'ON' if use_clang_cl else 'OFF'}", command
                )

    def test_fuzz_testing_is_turned_off_explicitly(self):
        # Build trees that were configured with --fuzz_testing keep the cached option otherwise.
        for fuzz_testing in (True, False):
            with self.subTest(fuzz_testing=fuzz_testing):
                arguments = ["--config", "RelWithDebInfo", "--build_shared_lib", "--use_full_protobuf"]
                if fuzz_testing:
                    arguments += ["--fuzz_testing", "--enable_address_sanitizer"]
                command = self._generate_windows_build_tree(*arguments)
                self.assertIn(f"-Donnxruntime_FUZZ_TEST={'ON' if fuzz_testing else 'OFF'}", command)

    def test_compiler_cache_defaults_to_ccache(self):
        args = self._parse("--use_cache", platform_name="linux")
        self.assertEqual(args.cache_tool, "ccache")

    def test_unknown_compiler_cache_is_rejected(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            self._parse("--use_cache", "--cache_tool", "unknown", platform_name="linux")

    def test_compiler_cache_launchers(self):
        for platform_name, tool, use_cache, use_cuda in (
            ("linux", "ccache", True, False),
            ("macos", "sccache", True, False),
            ("linux", "sccache", True, True),
            ("linux", "sccache", False, False),
        ):
            with self.subTest(platform_name=platform_name, tool=tool, use_cache=use_cache, use_cuda=use_cuda):
                arguments = ["--cache_tool", tool]
                if use_cache:
                    arguments.append("--use_cache")
                if use_cuda:
                    arguments.append("--use_cuda")
                args = self._parse(*arguments, platform_name=platform_name)
                with (
                    tempfile.TemporaryDirectory() as build_dir,
                    mock.patch.object(build, "is_windows", return_value=False),
                    mock.patch.object(build, "is_linux", return_value=platform_name == "linux"),
                    mock.patch.object(build, "is_macOS", return_value=platform_name == "macos"),
                    mock.patch.object(build, "run_subprocess") as run,
                ):
                    build.generate_build_tree(
                        cmake_path="cmake",
                        source_dir=str(Path(__file__).resolve().parents[2]),
                        build_dir=build_dir,
                        cuda_home="",
                        cudnn_home="",
                        nccl_home="",
                        tensorrt_home="",
                        migraphx_home="",
                        qnn_home="",
                        snpe_root="",
                        cann_home="",
                        path_to_protoc_exe="",
                        configs=["Debug"],
                        cmake_extra_defines=[],
                        args=args,
                        cmake_extra_args=[],
                    )
                run.assert_called_once()
                command = run.call_args.args[0]
                launchers = [arg for arg in command if "_COMPILER_LAUNCHER=" in arg]
                expected = (
                    [f"-DCMAKE_CXX_COMPILER_LAUNCHER={tool}", f"-DCMAKE_C_COMPILER_LAUNCHER={tool}"]
                    if use_cache
                    else []
                )
                if use_cache and use_cuda:
                    expected.append(f"-DCMAKE_CUDA_COMPILER_LAUNCHER={tool}")
                self.assertEqual(launchers, expected)
                self.assertEqual("-Donnxruntime_BUILD_CACHE=ON" in command, use_cache)


class StalePythonCacheArgsTest(unittest.TestCase):
    def _args_for_cached_python(self, cached_executable: str | None):
        with tempfile.TemporaryDirectory() as build_dir:
            if cached_executable is not None:
                (Path(build_dir) / "CMakeCache.txt").write_text(
                    "Python_EXECUTABLE:UNINITIALIZED=x\n"
                    f"_Python_EXECUTABLE:INTERNAL={cached_executable}\n"
                    "_Python_INCLUDE_DIR:INTERNAL=/old/include\n",
                    encoding="utf-8",
                )
            return build.stale_python_cache_args(build_dir)

    def test_new_build_tree_keeps_the_cache(self):
        self.assertEqual(self._args_for_cached_python(None), [])

    def test_same_interpreter_keeps_the_cache(self):
        self.assertEqual(self._args_for_cached_python(sys.executable), [])

    def test_other_interpreter_drops_the_find_python_cache(self):
        other = str(Path(tempfile.gettempdir()) / "other-python" / "python3")
        self.assertEqual(self._args_for_cached_python(other), ["-U", "_Python_*"])


class DmlBuildStagesTest(unittest.TestCase):
    def _parse(self, *arguments):
        with (
            mock.patch.object(sys, "argv", ["build.py", "--build_dir", "build", *arguments]),
            mock.patch.object(build_args, "is_windows", return_value=True),
            mock.patch.object(build_args, "is_linux", return_value=False),
            mock.patch.object(build_args, "is_macOS", return_value=False),
            mock.patch.object(build_args.platform, "machine", return_value="AMD64"),
        ):
            return build_args.parse_arguments()

    def test_test_only_does_not_restore_or_validate_build_dependencies(self):
        args = self._parse("--test", "--use_dml", "--dml_path", "not-on-test-runner")
        with mock.patch.object(build, "run_subprocess") as run:
            build.setup_dml_build(args, "cmake", "build", ["RelWithDebInfo"])
        run.assert_not_called()

    def test_update_and_build_still_restore_packages(self):
        for stage in ("--update", "--build"):
            with self.subTest(stage=stage):
                args = self._parse(stage, "--use_dml")
                with mock.patch.object(build, "run_subprocess") as run:
                    build.setup_dml_build(args, "cmake", "build", ["RelWithDebInfo"])
                run.assert_called_once_with(
                    [
                        "cmake",
                        "--build",
                        str(Path("build") / "RelWithDebInfo"),
                        "--config",
                        "RelWithDebInfo",
                        "--target",
                        "RESTORE_PACKAGES",
                    ]
                )

    def test_test_only_main_runs_python_and_native_tests_without_building(self):
        args = self._parse(
            "--test", "--use_dml", "--build_csharp", "--build_wheel", "--skip_onnx_tests", "--enable_wcos"
        )
        with (
            mock.patch.object(build, "parse_arguments", return_value=args),
            mock.patch.object(build, "is_windows", return_value=True),
            mock.patch.object(build, "is_linux", return_value=False),
            mock.patch.object(build, "is_macOS", return_value=False),
            mock.patch.object(build, "run_onnxruntime_tests") as tests,
            mock.patch.object(build, "generate_build_tree") as configure,
            mock.patch.object(build, "build_targets") as compile_targets,
            mock.patch.object(build, "build_python_wheel") as wheel,
            mock.patch.object(build, "run_subprocess") as run,
            mock.patch("sys.stdout"),
        ):
            build.main()
        tests.assert_called_once()
        self.assertTrue(tests.call_args.args[0].enable_pybind)
        configure.assert_not_called()
        compile_targets.assert_not_called()
        wheel.assert_not_called()
        run.assert_not_called()

    def test_build_only_main_keeps_csharp_configuration_and_wheel_packaging(self):
        args = self._parse(
            "--update",
            "--build",
            "--skip_tests",
            "--use_dml",
            "--build_csharp",
            "--build_wheel",
            "--skip_submodule_sync",
            "--skip_pip_install",
        )
        with (
            mock.patch.object(build, "parse_arguments", return_value=args),
            mock.patch.object(build, "is_windows", return_value=True),
            mock.patch.object(build, "is_linux", return_value=False),
            mock.patch.object(build, "is_macOS", return_value=False),
            mock.patch.object(build.platform, "machine", return_value="AMD64"),
            mock.patch.object(build, "run_onnxruntime_tests") as tests,
            mock.patch.object(build, "generate_build_tree") as configure,
            mock.patch.object(build, "build_targets") as compile_targets,
            mock.patch.object(build, "build_python_wheel") as wheel,
            mock.patch.object(build, "run_subprocess"),
            mock.patch("sys.stdout"),
        ):
            build.main()
        tests.assert_not_called()
        configure.assert_called_once()
        self.assertTrue(configure.call_args.args[-2].build_csharp)
        compile_targets.assert_called_once()
        wheel.assert_called_once()


class OnnxBackendTestEnvironmentTest(unittest.TestCase):
    def test_cpu_and_cuda_require_released_opsets_by_default(self):
        with mock.patch.dict(build.os.environ, {}, clear=True):
            for use_cuda in (False, True):
                with self.subTest(use_cuda=use_cuda):
                    self.assertEqual(
                        build.get_onnx_backend_test_environment(use_cuda),
                        _RELEASED_OPSET_ENVIRONMENT,
                    )

    def test_cpu_and_cuda_require_released_opsets_regardless_of_parent_policy(self):
        for parent_policy in ("0", "1"):
            with mock.patch.dict(build.os.environ, {"ALLOW_RELEASED_ONNX_OPSET_ONLY": parent_policy}, clear=True):
                for use_cuda in (False, True):
                    with self.subTest(use_cuda=use_cuda, parent_policy=parent_policy):
                        self.assertEqual(
                            build.get_onnx_backend_test_environment(use_cuda),
                            _RELEASED_OPSET_ENVIRONMENT,
                        )


if __name__ == "__main__":
    unittest.main()
