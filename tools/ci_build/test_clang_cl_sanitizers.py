#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CMAKE_MODULE = _REPO_ROOT / "cmake" / "onnxruntime_clang_cl_sanitizers.cmake"


def _find_clang_cl() -> Path | None:
    if sys.platform != "win32":
        return None
    candidates = []
    if llvm_install_dir := os.environ.get("LLVMInstallDir"):  # noqa: SIM112
        candidates.append(Path(llvm_install_dir) / "bin" / "clang-cl.exe")
    vswhere = Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"  # noqa: SIM112
    if vswhere.is_file():
        result = subprocess.run(
            [
                str(vswhere),
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Llvm.Clang",
                "-format",
                "json",
            ],
            capture_output=True,
            check=False,
            text=True,
        )
        if result.returncode == 0:
            for instance in json.loads(result.stdout or "[]"):
                candidates.append(
                    Path(instance["installationPath"]) / "VC" / "Tools" / "Llvm" / "x64" / "bin" / "clang-cl.exe"
                )
    if which := shutil.which("clang-cl"):
        candidates.append(Path(which))
    return next((candidate for candidate in candidates if candidate.is_file()), None)


class ClangClAddressSanitizerConfigureTest(unittest.TestCase):
    def _configure(
        self,
        *,
        compiler: Path = Path("clang-cl.exe"),
        compiler_id: str = "Clang",
        platform: str = "x64",
        runtime_library: str = "",
        build_type: str = "RelWithDebInfo",
        use_vcpkg: bool = False,
        generator: str | None = None,
    ) -> tuple[subprocess.CompletedProcess[str], dict]:
        temporary_directory = tempfile.TemporaryDirectory(prefix="ort-clang-cl-asan-")
        self.addCleanup(temporary_directory.cleanup)
        root = Path(temporary_directory.name)
        source_dir = root / "source"
        source_dir.mkdir()
        result_file = root / "result.txt"
        (source_dir / "CMakeLists.txt").write_text(
            f"""
cmake_minimum_required(VERSION 3.28)
project(ClangClAddressSanitizer LANGUAGES NONE)
set(CMAKE_CXX_COMPILER "${{TEST_COMPILER}}")
set(CMAKE_CXX_COMPILER_ID "${{TEST_COMPILER_ID}}")
set(CMAKE_CXX_COMPILER_FRONTEND_VARIANT MSVC)
set(onnxruntime_target_platform "${{TEST_PLATFORM}}")
set(onnxruntime_USE_VCPKG "${{TEST_USE_VCPKG}}")
if(TEST_RUNTIME_LIBRARY)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "${{TEST_RUNTIME_LIBRARY}}")
endif()
set(CMAKE_BUILD_TYPE "${{TEST_BUILD_TYPE}}")
include("{_CMAKE_MODULE.as_posix()}")
onnxruntime_configure_clang_cl_address_sanitizer()
function(write_result)
  get_property(compile_options DIRECTORY PROPERTY COMPILE_OPTIONS)
  get_property(link_options DIRECTORY PROPERTY LINK_OPTIONS)
  if(TARGET onnxruntime_clang_cl_asan_runtime)
    set(has_runtime_target ON)
  else()
    set(has_runtime_target OFF)
  endif()
  file(WRITE "${{TEST_RESULT_FILE}}" "${{compile_options}}\\n${{link_options}}\\n${{has_runtime_target}}\\n")
endfunction()
# Runs after the module's deferred call, which creates the runtime copy target.
cmake_language(DEFER CALL write_result)
""",
            encoding="utf-8",
        )
        command = [
            "cmake",
            "-S",
            str(source_dir),
            "-B",
            str(root / "build"),
            f"-DTEST_COMPILER={compiler.as_posix()}",
            f"-DTEST_COMPILER_ID={compiler_id}",
            f"-DTEST_PLATFORM={platform}",
            f"-DTEST_RUNTIME_LIBRARY={runtime_library}",
            f"-DTEST_BUILD_TYPE={build_type}",
            f"-DTEST_USE_VCPKG={'ON' if use_vcpkg else 'OFF'}",
            f"-DTEST_RESULT_FILE={result_file.as_posix()}",
        ]
        if generator:
            command += ["-G", generator]
        result = subprocess.run(command, capture_output=True, check=False, text=True, timeout=120)
        values = {}
        if result_file.is_file():
            compile_options, link_options, has_runtime_target = result_file.read_text(encoding="utf-8").splitlines()
            values = {
                "compile_options": compile_options,
                "link_options": link_options.split(";"),
                "has_runtime_target": has_runtime_target == "ON",
            }
        return result, values

    def test_rejects_unsupported_configurations(self):
        cases = (
            ({"compiler_id": "MSVC"}, "requires the clang-cl compiler"),
            ({"platform": "ARM64"}, "support only Windows x64 targets"),
            ({"runtime_library": "MultiThreaded$<$<CONFIG:Debug>:Debug>"}, "require the dynamic MSVC runtime"),
            ({"runtime_library": "MultiThreaded$<$<CONFIG:Debug>:DebugDLL>"}, "require the dynamic MSVC runtime"),
            ({"use_vcpkg": True}, "do not support onnxruntime_USE_VCPKG"),
        )
        for kwargs, message in cases:
            with self.subTest(**kwargs):
                result, _ = self._configure(**kwargs)
                output = " ".join((result.stdout + result.stderr).split())
                self.assertNotEqual(result.returncode, 0, output)
                self.assertIn(message, output)

    def test_rejects_debug_with_single_config_generator(self):
        # CMake's default generator on Windows is Visual Studio, which is multi-config.
        generator = None
        if sys.platform == "win32":
            if not shutil.which("ninja"):
                self.skipTest("requires a single-config generator")
            generator = "Ninja"
        result, _ = self._configure(build_type="Debug", generator=generator)
        output = " ".join((result.stdout + result.stderr).split())
        self.assertNotEqual(result.returncode, 0, output)
        self.assertIn("do not support the Debug configuration", output)

    @unittest.skipUnless(_find_clang_cl(), "requires clang-cl")
    def test_links_the_asan_runtime_of_the_selected_clang_cl(self):
        compiler = _find_clang_cl()
        resource_dir = subprocess.run(
            [str(compiler), "-print-resource-dir"], capture_output=True, check=True, text=True
        ).stdout.strip()
        runtime_dir = Path(resource_dir) / "lib" / "windows"
        result, values = self._configure(compiler=compiler, runtime_library="MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("-fsanitize=address", values["compile_options"])
        self.assertIn("-fsanitize-address-use-after-return=never", values["compile_options"])
        link_options = values["link_options"]
        # Full paths keep link.exe from resolving MSVC's ASan libraries of the same names.
        self.assertTrue(Path(link_options[0]).samefile(runtime_dir / "clang_rt.asan_dynamic-x86_64.lib"))
        thunk = next(option for option in link_options if option.startswith("/WHOLEARCHIVE:"))
        self.assertTrue(
            Path(thunk.removeprefix("/WHOLEARCHIVE:")).samefile(
                runtime_dir / "clang_rt.asan_dynamic_runtime_thunk-x86_64.lib"
            )
        )
        for option in ("/INCLUDE:__asan_seh_interceptor", "/INFERASANLIBS:NO", "/INCREMENTAL:NO"):
            self.assertIn(option, link_options)
        self.assertTrue(values["has_runtime_target"])


if __name__ == "__main__":
    unittest.main()
