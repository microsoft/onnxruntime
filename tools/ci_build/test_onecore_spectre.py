#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REQUIRED_RUNTIME_LIBRARIES = (
    "libcmt.lib",
    "libcpmt.lib",
    "libvcruntime.lib",
)
_DEBUG_RUNTIME_LIBRARIES = (
    "libcmtd.lib",
    "libcpmtd.lib",
    "libvcruntimed.lib",
)
_RUNTIME_LIBRARIES = _REQUIRED_RUNTIME_LIBRARIES + _DEBUG_RUNTIME_LIBRARIES


_SELECTION_MESSAGES = (
    "-- MSVC OneCore runtime library directory: ",
    "-- MSVC Spectre-mitigated runtime library directory: ",
)


class OneCoreSpectreTest(unittest.TestCase):
    def _configure(
        self,
        *,
        platform: str = "x64",
        c_flags: str = "",
        cxx_flags: str = "",
        onecore: bool = True,
        gdk: bool = False,
        cross_compiling: bool = False,
        host_win32: bool = True,
        missing_library: str | None = None,
        create_onecore_dir: bool = True,
        clang_cl: bool = False,
        spectre_runtime: bool = False,
    ) -> tuple[subprocess.CompletedProcess[str], Path, Path, str]:
        repo_root = Path(__file__).resolve().parents[2]
        temporary_directory = tempfile.TemporaryDirectory(prefix="ort-onecore-spectre-")
        self.addCleanup(temporary_directory.cleanup)
        root = Path(temporary_directory.name)
        source_dir = root / "source"
        build_dir = root / "build"
        vs_instance = root / "vs"
        if clang_cl:
            # The VS LLVM layout: clang-cl is not under the MSVC tools root that provides the runtime. The tools
            # root MSBuild would report is injected below; RealVisualStudioClangClTest covers the MSBuild query.
            toolset_dir = vs_instance / "VC" / "Tools" / "MSVC" / "14.44.35207"
            compiler = vs_instance / "VC" / "Tools" / "Llvm" / "x64" / "bin" / "clang-cl.exe"
        else:
            toolset_dir = root / "toolset"
            compiler = toolset_dir / "bin" / "Hostx64" / "x64" / "cl.exe"
        generic_spectre_dir = toolset_dir / "lib" / "spectre" / platform.lower()
        selected_platform = "ARM64" if platform == "ARM64EC" else platform
        spectre_onecore_dir = toolset_dir / "lib" / "spectre" / "onecore" / selected_platform
        onecore_dir = toolset_dir / "lib" / "onecore" / selected_platform

        source_dir.mkdir()
        compiler.parent.mkdir(parents=True)
        compiler.touch()
        generic_spectre_dir.mkdir(parents=True)
        spectre_onecore_dir.mkdir(parents=True)
        if create_onecore_dir:
            onecore_dir.mkdir(parents=True)
        for library in _RUNTIME_LIBRARIES:
            if library != missing_library:
                (spectre_onecore_dir / library).touch()
                (generic_spectre_dir / library).touch()

        cmake_module = repo_root / "cmake" / "onnxruntime_msvc_runtime.cmake"
        (source_dir / "CMakeLists.txt").write_text(
            f"""
cmake_minimum_required(VERSION 3.28)
project(OneCoreSpectreSelection LANGUAGES NONE)
set(WIN32 TRUE)
set(GDK_PLATFORM "${{TEST_GDK}}")
set(CMAKE_CROSSCOMPILING "${{TEST_CROSS_COMPILING}}")
set(CMAKE_HOST_WIN32 "${{TEST_HOST_WIN32}}")
set(CMAKE_C_COMPILER "${{TEST_COMPILER}}")
set(CMAKE_C_COMPILER_ID "${{TEST_COMPILER_ID}}")
set(CMAKE_C_COMPILER_FRONTEND_VARIANT "MSVC")
if(TEST_CLANG_CL)
  set(CMAKE_GENERATOR "Visual Studio 17 2022")
  set(onnxruntime_MSVC_TOOLS_ROOT "${{TEST_MSVC_TOOLS_ROOT}}")
  set(onnxruntime_MSVC_TOOLS_ROOT_KEY
      "${{CMAKE_GENERATOR}}|${{CMAKE_GENERATOR_INSTANCE}}|${{CMAKE_GENERATOR_TOOLSET}}|${{CMAKE_GENERATOR_PLATFORM}}")
endif()
set(CMAKE_C_FLAGS "${{TEST_C_FLAGS}}")
set(CMAKE_CXX_FLAGS "${{TEST_CXX_FLAGS}}")
set(onnxruntime_BUILD_FOR_ONECORE "${{TEST_ONECORE}}")
set(onnxruntime_USE_MSVC_SPECTRE_RUNTIME "${{TEST_SPECTRE_RUNTIME}}")
set(onnxruntime_target_platform "${{TEST_PLATFORM}}")
link_directories("${{TEST_GENERIC_SPECTRE_DIR}}")
include("{cmake_module.as_posix()}")
onnxruntime_configure_msvc_onecore_runtime()
onnxruntime_configure_msvc_desktop_spectre_runtime()
get_property(link_directories DIRECTORY PROPERTY LINK_DIRECTORIES)
file(WRITE "${{TEST_RESULT_FILE}}" "${{link_directories}}")
""",
            encoding="utf-8",
        )

        result_file = root / "link_directories.txt"
        command = [
            "cmake",
            "-S",
            str(source_dir),
            "-B",
            str(build_dir),
            f"-DTEST_PLATFORM={platform}",
            f"-DTEST_C_FLAGS={c_flags}",
            f"-DTEST_CXX_FLAGS={cxx_flags}",
            f"-DTEST_ONECORE={'ON' if onecore else 'OFF'}",
            f"-DTEST_GDK={'ON' if gdk else 'OFF'}",
            f"-DTEST_CROSS_COMPILING={'ON' if cross_compiling else 'OFF'}",
            f"-DTEST_HOST_WIN32={'ON' if host_win32 else 'OFF'}",
            f"-DTEST_COMPILER={compiler}",
            f"-DTEST_COMPILER_ID={'Clang' if clang_cl else 'MSVC'}",
            f"-DTEST_CLANG_CL={'ON' if clang_cl else 'OFF'}",
            f"-DTEST_MSVC_TOOLS_ROOT={toolset_dir.as_posix()}",
            f"-DTEST_SPECTRE_RUNTIME={'ON' if spectre_runtime else 'OFF'}",
            f"-DTEST_GENERIC_SPECTRE_DIR={generic_spectre_dir}",
            f"-DTEST_RESULT_FILE={result_file}",
        ]
        result = subprocess.run(command, capture_output=True, check=False, text=True, timeout=120)
        return result, result_file, toolset_dir, result.stdout + result.stderr

    def _assert_selected(self, expected_relative_path: str, **kwargs) -> None:
        result, result_file, toolset_dir, output = self._configure(**kwargs)
        self.assertEqual(result.returncode, 0, output)
        link_directories = result_file.read_text(encoding="utf-8").split(";")
        expected = toolset_dir / expected_relative_path
        generic_spectre_dir = toolset_dir / "lib" / "spectre" / kwargs.get("platform", "x64").lower()
        self.assertEqual(len(link_directories), 2)
        self.assertTrue(Path(link_directories[0]).samefile(expected))
        self.assertTrue(Path(link_directories[1]).samefile(generic_spectre_dir))
        selected_lines = [
            line.partition(": ")[2] for line in output.splitlines() if line.startswith(_SELECTION_MESSAGES)
        ]
        self.assertEqual(len(selected_lines), 1)
        self.assertTrue(Path(selected_lines[0]).samefile(expected))

    def _assert_override_skipped(self, **kwargs) -> None:
        result, result_file, _, output = self._configure(**kwargs)
        self.assertEqual(result.returncode, 0, output)
        link_directories = result_file.read_text(encoding="utf-8").split(";")
        self.assertEqual(len(link_directories), 1)
        self.assertFalse(any(line.startswith(_SELECTION_MESSAGES) for line in output.splitlines()), output)

    def test_x64_spectre_in_cxx_flags(self):
        self._assert_selected("lib/spectre/onecore/x64", cxx_flags="/Qspectre")

    def test_x64_spectre_in_c_flags(self):
        self._assert_selected("lib/spectre/onecore/x64", c_flags="/Qspectre")

    def test_arm64_spectre(self):
        self._assert_selected("lib/spectre/onecore/ARM64", platform="ARM64", cxx_flags="/Qspectre")

    def test_arm64ec_uses_arm64_hybrid_libraries(self):
        self._assert_selected("lib/spectre/onecore/ARM64", platform="ARM64EC", cxx_flags="/Qspectre")

    def test_arm64ec_without_spectre_uses_arm64_onecore_libraries(self):
        self._assert_selected("lib/onecore/ARM64", platform="ARM64EC")

    def test_no_spectre_flag_preserves_existing_selection(self):
        self._assert_selected("lib/onecore/x64")

    def test_disabled_spectre_flag_preserves_existing_selection(self):
        self._assert_selected("lib/onecore/x64", cxx_flags="/Qspectre-")

    def test_final_disabled_spectre_flag_preserves_existing_selection(self):
        self._assert_selected("lib/onecore/x64", cxx_flags="/Qspectre /O2 /Qspectre-")

    def test_final_enabled_spectre_flag_selects_spectre_libraries(self):
        self._assert_selected("lib/spectre/onecore/x64", cxx_flags="/Qspectre- /O2 /Qspectre")

    def test_dash_prefixed_spectre_flag(self):
        self._assert_selected("lib/spectre/onecore/x64", cxx_flags="-Qspectre")

    def test_spectre_load_flag(self):
        self._assert_selected("lib/spectre/onecore/x64", cxx_flags="/Qspectre-load")

    def test_spectre_load_cf_flag(self):
        self._assert_selected("lib/spectre/onecore/x64", cxx_flags="-Qspectre-load-cf")

    def test_final_dash_prefixed_disabled_spectre_flag(self):
        self._assert_selected("lib/onecore/x64", cxx_flags="/Qspectre-load -Qspectre-")

    def test_non_onecore_build_skips_override(self):
        self._assert_override_skipped(onecore=False)

    def test_gdk_skips_override(self):
        self._assert_override_skipped(gdk=True)

    def test_windows_hosted_arm64_cross_build_selects_onecore_libraries(self):
        self._assert_selected("lib/onecore/ARM64", platform="ARM64", cross_compiling=True)

    def test_windows_hosted_arm64_cross_build_selects_spectre_onecore_libraries(self):
        self._assert_selected(
            "lib/spectre/onecore/ARM64", platform="ARM64", cxx_flags="/Qspectre", cross_compiling=True
        )

    def test_non_windows_host_skips_override(self):
        self._assert_override_skipped(cross_compiling=True, host_win32=False)

    def test_clang_cl_uses_msvc_tools_reported_by_msbuild(self):
        self._assert_selected("lib/onecore/x64", clang_cl=True)

    def test_clang_cl_spectre_runtime_request_selects_spectre_libraries(self):
        self._assert_selected("lib/spectre/onecore/x64", clang_cl=True, spectre_runtime=True)

    def test_clang_cl_desktop_spectre_runtime_request_selects_spectre_libraries(self):
        self._assert_selected("lib/spectre/x64", clang_cl=True, onecore=False, spectre_runtime=True)

    def test_desktop_spectre_runtime_request_requires_spectre_libraries(self):
        result, _, _, output = self._configure(onecore=False, spectre_runtime=True, missing_library="libcpmt.lib")
        self.assertNotEqual(result.returncode, 0, output)
        self.assertIn("Required Spectre-mitigated runtime library is missing:", output)

    def test_gdk_skips_desktop_spectre_runtime_request(self):
        self._assert_override_skipped(onecore=False, gdk=True, spectre_runtime=True)

    def _detect_onecore(self, standard_libraries: str, win32: bool = True) -> str:
        repo_root = Path(__file__).resolve().parents[2]
        cmake_module = repo_root / "cmake" / "onnxruntime_msvc_runtime.cmake"
        temporary_directory = tempfile.TemporaryDirectory(prefix="ort-onecore-detect-")
        self.addCleanup(temporary_directory.cleanup)
        script = Path(temporary_directory.name) / "detect.cmake"
        script.write_text(
            f"""
set(WIN32 {"TRUE" if win32 else "FALSE"})
include("{cmake_module.as_posix()}")
onnxruntime_detect_onecore_build("${{TEST_STANDARD_LIBRARIES}}" result)
message(STATUS "ONECORE=${{result}}")
""",
            encoding="utf-8",
        )
        result = subprocess.run(
            ["cmake", f"-DTEST_STANDARD_LIBRARIES={standard_libraries}", "-P", str(script)],
            capture_output=True,
            check=False,
            text=True,
            timeout=120,
        )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        values = [line.partition("ONECORE=")[2] for line in output.splitlines() if "ONECORE=" in line]
        self.assertEqual(len(values), 1, output)
        return values[0]

    def test_detect_desktop_build(self):
        self.assertEqual(self._detect_onecore("kernel32.lib user32.lib gdi32.lib"), "OFF")

    def test_detect_wcos_build(self):
        self.assertEqual(self._detect_onecore("onecoreuap.lib"), "ON")

    def test_detect_gdk_build(self):
        self.assertEqual(self._detect_onecore("onecoreuap_apiset.lib"), "ON")

    def test_detect_non_windows_build(self):
        self.assertEqual(self._detect_onecore("", win32=False), "OFF")

    def test_spectre_runtime_request_requires_spectre_libraries(self):
        result, _, _, output = self._configure(spectre_runtime=True, missing_library="libcmt.lib")
        self.assertNotEqual(result.returncode, 0, output)
        self.assertIn("Required Spectre-mitigated runtime library is missing:", output)

    def test_missing_onecore_dir_fails(self):
        result, _, _, output = self._configure(create_onecore_dir=False)
        self.assertNotEqual(result.returncode, 0, output)
        self.assertIn("OneCore MSVC runtime library directory is missing:", output)

    def test_spectre_does_not_require_non_spectre_onecore_dir(self):
        self._assert_selected("lib/spectre/onecore/x64", cxx_flags="/Qspectre", create_onecore_dir=False)

    def _assert_missing_library_fails(self, library: str) -> None:
        result, _, toolset_dir, output = self._configure(cxx_flags="/Qspectre", missing_library=library)
        expected = (toolset_dir / "lib" / "spectre" / "onecore" / "x64" / library).as_posix()
        self.assertNotEqual(result.returncode, 0, output)
        self.assertIn("Required Spectre-mitigated runtime library is missing:", output)
        self.assertIn("component for this target architecture must be installed", " ".join(output.split()))
        emitted_paths = [Path(line.strip()) for line in output.splitlines() if line.strip().endswith(f"/{library}")]
        self.assertEqual(len(emitted_paths), 1)
        self.assertEqual(emitted_paths[0].name, library)
        self.assertTrue(emitted_paths[0].parent.samefile(Path(expected).parent))


def _add_missing_library_test(library: str) -> None:
    def test(self):
        self._assert_missing_library_fails(library)

    test.__name__ = f"test_missing_{library.replace('.', '_')}_fails"
    setattr(OneCoreSpectreTest, test.__name__, test)


for _library in _REQUIRED_RUNTIME_LIBRARIES:
    _add_missing_library_test(_library)


def _add_missing_debug_library_test(library: str) -> None:
    def test(self):
        self._assert_selected("lib/spectre/onecore/x64", cxx_flags="/Qspectre", missing_library=library)

    test.__name__ = f"test_missing_debug_{library.replace('.', '_')}_is_allowed"
    setattr(OneCoreSpectreTest, test.__name__, test)


for _library in _DEBUG_RUNTIME_LIBRARIES:
    _add_missing_debug_library_test(_library)


def _find_visual_studio_2022_with_clang_cl() -> dict | None:
    if sys.platform != "win32":
        return None
    program_files_x86 = os.environ.get("ProgramFiles(x86)", "")  # noqa: SIM112
    vswhere = Path(program_files_x86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    result = subprocess.run(
        [
            str(vswhere),
            "-products",
            "*",
            "-version",
            "[17.0,18.0)",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Llvm.ClangToolset",
            "-format",
            "json",
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    instances = json.loads(result.stdout or "[]") if result.returncode == 0 else []
    return instances[0] if instances else None


@unittest.skipUnless(_find_visual_studio_2022_with_clang_cl(), "requires Visual Studio 2022 with the ClangCL toolset")
class RealVisualStudioClangClTest(unittest.TestCase):
    """Resolves the MSVC tools root through MSBuild for real Visual Studio generator selections."""

    def setUp(self):
        instance = _find_visual_studio_2022_with_clang_cl()
        self.instance_path = Path(instance["installationPath"])
        self.instance_version = instance["installationVersion"]
        self.aux_build_dir = self.instance_path / "VC" / "Auxiliary" / "Build"

    def _default_tools_version(self) -> str:
        for name in ("Microsoft.VCToolsVersion.v143.default.txt", "Microsoft.VCToolsVersion.default.txt"):
            version_file = self.aux_build_dir / name
            if version_file.is_file():
                return version_file.read_text(encoding="utf-8").strip()
        raise unittest.SkipTest("Visual Studio instance has no default MSVC tools version file")

    def _resolve_tools_root(self, *cmake_args: str) -> Path:
        repo_root = Path(__file__).resolve().parents[2]
        cmake_module = repo_root / "cmake" / "onnxruntime_msvc_runtime.cmake"
        temporary_directory = tempfile.TemporaryDirectory(prefix="ort-msvc-tools-")
        self.addCleanup(temporary_directory.cleanup)
        root = Path(temporary_directory.name)
        source_dir = root / "source"
        source_dir.mkdir()
        (source_dir / "CMakeLists.txt").write_text(
            f"""
cmake_minimum_required(VERSION 3.29)
project(MsvcToolsRoot LANGUAGES NONE)
set(CMAKE_C_COMPILER_ID Clang)
set(CMAKE_C_COMPILER_FRONTEND_VARIANT MSVC)
include("{cmake_module.as_posix()}")
onnxruntime_get_msvc_tools_root(msvc_tools_root)
message(STATUS "MSVC_TOOLS_ROOT=${{msvc_tools_root}}")
""",
            encoding="utf-8",
        )
        command = ["cmake", "-S", str(source_dir), "-B", str(root / "build"), "-G", "Visual Studio 17 2022"]
        command += ["-A", "x64", *cmake_args]
        result = subprocess.run(command, capture_output=True, check=False, text=True, timeout=600)
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        roots = [line.partition("MSVC_TOOLS_ROOT=")[2] for line in output.splitlines() if "MSVC_TOOLS_ROOT=" in line]
        self.assertEqual(len(roots), 1, output)
        return Path(roots[0])

    def test_qualified_generator_instance(self):
        expected = self.instance_path / "VC" / "Tools" / "MSVC" / self._default_tools_version()
        tools_root = self._resolve_tools_root(
            "-T",
            "ClangCL",
            f"-DCMAKE_GENERATOR_INSTANCE={self.instance_path.as_posix()},version={self.instance_version}",
        )
        self.assertTrue(tools_root.samefile(expected), tools_root)

    def test_side_by_side_toolset_alias(self):
        # Side-by-side toolsets are pinned with four-component aliases (for example 14.44.17.14) that map to a
        # different MSVC tools directory name (for example 14.44.35207).
        aliases = sorted(
            path.parent.name
            for path in self.aux_build_dir.glob("*/Microsoft.VCToolsVersion.*.txt")
            if path.name == f"Microsoft.VCToolsVersion.{path.parent.name}.txt" and path.parent.name.count(".") == 3
        )
        if not aliases:
            self.skipTest("Visual Studio instance has no side-by-side toolset alias")
        alias = aliases[-1]
        version = (self.aux_build_dir / alias / f"Microsoft.VCToolsVersion.{alias}.txt").read_text(encoding="utf-8")
        expected = self.instance_path / "VC" / "Tools" / "MSVC" / version.strip()
        if not expected.is_dir():
            self.skipTest(f"MSVC tools for side-by-side alias {alias} are not installed")
        tools_root = self._resolve_tools_root(
            "-T", f"ClangCL,version={alias}", f"-DCMAKE_GENERATOR_INSTANCE={self.instance_path.as_posix()}"
        )
        self.assertTrue(tools_root.samefile(expected), tools_root)


if __name__ == "__main__":
    unittest.main()
