# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import struct
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import PackagingError
from build_info import BUILD_INFO_FILENAME, BuildInfo, read_build_info, write_build_info

from tasks import _binaries_windows, binaries

PE_MACHINES = {"x64": 0x8664, "arm64": 0xAA64}


def pe_bytes(arch):
    header = bytearray(0x40)
    header[:2] = b"MZ"
    struct.pack_into("<I", header, 0x3C, 0x40)
    return bytes(header) + b"PE\0\0" + struct.pack("<H", PE_MACHINES[arch])


def elf_bytes(machine):
    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<H", header, 18, machine)
    return bytes(header)


def macho_bytes(cpu_type):
    return b"\xcf\xfa\xed\xfe" + struct.pack("<I", cpu_type) + bytes(56)


class BuildPyCommandTest(unittest.TestCase):
    def command(self, platform_id, extra=()):
        return binaries._build_py_command(
            platform_id, "Release", "1.2.3", Path("build"), Path("ort"), Path("mirror"), list(extra)
        )

    def cmake_defines(self, command):
        start = command.index("--cmake_extra_defines") + 1
        end = next((i for i in range(start, len(command)) if command[i].startswith("--")), len(command))
        return command[start:end]

    def test_common_options(self):
        for platform_id in ("win-arm64", "linux-x64", "macos-arm64"):
            with self.subTest(platform=platform_id):
                command = self.command(platform_id)
                self.assertEqual(command[command.index("--use_webgpu") + 1], "shared_lib")
                self.assertEqual(command[command.index("--config") + 1], "Release")
                self.assertEqual(command[command.index("--target") + 1], "onnxruntime_providers_webgpu")
                for flag in ("--use_vcpkg", "--disable_rtti", "--enable_lto", "--use_binskim_compliant_compile_flags"):
                    self.assertIn(flag, command)
                defines = self.cmake_defines(command)
                self.assertIn("onnxruntime_PLUGIN_EP_VERSION=1.2.3", defines)
                self.assertIn("onnxruntime_BUILD_UNIT_TESTS=OFF", defines)

    def test_platform_options(self):
        windows = self.command("win-x64")
        self.assertIn("--use_dawn_agility_sdk", windows)
        self.assertEqual(windows[windows.index("--cmake_deps_mirror_dir") + 1], "mirror")
        self.assertIn("onnxruntime_ENABLE_DAWN_BACKEND_D3D12=1", self.cmake_defines(windows))

        macos = self.command("macos-arm64")
        self.assertIn("CMAKE_OSX_ARCHITECTURES=arm64", self.cmake_defines(macos))
        self.assertNotIn("--use_dawn_agility_sdk", macos)

    def test_task_options_follow_and_take_precedence_over_extra_args(self):
        extra = [
            "--use_vcpkg_ms_internal_asset_cache",
            "--config",
            "Debug",
            "--cmake_extra_defines",
            "onnxruntime_PLUGIN_EP_VERSION=9.9.9",
        ]
        command = self.command("linux-x64", extra)
        self.assertEqual(command[2 : 2 + len(extra)], extra)
        last_config = len(command) - 1 - command[::-1].index("--config")
        self.assertEqual(command[last_config + 1], "Release")
        version_defines = [arg for arg in command if arg.startswith("onnxruntime_PLUGIN_EP_VERSION=")]
        self.assertEqual(version_defines[-1], "onnxruntime_PLUGIN_EP_VERSION=1.2.3")

    def test_sets_macos_deployment_target_only_on_macos(self):
        base_env = {"PATH": "path"}
        self.assertEqual(
            binaries._build_py_env("macos-arm64", base_env), {"PATH": "path", "MACOSX_DEPLOYMENT_TARGET": "14.0"}
        )
        for platform_id in ("win-x64", "linux-arm64"):
            with self.subTest(platform=platform_id):
                self.assertEqual(binaries._build_py_env(platform_id, base_env), base_env)


class TargetPlatformTest(unittest.TestCase):
    def test_allows_host_platform_and_supported_cross_compilation(self):
        for host, target in (("win-x64", "win-x64"), ("linux-arm64", "linux-arm64"), ("win-x64", "win-arm64")):
            with self.subTest(host=host, target=target):
                binaries._check_target_platform(host, target)

    def test_rejects_unsupported_cross_compilation(self):
        for host, target in (("win-arm64", "win-x64"), ("linux-x64", "linux-arm64"), ("win-x64", "linux-x64")):
            with self.subTest(host=host, target=target), self.assertRaisesRegex(PackagingError, "isn't supported"):
                binaries._check_target_platform(host, target)


class BuildBinariesExtraArgsTest(unittest.TestCase):
    def test_rejects_build_py_phase_options(self):
        for arg in ("--update", "--build", "--clean", "--test", "--gen_doc"):
            with self.subTest(arg=arg), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                with (
                    unittest.mock.patch.object(binaries, "get_host_platform", return_value="linux-x64"),
                    self.assertRaisesRegex(PackagingError, f"can't include {arg}"),
                ):
                    binaries.build_binaries(
                        root / "build_info",
                        root / "build",
                        root / "binaries",
                        root / "ort",
                        ["--use_vcpkg_ms_internal_asset_cache", arg],
                    )
                self.assertFalse((root / "binaries").exists())


class BuildBinariesCrossCompileTest(unittest.TestCase):
    def test_builds_host_tablegen_between_configure_and_build(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            info = BuildInfo("1.2.3", "1.2.3", "release", "Release", "a" * 40, "build-1")
            write_build_info(info, root / "build_info" / BUILD_INFO_FILENAME)
            steps = unittest.mock.Mock()
            with (
                unittest.mock.patch.object(binaries, "get_host_platform", return_value="win-x64"),
                unittest.mock.patch.object(binaries, "resolve_nuget_config"),
                unittest.mock.patch.object(_binaries_windows, "mirror_dawn_agility_sdk"),
                unittest.mock.patch.object(binaries, "_stage_binaries"),
                unittest.mock.patch.object(binaries, "run_command", steps.run_command),
                unittest.mock.patch.object(_binaries_windows, "_build_host_tablegen", steps.build_host_tablegen),
            ):
                binaries.build_binaries(
                    root / "build_info",
                    root / "build",
                    root / "binaries",
                    root / "ort",
                    ["--use_vcpkg_ms_internal_asset_cache"],
                    target_platform="win-arm64",
                )

            build_dir = (root / "build").resolve()
            self.assertEqual(
                [call[0] for call in steps.mock_calls], ["run_command", "build_host_tablegen", "run_command"]
            )
            configure, build = steps.run_command.call_args_list[0].args[0], steps.run_command.call_args_list[1].args[0]
            self.assertIn("--update", configure)
            self.assertNotIn("--build", configure)
            self.assertIn("--build", build)
            self.assertNotIn("--update", build)
            host_tools_bin = (build_dir / "Release" / "host_tools" / "Release" / "bin").as_posix()
            for command in (configure, build):
                self.assertEqual(command[2], "--use_vcpkg_ms_internal_asset_cache")
                self.assertIn("--arm64", command)
                self.assertIn(f"LLVM_TABLEGEN={host_tools_bin}/llvm-tblgen.exe", command)
                self.assertIn(f"CLANG_TABLEGEN={host_tools_bin}/clang-tblgen.exe", command)
            steps.build_host_tablegen.assert_called_once_with(
                build_dir / "Release", build_dir / "Release" / "host_tools"
            )
            self.assertEqual(
                read_build_info(root / "binaries" / "win-arm64" / BUILD_INFO_FILENAME).platform, "win-arm64"
            )


class StageBinariesTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.source_dir = self.root / "build"
        self.bin_dir = self.root / "out" / "bin"
        self.symbols_dir = self.root / "out" / "symbols"

    def write(self, name, content):
        path = self.source_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def write_windows_outputs(self, arch, dxcompiler_arch=None):
        self.write("onnxruntime_providers_webgpu.dll", pe_bytes(arch))
        self.write("onnxruntime_providers_webgpu.pdb", b"pdb")
        self.write("dxcompiler.dll", pe_bytes(dxcompiler_arch or arch))
        self.write("D3D12/D3D12Core.dll", pe_bytes(arch))
        self.write("D3D12/d3d12SDKLayers.dll", pe_bytes(arch))
        self.write("D3D12/D3D12Core.pdb", b"pdb")
        self.write("onnxruntime_providers_webgpu.lib", b"not shipped")

    def stage(self, platform_id):
        binaries._stage_binaries(platform_id, self.source_dir, self.bin_dir, self.symbols_dir)

    def staged_files(self, directory=None):
        directory = directory or self.bin_dir
        return sorted(p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file())

    def test_stages_windows_binaries_agility_sdk_directory_and_symbols(self):
        self.write_windows_outputs("arm64")
        self.stage("win-arm64")
        self.assertEqual(
            self.staged_files(),
            [
                "D3D12/D3D12Core.dll",
                "D3D12/D3D12Core.pdb",
                "D3D12/d3d12SDKLayers.dll",
                "dxcompiler.dll",
                "onnxruntime_providers_webgpu.dll",
            ],
        )
        self.assertEqual(self.staged_files(self.symbols_dir), ["onnxruntime_providers_webgpu.pdb"])

    def test_rejects_binary_for_another_architecture(self):
        self.write_windows_outputs("arm64", dxcompiler_arch="x64")
        with self.assertRaisesRegex(PackagingError, r"dxcompiler\.dll has architecture x64, expected arm64"):
            self.stage("win-arm64")

    def test_rejects_missing_output(self):
        self.write("onnxruntime_providers_webgpu.dll", pe_bytes("x64"))
        with self.assertRaisesRegex(PackagingError, "dxcompiler.dll"):
            self.stage("win-x64")

    def test_stages_linux_and_macos_binaries(self):
        for platform_id, name, content in (
            ("linux-arm64", "libonnxruntime_providers_webgpu.so", elf_bytes(183)),
            ("macos-arm64", "libonnxruntime_providers_webgpu.dylib", macho_bytes(0x0100000C)),
        ):
            with self.subTest(platform=platform_id):
                self.write(name, content)
                self.stage(platform_id)
                self.assertIn(name, self.staged_files())
                self.assertFalse(self.symbols_dir.exists())

    def test_binary_arch(self):
        for content, expected in (
            (pe_bytes("x64"), "x64"),
            (elf_bytes(62), "x64"),
            (macho_bytes(0x0100000C), "arm64"),
            (b"not a binary", None),
            (pe_bytes("x64")[:-1], None),
        ):
            with self.subTest(expected=expected):
                path = self.root / "binary"
                path.write_bytes(content)
                self.assertEqual(binaries._get_binary_arch(path), expected)


if __name__ == "__main__":
    unittest.main()
