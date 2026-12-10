# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_info import PackagingError

from tasks import binaries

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

    def test_appends_extra_args_after_cmake_defines(self):
        command = self.command("linux-x64", ["--use_vcpkg_ms_internal_asset_cache", "--cmake_extra_defines", "X=1"])
        self.assertEqual(command[-3:], ["--use_vcpkg_ms_internal_asset_cache", "--cmake_extra_defines", "X=1"])
        self.assertNotIn("--use_vcpkg_ms_internal_asset_cache", self.cmake_defines(command))

    def test_sets_macos_deployment_target_only_on_macos(self):
        base_env = {"PATH": "path"}
        self.assertEqual(
            binaries._build_py_env("macos-arm64", base_env), {"PATH": "path", "MACOSX_DEPLOYMENT_TARGET": "14.0"}
        )
        for platform_id in ("win-x64", "linux-arm64"):
            with self.subTest(platform=platform_id):
                self.assertEqual(binaries._build_py_env(platform_id, base_env), base_env)


class StageBinariesTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.source_dir = self.root / "build"
        self.bin_dir = self.root / "out" / "bin"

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

    def staged_files(self):
        return sorted(p.relative_to(self.bin_dir).as_posix() for p in self.bin_dir.rglob("*") if p.is_file())

    def test_stages_windows_binaries_and_agility_sdk_directory(self):
        self.write_windows_outputs("arm64")
        binaries._stage_binaries("win-arm64", self.source_dir, self.bin_dir)
        self.assertEqual(
            self.staged_files(),
            [
                "D3D12/D3D12Core.dll",
                "D3D12/D3D12Core.pdb",
                "D3D12/d3d12SDKLayers.dll",
                "dxcompiler.dll",
                "onnxruntime_providers_webgpu.dll",
                "onnxruntime_providers_webgpu.pdb",
            ],
        )

    def test_rejects_binary_for_another_architecture(self):
        self.write_windows_outputs("arm64", dxcompiler_arch="x64")
        with self.assertRaisesRegex(PackagingError, r"dxcompiler\.dll has architecture x64, expected arm64"):
            binaries._stage_binaries("win-arm64", self.source_dir, self.bin_dir)

    def test_rejects_missing_output(self):
        self.write("onnxruntime_providers_webgpu.dll", pe_bytes("x64"))
        with self.assertRaisesRegex(PackagingError, "dxcompiler.dll"):
            binaries._stage_binaries("win-x64", self.source_dir, self.bin_dir)

    def test_stages_linux_and_macos_binaries(self):
        for platform_id, name, content in (
            ("linux-arm64", "libonnxruntime_providers_webgpu.so", elf_bytes(183)),
            ("macos-arm64", "libonnxruntime_providers_webgpu.dylib", macho_bytes(0x0100000C)),
        ):
            with self.subTest(platform=platform_id):
                self.write(name, content)
                binaries._stage_binaries(platform_id, self.source_dir, self.bin_dir)
                self.assertIn(name, self.staged_files())

    def test_binary_arch(self):
        for content, expected in (
            (pe_bytes("x64"), "x64"),
            (elf_bytes(62), "x64"),
            (macho_bytes(0x0100000C), "arm64"),
            (b"not a binary", None),
        ):
            with self.subTest(expected=expected):
                path = self.root / "binary"
                path.write_bytes(content)
                self.assertEqual(binaries._get_binary_arch(path), expected)


if __name__ == "__main__":
    unittest.main()
