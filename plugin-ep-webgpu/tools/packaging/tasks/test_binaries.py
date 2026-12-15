# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import hashlib
import struct
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import PackagingError
from build_info import BUILD_INFO_FILENAME, BuildInfo, read_build_info, write_build_info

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

    def test_cross_compiles_windows_arm64_with_host_tablegen(self):
        command = binaries._build_py_command(
            "win-arm64",
            "Release",
            "1.2.3",
            Path("build"),
            Path("ort"),
            Path("mirror"),
            actions=("--update",),
            host_platform="win-x64",
            host_tools_dir=Path("host_tools"),
        )
        self.assertIn("--arm64", command)
        self.assertIn("--update", command)
        self.assertNotIn("--build", command)
        defines = self.cmake_defines(command)
        self.assertIn("LLVM_TABLEGEN=host_tools/Release/bin/llvm-tblgen.exe", defines)
        self.assertIn("CLANG_TABLEGEN=host_tools/Release/bin/clang-tblgen.exe", defines)

        native = self.command("win-arm64")
        self.assertNotIn("--arm64", native)
        self.assertFalse([d for d in self.cmake_defines(native) if "TABLEGEN" in d])


class TargetPlatformTest(unittest.TestCase):
    def test_allows_host_platform_and_supported_cross_compilation(self):
        for host, target in (("win-x64", "win-x64"), ("linux-arm64", "linux-arm64"), ("win-x64", "win-arm64")):
            with self.subTest(host=host, target=target):
                binaries.check_target_platform(host, target)

    def test_rejects_unsupported_cross_compilation(self):
        for host, target in (("win-arm64", "win-x64"), ("linux-x64", "linux-arm64"), ("win-x64", "linux-x64")):
            with self.subTest(host=host, target=target), self.assertRaisesRegex(PackagingError, "isn't supported"):
                binaries.check_target_platform(host, target)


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
                unittest.mock.patch.object(binaries, "_mirror_dawn_agility_sdk"),
                unittest.mock.patch.object(binaries, "_stage_binaries"),
                unittest.mock.patch.object(binaries, "run_command", steps.run_command),
                unittest.mock.patch.object(binaries, "_build_host_tablegen", steps.build_host_tablegen),
            ):
                binaries.build_binaries(
                    root / "build_info",
                    root / "build",
                    root / "binaries",
                    root / "ort",
                    [],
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
            steps.build_host_tablegen.assert_called_once_with(
                build_dir / "Release" / "_deps/dawn-src/third_party/directx-shader-compiler/src",
                build_dir / "host_tools",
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


class MirrorDawnAgilitySdkTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.source = self.root / "source dir's"
        (self.source / "cmake").mkdir(parents=True)
        self.config = self.root / "nuget config" / "NuGet.config"
        self.mirror = self.root / "mirror with spaces"
        self.archive = self.root / "sdk.nupkg"
        self.archive.write_bytes(b"test package bytes, preserved without repacking")
        self.digest = hashlib.sha1(self.archive.read_bytes()).hexdigest()
        self.mode = ""
        self.package_dir = None
        which = unittest.mock.patch.object(binaries.shutil, "which", return_value=str(self.root / "nuget.exe"))
        self.which = which.start()
        self.addCleanup(which.stop)
        run = unittest.mock.patch.object(subprocess, "run", side_effect=self.fake_nuget)
        self.run = run.start()
        self.addCleanup(run.stop)
        self.write_pin()

    def write_pin(self, package_id="Microsoft.Direct3D.D3D12", version="1.721.3-preview", digest=None):
        self.url = f"https://www.nuget.org/api/v2/package/{package_id}/{version}"
        self.pin = f"dawn_agility_sdk;{self.url};{digest or self.digest}\n"
        self.deps = self.source / "cmake" / "deps.txt"
        self.deps.write_text("#Name;Url;SHA1\n" + self.pin, encoding="utf-8")
        self.destination = self.mirror / f"www.nuget.org/api/v2/package/{package_id}/{version}.zip"

    def fake_nuget(self, args, *, check, **kwargs):
        self.assertTrue(check)
        self.package_dir = Path(args[args.index("-OutputDirectory") + 1])
        if self.mode == "failure":
            raise subprocess.CalledProcessError(23, args)
        output = self.package_dir / args[2]
        output.mkdir()
        if self.mode != "missing":
            (output / "sdk.nupkg").write_bytes(self.archive.read_bytes())
        if self.mode == "multiple":
            (output / "other.nupkg").write_bytes(self.archive.read_bytes())

    def run_mirror(self):
        try:
            return binaries._mirror_dawn_agility_sdk(self.source, self.mirror, self.config)
        finally:
            if self.package_dir is not None:
                self.assertFalse(self.package_dir.exists())

    def test_mirrors_exact_archive_without_changing_deps(self):
        original = self.deps.read_bytes()
        self.assertEqual(self.run_mirror(), self.destination)
        self.assertEqual(self.destination.read_bytes(), self.archive.read_bytes())
        self.assertEqual(self.deps.read_bytes(), original)
        self.which.assert_called_once_with("nuget.exe")
        args = self.run.call_args.args[0]
        self.assertEqual(args[:3], [self.which.return_value, "install", "Microsoft.Direct3D.D3D12"])
        self.assertEqual(args[args.index("-Version") + 1], "1.721.3-preview")
        self.assertEqual(args[args.index("-ConfigFile") + 1], str(self.config))
        self.assertEqual(args[args.index("-PackageSaveMode") + 1], "nupkg")
        self.assertEqual(args[args.index("-DependencyVersion") + 1], "Ignore")
        for flag in ("-NonInteractive", "-ExcludeVersion"):
            self.assertIn(flag, args)
        self.assertNotIn("-Source", args)

    def test_preserves_comments_other_entries_line_endings_and_bom(self):
        prefix = f"# Same URL in a comment: {self.url}\r\nother;https://example.test/other.zip;{'1' * 40}\r\n"
        suffix = "# trailing comment\r\n"
        self.deps.write_bytes((prefix + self.pin.rstrip("\n") + "\r\n" + suffix).encode("utf-8-sig"))
        original = self.deps.read_bytes()
        self.run_mirror()
        self.assertEqual(self.deps.read_bytes(), original)

    def test_uses_updated_pin_and_overwrites_stale_archive(self):
        self.write_pin(package_id="Microsoft.Direct3D.D3D12.Test", version="2.0.0-preview")
        self.destination.parent.mkdir(parents=True)
        self.destination.write_bytes(b"stale")
        self.run_mirror()
        self.assertEqual(self.destination.read_bytes(), self.archive.read_bytes())
        args = self.run.call_args.args[0]
        self.assertEqual(args[2], "Microsoft.Direct3D.D3D12.Test")
        self.assertEqual(args[args.index("-Version") + 1], "2.0.0-preview")

    def test_accepts_uppercase_sha1(self):
        self.write_pin(digest=self.digest.upper())
        self.assertEqual(self.run_mirror(), self.destination)

    def test_rejects_hash_mismatch(self):
        self.write_pin(digest="0" * 40)
        original = self.deps.read_bytes()
        with self.assertRaisesRegex(PackagingError, "Agility SDK SHA1 mismatch"):
            self.run_mirror()
        self.assertFalse(self.destination.exists())
        self.assertEqual(self.deps.read_bytes(), original)

    def test_rejects_failed_nuget_command(self):
        self.mode = "failure"
        with self.assertRaisesRegex(PackagingError, "exit code 23"):
            self.run_mirror()
        self.assertFalse(self.destination.exists())

    def test_rejects_missing_or_ambiguous_archive(self):
        for mode in ("missing", "multiple"):
            with self.subTest(mode=mode):
                self.mode = mode
                with self.assertRaisesRegex(PackagingError, "Expected exactly one retained .nupkg"):
                    self.run_mirror()
                self.assertFalse(self.destination.exists())

    def test_rejects_invalid_pins_before_acquiring_package(self):
        for entry in (
            "",
            self.pin + self.pin,
            self.pin.replace(self.digest, "invalid"),
            self.pin.replace("https:", "http:"),
        ):
            with self.subTest(entry=entry):
                self.deps.write_text(entry, encoding="utf-8")
                with self.assertRaises(PackagingError):
                    self.run_mirror()
                self.run.assert_not_called()
                self.assertFalse(self.destination.exists())

    def test_reports_missing_nuget_without_bootstrapping(self):
        self.which.return_value = None
        with self.assertRaisesRegex(PackagingError, "nuget.exe must be on PATH"):
            self.run_mirror()
        self.run.assert_not_called()
        self.assertFalse(self.destination.exists())


if __name__ == "__main__":
    unittest.main()
