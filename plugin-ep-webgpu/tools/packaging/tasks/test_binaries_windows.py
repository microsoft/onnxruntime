# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import hashlib
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _common import PackagingError

from tasks import _binaries_windows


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
        which = unittest.mock.patch.object(_binaries_windows.shutil, "which", return_value=str(self.root / "nuget.exe"))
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
            return _binaries_windows.mirror_dawn_agility_sdk(self.source, self.mirror, self.config)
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


class BuildHostTablegenTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.config_build_dir = self.root / "build" / "Release"
        self.config_build_dir.mkdir(parents=True)
        # A custom FetchContent directory, as with --cmake_extra_defines FETCHCONTENT_BASE_DIR=<dir>.
        self.dawn_source_dir = self.root / "fetched" / "dawn-src"
        self.dxc_source_dir = self.dawn_source_dir / "third_party" / "directx-shader-compiler" / "src"
        self.dxc_source_dir.mkdir(parents=True)
        self.host_tools_dir = self.config_build_dir / "host_tools"

    def write_cache(self, entries):
        lines = ["# This is the CMakeCache file.", "// A comment"]
        lines += [f"{name}:{kind}={value}" for name, kind, value in entries]
        (self.config_build_dir / "CMakeCache.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def fake_build(self, command):
        if "--build" in command:
            for tool in ("llvm-tblgen", "clang-tblgen"):
                path = self.host_tools_dir / "Release" / "bin" / f"{tool}.exe"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

    def test_uses_cmake_and_dawn_source_of_configured_build(self):
        cmake = "C:/tools/cmake/bin/cmake.exe"
        self.write_cache(
            [("CMAKE_COMMAND", "INTERNAL", cmake), ("Dawn_SOURCE_DIR", "STATIC", self.dawn_source_dir.as_posix())]
        )
        with unittest.mock.patch.object(_binaries_windows, "run_command", side_effect=self.fake_build) as run:
            _binaries_windows._build_host_tablegen(self.config_build_dir, self.host_tools_dir)

        configure, build = (call.args[0] for call in run.call_args_list)
        self.assertEqual(configure[0], cmake)
        self.assertEqual(Path(configure[configure.index("-S") + 1]), self.dxc_source_dir)
        self.assertEqual(Path(configure[configure.index("-B") + 1]), self.host_tools_dir)
        self.assertEqual(build[:3], [cmake, "--build", str(self.host_tools_dir)])

    def test_rejects_cache_without_dawn_source(self):
        self.write_cache([("CMAKE_COMMAND", "INTERNAL", "cmake")])
        with self.assertRaisesRegex(PackagingError, "doesn't set Dawn_SOURCE_DIR"):
            _binaries_windows._build_host_tablegen(self.config_build_dir, self.host_tools_dir)


if __name__ == "__main__":
    unittest.main()
