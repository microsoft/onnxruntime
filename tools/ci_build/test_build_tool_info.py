# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import copy
import errno
import hashlib
import io
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import DEFAULT, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_tool_info

HOST_SHA512_CASES = (
    ("cmake", "linux", "x86_64", "linux", "x64"),
    ("cmake", "linux", "aarch64", "linux", "arm64"),
    ("cmake", "win32", "AMD64", "windows", "x64"),
    ("cmake", "win32", "ARM64", "windows", "arm64"),
    ("cmake", "darwin", "x64", "macos", "universal"),
    ("cmake", "darwin", "arm64", "macos", "universal"),
    ("ccache", "linux", "x64", "linux", "x64"),
)
UNSUPPORTED_CASES = (
    ("cmake", "freebsd", "x64"),
    ("cmake", "linux", "s390x"),
    ("cmake", "darwin", "ppc64"),
    ("ccache", "linux", "arm64"),
    ("ccache", "darwin", "arm64"),
    ("ccache", "win32", "x64"),
)


class TestBuildToolInfo(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Requires Windows cmd.exe")
    def test_windows_vcpkg_bootstrap_with_spaces_in_cold_cache_path(self):
        self.check_windows_vcpkg_bootstrap()

    @unittest.skipUnless(os.name == "nt", "Requires Windows cmd.exe")
    def test_windows_vcpkg_retries_transient_cache_rename_failure(self):
        denied = PermissionError(errno.EACCES, "Access is denied", None, 5)
        with (
            patch("os.replace", wraps=os.replace, side_effect=[denied, DEFAULT]) as replace,
            patch("time.sleep") as sleep,
        ):
            self.check_windows_vcpkg_bootstrap()
        self.assertEqual(replace.call_count, 2)
        sleep.assert_called_once_with(1)

    @unittest.skipUnless(os.name == "nt", "Requires Windows cmd.exe")
    def test_windows_vcpkg_reuses_concurrently_populated_cache(self):
        denied = PermissionError(errno.EACCES, "Access is denied", None, 5)
        real_replace = os.replace

        def concurrent_populate(src, dst):
            real_replace(src, dst)
            # Simulate another job completing the cache before our rename succeeded.
            dst_path = Path(str(dst).removeprefix("\\\\?\\"))
            (dst_path / "vcpkg.exe").write_text("bootstrapped\n", encoding="utf-8")
            dst_path.with_suffix(".complete").touch()
            raise denied

        with (
            patch("os.replace", side_effect=concurrent_populate) as replace,
            patch("time.sleep") as sleep,
        ):
            self.check_windows_vcpkg_bootstrap()
        self.assertEqual(replace.call_count, 1)
        sleep.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "Requires Windows cmd.exe")
    def test_windows_vcpkg_propagates_persistent_cache_rename_failure(self):
        failures = [PermissionError(errno.EACCES, "Sharing violation", None, 32) for _ in range(5)]
        with (
            patch("os.replace", side_effect=failures) as replace,
            patch("time.sleep") as sleep,
            self.assertRaises(PermissionError) as error,
        ):
            self.check_windows_vcpkg_bootstrap()
        self.assertIs(error.exception, failures[-1])
        self.assertEqual(replace.call_count, 5)
        self.assertEqual(sleep.call_count, 4)

    def check_windows_vcpkg_bootstrap(self):
        installer = (
            Path(__file__).resolve().parents[2] / ".github" / "actions" / "setup-build-tools" / "install_build_tools.py"
        )
        cmake = build_tool_info.get_tool_info("cmake", host_os="win32", host_arch="x64")
        vcpkg = build_tool_info.get_tool_info("vcpkg")
        vcpkg_version = ".".join(str(int(part)) for part in vcpkg.version.split("."))
        with tempfile.TemporaryDirectory(prefix="tool cache (test) ") as directory:
            cache = Path(directory)
            cmake_dir = cache / "cmake" / cmake.version / "windows-x86_64"
            (cmake_dir / "bin").mkdir(parents=True)
            cmake_dir.with_suffix(".complete").touch()
            vcpkg_dir = cache / "vcpkg" / vcpkg_version / "windows-x86_64"
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w") as fixture:
                fixture.writestr(
                    f"vcpkg-{vcpkg.version}/bootstrap-vcpkg.bat",
                    '@echo off\r\nif not "%~1"=="-disableMetrics" exit /b 1\r\n>vcpkg.exe echo bootstrapped\r\n',
                )
            sha512 = hashlib.sha512(archive.getvalue()).hexdigest()
            archive.seek(0)
            env = {
                "RUNNER_OS": "Windows",
                "RUNNER_TOOL_CACHE": directory,
                "RUNNER_TEMP": directory,
                "INSTALL_CCACHE": "false",
                "DISABLE_TERRAPIN": "true",
                "GITHUB_PATH": str(cache / "path"),
                "GITHUB_ENV": str(cache / "env"),
            }
            metadata = copy.deepcopy(build_tool_info._BUILD_TOOL_INFO)
            metadata["vcpkg"]["sha512"] = sha512
            run = subprocess.run
            bootstrap_cwds = []

            def fake_run(command, **kwargs):
                if command[0] == "cmd":
                    bootstrap_cwds.append(Path(kwargs["cwd"]))
                    return run(command, **kwargs)
                return None

            with (
                patch.dict(os.environ, env),
                patch.object(sys, "path", sys.path.copy()),
                patch.object(sys.stdout, "reconfigure"),
                patch("platform.machine", return_value="AMD64"),
                patch.object(build_tool_info, "_BUILD_TOOL_INFO", metadata),
                patch("urllib.request.urlopen", return_value=archive),
                patch("subprocess.run", side_effect=fake_run),
            ):
                runpy.run_path(str(installer))
            if bootstrap_cwds:
                self.assertEqual(bootstrap_cwds, [vcpkg_dir])
            self.assertEqual((vcpkg_dir / "vcpkg.exe").read_text().strip(), "bootstrapped")
            self.assertTrue(vcpkg_dir.with_suffix(".complete").is_file())

    def test_windows_installer_uses_arm64_cache_with_x64_runner_agent(self):
        self.check_installer_arm64_cache("Windows", "win32", "ARM64", "windows-arm64")

    def test_linux_installer_uses_arm64_cache_without_ccache(self):
        self.check_installer_arm64_cache("Linux", "linux", "aarch64", "linux-aarch64")

    def check_installer_arm64_cache(self, runner_os, host_os, host_arch, arch_key):
        installer = (
            Path(__file__).resolve().parents[2] / ".github" / "actions" / "setup-build-tools" / "install_build_tools.py"
        )
        cmake = build_tool_info.get_tool_info("cmake", host_os=host_os, host_arch=host_arch)
        vcpkg = build_tool_info.get_tool_info("vcpkg")
        vcpkg_version = ".".join(str(int(part)) for part in vcpkg.version.split("."))

        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir)
            cmake_dir = cache / "cmake" / cmake.version / arch_key
            vcpkg_dir = cache / "vcpkg" / vcpkg_version / arch_key
            (cmake_dir / "bin").mkdir(parents=True)
            vcpkg_dir.mkdir(parents=True)
            for tool_dir in (cmake_dir, vcpkg_dir):
                tool_dir.with_suffix(".complete").touch()
            env = {
                "RUNNER_OS": runner_os,
                "RUNNER_ARCH": "X64",
                "RUNNER_TOOL_CACHE": temp_dir,
                "INSTALL_CCACHE": "false",
                "DISABLE_TERRAPIN": "true",
                "GITHUB_PATH": str(cache / "path"),
                "GITHUB_ENV": str(cache / "env"),
            }
            with (
                patch.dict(os.environ, env),
                patch.object(sys, "platform", host_os),
                patch.object(sys, "path", sys.path.copy()),
                patch.object(sys.stdout, "reconfigure"),
                patch("platform.machine", return_value=host_arch),
                patch("subprocess.run"),
                patch("urllib.request.urlopen", side_effect=AssertionError("Expected a cache hit")),
            ):
                runpy.run_path(str(installer))
                if runner_os == "Linux":
                    with (
                        patch.dict(os.environ, {"INSTALL_CCACHE": "true"}),
                        self.assertRaisesRegex(SystemExit, "ccache is only supported on Linux x64"),
                    ):
                        runpy.run_path(str(installer))
            self.assertEqual((cache / "path").read_text(encoding="utf-8").strip(), str(cmake_dir / "bin"))
            self.assertEqual(
                (cache / "env").read_text(encoding="utf-8").strip(), f"VCPKG_INSTALLATION_ROOT={vcpkg_dir}"
            )

    def test_select_host_sha512(self):
        for tool, host_os, host_arch, os_key, arch_key in HOST_SHA512_CASES:
            with self.subTest(tool=tool, host_os=host_os, host_arch=host_arch):
                info = build_tool_info.get_tool_info(tool, host_os=host_os, host_arch=host_arch)
                self.assertEqual(info.sha512, build_tool_info._BUILD_TOOL_INFO[tool]["sha512"][os_key][arch_key])

        # vcpkg tool info is host-independent, including for build.py's fallback clone.
        self.assertEqual(
            build_tool_info.get_tool_info("vcpkg", host_os="freebsd", host_arch="mips"),
            build_tool_info.get_tool_info("vcpkg"),
        )

    def test_reject_unsupported_hosts(self):
        for tool, host_os, host_arch in UNSUPPORTED_CASES:
            with (
                self.subTest(tool=tool, host_os=host_os, host_arch=host_arch),
                self.assertRaisesRegex(ValueError, f"No {tool} SHA-512 configured"),
            ):
                build_tool_info.get_tool_info(tool, host_os=host_os, host_arch=host_arch)

    def test_reject_missing_or_invalid_metadata(self):
        metadata = copy.deepcopy(build_tool_info._BUILD_TOOL_INFO)
        del metadata["cmake"]["sha512"]["windows"]["arm64"]
        with (
            patch.object(build_tool_info, "_BUILD_TOOL_INFO", metadata),
            self.assertRaisesRegex(ValueError, "No cmake SHA-512 configured"),
        ):
            build_tool_info.get_tool_info("cmake", host_os="win32", host_arch="arm64")

        for field, value in (("sha512", "invalid"), ("version", "invalid\nversion"), ("version", "invalid\n")):
            with self.subTest(field=field):
                metadata = copy.deepcopy(build_tool_info._BUILD_TOOL_INFO)
                metadata["vcpkg"][field] = value
                with (
                    patch.object(build_tool_info, "_BUILD_TOOL_INFO", metadata),
                    self.assertRaisesRegex(ValueError, "Invalid vcpkg"),
                ):
                    build_tool_info.get_tool_info("vcpkg")

        with self.assertRaises(KeyError):
            build_tool_info.get_tool_info("unknown")


if __name__ == "__main__":
    unittest.main()
