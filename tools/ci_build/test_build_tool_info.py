# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import copy
import errno
import hashlib
import io
import os
import runpy
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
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
            self.check_windows_vcpkg_bootstrap(expect_bootstrap=False)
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

    @unittest.skipUnless(os.name == "nt", "Requires Windows cmd.exe")
    def test_windows_vcpkg_unlinks_orphaned_marker_without_tool_dir(self):
        marker_observed_during_bootstrap = []

        def setup_cache(vcpkg_dir):
            vcpkg_dir.parent.mkdir(parents=True)
            vcpkg_dir.with_suffix(".complete").touch()

        def on_bootstrap(vcpkg_dir):
            marker_observed_during_bootstrap.append(vcpkg_dir.with_suffix(".complete").exists())

        self.check_windows_vcpkg_bootstrap(setup_cache=setup_cache, on_bootstrap=on_bootstrap)
        self.assertEqual(marker_observed_during_bootstrap, [False])

    @unittest.skipUnless(os.name == "nt", "Requires Windows cmd.exe")
    def test_windows_vcpkg_cleans_up_tool_dir_when_prepare_fails(self):
        def failing_bootstrap(vcpkg_dir):
            raise subprocess.CalledProcessError(1, ["cmd", "/d", "/c", r".\bootstrap-vcpkg.bat"])

        with tempfile.TemporaryDirectory(prefix="tool cache (test) ") as directory:
            vcpkg_dir = self._vcpkg_dir(Path(directory))
            with self.assertRaises(subprocess.CalledProcessError):
                self.check_windows_vcpkg_bootstrap(
                    cache_dir=Path(directory),
                    on_bootstrap=failing_bootstrap,
                )
            self.assertFalse(vcpkg_dir.exists())
            self.assertFalse(vcpkg_dir.with_suffix(".complete").exists())

    @unittest.skipUnless(os.name == "nt", "Requires Windows cmd.exe")
    def test_windows_vcpkg_replaces_readonly_and_nondir_stale_dst(self):
        def setup_readonly_dir(vcpkg_dir):
            vcpkg_dir.mkdir(parents=True)
            readonly_file = vcpkg_dir / "stale.txt"
            readonly_file.write_text("stale", encoding="utf-8")
            os.chmod(readonly_file, stat.S_IREAD)

        self.check_windows_vcpkg_bootstrap(setup_cache=setup_readonly_dir)

        def setup_nondir_file(vcpkg_dir):
            vcpkg_dir.parent.mkdir(parents=True)
            vcpkg_dir.write_text("not a directory", encoding="utf-8")
            os.chmod(vcpkg_dir, stat.S_IREAD)

        self.check_windows_vcpkg_bootstrap(setup_cache=setup_nondir_file)

        with tempfile.TemporaryDirectory(prefix="tool cache (test) ") as directory:
            cache = Path(directory)
            external_target = cache / "external_target"
            external_target.mkdir()
            sentinel = external_target / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")

            def setup_junction(vcpkg_dir):
                vcpkg_dir.parent.mkdir(parents=True)
                subprocess.run(["cmd", "/c", "mklink", "/J", str(vcpkg_dir), str(external_target)], check=True)

            self.check_windows_vcpkg_bootstrap(cache_dir=cache, setup_cache=setup_junction)
            self.assertTrue(sentinel.is_file(), "Removing stale junction must not delete its target directory")

    @unittest.skipUnless(os.name == "nt", "Requires Windows cmd.exe")
    def test_windows_vcpkg_retries_transient_rmtree_failure(self):
        denied = PermissionError(errno.EACCES, "Sharing violation", None, 32)
        real_rmtree = shutil.rmtree
        dst_calls = []

        def setup_stale_dir(vcpkg_dir):
            vcpkg_dir.mkdir(parents=True)
            (vcpkg_dir / "stale.txt").write_text("stale", encoding="utf-8")

        def flaky_rmtree(path, *args, **kwargs):
            normalized = Path(str(path).removeprefix("\\\\?\\"))
            if normalized.name == "windows-x86_64":
                dst_calls.append(normalized)
                if len(dst_calls) == 1:
                    raise denied
            return real_rmtree(path, *args, **kwargs)

        with (
            patch("shutil.rmtree", side_effect=flaky_rmtree),
            patch("time.sleep") as sleep,
        ):
            self.check_windows_vcpkg_bootstrap(setup_cache=setup_stale_dir)
        self.assertEqual(len(dst_calls), 2)
        sleep.assert_called_once_with(1)

    @unittest.skipUnless(os.name == "nt", "Requires Windows cmd.exe")
    def test_windows_vcpkg_serializes_concurrent_bootstrap_with_lock(self):
        installer = (
            Path(__file__).resolve().parents[2] / ".github" / "actions" / "setup-build-tools" / "install_build_tools.py"
        )
        cmake = build_tool_info.get_tool_info("cmake", host_os="win32", host_arch="x64")
        vcpkg = build_tool_info.get_tool_info("vcpkg")
        with tempfile.TemporaryDirectory(prefix="tool cache (test) ") as directory:
            cache = Path(directory)
            cmake_dir = cache / "cmake" / cmake.version / "windows-x86_64"
            (cmake_dir / "bin").mkdir(parents=True)
            cmake_dir.with_suffix(".complete").touch()
            vcpkg_dir = self._vcpkg_dir(cache)
            lock_path = vcpkg_dir.parent / ".windows-x86_64.lock"

            archive_bytes = io.BytesIO()
            with zipfile.ZipFile(archive_bytes, "w") as fixture:
                fixture.writestr(
                    f"vcpkg-{vcpkg.version}/bootstrap-vcpkg.bat",
                    '@echo off\r\nif not "%~1"=="-disableMetrics" exit /b 1\r\n>vcpkg.exe echo bootstrapped\r\n',
                )
            raw_archive = archive_bytes.getvalue()
            sha512 = hashlib.sha512(raw_archive).hexdigest()
            metadata = copy.deepcopy(build_tool_info._BUILD_TOOL_INFO)
            metadata["vcpkg"]["sha512"] = sha512

            env = {
                "RUNNER_OS": "Windows",
                "RUNNER_TOOL_CACHE": str(cache),
                "RUNNER_TEMP": str(cache),
                "INSTALL_CCACHE": "false",
                "DISABLE_TERRAPIN": "true",
                "GITHUB_PATH": str(cache / "path"),
                "GITHUB_ENV": str(cache / "env"),
            }
            real_run = subprocess.run
            bootstrap_cwds = []
            bootstrap_started = threading.Event()
            release_bootstrap = threading.Event()
            second_finished = threading.Event()
            errors = []

            def fake_run(command, **kwargs):
                if command[0] == "cmd":
                    bootstrap_cwds.append(Path(kwargs["cwd"]))
                    bootstrap_started.set()
                    if not release_bootstrap.wait(timeout=10):
                        raise TimeoutError("Timed out waiting to release first bootstrap")
                    return real_run(command, **kwargs)
                return None

            def run_installer(done_event=None):
                try:
                    runpy.run_path(str(installer))
                except (Exception, SystemExit) as exc:
                    errors.append(exc)
                finally:
                    if done_event is not None:
                        done_event.set()

            with (
                patch.dict(os.environ, env),
                patch.object(sys, "path", sys.path.copy()),
                patch.object(sys.stdout, "reconfigure"),
                patch("platform.machine", return_value="AMD64"),
                patch.object(build_tool_info, "_BUILD_TOOL_INFO", metadata),
                patch("urllib.request.urlopen", side_effect=lambda *a, **kw: io.BytesIO(raw_archive)),
                patch("subprocess.run", side_effect=fake_run),
            ):
                first_thread = threading.Thread(target=run_installer)
                first_thread.start()
                self.assertTrue(bootstrap_started.wait(timeout=10))

                second_thread = threading.Thread(target=run_installer, args=(second_finished,))
                second_thread.start()
                # Give the second job time to download, extract, and block on the per-cache-key lock.
                time.sleep(0.5)
                self.assertFalse(
                    second_finished.is_set(), "Second job bypassed cache lock while first was bootstrapping"
                )
                self.assertTrue(lock_path.exists())

                release_bootstrap.set()
                first_thread.join(timeout=10)
                second_thread.join(timeout=10)

            self.assertFalse(first_thread.is_alive())
            self.assertFalse(second_thread.is_alive())
            if errors:
                raise errors[0]
            self.assertEqual(bootstrap_cwds, [vcpkg_dir])
            self.assertEqual((vcpkg_dir / "vcpkg.exe").read_text().strip(), "bootstrapped")
            self.assertTrue(vcpkg_dir.with_suffix(".complete").is_file())

    @staticmethod
    def _vcpkg_dir(cache):
        vcpkg = build_tool_info.get_tool_info("vcpkg")
        vcpkg_version = ".".join(str(int(part)) for part in vcpkg.version.split("."))
        return cache / "vcpkg" / vcpkg_version / "windows-x86_64"

    def check_windows_vcpkg_bootstrap(
        self,
        *,
        expect_bootstrap=True,
        setup_cache=None,
        on_bootstrap=None,
        cache_dir=None,
    ):
        installer = (
            Path(__file__).resolve().parents[2] / ".github" / "actions" / "setup-build-tools" / "install_build_tools.py"
        )
        cmake = build_tool_info.get_tool_info("cmake", host_os="win32", host_arch="x64")
        vcpkg = build_tool_info.get_tool_info("vcpkg")
        temp_ctx = tempfile.TemporaryDirectory(prefix="tool cache (test) ") if cache_dir is None else None
        try:
            cache = Path(temp_ctx.name) if temp_ctx is not None else cache_dir
            cmake_dir = cache / "cmake" / cmake.version / "windows-x86_64"
            (cmake_dir / "bin").mkdir(parents=True, exist_ok=True)
            cmake_dir.with_suffix(".complete").touch()
            vcpkg_dir = self._vcpkg_dir(cache)
            if setup_cache is not None:
                setup_cache(vcpkg_dir)
            archive_bytes = io.BytesIO()
            with zipfile.ZipFile(archive_bytes, "w") as fixture:
                fixture.writestr(
                    f"vcpkg-{vcpkg.version}/bootstrap-vcpkg.bat",
                    '@echo off\r\nif not "%~1"=="-disableMetrics" exit /b 1\r\n>vcpkg.exe echo bootstrapped\r\n',
                )
            raw_archive = archive_bytes.getvalue()
            sha512 = hashlib.sha512(raw_archive).hexdigest()
            env = {
                "RUNNER_OS": "Windows",
                "RUNNER_TOOL_CACHE": str(cache),
                "RUNNER_TEMP": str(cache),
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
                    cwd = Path(kwargs["cwd"])
                    bootstrap_cwds.append(cwd)
                    if on_bootstrap is not None:
                        on_bootstrap(cwd)
                    return run(command, **kwargs)
                return None

            with (
                patch.dict(os.environ, env),
                patch.object(sys, "path", sys.path.copy()),
                patch.object(sys.stdout, "reconfigure"),
                patch("platform.machine", return_value="AMD64"),
                patch.object(build_tool_info, "_BUILD_TOOL_INFO", metadata),
                patch("urllib.request.urlopen", side_effect=lambda *a, **kw: io.BytesIO(raw_archive)),
                patch("subprocess.run", side_effect=fake_run),
            ):
                runpy.run_path(str(installer))
            if expect_bootstrap:
                self.assertEqual(bootstrap_cwds, [vcpkg_dir])
            else:
                self.assertEqual(bootstrap_cwds, [])
            self.assertEqual((vcpkg_dir / "vcpkg.exe").read_text().strip(), "bootstrapped")
            self.assertTrue(vcpkg_dir.with_suffix(".complete").is_file())
        finally:
            if temp_ctx is not None:
                temp_ctx.cleanup()

    def test_windows_installer_uses_arm64_cache_with_x64_runner_agent(self):
        self.check_installer_arm64_cache("Windows", "win32", "ARM64", "windows-arm64")

    def test_linux_installer_uses_arm64_cache_without_ccache(self):
        self.check_installer_arm64_cache("Linux", "linux", "aarch64", "linux-aarch64")

    @unittest.skipIf(os.name == "nt", "Requires POSIX fcntl.flock")
    def test_posix_vcpkg_serializes_concurrent_bootstrap_with_lock(self):
        installer = (
            Path(__file__).resolve().parents[2] / ".github" / "actions" / "setup-build-tools" / "install_build_tools.py"
        )
        cmake = build_tool_info.get_tool_info("cmake", host_os="linux", host_arch="aarch64")
        vcpkg = build_tool_info.get_tool_info("vcpkg")
        vcpkg_version = ".".join(str(int(part)) for part in vcpkg.version.split("."))
        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir)
            cmake_dir = cache / "cmake" / cmake.version / "linux-aarch64"
            (cmake_dir / "bin").mkdir(parents=True)
            cmake_dir.with_suffix(".complete").touch()
            vcpkg_dir = cache / "vcpkg" / vcpkg_version / "linux-aarch64"
            lock_path = vcpkg_dir.parent / ".linux-aarch64.lock"
            archive_bytes = io.BytesIO()
            with zipfile.ZipFile(archive_bytes, "w") as fixture:
                fixture.writestr(f"vcpkg-{vcpkg.version}/bootstrap-vcpkg.sh", "#!/bin/sh\n")
            raw_archive = archive_bytes.getvalue()
            sha512 = hashlib.sha512(raw_archive).hexdigest()
            metadata = copy.deepcopy(build_tool_info._BUILD_TOOL_INFO)
            metadata["vcpkg"]["sha512"] = sha512
            env = {
                "RUNNER_OS": "Linux",
                "RUNNER_TOOL_CACHE": temp_dir,
                "RUNNER_TEMP": temp_dir,
                "INSTALL_CCACHE": "false",
                "DISABLE_TERRAPIN": "true",
                "GITHUB_PATH": str(cache / "path"),
                "GITHUB_ENV": str(cache / "env"),
            }
            lock_acquired = threading.Event()
            release_lock = threading.Event()
            second_finished = threading.Event()
            errors = []
            real_replace = os.replace

            def slow_first_replace(src, dst):
                if not lock_acquired.is_set():
                    lock_acquired.set()
                    if not release_lock.wait(timeout=10):
                        raise TimeoutError("Timed out waiting to release first POSIX cache lock")
                return real_replace(src, dst)

            def run_installer(done_event=None):
                try:
                    runpy.run_path(str(installer))
                except (Exception, SystemExit) as exc:
                    errors.append(exc)
                finally:
                    if done_event is not None:
                        done_event.set()

            with (
                patch.dict(os.environ, env),
                patch.object(sys, "platform", "linux"),
                patch.object(sys, "path", sys.path.copy()),
                patch.object(sys.stdout, "reconfigure"),
                patch("platform.machine", return_value="aarch64"),
                patch.object(build_tool_info, "_BUILD_TOOL_INFO", metadata),
                patch("urllib.request.urlopen", side_effect=lambda *a, **kw: io.BytesIO(raw_archive)),
                patch("subprocess.run"),
                patch("os.replace", side_effect=slow_first_replace),
            ):
                first_thread = threading.Thread(target=run_installer)
                first_thread.start()
                self.assertTrue(lock_acquired.wait(timeout=10))

                second_thread = threading.Thread(target=run_installer, args=(second_finished,))
                second_thread.start()
                time.sleep(0.5)
                self.assertFalse(second_finished.is_set(), "Second job bypassed POSIX cache lock while first held it")
                self.assertTrue(lock_path.exists())

                release_lock.set()
                first_thread.join(timeout=10)
                second_thread.join(timeout=10)

            self.assertFalse(first_thread.is_alive())
            self.assertFalse(second_thread.is_alive())
            if errors:
                raise errors[0]
            self.assertTrue(vcpkg_dir.is_dir())
            self.assertTrue(vcpkg_dir.with_suffix(".complete").is_file())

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

    def test_windows_long_path_handles_drive_unc_and_extended_paths(self):
        installer = (
            Path(__file__).resolve().parents[2] / ".github" / "actions" / "setup-build-tools" / "install_build_tools.py"
        )
        cmake = build_tool_info.get_tool_info("cmake", host_os="win32", host_arch="AMD64")
        vcpkg = build_tool_info.get_tool_info("vcpkg")
        vcpkg_version = ".".join(str(int(part)) for part in vcpkg.version.split("."))
        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir)
            cmake_dir = cache / "cmake" / cmake.version / "windows-x86_64"
            vcpkg_dir = cache / "vcpkg" / vcpkg_version / "windows-x86_64"
            (cmake_dir / "bin").mkdir(parents=True)
            vcpkg_dir.mkdir(parents=True)
            for tool_dir in (cmake_dir, vcpkg_dir):
                tool_dir.with_suffix(".complete").touch()
            env = {
                "RUNNER_OS": "Windows",
                "RUNNER_TOOL_CACHE": temp_dir,
                "RUNNER_TEMP": temp_dir,
                "INSTALL_CCACHE": "false",
                "DISABLE_TERRAPIN": "true",
                "GITHUB_PATH": str(cache / "path"),
                "GITHUB_ENV": str(cache / "env"),
            }
            with (
                patch.dict(os.environ, env),
                patch.object(sys, "path", sys.path.copy()),
                patch.object(sys.stdout, "reconfigure"),
                patch("platform.machine", return_value="AMD64"),
                patch("subprocess.run"),
                patch("urllib.request.urlopen", side_effect=AssertionError("Expected a cache hit")),
            ):
                ns = runpy.run_path(str(installer), run_name="install_build_tools_test")

            long_path = ns["long_path"]
            with patch("os.path.abspath", side_effect=lambda p: str(p)):
                self.assertEqual(str(long_path(r"C:\hostedtoolcache\vcpkg")), r"\\?\C:\hostedtoolcache\vcpkg")
                self.assertEqual(str(long_path(r"\\server\share\vcpkg")), r"\\?\UNC\server\share\vcpkg")
                self.assertEqual(str(long_path(r"\\?\C:\already\extended")), r"\\?\C:\already\extended")
                self.assertEqual(str(long_path(r"\\.\pipe\test")), r"\\.\pipe\test")


if __name__ == "__main__":
    unittest.main()
