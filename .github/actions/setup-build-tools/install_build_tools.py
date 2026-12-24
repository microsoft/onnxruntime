#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# Installs ccache, CMake and vcpkg for ONNX Runtime GitHub Actions builds.
# Ported from microsoft/onnxruntime-github-actions setup-build-tools v0.0.15.
# Tools are cached in the runner tool cache using the @actions/tool-cache layout, so existing caches are reused.

import contextlib
import errno
import hashlib
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
import zipfile
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "ci_build"))
from build_tool_info import get_tool_info

sys.stdout.reconfigure(line_buffering=True)
TERRAPIN_PATH = Path("C:/local/Terrapin/TerrapinRetrievalTool.exe")
TERRAPIN_BASE_URL = "https://vcpkg.storage.devpackages.microsoft.io/artifacts/"

PLATFORM = {"Linux": "linux", "Windows": "windows", "macOS": "macos"}[os.environ["RUNNER_OS"]]
# Use the same architecture for the archive and its checksum; the runner agent may be emulated.
HOST_ARCH = platform.machine().lower()
if PLATFORM == "macos":
    ARCH = "universal"
elif HOST_ARCH in ("amd64", "x86_64", "x64"):
    ARCH = "x86_64"
elif HOST_ARCH in ("arm64", "aarch64"):
    ARCH = "arm64" if PLATFORM == "windows" else "aarch64"
else:
    raise SystemExit(f"Unsupported architecture: {HOST_ARCH} on platform: {PLATFORM}")
ARCH_KEY = f"{PLATFORM}-{ARCH}"
TOOL_CACHE = Path(os.environ["RUNNER_TOOL_CACHE"])
TEMP_DIR = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir())


def append_env_file(name, line):
    with open(os.environ[name], "a", encoding="utf-8") as f:
        f.write(line + "\n")


def add_path(directory):
    print(f"Adding {directory} to PATH.")
    append_env_file("GITHUB_PATH", str(directory))
    os.environ["PATH"] = f"{directory}{os.pathsep}{os.environ['PATH']}"


def run(*cmd, cwd=None):
    print(f"[command]{' '.join(str(c) for c in cmd)}", flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def long_path(path):
    # Avoid MAX_PATH failures for deep archive entries on Windows without following symlinks/junctions.
    raw = os.path.abspath(path)
    if PLATFORM != "windows" or raw.startswith(("\\\\?\\", "\\\\.\\")):
        return Path(raw)
    if raw.startswith("\\\\"):
        return Path(f"\\\\?\\UNC\\{raw[2:]}")
    return Path(f"\\\\?\\{raw}")


def use_terrapin():
    if DISABLE_TERRAPIN:
        print("Terrapin usage disabled.")
        return False
    if not TERRAPIN_PATH.exists():
        print(f"::warning::Terrapin tool path provided but not found at '{TERRAPIN_PATH}'.")
        return False
    print(f"Using Terrapin tool @ {TERRAPIN_PATH}")
    return True


def download(url, sha512):
    target = TEMP_DIR / f"{uuid.uuid4()}_{url.rsplit('/', 1)[-1]}"
    if TERRAPIN:
        print(f"Downloading {url} via Terrapin Tool")
        run(
            TERRAPIN_PATH,
            "-b",
            TERRAPIN_BASE_URL,
            "-a",
            "true",
            "-u",
            "Environment",
            "-p",
            url,
            "-s",
            sha512,
            "-d",
            target,
        )
    else:
        print(f"Downloading {url} directly")
        for attempt in range(1, 4):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "onnxruntime-setup-build-tools"})
                with urllib.request.urlopen(request, timeout=300) as response, open(target, "wb") as f:
                    shutil.copyfileobj(response, f)
                break
            except OSError as e:
                target.unlink(missing_ok=True)
                if attempt == 3:
                    raise
                print(f"::warning::Download attempt {attempt} failed: {e}. Retrying...")
                time.sleep(10 * attempt)
    if not target.exists():
        raise SystemExit(f"download failed, expected file not found at: {target}")
    digest = hashlib.sha512()
    with open(target, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest().lower() != sha512.strip().lower():
        target.unlink()
        raise SystemExit(f"SHA512 hash mismatch for downloaded file from {url}.")
    return target


def extract(archive, destination):
    destination.mkdir(parents=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                extracted = Path(zf.extract(info, long_path(destination)))
                mode = info.external_attr >> 16
                if PLATFORM != "windows" and mode and not info.is_dir():
                    extracted.chmod(stat.S_IMODE(mode))
    else:
        run("tar", "-xf", archive, "-C", destination)


def _remove_readonly_on_error(func, failed_path, exc):
    err = exc[1] if isinstance(exc, tuple) else exc
    if isinstance(err, PermissionError):
        try:
            os.chmod(failed_path, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
        except OSError:
            raise err from None
        func(failed_path)
        return
    raise err


def _unlink_file(path):
    target = long_path(path)
    try:
        os.unlink(target)
    except FileNotFoundError:
        return
    except PermissionError as e:
        try:
            os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            raise e from None
        try:
            os.unlink(target)
        except FileNotFoundError:
            return


def _remove_path(path):
    target = long_path(path)
    if not os.path.lexists(target):
        return
    if hasattr(os.path, "isjunction") and os.path.isjunction(target):
        try:
            os.rmdir(target)
        except FileNotFoundError:
            pass
        return
    if os.path.islink(target) or not os.path.isdir(target):
        _unlink_file(path)
        return
    rmtree_kwargs = (
        {"onexc": _remove_readonly_on_error} if sys.version_info >= (3, 12) else {"onerror": _remove_readonly_on_error}
    )
    shutil.rmtree(target, **rmtree_kwargs)


def _is_cached(tool_dir, marker):
    return tool_dir.is_dir() and marker.is_file()


def remove_tree_with_retry(path, attempts=5):
    for attempt in range(1, attempts + 1):
        try:
            _remove_path(path)
            return
        except FileNotFoundError:
            return
        except PermissionError as e:
            if getattr(e, "winerror", None) not in (5, 32) or attempt == attempts:
                raise
            print(f"::warning::Failed to remove {path} on attempt {attempt}: {e}. Retrying...")
            time.sleep(attempt)


@contextlib.contextmanager
def cache_lock(lock_path, poll_interval=0.2):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+b") as lock_file:
        locked = False
        try:
            if os.name == "nt":
                while True:
                    lock_file.seek(0)
                    try:
                        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError as e:
                        if e.errno not in (errno.EACCES, errno.EDEADLK):
                            raise
                        time.sleep(poll_interval)
            else:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                locked = True
            yield
        finally:
            if locked:
                if os.name == "nt":
                    lock_file.seek(0)
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def replace_dir_with_retry(src, dst, tool, marker, attempts=5):
    for attempt in range(1, attempts + 1):
        if _is_cached(dst, marker):
            print(f"Found cached {tool} populated concurrently at: {dst}")
            return False
        if os.path.lexists(long_path(marker)):
            remove_tree_with_retry(marker, attempts=attempts)
        if os.path.lexists(long_path(dst)):
            remove_tree_with_retry(dst, attempts=attempts)
        try:
            os.replace(long_path(src), long_path(dst))
            return True
        except PermissionError as e:
            if _is_cached(dst, marker):
                print(f"Found cached {tool} populated concurrently at: {dst}")
                return False
            if getattr(e, "winerror", None) not in (5, 32) or attempt == attempts:
                raise
            print(f"::warning::Failed to rename {tool} cache directory on attempt {attempt}: {e}. Retrying...")
            time.sleep(attempt)
    return False


def cache_tool(tool, version, url, sha512, root_name, prepare=None):
    tool_dir = TOOL_CACHE / tool / version / ARCH_KEY
    marker = tool_dir.parent / f"{ARCH_KEY}.complete"
    lock_path = tool_dir.parent / f".{ARCH_KEY}.lock"
    if _is_cached(tool_dir, marker):
        print(f"Found cached {tool} at: {tool_dir}")
        return tool_dir

    archive = download(url, sha512)
    staging = tool_dir.parent / f".{ARCH_KEY}-{uuid.uuid4().hex[:8]}"
    populated = False
    try:
        extract(archive, staging)
        root = staging / root_name
        if not root.is_dir():
            raise SystemExit(f"Extracted {tool} directory not found: {root}")
        # Rename before running `prepare` (e.g., bootstrap-vcpkg.bat) on Windows so newly
        # downloaded/executed binaries are not held open by Defender/AV during the rename.
        if prepare and PLATFORM != "windows":
            prepare(root)
        # Serialize check/cleanup/rename/prepare/marker across concurrent jobs sharing the cache.
        with cache_lock(lock_path):
            if replace_dir_with_retry(root, tool_dir, tool, marker):
                try:
                    if prepare and PLATFORM == "windows":
                        prepare(tool_dir)
                except BaseException:
                    try:
                        remove_tree_with_retry(tool_dir)
                    except OSError as cleanup_err:
                        print(f"::warning::Failed to clean up {tool_dir} after prepare failure: {cleanup_err}")
                    raise
                marker.write_text("")
                populated = True
    finally:
        archive.unlink(missing_ok=True)
        if os.path.lexists(long_path(staging)):
            try:
                remove_tree_with_retry(staging)
            except OSError as cleanup_err:
                print(f"::warning::Failed to clean up staging directory {staging}: {cleanup_err}")
    if populated:
        print(f"Cached {tool} at: {tool_dir}")
    return tool_dir


def setup_ccache():
    # build_tool_info.json pins ccache only for Linux x64.
    if PLATFORM != "linux" or ARCH != "x86_64":
        raise SystemExit(f"ccache is only supported on Linux x64, not {ARCH_KEY}.")
    ccache = get_tool_info("ccache", host_arch=HOST_ARCH)
    version = ccache.version
    name = f"ccache-{version}-linux-x86_64-musl-static"
    url = f"https://github.com/ccache/ccache/releases/download/v{version}/{name}.tar.xz"
    ccache_dir = cache_tool("ccache", version, url, ccache.sha512, name)
    print(f"Located extracted CCache root at: {ccache_dir}")
    add_path(ccache_dir)
    run("ccache", "--version")


def setup_cmake(version, sha512):
    name = f"cmake-{version}-{PLATFORM}-{ARCH}"
    url = (
        f"https://github.com/Kitware/CMake/releases/download/v{version}/"
        f"{name}.{'zip' if PLATFORM == 'windows' else 'tar.gz'}"
    )
    cmake_dir = cache_tool("cmake", version, url, sha512, name)
    print(f"Located extracted CMake root at: {cmake_dir}")
    bin_dir = cmake_dir / "CMake.app" / "Contents" / "bin" if PLATFORM == "macos" else cmake_dir / "bin"
    if not bin_dir.exists():
        raise SystemExit(f"CMake 'bin' directory not found: {bin_dir}")
    add_path(bin_dir)
    run("cmake", "--version")


def setup_vcpkg(version, sha512):
    parts = version.split(".")
    cache_version = f"{parts[0]}.{int(parts[1])}.{int(parts[2])}" if len(parts) == 3 else version

    def bootstrap(root):
        print(f"Bootstrapping vcpkg in {root}...")
        if PLATFORM == "windows":
            run("cmd", "/d", "/c", r".\bootstrap-vcpkg.bat", "-disableMetrics", cwd=root)
        else:
            script = root / "bootstrap-vcpkg.sh"
            script.chmod(script.stat().st_mode | 0o111)
            run(script, "-disableMetrics", cwd=root)

    url = f"https://github.com/microsoft/vcpkg/archive/refs/tags/{version}.zip"
    vcpkg_dir = cache_tool("vcpkg", cache_version, url, sha512, f"vcpkg-{version}", bootstrap)
    append_env_file("GITHUB_ENV", f"VCPKG_INSTALLATION_ROOT={vcpkg_dir}")
    print(f"VCPKG_INSTALLATION_ROOT={vcpkg_dir}")


DISABLE_TERRAPIN = os.environ.get("DISABLE_TERRAPIN", "").lower() == "true"
TERRAPIN = use_terrapin()
if os.environ["INSTALL_CCACHE"] == "true":
    print("::group::Setup ccache", flush=True)
    setup_ccache()
    print("::endgroup::", flush=True)
cmake = get_tool_info("cmake", host_arch=HOST_ARCH)
print("::group::Setup cmake", flush=True)
setup_cmake(cmake.version, cmake.sha512)
print("::endgroup::", flush=True)
vcpkg = get_tool_info("vcpkg")
print("::group::Setup vcpkg", flush=True)
setup_vcpkg(vcpkg.version, vcpkg.sha512)
print("::endgroup::", flush=True)
