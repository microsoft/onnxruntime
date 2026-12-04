#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# Installs ccache, CMake and vcpkg for ONNX Runtime GitHub Actions builds.
# Ported from microsoft/onnxruntime-github-actions setup-build-tools v0.0.15.
# Tools are cached in the runner tool cache using the @actions/tool-cache layout, so existing caches are reused.

import hashlib
import os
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

sys.stdout.reconfigure(line_buffering=True)
TERRAPIN_PATH = Path("C:/local/Terrapin/TerrapinRetrievalTool.exe")
TERRAPIN_BASE_URL = "https://vcpkg.storage.devpackages.microsoft.io/artifacts/"

PLATFORM = {"Linux": "linux", "Windows": "windows", "macOS": "macos"}[os.environ["RUNNER_OS"]]
RUNNER_ARCH = os.environ["RUNNER_ARCH"]
if PLATFORM == "macos":
    ARCH = "universal"
elif RUNNER_ARCH == "X64":
    ARCH = "x86_64"
elif RUNNER_ARCH == "ARM64":
    ARCH = "arm64" if PLATFORM == "windows" else "aarch64"
else:
    raise SystemExit(f"Unsupported architecture: {RUNNER_ARCH} on platform: {PLATFORM}")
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
    # Avoid MAX_PATH failures for deep archive entries on Windows.
    path = Path(path).resolve()
    return Path(f"\\\\?\\{path}") if PLATFORM == "windows" and not str(path).startswith("\\\\?\\") else path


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


def single_directory(directory, tool):
    dirs = [d for d in directory.iterdir() if d.is_dir()]
    if len(dirs) != 1:
        raise SystemExit(
            f"Could not locate extracted {tool} directory in {directory}. Found: {', '.join(d.name for d in dirs)}"
        )
    print(f"::warning::Assuming single directory '{dirs[0].name}' is {tool} root.")
    return dirs[0]


def cache_tool(tool, version, url, sha512, find_root):
    tool_dir = TOOL_CACHE / tool / version / ARCH_KEY
    marker = tool_dir.parent / f"{ARCH_KEY}.complete"
    if tool_dir.is_dir() and marker.exists():
        print(f"Found cached {tool} at: {tool_dir}")
        return tool_dir

    archive = download(url, sha512)
    staging = tool_dir.parent / f".{ARCH_KEY}-{uuid.uuid4().hex[:8]}"
    try:
        extract(archive, staging)
        root = find_root(staging)
        if tool_dir.exists():
            shutil.rmtree(long_path(tool_dir))
        marker.unlink(missing_ok=True)
        os.replace(long_path(root), long_path(tool_dir))
        marker.write_text("")
    finally:
        archive.unlink(missing_ok=True)
        if staging.exists():
            shutil.rmtree(long_path(staging), ignore_errors=True)
    print(f"Cached {tool} at: {tool_dir}")
    return tool_dir


def setup_ccache(version, sha512):
    ccache_arch = "aarch64" if PLATFORM == "windows" and ARCH == "arm64" else ARCH
    suffix = {
        "linux": f"linux-{ARCH}-musl-static.tar.xz",
        "macos": "darwin.tar.gz",
        "windows": f"windows-{ccache_arch}.zip",
    }[PLATFORM]
    url = f"https://github.com/ccache/ccache/releases/download/v{version}/ccache-{version}-{suffix}"
    ccache_dir = cache_tool("ccache", version, url, sha512, lambda d: single_directory(d, "CCache"))
    print(f"Located extracted CCache root at: {ccache_dir}")
    add_path(ccache_dir)
    run("ccache", "--version")


def setup_cmake(version, sha512):
    name = f"cmake-{version}-{PLATFORM}-{ARCH}"
    url = (
        f"https://github.com/Kitware/CMake/releases/download/v{version}/"
        f"{name}.{'zip' if PLATFORM == 'windows' else 'tar.gz'}"
    )

    def find_root(directory):
        root = directory / name
        return root if root.is_dir() else single_directory(directory, "CMake")

    cmake_dir = cache_tool("cmake", version, url, sha512, find_root)
    print(f"Located extracted CMake root at: {cmake_dir}")
    bin_dir = cmake_dir / "CMake.app" / "Contents" / "bin"
    if PLATFORM != "macos" or not bin_dir.exists():
        bin_dir = cmake_dir / "bin"
    if not bin_dir.exists():
        raise SystemExit(f"CMake 'bin' directory not found: {bin_dir}")
    add_path(bin_dir)
    run("cmake", "--version")


def setup_vcpkg(version, sha512):
    parts = version.split(".")
    cache_version = f"{parts[0]}.{int(parts[1])}.{int(parts[2])}" if len(parts) == 3 else version

    def find_root(directory):
        root = directory / f"vcpkg-{version}"
        if not root.is_dir():
            print(f"::warning::Expected vcpkg folder pattern 'vcpkg-{version}' not found directly in {directory}.")
            dirs = [d for d in directory.iterdir() if d.is_dir()]
            if len(dirs) == 1:
                root = dirs[0]
            elif version.startswith("v") and (directory / f"vcpkg-{version[1:]}").is_dir():
                root = directory / f"vcpkg-{version[1:]}"
            else:
                raise SystemExit(
                    f"Could not reliably find the extracted vcpkg directory inside {directory}. "
                    f"Found directories: {', '.join(d.name for d in dirs)}"
                )
        print(f"Bootstrapping vcpkg in {root}...")
        if PLATFORM == "windows":
            run("cmd", "/c", root / "bootstrap-vcpkg.bat", "-disableMetrics", cwd=root)
        else:
            script = root / "bootstrap-vcpkg.sh"
            script.chmod(script.stat().st_mode | 0o111)
            run(script, "-disableMetrics", cwd=root)
        return root

    url = f"https://github.com/microsoft/vcpkg/archive/refs/tags/{version}.zip"
    vcpkg_dir = cache_tool("vcpkg", cache_version, url, sha512, find_root)
    append_env_file("GITHUB_ENV", f"VCPKG_INSTALLATION_ROOT={vcpkg_dir}")
    print(f"VCPKG_INSTALLATION_ROOT={vcpkg_dir}")


DISABLE_TERRAPIN = os.environ.get("DISABLE_TERRAPIN", "").lower() == "true"
TERRAPIN = use_terrapin()
ccache_version, ccache_sha512 = os.environ.get("CCACHE_VERSION", ""), os.environ.get("CCACHE_SHA512", "")
if ccache_version or ccache_sha512:
    if not (ccache_version and ccache_sha512):
        raise SystemExit("Either both ccache version and hash must be provided, or neither must be provided.")
    print("::group::Setup ccache", flush=True)
    setup_ccache(ccache_version, ccache_sha512)
    print("::endgroup::", flush=True)
print("::group::Setup cmake", flush=True)
setup_cmake(os.environ["CMAKE_VERSION"], os.environ["CMAKE_SHA512"])
print("::endgroup::", flush=True)
print("::group::Setup vcpkg", flush=True)
setup_vcpkg(os.environ["VCPKG_VERSION"], os.environ["VCPKG_SHA512"])
print("::endgroup::", flush=True)
