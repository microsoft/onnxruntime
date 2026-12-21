# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Native binaries task: build-binaries."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import struct
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from _common import PackagingError, prepare_output_dir, resolve_nuget_config, run_command
from build_info import (
    BUILD_INFO_FILENAME,
    PLUGIN_EP_ROOT,
    get_host_platform,
    platform_system,
    read_build_info,
    write_build_info,
)

sys.path.insert(0, str(PLUGIN_EP_ROOT))
from _packaging_utils import get_plugin_binaries

_MACOSX_DEPLOYMENT_TARGET = "14.0"
_NATIVE_LIBRARY_SUFFIXES = (".dll", ".so", ".dylib")
_AGILITY_SDK_DIR = "D3D12"
_WINDOWS_PLUGIN_PDB = Path("onnxruntime_providers_webgpu.pdb")


def _mirror_dawn_agility_sdk(ort_source_dir: Path, mirror_dir: Path, nuget_config: Path) -> Path:
    """Acquire the Agility SDK package pinned as dawn_agility_sdk in cmake/deps.txt and put it in a CMake deps mirror.

    The package is acquired with nuget.exe and the sources in `nuget_config`, so the build does not need to download it
    from nuget.org. Returns the path of the mirrored archive.
    """
    entries = [
        line
        for line in (ort_source_dir / "cmake" / "deps.txt").read_text(encoding="utf-8-sig").splitlines()
        if line.startswith("dawn_agility_sdk;")
    ]
    if len(entries) != 1:
        raise PackagingError("Expected exactly one dawn_agility_sdk entry in cmake/deps.txt.")

    fields = entries[0].split(";")
    if len(fields) != 3 or not re.fullmatch(r"[0-9a-fA-F]{40}", fields[2]):
        raise PackagingError("The dawn_agility_sdk entry must contain a URL and SHA1 hash.")
    _, url, expected_hash = fields
    package = re.fullmatch(
        r"https://www\.nuget\.org/api/v2/package/([A-Za-z0-9][A-Za-z0-9_.-]*)/([0-9][A-Za-z0-9.+-]*)",
        url,
    )
    if package is None:
        raise PackagingError("Expected a NuGet v2 package URL for dawn_agility_sdk.")
    package_id, version = package.groups()

    nuget = shutil.which("nuget.exe")
    if nuget is None:
        raise PackagingError("nuget.exe must be on PATH.")

    with tempfile.TemporaryDirectory(prefix="ort-dawn-agility-sdk-") as package_dir:
        print(f"Acquiring {package_id} {version} using {nuget_config}", flush=True)
        run_command(
            [
                nuget,
                "install",
                package_id,
                "-Version",
                version,
                "-ConfigFile",
                str(nuget_config),
                "-OutputDirectory",
                package_dir,
                "-PackageSaveMode",
                "nupkg",
                "-ExcludeVersion",
                "-DependencyVersion",
                "Ignore",
                "-NonInteractive",
            ]
        )
        archives = [path for path in (Path(package_dir) / package_id).glob("*.nupkg") if path.is_file()]
        if len(archives) != 1:
            raise PackagingError(f"Expected exactly one retained .nupkg archive for {package_id} {version}.")
        archive = archives[0]
        with archive.open("rb") as package_file:
            actual_hash = hashlib.file_digest(package_file, "sha1").hexdigest()
        if actual_hash != expected_hash.lower():
            raise PackagingError(f"Agility SDK SHA1 mismatch. Expected {expected_hash}, got {actual_hash}.")

        # Match the HTTPS URL-to-local-path mapping in cmake/external/onnxruntime_external_deps.cmake.
        mirror_path = mirror_dir.joinpath(*url.removeprefix("https://").split("/"))

        # CMake 3.31 rejects extensionless local archives before its content-aware extractor runs.
        # TODO Remove this .zip suffix addition and its handling in cmake/external/onnxruntime_external_deps.cmake once
        # the minimum supported CMake accepts extensionless local archives, as CMake 4.4.2 does.
        mirror_path = mirror_path.with_name(mirror_path.name + ".zip")

        mirror_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive, mirror_path)
        print(f"Staged Dawn Agility SDK at {mirror_path} (SHA1 {actual_hash})")
        return mirror_path


def _build_py_command(
    platform_id: str,
    config: str,
    package_version: str,
    build_dir: Path,
    ort_source_dir: Path,
    cmake_deps_mirror_dir: Path,
    extra_build_py_args: Sequence[str] = (),
) -> list[str]:
    """Return the build.py command that builds the plugin EP binaries for a platform.

    The task's own options follow `extra_build_py_args`, so they take precedence: build.py uses the last value of a
    repeated option, and CMake uses the last definition of a repeated --cmake_extra_defines variable.
    """
    command = [
        sys.executable,
        str(ort_source_dir / "tools" / "ci_build" / "build.py"),
        *extra_build_py_args,
        "--build_dir",
        str(build_dir),
        "--config",
        config,
        "--update",
        "--build",
        "--parallel",
        "--skip_submodule_sync",
        "--use_vcpkg",
        "--use_binskim_compliant_compile_flags",
        "--use_webgpu",
        "shared_lib",
        "--wgsl_template",
        "static",
        "--disable_rtti",
        "--enable_lto",
        "--enable_onnx_tests",
        # Build only the plugin EP and its dependencies, not the other default targets.
        "--target",
        "onnxruntime_providers_webgpu",
    ]
    cmake_defines = [
        "onnxruntime_BUILD_UNIT_TESTS=OFF",
        f"onnxruntime_PLUGIN_EP_VERSION={package_version}",
    ]

    system = platform_system(platform_id)
    if system == "Windows":
        command += [
            "--cmake_generator",
            "Visual Studio 17 2022",
            "--use_dawn_agility_sdk",
            "--cmake_deps_mirror_dir",
            str(cmake_deps_mirror_dir),
        ]
        cmake_defines += ["onnxruntime_ENABLE_DAWN_BACKEND_D3D12=1", "onnxruntime_ENABLE_DAWN_BACKEND_VULKAN=1"]
    elif system == "Darwin":
        cmake_defines.append("CMAKE_OSX_ARCHITECTURES=arm64")

    command += ["--cmake_extra_defines", *cmake_defines]
    return command


def _build_py_env(platform_id: str, base_env: Mapping[str, str]) -> dict[str, str]:
    """Return the environment for the build.py command."""
    env = dict(base_env)
    if platform_system(platform_id) == "Darwin":
        # CMake and build.py (for vcpkg) read the minimum macOS version from this variable.
        env["MACOSX_DEPLOYMENT_TARGET"] = _MACOSX_DEPLOYMENT_TARGET
    return env


def _build_output_dir(platform_id: str, build_dir: Path, config: str) -> Path:
    # The Visual Studio generator adds a per-config subdirectory.
    if platform_system(platform_id) == "Windows":
        return build_dir / config / config
    return build_dir / config


def _get_binary_arch(path: Path) -> str | None:
    """Return the architecture ("x64" or "arm64") of a PE, ELF or thin Mach-O binary, or None if not recognized."""
    with path.open("rb") as f:
        header = f.read(64)
        if header[:2] == b"MZ" and len(header) >= 64:
            (pe_offset,) = struct.unpack_from("<I", header, 0x3C)
            f.seek(pe_offset)
            pe_header = f.read(6)
            if len(pe_header) < 6 or pe_header[:4] != b"PE\0\0":
                return None
            (machine,) = struct.unpack_from("<H", pe_header, 4)
            return {0x8664: "x64", 0xAA64: "arm64"}.get(machine)

    if header[:4] == b"\x7fELF" and len(header) >= 20:
        (machine,) = struct.unpack_from("<H" if header[5] == 1 else ">H", header, 18)
        return {62: "x64", 183: "arm64"}.get(machine)

    if header[:4] == b"\xcf\xfa\xed\xfe" and len(header) >= 8:
        (cpu_type,) = struct.unpack_from("<I", header, 4)
        return {0x01000007: "x64", 0x0100000C: "arm64"}.get(cpu_type)

    return None


def _stage_binaries(platform_id: str, source_dir: Path, bin_dir: Path, symbols_dir: Path) -> None:
    """Copy the files that ship from the build output to `bin_dir`, and the symbols to `symbols_dir`.

    Also checks the architecture of the binaries.
    """
    system = platform_system(platform_id)
    required = list(get_plugin_binaries(system, include_agility_sdk_files=system == "Windows"))
    symbols = [_WINDOWS_PLUGIN_PDB] if system == "Windows" else []

    missing = [str(path) for path in [*required, *symbols] if not (source_dir / path).is_file()]
    if missing:
        raise PackagingError(f"Expected build outputs not found in {source_dir}: {', '.join(missing)}")

    for directory, relative_paths in ((bin_dir, required), (symbols_dir, symbols)):
        for relative_path in relative_paths:
            destination = directory / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_dir / relative_path, destination)
    if system == "Windows":
        # Keep any other Agility SDK runtime files that the build placed next to the required DLLs.
        shutil.copytree(source_dir / _AGILITY_SDK_DIR, bin_dir / _AGILITY_SDK_DIR, dirs_exist_ok=True)

    expected_arch = platform_id.split("-", 1)[1]
    for path in sorted(bin_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _NATIVE_LIBRARY_SUFFIXES:
            continue
        arch = _get_binary_arch(path)
        if arch != expected_arch:
            raise PackagingError(f"{path} has architecture {arch}, expected {expected_arch} for {platform_id}.")
        print(f"Staged {path.relative_to(bin_dir).as_posix()} ({arch})")


def build_binaries(
    build_info_dir: Path,
    build_dir: Path,
    binaries_dir: Path,
    ort_source_dir: Path,
    extra_build_py_args: Sequence[str],
    nuget_config: Path | None = None,
) -> None:
    """Build the plugin EP for the host platform and collect the binaries that ship in `binaries_dir`/<platform>.

    The platform directory gets bin/ with the binaries, symbols/ with the Windows PDB, build_info.json with the
    platform added, and a version/<version> marker file.
    """
    platform_id = get_host_platform()
    info = read_build_info(build_info_dir / BUILD_INFO_FILENAME).with_platform(platform_id)
    output_dir = binaries_dir / platform_id
    prepare_output_dir(output_dir)
    build_dir = build_dir.resolve()
    ort_source_dir = ort_source_dir.resolve()

    cmake_deps_mirror_dir = build_dir / "cmake-deps-mirror"
    if platform_system(platform_id) == "Windows":
        _mirror_dawn_agility_sdk(
            ort_source_dir, cmake_deps_mirror_dir, resolve_nuget_config(ort_source_dir, nuget_config)
        )

    command = _build_py_command(
        platform_id,
        info.config,
        info.package_version,
        build_dir,
        ort_source_dir,
        cmake_deps_mirror_dir,
        extra_build_py_args,
    )
    run_command(command, env=_build_py_env(platform_id, os.environ))

    _stage_binaries(
        platform_id,
        _build_output_dir(platform_id, build_dir, info.config),
        output_dir / "bin",
        output_dir / "symbols",
    )
    write_build_info(info, output_dir / BUILD_INFO_FILENAME)
    version_marker_dir = output_dir / "version"
    version_marker_dir.mkdir()
    (version_marker_dir / info.package_version).touch()
    print(f"Built {platform_id} binaries for version {info.package_version} in {output_dir}")
