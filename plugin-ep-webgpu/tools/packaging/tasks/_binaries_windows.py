# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Windows-specific parts of the build-binaries task."""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from _common import PackagingError, run_command

CMAKE_GENERATOR = "Visual Studio 17 2022"

# The DXC source directory in the Dawn source directory.
_DXC_SOURCE_SUBDIR = Path("third_party/directx-shader-compiler/src")
# CMake cache variable -> DXC tablegen tool that the build runs.
_DXC_TABLEGEN_TOOLS = {"LLVM_TABLEGEN": "llvm-tblgen", "CLANG_TABLEGEN": "clang-tblgen"}


def mirror_dawn_agility_sdk(ort_source_dir: Path, mirror_dir: Path, nuget_config: Path) -> Path:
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


def _host_tablegen_paths(host_tools_dir: Path) -> dict[str, Path]:
    """Return CMake cache variable -> path of the host DXC tablegen tools built in `host_tools_dir`."""
    # The Visual Studio generator adds a per-config subdirectory.
    return {name: host_tools_dir / "Release" / "bin" / f"{tool}.exe" for name, tool in _DXC_TABLEGEN_TOOLS.items()}


def _read_cmake_cache(cache_file: Path, names: Sequence[str]) -> dict[str, str]:
    """Return the values of the given variables in a CMakeCache.txt."""
    if not cache_file.is_file():
        raise PackagingError(f"CMake cache not found: {cache_file}")
    values = {}
    for line in cache_file.read_text(encoding="utf-8", errors="replace").splitlines():
        name, sep, value = line.partition("=")
        if sep and not line.startswith(("#", "//")):
            values[name.partition(":")[0]] = value
    missing = [name for name in names if not values.get(name)]
    if missing:
        raise PackagingError(f"{cache_file} doesn't set {', '.join(missing)}.")
    return {name: values[name] for name in names}


def _host_tablegen_commands(cmake: str, dxc_source_dir: Path, host_tools_dir: Path) -> list[list[str]]:
    """Return the commands that build the DXC tablegen tools for an x64 Windows host from `dxc_source_dir`.

    DXC runs these tools during its build, so a cross-compiled build needs host builds of them. DXC's own support for
    that doesn't apply here: CMake doesn't consider a Visual Studio -A ARM64 build to be cross-compiling, and DXC's
    native sub-build would configure the top-level ONNX Runtime project instead of DXC.
    """
    return [
        [
            cmake,
            "-S",
            str(dxc_source_dir),
            "-B",
            str(host_tools_dir),
            "-G",
            CMAKE_GENERATOR,
            "-A",
            "x64",
            "-C",
            str(dxc_source_dir / "cmake" / "caches" / "PredefinedParams.cmake"),
            "-DLLVM_TARGETS_TO_BUILD=None",
            "-DLLVM_INCLUDE_TESTS=OFF",
            "-DCLANG_INCLUDE_TESTS=OFF",
            "-DHLSL_INCLUDE_TESTS=OFF",
            "-DSPIRV_BUILD_TESTS=OFF",
            "-DENABLE_SPIRV_CODEGEN=OFF",
            "-DHLSL_BUILD_DXILCONV=OFF",
            "-DHLSL_OPTIONAL_PROJS_IN_DEFAULT=OFF",
            # Don't use clang-format to check the generated files.
            "-DCLANG_FORMAT_EXE=",
        ],
        [
            cmake,
            "--build",
            str(host_tools_dir),
            "--config",
            "Release",
            "--parallel",
            "--target",
            *_DXC_TABLEGEN_TOOLS.values(),
        ],
    ]


def _build_host_tablegen(config_build_dir: Path, host_tools_dir: Path) -> None:
    """Build the host DXC tablegen tools from the DXC source of the configured build in `config_build_dir`.

    The configured build's CMake cache gives the CMake executable that build.py used and the Dawn source directory.
    """
    cache = _read_cmake_cache(config_build_dir / "CMakeCache.txt", ("CMAKE_COMMAND", "Dawn_SOURCE_DIR"))
    dxc_source_dir = Path(cache["Dawn_SOURCE_DIR"]) / _DXC_SOURCE_SUBDIR
    if not dxc_source_dir.is_dir():
        raise PackagingError(f"DXC source directory not found: {dxc_source_dir}")
    for command in _host_tablegen_commands(cache["CMAKE_COMMAND"], dxc_source_dir, host_tools_dir):
        run_command(command)
    missing = [str(path) for path in _host_tablegen_paths(host_tools_dir).values() if not path.is_file()]
    if missing:
        raise PackagingError(f"Host DXC tablegen tools not found after building them: {', '.join(missing)}")


def cross_compile_arm64(
    build_dir: Path,
    config: str,
    extra_build_py_args: Sequence[str],
    run_build_py: Callable[[Sequence[str], Sequence[str]], None],
) -> None:
    """Build the win-arm64 binaries on an x64 host with build.py and host builds of DXC's tablegen tools.

    `run_build_py(extra_build_py_args, actions)` runs the build-binaries build.py command with the given extra
    arguments and build.py actions.
    """
    config_build_dir = build_dir / config
    host_tools_dir = config_build_dir / "host_tools"
    tablegen_defines = [f"{name}={path.as_posix()}" for name, path in _host_tablegen_paths(host_tools_dir).items()]
    cross_build_py_args = [*extra_build_py_args, "--arm64", "--cmake_extra_defines", *tablegen_defines]

    # The host tools are built from the DXC source that the configure step fetches with Dawn.
    run_build_py(cross_build_py_args, ("--update",))
    _build_host_tablegen(config_build_dir, host_tools_dir)
    run_build_py(cross_build_py_args, ("--build",))
