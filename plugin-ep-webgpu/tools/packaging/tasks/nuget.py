# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""NuGet tasks: build-nuget-assembly, package-nuget and test-nuget.

The NuGet package is produced in two steps so that the managed assembly can be signed before it is packed:
build-nuget-assembly stages the native binaries and builds the managed assembly in a staging directory, and
package-nuget packs the staging directory into a .nupkg.
"""

from __future__ import annotations

import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from build_info import (
    BUILD_INFO_FILENAME,
    MIN_ONNXRUNTIME_VERSION_FILE,
    PLUGIN_EP_ROOT,
    PackagingError,
    read_build_info,
    read_version_file,
    select_platform_artifacts,
    write_build_info,
)

from tasks._common import find_single_file, prepare_output_dir, resolve_nuget_config, run_command

_CSHARP_DIR = PLUGIN_EP_ROOT / "csharp"
_PACK_NUGET_SCRIPT = _CSHARP_DIR / "pack_nuget.py"
_TEST_PROJECT_DIR = _CSHARP_DIR / "test" / "WebGpuEpNuGetTest"
_TEST_PROJECT_NAME = "WebGpuEpNuGetTest.csproj"
_PACKAGE_ID = "Microsoft.ML.OnnxRuntime.EP.WebGpu"
_MANAGED_ASSEMBLY_CONFIG = "Release"

# Packaging platform ID -> pack_nuget.py platform name.
_PACK_NUGET_PLATFORM_NAMES = {
    "win-x64": "win_x64",
    "win-arm64": "win_arm64",
    "linux-x64": "linux_x64",
    "linux-arm64": "linux_aarch64",
    "macos-arm64": "macos_arm64",
}


def build_nuget_assembly(
    input_dir: Path,
    staging_dir: Path,
    platforms: list[str],
    ort_source_dir: Path,
    nuget_config: Path | None = None,
) -> None:
    """Stage the native binaries of each platform and build the managed assembly in `staging_dir`."""
    info, artifacts = select_platform_artifacts(input_dir, platforms)
    nuget_config = resolve_nuget_config(ort_source_dir, nuget_config)
    prepare_output_dir(staging_dir)

    # pack_nuget.py creates its output directory even when it only builds, so point it at a temporary one.
    with tempfile.TemporaryDirectory(prefix="ort_webgpu_nuget_unused_output_") as unused_output_dir:
        command: list[str | Path] = [
            sys.executable,
            _PACK_NUGET_SCRIPT,
            "--build-only",
            "--version",
            info.package_version,
            "--staging-dir",
            staging_dir,
            "--output-dir",
            unused_output_dir,
            "--configuration",
            _MANAGED_ASSEMBLY_CONFIG,
            "--use-dawn-agility-sdk",
            "--nuget-config",
            nuget_config,
            "--required-platforms",
            ",".join(_PACK_NUGET_PLATFORM_NAMES[p] for p in artifacts),
        ]
        for platform_id, artifact_dir in artifacts.items():
            flag = "--binary-dir-" + _PACK_NUGET_PLATFORM_NAMES[platform_id].replace("_", "-")
            command += [flag, artifact_dir / "bin"]
        run_command(command)

    # pack_nuget.py replaces the staging directory contents, so write the build info afterwards.
    write_build_info(info, staging_dir / BUILD_INFO_FILENAME)
    print(f"Built managed assembly in {staging_dir}")


def package_nuget(staging_dir: Path, output_dir: Path, ort_source_dir: Path, nuget_config: Path | None = None) -> None:
    """Pack a staging directory prepared by build-nuget-assembly into a .nupkg."""
    info = read_build_info(staging_dir / BUILD_INFO_FILENAME)
    nuget_config = resolve_nuget_config(ort_source_dir, nuget_config)
    prepare_output_dir(output_dir)
    run_command(
        [
            sys.executable,
            _PACK_NUGET_SCRIPT,
            "--pack-only",
            "--version",
            info.package_version,
            "--staging-dir",
            staging_dir,
            "--output-dir",
            output_dir,
            "--configuration",
            _MANAGED_ASSEMBLY_CONFIG,
            "--nuget-config",
            nuget_config,
        ]
    )
    nupkg = find_single_file(output_dir, f"{_PACKAGE_ID}.*.nupkg")
    print(f"Packaged NuGet package: {nupkg}")


def _package_version_from_nupkg(nupkg: Path) -> str:
    # The version starts with a digit, which separates it from the package ID.
    match = re.fullmatch(re.escape(_PACKAGE_ID) + r"\.(\d.*)", nupkg.stem)
    if match is None:
        raise PackagingError(f"Could not get the package version from {nupkg.name}.")
    return match.group(1)


def _write_test_nuget_config(
    output_file: Path, source_nuget_config: Path, local_feed: Path, packages_dir: Path
) -> None:
    """Write a NuGet.config with the sources from `source_nuget_config` plus `local_feed`.

    It clears inherited sources so that results don't depend on machine or user NuGet configuration, and uses its own
    global packages folder so that a rebuilt package with an unchanged version can't be served from the cache.
    """
    sources = ET.parse(source_nuget_config).getroot().find("packageSources")
    if sources is None:
        raise PackagingError(f"No packageSources in {source_nuget_config}")

    config = ET.Element("configuration")
    ET.SubElement(ET.SubElement(config, "config"), "add", key="globalPackagesFolder", value=str(packages_dir))
    package_sources = ET.SubElement(config, "packageSources")
    ET.SubElement(package_sources, "clear")
    ET.SubElement(package_sources, "add", key="local", value=str(local_feed))
    for source in sources.findall("add"):
        package_sources.append(source)
    ET.indent(config)
    ET.ElementTree(config).write(output_file, encoding="utf-8", xml_declaration=True)


def test_nuget(input_dir: Path, ort_source_dir: Path, nuget_config: Path | None = None) -> None:
    """Build and run the NuGet test project against the .nupkg and the minimum supported ONNX Runtime."""
    nupkg = find_single_file(input_dir, f"{_PACKAGE_ID}.*.nupkg")
    package_version = _package_version_from_nupkg(nupkg)
    min_ort_version = read_version_file(MIN_ONNXRUNTIME_VERSION_FILE)
    nuget_config = resolve_nuget_config(ort_source_dir, nuget_config)
    print(f"Testing {nupkg.name} with {_PACKAGE_ID} {package_version} and ONNX Runtime {min_ort_version}")

    with tempfile.TemporaryDirectory(prefix="ort_webgpu_test_nuget_") as temp_dir:
        work_dir = Path(temp_dir)
        local_feed = work_dir / "feed"
        local_feed.mkdir()
        shutil.copy2(nupkg, local_feed)

        # Build a copy of the test project so that nothing is written to the source tree.
        project_dir = work_dir / _TEST_PROJECT_DIR.name
        shutil.copytree(_TEST_PROJECT_DIR, project_dir, ignore=shutil.ignore_patterns("bin", "obj", "nuget.config"))
        _write_test_nuget_config(project_dir / "nuget.config", nuget_config, local_feed, work_dir / "packages")

        project = project_dir / _TEST_PROJECT_NAME
        run_command(
            [
                "dotnet",
                "build",
                project,
                "--configuration",
                "Release",
                f"-p:OrtWebGpuPackageVersion={package_version}",
                f"-p:OrtCoreTestVersion={min_ort_version}",
            ]
        )
        run_command(["dotnet", "run", "--project", project, "--configuration", "Release", "--no-build"])
