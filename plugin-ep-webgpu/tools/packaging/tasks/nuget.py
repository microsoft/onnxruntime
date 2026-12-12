# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""NuGet tasks: build-nuget-assembly, package-nuget and test-nuget.

The NuGet package is produced in two steps so that the managed assembly can be signed before it is packed:
build-nuget-assembly stages the native binaries and builds the managed assembly in a staging directory, and
package-nuget packs the staging directory into a .nupkg.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from _common import PackagingError, find_single_file, prepare_output_dir, resolve_nuget_config, run_command
from build_info import (
    BUILD_INFO_FILENAME,
    MIN_ONNXRUNTIME_VERSION_FILE,
    PLUGIN_EP_ROOT,
    read_build_info,
    read_version_file,
    select_platform_binaries,
    write_build_info,
)

_CSHARP_DIR = PLUGIN_EP_ROOT / "csharp"
_PACK_NUGET_SCRIPT = _CSHARP_DIR / "pack_nuget.py"
_TEST_PROJECT_DIR = _CSHARP_DIR / "test" / "WebGpuEpNuGetTest"
_TEST_PROJECT_NAME = "WebGpuEpNuGetTest.csproj"
_PACKAGE_ID = "Microsoft.ML.OnnxRuntime.EP.WebGpu"
_MANAGED_ASSEMBLY_CONFIG = "Release"
_TEST_LOCAL_FEED_KEY = "webgpu_ep_test_local_feed"

# Packaging platform ID -> pack_nuget.py platform name.
_PACK_NUGET_PLATFORM_NAMES = {
    "win-x64": "win_x64",
    "win-arm64": "win_arm64",
    "linux-x64": "linux_x64",
    "linux-arm64": "linux_aarch64",
    "macos-arm64": "macos_arm64",
}


def build_nuget_assembly(
    binaries_dir: Path,
    output_dir: Path,
    platforms: list[str],
    ort_source_dir: Path,
    nuget_config: Path | None = None,
) -> None:
    """Stage the native binaries of each platform and build the managed assembly in the staging directory `output_dir`."""
    info, platform_dirs = select_platform_binaries(binaries_dir, platforms)
    nuget_config = resolve_nuget_config(ort_source_dir, nuget_config)
    prepare_output_dir(output_dir)

    # pack_nuget.py creates its output directory even when it only builds, so point it at a temporary one.
    with tempfile.TemporaryDirectory(prefix="ort_webgpu_nuget_unused_output_") as unused_output_dir:
        command: list[str | Path] = [
            sys.executable,
            _PACK_NUGET_SCRIPT,
            "--build-only",
            "--version",
            info.package_version,
            "--staging-dir",
            output_dir,
            "--output-dir",
            unused_output_dir,
            "--configuration",
            _MANAGED_ASSEMBLY_CONFIG,
            "--use-dawn-agility-sdk",
            "--nuget-config",
            nuget_config,
            "--required-platforms",
            ",".join(_PACK_NUGET_PLATFORM_NAMES[p] for p in platform_dirs),
        ]
        for platform_id, platform_dir in platform_dirs.items():
            flag = "--binary-dir-" + _PACK_NUGET_PLATFORM_NAMES[platform_id].replace("_", "-")
            command += [flag, platform_dir / "bin"]
        run_command(command)

    # pack_nuget.py replaces the staging directory contents, so write the build info afterwards.
    write_build_info(info, output_dir / BUILD_INFO_FILENAME)
    print(f"Built managed assembly in {output_dir}")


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


def _find_or_add(parent: ET.Element, tag: str, index: int | None = None) -> ET.Element:
    element = parent.find(tag)
    if element is None:
        element = ET.Element(tag)
        if index is None:
            parent.append(element)
        else:
            parent.insert(index, element)
    return element


def _write_test_nuget_config(
    output_file: Path, source_nuget_config: Path, local_feed: Path, packages_dir: Path
) -> None:
    """Write a NuGet.config for the test project, based on `source_nuget_config`.

    The written config keeps the settings of `source_nuget_config` (e.g. credentials) and resolves its relative source
    paths, and also:
    - clears inherited sources, so that results don't depend on machine or user NuGet configuration;
    - maps the plugin EP package to `local_feed` only, so that a package with the same version from another source
      can't be restored instead;
    - uses its own global packages folder, so that a package with an unchanged version can't come from the cache.
    """
    try:
        config = ET.parse(source_nuget_config).getroot()
    except ET.ParseError as e:
        raise PackagingError(f"Failed to parse {source_nuget_config}: {e}") from e

    package_sources = _find_or_add(config, "packageSources")
    if package_sources.find("clear") is None:
        package_sources.insert(0, ET.Element("clear"))
    source_keys = []
    for source in package_sources.findall("add"):
        value = source.get("value", "")
        if "://" not in value and not Path(value).is_absolute():
            source.set("value", str((source_nuget_config.parent / value).resolve()))
        source_keys.append(source.get("key"))
    ET.SubElement(package_sources, "add", key=_TEST_LOCAL_FEED_KEY, value=str(local_feed))

    settings = _find_or_add(config, "config")
    for setting in settings.findall("add"):
        if setting.get("key") == "globalPackagesFolder":
            settings.remove(setting)
    ET.SubElement(settings, "add", key="globalPackagesFolder", value=str(packages_dir))

    # With package source mapping, a package is restored only from sources whose patterns match it, and the most
    # specific pattern wins. Without existing mappings, all sources are allowed for every other package.
    mapping = config.find("packageSourceMapping")
    if mapping is None:
        mapping = ET.SubElement(config, "packageSourceMapping")
        for key in source_keys:
            ET.SubElement(ET.SubElement(mapping, "packageSource", key=key), "package", pattern="*")
    for source in mapping.findall("packageSource"):
        for package in source.findall("package"):
            if package.get("pattern", "").lower() == _PACKAGE_ID.lower():
                source.remove(package)
    ET.SubElement(ET.SubElement(mapping, "packageSource", key=_TEST_LOCAL_FEED_KEY), "package", pattern=_PACKAGE_ID)

    ET.indent(config)
    ET.ElementTree(config).write(output_file, encoding="utf-8", xml_declaration=True)


def test_nuget(nuget_dir: Path, ort_source_dir: Path, nuget_config: Path | None = None) -> None:
    """Build and run the NuGet test project against the .nupkg and the minimum supported ONNX Runtime."""
    nupkg = find_single_file(nuget_dir, f"{_PACKAGE_ID}.*.nupkg")
    package_version = _package_version_from_nupkg(nupkg)
    min_ort_version = read_version_file(MIN_ONNXRUNTIME_VERSION_FILE)
    nuget_config = resolve_nuget_config(ort_source_dir, nuget_config)
    print(f"Testing {nupkg.name} with {_PACKAGE_ID} {package_version} and ONNX Runtime {min_ort_version}")

    with tempfile.TemporaryDirectory(prefix="ort_webgpu_test_nuget_") as temp_dir:
        work_dir = Path(temp_dir)
        local_feed = work_dir / "feed"
        local_feed.mkdir()
        shutil.copy2(nupkg, local_feed)
        packages_dir = work_dir / "packages"

        # Build a copy of the test project so that nothing is written to the source tree.
        project_dir = work_dir / _TEST_PROJECT_DIR.name
        shutil.copytree(_TEST_PROJECT_DIR, project_dir, ignore=shutil.ignore_patterns("bin", "obj", "nuget.config"))
        _write_test_nuget_config(project_dir / "nuget.config", nuget_config, local_feed, packages_dir)

        # NUGET_PACKAGES takes precedence over the config's globalPackagesFolder.
        env = dict(os.environ, NUGET_PACKAGES=str(packages_dir))
        project = project_dir / _TEST_PROJECT_NAME
        run_command(
            [
                "dotnet",
                "build",
                project,
                "--configuration",
                "Release",
                f"-p:OrtWebGpuPackageVersion=[{package_version}]",
                f"-p:OrtCoreTestVersion={min_ort_version}",
            ],
            env=env,
        )
        run_command(["dotnet", "run", "--project", project, "--configuration", "Release", "--no-build"], env=env)
