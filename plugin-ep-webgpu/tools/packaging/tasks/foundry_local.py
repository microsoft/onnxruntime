# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Foundry Local task: package-foundry-local-zips."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

from _common import PackagingError, prepare_output_dir
from build_info import PLUGIN_EP_ROOT, filename_version, platform_system, select_platform_binaries

sys.path.insert(0, str(PLUGIN_EP_ROOT))
from _packaging_utils import get_plugin_binaries

_NATIVE_LIBRARY_SUFFIXES = (".dll", ".so", ".dylib")
# Windows packages bundle the D3D12 Agility SDK runtime in this subdirectory.
_AGILITY_SDK_DIR = "D3D12"


def _zip_entries(platform_id: str, bin_dir: Path) -> list[tuple[Path, str]]:
    """Return (source file, archive name) pairs for a platform's zip."""
    if not bin_dir.is_dir():
        raise PackagingError(f"Binary directory not found for {platform_id}: {bin_dir}")

    is_windows = platform_system(platform_id) == "Windows"
    required = get_plugin_binaries(platform_system(platform_id), include_agility_sdk_files=is_windows)
    missing = [path.as_posix() for path in required if not (bin_dir / path).is_file()]
    if missing:
        raise PackagingError(f"Missing binaries for {platform_id} in {bin_dir}: {', '.join(missing)}")

    entries = [
        (path, path.name)
        for path in sorted(bin_dir.iterdir())
        if path.is_file() and path.suffix.lower() in _NATIVE_LIBRARY_SUFFIXES
    ]
    if is_windows:
        entries += [
            (path, path.relative_to(bin_dir).as_posix())
            for path in sorted((bin_dir / _AGILITY_SDK_DIR).rglob("*"))
            if path.is_file()
        ]
    return entries


def package_foundry_local_zips(binaries_dir: Path, output_dir: Path, platforms: list[str]) -> None:
    """Create a zip of each platform's native binaries for Foundry Local.

    Each zip is named webgpu_ep_<version>_<platform>.zip and contains the native libraries and a version.json. The
    output directory also gets a version/<version> marker file so that consumers can find the version without
    parsing zip file names. <version> is the package version with "-" and "+" replaced by ".".
    """
    info, platform_dirs = select_platform_binaries(binaries_dir, platforms)
    version_in_filename = filename_version(info.package_version)
    version_json = json.dumps({"version": info.package_version}, indent=2) + "\n"

    entries_by_platform = {p: _zip_entries(p, d / "bin") for p, d in platform_dirs.items()}

    prepare_output_dir(output_dir)
    for platform_id, entries in entries_by_platform.items():
        zip_path = output_dir / f"webgpu_ep_{version_in_filename}_{platform_id}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for source, archive_name in entries:
                archive.write(source, archive_name)
            archive.writestr("version.json", version_json)
        print(f"Created {zip_path} ({zip_path.stat().st_size} bytes)")

    version_marker_dir = output_dir / "version"
    version_marker_dir.mkdir()
    (version_marker_dir / version_in_filename).touch()
    print(f"Created version marker: {version_marker_dir / version_in_filename}")
