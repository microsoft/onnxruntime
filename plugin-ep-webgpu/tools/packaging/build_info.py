# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Build information shared by the WebGPU plugin EP packaging tasks.

`create-build-info` computes the package versions once per packaging run and writes them to build_info.json, with the
source commit and a unique build ID. Later tasks read that file instead of recomputing the versions, so every package
from one run shares the same version, and packaging tasks can check that their inputs come from the same run.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import platform
import re
import subprocess
import uuid
from pathlib import Path

from _common import PackagingError

PLUGIN_EP_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORT_SOURCE_DIR = PLUGIN_EP_ROOT.parent
MIN_ONNXRUNTIME_VERSION_FILE = PLUGIN_EP_ROOT / "MIN_ONNXRUNTIME_VERSION"

BUILD_INFO_FILENAME = "build_info.json"

SUPPORTED_PLATFORMS = ("win-x64", "win-arm64", "linux-x64", "linux-arm64", "macos-arm64")
VERSION_TYPES = ("dev", "release")
CMAKE_BUILD_TYPES = ("Debug", "Release", "RelWithDebInfo", "MinSizeRel")

_SYSTEM_TO_OS = {"Windows": "win", "Linux": "linux", "Darwin": "macos"}
_OS_TO_SYSTEM = {os_name: system for system, os_name in _SYSTEM_TO_OS.items()}
_MACHINE_TO_ARCH = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}

_SEMVER_PATTERN = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?"
    r"(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$"
)
_PEP440_PATTERN = re.compile(
    r"^([1-9][0-9]*!)?(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*))*((a|b|rc)(0|[1-9][0-9]*))?"
    r"(\.post(0|[1-9][0-9]*))?(\.dev(0|[1-9][0-9]*))?$"
)


def get_host_platform() -> str:
    """Return the packaging platform ID of the host, e.g. "win-x64"."""
    os_name = _SYSTEM_TO_OS.get(platform.system())
    arch = _MACHINE_TO_ARCH.get(platform.machine().lower())
    platform_id = f"{os_name}-{arch}"
    if os_name is None or arch is None or platform_id not in SUPPORTED_PLATFORMS:
        raise PackagingError(
            f"Unsupported host platform: {platform.system()} {platform.machine()}. "
            f"Supported platforms: {', '.join(SUPPORTED_PLATFORMS)}."
        )
    return platform_id


def platform_system(platform_id: str) -> str:
    """Return the `platform.system()` name ("Windows", "Linux" or "Darwin") for a platform ID."""
    return _OS_TO_SYSTEM[platform_id.split("-", 1)[0]]


def read_version_file(path: Path) -> str:
    if not path.is_file():
        raise PackagingError(f"Version file not found: {path}")
    version = path.read_text(encoding="utf-8").strip()
    if not version:
        raise PackagingError(f"Version file is empty: {path}")
    return version


def _git_output(args: list[str], cwd: Path) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()
    except (OSError, subprocess.CalledProcessError) as e:
        raise PackagingError(f"Failed to get git information from {cwd}: {e}") from e


def compute_package_versions(version_type: str, base_version: str, git_dir: Path) -> tuple[str, str]:
    """Return (package_version, python_package_version) for a version type.

    The package version is a SemVer 2.0.0 string used by NuGet, the Foundry Local zips and the native binaries. The
    Python package version is the PEP 440 equivalent.
    """
    if version_type == "release":
        package_version = base_version
        python_package_version = base_version
    elif version_type == "dev":
        commit_sha = _git_output(["rev-parse", "--short=8", "HEAD"], git_dir)
        commit_timestamp = int(_git_output(["show", "-s", "--format=%ct", "HEAD"], git_dir))
        date_time = datetime.datetime.fromtimestamp(commit_timestamp, tz=datetime.timezone.utc).strftime("%Y%m%d%H%M%S")
        # The UTC commit timestamp determines dev-version precedence. Distinct commits made in the same second have
        # equal SemVer precedence and identical Python versions.
        package_version = f"{base_version}-dev.{date_time}+{commit_sha}"
        python_package_version = f"{base_version}.dev{date_time}"
    else:
        raise PackagingError(f"Unknown version type: {version_type}. Supported types: {', '.join(VERSION_TYPES)}.")

    if not _SEMVER_PATTERN.match(package_version):
        raise PackagingError(f"Package version '{package_version}' is not valid SemVer 2.0.0.")
    if not _PEP440_PATTERN.match(python_package_version):
        raise PackagingError(f"Python package version '{python_package_version}' is not valid PEP 440.")
    return package_version, python_package_version


def filename_version(package_version: str) -> str:
    """Return the package version with "-" and "+" replaced by "." for use in file names."""
    return re.sub(r"[-+]", ".", package_version)


@dataclasses.dataclass(frozen=True)
class BuildInfo:
    package_version: str
    python_package_version: str
    version_type: str
    config: str
    # The full commit SHA of the source the packaging run builds.
    source_commit: str
    # Identifies one packaging run, so that artifacts from different runs with the same version can be told apart.
    build_id: str
    # The platform of the binaries, set by build-binaries. None for run-level build info.
    platform: str | None = None

    def with_platform(self, platform_id: str) -> BuildInfo:
        return dataclasses.replace(self, platform=platform_id)

    def without_platform(self) -> BuildInfo:
        return dataclasses.replace(self, platform=None)


def create_build_info(version_type: str, config: str, *, plugin_ep_root: Path = PLUGIN_EP_ROOT) -> BuildInfo:
    if config not in CMAKE_BUILD_TYPES:
        raise PackagingError(f"Unknown config: {config}. Supported configs: {', '.join(CMAKE_BUILD_TYPES)}.")
    if version_type != "dev" and config != "Release":
        raise PackagingError(f"A {version_type} package version requires the Release config, not {config}.")

    base_version = read_version_file(plugin_ep_root / "VERSION_NUMBER")
    package_version, python_package_version = compute_package_versions(version_type, base_version, plugin_ep_root)
    return BuildInfo(
        package_version=package_version,
        python_package_version=python_package_version,
        version_type=version_type,
        config=config,
        source_commit=_git_output(["rev-parse", "HEAD"], plugin_ep_root),
        build_id=str(uuid.uuid4()),
    )


def write_build_info(info: BuildInfo, path: Path) -> None:
    content = dataclasses.asdict(info)
    if info.platform is None:
        del content["platform"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def read_build_info(path: Path) -> BuildInfo:
    if not path.is_file():
        raise PackagingError(f"Build info file not found: {path}")
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise PackagingError(f"Build info file is not valid JSON: {path}: {e}") from e
    if not isinstance(content, dict):
        raise PackagingError(f"Build info file {path} does not contain a JSON object.")

    fields = {}
    for field in dataclasses.fields(BuildInfo):
        value = content.get(field.name)
        if value is None and field.name == "platform":
            continue
        if not isinstance(value, str) or not value:
            raise PackagingError(f"Build info file {path} has a missing or invalid '{field.name}': {value!r}.")
        fields[field.name] = value
    info = BuildInfo(**fields)

    if info.platform is not None and info.platform not in SUPPORTED_PLATFORMS:
        raise PackagingError(f"Build info file {path} has an unsupported platform: {info.platform}.")
    return info


def read_platform_build_info(binaries_dir: Path, platform_id: str) -> BuildInfo:
    """Read the build info of a platform's binaries in `binaries_dir`/`platform_id`, as written by build-binaries."""
    info_file = binaries_dir / platform_id / BUILD_INFO_FILENAME
    if not info_file.is_file():
        raise PackagingError(f"Binaries for {platform_id} not found in {binaries_dir}.")
    info = read_build_info(info_file)
    if info.platform != platform_id:
        raise PackagingError(f"{info_file} is for platform {info.platform}, expected {platform_id}.")
    return info


def select_platform_binaries(binaries_dir: Path, platforms: list[str]) -> tuple[BuildInfo, dict[str, Path]]:
    """Select the binaries of the given platforms and check that they come from the same packaging run.

    Returns the shared run-level build info and platform ID -> platform binaries directory, in `platforms` order without
    duplicates.
    """
    platforms = list(dict.fromkeys(platforms))
    missing = [p for p in platforms if not (binaries_dir / p / BUILD_INFO_FILENAME).is_file()]
    if missing:
        raise PackagingError(f"Binaries for {', '.join(missing)} not found in {binaries_dir}.")

    infos = {p: read_platform_build_info(binaries_dir, p) for p in platforms}
    run_infos = {info.without_platform() for info in infos.values()}
    if len(run_infos) != 1:
        details = "; ".join(
            f"{p}: version {info.package_version}, config {info.config}, commit {info.source_commit}, "
            f"build {info.build_id}"
            for p, info in infos.items()
        )
        raise PackagingError(f"Platform binaries are not from the same packaging run: {details}.")
    return run_infos.pop(), {p: binaries_dir / p for p in platforms}
