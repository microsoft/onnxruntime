#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Runs a WebGPU plugin EP packaging task.

Packaging pipelines run this script for each packaging step. The task names, their arguments and the layout of their
inputs and outputs form the interface between the pipelines and this repository. Keep changes to that interface
backward compatible.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _common import PackagingError, prepare_output_dir
from build_info import (
    BUILD_INFO_FILENAME,
    CMAKE_BUILD_TYPES,
    DEFAULT_ORT_SOURCE_DIR,
    SUPPORTED_PLATFORMS,
    VERSION_TYPES,
    create_build_info,
    write_build_info,
)
from tasks.binaries import CROSS_COMPILE_PLATFORMS, build_binaries
from tasks.foundry_local import package_foundry_local_zips
from tasks.nuget import build_nuget_assembly, package_nuget, test_nuget
from tasks.wheel import package_wheel, test_wheel


def _path(value: str) -> Path:
    return Path(value).resolve()


def _add_ort_source_dir_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ort-source-dir",
        type=_path,
        default=DEFAULT_ORT_SOURCE_DIR,
        help="ONNX Runtime source directory. (default: %(default)s)",
    )


def _add_nuget_config_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--nuget-config",
        type=_path,
        help="NuGet configuration with the package sources to use. (default: <ort-source-dir>/NuGet.config)",
    )


def _add_input_dir_arg(parser: argparse.ArgumentParser, kind: str, producer: str, help_text: str) -> None:
    parser.add_argument(f"--input-{kind}-dir", required=True, type=_path, help=f"{help_text} Output of {producer}.")


def _add_output_dir_arg(parser: argparse.ArgumentParser, kind: str, help_text: str) -> None:
    parser.add_argument(
        f"--output-{kind}-dir", required=True, type=_path, help=f"{help_text} Must be empty or not exist."
    )


def _add_platforms_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--platforms",
        required=True,
        nargs="+",
        choices=SUPPORTED_PLATFORMS,
        metavar="PLATFORM",
        help=f"IDs of the platforms to include: {', '.join(SUPPORTED_PLATFORMS)}.",
    )


def _add_target_platform_arg(parser: argparse.ArgumentParser, help_text: str) -> None:
    parser.add_argument(
        "--target-platform",
        choices=SUPPORTED_PLATFORMS,
        metavar="PLATFORM",
        help=f"{help_text} (default: the host platform)",
    )


def _add_task(subparsers, name: str, summary: str, description: str) -> argparse.ArgumentParser:
    return subparsers.add_parser(
        name, help=summary, description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            f"Platform IDs: {', '.join(SUPPORTED_PLATFORMS)}.\n"
            "Tasks that build or package for one platform use the host platform by default, so run them on a native\n"
            "host (or, for Linux, in the build container) with a native Python. build-binaries and package-wheel can\n"
            "target some other platforms with --target-platform.\n"
            "\n"
            "Task dependencies:\n"
            "  create-build-info\n"
            "    -> build-binaries (once per platform)\n"
            "         -> package-wheel -> test-wheel\n"
            "         -> build-nuget-assembly -> package-nuget -> test-nuget\n"
            "         -> package-foundry-local-zips\n"
            "\n"
            "Run 'run_task.py <task> --help' for a description of a task."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="task", required=True, metavar="TASK")

    p = _add_task(
        subparsers,
        "create-build-info",
        summary="Compute the package versions once for a packaging run.",
        description=(
            f"Computes the package versions once for a packaging run and writes them to {BUILD_INFO_FILENAME}, so that\n"
            "all packages from the run share them. Also records the source commit and a unique build ID, which the\n"
            "tasks that combine platforms use to check that their inputs come from the same run.\n"
            "\n"
            "The version number comes from plugin-ep-webgpu/VERSION_NUMBER. A dev version is\n"
            "<VERSION_NUMBER>-dev.<UTC commit timestamp>+<commit SHA>. A release version is VERSION_NUMBER and\n"
            "requires the Release config. Run this task in a git checkout."
        ),
    )
    p.add_argument("--version-type", required=True, choices=VERSION_TYPES, help="Type of package version.")
    p.add_argument("--config", default="Release", choices=CMAKE_BUILD_TYPES, help="Build config. (default: Release)")
    _add_output_dir_arg(p, "build-info", f"Directory to write {BUILD_INFO_FILENAME} to.")

    p = _add_task(
        subparsers,
        "build-binaries",
        summary="Build the plugin EP for a platform and collect the native binaries.",
        description=(
            "Builds the plugin EP for the target platform with tools/ci_build/build.py and collects its files in the\n"
            "<target platform> subdirectory of the output binaries directory:\n"
            f"  {BUILD_INFO_FILENAME:<19}the build info, plus the platform\n"
            "  bin/               the native binaries that ship: onnxruntime_providers_webgpu.dll, dxcompiler.dll and\n"
            "                     D3D12/ (the Agility SDK runtime) on Windows, libonnxruntime_providers_webgpu.so on\n"
            "                     Linux, libonnxruntime_providers_webgpu.dylib on macOS\n"
            "  symbols/           the debug symbols: onnxruntime_providers_webgpu.pdb on Windows\n"
            "  version/<version>  an empty file named after the package version\n"
            "Other platforms' subdirectories may already be in the output binaries directory, so one directory can\n"
            "collect the binaries of all platforms.\n"
            "\n"
            "The task builds only the plugin EP target and its dependencies. Arguments after -- are passed to build.py,\n"
            "e.g. options that depend on the CI environment. The task's own options, such as the config and the plugin\n"
            "EP version, take precedence over them. The task runs the build.py phases itself, so build.py phase options\n"
            "such as --update and --build aren't allowed.\n"
            "\n"
            "The target platform defaults to the host platform. Cross-compiling is supported for:\n"
            + "".join(f"  {target} on {host}\n" for host, target in CROSS_COMPILE_PLATFORMS)
            + "A Windows arm64 cross build also builds DXC's tablegen tools for the host in <build-dir>/<config>/host_tools.\n"
            "\n"
            "On Windows, the task first gets the pinned Dawn Agility SDK package through the NuGet sources, so\n"
            "nuget.exe must be on PATH. The task checks that each binary matches the target architecture."
        ),
    )
    _add_input_dir_arg(p, "build-info", "create-build-info", f"Directory containing {BUILD_INFO_FILENAME}.")
    p.add_argument("--build-dir", required=True, type=_path, help="build.py build directory.")
    p.add_argument(
        "--output-binaries-dir",
        required=True,
        type=_path,
        help="Directory to collect the binaries in. Its <target platform> subdirectory must be empty or not exist.",
    )
    _add_target_platform_arg(p, "Platform to build the binaries for.")
    _add_ort_source_dir_arg(p)
    _add_nuget_config_arg(p)
    p.add_argument("build_py_args", nargs="*", metavar="-- BUILD_PY_ARGS", help="Extra build.py arguments.")

    p = _add_task(
        subparsers,
        "package-wheel",
        summary="Package a platform's binaries into a Python wheel.",
        description=(
            "Packages the target platform's binaries from build-binaries into an onnxruntime-ep-webgpu wheel with the\n"
            "target platform's tag. The target platform defaults to the host platform. On a Windows host, the target\n"
            "platform can be another Windows platform."
        ),
    )
    _add_input_dir_arg(p, "binaries", "build-binaries", "Directory containing the binaries of the target platform.")
    _add_output_dir_arg(p, "wheel", "Directory to write the wheel to.")
    _add_target_platform_arg(p, "Platform of the wheel.")

    p = _add_task(
        subparsers,
        "test-wheel",
        summary="Install a Python wheel in a new environment and test it.",
        description=(
            "Installs the wheel in a new virtual environment with the minimum supported ONNX Runtime version\n"
            "(plugin-ep-webgpu/MIN_ONNXRUNTIME_VERSION) and runs plugin-ep-webgpu/python/test/test_webgpu_plugin_ep.py\n"
            "on the host platform.\n"
            "\n"
            "The test script reads environment variables that describe the test machine, such as\n"
            "ORT_WEBGPU_TEST_REQUIRE_EP_DEVICE and ORT_WEBGPU_TEST_REQUIRE_AGILITY_SDK; see the script for details."
        ),
    )
    _add_input_dir_arg(p, "wheel", "package-wheel", "Directory containing the wheel.")

    p = _add_task(
        subparsers,
        "build-nuget-assembly",
        summary="Stage the binaries for the NuGet package and build its managed assembly.",
        description=(
            "Stages the binaries of the given platforms in the NuGet package layout and builds the package's managed\n"
            "assembly in the output staging directory. package-nuget then packs it, so the assembly can be signed in\n"
            "between. The platforms' binaries must come from the same create-build-info output."
        ),
    )
    _add_input_dir_arg(
        p, "binaries", "build-binaries", "Directory containing the binaries of each platform in a subdirectory."
    )
    _add_output_dir_arg(p, "nuget-staging", "Directory to stage the NuGet package in.")
    _add_platforms_arg(p)
    _add_ort_source_dir_arg(p)
    _add_nuget_config_arg(p)

    p = _add_task(
        subparsers,
        "package-nuget",
        summary="Pack a build-nuget-assembly staging directory into a .nupkg.",
        description="Packs a staging directory from build-nuget-assembly into the Microsoft.ML.OnnxRuntime.EP.WebGpu "
        ".nupkg and .snupkg.",
    )
    _add_input_dir_arg(p, "nuget-staging", "build-nuget-assembly", "NuGet package staging directory.")
    _add_output_dir_arg(p, "nuget", "Directory to write the .nupkg to.")
    _add_ort_source_dir_arg(p)
    _add_nuget_config_arg(p)

    p = _add_task(
        subparsers,
        "test-nuget",
        summary="Build and run a test application against a .nupkg.",
        description=(
            "Builds and runs the .NET test application in plugin-ep-webgpu/csharp/test/WebGpuEpNuGetTest against the\n"
            ".nupkg and the minimum supported ONNX Runtime version (plugin-ep-webgpu/MIN_ONNXRUNTIME_VERSION).\n"
            "The package contains every platform's binaries; this tests the host platform's binaries.\n"
            "Requires the .NET SDK.\n"
            "\n"
            "The plugin EP package is restored only from the given .nupkg. Other packages are restored with the\n"
            "settings of the NuGet configuration."
        ),
    )
    _add_input_dir_arg(p, "nuget", "package-nuget", "Directory containing the .nupkg.")
    _add_ort_source_dir_arg(p)
    _add_nuget_config_arg(p)

    p = _add_task(
        subparsers,
        "package-foundry-local-zips",
        summary="Package each platform's binaries for Foundry Local.",
        description=(
            "Creates webgpu_ep_<version>_<platform>.zip for each given platform, containing its native libraries and\n"
            "a version.json, and an empty version/<version> marker file. <version> is the package version with '-'\n"
            "and '+' replaced by '.'. The platforms' binaries must come from the same create-build-info output."
        ),
    )
    _add_input_dir_arg(
        p, "binaries", "build-binaries", "Directory containing the binaries of each platform in a subdirectory."
    )
    _add_output_dir_arg(p, "foundry-local-zips", "Directory to write the zips to.")
    _add_platforms_arg(p)

    return parser.parse_args(argv)


def _run_task(args: argparse.Namespace) -> None:
    if args.task == "create-build-info":
        info = create_build_info(args.version_type, args.config)
        prepare_output_dir(args.output_build_info_dir)
        output_file = args.output_build_info_dir / BUILD_INFO_FILENAME
        write_build_info(info, output_file)
        print(f"Package version: {info.package_version}")
        print(f"Python package version: {info.python_package_version}")
        print(f"Wrote {output_file}")
    elif args.task == "build-binaries":
        build_binaries(
            args.input_build_info_dir,
            args.build_dir,
            args.output_binaries_dir,
            args.ort_source_dir,
            args.build_py_args,
            args.nuget_config,
            args.target_platform,
        )
    elif args.task == "package-wheel":
        package_wheel(args.input_binaries_dir, args.output_wheel_dir, args.target_platform)
    elif args.task == "test-wheel":
        test_wheel(args.input_wheel_dir)
    elif args.task == "build-nuget-assembly":
        build_nuget_assembly(
            args.input_binaries_dir,
            args.output_nuget_staging_dir,
            args.platforms,
            args.ort_source_dir,
            args.nuget_config,
        )
    elif args.task == "package-nuget":
        package_nuget(args.input_nuget_staging_dir, args.output_nuget_dir, args.ort_source_dir, args.nuget_config)
    elif args.task == "test-nuget":
        test_nuget(args.input_nuget_dir, args.ort_source_dir, args.nuget_config)
    elif args.task == "package-foundry-local-zips":
        package_foundry_local_zips(args.input_binaries_dir, args.output_foundry_local_zips_dir, args.platforms)
    else:
        raise AssertionError(f"Unhandled task: {args.task}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        _run_task(args)
    except PackagingError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
