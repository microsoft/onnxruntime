#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Packaging tasks for the WebGPU plugin EP.

Packaging pipelines call this script for each packaging step. The task names, their arguments and the layout of their
inputs and outputs form the interface between the pipelines and this repository; see README.md. Keep changes to that
interface backward compatible, and increment INTERFACE_VERSION when adding to it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from build_info import (
    BUILD_INFO_FILENAME,
    CMAKE_BUILD_TYPES,
    DEFAULT_ORT_SOURCE_DIR,
    VERSION_TYPES,
    PackagingError,
    create_build_info,
    parse_platforms,
    write_build_info,
)
from tasks.binaries import build_binaries
from tasks.foundry_local import package_foundry_local_zips
from tasks.nuget import build_nuget_assembly, package_nuget, test_nuget
from tasks.wheel import package_wheel, test_wheel

INTERFACE_VERSION = 1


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


def _add_platforms_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--platforms",
        required=True,
        help="Comma-separated IDs of the platforms to include, e.g. win-x64,linux-x64.",
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="task", required=True, metavar="TASK")

    subparsers.add_parser("interface-version", help="Print the interface version of this script.")

    p = subparsers.add_parser("create-build-info", help="Compute the package versions once for a packaging run.")
    p.add_argument("--version-type", required=True, choices=VERSION_TYPES, help="Type of package version.")
    p.add_argument("--config", default="Release", choices=CMAKE_BUILD_TYPES, help="Build config. (default: Release)")
    p.add_argument("--output-dir", required=True, type=_path, help=f"Directory to write {BUILD_INFO_FILENAME} to.")

    p = subparsers.add_parser(
        "build-binaries",
        help="Build the plugin EP for the host platform and collect the native binaries.",
        description="Arguments after -- are passed to build.py, e.g. CI environment options.",
    )
    p.add_argument(
        "--build-info", required=True, type=_path, help=f"{BUILD_INFO_FILENAME} written by create-build-info."
    )
    p.add_argument("--build-dir", required=True, type=_path, help="build.py build directory.")
    p.add_argument("--output-dir", required=True, type=_path, help="Directory to collect the binaries in.")
    _add_ort_source_dir_arg(p)
    _add_nuget_config_arg(p)
    p.add_argument("build_py_args", nargs="*", metavar="-- BUILD_PY_ARGS", help="Extra build.py arguments.")

    p = subparsers.add_parser("package-wheel", help="Package the host platform binaries into a Python wheel.")
    p.add_argument("--input-dir", required=True, type=_path, help="build-binaries output directory.")
    p.add_argument("--output-dir", required=True, type=_path, help="Directory to write the wheel to.")

    p = subparsers.add_parser("test-wheel", help="Install a Python wheel in a new environment and test it.")
    p.add_argument("--input-dir", required=True, type=_path, help="Directory containing the wheel.")

    p = subparsers.add_parser(
        "build-nuget-assembly",
        help="Stage the binaries for the NuGet package and build its managed assembly.",
    )
    p.add_argument(
        "--input-dir",
        required=True,
        type=_path,
        help="Directory containing build-binaries output directories, one per platform.",
    )
    p.add_argument("--staging-dir", required=True, type=_path, help="Directory to stage the NuGet package in.")
    _add_platforms_arg(p)
    _add_ort_source_dir_arg(p)
    _add_nuget_config_arg(p)

    p = subparsers.add_parser("package-nuget", help="Pack a build-nuget-assembly staging directory into a .nupkg.")
    p.add_argument("--staging-dir", required=True, type=_path, help="build-nuget-assembly staging directory.")
    p.add_argument("--output-dir", required=True, type=_path, help="Directory to write the .nupkg to.")
    _add_ort_source_dir_arg(p)
    _add_nuget_config_arg(p)

    p = subparsers.add_parser("test-nuget", help="Build and run a test application against a .nupkg.")
    p.add_argument("--input-dir", required=True, type=_path, help="Directory containing the .nupkg.")
    _add_ort_source_dir_arg(p)
    _add_nuget_config_arg(p)

    p = subparsers.add_parser("package-foundry-local-zips", help="Package each platform's binaries for Foundry Local.")
    p.add_argument(
        "--input-dir",
        required=True,
        type=_path,
        help="Directory containing build-binaries output directories, one per platform.",
    )
    p.add_argument("--output-dir", required=True, type=_path, help="Directory to write the zips to.")
    _add_platforms_arg(p)

    return parser.parse_args(argv)


def _run_task(args: argparse.Namespace) -> None:
    if args.task == "interface-version":
        print(INTERFACE_VERSION)
    elif args.task == "create-build-info":
        info = create_build_info(args.version_type, args.config)
        output_file = args.output_dir / BUILD_INFO_FILENAME
        write_build_info(info, output_file)
        print(f"Package version: {info.package_version}")
        print(f"Python package version: {info.python_package_version}")
        print(f"Wrote {output_file}")
    elif args.task == "build-binaries":
        build_binaries(
            args.build_info,
            args.build_dir,
            args.output_dir,
            args.ort_source_dir,
            args.build_py_args,
            args.nuget_config,
        )
    elif args.task == "package-wheel":
        package_wheel(args.input_dir, args.output_dir)
    elif args.task == "test-wheel":
        test_wheel(args.input_dir)
    elif args.task == "build-nuget-assembly":
        build_nuget_assembly(
            args.input_dir,
            args.staging_dir,
            parse_platforms(args.platforms),
            args.ort_source_dir,
            args.nuget_config,
        )
    elif args.task == "package-nuget":
        package_nuget(args.staging_dir, args.output_dir, args.ort_source_dir, args.nuget_config)
    elif args.task == "test-nuget":
        test_nuget(args.input_dir, args.ort_source_dir, args.nuget_config)
    elif args.task == "package-foundry-local-zips":
        package_foundry_local_zips(args.input_dir, args.output_dir, parse_platforms(args.platforms))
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
