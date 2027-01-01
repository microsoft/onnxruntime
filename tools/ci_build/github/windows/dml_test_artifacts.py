#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Stage and relocate the runtime-only artifacts for the Windows DirectML CI tests."""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

DEFAULT_CONFIG = "RelWithDebInfo"
REPO_ROOT = Path(__file__).resolve().parents[4]
MANIFEST = "dml-test-paths.json"
NATIVE_ARTIFACTS = (
    "onnxruntime_test_all.exe",
    "onnxruntime_provider_test.exe",
    "onnxruntime.dll",
    "DirectML.dll",
    "testdata",
)
PYTHON_ARTIFACTS = (
    "onnxruntime_test_python.py",
    "onnxruntime_test_python_iobinding.py",
    "onnxruntime_test_python_dmlgraph.py",
    "onnxruntime/capi/onnxruntime_pybind11_state.pyd",
    "onnxruntime/capi/DirectML.dll",
)

sys.path.insert(0, str(REPO_ROOT / "tools" / "python"))
from update_ctest_path import replace_ctest_paths  # noqa: E402


def require_runtime(build_dir: Path, config: str, python: bool):
    for name in NATIVE_ARTIFACTS + (PYTHON_ARTIFACTS if python else ()):
        if not (build_dir / config / name).exists():
            raise FileNotFoundError(f"Required DirectML test artifact is missing: {build_dir / config / name}")
    if not (build_dir / "CTestTestfile.cmake").is_file():
        raise FileNotFoundError(f"Missing CTest registration: {build_dir}")
    if python and len(list((build_dir / config / "dist").glob("*.whl"))) != 1:
        raise ValueError("Expected exactly one DirectML wheel in the test artifact")


def stage(build_dir: Path, output: Path, config: str, python: bool):
    require_runtime(build_dir, config, python)
    # Keep fixtures and Python packages intact; leave intermediates and debug symbols on the CPU runner.
    shutil.copytree(
        build_dir / config,
        output / config,
        ignore=shutil.ignore_patterns("*.obj", "*.pch", "*.lib", "*.exp", "*.pdb", "*.tlog", "*.dir"),
    )
    for ctest_file in build_dir.rglob("CTestTestfile.cmake"):
        destination = output / ctest_file.relative_to(build_dir)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ctest_file, destination)

    # CTest can reference ONNX fixtures outside the runtime output directory.
    cache = (build_dir / "CMakeCache.txt").read_text(encoding="utf-8")
    cmake_command = re.search(r"^CMAKE_COMMAND:[^=]+=(.+)$", cache, re.MULTILINE)
    if not cmake_command:
        raise ValueError(f"CMAKE_COMMAND is missing from {build_dir / 'CMakeCache.txt'}")
    onnx_source = re.search(r"^onnx_SOURCE_DIR:[^=]+=(.+)$", cache, re.MULTILINE)
    if onnx_source:
        data = Path(onnx_source[1].strip()) / "onnx" / "backend" / "test" / "data"
        if data.is_dir():
            shutil.copytree(data, output / data.relative_to(build_dir))
        else:
            print(f"ONNX backend fixtures are not present in the original build: {data}")

    (output / MANIFEST).write_text(
        json.dumps(
            {
                "build": build_dir.as_posix(),
                "repo": REPO_ROOT.as_posix(),
                "python": Path(sys.executable).as_posix(),
                "cmake": Path(cmake_command[1].strip()).as_posix(),
            }
        ),
        encoding="utf-8",
    )


def prepare(build_dir: Path, config: str, python: bool):
    require_runtime(build_dir, config, python)
    paths = json.loads((build_dir / MANIFEST).read_text(encoding="utf-8"))
    cmake_command = shutil.which("cmake")
    if cmake_command is None:
        raise FileNotFoundError("CMake must be on PATH to run the relocated DirectML tests")
    replacements = {
        paths["build"]: build_dir.as_posix(),
        paths["repo"]: REPO_ROOT.as_posix(),
        paths["python"]: Path(sys.executable).as_posix(),
        paths["cmake"]: Path(cmake_command).as_posix(),
    }
    # Nested CTest registrations and tool commands also contain producer-machine paths.
    for ctest_file in build_dir.rglob("CTestTestfile.cmake"):
        text = ctest_file.read_text(encoding="utf-8")
        ctest_file.write_text(replace_ctest_paths(text, replacements), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stage", "prepare"))
    parser.add_argument("--build-dir", type=Path, required=True, help="The CMake build directory for --config.")
    parser.add_argument("--output", type=Path, help="Fresh artifact staging directory (stage only).")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="The build configuration.")
    parser.add_argument(
        "--without-python",
        dest="python",
        action="store_false",
        help="The build has no Python bindings or wheel.",
    )
    args = parser.parse_args()
    if args.mode == "stage":
        if args.output is None:
            parser.error("--output is required for stage")
        stage(args.build_dir.resolve(), args.output.resolve(), args.config, args.python)
    else:
        prepare(args.build_dir.resolve(), args.config, args.python)


if __name__ == "__main__":
    main()
