# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Python wheel tasks: package-wheel and test-wheel."""

from __future__ import annotations

import tempfile
from pathlib import Path

from build_info import (
    BUILD_INFO_FILENAME,
    MIN_ONNXRUNTIME_VERSION_FILE,
    PLUGIN_EP_ROOT,
    PackagingError,
    get_host_platform,
    read_build_info,
    read_version_file,
)

from tasks._common import create_venv, find_single_file, prepare_output_dir, run_command

_PYTHON_PACKAGE_DIR = PLUGIN_EP_ROOT / "python"
_BUILD_WHEEL_SCRIPT = _PYTHON_PACKAGE_DIR / "build_wheel.py"
_BUILD_WHEEL_REQUIREMENTS = _PYTHON_PACKAGE_DIR / "requirements-build-wheel.txt"
_TEST_SCRIPT = _PYTHON_PACKAGE_DIR / "test" / "test_webgpu_plugin_ep.py"
_WHEEL_PATTERN = "onnxruntime_ep_webgpu-*.whl"
_TEST_DEPENDENCIES = ("onnx", "numpy")


def package_wheel(input_dir: Path, output_dir: Path) -> None:
    """Package the binaries in a build-binaries output directory into a wheel for the host platform."""
    info = read_build_info(input_dir / BUILD_INFO_FILENAME)
    host_platform = get_host_platform()
    # The wheel's platform tag comes from the host, so it must match the platform of the binaries.
    if info.platform != host_platform:
        raise PackagingError(
            f"The binaries in {input_dir} are for {info.platform}, but the host platform is {host_platform}."
        )

    prepare_output_dir(output_dir)
    with tempfile.TemporaryDirectory(prefix="ort_webgpu_package_wheel_") as temp_dir:
        python, env = create_venv(Path(temp_dir) / "venv")
        run_command([python, "-m", "pip", "install", "-r", _BUILD_WHEEL_REQUIREMENTS], env=env)

        command = [
            python,
            _BUILD_WHEEL_SCRIPT,
            "--binary_dir",
            input_dir / "bin",
            "--version",
            info.python_package_version,
            "--output_dir",
            output_dir,
        ]
        if host_platform.startswith("win-"):
            command.append("--use-dawn-agility-sdk")
        run_command(command, env=env)

    wheel = find_single_file(output_dir, _WHEEL_PATTERN)
    print(f"Packaged wheel: {wheel}")


def test_wheel(input_dir: Path) -> None:
    """Install the wheel in a new virtual environment with the minimum supported ONNX Runtime and run its tests."""
    wheel = find_single_file(input_dir, _WHEEL_PATTERN)
    min_ort_version = read_version_file(MIN_ONNXRUNTIME_VERSION_FILE)
    print(f"Testing {wheel.name} with onnxruntime {min_ort_version}")

    with tempfile.TemporaryDirectory(prefix="ort_webgpu_test_wheel_") as temp_dir:
        python, env = create_venv(Path(temp_dir) / "venv")
        run_command(
            [python, "-m", "pip", "install", *_TEST_DEPENDENCIES, f"onnxruntime=={min_ort_version}"],
            env=env,
        )
        run_command([python, "-m", "pip", "install", wheel], env=env)
        run_command([python, "-u", _TEST_SCRIPT], cwd=Path(temp_dir), env=env)
