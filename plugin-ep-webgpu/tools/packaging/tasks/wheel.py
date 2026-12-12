# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Python wheel tasks: package-wheel and test-wheel."""

from __future__ import annotations

import tempfile
from pathlib import Path

from _common import create_venv, find_single_file, prepare_output_dir, run_command
from build_info import (
    MIN_ONNXRUNTIME_VERSION_FILE,
    PLUGIN_EP_ROOT,
    get_host_platform,
    read_platform_build_info,
    read_version_file,
)

_PYTHON_PACKAGE_DIR = PLUGIN_EP_ROOT / "python"
_BUILD_WHEEL_SCRIPT = _PYTHON_PACKAGE_DIR / "build_wheel.py"
_BUILD_WHEEL_REQUIREMENTS = _PYTHON_PACKAGE_DIR / "requirements-build-wheel.txt"
_TEST_SCRIPT = _PYTHON_PACKAGE_DIR / "test" / "test_webgpu_plugin_ep.py"
_WHEEL_PATTERN = "onnxruntime_ep_webgpu-*.whl"
_TEST_DEPENDENCIES = ("onnx", "numpy")


def package_wheel(binaries_dir: Path, output_dir: Path) -> None:
    """Package the host platform's binaries from build-binaries into a wheel.

    The wheel's platform tag comes from the host, so the task uses the host platform's binaries.
    """
    host_platform = get_host_platform()
    info = read_platform_build_info(binaries_dir, host_platform)
    platform_dir = binaries_dir / host_platform

    prepare_output_dir(output_dir)
    with tempfile.TemporaryDirectory(prefix="ort_webgpu_package_wheel_") as temp_dir:
        python, env = create_venv(Path(temp_dir) / "venv")
        run_command([python, "-m", "pip", "install", "-r", _BUILD_WHEEL_REQUIREMENTS], env=env)

        command = [
            python,
            _BUILD_WHEEL_SCRIPT,
            "--binary_dir",
            platform_dir / "bin",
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


def test_wheel(wheel_dir: Path) -> None:
    """Install the wheel in a new virtual environment with the minimum supported ONNX Runtime and run its tests."""
    wheel = find_single_file(wheel_dir, _WHEEL_PATTERN)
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
