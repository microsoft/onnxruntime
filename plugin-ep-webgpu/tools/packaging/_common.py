# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Helpers shared by the packaging tasks."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path


class PackagingError(Exception):
    """A user-actionable packaging failure."""


def run_command(
    command: Sequence[str | Path],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> None:
    command = [str(arg) for arg in command]
    print(f"Running command: {shlex.join(command)}", flush=True)
    try:
        subprocess.run(command, cwd=cwd, env=env, check=True)
    except FileNotFoundError as e:
        raise PackagingError(f"Command not found: {command[0]}") from e
    except subprocess.CalledProcessError as e:
        raise PackagingError(f"Command failed with exit code {e.returncode}: {command[0]}") from e


def create_venv(venv_dir: Path) -> tuple[Path, dict[str, str]]:
    """Create a Python virtual environment.

    Returns the path of its Python executable and an environment in which its scripts directory is first on PATH.
    """
    run_command([sys.executable, "-m", "venv", venv_dir])
    scripts_dir = venv_dir / ("Scripts" if sys.platform == "win32" else "bin")
    python = scripts_dir / ("python.exe" if sys.platform == "win32" else "python")
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(scripts_dir), env.get("PATH", "")])
    env["VIRTUAL_ENV"] = str(venv_dir)
    return python, env


def find_single_file(directory: Path, pattern: str) -> Path:
    if not directory.is_dir():
        raise PackagingError(f"Input directory not found: {directory}")
    matches = sorted(p for p in directory.glob(pattern) if p.is_file())
    if len(matches) != 1:
        raise PackagingError(
            f"Expected exactly one file matching {pattern} in {directory}, found {len(matches)}: "
            f"{', '.join(p.name for p in matches) or 'none'}."
        )
    return matches[0]


def resolve_nuget_config(ort_source_dir: Path, nuget_config: Path | None) -> Path:
    """Return `nuget_config`, or the ONNX Runtime NuGet.config if it is None."""
    path = nuget_config if nuget_config is not None else ort_source_dir / "NuGet.config"
    if not path.is_file():
        raise PackagingError(f"NuGet configuration not found: {path}")
    return path


def prepare_output_dir(output_dir: Path) -> None:
    """Create `output_dir`, which must not already contain files, so outputs from earlier runs can't mix in."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise PackagingError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
