# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Package an EP op conformance kit: the runner and library sources, ORT's base public C/C++ API headers, and the
generated cases."""

import argparse
import shutil
import tempfile
from pathlib import Path

from create_cases_from_json import generate

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parents[2]

KIT_DOCS = ("BUILDING.md", "TEST_CONTRACTS.md")


def base_api_headers() -> list[Path]:
    """Returns the base set of public C/C++ API headers, as listed for ORT's build."""
    lines = (SOURCE / "cmake/onnxruntime_base_api_headers.txt").read_text(encoding="utf-8").splitlines()
    return [SOURCE / line for line in lines if line and not line.startswith("#")]


def ignore_build_artifacts(directory: str, names: list[str]) -> set[str]:
    """Excludes local build artifacts from the copied sources: CMake build trees, Python caches, and ORT headers copied
    in for a local build, which the kit gets from the source tree instead."""
    return {
        name
        for name in names
        if name in ("__pycache__", "ort_include", "CMakeFiles") or (Path(directory) / name / "CMakeCache.txt").is_file()
    }


def create(output: Path) -> None:
    """Creates the kit in output from this source tree."""
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if output.resolve().is_relative_to((ROOT / "src").resolve()):
        raise ValueError(f"Output is inside the sources the kit copies: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Staged next to output, so that the final rename stays on the same file system and a failure leaves no output.
    with tempfile.TemporaryDirectory(prefix=".ep-op-conformance-kit-", dir=output.parent) as temporary:
        kit = Path(temporary) / "kit"
        kit.mkdir()
        shutil.copy2(ROOT / "KIT_README.md", kit / "README.md")
        (kit / "docs").mkdir()
        for name in KIT_DOCS:
            shutil.copy2(ROOT / "docs" / name, kit / "docs" / name)
        shutil.copytree(ROOT / "src", kit / "src", ignore=ignore_build_artifacts)
        headers = kit / "src/runner/ort_include"
        headers.mkdir()
        for header in base_api_headers():
            shutil.copy2(header, headers / header.name)
        generate(ROOT / "definitions", kit / "cases")
        for name in ("LICENSE", "ThirdPartyNotices.txt", "VERSION_NUMBER"):
            shutil.copy2(SOURCE / name, kit / name)
        kit.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package an EP op conformance kit")
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    create(arguments.output)
