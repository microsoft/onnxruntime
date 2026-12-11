# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Package an EP op conformance kit: the runner and library sources, ORT's public headers, and the generated cases."""

import argparse
import shutil
import tempfile
from pathlib import Path

from create_cases_from_json import generate

ROOT = Path(__file__).resolve().parents[1]

KIT_DOCS = ("BUILDING.md", "TEST_CONTRACTS.md")


def ignore_build_artifacts(directory: str, names: list[str]) -> set[str]:
    """Excludes local build artifacts from the copied sources: CMake build trees, Python caches, and ORT headers copied
    in for a local build, which the kit gets from --ort-include instead."""
    return {
        name
        for name in names
        if name in ("__pycache__", "ort_include", "CMakeFiles") or (Path(directory) / name / "CMakeCache.txt").is_file()
    }


def create(output: Path, ort_include: Path) -> None:
    """Creates the kit in output, with the ORT public headers from ort_include, a flat header directory as in an ORT
    release package or an ORT build's ep_op_conformance/ort_include."""
    if not (ort_include / "onnxruntime_cxx_api.h").is_file():
        raise ValueError(f"No ORT public headers in {ort_include}")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    source = ROOT.parents[2]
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
        shutil.copytree(ort_include, kit / "src/runner/ort_include")
        generate(ROOT / "definitions", kit / "cases")
        for name in ("LICENSE", "ThirdPartyNotices.txt", "VERSION_NUMBER"):
            shutil.copy2(source / name, kit / name)
        kit.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package an EP op conformance kit")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--ort-include",
        required=True,
        type=Path,
        help="ORT public headers: an ORT build's ep_op_conformance/ort_include, or an ORT release package's include.",
    )
    arguments = parser.parse_args()
    create(arguments.output, arguments.ort_include)
