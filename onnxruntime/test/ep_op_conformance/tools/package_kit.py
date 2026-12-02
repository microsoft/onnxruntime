# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Package an EP op conformance kit: the runner and library sources, ORT's public headers, and the generated cases."""

import argparse
import shutil
from pathlib import Path

from create_cases_from_json import generate

ROOT = Path(__file__).resolve().parents[1]

KIT_DOCS = ("BUILDING.md", "EP_DEVELOPER_GUIDE.md", "TEST_CONTRACTS.md")


def create(output, ort_include):
    """Creates the kit in output, with the ORT public headers from ort_include, a flat header directory as in an ORT
    release package or an ORT build's ep_op_conformance/ort_include."""
    if not (ort_include / "onnxruntime_cxx_api.h").is_file():
        raise ValueError(f"No ORT public headers in {ort_include}")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    source = ROOT.parents[2]
    try:
        output.mkdir(parents=True)
        shutil.copy2(ROOT / "KIT_README.md", output / "README.md")
        (output / "docs").mkdir()
        for name in KIT_DOCS:
            shutil.copy2(ROOT / "docs" / name, output / "docs" / name)
        shutil.copy2(ROOT / "CMakeLists.txt", output / "CMakeLists.txt")
        shutil.copytree(ROOT / "library", output / "library")
        shutil.copytree(ROOT / "runner", output / "runner")
        shutil.copytree(ort_include, output / "runner/ort_include")
        generate(ROOT / "definitions", output / "cases")
        for name in ("LICENSE", "ThirdPartyNotices.txt", "VERSION_NUMBER"):
            shutil.copy2(source / name, output / name)
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise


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
