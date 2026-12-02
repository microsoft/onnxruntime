# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Package the EP op conformance runner and library sources as a standalone source kit."""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
        shutil.copy2(ROOT / "docs/SOURCE_KIT.md", output / "README.md")
        shutil.copy2(ROOT / "CMakeLists.txt", output / "CMakeLists.txt")
        shutil.copytree(ROOT / "runner", output / "runner")
        shutil.copytree(ort_include, output / "runner/ort_include")
        shutil.copytree(ROOT / "library", output / "library")
        for name in ("LICENSE", "ThirdPartyNotices.txt", "VERSION_NUMBER"):
            shutil.copy2(source / name, output / name)
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package the EP op conformance runner and library sources")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--ort-include",
        required=True,
        type=Path,
        help="ORT public headers: an ORT build's ep_op_conformance/ort_include, or an ORT release package's include.",
    )
    arguments = parser.parse_args()
    create(arguments.output, arguments.ort_include)
