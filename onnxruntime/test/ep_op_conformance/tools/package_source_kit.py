# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Package the conformance source kit independently of CI runtime and plugin fixtures."""

import argparse
import shutil
from pathlib import Path

from package_cases import seal

ROOT = Path(__file__).resolve().parents[1]


def create(output, revision):
    if output.exists():
        raise ValueError("Output exists; packages are immutable")
    source = ROOT.parents[2]
    try:
        output.mkdir(parents=True)
        shutil.copy2(ROOT / "docs/SOURCE_KIT.md", output / "README.md")
        shutil.copy2(ROOT / "docs/TEST_CONTRACTS.md", output / "TEST_CONTRACTS.md")
        for directory in ("runner", "tools", "examples", "cases"):
            shutil.copytree(ROOT / directory, output / directory, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("LICENSE", "ThirdPartyNotices.txt", "VERSION_NUMBER"):
            shutil.copy2(source / name, output / name)
        seal(
            output,
            "source-kit",
            revision,
            ort_version=(source / "VERSION_NUMBER").read_text().strip(),
            minimum_runtime_api=24,
            dependency_build="CMake FetchContent hash-pinned public dependencies",
        )
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package conformance sources without CI runtime or plugin fixtures")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    arguments = parser.parse_args()
    create(arguments.output, arguments.revision)
