# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from package_source_kit import create as create_source_kit

ROOT = Path(__file__).resolve().parents[1]


class SourceKitTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.ort_include = self.root / "ort_include"
        self.ort_include.mkdir()
        for name in ("onnxruntime_c_api.h", "onnxruntime_cxx_api.h", "cpu_provider_factory.h"):
            (self.ort_include / name).write_text(f"// {name}\n")

    def test_create(self):
        output = self.root / "source-kit"
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "tools/package_source_kit.py"),
                "--output",
                str(output),
                "--ort-include",
                str(self.ort_include),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        for relative in (
            "runner/CMakeLists.txt",
            "runner/main.cc",
            "library/CMakeLists.txt",
            "library/ep_case_runner.cc",
            "library/include/ort_ep_op_conformance/ep_case_runner.h",
            "library/test/comparison_test.cc",
        ):
            self.assertTrue((output / relative).is_file(), relative)
        self.assertEqual(
            {path.name for path in output.iterdir()},
            {"CMakeLists.txt", "runner", "library", "README.md", "LICENSE", "ThirdPartyNotices.txt", "VERSION_NUMBER"},
        )
        self.assertEqual((output / "README.md").read_bytes(), (ROOT / "docs/SOURCE_KIT.md").read_bytes())
        headers = output / "runner/ort_include"
        self.assertEqual(
            {path.name: path.read_bytes() for path in headers.iterdir()},
            {path.name: path.read_bytes() for path in self.ort_include.iterdir()},
        )
        self.assertFalse(list(output.rglob("*.py")))
        self.assertFalse(list(output.rglob("*.dll")))
        self.assertFalse(list(output.rglob("*.exe")))

    def test_missing_headers_rejected(self):
        output = self.root / "source-kit"
        with self.assertRaisesRegex(ValueError, "No ORT public headers"):
            create_source_kit(output, self.root / "missing")
        self.assertFalse(output.exists())

    def test_existing_destination_preserved(self):
        output = self.root / "source-kit"
        output.mkdir()
        sentinel = output / "keep.txt"
        sentinel.write_text("existing output")
        with self.assertRaisesRegex(ValueError, "already exists"):
            create_source_kit(output, self.ort_include)
        self.assertEqual(list(output.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_text(), "existing output")


if __name__ == "__main__":
    unittest.main()
