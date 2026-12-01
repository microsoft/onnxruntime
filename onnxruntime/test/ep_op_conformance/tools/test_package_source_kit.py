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
    def test_create_without_runtime_or_plugin(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "source-kit"
            subprocess.run(
                [sys.executable, "-B", str(ROOT / "tools/package_source_kit.py"), "--output", str(output)],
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
                {
                    "CMakeLists.txt",
                    "runner",
                    "library",
                    "README.md",
                    "LICENSE",
                    "ThirdPartyNotices.txt",
                    "VERSION_NUMBER",
                },
            )
            self.assertFalse(list(output.rglob("test_*.py")))
            self.assertEqual((output / "README.md").read_bytes(), (ROOT / "docs/SOURCE_KIT.md").read_bytes())
            headers = output / "runner/ort_1_24_4"
            self.assertEqual(len(list(headers.glob("*.h"))), 12)
            self.assertIn("#define ORT_API_VERSION 24", (headers / "onnxruntime_c_api.h").read_text(encoding="utf-8"))
            self.assertFalse((output / "CONTRACT.md").exists())
            self.assertFalse((output / "include").exists())
            self.assertFalse(list(output.rglob("*.dll")))
            self.assertFalse(list(output.rglob("*.exe")))

    def test_existing_destination_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "source-kit"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("existing output")
            with self.assertRaisesRegex(ValueError, "already exists"):
                create_source_kit(output)
            self.assertEqual(list(output.iterdir()), [sentinel])
            self.assertEqual(sentinel.read_text(), "existing output")


if __name__ == "__main__":
    unittest.main()
