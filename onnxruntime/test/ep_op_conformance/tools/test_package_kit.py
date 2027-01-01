# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import json
import re
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from create_cases_from_json import case_directory_name
from package_kit import base_api_headers, ignore_build_artifacts
from package_kit import create as create_kit

ROOT = Path(__file__).resolve().parents[1]


class KitTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_create(self):
        output = self.root / "kit"
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "tools/package_kit.py"),
                "--output",
                str(output),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            {path.name for path in output.iterdir()},
            {
                "README.md",
                "docs",
                "src",
                "cases",
                "LICENSE",
                "ThirdPartyNotices.txt",
                "VERSION_NUMBER",
            },
        )
        self.assertEqual((output / "README.md").read_bytes(), (ROOT / "KIT_README.md").read_bytes())
        self.assertEqual(
            {path.name for path in (output / "docs").iterdir()},
            {"BUILDING.md", "TEST_CONTRACTS.md"},
        )
        for relative in (
            "src/CMakeLists.txt",
            "src/runner/main.cc",
            "src/common/utf8_path.h",
            "src/library/ep_case_runner.cc",
            "src/library/test/comparison_test.cc",
        ):
            self.assertTrue((output / relative).is_file(), relative)
        # The kit has exactly the base public headers of this source tree, flattened as in an ORT release package.
        headers = base_api_headers()
        self.assertIn("onnxruntime_cxx_api.h", {header.name for header in headers})
        self.assertEqual(
            {path.name: path.read_bytes() for path in (output / "src/runner/ort_include").iterdir()},
            {header.name: header.read_bytes() for header in headers},
        )

        expected_cases = {
            case_directory_name(case["id"])
            for definitions in (ROOT / "definitions").glob("*.json")
            for case in json.loads(definitions.read_text(encoding="utf-8"))["cases"]
        }
        self.assertEqual({path.name for path in (output / "cases").iterdir()}, expected_cases | {"cases.json"})
        self.assertFalse(list(output.rglob("*.py")))
        self.assertFalse(list(output.rglob("*.dll")))

    def test_build_artifacts_are_not_copied(self):
        source = self.root / "src"
        for directory in ("runner/ort_include", "library/__pycache__", "build/CMakeFiles", "library"):
            (source / directory).mkdir(parents=True, exist_ok=True)
        (source / "build/CMakeCache.txt").write_text("")
        self.assertEqual(ignore_build_artifacts(str(source / "runner"), ["main.cc", "ort_include"]), {"ort_include"})
        self.assertEqual(ignore_build_artifacts(str(source / "library"), ["case.cc", "__pycache__"]), {"__pycache__"})
        self.assertEqual(ignore_build_artifacts(str(source), ["build", "library", "CMakeLists.txt"]), {"build"})

    def test_dependencies_match_ort(self):
        # The kit builds its dependencies from source, so they must be the versions ORT is built and tested with.
        # ORT pins SHA-1 archive hashes and the kit SHA-256, so the archive URLs are compared.
        deps = {}
        for line in (ROOT.parents[2] / "cmake/deps.txt").read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                name, url, _ = line.split(";")
                deps[name] = url
        kit = (ROOT / "src/CMakeLists.txt").read_text(encoding="utf-8")
        declared = dict(re.findall(r"FetchContent_Declare\((\w+)\s+URL\s+(\S+)", kit))
        self.assertTrue(declared)
        deps_names = {"nlohmann_json": "json"}
        for name, url in declared.items():
            with self.subTest(dependency=name):
                self.assertEqual(url, deps[deps_names.get(name, name)])

        # The generator checks models with the onnx Python package, which must know every opset ORT supports.
        onnx_version = re.search(r"/v([\d.]+)\.zip$", deps["onnx"]).group(1)
        requirements = (ROOT / "tools/requirements.txt").read_text(encoding="utf-8")
        self.assertIn(f"onnx>={onnx_version}\n", requirements)

    def test_output_inside_sources_rejected(self):
        output = ROOT / "src" / "kit"
        with self.assertRaisesRegex(ValueError, "inside the sources"):
            create_kit(output)
        self.assertFalse(output.exists())

    def test_failure_leaves_no_output(self):
        output = self.root / "out" / "kit"
        with (
            unittest.mock.patch("package_kit.generate", side_effect=ValueError("injected")),
            self.assertRaisesRegex(ValueError, "injected"),
        ):
            create_kit(output)
        self.assertEqual(list(output.parent.iterdir()), [])

    def test_existing_destination_preserved(self):
        output = self.root / "kit"
        output.mkdir()
        sentinel = output / "keep.txt"
        sentinel.write_text("existing output")
        with self.assertRaisesRegex(ValueError, "already exists"):
            create_kit(output)
        self.assertEqual(list(output.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_text(), "existing output")


if __name__ == "__main__":
    unittest.main()
