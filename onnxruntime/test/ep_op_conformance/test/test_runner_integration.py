# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Integration tests for the standalone EP op conformance runner.

Runs the runner executable on generated cases with a real ORT runtime and, when --plugin-library is given, the example
plugin EP. Unit tests of the runner's own logic are in runner/test; case and profile validation is tested in the
library.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from create_cases_from_json import generate

SETTINGS = None

CPU_PROFILE = {"schema_version": 1, "kind": "builtin", "ep_name": "CPUExecutionProvider"}
PLUGIN_EP_NAME = "ConformanceExampleEP"


def mul_case(expected=(2, 8, 18), initializer=False):
    b = {"name": "B", "shape": [3], "values": [2, 4, 6]}
    if initializer:
        b["initializer"] = True
    return {
        "id": "ai.onnx.Mul.opset14.float32_" + ("initializer" if initializer else "vector"),
        "operator": "Mul",
        "opset": 14,
        "inputs": [{"name": "A", "shape": [3], "values": [1, 2, 3]}, b],
        "outputs": [{"name": "Y", "shape": [3], "values": list(expected)}],
        "comparison": {"atol": 0, "rtol": 0, "nan_equal": True},
    }


def add_case():
    return {
        "id": "ai.onnx.Add.opset14.float32_vector",
        "operator": "Add",
        "opset": 14,
        "inputs": [{"name": "A", "shape": [2], "values": [1, 2]}, {"name": "B", "shape": [2], "values": [10, 20]}],
        "outputs": [{"name": "Y", "shape": [2], "values": [11, 22]}],
        "comparison": {"atol": 0, "rtol": 0, "nan_equal": True},
    }


def split_case(second=(4, 6)):
    return {
        "id": "ai.onnx.Split.opset11.float32_two_outputs",
        "operator": "Split",
        "opset": 11,
        "attributes": {"axis": {"type": "int", "value": 0}, "split": {"type": "ints", "value": [1, 2]}},
        "inputs": [{"name": "X", "shape": [3], "values": [2, 4, 6]}],
        "outputs": [
            {"name": "first", "shape": [1], "values": [2]},
            {"name": "second", "shape": [2], "values": list(second)},
        ],
        "comparison": {"atol": 0, "rtol": 0, "nan_equal": True},
    }


def gelu_case():
    return {
        "id": "com.microsoft.Gelu.opset1.float32_vector",
        "domain": "com.microsoft",
        "operator": "Gelu",
        "opset": 1,
        "inputs": [{"name": "X", "shape": [3], "values": [-1, 0, 1]}],
        "outputs": [{"name": "Y", "shape": [3], "values": [-0.15865525, 0, 0.84134475]}],
        "comparison": {"atol": 1e-6, "rtol": 0, "nan_equal": False},
    }


class RunnerIntegrationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        # A non-ASCII directory, so every test passes non-ASCII paths, including characters outside common Windows
        # code pages.
        self.root = Path(temporary.name) / "caf\u00e9_\u4e2d"
        self.root.mkdir()
        self.generated = 0

    def cases(self, *definitions):
        self.generated += 1
        path = self.root / f"definitions_{self.generated}.json"
        path.write_text(json.dumps({"cases": list(definitions)}), encoding="utf-8")
        output = self.root / f"cases_{self.generated}"
        generate(path, output)
        return output

    def plugin_profile(self, **changes):
        if SETTINGS.plugin_library is None:
            self.skipTest("Pass --plugin-library to test a plugin EP")
        return {
            "schema_version": 1,
            "kind": "plugin",
            "ep_name": PLUGIN_EP_NAME,
            "registration_name": PLUGIN_EP_NAME,
            "library": str(SETTINGS.plugin_library),
            **changes,
        }

    def run_runner(self, cases, profile, expected_code, report=True):
        """Runs the runner and returns its completed process and, if one was written, the report."""
        profile_path = self.root / "profile.json"
        profile_path.write_text(json.dumps(profile), encoding="utf-8")
        report_path = self.root / "report.json"
        report_path.unlink(missing_ok=True)
        command = [str(SETTINGS.runner), "--runtime", str(SETTINGS.runtime), "--profile", str(profile_path)]
        command += ["--cases", str(cases)]
        if report:
            command += ["--report", str(report_path)]
        result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", check=False)
        self.assertEqual(result.returncode, expected_code, result.stdout + result.stderr)
        if not report_path.exists():
            return result, None
        return result, json.loads(report_path.read_text(encoding="utf-8"))

    def test_cpu_cases_pass(self):
        cases = self.cases(mul_case(), mul_case(initializer=True), split_case(), gelu_case())
        _, report = self.run_runner(cases, CPU_PROFILE, 0)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["passed"], 4)
        self.assertEqual(report["profile"]["ep_name"], "CPUExecutionProvider")
        self.assertTrue(report["runtime_version"])
        for result in report["results"]:
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["source"], {"definition": "definitions_1.json"})

    def test_cpu_wrong_expected_output_fails(self):
        cases = self.cases(mul_case(expected=(2, 8, 19)), split_case(second=(4, 7)))
        _, report = self.run_runner(cases, CPU_PROFILE, 1)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["failed"], 2, "a wrong value in any output fails the case")
        for result in report["results"]:
            self.assertEqual(result["phase"], "execution_or_comparison")

    def test_all_skipped_run_fails(self):
        profile = {**CPU_PROFILE, "skips": {mul_case()["id"]: "testing an all-skipped run"}}
        _, report = self.run_runner(self.cases(mul_case()), profile, 1)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["results"][0]["status"], "SKIP")

    def test_builtin_ep_other_than_cpu_is_setup_error(self):
        profile = {**CPU_PROFILE, "ep_name": "MissingExecutionProvider"}
        result, report = self.run_runner(self.cases(mul_case()), profile, 2)
        self.assertIsNone(report)
        self.assertIn("unavailable", result.stderr)

    def test_invalid_arguments_show_usage(self):
        for arguments in ([], ["--unknown", "x"]):
            with self.subTest(arguments=arguments):
                result = subprocess.run(
                    [str(SETTINGS.runner), *arguments],
                    capture_output=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("Usage:", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_report_on_stdout_without_report_option(self):
        result, report = self.run_runner(self.cases(mul_case()), CPU_PROFILE, 0, report=False)
        self.assertIsNone(report)
        self.assertEqual(json.loads(result.stdout)["passed"], 1)
        self.assertIn("PASS: 1 passed", result.stderr)

    def test_plugin_cases_pass(self):
        profile = self.plugin_profile()
        _, report = self.run_runner(self.cases(mul_case(), mul_case(initializer=True)), profile, 0)
        self.assertEqual(report["passed"], 2)
        self.assertEqual(report["profile"]["ep_name"], PLUGIN_EP_NAME)

    def test_plugin_library_path_in_profile_is_utf8(self):
        self.plugin_profile()
        library = Path(shutil.copy2(SETTINGS.plugin_library, self.root))
        _, report = self.run_runner(self.cases(mul_case()), self.plugin_profile(library=str(library)), 0)
        self.assertEqual(report["passed"], 1)

    def test_plugin_wrong_expected_output_fails(self):
        profile = self.plugin_profile()
        _, report = self.run_runner(self.cases(mul_case(expected=(2, 8, 19))), profile, 1)
        self.assertEqual(report["results"][0]["phase"], "execution_or_comparison")

    def test_plugin_unsupported_op_does_not_fall_back(self):
        profile = self.plugin_profile()
        _, report = self.run_runner(self.cases(add_case()), profile, 1)
        self.assertEqual(report["results"][0]["phase"], "session")
        self.assertIn("fallback", report["results"][0]["reason"].lower())

    def test_plugin_setup_errors(self):
        for changes in ({"device_index": 100000}, {"ep_name": "CPUExecutionProvider"}):
            with self.subTest(changes=changes):
                profile = self.plugin_profile(**changes)
                result, report = self.run_runner(self.cases(mul_case()), profile, 2)
                self.assertIsNone(report)
                self.assertIn("Requested plugin device is unavailable", result.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path, help="The ep_op_conformance_test_runner executable.")
    parser.add_argument("--runtime", required=True, type=Path, help="The ORT runtime library to test with.")
    parser.add_argument("--plugin-library", type=Path, help="The example plugin EP library, built with the runtime.")
    SETTINGS, remaining = parser.parse_known_args()
    SETTINGS.runner = SETTINGS.runner.resolve()
    SETTINGS.runtime = SETTINGS.runtime.resolve()
    if SETTINGS.plugin_library:
        SETTINGS.plugin_library = SETTINGS.plugin_library.resolve()
    unittest.main(argv=[__file__, *remaining])
