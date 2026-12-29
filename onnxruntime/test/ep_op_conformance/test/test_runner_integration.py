# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Integration tests for the standalone EP op conformance runner.

Runs the runner executable on generated cases with a real ORT runtime and the example plugin EP built with it. Unit
tests of the runner's own logic are in src/runner/test; case and profile validation is tested in the library.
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

    def profile(self, **changes):
        return {
            "schema_version": 1,
            "kind": "plugin",
            "ep_name": PLUGIN_EP_NAME,
            "registration_name": PLUGIN_EP_NAME,
            **changes,
        }

    def run_runner(
        self, cases, profile, expected_code, report=True, ep_library=None, report_path=None, extra_arguments=()
    ):
        """Runs the runner and returns its completed process and, if one was written, the report."""
        profile_path = self.root / "profile.json"
        profile_path.write_text(json.dumps(profile), encoding="utf-8")
        report_path = report_path or self.root / "report.json"
        report_path.unlink(missing_ok=True)
        command = [str(SETTINGS.runner), "--runtime", str(SETTINGS.runtime)]
        command += ["--ep-library", str(ep_library or SETTINGS.plugin_library), "--profile", str(profile_path)]
        command += ["--cases", str(cases), *extra_arguments]
        if report:
            command += ["--report", str(report_path)]
        result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", check=False)
        self.assertEqual(result.returncode, expected_code, result.stdout + result.stderr)
        if not report_path.exists():
            return result, None
        return result, json.loads(report_path.read_text(encoding="utf-8"))

    def test_cases_pass(self):
        _, report = self.run_runner(self.cases(mul_case(), mul_case(initializer=True)), self.profile(), 0)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["passed"], 2)
        self.assertEqual(report["profile"]["ep_name"], PLUGIN_EP_NAME)
        self.assertTrue(report["runtime_version"])
        for result in report["results"]:
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["source"], {"definition": "definitions_1.json"})

    def test_wrong_expected_output_fails(self):
        _, report = self.run_runner(self.cases(mul_case(expected=(2, 8, 19))), self.profile(), 1)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["results"][0]["phase"], "execution_or_comparison")

    def test_unsupported_op_does_not_fall_back(self):
        _, report = self.run_runner(self.cases(add_case()), self.profile(), 1)
        self.assertEqual(report["results"][0]["phase"], "session")
        self.assertIn("fallback", report["results"][0]["reason"].lower())

    def test_all_skipped_run_fails(self):
        profile = self.profile(skips=[{"case": mul_case()["id"], "reason": "testing an all-skipped run"}])
        _, report = self.run_runner(self.cases(mul_case()), profile, 1)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["results"][0]["status"], "SKIP")

    def test_cases_must_match_cases_manifest(self):
        cases = self.cases(mul_case(), mul_case(initializer=True))
        kept, removed = sorted(cases.glob("case-*"))
        shutil.rmtree(removed)
        result, report = self.run_runner(cases, self.profile(), 2)
        self.assertIsNone(report)
        self.assertIn(
            "Cases don't match the cases manifest; missing: " + removed.name.removeprefix("case-"), result.stderr
        )
        # A single case directory needs no cases manifest.
        _, report = self.run_runner(kept, self.profile(), 0)
        self.assertEqual(report["passed"], 1)

    def test_ep_library_in_non_ascii_directory(self):
        library = Path(shutil.copy2(SETTINGS.plugin_library, self.root))
        _, report = self.run_runner(self.cases(mul_case()), self.profile(), 0, ep_library=library)
        self.assertEqual(report["passed"], 1)

    def test_ep_device_indices_select_devices(self):
        # Registered under this name, the example plugin exposes two EP devices but runs on one at a time, like an EP
        # that runs on one GPU on a machine with two.
        name = "example_ep_duplicate_devices"
        profile = self.profile(ep_name=name, registration_name=name)
        cases = self.cases(mul_case())
        _, report = self.run_runner(cases, profile, 1)
        self.assertEqual(report["results"][0]["phase"], "session")
        _, report = self.run_runner(cases, profile, 0, extra_arguments=["--ep-device-indices", "1"])
        self.assertEqual(report["passed"], 1)
        result, report = self.run_runner(cases, profile, 2, extra_arguments=["--ep-device-indices", "2"])
        self.assertIsNone(report)
        self.assertIn("EP device index 2 is out of range", result.stderr)

    def test_list_ep_devices(self):
        name = "example_ep_duplicate_devices"
        profile_path = self.root / "profile.json"
        profile_path.write_text(json.dumps(self.profile(ep_name=name, registration_name=name)), encoding="utf-8")
        command = [str(SETTINGS.runner), "--runtime", str(SETTINGS.runtime)]
        command += ["--ep-library", str(SETTINGS.plugin_library), "--profile", str(profile_path), "--list-ep-devices"]
        result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        ep_devices = json.loads(result.stdout)
        self.assertEqual([ep_device["index"] for ep_device in ep_devices], [0, 1])
        for index, ep_device in enumerate(ep_devices):
            self.assertEqual(ep_device["ep_name"], name)
            self.assertEqual(ep_device["device"]["type"], "CPU")
            self.assertEqual(ep_device["device"]["device_id"], index)

    def test_setup_errors(self):
        builtin = {"schema_version": 1, "kind": "builtin", "ep_name": "CPUExecutionProvider"}
        for profile, message in (
            (self.profile(ep_name="CPUExecutionProvider"), "No EP devices available for CPUExecutionProvider EP"),
            (builtin, "built-in EPs are tested by"),
        ):
            with self.subTest(message=message, profile=profile):
                result, report = self.run_runner(self.cases(mul_case()), profile, 2)
                self.assertIsNone(report)
                self.assertIn(message, result.stderr)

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
        result, report = self.run_runner(self.cases(mul_case()), self.profile(), 0, report=False)
        self.assertIsNone(report)
        self.assertEqual(json.loads(result.stdout)["passed"], 1)
        self.assertIn("PASS: 1 passed", result.stderr)

    def test_unwritable_report_is_an_error(self):
        report_path = self.root / "missing_directory" / "report.json"
        result, report = self.run_runner(self.cases(mul_case()), self.profile(), 2, report_path=report_path)
        self.assertIsNone(report)
        self.assertIn("Cannot write the report to", result.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path, help="The ep_op_conformance_test_runner executable.")
    parser.add_argument("--runtime", required=True, type=Path, help="The ORT runtime library to test with.")
    parser.add_argument(
        "--plugin-library", required=True, type=Path, help="The example plugin EP library, built with the runtime."
    )
    SETTINGS, remaining = parser.parse_known_args()
    SETTINGS.runner = SETTINGS.runner.resolve()
    SETTINGS.runtime = SETTINGS.runtime.resolve()
    SETTINGS.plugin_library = SETTINGS.plugin_library.resolve()
    unittest.main(argv=[__file__, *remaining])
