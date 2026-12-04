# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

GITHUB = Path(__file__).resolve().parents[2] / ".github"
BASH = shutil.which("bash")


def load_yaml(path):
    return yaml.safe_load((GITHUB / path).read_text(encoding="utf-8"))


class TestCICompositeActions(unittest.TestCase):
    @unittest.skipUnless(BASH, "Bash is required to exercise the composite action")
    def test_minimal_build_type_reduction_flag_matches_workflow_configuration(self):
        action = load_yaml("actions/build-minimal-ort-and-run-tests/action.yml")
        jobs = load_yaml("workflows/linux_minimal_build.yml")["jobs"]
        build_step = next(step for step in action["runs"]["steps"] if step["name"] == "Build minimal ORT and run tests")
        stub = """
ccache() { :; }
python3() {
  if [[ "$1" == tools/ci_build/build.py ]]; then
    printf '%s\\n' "$@" > "$RUNNER_TEMP/build-args"
  fi
}
"""
        for job_name, expected in (
            ("build_minimal_type_reduction", True),
            ("build_minimal_globally_allowed_types", True),
            ("build_minimal_custom_ops", False),
        ):
            with self.subTest(job=job_name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config = root / "ops.config"
                config.touch()
                inputs = next(
                    step["with"]
                    for step in jobs[job_name]["steps"]
                    if step.get("uses") == "./.github/actions/build-minimal-ort-and-run-tests"
                )
                env = {
                    **os.environ,
                    "RUNNER_TEMP": root.as_posix(),
                    "CONFIG_FILE": config.as_posix(),
                    "ENABLE_CUSTOM_OPS": inputs.get("enable-custom-ops", "false"),
                    "ENABLE_TYPE_REDUCTION": inputs.get(
                        "enable-type-reduction", action["inputs"]["enable-type-reduction"]["default"]
                    ),
                    "SKIP_MODEL_TESTS": "true",
                }
                result = subprocess.run(
                    [BASH, "--noprofile", "--norc", "-c", stub + build_step["run"]],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                args = (root / "build-args").read_text(encoding="utf-8").splitlines()
                self.assertEqual("--enable_reduced_operator_type_support" in args, expected)

    def test_summary_does_not_report_pass_when_some_xml_is_unreadable(self):
        action = load_yaml("actions/summarize-test-results/action.yml")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "valid.results.xml").write_text('<testsuite tests="4" failures="0" errors="0"/>', encoding="utf-8")
            (root / "truncated.results.xml").write_text("<testsuite", encoding="utf-8")
            summary_path = root / "summary.md"
            env = {**os.environ, "RESULTS_DIR": str(root), "GITHUB_STEP_SUMMARY": str(summary_path), "PYTHONUTF8": "1"}
            subprocess.run([sys.executable, "-c", action["runs"]["steps"][0]["run"]], env=env, check=True)
            summary = summary_path.read_text(encoding="utf-8")
            self.assertIn("| Total Tests   | 4 |", summary)
            self.assertIn("truncated.results.xml (syntax error)", summary)
            self.assertNotIn("Passed", summary)
