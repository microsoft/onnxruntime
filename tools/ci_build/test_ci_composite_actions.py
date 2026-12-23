# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[2]
GITHUB = ROOT / ".github"
BASH = shutil.which("bash")


class TestSummarizeTestResults(unittest.TestCase):
    def test_incomplete_reports_do_not_mask_known_failures(self):
        action = yaml.safe_load((GITHUB / "actions/summarize-test-results/action.yml").read_text(encoding="utf-8"))
        script = action["runs"]["steps"][0]["run"]
        for report, overall in (
            ('<testsuite tests="1" failures="0"/>', "Passed"),
            ("<testsuite", "Incomplete"),
            ('<testsuites tests="unknown"/>', "Incomplete"),
            ('<testsuite failures="0"/>', "Incomplete"),
            ('<testsuite tests="1" failures="1" errors="unknown"/>', "Failed"),
        ):
            with self.subTest(report=report), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "valid.results.xml").write_text('<testsuite tests="1"/>', encoding="utf-8")
                (root / "other.results.xml").write_text(report, encoding="utf-8")
                summary = root / "summary.md"
                with patch.dict(os.environ, {"RESULTS_DIR": directory, "GITHUB_STEP_SUMMARY": str(summary)}):
                    exec(compile(script, "summarize-test-results", "exec"), {})
                verdict = next(
                    line for line in summary.read_text(encoding="utf-8").splitlines() if "**Overall**" in line
                )
                self.assertIn(overall, verdict)


@unittest.skipUnless(BASH, "Bash is required to exercise the composite action")
class TestMinimalBuildAction(unittest.TestCase):
    def test_type_reduction_callers_pass_the_build_flag(self):
        action = yaml.safe_load(
            (GITHUB / "actions/build-minimal-ort-and-run-tests/action.yml").read_text(encoding="utf-8")
        )
        workflow = yaml.safe_load((GITHUB / "workflows/linux_minimal_build.yml").read_text(encoding="utf-8"))
        build_step = next(step for step in action["runs"]["steps"] if step["name"] == "Build minimal ORT and run tests")
        stub = """
ccache() { :; }
python3() {
  if [[ "$1" == tools/ci_build/build.py ]]; then
    printf '%s\\n' "$@" > "$RUNNER_TEMP/build-args"
  fi
}
"""
        for job_name in ("build_minimal_type_reduction", "build_minimal_globally_allowed_types"):
            with self.subTest(job=job_name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config = root / "ops.config"
                config.touch()
                inputs = next(
                    step["with"]
                    for step in workflow["jobs"][job_name]["steps"]
                    if step.get("uses") == "./.github/actions/build-minimal-ort-and-run-tests"
                )
                env = {
                    **os.environ,
                    "RUNNER_TEMP": root.as_posix(),
                    "CONFIG_FILE": config.as_posix(),
                    "ENABLE_CUSTOM_OPS": inputs.get("enable-custom-ops", "false"),
                    "ENABLE_TYPE_REDUCTION": inputs["enable-type-reduction"],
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
                build_args = (root / "build-args").read_text(encoding="utf-8").splitlines()
                self.assertIn("--enable_reduced_operator_type_support", build_args)
