#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ci_build"))

test_resume = importlib.import_module("test_resume")

CTEST = shutil.which("ctest")


class TestResumeStateValidation(unittest.TestCase):
    def test_state_binding_and_fail_closed_checks(self):
        with tempfile.TemporaryDirectory() as td:
            state_file = Path(td) / "state.json"
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "1001", "GITHUB_SHA": "abc123", "GITHUB_RUN_ATTEMPT": "1"},
                clear=False,
            ):
                state = test_resume.make_empty_state(job_key="webgpu_test")
                state["passed"] = ["ctest-other", "provider-shard-0"]
                test_resume.save_resume_state(state_file, state)

            # Matching context loads cleanly on attempt 2
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "1001", "GITHUB_SHA": "abc123", "GITHUB_RUN_ATTEMPT": "2"},
                clear=False,
            ):
                loaded = test_resume.load_resume_state(state_file, expected_job_key="webgpu_test")
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded["passed"], ["ctest-other", "provider-shard-0"])

                # Mismatched job key (including empty expected_job_key) fails closed
                self.assertIsNone(test_resume.load_resume_state(state_file, expected_job_key="other_job"))
                self.assertIsNone(test_resume.load_resume_state(state_file, expected_job_key=""))

            # Mismatched run_id or sha fails closed
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "9999", "GITHUB_SHA": "abc123", "GITHUB_RUN_ATTEMPT": "2"},
                clear=False,
            ):
                self.assertIsNone(test_resume.load_resume_state(state_file, expected_job_key="webgpu_test"))

            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "1001", "GITHUB_SHA": "deadbeef", "GITHUB_RUN_ATTEMPT": "2"},
                clear=False,
            ):
                self.assertIsNone(test_resume.load_resume_state(state_file, expected_job_key="webgpu_test"))

            # Same or future attempt fails closed unless allow_same_attempt=True (for intra-attempt steps)
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "1001", "GITHUB_SHA": "abc123", "GITHUB_RUN_ATTEMPT": "2"},
                clear=False,
            ):
                same_attempt = test_resume.make_empty_state(job_key="webgpu_test")
                same_attempt["passed"] = ["s1"]
                same_file = Path(td) / "same.json"
                test_resume.save_resume_state(same_file, same_attempt)
                self.assertIsNone(test_resume.load_resume_state(same_file, expected_job_key="webgpu_test"))
                self.assertIsNotNone(
                    test_resume.load_resume_state(same_file, expected_job_key="webgpu_test", allow_same_attempt=True)
                )

                future_attempt = test_resume.make_empty_state(job_key="webgpu_test")
                future_attempt["attempt"] = 3
                future_file = Path(td) / "future.json"
                test_resume.save_resume_state(future_file, future_attempt)
                self.assertIsNone(
                    test_resume.load_resume_state(future_file, expected_job_key="webgpu_test", allow_same_attempt=True)
                )

            # Explicit escape hatch disables resume
            with mock.patch.dict(
                os.environ,
                {
                    "GITHUB_RUN_ID": "1001",
                    "GITHUB_SHA": "abc123",
                    "GITHUB_RUN_ATTEMPT": "2",
                    "ORT_DISABLE_TEST_RESUME": "1",
                },
                clear=False,
            ):
                self.assertIsNone(test_resume.load_resume_state(state_file, expected_job_key="webgpu_test"))

            # Corrupt JSON or wrong schema version fails closed
            state_file.write_text("{not-json", encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "1001", "GITHUB_SHA": "abc123", "GITHUB_RUN_ATTEMPT": "2"},
                clear=False,
            ):
                self.assertIsNone(test_resume.load_resume_state(state_file, expected_job_key="webgpu_test"))

            state_file.write_text(
                json.dumps(
                    {
                        "version": 999,
                        "run_id": "1001",
                        "sha": "abc123",
                        "job_key": "webgpu_test",
                        "attempt": 1,
                        "passed": ["s1"],
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "1001", "GITHUB_SHA": "abc123", "GITHUB_RUN_ATTEMPT": "2"},
                clear=False,
            ):
                self.assertIsNone(test_resume.load_resume_state(state_file, expected_job_key="webgpu_test"))


class TestStepAndShardResume(unittest.TestCase):
    def test_step_skip_and_atomic_downstream_gate(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            state_file = d / "state.json"
            ran_log = d / "ran.txt"
            runner = d / "step.py"
            runner.write_text(
                f"import os, sys\n"
                f"from pathlib import Path\n"
                f"Path({str(ran_log)!r}).open('a', encoding='utf-8').write(sys.argv[1] + '\\n')\n"
                f"sys.exit(int(os.environ.get('FAIL_STEP', '0')))\n",
                encoding="utf-8",
            )

            # Attempt 1: step_a passes, webgpu-ep passes, shader validation fails (webgpu-ep-validated not marked)
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "42", "GITHUB_SHA": "sha42", "GITHUB_RUN_ATTEMPT": "1", "FAIL_STEP": "0"},
                clear=False,
            ):
                self.assertEqual(
                    test_resume.run_resumable_step(
                        step_id="step_a",
                        state_file=state_file,
                        command=[sys.executable, str(runner), "step_a"],
                        job_key="web_Debug",
                    ),
                    0,
                )
                self.assertEqual(
                    test_resume.run_resumable_step(
                        step_id="webgpu-ep",
                        state_file=state_file,
                        command=[sys.executable, str(runner), "webgpu-ep"],
                        job_key="web_Debug",
                        force_run_if_step_unpassed="webgpu-ep-validated",
                    ),
                    0,
                )

            saved1 = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(saved1["passed"], ["step_a", "webgpu-ep"])
            self.assertEqual(ran_log.read_text(encoding="utf-8").splitlines(), ["step_a", "webgpu-ep"])

            # Attempt 2: step_a skips; webgpu-ep MUST rerun because webgpu-ep-validated is not in passed
            ran_log.unlink()
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "42", "GITHUB_SHA": "sha42", "GITHUB_RUN_ATTEMPT": "2", "FAIL_STEP": "0"},
                clear=False,
            ):
                self.assertEqual(
                    test_resume.run_resumable_step(
                        step_id="step_a",
                        state_file=state_file,
                        command=[sys.executable, str(runner), "step_a"],
                        job_key="web_Debug",
                    ),
                    0,
                )
                self.assertEqual(
                    test_resume.run_resumable_step(
                        step_id="webgpu-ep",
                        state_file=state_file,
                        command=[sys.executable, str(runner), "webgpu-ep"],
                        job_key="web_Debug",
                        force_run_if_step_unpassed="webgpu-ep-validated",
                    ),
                    0,
                )
                self.assertEqual(
                    test_resume.main(
                        [
                            "mark-step",
                            "--step-id",
                            "webgpu-ep-validated",
                            "--status",
                            "passed",
                            "--state-file",
                            str(state_file),
                            "--job-key",
                            "web_Debug",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    test_resume.main(
                        [
                            "is-step-passed",
                            "--step-id",
                            "webgpu-ep-validated",
                            "--state-file",
                            str(state_file),
                            "--job-key",
                            "web_Debug",
                        ]
                    ),
                    0,
                )

            self.assertEqual(ran_log.read_text(encoding="utf-8").splitlines(), ["webgpu-ep"])

            # Attempt 3: both step_a and webgpu-ep skip cleanly now that webgpu-ep-validated passed
            ran_log.unlink()
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "42", "GITHUB_SHA": "sha42", "GITHUB_RUN_ATTEMPT": "3", "FAIL_STEP": "0"},
                clear=False,
            ):
                self.assertEqual(
                    test_resume.run_resumable_step(
                        step_id="webgpu-ep",
                        state_file=state_file,
                        command=[sys.executable, str(runner), "webgpu-ep"],
                        job_key="web_Debug",
                        force_run_if_step_unpassed="webgpu-ep-validated",
                    ),
                    0,
                )
            self.assertFalse(ran_log.exists())

    def test_run_ctest_sharded_persists_passing_units_and_reruns_only_failed_shard(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            state_file = d / "state.json"
            calls: list[tuple[list[str], str | None, str | None]] = []

            def fake_run(cmd, *, cwd, env, check, shell=False):
                total = env.get("GTEST_TOTAL_SHARDS")
                idx = env.get("GTEST_SHARD_INDEX")
                calls.append((list(cmd), total, idx))
                # Fail shard 2 on attempt 1, pass everything on attempt 2.
                if os.environ.get("SHARD2_FAIL") == "1" and idx == "2":
                    return subprocess.CompletedProcess(cmd, 8)
                return subprocess.CompletedProcess(cmd, 0)

            with (
                mock.patch.dict(
                    os.environ,
                    {"GITHUB_RUN_ID": "77", "GITHUB_SHA": "sha77", "GITHUB_RUN_ATTEMPT": "1", "SHARD2_FAIL": "1"},
                    clear=False,
                ),
                mock.patch.object(test_resume.subprocess, "run", side_effect=fake_run),
            ):
                rc1 = test_resume.run_ctest_sharded(
                    state_file=state_file,
                    job_key="webgpu_static_plugin",
                    ctest_path="ctest",
                    config="RelWithDebInfo",
                    cwd=str(d),
                    shard_count=4,
                )
            self.assertEqual(rc1, 8)
            # Attempt 1 ran ctest-other + all 4 shards so shards 0, 1, 3 are all saved as passed!
            self.assertEqual(len(calls), 5)
            self.assertIn("-E", calls[0][0])
            self.assertEqual(calls[0][1:], (None, None))
            for i in range(4):
                self.assertIn("-R", calls[i + 1][0])
                self.assertEqual(calls[i + 1][1:], ("4", str(i)))

            state1 = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(
                state1["passed"],
                [
                    "ctest-onnxruntime_provider_test-shard-0",
                    "ctest-onnxruntime_provider_test-shard-1",
                    "ctest-onnxruntime_provider_test-shard-3",
                    "ctest-other",
                ],
            )

            # Attempt 2: only shard 2 reruns!
            calls.clear()
            with (
                mock.patch.dict(
                    os.environ,
                    {"GITHUB_RUN_ID": "77", "GITHUB_SHA": "sha77", "GITHUB_RUN_ATTEMPT": "2", "SHARD2_FAIL": "0"},
                    clear=False,
                ),
                mock.patch.object(test_resume.subprocess, "run", side_effect=fake_run),
            ):
                rc2 = test_resume.run_ctest_sharded(
                    state_file=state_file,
                    job_key="webgpu_static_plugin",
                    ctest_path="ctest",
                    config="RelWithDebInfo",
                    cwd=str(d),
                    shard_count=4,
                )
            self.assertEqual(rc2, 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1:], ("4", "2"))

            state2 = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(
                state2["passed"],
                [
                    "ctest-onnxruntime_provider_test-shard-0",
                    "ctest-onnxruntime_provider_test-shard-1",
                    "ctest-onnxruntime_provider_test-shard-2",
                    "ctest-onnxruntime_provider_test-shard-3",
                    "ctest-other",
                ],
            )

    @unittest.skipUnless(CTEST, "ctest is required for real CTest sharded execution test")
    def test_run_ctest_sharded_with_real_ctest_binary(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            state_file = d / "state.json"
            log_file = d / "runs.jsonl"
            fake_bin = d / "fake_test.py"
            fake_bin.write_text(
                f"import json, os, sys\n"
                f"from pathlib import Path\n"
                f"rec = {{'name': sys.argv[1], 'total': os.environ.get('GTEST_TOTAL_SHARDS'), "
                f"'index': os.environ.get('GTEST_SHARD_INDEX'), 'plugin': os.environ.get('PLUGIN_CFG')}}\n"
                f"Path({str(log_file)!r}).open('a', encoding='utf-8').write(json.dumps(rec) + '\\n')\n"
                f"if sys.argv[1] == 'onnxruntime_provider_test' and rec['index'] == '1' and os.environ.get('FAIL_S1') == '1':\n"
                f"    sys.exit(1)\n",
                encoding="utf-8",
            )
            py = Path(sys.executable).as_posix()
            fb = fake_bin.as_posix()
            (d / "CTestTestfile.cmake").write_text(
                f'add_test(other_test "{py}" "{fb}" "other_test")\n'
                f'add_test(onnxruntime_provider_test "{py}" "{fb}" "onnxruntime_provider_test")\n'
                f'set_tests_properties(onnxruntime_provider_test PROPERTIES ENVIRONMENT "PLUGIN_CFG=webgpu_plugin")\n',
                encoding="utf-8",
            )

            # Attempt 1: shard 1 fails, other_test and shard 0 pass
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "88", "GITHUB_SHA": "sha88", "GITHUB_RUN_ATTEMPT": "1", "FAIL_S1": "1"},
                clear=False,
            ):
                rc1 = test_resume.run_ctest_sharded(
                    state_file=state_file,
                    job_key="win_webgpu_plugin",
                    ctest_path=CTEST,
                    config="Release",
                    cwd=str(d),
                    shard_count=2,
                )
            self.assertNotEqual(rc1, 0)
            recs1 = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(recs1), 3)
            self.assertEqual(recs1[1]["plugin"], "webgpu_plugin")
            self.assertEqual(recs1[2]["plugin"], "webgpu_plugin")

            # Attempt 2: only shard 1 reruns, still preserving CTest ENVIRONMENT property!
            log_file.unlink()
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "88", "GITHUB_SHA": "sha88", "GITHUB_RUN_ATTEMPT": "2", "FAIL_S1": "0"},
                clear=False,
            ):
                rc2 = test_resume.run_ctest_sharded(
                    state_file=state_file,
                    job_key="win_webgpu_plugin",
                    ctest_path=CTEST,
                    config="Release",
                    cwd=str(d),
                    shard_count=2,
                )
            self.assertEqual(rc2, 0)
            recs2 = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(
                recs2,
                [{"name": "onnxruntime_provider_test", "total": "2", "index": "1", "plugin": "webgpu_plugin"}],
            )

            # Missing sharded target must fail (--no-tests=error) instead of silently passing with 0 tests.
            missing_state = d / "missing_state.json"
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "89", "GITHUB_SHA": "sha89", "GITHUB_RUN_ATTEMPT": "1"},
                clear=False,
            ):
                rc_missing = test_resume.run_ctest_sharded(
                    state_file=missing_state,
                    job_key="win_webgpu_plugin",
                    ctest_path=CTEST,
                    config="Release",
                    cwd=str(d),
                    sharded_target="nonexistent_target",
                    shard_count=2,
                )
            self.assertNotEqual(rc_missing, 0)


class TestWorkflowAndActionWiring(unittest.TestCase):
    def test_workflows_and_actions_parse_as_valid_yaml(self):
        files = [
            ROOT / ".github/actions/restore-test-resume-state/action.yml",
            ROOT / ".github/actions/save-test-resume-state/action.yml",
            ROOT / ".github/workflows/windows_webgpu.yml",
            ROOT / ".github/workflows/windows-web-ci-workflow.yml",
            ROOT / ".github/workflows/macos-ci-build-and-test-workflow.yml",
        ]
        for path in files:
            with self.subTest(path=str(path)):
                doc = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertIsInstance(doc, dict)

    def test_every_resumable_job_uses_consistent_job_key(self):
        for wf_path in (
            ROOT / ".github/workflows/windows_webgpu.yml",
            ROOT / ".github/workflows/windows-web-ci-workflow.yml",
            ROOT / ".github/workflows/macos-ci-build-and-test-workflow.yml",
        ):
            doc = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
            for job_id, job in doc.get("jobs", {}).items():
                keys: set[str] = set()
                has_restore = False
                has_save = False
                for step in job.get("steps", []):
                    uses = step.get("uses", "")
                    if uses == "./.github/actions/restore-test-resume-state":
                        has_restore = True
                        keys.add(step["with"]["job_key"].strip())
                    elif uses == "./.github/actions/save-test-resume-state":
                        has_save = True
                        keys.add(step["with"]["job_key"].strip())
                    run_text = step.get("run", "") or ""
                    for m in re.finditer(r'--job-key\s+"([^"]+)"', run_text):
                        keys.add(m.group(1).strip())
                if has_restore or has_save or keys:
                    with self.subTest(workflow=wf_path.name, job=job_id):
                        self.assertTrue(has_restore, f"{job_id} missing restore-test-resume-state")
                        self.assertTrue(has_save, f"{job_id} missing save-test-resume-state")
                        self.assertEqual(len(keys), 1, f"{job_id} has mismatched job_keys: {sorted(keys)}")

    def test_non_webgpu_jobs_do_not_enable_test_resume(self):
        mac_doc = yaml.safe_load(
            (ROOT / ".github/workflows/macos-ci-build-and-test-workflow.yml").read_text(encoding="utf-8")
        )
        for step in mac_doc["jobs"]["build-and-test"]["steps"]:
            uses = step.get("uses", "")
            if uses in {"./.github/actions/restore-test-resume-state", "./.github/actions/save-test-resume-state"}:
                self.assertIn("inputs.use_webgpu", step.get("if", ""))
            run_text = step.get("run", "") or ""
            if "test_resume.py" in run_text:
                self.assertTrue(
                    "inputs.use_webgpu" in run_text or "inputs.use_webgpu" in step.get("if", ""),
                    f"macOS step {step.get('name')} enables test_resume without gating on inputs.use_webgpu",
                )

        web_doc = yaml.safe_load((ROOT / ".github/workflows/windows-web-ci-workflow.yml").read_text(encoding="utf-8"))
        for step in web_doc["jobs"]["test_onnxruntime_web_webnn"]["steps"]:
            self.assertNotIn("test-resume", step.get("uses", ""))
            self.assertNotIn("test_resume.py", step.get("run", "") or "")

    def test_restore_action_selects_latest_available_prior_attempt(self):
        action = yaml.safe_load(
            (ROOT / ".github/actions/restore-test-resume-state/action.yml").read_text(encoding="utf-8")
        )
        prev_script = action["runs"]["steps"][0]["run"]
        check_script = action["runs"]["steps"][2]["run"]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gh_out1 = root / "gh_output1.txt"
            state_file_win = str(root / "resume" / "test-resume-state.json").replace("/", "\\")
            env1 = {
                **os.environ,
                "JOB_KEY": "webgpu_test_x64_RelWithDebInfo_vcpkg",
                "RUN_ATTEMPT": "3",
                "STATE_FILE": state_file_win,
                "DISABLE_RESUME": "",
                "GITHUB_OUTPUT": gh_out1.as_posix(),
            }
            res1 = subprocess.run(
                [sys.executable, "-c", prev_script], env=env1, capture_output=True, text=True, check=False
            )
            self.assertEqual(res1.returncode, 0, res1.stdout + res1.stderr)
            out1 = dict(line.split("=", 1) for line in gh_out1.read_text(encoding="utf-8").splitlines() if "=" in line)
            self.assertEqual(out1["should_download"], "true")
            self.assertEqual(out1["artifact_pattern"], "test-resume-webgpu_test_x64_RelWithDebInfo_vcpkg-attempt-*")

            # Named subdir layout (multi-artifact download)
            staging = Path(out1["staging_dir"])
            attempt1_dir = staging / "test-resume-webgpu_test_x64_RelWithDebInfo_vcpkg-attempt-1"
            attempt1_dir.mkdir(parents=True, exist_ok=True)
            payload1 = json.dumps(
                {
                    "version": 1,
                    "job_key": "webgpu_test_x64_RelWithDebInfo_vcpkg",
                    "attempt": 1,
                    "passed": ["ctest-other"],
                }
            )
            (attempt1_dir / "test-resume-state.json").write_text(payload1, encoding="utf-8")

            gh_out2 = root / "gh_output2.txt"
            env2 = {
                **os.environ,
                "JOB_KEY": "webgpu_test_x64_RelWithDebInfo_vcpkg",
                "RUN_ATTEMPT": "3",
                "STATE_FILE": out1["state_file"],
                "STAGING_DIR": out1["staging_dir"],
                "GITHUB_OUTPUT": gh_out2.as_posix(),
            }
            res2 = subprocess.run(
                [sys.executable, "-c", check_script], env=env2, capture_output=True, text=True, check=False
            )
            self.assertEqual(res2.returncode, 0, res2.stdout + res2.stderr)
            out2 = dict(line.split("=", 1) for line in gh_out2.read_text(encoding="utf-8").splitlines() if "=" in line)
            self.assertEqual(out2["restored"], "true")
            self.assertEqual(Path(out1["state_file"]).read_text(encoding="utf-8"), payload1)

            # Single-artifact flat layout
            Path(out1["state_file"]).unlink()
            staging.mkdir(parents=True, exist_ok=True)
            flat_payload = json.dumps(
                {
                    "version": 1,
                    "job_key": "webgpu_test_x64_RelWithDebInfo_vcpkg",
                    "attempt": 1,
                    "passed": ["all-backends"],
                }
            )
            (staging / "test-resume-state.json").write_text(flat_payload, encoding="utf-8")
            gh_out3 = root / "gh_output3.txt"
            env3 = {**env2, "RUN_ATTEMPT": "2", "GITHUB_OUTPUT": gh_out3.as_posix()}
            res3 = subprocess.run(
                [sys.executable, "-c", check_script], env=env3, capture_output=True, text=True, check=False
            )
            self.assertEqual(res3.returncode, 0, res3.stdout + res3.stderr)
            out3 = dict(line.split("=", 1) for line in gh_out3.read_text(encoding="utf-8").splitlines() if "=" in line)
            self.assertEqual(out3["restored"], "true")
            self.assertEqual(Path(out1["state_file"]).read_text(encoding="utf-8"), flat_payload)

            # Flat-layout rejects same/future attempt
            Path(out1["state_file"]).unlink()
            staging.mkdir(parents=True, exist_ok=True)
            stale_payload = json.dumps(
                {
                    "version": 1,
                    "job_key": "webgpu_test_x64_RelWithDebInfo_vcpkg",
                    "attempt": 2,
                    "passed": ["all-backends"],
                }
            )
            (staging / "test-resume-state.json").write_text(stale_payload, encoding="utf-8")
            gh_out4 = root / "gh_output4.txt"
            env4 = {**env2, "RUN_ATTEMPT": "2", "GITHUB_OUTPUT": gh_out4.as_posix()}
            res4 = subprocess.run(
                [sys.executable, "-c", check_script], env=env4, capture_output=True, text=True, check=False
            )
            self.assertEqual(res4.returncode, 0, res4.stdout + res4.stderr)
            out4 = dict(line.split("=", 1) for line in gh_out4.read_text(encoding="utf-8").splitlines() if "=" in line)
            self.assertEqual(out4["restored"], "false")
            self.assertFalse(Path(out1["state_file"]).exists())


if __name__ == "__main__":
    unittest.main()
