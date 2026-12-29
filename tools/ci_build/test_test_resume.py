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
BASH = shutil.which("bash")
RESUME_ENV = {"ORT_DISABLE_TEST_RESUME": "", "ORT_TEST_BUILD_ARTIFACT_ID": "12345", "GITHUB_STEP_SUMMARY": ""}


@mock.patch.dict(os.environ, RESUME_ENV)
class TestResumeStateValidation(unittest.TestCase):
    @mock.patch.dict(os.environ, {"GITHUB_RUN_ID": "1001", "GITHUB_SHA": "abc123", "GITHUB_RUN_ATTEMPT": "2"})
    def test_state_binding_and_fail_closed_checks(self):
        with tempfile.TemporaryDirectory() as td:
            state_file = Path(td) / "state.json"
            with mock.patch.dict(os.environ, {"GITHUB_RUN_ATTEMPT": "1"}):
                state = test_resume.make_empty_state(job_key="webgpu_test")
                state["passed"] = ["ctest-other", "provider-shard-0"]
                test_resume.save_resume_state(state_file, state)

            def load():
                return test_resume.load_resume_state(state_file, expected_job_key="webgpu_test")

            self.assertEqual(load(), state)
            self.assertEqual(state["build_artifact_id"], "12345")
            self.assertIsNone(test_resume.load_resume_state(state_file, expected_job_key="other_job"))
            for key, values in {
                "GITHUB_RUN_ID": ("", "9999"),
                "GITHUB_SHA": ("", "deadbeef"),
                "GITHUB_RUN_ATTEMPT": ("", "invalid", "1", "3"),
                "ORT_TEST_BUILD_ARTIFACT_ID": ("", "99999"),
                "ORT_DISABLE_TEST_RESUME": ("1",),
            }.items():
                for value in values:
                    with self.subTest(key=key, value=value), mock.patch.dict(os.environ, {key: value}):
                        self.assertIsNone(load())

            for key, values in {
                "version": (True, 1, 2.0, "2", 999),
                "attempt": (True, 1.0, "1", 0, 2, 3),
                "passed": (None, {}, [1], [""]),
                "build_artifact_id": (None, 12345, "99999"),
            }.items():
                for value in values:
                    with self.subTest(key=key, value=value):
                        state_file.write_text(json.dumps({**state, key: value}), encoding="utf-8")
                        self.assertIsNone(load())

            for artifact_id in ("", " ", "0", "12345,67890", "unknown"):
                with (
                    self.subTest(artifact_id=artifact_id),
                    mock.patch.dict(os.environ, {"ORT_TEST_BUILD_ARTIFACT_ID": artifact_id}),
                ):
                    test_resume.save_resume_state(state_file, {**state, "build_artifact_id": artifact_id})
                    self.assertIsNone(load())


@mock.patch.dict(os.environ, RESUME_ENV)
class TestStepAndShardResume(unittest.TestCase):
    @mock.patch.dict(os.environ, {"GITHUB_RUN_ID": "22", "GITHUB_SHA": "abc", "GITHUB_RUN_ATTEMPT": "1"})
    def test_multiple_steps_resume_only_on_the_same_build(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "state.json"

            def run(unit, code):
                return test_resume.main(
                    [
                        "run-step",
                        "--job-key",
                        "web",
                        "--state-file",
                        str(path),
                        "--step-id",
                        unit,
                        "--",
                        sys.executable,
                        "-c",
                        f"raise SystemExit({code})",
                    ]
                )

            self.assertEqual(run("first", 0), 0)
            self.assertEqual(run("second", 0), 0)
            self.assertEqual(run("last", 7), 7)
            saved = path.read_bytes()
            self.assertEqual(json.loads(saved)["passed"], ["first", "second"])
            os.environ["GITHUB_RUN_ATTEMPT"] = "2"
            self.assertEqual(run("first", 1), 0)
            self.assertEqual(run("second", 1), 0)
            self.assertEqual(run("last", 8), 8)
            self.assertEqual(json.loads(path.read_bytes())["attempt"], 2)
            for override in (
                {"GITHUB_SHA": "changed"},
                {"GITHUB_RUN_ID": "23"},
                {"ORT_TEST_BUILD_ARTIFACT_ID": "999"},
                {"ORT_TEST_BUILD_ARTIFACT_ID": ""},
                {"ORT_DISABLE_TEST_RESUME": "1"},
            ):
                with self.subTest(override=override), mock.patch.dict(os.environ, override):
                    path.write_bytes(saved)
                    self.assertEqual(run("first", 9), 9)
                    self.assertEqual(json.loads(path.read_bytes())["passed"], [])

    def test_run_ctest_sharded_persists_passing_units_and_reruns_only_failed_shard(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            state_file = d / "state.json"
            calls: list[tuple[list[str], str | None, str | None]] = []

            def fake_run(cmd, *, cwd, env, check, shell=False):
                calls.append((list(cmd), env.get("GTEST_TOTAL_SHARDS"), env.get("GTEST_SHARD_INDEX")))
                return subprocess.CompletedProcess(cmd, 0)

            class _FakePopen:
                def __init__(self, cmd, *, cwd, env, stdout, stderr, text, encoding, errors):
                    self._idx = env.get("GTEST_SHARD_INDEX")
                    calls.append((list(cmd), env.get("GTEST_TOTAL_SHARDS"), self._idx))
                    self.stdout = iter(["[==========] Running 10 tests from 2 test suites.\n"])

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

                def wait(self):
                    if os.environ.get("SHARD2_FAIL") == "1" and self._idx == "2":
                        return 8
                    return 0

            with (
                mock.patch.dict(
                    os.environ,
                    {"GITHUB_RUN_ID": "77", "GITHUB_SHA": "sha77", "GITHUB_RUN_ATTEMPT": "1", "SHARD2_FAIL": "1"},
                    clear=False,
                ),
                mock.patch.object(test_resume.subprocess, "run", side_effect=fake_run),
                mock.patch.object(test_resume.subprocess, "Popen", side_effect=_FakePopen),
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
                self.assertIn("--no-tests=error", calls[i + 1][0])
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
                mock.patch.object(test_resume.subprocess, "Popen", side_effect=_FakePopen),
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
                f"if sys.argv[1] == 'onnxruntime_provider_test':\n"
                f"    if os.environ.get('EMPTY_SHARD1') == '1' and rec['index'] == '1':\n"
                f"        print('[==========] Running 0 tests from 0 test suites.')\n"
                f"        sys.exit(0)\n"
                f"    print('[==========] Running 5 tests from 1 test suite.')\n"
                f"    if rec['index'] == '1' and os.environ.get('FAIL_S1') == '1':\n"
                f"        sys.exit(1)\n",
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

            # Change one identity at a time. Even a previously passing shard must run and expose a new failure.
            previous = state_file.read_bytes()
            for sha, artifact_id, disable in (
                ("new-commit", "12345", ""),
                ("sha88", "67890", ""),
                ("sha88", "", ""),
                ("sha88", "12345", "1"),
            ):
                with (
                    self.subTest(sha=sha, artifact_id=artifact_id, disable=disable),
                    mock.patch.dict(
                        os.environ,
                        {
                            "GITHUB_RUN_ID": "88",
                            "GITHUB_SHA": sha,
                            "GITHUB_RUN_ATTEMPT": "3",
                            "ORT_TEST_BUILD_ARTIFACT_ID": artifact_id,
                            "ORT_DISABLE_TEST_RESUME": disable,
                            "FAIL_S1": "1",
                        },
                    ),
                ):
                    log_file.unlink()
                    state_file.write_bytes(previous)
                    rc = test_resume.run_ctest_sharded(
                        state_file=state_file,
                        job_key="win_webgpu_plugin",
                        ctest_path=CTEST,
                        config="Release",
                        cwd=str(d),
                        shard_count=2,
                    )
                    self.assertNotEqual(rc, 0)
                    runs = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
                    self.assertEqual(runs, recs1)
                    saved = json.loads(state_file.read_text(encoding="utf-8"))
                    self.assertEqual(saved["sha"], sha)
                    self.assertEqual(saved["build_artifact_id"], artifact_id)
                    self.assertNotIn("ctest-onnxruntime_provider_test-shard-1", saved["passed"])

            # Registered target with an empty GoogleTest shard ("0 tests from 0 test suites") must fail
            # and must NOT be recorded as passed.
            empty_state = d / "empty_shard_state.json"
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "90", "GITHUB_SHA": "sha90", "GITHUB_RUN_ATTEMPT": "1", "EMPTY_SHARD1": "1"},
                clear=False,
            ):
                rc_empty = test_resume.run_ctest_sharded(
                    state_file=empty_state,
                    job_key="win_webgpu_plugin",
                    ctest_path=CTEST,
                    config="Release",
                    cwd=str(d),
                    shard_count=2,
                )
            self.assertNotEqual(rc_empty, 0)
            empty_saved = json.loads(empty_state.read_text(encoding="utf-8"))
            self.assertNotIn("ctest-onnxruntime_provider_test-shard-1", empty_saved["passed"])
            self.assertIn("ctest-onnxruntime_provider_test-shard-0", empty_saved["passed"])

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

            # CTest fixture containing ONLY the sharded target must fail `ctest-other` (--no-tests=error)
            # instead of marking `ctest-other` as passed with 0 tests.
            only_provider_dir = d / "only_provider"
            only_provider_dir.mkdir()
            (only_provider_dir / "CTestTestfile.cmake").write_text(
                f'add_test(onnxruntime_provider_test "{py}" "{fb}" "onnxruntime_provider_test")\n',
                encoding="utf-8",
            )
            only_provider_state = only_provider_dir / "state.json"
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "91", "GITHUB_SHA": "sha91", "GITHUB_RUN_ATTEMPT": "1"},
                clear=False,
            ):
                rc_only_provider = test_resume.run_ctest_sharded(
                    state_file=only_provider_state,
                    job_key="win_webgpu_plugin",
                    ctest_path=CTEST,
                    config="Release",
                    cwd=str(only_provider_dir),
                    shard_count=2,
                )
            self.assertNotEqual(rc_only_provider, 0)
            only_saved = json.loads(only_provider_state.read_text(encoding="utf-8"))
            self.assertNotIn("ctest-other", only_saved["passed"])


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

    def test_every_resumable_job_uses_consistent_job_key_and_exposes_disable_override(self):
        for wf_path in (
            ROOT / ".github/workflows/windows_webgpu.yml",
            ROOT / ".github/workflows/windows-web-ci-workflow.yml",
            ROOT / ".github/workflows/macos-ci-build-and-test-workflow.yml",
        ):
            doc = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
            wf_env = doc.get("env") or {}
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
                    job_env = job.get("env") or {}
                    disable_expr = job_env.get("ORT_DISABLE_TEST_RESUME") or wf_env.get("ORT_DISABLE_TEST_RESUME")
                    with self.subTest(workflow=wf_path.name, job=job_id):
                        self.assertTrue(has_restore, f"{job_id} missing restore-test-resume-state")
                        self.assertTrue(has_save, f"{job_id} missing save-test-resume-state")
                        self.assertEqual(len(keys), 1, f"{job_id} has mismatched job_keys: {sorted(keys)}")
                        self.assertEqual(
                            disable_expr,
                            "${{ vars.ORT_DISABLE_TEST_RESUME }}",
                            f"{job_id} must map vars.ORT_DISABLE_TEST_RESUME into env",
                        )

    def test_only_split_jobs_downloading_the_same_build_can_resume(self):
        workflows = ROOT / ".github/workflows"
        jobs = yaml.safe_load((workflows / "windows_webgpu.yml").read_text(encoding="utf-8"))["jobs"]
        for variant in ("", "plugin_", "static_plugin_"):
            with self.subTest(variant=variant):
                job = jobs[f"webgpu_{variant}test_x64_RelWithDebInfo"]
                producer = jobs[job["needs"]]
                upload = next(step for step in producer["steps"] if step.get("id") == "upload")
                self.assertIn("actions/upload-artifact@", upload["uses"])
                download = next(step for step in job["steps"] if "actions/download-artifact@" in step.get("uses", ""))
                self.assertEqual(download["with"]["artifact-ids"], "${{ env.ORT_TEST_BUILD_ARTIFACT_ID }}")
                self.assertIn("env.ORT_TEST_BUILD_ARTIFACT_ID == ''", download["with"]["name"])
                source = job["env"]["ORT_TEST_BUILD_ARTIFACT_ID"]
                self.assertIn(f"needs.{job['needs']}.outputs", source)
                if variant:
                    self.assertIn("outputs.artifact_id", source)
                    self.assertEqual(producer["outputs"]["artifact_id"], "${{ steps.upload.outputs.artifact-id }}")
                    self.assertIn(upload["with"]["name"], download["with"]["name"])
                else:
                    self.assertIn("outputs[matrix.vcpkg_option]", source)
                    for option in job["strategy"]["matrix"]["vcpkg_option"]:
                        self.assertIn(f"matrix.vcpkg_option == '{option}'", producer["outputs"][option])
                        self.assertIn("steps.upload.outputs.artifact-id", producer["outputs"][option])
                    self.assertIn("js/node-tests.tar", upload["with"]["path"])
                    self._check_node_inputs(producer, job)
                    self.assertNotIn("npm test", str(job["steps"]))

        for check, gate in (
            ("webgpu_packaging_tests", "webgpu_build_x64_RelWithDebInfo"),
            ("webgpu_dawn_package_validation", "webgpu_dawn_package_build_x64_RelWithDebInfo"),
        ):
            self.assertIn(check, jobs[gate]["needs"])
            self.assertIn(f"needs.{check}.result", str(jobs[gate]["steps"]))
            self.assertNotIn("--build ", str(jobs[check]["steps"]))

    def _check_node_inputs(self, build, test):
        archive = next(step["run"] for step in build["steps"] if "tar -cf" in step.get("run", ""))
        for path in (
            "js/node/bin",
            "js/node/dist",
            "js/node/lib",
            "js/node/test",
            "js/common/dist",
            "js/test/data/node",
        ):
            self.assertIn(path, archive.split())
        self.assertTrue(any("require('./js/node/lib/backend')" in step.get("run", "") for step in test["steps"]))
        node = next(step for step in test["steps"] if step.get("name") == "Run Node.js tests")
        self.assertEqual(node["run"], "node ../node_modules/mocha/bin/mocha ./test/test-main --timeout=90000")

    def _check_test_job(self, jobs, job_id):
        job = jobs[job_id]
        build = jobs[job["needs"]]
        upload = next(step for step in build["steps"] if step.get("id") == "upload")
        self.assertIn("actions/upload-artifact@", upload["uses"])
        self.assertIn(f"needs.{job['needs']}.outputs", job["env"]["ORT_TEST_BUILD_ARTIFACT_ID"])
        self.assertIn("steps.upload.outputs.artifact-id", str(build["outputs"]))
        download = next(step for step in job["steps"] if "actions/download-artifact@" in step.get("uses", ""))
        self.assertEqual(download["with"]["artifact-ids"], "${{ env.ORT_TEST_BUILD_ARTIFACT_ID }}")
        self.assertIn("env.ORT_TEST_BUILD_ARTIFACT_ID == ''", download["with"]["name"])
        self.assertIn(f"needs.{job['needs']}.result != 'success'", job["steps"][0]["if"])
        self.assertEqual(job["steps"][0]["run"], "exit 1")
        commands = [step.get("run", "") for step in job["steps"]]
        self.assertFalse(any("npm test" in cmd or "build.py --build" in cmd for cmd in commands))
        self.assertIn("npm pkg delete scripts.prepare", str(commands))
        return upload["with"]["path"]

    def test_macos_webgpu_only_splits_native_tests(self):
        jobs = yaml.safe_load(
            (ROOT / ".github/workflows/macos-ci-build-and-test-workflow.yml").read_text(encoding="utf-8")
        )["jobs"]
        self._check_test_job(jobs, "webgpu-test")
        build, test = jobs["build-and-test"], jobs["webgpu-test"]
        self._check_node_inputs(build, test)
        self.assertEqual(build["strategy"], test["strategy"])
        # A dynamic job name can suppress the automatic matrix suffix on required checks.
        suffix = (
            " (${{ matrix.machine }}, ${{ matrix.target }}, ${{ matrix.build_config }}"
            "${{ matrix.xcode_version && format(', {0}', matrix.xcode_version) || '' }})"
        )
        self.assertEqual(build["name"], "${{ inputs.use_webgpu && 'build' || 'build-and-test' }}" + suffix)
        self.assertEqual(test["name"], "build-and-test" + suffix)
        self.assertIn("inputs.use_webgpu", test["if"])
        self.assertIn("!inputs.use_webgpu", build["steps"][-1]["if"])
        self.assertIn(
            "matrix.machine == matrix.target", next(step for step in build["steps"] if step.get("id") == "upload")["if"]
        )
        for step in test["steps"][1:]:
            self.assertIn("matrix.machine == matrix.target", step["if"])
        for required in (
            "update_ctest_path.py",
            "build.py --test --skip_nodejs_tests",
            "test_webgpu_matmul.py",
        ):
            self.assertIn(required, str(test["steps"]))

    def test_wasm_debug_tests_use_prebuilt_programs_and_keep_the_required_check(self):
        jobs = yaml.safe_load(
            (ROOT / ".github/workflows/linux-wasm-ci-build-and-test-workflow.yml").read_text(encoding="utf-8")
        )["jobs"]
        producer = jobs["compile-wasm"]
        consumer = jobs["test-wasm"]
        self.assertEqual(consumer["needs"], "compile-wasm")
        self.assertEqual(consumer["if"], "inputs.build_config == 'Debug'")
        self.assertFalse(consumer["strategy"]["fail-fast"])
        self.assertCountEqual(consumer["strategy"]["matrix"]["runtime"], ["node", "browser"])
        for step in producer["steps"]:
            if "build.py" in step.get("run", ""):
                self.assertIn("--skip_tests", step["run"])
                self.assertNotIn("--test", step["run"].split())
        stage = next(step for step in producer["steps"] if "--wasm_run_tests_in_browser" in step.get("run", ""))
        self.assertNotIn("--build", stage["run"].split())
        self.assertLess(stage["run"].index("node.cmake"), stage["run"].index("--update"))
        self.assertGreater(stage["run"].index("browser.cmake"), stage["run"].index("--update"))
        upload = next(step for step in producer["steps"] if step.get("id") == "upload-tests")
        self.assertEqual(upload["if"], consumer["if"])
        self.assertEqual(producer["outputs"]["test_inputs"], "${{ steps.upload-tests.outputs.artifact-id }}")
        download = next(step for step in consumer["steps"] if "actions/download-artifact@" in step.get("uses", ""))
        self.assertEqual(download["with"]["artifact-ids"], "${{ needs.compile-wasm.outputs.test_inputs }}")
        # The Linux runner cannot install an uncached Node version in its shared tool cache.
        setup_node = next(step for step in consumer["steps"] if "actions/setup-node@" in step.get("uses", ""))
        self.assertEqual(setup_node["if"], "matrix.runtime == 'browser'")
        self.assertEqual(setup_node["with"]["node-version-file"], "build/wasm_inferencing/Debug/browser.version")
        commands = "\n".join(step.get("run", "") for step in consumer["steps"])
        self.assertIn("chmod +x wasm-node", commands)
        self.assertNotIn("build.py", commands)
        self.assertIn("--no-tests=error", commands)
        self.assertIn("update_ctest_path.py", commands)
        for target in ("onnxruntime_test_all", "onnxruntime_provider_test"):
            self.assertIn(target, stage["run"])
            self.assertIn(target, commands)
        gate = jobs["build-wasm"]
        self.assertEqual(gate["if"], "always()")
        self.assertCountEqual(gate["needs"], ["compile-wasm", "test-wasm"])
        self.assertIn(
            "inputs.build_config == 'Debug' && 'success' || 'skipped'", gate["steps"][0]["env"]["EXPECTED_TEST_RESULT"]
        )

    @unittest.skipUnless(BASH, "Bash is required for the Wasm launcher fixture")
    def test_wasm_node_launcher_matches_cmake_selection(self):
        jobs = yaml.safe_load(
            (ROOT / ".github/workflows/linux-wasm-ci-build-and-test-workflow.yml").read_text(encoding="utf-8")
        )["jobs"]
        stage = next(
            s["run"] for s in jobs["compile-wasm"]["steps"] if "--wasm_run_tests_in_browser" in s.get("run", "")
        )
        run = next(s["run"] for s in jobs["test-wasm"]["steps"] if "ctest --build-config" in s.get("run", ""))
        # Exercise the workflow up to browser reconfiguration and CTest invocation.
        stage = stage.split("python ./tools/ci_build/build.py")[0]
        run = run.split("ctest --build-config")[0].replace("${{ matrix.runtime }}", "node")
        fixture = r"""
export GITHUB_WORKSPACE="$PWD" RUNNER_TEMP="$PWD" PATH="$PWD/bin:$PATH"
mkdir -p bin "external sdk" cmake/external/emsdk build/wasm_inferencing/Debug
printf '#!/bin/sh\necho system\n' > bin/node
chmod +x bin/node
printf '#!/bin/sh\necho sdk\n' > cmake/external/emsdk/node
printf '#!/bin/sh\necho external\n' > "external sdk/node"
export EMSDK_NODE="$PWD/cmake/external/emsdk/node"
case "$mode" in
  sdk) launcher="$EMSDK_NODE" ;;
  external) launcher="$PWD/external sdk/node" ;;
  fallback) unset EMSDK_NODE; launcher=node ;;
  *) launcher=node ;;
esac
for target in onnxruntime_test_all onnxruntime_provider_test; do
  for ext in js wasm data; do echo data > "build/wasm_inferencing/Debug/$target.$ext"; done
  if [[ "$mode" == mixed && "$target" == onnxruntime_provider_test ]]; then launcher="$EMSDK_NODE"; fi
  echo "add_test($target \"$launcher\" \"$target.js\")" >> build/wasm_inferencing/Debug/CTestTestfile.cmake
done
"""
        relocate = """
cd "$inputs"
if [[ "$mode" == swapped ]]; then
  echo 'add_test(onnxruntime_test_all "/bin/npm" "test" "--" "--entry=onnxruntime_test_all")' > node.cmake
fi
python() { :; }
"""
        for mode, expected in (
            ("sdk", "sdk"),
            ("external", "external"),
            ("relaxed", "system"),
            ("fallback", "system"),
            ("swapped", None),
            ("mixed", None),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                script = fixture + stage + relocate + run + "\n./wasm-node"
                result = subprocess.run(
                    [BASH, "--noprofile", "--norc", "-ec", script],
                    cwd=td,
                    env={**os.environ, "mode": mode},
                    check=False,
                    capture_output=True,
                    text=True,
                )
                diagnostics = f"{BASH}\nstdout: {result.stdout}\nstderr: {result.stderr}"
                self.assertEqual(result.returncode, 1 if expected is None else 0, diagnostics)
                if mode == "mixed":
                    self.assertIn(
                        "Expected both Wasm tests to use the same Node executable", result.stdout, diagnostics
                    )
                elif mode == "swapped":
                    relocated = Path(td) / "wasm-tests" / "CTestTestfile.cmake"
                    self.assertTrue(relocated.is_file(), diagnostics)
                    self.assertIn('"--entry=onnxruntime_test_all"', relocated.read_text(encoding="utf-8"), diagnostics)
                else:
                    self.assertEqual(result.stdout.strip(), expected, diagnostics)

    def test_browser_suites_have_matching_build_and_execution_conditions(self):
        jobs = yaml.safe_load((ROOT / ".github/workflows/windows-web-ci-workflow.yml").read_text(encoding="utf-8"))[
            "jobs"
        ]
        build = jobs["prepare_onnxruntime_web"]
        prepared = {}
        for step in build["steps"]:
            output = step.get("env", {}).get("ORT_WEB_TEST_PREPARE_DIR")
            if output:
                self.assertIn("-e=chrome", step["run"])
                prepared[Path(output).name] = step.get("if")
        self.assertEqual(len(prepared), 13)
        self.assertEqual({name for name, condition in prepared.items() if condition}, {"wasm-proxy", "webgpu-ep-proxy"})
        for job_id in ("build_onnxruntime_web", "test_onnxruntime_web_webnn"):
            paths = self._check_test_job(jobs, job_id)
            for required in (
                "js/web/test-bundles",
                "js/web/script/run-prebuilt-browser-test.js",
                "js/web/dist/ort-*.wasm",
                "js/web/dist/ort-*.mjs",
                "js/node-tests.tar",
            ):
                self.assertIn(required, paths)
            for step in jobs[job_id]["steps"]:
                command = step.get("run", "")
                if "node script/run-prebuilt-browser-test.js " in command:
                    suite = command.split()[-1]
                    self.assertEqual(step.get("if"), prepared.pop(suite))
                    if suite == "webgpu-ep" or suite.startswith("webnn-"):
                        self.assertNotIn("run-step", command)
                    else:
                        self.assertIn(f"--step-id {suite} ", command)
        self.assertFalse(prepared)
        steps = jobs["build_onnxruntime_web"]["steps"]
        shader = next(i for i, step in enumerate(steps) if "validate-shader-key" in step.get("uses", ""))
        self.assertTrue(steps[shader - 1]["run"].endswith(" webgpu-ep"))
        self.assertIn("Debug", steps[shader]["if"])
        self.assertTrue(any("test:e2e" in step.get("run", "") and "Release" in step["if"] for step in steps))
        # A failure during npm package publication must also preserve passing browser suites.
        self.assertEqual(steps[-1].get("uses"), "./.github/actions/save-test-resume-state")
        self.assertEqual(steps[-1]["if"], "failure()")

    def test_restore_action_validates_download_outcome_and_malformed_state(self):
        action = yaml.safe_load(
            (ROOT / ".github/actions/restore-test-resume-state/action.yml").read_text(encoding="utf-8")
        )
        prev_script = action["runs"]["steps"][0]["run"]
        check_script = action["runs"]["steps"][2]["run"]
        job_key = "webgpu_test_x64_RelWithDebInfo_vcpkg"

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gh_out1 = root / "gh_output1.txt"
            state_file_win = str(root / "resume" / "test-resume-state.json").replace("/", "\\")
            env1 = {
                **os.environ,
                **RESUME_ENV,
                "JOB_KEY": job_key,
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
            self.assertEqual(out1["artifact_name"], f"test-resume-{job_key}-attempt-2")

            staging = Path(out1["staging_dir"])
            state_path = Path(out1["state_file"])

            # A name-only build download must clear stale state without requesting a retry artifact.
            state_path.write_text("stale", encoding="utf-8")
            no_id_output = root / "no_id.txt"
            no_id = subprocess.run(
                [sys.executable, "-c", prev_script],
                env={**env1, "ORT_TEST_BUILD_ARTIFACT_ID": "", "GITHUB_OUTPUT": str(no_id_output)},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(no_id.returncode, 0, no_id.stdout + no_id.stderr)
            self.assertIn("should_download=false", no_id_output.read_text(encoding="utf-8").splitlines())
            self.assertFalse(state_path.exists())

            def _run_check(
                *,
                run_attempt: str,
                download_outcome: str,
                out_name: str,
                run_id: str = "5555",
                sha: str = "abc5555",
            ) -> dict[str, str]:
                gh_out = root / out_name
                env = {
                    **os.environ,
                    **RESUME_ENV,
                    "JOB_KEY": job_key,
                    "RUN_ATTEMPT": run_attempt,
                    "GITHUB_RUN_ID": run_id,
                    "GITHUB_SHA": sha,
                    "STATE_FILE": out1["state_file"],
                    "STAGING_DIR": out1["staging_dir"],
                    "DOWNLOAD_OUTCOME": download_outcome,
                    "ACTION_PATH": (ROOT / ".github/actions/restore-test-resume-state").as_posix(),
                    "GITHUB_OUTPUT": gh_out.as_posix(),
                }
                res = subprocess.run(
                    [sys.executable, "-c", check_script], env=env, capture_output=True, text=True, check=False
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                return dict(
                    line.split("=", 1) for line in gh_out.read_text(encoding="utf-8").splitlines() if "=" in line
                )

            # Valid previous-attempt artifact with matching run_id/sha and DOWNLOAD_OUTCOME=success restores cleanly
            base_valid = {
                "version": test_resume.SCHEMA_VERSION,
                "run_id": "5555",
                "sha": "abc5555",
                "job_key": job_key,
                "build_artifact_id": "12345",
                "attempt": 2,
                "passed": ["ctest-other"],
            }
            valid_payload = json.dumps(base_valid)
            staging.mkdir(parents=True, exist_ok=True)
            (staging / state_path.name).write_text(valid_payload, encoding="utf-8")
            out_ok = _run_check(run_attempt="3", download_outcome="success", out_name="out_ok.txt")
            self.assertEqual(out_ok["restored"], "true")
            self.assertEqual(state_path.read_text(encoding="utf-8"), valid_payload)
            self.assertFalse(staging.exists())

            # Failed download (e.g. digest mismatch after extraction) MUST ignore valid-looking staged JSON
            state_path.unlink()
            staging.mkdir(parents=True, exist_ok=True)
            (staging / state_path.name).write_text(valid_payload, encoding="utf-8")
            out_fail_dl = _run_check(run_attempt="3", download_outcome="failure", out_name="out_fail_dl.txt")
            self.assertEqual(out_fail_dl["restored"], "false")
            self.assertFalse(state_path.exists())
            self.assertFalse(staging.exists())

            # Invalid UTF-8, huge int / deep nesting, missing/mismatched run_id/sha, boolean/float version & attempt,
            # and wrong/older attempt all fail closed without crashing.
            bad_cases: list[tuple[str, str, bytes]] = [
                (
                    "missing_build",
                    "3",
                    json.dumps({k: v for k, v in base_valid.items() if k != "build_artifact_id"}).encode(),
                ),
                ("rebuilt", "3", json.dumps({**base_valid, "build_artifact_id": "67890"}).encode()),
                ("invalid_json", "3", b"{not-json"),
                ("invalid_utf8", "3", b"\xff\xfe\xfd"),
                ("huge_int", "3", ('{"version": ' + ("9" * 5000) + "}").encode("utf-8")),
                ("deep_nesting", "3", (("[" * 5000) + ("]" * 5000)).encode("utf-8")),
                (
                    "missing_run_id_and_sha",
                    "3",
                    json.dumps({k: v for k, v in base_valid.items() if k not in {"run_id", "sha"}}).encode("utf-8"),
                ),
                ("mismatched_run_id", "3", json.dumps({**base_valid, "run_id": "9999"}).encode("utf-8")),
                ("mismatched_sha", "3", json.dumps({**base_valid, "sha": "deadbeef"}).encode("utf-8")),
                ("bool_version", "3", json.dumps({**base_valid, "version": True}).encode("utf-8")),
                ("float_version", "3", json.dumps({**base_valid, "version": 2.0}).encode("utf-8")),
                ("stale_older_attempt", "3", json.dumps({**base_valid, "attempt": 1}).encode("utf-8")),
                ("same_attempt", "3", json.dumps({**base_valid, "attempt": 3}).encode("utf-8")),
                ("bool_attempt", "2", json.dumps({**base_valid, "attempt": True}).encode("utf-8")),
                ("float_attempt", "3", json.dumps({**base_valid, "attempt": 2.0}).encode("utf-8")),
            ]
            for label, attempt_str, raw_bytes in bad_cases:
                with self.subTest(case=label):
                    staging.mkdir(parents=True, exist_ok=True)
                    (staging / state_path.name).write_bytes(raw_bytes)
                    out_bad = _run_check(
                        run_attempt=attempt_str, download_outcome="success", out_name=f"out_{label}.txt"
                    )
                    self.assertEqual(out_bad["restored"], "false")
                    self.assertFalse(state_path.exists())
                    self.assertFalse(staging.exists())


if __name__ == "__main__":
    unittest.main()
