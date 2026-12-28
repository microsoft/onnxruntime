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
import textwrap
import unittest
import unittest.mock as mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "python"))
sys.path.insert(0, str(ROOT / "tools" / "ci_build"))

test_resume = importlib.import_module("test_resume")
build = importlib.import_module("build")
build_args = importlib.import_module("build_args")

CTEST = shutil.which("ctest")
NODE = shutil.which("node")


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
                state["steps"]["s1"] = {"status": "passed"}
                test_resume.save_resume_state(state_file, state)

            # Matching context loads cleanly
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "1001", "GITHUB_SHA": "abc123", "GITHUB_RUN_ATTEMPT": "2"},
                clear=False,
            ):
                loaded = test_resume.load_resume_state(state_file, expected_job_key="webgpu_test")
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded["steps"]["s1"]["status"], "passed")

                # Mismatched job key (including empty expected_job_key vs non-empty stored key) fails closed
                self.assertIsNone(test_resume.load_resume_state(state_file, expected_job_key="other_job"))
                self.assertIsNone(test_resume.load_resume_state(state_file, expected_job_key=""))

            # Mismatched run_id or sha fails closed
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "9999", "GITHUB_SHA": "abc123"},
                clear=False,
            ):
                self.assertIsNone(test_resume.load_resume_state(state_file, expected_job_key="webgpu_test"))

            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "1001", "GITHUB_SHA": "deadbeef"},
                clear=False,
            ):
                self.assertIsNone(test_resume.load_resume_state(state_file, expected_job_key="webgpu_test"))

            # Mismatched attempt (>= current_attempt) fails closed when GITHUB_RUN_ATTEMPT > 1
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "1001", "GITHUB_SHA": "abc123", "GITHUB_RUN_ATTEMPT": "2"},
                clear=False,
            ):
                same_attempt = test_resume.make_empty_state(job_key="webgpu_test")
                same_attempt["steps"]["s1"] = {"status": "passed"}
                same_attempt_file = Path(td) / "same_attempt.json"
                test_resume.save_resume_state(same_attempt_file, same_attempt)
                self.assertIsNone(test_resume.load_resume_state(same_attempt_file, expected_job_key="webgpu_test"))
                # Intra-attempt multi-step calls explicitly opt into `allow_same_attempt=True`.
                self.assertIsNotNone(
                    test_resume.load_resume_state(
                        same_attempt_file, expected_job_key="webgpu_test", allow_same_attempt=True
                    )
                )
                future_attempt = test_resume.make_empty_state(job_key="webgpu_test")
                future_attempt["context"]["attempt"] = 3
                future_attempt_file = Path(td) / "future_attempt.json"
                test_resume.save_resume_state(future_attempt_file, future_attempt)
                self.assertIsNone(
                    test_resume.load_resume_state(
                        future_attempt_file, expected_job_key="webgpu_test", allow_same_attempt=True
                    )
                )

            # Explicit escape hatch disables resume
            with mock.patch.dict(
                os.environ,
                {
                    "GITHUB_RUN_ID": "1001",
                    "GITHUB_SHA": "abc123",
                    "ORT_DISABLE_TEST_RESUME": "1",
                },
                clear=False,
            ):
                self.assertIsNone(test_resume.load_resume_state(state_file, expected_job_key="webgpu_test"))

            # Corrupt JSON fails closed
            state_file.write_text("{not-json", encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "1001", "GITHUB_SHA": "abc123"},
                clear=False,
            ):
                self.assertIsNone(test_resume.load_resume_state(state_file, expected_job_key="webgpu_test"))


class TestGTestXmlAndCTestJunitParsing(unittest.TestCase):
    def test_valid_xml_extracts_only_failed_cases(self):
        with tempfile.TemporaryDirectory() as td:
            xml_file = Path(td) / "results.xml"
            xml_file.write_text(
                textwrap.dedent(
                    """\
                    <?xml version="1.0" encoding="UTF-8"?>
                    <testsuites tests="3" failures="1" errors="0">
                      <testsuite name="WebGpuOpTest" tests="3" failures="1" errors="0">
                        <testcase name="PassA" status="run" result="completed" classname="WebGpuOpTest" />
                        <testcase name="FlakyB" status="run" result="completed" classname="WebGpuOpTest">
                          <failure message="device lost">boom</failure>
                        </testcase>
                        <testcase name="SkippedC" status="notrun" result="suppressed" classname="WebGpuOpTest" />
                      </testsuite>
                    </testsuites>
                    """
                ),
                encoding="utf-8",
            )
            report = test_resume.parse_gtest_xml(xml_file)
            self.assertTrue(report.valid)
            self.assertEqual(report.total_tests, 3)
            self.assertEqual(report.executed_tests, 2)
            self.assertEqual(report.failed_cases, ["WebGpuOpTest.FlakyB"])

    def test_truncated_or_suite_level_failure_xml_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            truncated = Path(td) / "truncated.xml"
            truncated.write_text("<testsuites><testsuite", encoding="utf-8")
            self.assertFalse(test_resume.parse_gtest_xml(truncated).valid)

            # Failure count > failing <testcase> count (e.g., TearDownTestSuite failure alongside a failing case)
            suite_fail = Path(td) / "suite_fail.xml"
            suite_fail.write_text(
                '<testsuites><testsuite name="Suite" tests="2" failures="2" errors="0">'
                '<testcase name="T1" status="run" result="completed" classname="Suite">'
                '<failure message="x">x</failure></testcase>'
                '<testcase name="T2" status="run" result="completed" classname="Suite" />'
                "</testsuite></testsuites>",
                encoding="utf-8",
            )
            self.assertFalse(test_resume.parse_gtest_xml(suite_fail).valid)

            # Root <testsuites failures="2"> exceeding suite failures="1" (e.g. global Environment failure) fails closed
            root_fail = Path(td) / "root_fail.xml"
            root_fail.write_text(
                '<testsuites tests="1" failures="2" errors="0">'
                '<testsuite name="Suite" tests="1" failures="1" errors="0">'
                '<testcase name="T1" status="run" result="completed" classname="Suite">'
                '<failure message="x">x</failure></testcase>'
                "</testsuite></testsuites>",
                encoding="utf-8",
            )
            self.assertFalse(test_resume.parse_gtest_xml(root_fail).valid)

    def test_ctest_junit_classifies_notrun_with_skipped_element_as_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            junit = Path(td) / "ctest.xml"
            junit.write_text(
                textwrap.dedent(
                    """\
                    <?xml version="1.0" encoding="UTF-8"?>
                    <testsuite name="(empty)" tests="3" failures="1" disabled="0" skipped="1">
                      <testcase name="ok_test" classname="ok_test" time="0.1" status="run" />
                      <testcase name="skip_test" classname="skip_test" time="0.1" status="notrun">
                        <skipped message="Skipped" />
                      </testcase>
                      <testcase name="fail_test" classname="fail_test" time="0.1" status="fail">
                        <failure message="Failed" />
                      </testcase>
                    </testsuite>
                    """
                ),
                encoding="utf-8",
            )
            parsed = test_resume.parse_ctest_junit(junit)
            self.assertEqual(parsed, {"ok_test": "passed", "skip_test": "skipped", "fail_test": "failed"})


@unittest.skipUnless(CTEST, "ctest is required for end-to-end CTest resume tests")
class TestCTestResumeEndToEnd(unittest.TestCase):
    def _write_fake_gtest(self, directory: Path) -> Path:
        script = directory / "fake_gtest.py"
        script.write_text(
            textwrap.dedent(
                """\
                import json
                import os
                import sys
                from pathlib import Path

                log_file = Path(os.environ["FAKE_LOG"])
                mode = os.environ.get("FAKE_MODE", "attempt1")
                args = sys.argv[1:]
                xml_path = None
                gtest_filter = None

                for arg in args:
                    if arg.startswith("--gtest_flagfile="):
                        # ORT's GoogleTest builds do not enable Abseil flagfiles; fail loud if ever used.
                        print("ERROR: --gtest_flagfile is unsupported in ORT GoogleTest builds", file=sys.stderr)
                        sys.exit(2)
                    if arg.startswith("--gtest_output=xml:"):
                        xml_path = Path(arg.split(":", 1)[1])
                    elif arg.startswith("--gtest_filter="):
                        gtest_filter = arg.split("=", 1)[1]

                all_cases = [
                    "SuiteA.CasePass",
                    "SuiteA.CaseFlaky1",
                    "SuiteA.CaseFlaky2",
                    "SuiteB.CaseAlsoPass",
                ]
                if gtest_filter:
                    wanted = set(gtest_filter.split(":"))
                    if mode == "zero_match":
                        selected = []
                    else:
                        selected = [c for c in all_cases if c in wanted]
                else:
                    selected = list(all_cases)

                record = {
                    "exe": os.environ["FAKE_NAME"],
                    "selected": selected,
                    "plugin_cfg": os.environ.get("ORT_UNIT_TEST_MAIN_DYNAMIC_PLUGIN_EP_CONFIG_JSON", ""),
                    "force_legacy": os.environ.get("ORT_WEBGPU_EP_FORCE_LEGACY", ""),
                }
                with log_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\\n")

                if not selected:
                    print("[==========] Running 0 tests from 0 test suites.")
                    sys.exit(0)

                if mode == "crash":
                    print("simulated segfault", file=sys.stderr)
                    sys.exit(139)

                fail_set = set()
                if mode == "attempt1_two_fails":
                    fail_set = {"SuiteA.CaseFlaky1", "SuiteA.CaseFlaky2"}
                elif mode == "attempt2_one_fail":
                    fail_set = {"SuiteA.CaseFlaky2"}
                elif mode == "attempt1":
                    fail_set = {"SuiteA.CaseFlaky1"}

                failures = 0
                tc_xml = []
                for case in selected:
                    suite, name = case.split(".", 1)
                    if case in fail_set:
                        failures += 1
                        tc_xml.append(
                            f'<testcase name="{name}" status="run" result="completed" classname="{suite}">'
                            '<failure message="flaky">transient error</failure></testcase>'
                        )
                    else:
                        tc_xml.append(
                            f'<testcase name="{name}" status="run" result="completed" classname="{suite}" />'
                        )

                if xml_path is not None:
                    xml_path.write_text(
                        f'<testsuites tests="{len(selected)}" failures="{failures}" errors="0">'
                        f'<testsuite name="SuiteA" tests="{len(selected)}" failures="{failures}" errors="0">'
                        + "".join(tc_xml)
                        + "</testsuite></testsuites>",
                        encoding="utf-8",
                    )

                sys.exit(1 if failures else 0)
                """
            ),
            encoding="utf-8",
        )
        return script

    def test_multi_attempt_convergence_and_plugin_ep_env_preservation(self):
        """Covers dynamic WebGPU plugin EP env vars, legacy preset --gtest_filter, 0 passed targets, and 3 attempts."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fake_gtest = self._write_fake_gtest(d)
            log_file = d / "invocations.jsonl"
            py = Path(sys.executable).as_posix()
            fg = fake_gtest.as_posix()
            xml_plugin = (d / "onnxruntime_provider_test.RelWithDebInfo.results.xml").as_posix()
            xml_legacy = (d / "onnxruntime_webgpu_legacy_test.RelWithDebInfo.results.xml").as_posix()
            plugin_json = (
                '{\\"ep_library_registration_name\\": \\"WebGPU_PluginEP\\",'
                ' \\"ep_library_path\\": \\"onnxruntime_providers_webgpu.dll\\",'
                ' \\"selected_ep_name\\": \\"WebGpuExecutionProvider\\"}'
            )

            # Mirror cmake/onnxruntime_unittests.cmake plugin EP CTest properties:
            # 1) onnxruntime_provider_test with ORT_UNIT_TEST_MAIN_DYNAMIC_PLUGIN_EP_CONFIG_JSON
            # 2) onnxruntime_webgpu_legacy_test with preset --gtest_filter, plugin JSON, ORT_WEBGPU_EP_FORCE_LEGACY=1,
            #    and FAIL_REGULAR_EXPRESSION "0 tests from 0 test suites"
            (d / "CTestTestfile.cmake").write_text(
                f'add_test(onnxruntime_provider_test "{py}" "{fg}" "--gtest_output=xml:{xml_plugin}")\n'
                f'set_tests_properties(onnxruntime_provider_test PROPERTIES WORKING_DIRECTORY "{d.as_posix()}" '
                f'ENVIRONMENT "FAKE_NAME=provider_test;FAKE_LOG={log_file.as_posix()};'
                f'ORT_UNIT_TEST_MAIN_DYNAMIC_PLUGIN_EP_CONFIG_JSON={plugin_json}")\n'
                f'add_test(onnxruntime_webgpu_legacy_test "{py}" "{fg}" '
                f'"--gtest_filter=SuiteA.CasePass:SuiteA.CaseFlaky1:SuiteA.CaseFlaky2" '
                f'"--gtest_output=xml:{xml_legacy}")\n'
                f'set_tests_properties(onnxruntime_webgpu_legacy_test PROPERTIES WORKING_DIRECTORY "{d.as_posix()}" '
                f'FAIL_REGULAR_EXPRESSION "0 tests from 0 test suites" '
                f'ENVIRONMENT "FAKE_NAME=legacy_test;FAKE_LOG={log_file.as_posix()};'
                f"ORT_UNIT_TEST_MAIN_DYNAMIC_PLUGIN_EP_CONFIG_JSON={plugin_json};"
                f'ORT_WEBGPU_EP_FORCE_LEGACY=1")\n',
                encoding="utf-8",
            )

            # Attempt 1: BOTH targets fail (0 passed targets!) on CaseFlaky1 + CaseFlaky2.
            state1 = test_resume.make_empty_state(job_key="webgpu_plugin_test")
            with mock.patch.dict(os.environ, {"FAKE_MODE": "attempt1_two_fails"}):
                ok1, _ = test_resume.run_ctest_with_resume(
                    ctest_path=CTEST,
                    config="RelWithDebInfo",
                    cwd=str(d),
                    timeout="60",
                    parallel_jobs=1,
                    dll_path=None,
                    prior_state=None,
                    new_state=state1,
                )
            self.assertFalse(ok1)
            cfg1 = state1["ctest"]["RelWithDebInfo"]
            self.assertEqual(cfg1["passed_tests"], [])
            self.assertEqual(
                cfg1["failed_tests"]["onnxruntime_provider_test"]["failed_cases"],
                ["SuiteA.CaseFlaky1", "SuiteA.CaseFlaky2"],
            )
            self.assertEqual(
                cfg1["failed_tests"]["onnxruntime_webgpu_legacy_test"]["failed_cases"],
                ["SuiteA.CaseFlaky1", "SuiteA.CaseFlaky2"],
            )

            # Attempt 2: Even though passed_tests was empty, both targets resume ONLY their 2 failed cases.
            # CaseFlaky1 passes, CaseFlaky2 still fails.
            log_file.unlink()
            state2 = test_resume.make_empty_state(job_key="webgpu_plugin_test")
            with mock.patch.dict(os.environ, {"FAKE_MODE": "attempt2_one_fail"}):
                ok2, _ = test_resume.run_ctest_with_resume(
                    ctest_path=CTEST,
                    config="RelWithDebInfo",
                    cwd=str(d),
                    timeout="60",
                    parallel_jobs=1,
                    dll_path=None,
                    prior_state=state1,
                    new_state=state2,
                )
            self.assertFalse(ok2)
            inv2 = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(inv2), 2)
            for rec in inv2:
                self.assertEqual(rec["selected"], ["SuiteA.CaseFlaky1", "SuiteA.CaseFlaky2"])
                self.assertIn("onnxruntime_providers_webgpu.dll", rec["plugin_cfg"])
            legacy_rec = next(r for r in inv2 if r["exe"] == "legacy_test")
            self.assertEqual(legacy_rec["force_legacy"], "1")

            # Attempt 3: Converges to only CaseFlaky2 and passes.
            log_file.unlink()
            state3 = test_resume.make_empty_state(job_key="webgpu_plugin_test")
            with mock.patch.dict(os.environ, {"FAKE_MODE": "pass"}):
                ok3, summary3 = test_resume.run_ctest_with_resume(
                    ctest_path=CTEST,
                    config="RelWithDebInfo",
                    cwd=str(d),
                    timeout="60",
                    parallel_jobs=1,
                    dll_path=None,
                    prior_state=state2,
                    new_state=state3,
                )
            self.assertTrue(ok3)
            self.assertTrue(summary3)
            inv3 = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["selected"] for r in inv3], [["SuiteA.CaseFlaky2"], ["SuiteA.CaseFlaky2"]])

            # Negative check: zero-match filter must NOT produce a false-green pass.
            state_zero = test_resume.make_empty_state(job_key="webgpu_plugin_test")
            with mock.patch.dict(os.environ, {"FAKE_MODE": "zero_match"}):
                ok_zero, _ = test_resume.run_ctest_with_resume(
                    ctest_path=CTEST,
                    config="RelWithDebInfo",
                    cwd=str(d),
                    timeout="60",
                    parallel_jobs=1,
                    dll_path=None,
                    prior_state=state2,
                    new_state=state_zero,
                )
            self.assertFalse(ok_zero)
            self.assertEqual(
                state_zero["ctest"]["RelWithDebInfo"]["failed_tests"]["onnxruntime_provider_test"]["kind"], "ctest"
            )

    def test_crash_without_xml_falls_back_to_full_target_rerun(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fake_gtest = self._write_fake_gtest(d)
            log_file = d / "invocations.jsonl"
            py = Path(sys.executable).as_posix()
            fg = fake_gtest.as_posix()
            xml_crash = (d / "crash_suite.results.xml").as_posix()

            (d / "CTestTestfile.cmake").write_text(
                f'add_test(crash_suite "{py}" "{fg}" "--gtest_output=xml:{xml_crash}")\n'
                f'set_tests_properties(crash_suite PROPERTIES WORKING_DIRECTORY "{d.as_posix()}" '
                f'ENVIRONMENT "FAKE_NAME=crash_suite;FAKE_LOG={log_file.as_posix()}")\n',
                encoding="utf-8",
            )

            state1 = test_resume.make_empty_state(job_key="webgpu_test")
            with mock.patch.dict(os.environ, {"FAKE_MODE": "crash"}):
                ok1, _ = test_resume.run_ctest_with_resume(
                    ctest_path=CTEST,
                    config="RelWithDebInfo",
                    cwd=str(d),
                    timeout="60",
                    parallel_jobs=1,
                    dll_path=None,
                    prior_state=None,
                    new_state=state1,
                )
            self.assertFalse(ok1)
            self.assertEqual(state1["ctest"]["RelWithDebInfo"]["failed_tests"]["crash_suite"]["kind"], "ctest")

    def test_will_fail_ctest_property_forces_full_ctest_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            py = Path(sys.executable).as_posix()
            (d / "CTestTestfile.cmake").write_text(
                f'add_test(expect_fail "{py}" "-c" "import sys; sys.exit(1)" "--gtest_output=xml:x.xml")\n'
                "set_tests_properties(expect_fail PROPERTIES WILL_FAIL TRUE)\n",
                encoding="utf-8",
            )
            specs = test_resume.query_ctest_specs(CTEST, d, "RelWithDebInfo")
            self.assertEqual(len(specs), 1)
            self.assertIn("WILL_FAIL", specs[0].unsupported_direct_properties)
            self.assertFalse(test_resume._can_use_gtest_filter(specs[0], ["Suite.Case"]))

    def test_targeted_onnx_test_runner_runs_each_case_with_min_floor_and_fail_regex(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fake_runner_py = d / "onnx_test_runner_impl.py"
            seen = d / "seen.jsonl"
            fake_runner_py.write_text(
                textwrap.dedent(
                    f"""\
                    import json, sys
                    from pathlib import Path
                    args = sys.argv[1:]
                    with Path({str(seen)!r}).open("a", encoding="utf-8") as f:
                        f.write(json.dumps(args) + "\\n")
                    min_tests = int(args[args.index("-m") + 1]) if "-m" in args else 0
                    case = args[args.index("-n") + 1] if "-n" in args else ""
                    if case == "add":
                        matched = 5  # multi-opset basename
                    elif case == "missing_model":
                        matched = 0
                    else:
                        matched = 1
                    sys.exit(0 if matched >= min_tests else 1)
                    """
                ),
                encoding="utf-8",
            )
            if os.name == "nt":
                wrapper = d / "onnx_test_runner.cmd"
                wrapper.write_text(f'@echo off\n"{sys.executable}" "{fake_runner_py}" %*\n', encoding="utf-8")
            else:
                wrapper = d / "onnx_test_runner"
                wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake_runner_py}" "$@"\n', encoding="utf-8")
                wrapper.chmod(0o755)
            spec = test_resume.CTestSpec(
                name="onnx_test_node_materialized",
                command=[str(wrapper), "-m", "1500", "corpus_dir"],
                working_directory=str(d),
            )
            ok, _, _ = test_resume._run_targeted_onnx_test_runner(spec, ["add", "mul"], timeout=30, dll_path=None)
            self.assertTrue(ok)
            calls = [json.loads(line) for line in seen.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(calls), 2)
            for argv in calls:
                self.assertEqual(argv[argv.index("-m") + 1], "1")
                self.assertNotIn("1500", argv)

            # Multi-opset match on "add" (5 models) must NOT mask zero-match on "missing_model".
            ok_missing, _, _ = test_resume._run_targeted_onnx_test_runner(
                spec, ["add", "missing_model"], timeout=30, dll_path=None
            )
            self.assertFalse(ok_missing)

    def test_chunk_gtest_filter_cases_respects_max_len(self):
        chunks = test_resume._chunk_gtest_filter_cases(["Suite.CaseA", "Suite.CaseB", "Suite.CaseC"], max_len=24)
        self.assertEqual(chunks, [["Suite.CaseA", "Suite.CaseB"], ["Suite.CaseC"]])

    def test_targeted_gtest_multi_batch_merges_xml_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fake_gtest = self._write_fake_gtest(d)
            log_file = d / "invocations.jsonl"
            xml_out = d / "multi.results.xml"
            spec = test_resume.CTestSpec(
                name="multi_batch_target",
                command=[sys.executable, str(fake_gtest), f"--gtest_output=xml:{xml_out}"],
                working_directory=str(d),
                environment={"FAKE_NAME": "multi", "FAKE_LOG": str(log_file)},
            )

            # Empty failed_cases must fail closed, not return True.
            ok_empty, rem_empty, *_ = test_resume._run_targeted_gtest(spec, [], timeout=30, dll_path=None)
            self.assertFalse(ok_empty)
            self.assertEqual(rem_empty, [])

            # Batch 1 fails on CaseFlaky1, Batch 2 passes on CasePass -> merged XML must retain BOTH counts & failure.
            with mock.patch.dict(os.environ, {"FAKE_MODE": "attempt1"}):
                ok, rem, *_ = test_resume._run_targeted_gtest(
                    spec,
                    ["SuiteA.CaseFlaky1", "SuiteA.CasePass"],
                    timeout=30,
                    dll_path=None,
                    max_filter_len=20,
                )
            self.assertFalse(ok)
            self.assertEqual(rem, ["SuiteA.CaseFlaky1"])
            merged = test_resume.parse_gtest_xml(xml_out)
            self.assertTrue(merged.valid)
            self.assertEqual(merged.total_tests, 2)
            self.assertEqual(merged.executed_cases, {"SuiteA.CaseFlaky1", "SuiteA.CasePass"})
            self.assertEqual(merged.failed_cases, ["SuiteA.CaseFlaky1"])

            # Crash during multi-batch must fail closed with empty remaining list and no stale XML.
            with mock.patch.dict(os.environ, {"FAKE_MODE": "crash"}):
                ok_crash, rem_crash, *_ = test_resume._run_targeted_gtest(
                    spec,
                    ["SuiteA.CaseFlaky1", "SuiteA.CasePass"],
                    timeout=30,
                    dll_path=None,
                    max_filter_len=20,
                )
            self.assertFalse(ok_crash)
            self.assertEqual(rem_crash, [])
            self.assertFalse(xml_out.exists())

    def test_build_env_merges_case_insensitively_on_windows(self):
        with mock.patch.object(test_resume.os, "name", "nt"):
            env = test_resume._build_env(
                {"PATH": "C:\\sys", "FOO": "1"}, {"Path": "C:\\override", "foo": "2"}, "C:\\dll"
            )
            path_keys = [k for k in env if k.lower() == "path"]
            foo_keys = [k for k in env if k.lower() == "foo"]
            self.assertEqual(path_keys, ["PATH"])
            self.assertEqual(foo_keys, ["FOO"])
            self.assertEqual(env["PATH"], "C:\\override")
            self.assertEqual(env["FOO"], "2")

    def test_skipped_ctest_target_not_misclassified_as_failed_when_other_target_fails(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            specs = [
                test_resume.CTestSpec(name="ok_target", command=["ok"], working_directory=str(d)),
                test_resume.CTestSpec(name="skipped_target", command=["skip"], working_directory=str(d)),
                test_resume.CTestSpec(name="failed_target", command=["fail"], working_directory=str(d)),
            ]

            def fake_run(cmd, *, cwd, env, check):
                junit_path = Path(cmd[cmd.index("--output-junit") + 1])
                junit_path.write_text(
                    textwrap.dedent(
                        """\
                        <?xml version="1.0" encoding="UTF-8"?>
                        <testsuite name="(empty)" tests="3" failures="1" skipped="1">
                          <testcase name="ok_target" classname="ok_target" status="run" />
                          <testcase name="skipped_target" classname="skipped_target" status="notrun">
                            <skipped message="Skipped" />
                          </testcase>
                          <testcase name="failed_target" classname="failed_target" status="fail">
                            <failure message="Failed" />
                          </testcase>
                        </testsuite>
                        """
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(cmd, 8)

            new_state = test_resume.make_empty_state(job_key="ctest_skip")
            with (
                mock.patch.object(test_resume, "query_ctest_specs", return_value=specs),
                mock.patch.object(test_resume.subprocess, "run", side_effect=fake_run),
            ):
                passed, _ = test_resume.run_ctest_with_resume(
                    ctest_path="ctest",
                    config="Release",
                    cwd=str(d),
                    timeout="60",
                    parallel_jobs=1,
                    dll_path=None,
                    prior_state=None,
                    new_state=new_state,
                )
            self.assertFalse(passed)
            cfg = new_state["ctest"]["Release"]
            self.assertEqual(cfg["passed_tests"], ["ok_target", "skipped_target"])
            self.assertEqual(list(cfg["failed_tests"].keys()), ["failed_target"])


class TestWebStepResume(unittest.TestCase):
    def test_step_skip_web_case_filter_and_undermatch_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            state_file = d / "state.json"
            fake_runner = d / "fake_web_runner.py"
            seen_args_file = d / "seen_args.json"
            fake_runner.write_text(
                textwrap.dedent(
                    f"""\
                    import json, os, sys
                    from pathlib import Path

                    args = sys.argv[1:]
                    out_path = None
                    filter_path = None
                    for a in args:
                        if a.startswith("--failed-tests-output="):
                            out_path = Path(a.split("=", 1)[1])
                        elif a.startswith("--test-filter-file="):
                            filter_path = Path(a.split("=", 1)[1])

                    filter_data = json.loads(filter_path.read_text(encoding="utf-8")) if filter_path else None
                    Path({str(seen_args_file)!r}).write_text(json.dumps({{"filter": filter_data}}), encoding="utf-8")

                    mode = os.environ["WEB_MODE"]
                    if mode == "fail":
                        out_path.write_text(
                            json.dumps({{
                                "completed": True,
                                "total": 10,
                                "failed": ["#OpTest# - add.jsonc [webgpu]Add - case1", "#OpTest# - mul.jsonc [webgpu]Mul - case2"],
                            }}),
                            encoding="utf-8",
                        )
                        sys.exit(1)
                    if mode == "partial_fail_missing_case2":
                        # Targeted rerun fails on case1 while never executing case2 -> must NOT narrow failed_cases.
                        out_path.write_text(
                            json.dumps({{
                                "completed": True,
                                "total": 1,
                                "failed": ["#OpTest# - add.jsonc [webgpu]Add - case1"],
                                "executed": ["#OpTest# - add.jsonc [webgpu]Add - case1"],
                            }}),
                            encoding="utf-8",
                        )
                        sys.exit(1)
                    if mode == "undermatch_false_green":
                        # Runner exits 0 and reports total=2, but both executions were case1 (case2 missed) -> reject.
                        out_path.write_text(
                            json.dumps({{
                                "completed": True,
                                "total": 2,
                                "failed": [],
                                "executed": ["#OpTest# - add.jsonc [webgpu]Add - case1"],
                            }}),
                            encoding="utf-8",
                        )
                        sys.exit(0)
                    out_path.write_text(
                        json.dumps({{
                            "completed": True,
                            "total": 2,
                            "failed": [],
                            "executed": [
                                "#OpTest# - add.jsonc [webgpu]Add - case1",
                                "#OpTest# - mul.jsonc [webgpu]Mul - case2",
                            ],
                        }}),
                        encoding="utf-8",
                    )
                    sys.exit(0)
                    """
                ),
                encoding="utf-8",
            )

            env_base = {"GITHUB_RUN_ID": "42", "GITHUB_SHA": "sha42", "GITHUB_RUN_ATTEMPT": "1"}
            with mock.patch.dict(os.environ, {**env_base, "WEB_MODE": "pass"}):
                self.assertEqual(
                    test_resume.run_resumable_step(
                        step_id="step-a",
                        state_file=state_file,
                        command=[sys.executable, str(fake_runner)],
                        job_key="web_Debug",
                        mode="web",
                    ),
                    0,
                )

            with mock.patch.dict(os.environ, {**env_base, "WEB_MODE": "fail"}):
                self.assertEqual(
                    test_resume.run_resumable_step(
                        step_id="step-b",
                        state_file=state_file,
                        command=[sys.executable, str(fake_runner)],
                        job_key="web_Debug",
                        mode="web",
                    ),
                    1,
                )

            # Partial failure where case1 fails and case2 was never executed must fail closed (drop narrow filter).
            with mock.patch.dict(
                os.environ,
                {
                    "GITHUB_RUN_ID": "42",
                    "GITHUB_SHA": "sha42",
                    "GITHUB_RUN_ATTEMPT": "2",
                    "WEB_MODE": "partial_fail_missing_case2",
                },
            ):
                rc_partial = test_resume.run_resumable_step(
                    step_id="step-b",
                    state_file=state_file,
                    command=[sys.executable, str(fake_runner)],
                    job_key="web_Debug",
                    mode="web",
                )
                self.assertEqual(rc_partial, 1)
                st_partial = json.loads(state_file.read_text(encoding="utf-8"))
                self.assertEqual(st_partial["steps"]["step-b"], {"status": "failed"})

            # Restore step-b failed_cases and verify under-matched exit-0 run does NOT pass step-b.
            st_restore = json.loads(state_file.read_text(encoding="utf-8"))
            st_restore["steps"]["step-b"] = {
                "status": "failed",
                "failed_cases": [
                    "#OpTest# - add.jsonc [webgpu]Add - case1",
                    "#OpTest# - mul.jsonc [webgpu]Mul - case2",
                ],
            }
            test_resume.save_resume_state(state_file, st_restore)

            # Under-matched exit-0 run must NOT pass step-b.
            with mock.patch.dict(
                os.environ,
                {
                    "GITHUB_RUN_ID": "42",
                    "GITHUB_SHA": "sha42",
                    "GITHUB_RUN_ATTEMPT": "2",
                    "WEB_MODE": "undermatch_false_green",
                },
            ):
                rc_under = test_resume.run_resumable_step(
                    step_id="step-b",
                    state_file=state_file,
                    command=[sys.executable, str(fake_runner)],
                    job_key="web_Debug",
                    mode="web",
                )
                self.assertEqual(rc_under, 1)

            # Restore step-b failed_cases and verify normal pass on attempt 2.
            st = json.loads(state_file.read_text(encoding="utf-8"))
            st["steps"]["step-b"] = {
                "status": "failed",
                "failed_cases": [
                    "#OpTest# - add.jsonc [webgpu]Add - case1",
                    "#OpTest# - mul.jsonc [webgpu]Mul - case2",
                ],
            }
            test_resume.save_resume_state(state_file, st)

            seen_args_file.unlink()
            env_retry = {"GITHUB_RUN_ID": "42", "GITHUB_SHA": "sha42", "GITHUB_RUN_ATTEMPT": "2", "WEB_MODE": "pass"}
            with mock.patch.dict(os.environ, env_retry):
                self.assertEqual(
                    test_resume.run_resumable_step(
                        step_id="step-a",
                        state_file=state_file,
                        command=[sys.executable, str(fake_runner)],
                        job_key="web_Debug",
                        mode="web",
                    ),
                    0,
                )
                self.assertFalse(seen_args_file.exists(), "step-a should have been skipped")

                self.assertEqual(
                    test_resume.run_resumable_step(
                        step_id="step-b",
                        state_file=state_file,
                        command=[sys.executable, str(fake_runner)],
                        job_key="web_Debug",
                        mode="web",
                    ),
                    0,
                )
                recorded = json.loads(seen_args_file.read_text(encoding="utf-8"))
                self.assertEqual(
                    recorded["filter"],
                    {
                        "tests": [
                            "#OpTest# - add.jsonc [webgpu]Add - case1",
                            "#OpTest# - mul.jsonc [webgpu]Mul - case2",
                        ]
                    },
                )

    def test_force_run_if_dependent_step_unpassed(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            state_file = d / "state.json"
            marker = d / "ran.txt"
            with mock.patch.dict(os.environ, {"GITHUB_RUN_ID": "7", "GITHUB_SHA": "s7"}):
                state = test_resume.make_empty_state(job_key="web_Debug")
                state["steps"]["webgpu-ep"] = {"status": "passed"}
                test_resume.save_resume_state(state_file, state)

                rc = test_resume.run_resumable_step(
                    step_id="webgpu-ep",
                    state_file=state_file,
                    command=[
                        sys.executable,
                        "-c",
                        f"from pathlib import Path; Path({str(marker)!r}).write_text('yes')",
                    ],
                    job_key="web_Debug",
                    mode="step",
                    force_run_if_step_unpassed="webgpu-ep-validated",
                )
                self.assertEqual(rc, 0)
                self.assertTrue(marker.is_file(), "must rerun when dependent validator step has not passed")


class TestPytestPybindAndE2EResume(unittest.TestCase):
    def test_pytest_mode_normalizes_rootdir_vs_cwd_and_rejects_runtime_skip_false_green(self):
        """Mirrors ORT layout where pyproject.toml is at repo root while pytest runs from build/<config>."""
        with tempfile.TemporaryDirectory() as td:
            repo_root = Path(td)
            (repo_root / "pyproject.toml").write_text("[tool.pytest.ini_options]\n", encoding="utf-8")
            build_dir = repo_root / "build" / "Debug"
            tf_dir = build_dir / "transformers"
            tf_dir.mkdir(parents=True)
            state_file = repo_root / "state.json"
            log_file = repo_root / "ran.txt"
            test_mod = tf_dir / "test_sample.py"
            test_mod.write_text(
                textwrap.dedent(
                    f"""\
                    import os
                    import pytest
                    from pathlib import Path

                    def _log(name):
                        with Path({str(log_file)!r}).open("a", encoding="utf-8") as f:
                            f.write(name + "\\n")

                    def test_pass_a():
                        _log("test_pass_a")

                    @pytest.mark.parametrize("shape", [1, 2])
                    def test_flaky_b(shape):
                        _log(f"test_flaky_b[{{shape}}]")
                        mode = os.environ.get("FLAKY_MODE")
                        if mode == "fail" and shape == 2:
                            raise AssertionError("transient Metal flake")
                        if mode == "skip_call" and shape == 2:
                            pytest.skip("should not count as verified pass")

                    def test_pass_c():
                        _log("test_pass_c")
                    """
                ),
                encoding="utf-8",
            )

            env1 = {"GITHUB_RUN_ID": "99", "GITHUB_SHA": "sha99", "GITHUB_RUN_ATTEMPT": "1", "FLAKY_MODE": "fail"}
            with mock.patch.dict(os.environ, env1):
                rc1 = test_resume.run_resumable_step(
                    step_id="webgpu-gemv-metal",
                    state_file=state_file,
                    command=[sys.executable, "-m", "pytest", "-v", "transformers/test_sample.py"],
                    job_key="macos_webgpu",
                    cwd=str(build_dir),
                    mode="pytest",
                )
            self.assertEqual(rc1, 1)
            st1 = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(
                st1["steps"]["webgpu-gemv-metal"],
                {"status": "failed", "failed_cases": ["transformers/test_sample.py::test_flaky_b[2]"]},
            )

            # A call-phase pytest.skip() on Attempt 2 must NOT silently pass targeted resume.
            env_skip = {
                "GITHUB_RUN_ID": "99",
                "GITHUB_SHA": "sha99",
                "GITHUB_RUN_ATTEMPT": "2",
                "FLAKY_MODE": "skip_call",
            }
            with mock.patch.dict(os.environ, env_skip):
                rc_skip = test_resume.run_resumable_step(
                    step_id="webgpu-gemv-metal",
                    state_file=state_file,
                    command=[sys.executable, "-m", "pytest", "-v", "transformers/test_sample.py"],
                    job_key="macos_webgpu",
                    cwd=str(build_dir),
                    mode="pytest",
                )
            self.assertEqual(rc_skip, 1)

            # Restore failed state and verify real pass reruns ONLY test_flaky_b[2] from build/Debug cwd,
            # even when arbitrary space-separated pytest flags (e.g. `--basetemp`, `-r`) are present.
            test_resume.save_resume_state(state_file, st1)
            log_file.unlink()
            env2 = {"GITHUB_RUN_ID": "99", "GITHUB_SHA": "sha99", "GITHUB_RUN_ATTEMPT": "2", "FLAKY_MODE": "pass"}
            with mock.patch.dict(os.environ, env2):
                rc2 = test_resume.run_resumable_step(
                    step_id="webgpu-gemv-metal",
                    state_file=state_file,
                    command=[
                        sys.executable,
                        "-m",
                        "pytest",
                        "-v",
                        "-r",
                        "a",
                        "--basetemp",
                        str(repo_root / "ptmp"),
                        "transformers/test_sample.py",
                    ],
                    job_key="macos_webgpu",
                    cwd=str(build_dir),
                    mode="pytest",
                )
            self.assertEqual(rc2, 0)
            self.assertEqual(log_file.read_text(encoding="utf-8").splitlines(), ["test_flaky_b[2]"])
            st2 = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(st2["steps"]["webgpu-gemv-metal"], {"status": "passed"})

    def test_pybind_step_skips_passed_and_reruns_failed_script(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            marker_a = d / "a.log"
            marker_b = d / "b.log"
            script_a = d / "t_a.py"
            script_b = d / "t_b.py"
            script_a.write_text(
                f"from pathlib import Path\nPath({str(marker_a)!r}).write_text('ran')\n", encoding="utf-8"
            )
            script_b.write_text(
                f"import os, sys\nfrom pathlib import Path\n"
                f"Path({str(marker_b)!r}).write_text('ran')\n"
                f"sys.exit(1 if os.environ.get('FAIL_B') == '1' else 0)\n",
                encoding="utf-8",
            )

            state1 = test_resume.make_empty_state(job_key="mac_leg")
            with mock.patch.dict(os.environ, {"FAIL_B": "1"}):
                ok_a1 = test_resume.run_pybind_step_with_resume(
                    config="Release",
                    step_id="test_a",
                    cmd=[sys.executable, str(script_a)],
                    cwd=str(d),
                    prior_state=None,
                    new_state=state1,
                )
                ok_b1 = test_resume.run_pybind_step_with_resume(
                    config="Release",
                    step_id="test_b",
                    cmd=[sys.executable, str(script_b)],
                    cwd=str(d),
                    prior_state=None,
                    new_state=state1,
                )
            self.assertTrue(ok_a1)
            self.assertFalse(ok_b1)

            marker_a.unlink()
            marker_b.unlink()
            state2 = test_resume.make_empty_state(job_key="mac_leg")
            with mock.patch.dict(os.environ, {"FAIL_B": "0"}):
                ok_a2 = test_resume.run_pybind_step_with_resume(
                    config="Release",
                    step_id="test_a",
                    cmd=[sys.executable, str(script_a)],
                    cwd=str(d),
                    prior_state=state1,
                    new_state=state2,
                )
                ok_b2 = test_resume.run_pybind_step_with_resume(
                    config="Release",
                    step_id="test_b",
                    cmd=[sys.executable, str(script_b)],
                    cwd=str(d),
                    prior_state=state1,
                    new_state=state2,
                )
            self.assertTrue(ok_a2)
            self.assertTrue(ok_b2)
            self.assertFalse(marker_a.exists(), "passed pybind step test_a should have been skipped")
            self.assertTrue(marker_b.exists(), "failed pybind step test_b should have been rerun")

    def test_e2e_mode_persists_passed_cases_and_skips_them_on_resume(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            state_file = d / "state.json"
            ran_file = d / "ran.jsonl"
            fake_e2e = d / "fake_e2e.py"
            fake_e2e.write_text(
                textwrap.dedent(
                    f"""\
                    import json, os, sys
                    from pathlib import Path
                    st_path = next(Path(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("--resume-state-file="))
                    passed = set(json.loads(st_path.read_text(encoding="utf-8")).get("passed", []))
                    for key in ("exports", "node:c1", "browser:c2"):
                        if key in passed:
                            continue
                        with Path({str(ran_file)!r}).open("a", encoding="utf-8") as f:
                            f.write(key + "\\n")
                        if key == "node:c1" and os.environ.get("E2E_ATTEMPT") == "1":
                            sys.exit(1)
                        passed.add(key)
                        st_path.write_text(json.dumps({{"passed": sorted(passed)}}), encoding="utf-8")
                    sys.exit(0)
                    """
                ),
                encoding="utf-8",
            )
            env1 = {"GITHUB_RUN_ID": "77", "GITHUB_SHA": "sha77", "GITHUB_RUN_ATTEMPT": "1", "E2E_ATTEMPT": "1"}
            with mock.patch.dict(os.environ, env1):
                rc1 = test_resume.run_resumable_step(
                    step_id="e2e",
                    state_file=state_file,
                    command=[sys.executable, str(fake_e2e)],
                    job_key="web_Release",
                    mode="e2e",
                )
            self.assertEqual(rc1, 1)
            st1 = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(st1["steps"]["e2e"], {"status": "failed", "passed_cases": ["exports"]})

            ran_file.unlink()
            env2 = {"GITHUB_RUN_ID": "77", "GITHUB_SHA": "sha77", "GITHUB_RUN_ATTEMPT": "2", "E2E_ATTEMPT": "2"}
            with mock.patch.dict(os.environ, env2):
                rc2 = test_resume.run_resumable_step(
                    step_id="e2e",
                    state_file=state_file,
                    command=[sys.executable, str(fake_e2e)],
                    job_key="web_Release",
                    mode="e2e",
                )
            self.assertEqual(rc2, 0)
            self.assertEqual(ran_file.read_text(encoding="utf-8").splitlines(), ["node:c1", "browser:c2"])


class TestNodeJsMochaResume(unittest.TestCase):
    @unittest.skipUnless(NODE, "node required to test Mocha preload filter")
    def test_mocha_preload_handles_regex_and_shell_metacharacters(self):
        """Verifies preload in temp dir resolves mocha from cwd, filters exact titles, and records executed titles."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            preload = d / "preload.cjs"
            filter_file = d / "filter.json"
            report_file = d / "report.json"
            test_file = d / "sample.spec.cjs"
            test_resume._write_mocha_resume_preload(preload)

            tricky_title = "Suite (a|b) %PATH% & [c+d] case.1"
            filter_file.write_text(json.dumps({"tests": [tricky_title]}), encoding="utf-8")
            test_file.write_text(
                textwrap.dedent(
                    """\
                    describe('Suite (a|b) %PATH% & [c+d]', () => {
                      it('case.1', () => {});
                      it('caseX1', () => { throw new Error('should not run'); });
                    });
                    """
                ),
                encoding="utf-8",
            )

            script = textwrap.dedent(
                f"""\
                require({json.dumps(str(preload))});
                const Mocha = require('mocha');
                const mocha = new Mocha({{ reporter: 'spec' }});
                mocha.addFile({json.dumps(str(test_file))});
                mocha.run((failures) => process.exit(failures ? 1 : 0));
                """
            )
            env = {
                **os.environ,
                "ORT_MOCHA_FILTER_FILE": str(filter_file),
                "ORT_MOCHA_FAILURE_REPORT": str(report_file),
            }
            res = subprocess.run([NODE, "-e", script], env=env, capture_output=True, text=True, check=False)
            if res.returncode != 0 and "Cannot find module 'mocha'" in res.stderr:
                if os.environ.get("ORT_REQUIRE_JS_RESUME_TESTS") == "1":
                    self.fail(f"mocha required when ORT_REQUIRE_JS_RESUME_TESTS=1:\n{res.stderr}")
                self.skipTest("mocha not installed in NODE_PATH")
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            report = json.loads(report_file.read_text(encoding="utf-8"))
            self.assertEqual(
                report,
                {
                    "completed": True,
                    "total": 1,
                    "failed": [],
                    "executedOrder": [tricky_title],
                    "failureMessages": {},
                    "executed": [tricky_title],
                },
            )

    def test_nodejs_fallback_full_run_preserves_failure_capture(self):
        """When targeted Mocha rerun misses expected titles, fallback full run still captures failures."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            prior_state = test_resume.make_empty_state(job_key="mac_leg")
            prior_state["nodejs"] = {"status": "failed", "failed_cases": ["Suite OldCase"]}
            new_state = test_resume.make_empty_state(job_key="mac_leg")
            calls: list[tuple[list[str], dict[str, str]]] = []

            def fake_run(cmd, *, cwd, env, check):
                calls.append((list(cmd), dict(env)))
                report_path = Path(env["ORT_MOCHA_FAILURE_REPORT"])
                if len(calls) == 1:
                    # Targeted rerun returns exit 0 but executed 0 cases (under-matched filter).
                    report_path.write_text(
                        json.dumps({"completed": True, "total": 0, "failed": [], "executed": []}),
                        encoding="utf-8",
                    )
                    return subprocess.CompletedProcess(cmd, 0)
                # Fallback full run must drop ORT_MOCHA_FILTER_FILE while keeping ORT_MOCHA_FAILURE_REPORT.
                self.assertNotIn("ORT_MOCHA_FILTER_FILE", env)
                self.assertIn("--require", cmd)
                report_path.write_text(
                    json.dumps(
                        {
                            "completed": True,
                            "total": 2,
                            "failed": ["Suite NewFail"],
                            "executedOrder": ["Suite Pass", "Suite NewFail"],
                            "failureMessages": {"Suite NewFail": "AssertionError: boom"},
                        }
                    ),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(cmd, 1)

            with mock.patch.object(test_resume.subprocess, "run", side_effect=fake_run):
                ok, _ = test_resume.run_nodejs_tests_with_resume(
                    nodejs_binding_dir=str(d), prior_state=prior_state, new_state=new_state
                )
            self.assertFalse(ok)
            self.assertEqual(len(calls), 2)
            self.assertEqual(new_state["nodejs"]["failed_cases"], ["Suite NewFail"])


class TestBuildPyResumeIntegration(unittest.TestCase):
    def test_build_args_accepts_resume_flags(self):
        with (
            mock.patch.object(
                sys,
                "argv",
                [
                    "build.py",
                    "--build_dir",
                    "build",
                    "--test",
                    "--test_resume_state_file",
                    "state.json",
                    "--test_resume_job_key",
                    "webgpu_leg",
                ],
            ),
            mock.patch.object(build_args, "is_windows", return_value=True),
            mock.patch.object(build_args, "is_linux", return_value=False),
            mock.patch.object(build_args, "is_macOS", return_value=False),
            mock.patch.object(build_args.platform, "machine", return_value="AMD64"),
        ):
            args = build_args.parse_arguments()
        self.assertEqual(args.test_resume_state_file, "state.json")
        self.assertEqual(args.test_resume_job_key, "webgpu_leg")

    def test_build_main_preserves_prior_sections_and_saves_state_on_ctest_failure(self):
        with tempfile.TemporaryDirectory() as td:
            state_file = Path(td) / "resume.json"
            with mock.patch.dict(
                os.environ,
                {"GITHUB_RUN_ID": "2001", "GITHUB_SHA": "sha2001", "GITHUB_RUN_ATTEMPT": "1"},
                clear=False,
            ):
                prior = test_resume.make_empty_state(job_key="webgpu_leg")
                prior["nodejs"] = {"status": "passed"}
                prior["ctest"]["Debug"] = {"all_tests": ["d1"], "passed_tests": ["d1"], "failed_tests": {}}
                test_resume.save_resume_state(state_file, prior)

            with (
                mock.patch.dict(
                    os.environ,
                    {"GITHUB_RUN_ID": "2001", "GITHUB_SHA": "sha2001", "GITHUB_RUN_ATTEMPT": "2"},
                    clear=False,
                ),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "build.py",
                        "--build_dir",
                        td,
                        "--config",
                        "RelWithDebInfo",
                        "--test",
                        "--test_resume_state_file",
                        str(state_file),
                        "--test_resume_job_key",
                        "webgpu_leg",
                    ],
                ),
                mock.patch.object(build_args, "is_windows", return_value=True),
                mock.patch.object(build_args, "is_linux", return_value=False),
                mock.patch.object(build_args, "is_macOS", return_value=False),
                mock.patch.object(build_args.platform, "machine", return_value="AMD64"),
            ):
                args = build_args.parse_arguments()

                def fake_ctest_resume(**kwargs):
                    kwargs["new_state"]["ctest"]["RelWithDebInfo"] = {
                        "all_tests": ["t1"],
                        "passed_tests": [],
                        "failed_tests": {"t1": {"kind": "gtest", "failed_cases": ["S.C"]}},
                    }
                    return False, []

                with (
                    mock.patch.object(build, "parse_arguments", return_value=args),
                    mock.patch.object(build, "is_windows", return_value=True),
                    mock.patch.object(build, "is_linux", return_value=False),
                    mock.patch.object(build, "is_macOS", return_value=False),
                    mock.patch.object(build, "resolve_executable_path", return_value="ctest"),
                    mock.patch.object(build, "run_ctest_with_resume", side_effect=fake_ctest_resume),
                    mock.patch("sys.stdout"),
                    self.assertRaises(build.BuildError),
                ):
                    build.main()

            self.assertTrue(state_file.is_file())
            saved = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["context"]["job_key"], "webgpu_leg")
            self.assertEqual(saved["nodejs"], {"status": "passed"})
            self.assertEqual(saved["ctest"]["Debug"]["passed_tests"], ["d1"])
            self.assertEqual(
                saved["ctest"]["RelWithDebInfo"]["failed_tests"]["t1"]["failed_cases"],
                ["S.C"],
            )


class TestWorkflowAndActionWiring(unittest.TestCase):
    def test_workflows_and_actions_parse_as_valid_yaml(self):
        import yaml  # noqa: PLC0415

        files = [
            ROOT / ".github/actions/linux-web-init-and-check/action.yml",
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
        import yaml  # noqa: PLC0415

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
                    for m in re.finditer(r'(?:--job-key|--test_resume_job_key)\s+"([^"]+)"', run_text):
                        keys.add(m.group(1).strip())
                if has_restore or has_save or keys:
                    with self.subTest(workflow=wf_path.name, job=job_id):
                        self.assertTrue(has_restore, f"{job_id} missing restore-test-resume-state")
                        self.assertTrue(has_save, f"{job_id} missing save-test-resume-state")
                        self.assertEqual(len(keys), 1, f"{job_id} has mismatched job_keys: {sorted(keys)}")

    def test_non_webgpu_jobs_do_not_enable_test_resume(self):
        import yaml  # noqa: PLC0415

        # macOS workflow serves CPU/CoreML/XNNPACK/WebGPU: resume steps must stay gated on `inputs.use_webgpu`.
        mac_doc = yaml.safe_load(
            (ROOT / ".github/workflows/macos-ci-build-and-test-workflow.yml").read_text(encoding="utf-8")
        )
        for step in mac_doc["jobs"]["build-and-test"]["steps"]:
            uses = step.get("uses", "")
            if uses in {"./.github/actions/restore-test-resume-state", "./.github/actions/save-test-resume-state"}:
                self.assertIn("inputs.use_webgpu", step.get("if", ""))
            run_text = step.get("run", "") or ""
            if "--test_resume_state_file" in run_text:
                self.assertIn("inputs.use_webgpu", run_text)

        # Windows Web CI WebNN job must not enable WebGPU test resume.
        web_doc = yaml.safe_load((ROOT / ".github/workflows/windows-web-ci-workflow.yml").read_text(encoding="utf-8"))
        webnn_steps = web_doc["jobs"]["test_onnxruntime_web_webnn"]["steps"]
        for step in webnn_steps:
            self.assertNotIn("test-resume", step.get("uses", ""))
            self.assertNotIn("test_resume.py", step.get("run", "") or "")

    def test_restore_action_selects_latest_available_prior_attempt(self):
        import yaml  # noqa: PLC0415

        action = yaml.safe_load(
            (ROOT / ".github/actions/restore-test-resume-state/action.yml").read_text(encoding="utf-8")
        )
        prev_script = action["runs"]["steps"][0]["run"]
        check_script = action["runs"]["steps"][2]["run"]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gh_out1 = root / "gh_output1.txt"
            # Pass Windows-style backslashes to verify normalization.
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
                [sys.executable, "-c", prev_script],
                env=env1,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res1.returncode, 0, res1.stdout + res1.stderr)
            out1 = dict(line.split("=", 1) for line in gh_out1.read_text(encoding="utf-8").splitlines() if "=" in line)
            self.assertEqual(out1["should_download"], "true")
            self.assertEqual(out1["artifact_pattern"], "test-resume-webgpu_test_x64_RelWithDebInfo_vcpkg-attempt-*")

            # Simulate attempt-2 missing (e.g., setup failure on attempt 2) while attempt-1 exists in a named subdir
            # (multi-artifact download layout).
            staging = Path(out1["staging_dir"])
            attempt1_dir = staging / "test-resume-webgpu_test_x64_RelWithDebInfo_vcpkg-attempt-1"
            attempt1_dir.mkdir(parents=True, exist_ok=True)
            attempt1_payload = json.dumps({"schema_version": 1, "context": {"attempt": 1}, "from": "attempt1"})
            (attempt1_dir / "test-resume-state.json").write_text(attempt1_payload, encoding="utf-8")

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
                [sys.executable, "-c", check_script],
                env=env2,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res2.returncode, 0, res2.stdout + res2.stderr)
            out2 = dict(line.split("=", 1) for line in gh_out2.read_text(encoding="utf-8").splitlines() if "=" in line)
            self.assertEqual(out2["restored"], "true")
            self.assertEqual(Path(out1["state_file"]).read_text(encoding="utf-8"), attempt1_payload)

            # Also verify single-artifact flat layout (actions/download-artifact@v8 places file directly under
            # staging_dir/test-resume-state.json when only 1 artifact matches `pattern`).
            Path(out1["state_file"]).unlink()
            staging.mkdir(parents=True, exist_ok=True)
            single_flat_payload = json.dumps({"schema_version": 1, "context": {"attempt": 1}, "from": "single-flat"})
            (staging / "test-resume-state.json").write_text(single_flat_payload, encoding="utf-8")
            gh_out3 = root / "gh_output3.txt"
            env3 = {**env2, "RUN_ATTEMPT": "2", "GITHUB_OUTPUT": gh_out3.as_posix()}
            res3 = subprocess.run(
                [sys.executable, "-c", check_script],
                env=env3,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res3.returncode, 0, res3.stdout + res3.stderr)
            out3 = dict(line.split("=", 1) for line in gh_out3.read_text(encoding="utf-8").splitlines() if "=" in line)
            self.assertEqual(out3["restored"], "true")
            self.assertEqual(Path(out1["state_file"]).read_text(encoding="utf-8"), single_flat_payload)

            # Flat-layout fallback must reject a same-attempt (or future-attempt) state file.
            Path(out1["state_file"]).unlink()
            staging.mkdir(parents=True, exist_ok=True)
            stale_payload = json.dumps({"schema_version": 1, "context": {"attempt": 2}, "from": "same-attempt"})
            (staging / "test-resume-state.json").write_text(stale_payload, encoding="utf-8")
            gh_out4 = root / "gh_output4.txt"
            env4 = {**env2, "RUN_ATTEMPT": "2", "GITHUB_OUTPUT": gh_out4.as_posix()}
            res4 = subprocess.run(
                [sys.executable, "-c", check_script],
                env=env4,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res4.returncode, 0, res4.stdout + res4.stderr)
            out4 = dict(line.split("=", 1) for line in gh_out4.read_text(encoding="utf-8").splitlines() if "=" in line)
            self.assertEqual(out4["restored"], "false")
            self.assertFalse(Path(out1["state_file"]).exists())

    @unittest.skipUnless(NODE, "node required to validate karma.conf.js")
    def test_karma_conf_reporter_and_filter_loading(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            filter_file = d / "filter.json"
            out_file = d / "out.json"
            # Include duplicate entry to verify deduplication of expectedFilterCount
            filter_file.write_text(
                json.dumps({"tests": ["Suite [a+b] (1) case.1", "Suite [a+b] (1) case.1", "Suite [a+b] (1) case.2"]}),
                encoding="utf-8",
            )
            script = textwrap.dedent(
                f"""\
                process.argv = [
                  'node', 'karma',
                  '--failed-tests-output={out_file.as_posix()}',
                  '--test-filter-file={filter_file.as_posix()}'
                ];
                const confFactory = require({json.dumps((ROOT / "js/web/karma.conf.js").as_posix())});
                let captured;
                confFactory({{ set(cfg) {{ captured = cfg; }} }});
                if (!Array.isArray(captured.client.args) || captured.client.args[0] !== '--grep') {{
                  throw new Error('expected client.args = [--grep, pattern]');
                }}
                const re = new RegExp(captured.client.args[1]);
                if (!re.test('Suite [a+b] (1) case.1')) throw new Error('escaped grep did not match exact title');
                if (re.test('Suite [a+b] (1) caseX1')) throw new Error('escaped grep matched unescaped wildcard');
                const plugin = captured.plugins.find((p) => p && p['reporter:ort-failed-tests']);
                const ReporterCtor = plugin['reporter:ort-failed-tests'][1];
                // Duplicate execution of case.1 (total=2) while missing case.2 must still fail (exact title check).
                const reporter = new ReporterCtor(() => {{}});
                reporter.onSpecComplete(null, {{ suite: ['Suite [a+b] (1)'], description: 'case.1', success: true, skipped: false }});
                reporter.onSpecComplete(null, {{ suite: ['Suite [a+b] (1)'], description: 'case.1', success: true, skipped: false }});
                const results = {{ exitCode: 0, disconnected: false, error: false }};
                reporter.onRunComplete([], results);
                let exitArg;
                reporter.onExit((code) => {{ exitArg = code; }});
                if (results.exitCode !== 1 || exitArg !== 1) {{
                  throw new Error('expected exitCode=1 and done(1) when expected title was missed');
                }}
                """
            )
            res = subprocess.run(
                [NODE, "-e", script], cwd=str(ROOT / "js/web"), capture_output=True, text=True, check=False
            )
            if res.returncode != 0 and "Cannot find module 'minimist'" in res.stderr:
                if os.environ.get("ORT_REQUIRE_JS_RESUME_TESTS") == "1":
                    self.fail(f"minimist required when ORT_REQUIRE_JS_RESUME_TESTS=1:\n{res.stderr}")
                self.skipTest("js/web node_modules not installed in this checkout")
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            report = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(
                report,
                {
                    "completed": True,
                    "total": 2,
                    "failed": [],
                    "executedOrder": ["Suite [a+b] (1) case.1"],
                    "failureMessages": {},
                    "executed": ["Suite [a+b] (1) case.1"],
                },
            )

    def test_classify_gpu_poison_failures_oom_and_device_lost(self):
        order = [f"S.Case{i}" for i in range(10)]

        # Non-poison failure: returns unchanged failed list and empty reason.
        cases, reason = test_resume.classify_gpu_poison_failures(
            ["S.Case7"], {"S.Case7": "Expected 1.0, got 2.0"}, order
        )
        self.assertEqual(cases, ["S.Case7"])
        self.assertEqual(reason, "")

        # OOM failure: fails closed to full rerun (None).
        cases, reason = test_resume.classify_gpu_poison_failures(
            ["S.Case7"],
            {"S.Case7": "D3D12 failed with E_OUTOFMEMORY while allocating buffer"},
            order,
        )
        self.assertIsNone(cases)
        self.assertIn("OOM", reason)

        # Localized device lost: expands with K=5 preceding cases in original execution order.
        cases, reason = test_resume.classify_gpu_poison_failures(
            ["S.Case7"],
            {"S.Case7": "WebGPU device lost (DXGI_ERROR_DEVICE_HUNG)"},
            order,
        )
        self.assertEqual(cases, ["S.Case2", "S.Case3", "S.Case4", "S.Case5", "S.Case6", "S.Case7"])
        self.assertIn("suspect", reason)

        # Device lost near start of suite clamps window to index 0.
        cases, reason = test_resume.classify_gpu_poison_failures(
            ["S.Case1"],
            {"S.Case1": "WebGL context lost during test"},
            order,
        )
        self.assertEqual(cases, ["S.Case0", "S.Case1"])
        self.assertIn("suspect", reason)

        # Cascading device-lost failures (>= cascade_limit) fail closed to full rerun.
        cascading = [f"S.Case{i}" for i in range(10)]
        msgs = dict.fromkeys(cascading, "WebGPU device lost")
        cases, reason = test_resume.classify_gpu_poison_failures(cascading, msgs, order)
        self.assertIsNone(cases)
        self.assertIn("cascading", reason)

        # Device lost without execution order fails closed to full rerun.
        cases, reason = test_resume.classify_gpu_poison_failures(["S.Case7"], {"S.Case7": "VK_ERROR_DEVICE_LOST"}, [])
        self.assertIsNone(cases)
        self.assertIn("execution order", reason)

        # Device lost recurring during a targeted rerun fails closed to full rerun.
        cases, reason = test_resume.classify_gpu_poison_failures(
            ["S.Case7"],
            {"S.Case7": "WebGPU device became unhealthy during test S.Case7: WebGPU device error(1)"},
            ["S.Case2", "S.Case3", "S.Case7"],
            is_targeted_rerun=True,
        )
        self.assertIsNone(cases)
        self.assertIn("targeted rerun", reason)

        # Mixed non-lost + lost failures preserve original execution order across all retained cases.
        cases, reason = test_resume.classify_gpu_poison_failures(
            ["S.Case1", "S.Case7"],
            {"S.Case1": "Expected 1, got 2", "S.Case7": "WebGPU device became unhealthy during test S.Case7"},
            order,
            suspect_window=2,
        )
        self.assertEqual(cases, ["S.Case1", "S.Case5", "S.Case6", "S.Case7"])
        self.assertIn("suspect", reason)

        # Deterministic validation errors (without device loss/unhealthy) do not trigger poison expansion.
        cases, reason = test_resume.classify_gpu_poison_failures(
            ["S.Case7"],
            {"S.Case7": "WebGPU device error(1): Validation error in WGSL"},
            order,
        )
        self.assertEqual(cases, ["S.Case7"])
        self.assertEqual(reason, "")

    def test_gtest_xml_poison_classification_expands_suspects_and_falls_back_on_oom(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            xml_lost = d / "lost.xml"
            xml_lost.write_text(
                textwrap.dedent(
                    """\
                    <?xml version="1.0" encoding="UTF-8"?>
                    <testsuites tests="4" failures="1" errors="0">
                      <testsuite name="OpTest" tests="4" failures="1" errors="0">
                        <testcase name="CaseA" status="run" result="completed" classname="OpTest" />
                        <testcase name="CaseB" status="run" result="completed" classname="OpTest" />
                        <testcase name="CaseC" status="run" result="completed" classname="OpTest" />
                        <testcase name="CaseD" status="run" result="completed" classname="OpTest">
                          <failure message="WebGPU device lost">DXGI_ERROR_DEVICE_REMOVED</failure>
                        </testcase>
                      </testsuite>
                    </testsuites>
                    """
                ),
                encoding="utf-8",
            )
            report = test_resume.parse_gtest_xml(xml_lost)
            self.assertTrue(report.valid)
            self.assertEqual(report.executed_order, ["OpTest.CaseA", "OpTest.CaseB", "OpTest.CaseC", "OpTest.CaseD"])
            retry_cases, reason = test_resume.classify_gpu_poison_failures(
                report.failed_cases, report.failure_messages, report.executed_order, suspect_window=2
            )
            self.assertEqual(retry_cases, ["OpTest.CaseB", "OpTest.CaseC", "OpTest.CaseD"])
            self.assertIn("suspect", reason)

            xml_oom = d / "oom.xml"
            xml_oom.write_text(
                textwrap.dedent(
                    """\
                    <?xml version="1.0" encoding="UTF-8"?>
                    <testsuites tests="2" failures="1" errors="0">
                      <testsuite name="OpTest" tests="2" failures="1" errors="0">
                        <testcase name="CaseA" status="run" result="completed" classname="OpTest" />
                        <testcase name="CaseB" status="run" result="completed" classname="OpTest">
                          <failure message="VK_ERROR_OUT_OF_DEVICE_MEMORY">out of memory</failure>
                        </testcase>
                      </testsuite>
                    </testsuites>
                    """
                ),
                encoding="utf-8",
            )
            oom_report = test_resume.parse_gtest_xml(xml_oom)
            retry_cases, reason = test_resume.classify_gpu_poison_failures(
                oom_report.failed_cases, oom_report.failure_messages, oom_report.executed_order
            )
            self.assertIsNone(retry_cases)
            self.assertIn("OOM", reason)

    def test_run_resumable_step_web_poison_expansion_and_oom_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            state_file = d / "state.json"
            fake_runner = d / "fake_web_runner.py"
            fake_runner.write_text(
                textwrap.dedent(
                    """\
                    import json, os, sys
                    from pathlib import Path
                    out = None
                    for a in sys.argv[1:]:
                        if a.startswith("--failed-tests-output="):
                            out = Path(a.split("=", 1)[1])
                    mode = os.environ["FAKE_MODE"]
                    if mode == "device_lost":
                        payload = {
                            "completed": True,
                            "total": 4,
                            "failed": ["Suite Case3"],
                            "executedOrder": ["Suite Case0", "Suite Case1", "Suite Case2", "Suite Case3"],
                            "failureMessages": {"Suite Case3": "Error: WebGPU device lost during test (unknown)"},
                        }
                    else:
                        payload = {
                            "completed": True,
                            "total": 2,
                            "failed": ["Suite Case1"],
                            "executedOrder": ["Suite Case0", "Suite Case1"],
                            "failureMessages": {"Suite Case1": "Error: Out of device memory"},
                        }
                    out.write_text(json.dumps(payload), encoding="utf-8")
                    sys.exit(1)
                    """
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"FAKE_MODE": "device_lost", "GITHUB_RUN_ID": "9", "GITHUB_SHA": "abc"}):
                rc = test_resume.run_resumable_step(
                    step_id="webgpu_tests",
                    state_file=state_file,
                    command=[sys.executable, str(fake_runner)],
                    job_key="web-ci",
                    mode="web",
                )
            self.assertEqual(rc, 1)
            state = json.loads(state_file.read_text(encoding="utf-8"))
            step_state = state["steps"]["webgpu_tests"]
            # Device lost expands retry list to include preceding executed cases in order.
            self.assertEqual(
                step_state["failed_cases"],
                ["Suite Case0", "Suite Case1", "Suite Case2", "Suite Case3"],
            )
            self.assertIn("suspect", step_state["reason"])

            # OOM falls back to full rerun (no failed_cases stored).
            state_file2 = d / "state_oom.json"
            with mock.patch.dict(os.environ, {"FAKE_MODE": "oom", "GITHUB_RUN_ID": "9", "GITHUB_SHA": "abc"}):
                rc = test_resume.run_resumable_step(
                    step_id="webgpu_tests",
                    state_file=state_file2,
                    command=[sys.executable, str(fake_runner)],
                    job_key="web-ci",
                    mode="web",
                )
            self.assertEqual(rc, 1)
            state2 = json.loads(state_file2.read_text(encoding="utf-8"))
            self.assertNotIn("failed_cases", state2["steps"]["webgpu_tests"])
            self.assertIn("OOM", state2["steps"]["webgpu_tests"]["reason"])

    def test_pytest_resume_plugin_poison_classification(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            test_file = d / "test_gpu_poison.py"
            test_file.write_text(
                textwrap.dedent(
                    """\
                    def test_01_setup():
                        assert True

                    def test_02_culprit():
                        assert True

                    def test_03_victim_lost():
                        raise RuntimeError("WebGPU device lost (DXGI_ERROR_DEVICE_HUNG)")
                    """
                ),
                encoding="utf-8",
            )
            state_file = d / "state.json"
            with mock.patch.dict(os.environ, {"GITHUB_RUN_ID": "10", "GITHUB_SHA": "def"}):
                rc = test_resume.run_resumable_step(
                    step_id="pytest_gpu",
                    state_file=state_file,
                    command=[sys.executable, "-m", "pytest", "-o", "addopts=", str(test_file)],
                    job_key="mac-webgpu",
                    cwd=str(d),
                    mode="pytest",
                )
            self.assertEqual(rc, 1)
            state = json.loads(state_file.read_text(encoding="utf-8"))
            step_state = state["steps"]["pytest_gpu"]
            self.assertEqual(
                step_state["failed_cases"],
                [
                    "test_gpu_poison.py::test_01_setup",
                    "test_gpu_poison.py::test_02_culprit",
                    "test_gpu_poison.py::test_03_victim_lost",
                ],
            )
            self.assertIn("suspect", step_state["reason"])


if __name__ == "__main__":
    unittest.main()
