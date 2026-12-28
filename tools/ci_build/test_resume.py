# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Cross-attempt CI test resume state, CTest/GTest targeted rerun, and step runner.

This module enables GitHub Actions test jobs (and local `build.py --test` runs)
to persist per-attempt failure state and, on a subsequent rerun of the same
workflow run (`GITHUB_RUN_ID` + `GITHUB_SHA`), skip already-passed steps/suites
and rerun only the failed CTest targets, GoogleTest cases, `onnx_test_runner`
cases, or Mocha tests.

All resume decisions are fail-closed: any missing, corrupt, mismatched, or
incomplete state automatically falls back to a full run.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
_DISABLE_ENV_VAR = "ORT_DISABLE_TEST_RESUME"
_ZERO_GTEST_MATCH_RE = re.compile(r"Running\s+0\s+tests\s+from\s+0\s+test\s+(?:suites|cases)")
_ONNX_TEST_RUNNER_FAIL_RE = re.compile(r"^test\s+(.+?)\s+failed,\s+please fix it\s*$", re.MULTILINE)
_GTEST_OUTPUT_PREFIX = "--gtest_output=xml:"
_GTEST_FILTER_PREFIX = "--gtest_filter="
# Poison / cross-test contamination signatures (Chromium / Dawn GPU testing pattern):
# - OOM failures often stem from cumulative VRAM leaks/fragmentation across many prior tests
#   -> fail closed to full target/step rerun so we never false-green by retrying only the victim.
# - Device/context lost failures often stem from an immediately preceding test (async TDR / fault)
#   -> expand retry set with a preceding suspect window run in the same process, or fall back to
#   full target/step rerun if cascading failures exceed the threshold.
_GPU_OOM_RE = re.compile(
    r"E_OUTOFMEMORY|VK_ERROR_OUT_OF_DEVICE_MEMORY|VK_ERROR_OUT_OF_HOST_MEMORY|"
    r"out of (?:device |video |gpu )?memory|gpu oom|cudaErrorMemoryAllocation",
    re.IGNORECASE,
)
_GPU_DEVICE_LOST_RE = re.compile(
    r"device(?:\s+is)?\s+lost|DeviceLost|\[Device\]\s+is\s+lost|VK_ERROR_DEVICE_LOST|"
    r"DXGI_ERROR_DEVICE_(?:REMOVED|HUNG|RESET)|context\s+lost|webglcontextlost|"
    r"WebGPU\s+device\s+(?:lost|became\s+unhealthy)|GPU\s+process\s+crashed",
    re.IGNORECASE,
)
_DEFAULT_POISON_SUSPECT_WINDOW = 5
_MAX_POISON_CASCADE_FAILURES = 10
_UNSUPPORTED_DIRECT_CTEST_PROPERTIES = frozenset(
    {
        "DEPENDS",
        "ENVIRONMENT_MODIFICATION",
        "FIXTURES_REQUIRED",
        "FIXTURES_SETUP",
        "PASS_REGULAR_EXPRESSION",
        "SKIP_REGULAR_EXPRESSION",
        "SKIP_RETURN_CODE",
        "WILL_FAIL",
    }
)


def is_resume_disabled() -> bool:
    val = os.environ.get(_DISABLE_ENV_VAR, "").strip().lower()
    return val in {"1", "true", "yes", "on"}


def _default_context() -> dict[str, Any]:
    attempt_raw = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    try:
        attempt = int(attempt_raw)
    except ValueError:
        attempt = 1
    return {
        "run_id": os.environ.get("GITHUB_RUN_ID", ""),
        "sha": os.environ.get("GITHUB_SHA", ""),
        "attempt": attempt,
        "job_key": "",
    }


def make_empty_state(job_key: str = "") -> dict[str, Any]:
    ctx = _default_context()
    ctx["job_key"] = job_key
    return {
        "schema_version": SCHEMA_VERSION,
        "context": ctx,
        "ctest": {},
        "pybind": {},
        "nodejs": {},
        "steps": {},
    }


def load_resume_state(
    state_path: str | Path | None,
    *,
    expected_job_key: str = "",
    expected_run_id: str | None = None,
    expected_sha: str | None = None,
    allow_same_attempt: bool = False,
) -> dict[str, Any] | None:
    """Load and validate a resume state file.

    Returns None (fail-closed -> full run) if resume is disabled, the file is
    missing/unreadable/invalid JSON, the schema version differs, the persisted
    `(run_id, sha, job_key)` context does not match the current run, or (when
    running in GitHub Actions with `GITHUB_RUN_ATTEMPT > 1`) the persisted
    `context.attempt` fails the attempt-ordering check (`< current_attempt` by
    default, or `<= current_attempt` when `allow_same_attempt=True` for
    intra-attempt multi-step updates in the same job).
    """
    if is_resume_disabled() or not state_path:
        return None
    path = Path(state_path)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        return None

    ctx = data.get("context")
    if not isinstance(ctx, dict):
        return None

    run_id = os.environ.get("GITHUB_RUN_ID", "") if expected_run_id is None else expected_run_id
    sha = os.environ.get("GITHUB_SHA", "") if expected_sha is None else expected_sha
    # In GitHub Actions, enforce strict binding to the same workflow run and commit.
    if run_id and ctx.get("run_id") != run_id:
        return None
    if sha and ctx.get("sha") != sha:
        return None
    if (ctx.get("job_key") or "") != expected_job_key:
        return None

    raw_attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "").strip()
    try:
        current_attempt = int(raw_attempt) if raw_attempt else None
    except ValueError:
        current_attempt = None

    if current_attempt is not None and current_attempt > 1:
        stored_attempt = ctx.get("attempt")
        if not isinstance(stored_attempt, int) or isinstance(stored_attempt, bool) or stored_attempt < 1:
            return None
        if allow_same_attempt:
            if stored_attempt > current_attempt:
                return None
        elif stored_attempt >= current_attempt:
            return None

    return data


def save_resume_state(state_path: str | Path, state: dict[str, Any]) -> None:
    """Atomically write resume state JSON to disk."""
    path = Path(state_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def append_github_summary(lines: list[str]) -> None:
    """Append Markdown lines to GITHUB_STEP_SUMMARY when running in GitHub Actions."""
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path or not lines:
        return
    with contextlib.suppress(OSError), open(summary_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# GoogleTest XML & CTest metadata parsing
# ---------------------------------------------------------------------------


@dataclass
class GTestXmlReport:
    """Parsed summary of a GoogleTest JUnit XML report."""

    valid: bool
    total_tests: int = 0
    executed_tests: int = 0
    executed_cases: set[str] = field(default_factory=set)
    executed_order: list[str] = field(default_factory=list)
    failed_cases: list[str] = field(default_factory=list)
    failure_messages: dict[str, str] = field(default_factory=dict)
    error_reason: str = ""


def classify_gpu_poison_failures(
    failed_cases: list[str],
    failure_messages: dict[str, str],
    executed_order: list[str],
    *,
    suspect_window: int = _DEFAULT_POISON_SUSPECT_WINDOW,
    cascade_limit: int = _MAX_POISON_CASCADE_FAILURES,
    is_targeted_rerun: bool = False,
) -> tuple[list[str] | None, str]:
    """Adjust the retry list when failures exhibit GPU cross-test contamination signatures.

    Returns `(adjusted_cases_or_None_for_full_rerun, reason)`:
      - Cumulative OOM signature -> `(None, "...")` (fail closed to full target/step rerun).
      - Device/context lost during a targeted rerun -> `(None, "...")` (fail closed to full rerun
        so we never loop indefinitely on an incomplete suspect window).
      - Device/context lost with cascading failures (>= `cascade_limit`) -> `(None, "...")`.
      - Device/context lost with localized failures -> include up to `suspect_window`
        immediately preceding executed cases in original execution order so the culprit
        and victim rerun together in the same process/browser. If order metadata is absent,
        fail closed to `(None, "...")`.
      - Normal non-poison failures -> `(failed_cases, "")`.
    """
    unique_failed = list(dict.fromkeys(failed_cases))
    oom_cases: list[str] = []
    lost_cases: list[str] = []
    for case in unique_failed:
        msg = failure_messages.get(case, "")
        if _GPU_OOM_RE.search(msg):
            oom_cases.append(case)
        elif _GPU_DEVICE_LOST_RE.search(msg):
            lost_cases.append(case)

    if oom_cases:
        return (
            None,
            f"OOM failure detected in {oom_cases[0]!r}; falling back to full rerun to catch cumulative leaks",
        )

    if not lost_cases:
        return unique_failed, ""

    if is_targeted_rerun:
        return (
            None,
            f"device/context lost recurred during targeted rerun ({lost_cases[0]!r}); falling back to full rerun",
        )

    if len(unique_failed) >= cascade_limit:
        return (
            None,
            f"cascading device/context lost ({len(unique_failed)} failures starting at {lost_cases[0]!r}); "
            "falling back to full rerun",
        )

    if not executed_order:
        return (
            None,
            f"device/context lost in {lost_cases[0]!r} without execution order; falling back to full rerun",
        )

    index_by_case = {case: idx for idx, case in enumerate(executed_order)}
    expanded_indices: set[int] = set()
    for case in lost_cases:
        pos = index_by_case.get(case)
        if pos is None:
            return (
                None,
                f"device/context lost case {case!r} missing from execution order; falling back to full rerun",
            )
        start = max(0, pos - max(0, suspect_window))
        for idx in range(start, pos + 1):
            expanded_indices.add(idx)

    # Include all other failed cases at their original execution positions to preserve order.
    unindexed_failed: list[str] = []
    for case in unique_failed:
        pos = index_by_case.get(case)
        if pos is not None:
            expanded_indices.add(pos)
        elif case not in unindexed_failed:
            unindexed_failed.append(case)

    expanded: list[str] = [executed_order[idx] for idx in sorted(expanded_indices)]
    expanded.extend(unindexed_failed)

    added_suspects = len(expanded) - len(unique_failed)
    reason = (
        f"device/context lost in {lost_cases[0]!r}; expanded retry with {added_suspects} preceding "
        f"suspect case(s) (window={suspect_window}) to detect cross-test contamination"
    )
    return expanded, reason


def parse_gtest_xml(xml_path: Path) -> GTestXmlReport:
    """Parse a GoogleTest XML report and extract executed and failed `Suite.Case` identifiers.

    Fail-closed: returns `valid=False` if the file is missing, truncated,
    unparseable, has malformed counts, or if root/suite failure/error counts
    exceed the `<testcase>` elements carrying `<failure>`/`<error>` children
    (e.g., global Environment or SetUpTestSuite/TearDownTestSuite failure).
    """
    if not xml_path.is_file():
        return GTestXmlReport(valid=False, error_reason=f"missing XML report: {xml_path}")
    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError) as exc:
        return GTestXmlReport(valid=False, error_reason=f"invalid XML report {xml_path}: {exc}")

    if root.tag == "testsuites":
        suites = root.findall("testsuite")
    elif root.tag == "testsuite":
        suites = [root]
    else:
        return GTestXmlReport(valid=False, error_reason=f"unexpected root tag <{root.tag}>")

    total_tests = 0
    executed_tests = 0
    executed_cases: set[str] = set()
    executed_order: list[str] = []
    reported_failures = 0
    reported_errors = 0
    failed_cases: list[str] = []
    failure_messages: dict[str, str] = {}
    seen: set[str] = set()

    for suite in suites:
        suite_name = suite.get("name")
        try:
            s_tests = int(suite.get("tests", ""))
            s_failures = int(suite.get("failures", "0"))
            s_errors = int(suite.get("errors", "0"))
        except ValueError:
            return GTestXmlReport(valid=False, error_reason=f"invalid integer counts in suite {suite_name!r}")
        if s_tests < 0 or s_failures < 0 or s_errors < 0:
            return GTestXmlReport(valid=False, error_reason=f"negative counts in suite {suite_name!r}")

        total_tests += s_tests
        reported_failures += s_failures
        reported_errors += s_errors

        suite_failed_elements = 0
        for tc in suite.findall("testcase"):
            tc_name = tc.get("name")
            tc_class = tc.get("classname") or suite_name
            status = tc.get("status", "run")
            result = tc.get("result", "completed")
            if status == "run" and result != "suppressed":
                executed_tests += 1
                if tc_class and tc_name:
                    full_exec = f"{tc_class}.{tc_name}"
                    if full_exec not in executed_cases:
                        executed_cases.add(full_exec)
                        executed_order.append(full_exec)
            fail_elems = [*tc.findall("failure"), *tc.findall("error")]
            has_failure = bool(fail_elems)
            if has_failure:
                suite_failed_elements += 1
                if not tc_class or not tc_name:
                    return GTestXmlReport(valid=False, error_reason="testcase missing classname or name")
                full_name = f"{tc_class}.{tc_name}"
                msg_parts = [
                    part for elem in fail_elems for part in (elem.get("message") or "", elem.text or "") if part
                ]
                if msg_parts:
                    joined = "\n".join(msg_parts)
                    existing_msg = failure_messages.get(full_name, "")
                    failure_messages[full_name] = f"{existing_msg}\n{joined}" if existing_msg else joined
                if full_name not in seen:
                    seen.add(full_name)
                    failed_cases.append(full_name)

        if suite_failed_elements < (s_failures + s_errors):
            return GTestXmlReport(
                valid=False,
                error_reason=(
                    f"suite {suite_name!r} reported {s_failures + s_errors} failure(s)/error(s) "
                    f"but only {suite_failed_elements} failing <testcase> element(s)"
                ),
            )

    if root.tag == "testsuites":
        for attr, suite_sum in (("failures", reported_failures), ("errors", reported_errors)):
            raw = root.get(attr)
            if raw is not None:
                try:
                    root_val = int(raw)
                except ValueError:
                    return GTestXmlReport(valid=False, error_reason=f"invalid root {attr} count {raw!r}")
                if root_val < 0 or root_val > suite_sum:
                    return GTestXmlReport(
                        valid=False,
                        error_reason=f"root {attr}={root_val} exceeds suite total {suite_sum}",
                    )

    if (reported_failures + reported_errors) > 0 and not failed_cases:
        return GTestXmlReport(valid=False, error_reason="report indicates failures but no failing cases extracted")

    return GTestXmlReport(
        valid=True,
        total_tests=total_tests,
        executed_tests=executed_tests,
        executed_cases=executed_cases,
        executed_order=executed_order,
        failed_cases=failed_cases,
        failure_messages=failure_messages,
    )


def parse_ctest_junit(junit_path: Path) -> dict[str, str]:
    """Parse `ctest --output-junit` XML and return `{test_name: status}` ('passed'|'failed'|'skipped')."""
    results: dict[str, str] = {}
    if not junit_path.is_file():
        return results
    try:
        root = ET.parse(junit_path).getroot()
    except (ET.ParseError, OSError):
        return results

    suites = root.findall("testsuite") if root.tag == "testsuites" else ([root] if root.tag == "testsuite" else [])
    for suite in suites:
        for tc in suite.findall("testcase"):
            name = tc.get("name")
            if not name:
                continue
            status = (tc.get("status") or "").lower()
            # Check explicit <failure>/<error> first, then <skipped> BEFORE status=="notrun",
            # because CTest emits status="notrun" together with <skipped/> for skipped tests.
            if tc.find("failure") is not None or tc.find("error") is not None or status == "fail":
                results[name] = "failed"
            elif tc.find("skipped") is not None or status in {"disabled", "skipped"}:
                results[name] = "skipped"
            elif status == "notrun":
                results[name] = "failed"
            else:
                results[name] = "passed"
    return results


@dataclass
class CTestSpec:
    name: str
    command: list[str]
    working_directory: str
    environment: dict[str, str] = field(default_factory=dict)
    timeout: float | None = None
    fail_regexes: list[str] = field(default_factory=list)
    run_serial: bool = False
    unsupported_direct_properties: list[str] = field(default_factory=list)

    def gtest_xml_path(self) -> Path | None:
        for arg in self.command[1:]:
            if arg.startswith(_GTEST_OUTPUT_PREFIX):
                raw = arg[len(_GTEST_OUTPUT_PREFIX) :]
                p = Path(raw)
                if not p.is_absolute():
                    p = Path(self.working_directory) / p
                return p
        return None

    def is_onnx_test_runner(self) -> bool:
        if not self.command:
            return False
        exe_stem = Path(self.command[0]).stem.lower()
        return exe_stem == "onnx_test_runner"


def query_ctest_specs(ctest_path: str, build_dir: str | Path, config: str) -> list[CTestSpec]:
    """Query CTest test definitions via `ctest --show-only=json-v1`."""
    cmd = [ctest_path, "--build-config", config, "--show-only=json-v1"]
    proc = subprocess.run(cmd, cwd=str(build_dir), capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout)
    specs: list[CTestSpec] = []
    for item in payload.get("tests", []):
        props: dict[str, Any] = {}
        for prop in item.get("properties", []):
            props[prop["name"]] = prop.get("value")
        env_map: dict[str, str] = {}
        for entry in props.get("ENVIRONMENT", []) or []:
            if "=" in entry:
                k, v = entry.split("=", 1)
                env_map[k] = v
        workdir = props.get("WORKING_DIRECTORY") or str(build_dir)
        timeout = props.get("TIMEOUT")
        timeout_val = float(timeout) if isinstance(timeout, (int, float)) else None
        fail_regexes = list(props.get("FAIL_REGULAR_EXPRESSION") or [])
        unsupported = sorted(
            name
            for name in _UNSUPPORTED_DIRECT_CTEST_PROPERTIES
            if name in props and props[name] not in (None, False, "", [])
        )
        specs.append(
            CTestSpec(
                name=item["name"],
                command=list(item.get("command", [])),
                working_directory=workdir,
                environment=env_map,
                timeout=timeout_val,
                fail_regexes=fail_regexes,
                run_serial=bool(props.get("RUN_SERIAL", False)),
                unsupported_direct_properties=unsupported,
            )
        )
    return specs


def extract_failed_onnx_test_runner_cases(output: str) -> list[str]:
    """Extract failed test case names from `onnx_test_runner` stderr/stdout."""
    cases: list[str] = []
    seen: set[str] = set()
    for match in _ONNX_TEST_RUNNER_FAIL_RE.finditer(output):
        name = match.group(1).strip()
        if name and name not in seen:
            seen.add(name)
            cases.append(name)
    return cases


def _has_unsafe_gtest_filter_chars(case_name: str) -> bool:
    # GoogleTest filter syntax uses ':', '-', '*', '?', and newlines as delimiters/wildcards.
    return any(ch in case_name for ch in (":", "-", "*", "?", "\n", "\r"))


def _extract_existing_gtest_filters(command: list[str]) -> list[str]:
    filters: list[str] = []
    expect_value = False
    for arg in command[1:]:
        if expect_value:
            filters.append(arg)
            expect_value = False
        elif arg == "--gtest_filter":
            expect_value = True
        elif arg.startswith(_GTEST_FILTER_PREFIX):
            filters.append(arg[len(_GTEST_FILTER_PREFIX) :])
    return filters


def _can_use_gtest_filter(spec: CTestSpec, failed_cases: list[str]) -> bool:
    if not failed_cases or not spec.command or spec.unsupported_direct_properties:
        return False
    # If CTest sets GTEST_FILTER in environment or passes a meta-wrapper like CUDA_EP_Unittest.All
    # (which invokes an inner GTest runner in a dlopen'd module), fall back to full CTest rerun.
    if "GTEST_FILTER" in spec.environment:
        return False
    for fval in _extract_existing_gtest_filters(spec.command):
        if "CUDA_EP_Unittest.All" in fval:
            return False
    return not any(_has_unsafe_gtest_filter_chars(c) for c in failed_cases)


def _chunk_gtest_filter_cases(cases: list[str], max_len: int = 16000) -> list[list[str]]:
    """Split cases into batches whose `:`-joined `--gtest_filter` string fits within `max_len`."""
    chunks: list[list[str]] = []
    current: list[str] = []
    current_len = 0
    for case in cases:
        added = len(case) if not current else len(case) + 1
        if current and current_len + added > max_len:
            chunks.append(current)
            current = [case]
            current_len = len(case)
        else:
            current.append(case)
            current_len += added
    if current:
        chunks.append(current)
    return chunks


def _can_use_onnx_runner_filter(spec: CTestSpec, failed_cases: list[str]) -> bool:
    if not failed_cases or not spec.command or not spec.is_onnx_test_runner():
        return False
    return not spec.unsupported_direct_properties


def _strip_gtest_filter_args(command: list[str]) -> list[str]:
    result = [command[0]]
    skip_next = False
    for arg in command[1:]:
        if skip_next:
            skip_next = False
            continue
        if arg == "--gtest_filter":
            skip_next = True
            continue
        if arg.startswith(_GTEST_FILTER_PREFIX):
            continue
        result.append(arg)
    return result


def _strip_gtest_output_args(command: list[str]) -> list[str]:
    result = [command[0]]
    skip_next = False
    for arg in command[1:]:
        if skip_next:
            skip_next = False
            continue
        if arg == "--gtest_output":
            skip_next = True
            continue
        if arg.startswith(_GTEST_OUTPUT_PREFIX):
            continue
        result.append(arg)
    return result


def _merge_gtest_xml_reports(batch_xml_paths: list[Path], output_path: Path) -> None:
    """Merge per-batch GoogleTest XML files into a single combined `<testsuites>` XML report."""
    merged_root = ET.Element("testsuites")
    totals = {"tests": 0, "failures": 0, "errors": 0, "disabled": 0, "skipped": 0}
    for path in batch_xml_paths:
        root = ET.parse(path).getroot()
        suites = root.findall("testsuite") if root.tag == "testsuites" else [root]
        for suite in suites:
            for key in totals:
                raw = suite.get(key)
                if raw is not None:
                    with contextlib.suppress(ValueError):
                        totals[key] += int(raw)
            merged_root.append(suite)
    for key, val in totals.items():
        merged_root.set(key, str(val))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    ET.ElementTree(merged_root).write(tmp_path, encoding="utf-8", xml_declaration=True)
    os.replace(tmp_path, output_path)


def _strip_onnx_runner_min_tests_arg(command: list[str]) -> list[str]:
    """Remove any existing `-m <min_tests>` so targeted rerun can set `-m 1` per case."""
    result = [command[0]]
    skip_next = False
    for arg in command[1:]:
        if skip_next:
            skip_next = False
            continue
        if arg == "-m":
            skip_next = True
            continue
        if arg.startswith("-m") and len(arg) > 2 and arg[2:].isdigit():
            continue
        result.append(arg)
    return result


def _build_env(base_env: dict[str, str], extra_env: dict[str, str], dll_path: str | None) -> dict[str, str]:
    env = dict(base_env)
    if os.name == "nt":
        # Merge case-insensitively on Windows so e.g. CTest's `Path=...` updates `PATH`
        # instead of creating duplicate case-variant keys in CreateProcess's env block.
        lower_to_key = {k.lower(): k for k in env}
        if dll_path:
            path_key = lower_to_key.get("path", "PATH")
            existing = env.get(path_key, "")
            env[path_key] = f"{dll_path}{os.pathsep}{existing}" if existing else dll_path
            lower_to_key["path"] = path_key
        for k, v in extra_env.items():
            existing_key = lower_to_key.get(k.lower())
            if existing_key is not None and existing_key != k:
                env[existing_key] = v
            else:
                env[k] = v
                lower_to_key[k.lower()] = k
    else:
        if dll_path:
            existing = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{dll_path}{os.pathsep}{existing}" if existing else dll_path
        env.update(extra_env)
    return env


def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate a timed-out subprocess and its descendants (e.g., death-test grandchildren)."""
    if os.name == "nt":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=15,
                check=False,
            )
    else:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        proc.kill()


def _run_streaming_subprocess(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    timeout: float | None,
    match_patterns: list[tuple[re.Pattern[str], bool]],
) -> tuple[int | None, dict[int, list[str]], bool]:
    """Run subprocess while streaming output live to stdout and matching patterns incrementally.

    `match_patterns` is a list of `(compiled_regex, collect_all_lines)`. When
    `collect_all_lines` is False, at most one matching line is stored (bounded memory).
    Returns `(returncode_or_None_on_timeout, {pattern_index: [matched_lines]}, timed_out)`.
    """
    matched: dict[int, list[str]] = {i: [] for i in range(len(match_patterns))}
    popen_kwargs: dict[str, Any] = {
        "cwd": cwd,
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "errors": "replace",
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)

    def _drain() -> None:
        assert proc.stdout is not None
        with contextlib.suppress(OSError, ValueError):
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                for idx, (pat, collect_all) in enumerate(match_patterns):
                    if (collect_all or not matched[idx]) and pat.search(line):
                        matched[idx].append(line)

    reader = threading.Thread(target=_drain, daemon=True)
    reader.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_tree(proc)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=10)
    finally:
        reader.join(timeout=10)
        if not reader.is_alive() and proc.stdout is not None:
            with contextlib.suppress(OSError):
                proc.stdout.close()

    return (None if timed_out else proc.returncode), matched, timed_out


def _run_targeted_gtest(
    spec: CTestSpec,
    failed_cases: list[str],
    *,
    timeout: float | None,
    dll_path: str | None,
    max_filter_len: int = 16000,
) -> tuple[bool, list[str], str, dict[str, str], list[str]]:
    """Run only `failed_cases` of a GoogleTest CTest target via chunked `--gtest_filter`.

    Uses `--gtest_filter` directly (chunked to stay well below Windows's 32KB CreateProcess
    command-line limit) instead of `--gtest_flagfile`, which ORT's GoogleTest builds do not
    enable when Abseil flags are off. When multiple batches are needed, each batch writes to
    its own temp XML and all batches are merged back into `spec.gtest_xml_path()` so
    downstream test-summary steps retain full counts and failures.

    Returns `(passed, remaining_failed_cases, diagnostic, failure_messages, executed_order)`.
    If `remaining_failed_cases` is empty on failure, the caller treats the target as
    requiring a full target rerun on the next attempt (fail-closed).
    """
    unique_cases = list(dict.fromkeys(failed_cases))
    if not spec.command or not unique_cases:
        return False, [], "empty command or failed_cases", {}, []

    configured_xml_path = spec.gtest_xml_path()
    if configured_xml_path is not None:
        configured_xml_path.unlink(missing_ok=True)

    base_cmd = _strip_gtest_filter_args(spec.command)
    if os.name == "nt":
        # Reserve headroom for base_cmd, `--gtest_filter=`, and optional `--gtest_output=xml:...`.
        base_overhead = len(subprocess.list2cmdline(base_cmd)) + 512
        effective_max_len = min(max_filter_len, 30000 - base_overhead)
        if effective_max_len < 1:
            return False, [], "base command too long for targeted --gtest_filter on Windows", {}, []
    else:
        effective_max_len = max_filter_len

    batches = _chunk_gtest_filter_cases(unique_cases, max_len=effective_max_len)
    multi_batch = len(batches) > 1
    if multi_batch or configured_xml_path is None:
        base_cmd = _strip_gtest_output_args(base_cmd)

    extra_env = dict(spec.environment)
    env = _build_env(os.environ, extra_env, dll_path)
    effective_timeout = spec.timeout if spec.timeout is not None else timeout
    deadline = (time.monotonic() + effective_timeout) if effective_timeout is not None else None
    patterns = [(_ZERO_GTEST_MATCH_RE, False), *((re.compile(p), False) for p in spec.fail_regexes)]

    remaining_failed: list[str] = []
    failure_messages: dict[str, str] = {}
    executed_order: list[str] = []
    executed_seen: set[str] = set()
    last_diag = ""
    batch_xml_files: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="ort_gtest_xml_") as tmp_xml_dir:
        for batch_idx, batch in enumerate(batches, start=1):
            remaining_timeout: float | None = None
            if deadline is not None:
                remaining_timeout = deadline - time.monotonic()
                if remaining_timeout <= 0:
                    return False, [], f"timed out after {effective_timeout}s", {}, []

            if multi_batch or configured_xml_path is None:
                batch_xml_path = Path(tmp_xml_dir) / f"batch_{batch_idx}.results.xml"
            else:
                batch_xml_path = configured_xml_path
            batch_xml_path.unlink(missing_ok=True)

            filter_value = ":".join(batch)
            cmd = [*base_cmd, f"--gtest_filter={filter_value}"]
            if multi_batch or configured_xml_path is None:
                cmd.append(f"--gtest_output=xml:{batch_xml_path}")

            batch_label = f" (batch {batch_idx}/{len(batches)})" if multi_batch else ""
            preview = filter_value if len(filter_value) <= 200 else f"{filter_value[:200]}..."
            print(
                f"[test-resume] Rerunning {len(batch)} failed GoogleTest case(s) in {spec.name}{batch_label}: "
                f"{preview}",
                flush=True,
            )
            try:
                returncode, matched, timed_out = _run_streaming_subprocess(
                    cmd, cwd=spec.working_directory, env=env, timeout=remaining_timeout, match_patterns=patterns
                )
            except OSError as exc:
                return False, [], f"failed to launch gtest: {exc}", {}, []

            if timed_out:
                return False, [], f"timed out after {effective_timeout}s", {}, []

            # Guard against false-green zero-match filter runs.
            if matched[0]:
                return False, [], "zero-match --gtest_filter detected (refusing false-green)", {}, []

            for idx, pattern in enumerate(spec.fail_regexes, start=1):
                if matched[idx]:
                    return False, [], f"matched CTest FAIL_REGULAR_EXPRESSION {pattern!r}", {}, []

            report = parse_gtest_xml(batch_xml_path)
            if not report.valid:
                return False, [], f"incomplete XML after targeted rerun ({report.error_reason})", {}, []
            missing_cases = [c for c in batch if c not in report.executed_cases]
            if missing_cases:
                return (
                    False,
                    [],
                    f"targeted rerun did not execute requested case(s): {', '.join(missing_cases[:5])}",
                    {},
                    [],
                )
            for case in report.executed_order:
                if case not in executed_seen:
                    executed_seen.add(case)
                    executed_order.append(case)
            failure_messages.update(report.failure_messages)
            batch_xml_files.append(batch_xml_path)
            if returncode != 0 or report.failed_cases:
                if not report.failed_cases:
                    return False, [], f"exit code {returncode} without failing cases in XML", {}, []
                for case in report.failed_cases:
                    if case not in remaining_failed:
                        remaining_failed.append(case)
                last_diag = f"exit code {returncode}"

        if multi_batch and configured_xml_path is not None and batch_xml_files:
            _merge_gtest_xml_reports(batch_xml_files, configured_xml_path)

    if not remaining_failed:
        return True, [], "", {}, executed_order
    return False, remaining_failed, last_diag or "targeted gtest failed", failure_messages, executed_order


def _run_targeted_onnx_test_runner(
    spec: CTestSpec,
    failed_cases: list[str],
    *,
    timeout: float | None,
    dll_path: str | None,
) -> tuple[bool, list[str], str]:
    """Run each failed case of an `onnx_test_runner` CTest target with `-m 1 -n <case>`.

    Running each case individually with `-m 1` guarantees every requested case actually
    matched at least one model (preventing a multi-opset match on case A from masking
    zero matches on case B) and checks CTest `FAIL_REGULAR_EXPRESSION` patterns.
    """
    unique_cases = list(dict.fromkeys(failed_cases))
    if not spec.command or not unique_cases:
        return False, [], "empty command or failed_cases"
    base_cmd = _strip_onnx_runner_min_tests_arg(spec.command)
    env = _build_env(os.environ, spec.environment, dll_path)
    effective_timeout = spec.timeout if spec.timeout is not None else timeout
    deadline = (time.monotonic() + effective_timeout) if effective_timeout is not None else None
    fail_regex_patterns = [(re.compile(p), False) for p in spec.fail_regexes]

    remaining_failed: list[str] = []
    last_diag = ""
    for case in unique_cases:
        remaining_timeout: float | None = None
        if deadline is not None:
            remaining_timeout = deadline - time.monotonic()
            if remaining_timeout <= 0:
                return False, [], f"case {case!r} timed out after {effective_timeout}s"
        cmd = [base_cmd[0], "-m", "1", "-n", case, *base_cmd[1:]]
        print(
            f"[test-resume] Rerunning failed onnx_test_runner case in {spec.name}: {case}",
            flush=True,
        )
        patterns = [(_ONNX_TEST_RUNNER_FAIL_RE, True), *fail_regex_patterns]
        try:
            returncode, matched, timed_out = _run_streaming_subprocess(
                cmd,
                cwd=spec.working_directory,
                env=env,
                timeout=remaining_timeout,
                match_patterns=patterns,
            )
        except OSError as exc:
            return False, [], f"failed to launch onnx_test_runner for {case!r}: {exc}"
        if timed_out:
            return False, [], f"case {case!r} timed out after {effective_timeout}s"

        regex_hit = next((p for idx, p in enumerate(spec.fail_regexes, start=1) if matched[idx]), None)
        if regex_hit is not None:
            return False, [], f"case {case!r} matched FAIL_REGULAR_EXPRESSION {regex_hit!r}"

        if returncode != 0:
            extracted = extract_failed_onnx_test_runner_cases("".join(matched[0]))
            if extracted:
                for item in extracted:
                    if item not in remaining_failed:
                        remaining_failed.append(item)
            else:
                # Failed without identifying a model name (e.g., -m 1 zero-match or crash): fail closed.
                return False, [], f"case {case!r} exited with code {returncode} without model failure report"
            last_diag = f"exit code {returncode}"

    if not remaining_failed:
        return True, [], ""
    return False, remaining_failed, last_diag or "onnx_test_runner failed"


def run_ctest_with_resume(
    *,
    ctest_path: str,
    config: str,
    cwd: str,
    timeout: str,
    parallel_jobs: int,
    dll_path: str | None,
    prior_state: dict[str, Any] | None,
    new_state: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Run CTest with cross-attempt resume support.

    Returns `(all_passed, summary_lines)`. Updates `new_state["ctest"][config]` in place
    so callers can persist it even when tests fail.
    """
    specs = query_ctest_specs(ctest_path, cwd, config)
    spec_by_name = {s.name: s for s in specs}
    all_names = [s.name for s in specs]

    prior_cfg = (prior_state or {}).get("ctest", {}).get(config)
    can_resume = (
        isinstance(prior_cfg, dict)
        and isinstance(prior_cfg.get("passed_tests"), list)
        and isinstance(prior_cfg.get("all_tests"), list)
        and set(prior_cfg["all_tests"]) == set(all_names)
        and bool(prior_cfg["passed_tests"] or prior_cfg.get("failed_tests"))
    )

    passed_tests: set[str] = set()
    targets_to_run_full: list[str] = []
    targets_to_run_gtest: dict[str, list[str]] = {}
    targets_to_run_onnx: dict[str, list[str]] = {}
    summary_lines: list[str] = []

    if can_resume:
        passed_tests = set(prior_cfg["passed_tests"]) & set(all_names)
        prior_failed_details: dict[str, Any] = prior_cfg.get("failed_tests", {}) or {}
        for name in all_names:
            if name in passed_tests:
                continue
            detail = prior_failed_details.get(name) if isinstance(prior_failed_details, dict) else None
            spec = spec_by_name[name]
            if isinstance(detail, dict) and detail.get("kind") == "gtest":
                cases = [c for c in (detail.get("failed_cases") or []) if isinstance(c, str) and c]
                if _can_use_gtest_filter(spec, cases):
                    targets_to_run_gtest[name] = list(dict.fromkeys(cases))
                    continue
            if isinstance(detail, dict) and detail.get("kind") == "onnx_test_runner":
                cases = [c for c in (detail.get("failed_cases") or []) if isinstance(c, str) and c]
                if _can_use_onnx_runner_filter(spec, cases):
                    targets_to_run_onnx[name] = list(dict.fromkeys(cases))
                    continue
            targets_to_run_full.append(name)

        if not targets_to_run_full and not targets_to_run_gtest and not targets_to_run_onnx:
            msg = (
                f"Resumed CTest ({config}): all {len(passed_tests)} CTest target(s) passed in prior attempt; skipping."
            )
            print(f"[test-resume] {msg}", flush=True)
            summary_lines.append(f"- {msg}")
            new_state.setdefault("ctest", {})[config] = {
                "all_tests": all_names,
                "passed_tests": sorted(passed_tests),
                "failed_tests": {},
            }
            return True, summary_lines

        resume_msg = (
            f"Resumed CTest ({config}): skipped {len(passed_tests)} passed target(s); "
            f"rerunning {len(targets_to_run_gtest)} targeted GTest target(s), "
            f"{len(targets_to_run_onnx)} targeted onnx_test_runner target(s), "
            f"and {len(targets_to_run_full)} full CTest target(s)."
        )
        print(f"[test-resume] {resume_msg}", flush=True)
        summary_lines.append(f"- {resume_msg}")
    else:
        targets_to_run_full = list(all_names)

    failed_details: dict[str, dict[str, Any]] = {}
    timeout_sec: float | None
    try:
        timeout_sec = float(timeout)
    except ValueError:
        timeout_sec = None

    # 1. Run full CTest targets via ctest itself (preserving parallel scheduling and CTest properties).
    if targets_to_run_full:
        # Remove stale XML reports for targets about to run so a crash never reuses an old report.
        for name in targets_to_run_full:
            xml_p = spec_by_name[name].gtest_xml_path()
            if xml_p is not None:
                xml_p.unlink(missing_ok=True)

        with tempfile.TemporaryDirectory(prefix="ort_ctest_junit_") as junit_dir:
            junit_path = Path(junit_dir) / f"ctest_{config}.xml"
            ctest_cmd = [
                ctest_path,
                "--build-config",
                config,
                "--verbose",
                "--timeout",
                str(timeout),
                "--parallel",
                str(parallel_jobs),
                "--output-on-failure",
                "--output-junit",
                str(junit_path),
            ]
            if len(targets_to_run_full) < len(all_names):
                regex = "^(" + "|".join(re.escape(name) for name in targets_to_run_full) + ")$"
                ctest_cmd.extend(["-R", regex])

            env = _build_env(os.environ, {}, dll_path)
            proc = subprocess.run(ctest_cmd, cwd=cwd, env=env, check=False)
            junit_results = parse_ctest_junit(junit_path)

            for name in targets_to_run_full:
                status = junit_results.get(name)
                spec = spec_by_name[name]
                has_dep_prop = any(p in {"DEPENDS", "FIXTURES_REQUIRED"} for p in spec.unsupported_direct_properties)
                if status == "passed" or (status == "skipped" and (proc.returncode == 0 or not has_dep_prop)):
                    passed_tests.add(name)
                else:
                    detail: dict[str, Any] = {"kind": "ctest"}
                    xml_p = spec.gtest_xml_path()
                    if xml_p is not None:
                        report = parse_gtest_xml(xml_p)
                        if report.valid and report.failed_cases:
                            retry_cases, poison_reason = classify_gpu_poison_failures(
                                report.failed_cases, report.failure_messages, report.executed_order
                            )
                            if poison_reason:
                                print(f"[test-resume] {name}: {poison_reason}", flush=True)
                                summary_lines.append(f"  - `{name}`: {poison_reason}")
                            if retry_cases and _can_use_gtest_filter(spec, retry_cases):
                                detail = {"kind": "gtest", "failed_cases": retry_cases}
                                if poison_reason:
                                    detail["reason"] = poison_reason
                            else:
                                detail = {
                                    "kind": "ctest",
                                    "reason": poison_reason or report.error_reason or "fallback to full target",
                                }
                        else:
                            detail = {"kind": "ctest", "reason": report.error_reason or "fallback to full target"}
                    elif spec.is_onnx_test_runner():
                        cases = _extract_onnx_failures_from_ctest_junit(junit_path, name)
                        if _can_use_onnx_runner_filter(spec, cases):
                            detail = {"kind": "onnx_test_runner", "failed_cases": cases}
                    failed_details[name] = detail

            # If ctest exited non-zero but JUnit recorded no failures (e.g., ctest itself errored),
            # fail closed by marking every target in this batch as failed.
            if proc.returncode != 0 and not any(n in failed_details for n in targets_to_run_full):
                for name in targets_to_run_full:
                    passed_tests.discard(name)
                    failed_details[name] = {
                        "kind": "ctest",
                        "reason": f"ctest exited {proc.returncode} without junit failure",
                    }

    # 2. Run targeted GoogleTest reruns.
    for name, cases in targets_to_run_gtest.items():
        spec = spec_by_name[name]
        ok, remaining, diag, fail_msgs, exec_order = _run_targeted_gtest(
            spec, cases, timeout=timeout_sec, dll_path=dll_path
        )
        if ok:
            passed_tests.add(name)
            summary_lines.append(f"  - `{name}`: passed ({len(cases)} failed case(s) retried)")
        else:
            if remaining:
                retry_cases, poison_reason = classify_gpu_poison_failures(
                    remaining, fail_msgs, exec_order, is_targeted_rerun=True
                )
                if poison_reason:
                    print(f"[test-resume] {name}: {poison_reason}", flush=True)
                    summary_lines.append(f"  - `{name}`: {poison_reason}")
                if retry_cases and _can_use_gtest_filter(spec, retry_cases):
                    detail_entry: dict[str, Any] = {"kind": "gtest", "failed_cases": retry_cases}
                    if poison_reason:
                        detail_entry["reason"] = poison_reason
                    failed_details[name] = detail_entry
                else:
                    failed_details[name] = {
                        "kind": "ctest",
                        "reason": poison_reason or diag or "targeted gtest failed without clean XML",
                    }
            else:
                failed_details[name] = {"kind": "ctest", "reason": diag or "targeted gtest failed without clean XML"}
            summary_lines.append(f"  - `{name}`: still failing ({diag})")

    # 3. Run targeted onnx_test_runner reruns.
    for name, cases in targets_to_run_onnx.items():
        spec = spec_by_name[name]
        ok, remaining, diag = _run_targeted_onnx_test_runner(spec, cases, timeout=timeout_sec, dll_path=dll_path)
        if ok:
            passed_tests.add(name)
            summary_lines.append(f"  - `{name}`: passed ({len(cases)} failed model(s) retried)")
        else:
            if remaining and _can_use_onnx_runner_filter(spec, remaining):
                failed_details[name] = {"kind": "onnx_test_runner", "failed_cases": remaining}
            else:
                failed_details[name] = {"kind": "ctest", "reason": diag or "targeted onnx_test_runner failed"}
            summary_lines.append(f"  - `{name}`: still failing ({diag})")

    new_state.setdefault("ctest", {})[config] = {
        "all_tests": all_names,
        "passed_tests": sorted(passed_tests),
        "failed_tests": failed_details,
    }
    return len(failed_details) == 0, summary_lines


def _extract_onnx_failures_from_ctest_junit(junit_path: Path, test_name: str) -> list[str]:
    if not junit_path.is_file():
        return []
    try:
        root = ET.parse(junit_path).getroot()
    except (ET.ParseError, OSError):
        return []
    suites = root.findall("testsuite") if root.tag == "testsuites" else ([root] if root.tag == "testsuite" else [])
    for suite in suites:
        for tc in suite.findall("testcase"):
            if tc.get("name") != test_name:
                continue
            chunks = [el.text or "" for el in tc.findall("system-out")] + [
                el.text or "" for el in tc.findall("system-err")
            ]
            return extract_failed_onnx_test_runner_cases("\n".join(chunks))
    return []


# ---------------------------------------------------------------------------
# Generic step-level + case-level runner (used by js/web and custom CI steps)
# ---------------------------------------------------------------------------


@dataclass
class MochaReport:
    completed: bool
    total: int
    failed: list[str]
    executed: set[str] | None = None
    executed_order: list[str] = field(default_factory=list)
    failure_messages: dict[str, str] = field(default_factory=dict)


def _read_mocha_report_file(path: Path) -> MochaReport | None:
    """Read a JSON Mocha/Karma report `{completed, total, failed, executed?, executedOrder?, failureMessages?}`."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    completed = data.get("completed")
    total = data.get("total")
    failed = data.get("failed")
    if not isinstance(completed, bool) or not isinstance(total, int) or isinstance(total, bool) or total < 0:
        return None
    if not isinstance(failed, list) or not all(isinstance(x, str) and x for x in failed):
        return None
    executed_raw = data.get("executed")
    executed: set[str] | None = None
    if isinstance(executed_raw, list) and all(isinstance(x, str) and x for x in executed_raw):
        executed = set(executed_raw)
    order_raw = data.get("executedOrder")
    executed_order: list[str] = []
    if isinstance(order_raw, list) and all(isinstance(x, str) and x for x in order_raw):
        executed_order = list(dict.fromkeys(order_raw))
    msgs_raw = data.get("failureMessages")
    failure_messages: dict[str, str] = (
        {k: v for k, v in msgs_raw.items() if isinstance(k, str) and isinstance(v, str)}
        if isinstance(msgs_raw, dict)
        else {}
    )
    return MochaReport(
        completed=completed,
        total=total,
        failed=list(dict.fromkeys(failed)),
        executed=executed,
        executed_order=executed_order,
        failure_messages=failure_messages,
    )


def _report_executed_all_expected_cases(report: MochaReport | None, expected_cases: list[str]) -> bool:
    return (
        report is not None
        and report.completed
        and report.executed is not None
        and all(case in report.executed for case in expected_cases)
    )


def _report_verified_all_expected_cases(report: MochaReport | None, expected_cases: list[str]) -> bool:
    return _report_executed_all_expected_cases(report, expected_cases) and not report.failed


def _merge_path_env(env: dict[str, str], var_name: str, value: str, *, prepend: bool) -> None:
    """Prepend or append `value` to a PATH-like env var, matching keys case-insensitively on Windows."""
    if not value:
        return
    if os.name == "nt":
        target_key = next((k for k in env if k.lower() == var_name.lower()), var_name)
    else:
        target_key = var_name
    existing = env.get(target_key, "")
    if existing:
        env[target_key] = f"{value}{os.pathsep}{existing}" if prepend else f"{existing}{os.pathsep}{value}"
    else:
        env[target_key] = value


def _write_pytest_resume_plugin(plugin_path: Path) -> None:
    """Write a small pytest plugin that filters and records cwd-relative nodeids via JSON env vars."""
    plugin_path.write_text(
        """import json
import os
from pathlib import Path

_EXECUTED = set()
_EXECUTED_ORDER = []
_FAILED = []
_FAILED_SET = set()
_FAILURE_MESSAGES = {}
_COLLECTION_ERROR = False
_ROOTPATH = None
_INVOCATION_DIR = None
_FILTER_NODEIDS = None


def pytest_configure(config):
    global _ROOTPATH, _INVOCATION_DIR, _FILTER_NODEIDS
    _ROOTPATH = Path(config.rootpath).resolve()
    _INVOCATION_DIR = Path(config.invocation_params.dir).resolve()
    filter_file = os.environ.get("ORT_PYTEST_RESUME_FILTER")
    if filter_file:
        data = json.loads(Path(filter_file).read_text(encoding="utf-8"))
        tests = data.get("tests") if isinstance(data, dict) else None
        if isinstance(tests, list):
            _FILTER_NODEIDS = {t for t in tests if isinstance(t, str) and t}


def _normalize_nodeid(nodeid):
    # Pytest nodeids are relative to rootdir (e.g., repo root containing pyproject.toml),
    # whereas CLI arguments on rerun are resolved relative to invocation cwd (e.g., build/Release).
    if _ROOTPATH is None or _INVOCATION_DIR is None:
        return nodeid
    if "::" in nodeid:
        file_part, rest = nodeid.split("::", 1)
    else:
        file_part, rest = nodeid, ""
    abs_path = (_ROOTPATH / file_part).resolve()
    try:
        rel_posix = Path(os.path.relpath(abs_path, _INVOCATION_DIR)).as_posix()
    except ValueError:
        rel_posix = abs_path.as_posix()
    return f"{rel_posix}::{rest}" if rest else rel_posix


def pytest_collection_modifyitems(session, config, items):
    if not _FILTER_NODEIDS:
        return
    selected = []
    deselected = []
    for item in items:
        if _normalize_nodeid(item.nodeid) in _FILTER_NODEIDS:
            selected.append(item)
        else:
            deselected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected


def _record_executed(nid):
    if nid not in _EXECUTED:
        _EXECUTED.add(nid)
        _EXECUTED_ORDER.append(nid)


def _record_failure(nid, report):
    if nid not in _FAILED_SET:
        _FAILED_SET.add(nid)
        _FAILED.append(nid)
    msg = getattr(report, "longreprtext", "") or ""
    if msg:
        existing = _FAILURE_MESSAGES.get(nid, "")
        combined = f"{existing}\\n{msg}" if existing else msg
        _FAILURE_MESSAGES[nid] = combined[:4096]


def pytest_collectreport(report):
    global _COLLECTION_ERROR
    if report.failed:
        _COLLECTION_ERROR = True


def pytest_runtest_logreport(report):
    nid = _normalize_nodeid(report.nodeid)
    if report.when == "call":
        # Do not count runtime pytest.skip() inside a test body as verified execution on targeted rerun.
        if not report.skipped:
            _record_executed(nid)
        if report.failed:
            _record_failure(nid, report)
    elif report.failed and report.when in ("setup", "teardown"):
        _record_executed(nid)
        _record_failure(nid, report)


def pytest_sessionfinish(session, exitstatus):
    if hasattr(session.config, "workerinput"):
        # Under pytest-xdist, only the controller has full aggregated results; workers must not clobber the report.
        return
    out = os.environ.get("ORT_PYTEST_RESUME_REPORT")
    if not out:
        return
    completed = (not _COLLECTION_ERROR) and (not getattr(session, "shouldstop", False))
    payload = {
        "completed": completed,
        "total": len(_EXECUTED),
        "failed": _FAILED,
        "executed": sorted(_EXECUTED),
        "executedOrder": _EXECUTED_ORDER,
        "failureMessages": _FAILURE_MESSAGES,
    }
    out_path = Path(out)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
""",
        encoding="utf-8",
    )


def _build_pytest_resume_cmd(base_cmd: list[str]) -> list[str]:
    """Insert `-p ort_pytest_resume_plugin` right after pytest without altering any flags or targets."""
    pytest_idx = next((i for i, tok in enumerate(base_cmd) if Path(tok).stem.lower() == "pytest"), -1)
    if pytest_idx < 0:
        return [*base_cmd, "-p", "ort_pytest_resume_plugin"]
    return [*base_cmd[: pytest_idx + 1], "-p", "ort_pytest_resume_plugin", *base_cmd[pytest_idx + 1 :]]


def _run_pytest_command_with_resume(
    *,
    base_cmd: list[str],
    prior_failed_cases: list[str],
    cwd: str | None,
    env: dict[str, str],
    step_label: str,
) -> tuple[int, MochaReport | None, bool]:
    """Run a pytest command with cwd-relative nodeid failure capture and plugin-based targeted filtering.

    Filtering is applied inside `pytest_collection_modifyitems` via a JSON filter file
    (`ORT_PYTEST_RESUME_FILTER`) so the original CLI flags and positional targets are left
    untouched and Windows command-line length limits are never hit.

    Returns `(returncode, report, used_targeted_filter)`.
    """
    with tempfile.TemporaryDirectory(prefix="ort_pytest_resume_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        plugin_path = tmp_dir / "ort_pytest_resume_plugin.py"
        report_path = tmp_dir / "pytest-report.json"
        filter_path = tmp_dir / "pytest-filter.json"
        _write_pytest_resume_plugin(plugin_path)

        run_env = dict(env)
        _merge_path_env(run_env, "PYTHONPATH", str(tmp_dir), prepend=True)
        run_env["ORT_PYTEST_RESUME_REPORT"] = str(report_path)

        use_filter = bool(prior_failed_cases) and not is_resume_disabled()
        if use_filter:
            filter_path.write_text(json.dumps({"tests": prior_failed_cases}, indent=2), encoding="utf-8")
            run_env["ORT_PYTEST_RESUME_FILTER"] = str(filter_path)
            print(
                f"[test-resume] Resuming pytest `{step_label}` with {len(prior_failed_cases)} failed nodeid(s).",
                flush=True,
            )
        else:
            run_env.pop("ORT_PYTEST_RESUME_FILTER", None)

        cmd = _build_pytest_resume_cmd(base_cmd)
        try:
            proc = subprocess.run(cmd, cwd=cwd, env=run_env, check=False)
        except OSError as exc:
            print(f"[test-resume] Failed to launch pytest for `{step_label}`: {exc}", file=sys.stderr, flush=True)
            return 1, None, use_filter

        report = _read_mocha_report_file(report_path)
        returncode = proc.returncode
        if returncode == 0 and use_filter and not _report_verified_all_expected_cases(report, prior_failed_cases):
            print(
                f"[test-resume] Targeted pytest rerun for `{step_label}` did not verify all "
                f"{len(prior_failed_cases)} failed nodeid(s) (report={report}); refusing false-green.",
                file=sys.stderr,
                flush=True,
            )
            returncode = 1
        return returncode, report, use_filter


def run_pybind_step_with_resume(
    *,
    config: str,
    step_id: str,
    cmd: list[str],
    cwd: str,
    dll_path: str | None = None,
    python_path: str | None = None,
    extra_env: dict[str, str] | None = None,
    prior_state: dict[str, Any] | None,
    new_state: dict[str, Any],
    summary_lines: list[str] | None = None,
    is_pytest: bool = False,
) -> bool:
    """Run a single `build.py` pybind test command with cross-attempt skip (and pytest nodeid resume)."""
    prior_cfg = (prior_state or {}).get("pybind", {}).get(config)
    prior_step = prior_cfg.get(step_id) if isinstance(prior_cfg, dict) else None
    new_cfg = new_state.setdefault("pybind", {}).setdefault(config, {})

    if isinstance(prior_step, dict) and prior_step.get("status") == "passed" and not is_resume_disabled():
        msg = f"Resumed pybind ({config}) `{step_id}`: already passed in prior attempt; skipping."
        print(f"[test-resume] {msg}", flush=True)
        if summary_lines is not None:
            summary_lines.append(f"- {msg}")
        new_cfg[step_id] = {"status": "passed"}
        return True

    base_env = dict(os.environ)
    if python_path:
        _merge_path_env(base_env, "PYTHONPATH", python_path, prepend=False)
    env = _build_env(base_env, extra_env or {}, dll_path)

    prior_failed: list[str] = []
    if is_pytest and isinstance(prior_step, dict) and isinstance(prior_step.get("failed_cases"), list):
        prior_failed = list(dict.fromkeys(c for c in prior_step["failed_cases"] if isinstance(c, str) and c))

    if is_pytest and not is_resume_disabled():
        returncode, report, used_filter = _run_pytest_command_with_resume(
            base_cmd=cmd,
            prior_failed_cases=prior_failed,
            cwd=cwd,
            env=env,
            step_label=f"{config}:{step_id}",
        )
        if returncode == 0:
            new_cfg[step_id] = {"status": "passed"}
            if used_filter and summary_lines is not None:
                summary_lines.append(
                    f"- Resumed pybind ({config}) `{step_id}`: passed ({len(prior_failed)} failed nodeid(s) retried)"
                )
            return True
        entry: dict[str, Any] = {"status": "failed"}
        if report is not None and report.completed and report.failed:
            if not used_filter or _report_executed_all_expected_cases(report, prior_failed):
                retry_cases, poison_reason = classify_gpu_poison_failures(
                    report.failed, report.failure_messages, report.executed_order, is_targeted_rerun=used_filter
                )
                if poison_reason:
                    print(f"[test-resume] Pybind ({config}) `{step_id}`: {poison_reason}", flush=True)
                    if summary_lines is not None:
                        summary_lines.append(f"- Pybind ({config}) `{step_id}`: {poison_reason}")
                if retry_cases:
                    entry["failed_cases"] = retry_cases
                if poison_reason:
                    entry["reason"] = poison_reason
        new_cfg[step_id] = entry
        if summary_lines is not None:
            summary_lines.append(f"- Pybind ({config}) `{step_id}` failed (exit code {returncode})")
        return False

    proc = subprocess.run(cmd, cwd=cwd, env=env, check=False)
    if proc.returncode == 0:
        new_cfg[step_id] = {"status": "passed"}
        return True
    new_cfg[step_id] = {"status": "failed"}
    if summary_lines is not None:
        summary_lines.append(f"- Pybind ({config}) `{step_id}` failed (exit code {proc.returncode})")
    return False


def run_resumable_step(
    *,
    step_id: str,
    state_file: Path,
    command: list[str],
    job_key: str,
    cwd: str | None = None,
    mode: str = "step",
    shell_cmd: str | None = None,
    force_run_if_step_unpassed: str | None = None,
) -> int:
    """Run a CI step with cross-attempt skip (and optional case-level filter for Karma/Mocha/E2E/pytest).

    Modes:
      - `step`: skip step if `steps[step_id].status == "passed"` in state file; otherwise run full command.
      - `web`: same as `step`, plus passes `--failed-tests-output=<file>` (and on resume
        `--test-filter-file=<file>`) to `js/web`'s `test-runner-cli` so only failed Mocha tests rerun.
      - `e2e`: same as `step`, plus passes `--resume-state-file=<file>` to `js/web/test/e2e/run.js`
        so already-passed E2E sub-cases (exports/type/node/browser/bundler) are skipped on rerun.
      - `pytest`: same as `step`, plus captures exact failed pytest nodeids and reruns only them.
    """
    # Multiple `run-step` / `is-step-passed` / `mark-step` calls share `state_file` within the
    # same attempt (updating their own `step_id` and persisting `context.attempt = current_attempt`).
    # `restore-test-resume-state` already enforces `context.attempt < current_attempt` when restoring
    # cross-attempt artifacts; here we allow same-attempt updates while rejecting future attempts.
    prior = load_resume_state(state_file, expected_job_key=job_key, allow_same_attempt=True)
    state = prior if prior is not None else make_empty_state(job_key=job_key)
    # Refresh attempt number while preserving prior passed/failed records.
    state["context"] = {**_default_context(), "job_key": job_key}
    steps = state.setdefault("steps", {})
    prior_step = steps.get(step_id) if isinstance(steps.get(step_id), dict) else None

    dependent_unpassed = False
    if force_run_if_step_unpassed:
        dep_step = steps.get(force_run_if_step_unpassed)
        dependent_unpassed = not (isinstance(dep_step, dict) and dep_step.get("status") == "passed")

    if prior_step and prior_step.get("status") == "passed" and not dependent_unpassed and not is_resume_disabled():
        msg = f"Resumed step `{step_id}`: already passed in prior attempt; skipping."
        print(f"[test-resume] {msg}", flush=True)
        append_github_summary([f"- {msg}"])
        save_resume_state(state_file, state)
        return 0

    if mode == "pytest" and not is_resume_disabled():
        if not command:
            raise ValueError("--mode pytest requires a command after '--' (not --shell-cmd)")
        prior_failed_nodeids = (
            list(dict.fromkeys(c for c in prior_step["failed_cases"] if isinstance(c, str) and c))
            if prior_step and isinstance(prior_step.get("failed_cases"), list)
            else []
        )
        returncode, report, used_filter = _run_pytest_command_with_resume(
            base_cmd=command,
            prior_failed_cases=prior_failed_nodeids,
            cwd=cwd,
            env=dict(os.environ),
            step_label=step_id,
        )
        if returncode == 0:
            steps[step_id] = {"status": "passed"}
            if used_filter:
                append_github_summary(
                    [f"- Resumed step `{step_id}`: passed ({len(prior_failed_nodeids)} failed pytest case(s) retried)"]
                )
        else:
            entry: dict[str, Any] = {"status": "failed"}
            if report is not None and report.completed and report.failed:
                if not used_filter or _report_executed_all_expected_cases(report, prior_failed_nodeids):
                    retry_cases, poison_reason = classify_gpu_poison_failures(
                        report.failed, report.failure_messages, report.executed_order, is_targeted_rerun=used_filter
                    )
                    if poison_reason:
                        print(f"[test-resume] Step `{step_id}`: {poison_reason}", flush=True)
                        append_github_summary([f"- Step `{step_id}`: {poison_reason}"])
                    if retry_cases:
                        entry["failed_cases"] = retry_cases
                    if poison_reason:
                        entry["reason"] = poison_reason
            steps[step_id] = entry
            if used_filter:
                append_github_summary([f"- Resumed step `{step_id}`: still failing (exit code {returncode})"])
        save_resume_state(state_file, state)
        return returncode

    tmp_dir: Path | None = None
    failed_out_path: Path | None = None
    filter_in_path: Path | None = None
    e2e_state_path: Path | None = None
    prior_failed_cases: list[str] = []
    prior_passed_e2e: list[str] = []
    if prior_step and isinstance(prior_step.get("failed_cases"), list):
        prior_failed_cases = list(dict.fromkeys(c for c in prior_step["failed_cases"] if isinstance(c, str) and c))
    if prior_step and isinstance(prior_step.get("passed_cases"), list):
        prior_passed_e2e = list(dict.fromkeys(c for c in prior_step["passed_cases"] if isinstance(c, str) and c))

    effective_cmd = list(command)
    effective_shell = shell_cmd

    try:
        if mode == "web" and not is_resume_disabled():
            tmp_dir = Path(tempfile.mkdtemp(prefix="ort_web_resume_"))
            failed_out_path = tmp_dir / "failed-out.json"
            extra_flags = [f"--failed-tests-output={failed_out_path}"]
            if prior_failed_cases:
                filter_in_path = tmp_dir / "filter-in.json"
                filter_in_path.write_text(json.dumps({"tests": prior_failed_cases}, indent=2), encoding="utf-8")
                extra_flags.append(f"--test-filter-file={filter_in_path}")
                print(
                    f"[test-resume] Resuming step `{step_id}` with {len(prior_failed_cases)} failed case(s).",
                    flush=True,
                )
            if effective_shell is not None:
                quoted = " ".join(f'"{f}"' for f in extra_flags)
                effective_shell = f"{effective_shell} {quoted}"
            else:
                effective_cmd.extend(extra_flags)
        elif mode == "e2e" and not is_resume_disabled():
            tmp_dir = Path(tempfile.mkdtemp(prefix="ort_e2e_resume_"))
            e2e_state_path = tmp_dir / "e2e-state.json"
            e2e_state_path.write_text(json.dumps({"passed": prior_passed_e2e}, indent=2), encoding="utf-8")
            if prior_passed_e2e:
                print(
                    f"[test-resume] Resuming E2E step `{step_id}`: skipping {len(prior_passed_e2e)} passed case(s).",
                    flush=True,
                )
            flag = f"--resume-state-file={e2e_state_path}"
            if effective_shell is not None:
                effective_shell = f'{effective_shell} "{flag}"'
            else:
                effective_cmd.append(flag)

        if effective_shell is not None:
            proc = subprocess.run(effective_shell, cwd=cwd, shell=True, check=False)
        else:
            proc = subprocess.run(effective_cmd, cwd=cwd, check=False)

        returncode = proc.returncode
        report = _read_mocha_report_file(failed_out_path) if failed_out_path is not None else None

        # Independent Python-side false-green guard for targeted web reruns:
        # require a completed report proving every expected failed case was executed and passed.
        if returncode == 0 and mode == "web" and prior_failed_cases and not is_resume_disabled():
            if not _report_verified_all_expected_cases(report, prior_failed_cases):
                print(
                    f"[test-resume] Targeted web rerun for `{step_id}` did not verify all "
                    f"{len(prior_failed_cases)} failed case(s) (report={report}); refusing false-green.",
                    file=sys.stderr,
                    flush=True,
                )
                returncode = 1

        if returncode == 0:
            steps[step_id] = {"status": "passed"}
            if prior_failed_cases:
                append_github_summary(
                    [f"- Resumed step `{step_id}`: passed ({len(prior_failed_cases)} failed case(s) retried)"]
                )
            elif prior_passed_e2e:
                append_github_summary(
                    [f"- Resumed E2E step `{step_id}`: passed (skipped {len(prior_passed_e2e)} prior passed case(s))"]
                )
        else:
            entry: dict[str, Any] = {"status": "failed"}
            if mode == "e2e" and e2e_state_path is not None and e2e_state_path.is_file():
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    e2e_data = json.loads(e2e_state_path.read_text(encoding="utf-8"))
                    passed_list = e2e_data.get("passed") if isinstance(e2e_data, dict) else None
                    if isinstance(passed_list, list) and all(isinstance(x, str) and x for x in passed_list):
                        entry["passed_cases"] = list(dict.fromkeys(passed_list))
            elif report is not None and report.completed and report.failed:
                # For a targeted rerun, only narrow failed_cases if every previously failed case
                # was actually executed; otherwise fail closed to a full step rerun on the next attempt.
                if not prior_failed_cases or _report_executed_all_expected_cases(report, prior_failed_cases):
                    retry_cases, poison_reason = classify_gpu_poison_failures(
                        report.failed,
                        report.failure_messages,
                        report.executed_order,
                        is_targeted_rerun=bool(prior_failed_cases),
                    )
                    if poison_reason:
                        print(f"[test-resume] Step `{step_id}`: {poison_reason}", flush=True)
                        append_github_summary([f"- Step `{step_id}`: {poison_reason}"])
                    if retry_cases:
                        entry["failed_cases"] = retry_cases
                    if poison_reason:
                        entry["reason"] = poison_reason
            steps[step_id] = entry
            if prior_failed_cases or prior_passed_e2e:
                append_github_summary([f"- Resumed step `{step_id}`: still failing (exit code {returncode})"])

        save_resume_state(state_file, state)
        return returncode
    finally:
        if filter_in_path is not None:
            filter_in_path.unlink(missing_ok=True)
        if failed_out_path is not None:
            failed_out_path.unlink(missing_ok=True)
        if e2e_state_path is not None:
            e2e_state_path.unlink(missing_ok=True)
        if tmp_dir is not None:
            with contextlib.suppress(OSError):
                tmp_dir.rmdir()


def _write_mocha_resume_preload(preload_path: Path) -> None:
    """Write a CommonJS Mocha preload script that resolves Mocha from `process.cwd()` and records exact titles."""
    preload_path.write_text(
        """'use strict';
const fs = require('fs');
const path = require('path');
const { createRequire } = require('module');

const reportFile = process.env.ORT_MOCHA_FAILURE_REPORT;
const filterFile = process.env.ORT_MOCHA_FILTER_FILE;

function escapeRegex(text) {
  return text.replace(/[.*+?^${}()|[\\]\\\\]/g, '\\\\$&');
}

function loadFilterConfig() {
  if (!filterFile) {
    return null;
  }
  const parsed = JSON.parse(fs.readFileSync(filterFile, 'utf8'));
  const tests = Array.isArray(parsed && parsed.tests)
    ? Array.from(new Set(parsed.tests.filter((t) => typeof t === 'string' && t.length > 0)))
    : [];
  if (tests.length === 0) {
    return null;
  }
  return {
    tests,
    regex: new RegExp('^(' + tests.map(escapeRegex).join('|') + ')$'),
  };
}

function resolveMocha() {
  // This preload file lives in a temp directory outside js/node, so resolve 'mocha'
  // relative to process.cwd() (js/node -> js/node_modules) before falling back to
  // standard require() / NODE_PATH.
  try {
    const cwdRequire = createRequire(path.join(process.cwd(), 'package.json'));
    return cwdRequire('mocha');
  } catch {}
  try {
    return require('mocha');
  } catch {
    return null;
  }
}

if (reportFile || filterFile) {
  const Mocha = resolveMocha();
  if (Mocha && Mocha.Runner && !Mocha.Runner.prototype.__ortResumePatched) {
    Mocha.Runner.prototype.__ortResumePatched = true;
    const filterConfig = loadFilterConfig();
    const origRun = Mocha.Runner.prototype.run;
    Mocha.Runner.prototype.run = function (...args) {
      if (filterConfig) {
        this.grep(filterConfig.regex, false);
      }
      const failedSet = new Set();
      const executedSet = new Set();
      const executedOrder = [];
      const failureMessages = {};
      let total = 0;
      let hookFailed = false;
      this.on('pass', (test) => {
        total++;
        if (test && typeof test.fullTitle === 'function') {
          const title = test.fullTitle();
          if (title) {
            if (!executedSet.has(title)) {
              executedOrder.push(title);
            }
            executedSet.add(title);
          }
        }
      });
      this.on('fail', (test, err) => {
        if (test && test.type === 'hook') {
          hookFailed = true;
        } else if (test && typeof test.fullTitle === 'function') {
          total++;
          const title = test.fullTitle();
          if (title) {
            failedSet.add(title);
            if (!executedSet.has(title)) {
              executedOrder.push(title);
            }
            executedSet.add(title);
            const msg = (err && (err.stack || err.message)) || String(err || '');
            if (msg) {
              const combined = failureMessages[title] ? `${failureMessages[title]}\\n${msg}` : msg;
              failureMessages[title] = combined.slice(0, 4096);
            }
          }
        }
      });
      this.on('end', () => {
        if (!reportFile) {
          return;
        }
        try {
          const payload = {
            completed: !hookFailed,
            total,
            failed: Array.from(failedSet),
            executedOrder,
            failureMessages,
          };
          if (filterConfig) {
            payload.executed = Array.from(executedSet);
          }
          fs.writeFileSync(reportFile, JSON.stringify(payload, null, 2));
        } catch {}
      });
      return origRun.apply(this, args);
    };
  }
}
""",
        encoding="utf-8",
    )


def run_nodejs_tests_with_resume(
    *,
    nodejs_binding_dir: str,
    prior_state: dict[str, Any] | None,
    new_state: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Run `js/node` Mocha tests with cross-attempt skip/targeted-filter resume.

    Passes failed test titles via a temp JSON file (`ORT_MOCHA_FILTER_FILE`) applied
    inside the Mocha preload script so Windows `cmd.exe` never mangles regex
    metacharacters (`|`, `^`, `&`, `%VAR%`) or hits the 8191-char command-line limit.
    """
    prior_node = (prior_state or {}).get("nodejs")
    if isinstance(prior_node, dict) and prior_node.get("status") == "passed" and not is_resume_disabled():
        msg = "Resumed Node.js tests: already passed in prior attempt; skipping."
        print(f"[test-resume] {msg}", flush=True)
        new_state["nodejs"] = {"status": "passed"}
        return True, [f"- {msg}"]

    prior_failed: list[str] = []
    if isinstance(prior_node, dict) and isinstance(prior_node.get("failed_cases"), list):
        prior_failed = list(dict.fromkeys(c for c in prior_node["failed_cases"] if isinstance(c, str) and c))

    tmp_dir = Path(tempfile.mkdtemp(prefix="ort_node_resume_"))
    report_path = tmp_dir / "mocha-failures.json"
    filter_path = tmp_dir / "mocha-filter.json"
    preload_path = tmp_dir / "capture-failures.cjs"
    _write_mocha_resume_preload(preload_path)

    try:
        # On Windows, run `npm.cmd` directly (falling back to `cmd /c npm`) so paths with spaces
        # in `%TEMP%` are passed cleanly through CreateProcess argv quoting without cmd.exe re-splitting.
        npm_exe = shutil.which("npm.cmd") or shutil.which("npm") if os.name == "nt" else "npm"
        if os.name == "nt" and npm_exe:
            args = [npm_exe, "test", "--", "--timeout=90000", "--require", str(preload_path)]
        elif os.name == "nt":
            args = ["cmd", "/c", "npm", "test", "--", "--timeout=90000", "--require", str(preload_path)]
        else:
            args = ["npm", "test", "--", "--timeout=90000", "--require", str(preload_path)]

        env = os.environ.copy()
        env["ORT_MOCHA_FAILURE_REPORT"] = str(report_path)
        use_filter = bool(prior_failed) and not is_resume_disabled()
        if use_filter:
            filter_path.write_text(json.dumps({"tests": prior_failed}, indent=2), encoding="utf-8")
            env["ORT_MOCHA_FILTER_FILE"] = str(filter_path)
            print(
                f"[test-resume] Resuming Node.js tests: rerunning {len(prior_failed)} failed Mocha case(s).",
                flush=True,
            )
        else:
            env.pop("ORT_MOCHA_FILTER_FILE", None)

        proc = subprocess.run(args, cwd=nodejs_binding_dir, env=env, check=False)
        report = _read_mocha_report_file(report_path)

        if proc.returncode == 0:
            # Guard against zero-match / under-matched filter false-green.
            if use_filter and not _report_verified_all_expected_cases(report, prior_failed):
                print(
                    "[test-resume] Targeted Node.js Mocha rerun did not verify all failed cases "
                    f"(report={report}); falling back to full Node.js test suite.",
                    flush=True,
                )
                report_path.unlink(missing_ok=True)
                fallback_env = os.environ.copy()
                fallback_env.pop("ORT_MOCHA_FILTER_FILE", None)
                fallback_env["ORT_MOCHA_FAILURE_REPORT"] = str(report_path)
                proc = subprocess.run(args, cwd=nodejs_binding_dir, env=fallback_env, check=False)
                report = _read_mocha_report_file(report_path)
                use_filter = False
                if proc.returncode == 0:
                    new_state["nodejs"] = {"status": "passed"}
                    return True, []
            else:
                new_state["nodejs"] = {"status": "passed"}
                if use_filter:
                    return True, [f"- Resumed Node.js tests: passed ({len(prior_failed)} failed case(s) retried)"]
                return True, []

        entry: dict[str, Any] = {"status": "failed"}
        summary = [f"- Node.js tests failed (exit code {proc.returncode})"]
        if report is not None and report.completed and report.failed:
            if not use_filter or _report_executed_all_expected_cases(report, prior_failed):
                retry_cases, poison_reason = classify_gpu_poison_failures(
                    report.failed, report.failure_messages, report.executed_order, is_targeted_rerun=use_filter
                )
                if poison_reason:
                    print(f"[test-resume] Node.js tests: {poison_reason}", flush=True)
                    summary.append(f"  - Node.js tests: {poison_reason}")
                if retry_cases:
                    entry["failed_cases"] = retry_cases
                if poison_reason:
                    entry["reason"] = poison_reason
        new_state["nodejs"] = entry
        return False, summary
    finally:
        report_path.unlink(missing_ok=True)
        filter_path.unlink(missing_ok=True)
        preload_path.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            tmp_dir.rmdir()


# ---------------------------------------------------------------------------
# CLI entrypoint for GitHub Actions workflows
# ---------------------------------------------------------------------------


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ONNX Runtime CI test resume helper.")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    run_step = sub.add_parser("run-step", help="Execute a resumable CI step.")
    run_step.add_argument("--step-id", required=True, help="Stable identifier for this step within the job.")
    run_step.add_argument("--state-file", required=True, type=Path, help="Path to resume state JSON file.")
    run_step.add_argument("--job-key", required=True, help="Stable identifier for this CI job/matrix leg.")
    run_step.add_argument("--cwd", default=None, help="Working directory for the step command.")
    run_step.add_argument(
        "--mode",
        choices=["step", "web", "e2e", "pytest"],
        default="step",
        help=(
            "'step' skips passed steps; 'web' captures/filters js/web Karma/Mocha failures; "
            "'e2e' skips passed js/web E2E sub-cases; 'pytest' captures/reruns failed pytest nodeids."
        ),
    )
    run_step.add_argument(
        "--force-run-if-step-unpassed",
        default=None,
        help="Do not skip this step if the named downstream step has not yet passed (e.g., log validator).",
    )
    run_step.add_argument("--shell-cmd", default=None, help="Run this shell command string instead of trailing argv.")
    run_step.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (after `--`).")

    is_passed = sub.add_parser("is-step-passed", help="Exit 0 if step already passed in prior attempt, else 1.")
    is_passed.add_argument("--step-id", required=True)
    is_passed.add_argument("--state-file", required=True, type=Path)
    is_passed.add_argument("--job-key", required=True)

    mark = sub.add_parser("mark-step", help="Record a step's pass/fail status in the resume state file.")
    mark.add_argument("--step-id", required=True)
    mark.add_argument("--state-file", required=True, type=Path)
    mark.add_argument("--job-key", required=True)
    mark.add_argument("--status", choices=["passed", "failed"], required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.subcommand == "run-step":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if args.shell_cmd is None and not cmd:
            raise SystemExit("run-step requires either --shell-cmd or a command after '--'")
        return run_resumable_step(
            step_id=args.step_id,
            state_file=args.state_file,
            command=cmd,
            job_key=args.job_key,
            cwd=args.cwd,
            mode=args.mode,
            shell_cmd=args.shell_cmd,
            force_run_if_step_unpassed=args.force_run_if_step_unpassed,
        )

    if args.subcommand == "is-step-passed":
        prior = load_resume_state(args.state_file, expected_job_key=args.job_key, allow_same_attempt=True)
        if prior and isinstance(prior.get("steps"), dict):
            step = prior["steps"].get(args.step_id)
            if isinstance(step, dict) and step.get("status") == "passed":
                return 0
        return 1

    if args.subcommand == "mark-step":
        prior = load_resume_state(args.state_file, expected_job_key=args.job_key, allow_same_attempt=True)
        state = prior if prior is not None else make_empty_state(job_key=args.job_key)
        state["context"] = {**_default_context(), "job_key": args.job_key}
        state.setdefault("steps", {})[args.step_id] = {"status": args.status}
        save_resume_state(args.state_file, state)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
