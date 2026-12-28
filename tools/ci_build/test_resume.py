# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Minimal fail-closed cross-attempt CI test resume helper.

Records only the identifiers of independently completed, passing test units
(workflow steps or fixed GoogleTest shards) in a JSON state file bound to
`(GITHUB_RUN_ID, GITHUB_SHA, job_key, attempt)`. On a subsequent rerun of the
same workflow run (`Re-run failed jobs` or `Re-run all jobs` — both increment
`github.run_attempt` under the same `GITHUB_RUN_ID` and `GITHUB_SHA`),
already-passed units are skipped and every remaining unit runs in full using
its original command and environment.

To force a full rerun on all jobs (including after rebuilding binaries via
"Re-run all jobs"), set the repository variable / environment variable
`ORT_DISABLE_TEST_RESUME=1`.

All resume decisions are fail-closed: missing, corrupt, mismatched, or disabled
state automatically falls back to running every unit.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
_DISABLE_ENV_VAR = "ORT_DISABLE_TEST_RESUME"
_EMPTY_GTEST_SHARD_RE = re.compile(r"^\s*(?:\d+:\s+)?\[==========\]\s+(?:Running\s+)?0 tests from 0 test suites\b")


def is_resume_disabled() -> bool:
    val = os.environ.get(_DISABLE_ENV_VAR, "").strip().lower()
    return val in {"1", "true", "yes", "on"}


def _current_attempt() -> int:
    raw = os.environ.get("GITHUB_RUN_ATTEMPT", "1").strip()
    try:
        return max(int(raw), 1)
    except ValueError:
        return 1


def make_empty_state(job_key: str = "") -> dict[str, Any]:
    return {
        "version": SCHEMA_VERSION,
        "run_id": os.environ.get("GITHUB_RUN_ID", ""),
        "sha": os.environ.get("GITHUB_SHA", ""),
        "job_key": job_key,
        "attempt": _current_attempt(),
        "passed": [],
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
    missing/unreadable/invalid UTF-8/invalid JSON, the schema version is not
    the exact integer `SCHEMA_VERSION`, the persisted `(run_id, sha, job_key)`
    does not match the current run, or the persisted `attempt` fails the
    ordering check (`< current_attempt` by default, or `<= current_attempt`
    when `allow_same_attempt=True` for intra-attempt multi-step updates).
    """
    if is_resume_disabled() or not state_path:
        return None
    path = Path(state_path)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    version = data.get("version")
    if type(version) is not int or version != SCHEMA_VERSION:
        return None

    run_id = os.environ.get("GITHUB_RUN_ID", "") if expected_run_id is None else expected_run_id
    sha = os.environ.get("GITHUB_SHA", "") if expected_sha is None else expected_sha
    if run_id and data.get("run_id") != run_id:
        return None
    if sha and data.get("sha") != sha:
        return None
    if (data.get("job_key") or "") != expected_job_key:
        return None

    passed = data.get("passed")
    if not isinstance(passed, list) or not all(isinstance(x, str) and x for x in passed):
        return None

    raw_attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "").strip()
    try:
        current_attempt = int(raw_attempt) if raw_attempt else None
    except ValueError:
        current_attempt = None

    if current_attempt is not None:
        stored_attempt = data.get("attempt")
        if type(stored_attempt) is not int or stored_attempt < 1:
            return None
        if allow_same_attempt:
            if stored_attempt > current_attempt:
                return None
        elif stored_attempt >= current_attempt:
            return None

    return {
        "version": SCHEMA_VERSION,
        "run_id": data.get("run_id", ""),
        "sha": data.get("sha", ""),
        "job_key": expected_job_key,
        "attempt": data.get("attempt", 1),
        "passed": list(dict.fromkeys(passed)),
    }


def save_resume_state(state_path: str | Path, state: dict[str, Any]) -> None:
    """Atomically write resume state JSON to disk."""
    path = Path(state_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": SCHEMA_VERSION,
        "run_id": state.get("run_id", ""),
        "sha": state.get("sha", ""),
        "job_key": state.get("job_key", ""),
        "attempt": state.get("attempt", _current_attempt()),
        "passed": sorted(dict.fromkeys(x for x in state.get("passed", []) if isinstance(x, str) and x)),
    }
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def append_github_summary(lines: list[str]) -> None:
    """Append Markdown lines to GITHUB_STEP_SUMMARY when running in GitHub Actions."""
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path or not lines:
        return
    with contextlib.suppress(OSError), open(summary_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _load_or_init_state(state_file: Path, job_key: str) -> dict[str, Any]:
    prior = load_resume_state(state_file, expected_job_key=job_key, allow_same_attempt=True)
    state = prior if prior is not None else make_empty_state(job_key=job_key)
    state["run_id"] = os.environ.get("GITHUB_RUN_ID", "")
    state["sha"] = os.environ.get("GITHUB_SHA", "")
    state["job_key"] = job_key
    state["attempt"] = _current_attempt()
    return state


def run_resumable_step(
    *,
    step_id: str,
    state_file: Path,
    command: list[str],
    job_key: str,
    cwd: str | None = None,
    shell_cmd: str | None = None,
    extra_env: dict[str, str | None] | None = None,
    fail_on_output_regex: re.Pattern[str] | None = None,
) -> int:
    """Run an independent CI test unit, skipping it if already recorded in `passed`."""
    state = _load_or_init_state(state_file, job_key)
    passed: list[str] = state["passed"]

    if step_id in passed and not is_resume_disabled():
        msg = f"Resumed unit `{step_id}`: already passed in prior attempt; skipping."
        print(f"[test-resume] {msg}", flush=True)
        append_github_summary([f"- {msg}"])
        save_resume_state(state_file, state)
        return 0

    env = os.environ.copy()
    if extra_env:
        for key, value in extra_env.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value

    output_matched_fail = False
    if fail_on_output_regex is not None:
        # Tee combined stdout/stderr live while scanning for forbidden patterns (e.g. empty GTest shard).
        with subprocess.Popen(
            shell_cmd if shell_cmd is not None else command,
            cwd=cwd,
            env=env,
            shell=shell_cmd is not None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                try:
                    sys.stdout.write(line)
                except UnicodeEncodeError:
                    enc = sys.stdout.encoding or "utf-8"
                    sys.stdout.write(line.encode(enc, errors="replace").decode(enc, errors="replace"))
                sys.stdout.flush()
                if not output_matched_fail and fail_on_output_regex.search(line):
                    output_matched_fail = True
            returncode = proc.wait()
        if returncode == 0 and output_matched_fail:
            print(
                f"[test-resume] Unit `{step_id}` matched failure pattern {fail_on_output_regex.pattern!r}; "
                "failing to prevent an empty-shard false-green.",
                file=sys.stderr,
                flush=True,
            )
            returncode = 1
    else:
        if shell_cmd is not None:
            proc_res = subprocess.run(shell_cmd, cwd=cwd, env=env, shell=True, check=False)
        else:
            proc_res = subprocess.run(command, cwd=cwd, env=env, check=False)
        returncode = proc_res.returncode

    if returncode == 0:
        if step_id not in passed:
            passed.append(step_id)
    elif step_id in passed:
        passed.remove(step_id)

    save_resume_state(state_file, state)
    return returncode


def _ensure_onnx_test_models_link(cwd: str) -> None:
    """Link the runner's local ONNX test models (`C:\\local\\models` or `/data/models`) into `cwd` when present."""
    source_models = Path("C:\\local\\models" if os.name == "nt" else "/data/models")
    if not source_models.exists():
        return
    cwd_path = Path(cwd)
    targets = [cwd_path / "models"]
    if cwd_path.parent != cwd_path:
        targets.insert(0, cwd_path.parent / "models")
    for dest in targets:
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            subprocess.run(["mklink", "/D", "/J", str(dest), str(source_models)], shell=True, check=True)
        else:
            os.symlink(source_models, dest, target_is_directory=True)


def run_ctest_sharded(
    *,
    state_file: Path,
    job_key: str,
    ctest_path: str,
    config: str,
    cwd: str,
    timeout: str = "10800",
    parallel_jobs: int = 1,
    sharded_target: str = "onnxruntime_provider_test",
    shard_count: int = 4,
    unit_prefix: str = "ctest",
    setup_onnx_models: bool = False,
) -> int:
    """Run CTest with independent resume units: non-sharded targets plus fixed GoogleTest shards.

    Unit 1 (`<prefix>-other`): all CTest targets except `sharded_target`
    (`ctest -E ^<sharded_target>$ --no-tests=error`).
    Units 2..N+1 (`<prefix>-<sharded_target>-shard-0..K-1`): `sharded_target` run via CTest
    (`ctest -R ^<sharded_target>$ --no-tests=error`) with `GTEST_TOTAL_SHARDS=K` and `GTEST_SHARD_INDEX=i`.
    Each shard also guards against empty GoogleTest selections (`0 tests from 0 test suites`).

    Initial attempts and retries execute the exact same shard boundaries, and any failed unit
    reruns completely with its original CTest command and environment (preserving plugin EP
    and legacy env vars). Note: `build.py` enables `onnxruntime_GENERATE_TEST_REPORTS=ON` by
    default, so each shard overwrites the single `onnxruntime_provider_test.<config>.results.xml`
    report and the final file contains only the last shard's results (same as `windows_build_x64_asan.yml`;
    no workflow step in `windows_webgpu.yml` consumes that XML).
    """
    if shard_count < 1:
        raise ValueError(f"shard_count must be >= 1 (got {shard_count})")

    if setup_onnx_models:
        _ensure_onnx_test_models_link(cwd)

    base_cmd = [
        ctest_path,
        "--build-config",
        config,
        "--verbose",
        "--timeout",
        str(timeout),
        "--parallel",
        str(parallel_jobs),
        "--output-on-failure",
        "--no-tests=error",
    ]
    exact_pattern = f"^{re.escape(sharded_target)}$"

    # Run all units and persist every passing unit even if an earlier shard fails,
    # so the next attempt skips all units that already passed in this run.
    failed_rc = 0
    rc = run_resumable_step(
        step_id=f"{unit_prefix}-other",
        state_file=state_file,
        command=[*base_cmd, "-E", exact_pattern],
        job_key=job_key,
        cwd=cwd,
        extra_env={
            "GTEST_TOTAL_SHARDS": None,
            "GTEST_SHARD_INDEX": None,
            "GTEST_SHARD_STATUS_FILE": None,
        },
    )
    if rc != 0:
        failed_rc = rc

    for shard_idx in range(shard_count):
        rc = run_resumable_step(
            step_id=f"{unit_prefix}-{sharded_target}-shard-{shard_idx}",
            state_file=state_file,
            command=[*base_cmd, "-R", exact_pattern],
            job_key=job_key,
            cwd=cwd,
            extra_env={
                "GTEST_TOTAL_SHARDS": str(shard_count),
                "GTEST_SHARD_INDEX": str(shard_idx),
                "GTEST_SHARD_STATUS_FILE": None,
            },
            fail_on_output_regex=_EMPTY_GTEST_SHARD_RE,
        )
        if rc != 0 and failed_rc == 0:
            failed_rc = rc

    return failed_rc


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ONNX Runtime minimal unit-level CI test resume helper.")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    run_step = sub.add_parser("run-step", help="Execute a resumable CI step / test unit.")
    run_step.add_argument("--step-id", required=True, help="Stable identifier for this test unit within the job.")
    run_step.add_argument("--state-file", required=True, type=Path, help="Path to resume state JSON file.")
    run_step.add_argument("--job-key", required=True, help="Stable identifier for this CI job/matrix leg.")
    run_step.add_argument("--cwd", default=None, help="Working directory for the command.")
    run_step.add_argument("--shell-cmd", default=None, help="Run this shell command string instead of trailing argv.")
    run_step.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (after `--`).")

    run_ctest = sub.add_parser(
        "run-ctest-sharded",
        help="Run CTest with independent resume units for non-sharded targets and fixed GoogleTest shards.",
    )
    run_ctest.add_argument("--state-file", required=True, type=Path, help="Path to resume state JSON file.")
    run_ctest.add_argument("--job-key", required=True, help="Stable identifier for this CI job/matrix leg.")
    run_ctest.add_argument("--config", required=True, help="CMake build configuration (e.g. RelWithDebInfo).")
    run_ctest.add_argument("--cwd", required=True, help="CTest working directory (config build directory).")
    run_ctest.add_argument("--ctest-path", default="ctest", help="Path to ctest executable.")
    run_ctest.add_argument("--timeout", default="10800", help="CTest per-test timeout in seconds.")
    run_ctest.add_argument("--parallel", type=int, default=1, help="CTest --parallel value.")
    run_ctest.add_argument(
        "--sharded-target",
        default="onnxruntime_provider_test",
        help="CTest target name to split with GTEST_TOTAL_SHARDS/GTEST_SHARD_INDEX.",
    )
    run_ctest.add_argument("--shard-count", type=int, default=4, help="Number of fixed GoogleTest shards.")
    run_ctest.add_argument("--unit-prefix", default="ctest", help="Prefix for persisted passed unit IDs.")
    run_ctest.add_argument(
        "--setup-onnx-models",
        action="store_true",
        help="Link local ONNX test models (C:\\local\\models or /data/models) into cwd before running CTest.",
    )

    is_passed = sub.add_parser("is-step-passed", help="Exit 0 if unit already passed in prior attempt, else 1.")
    is_passed.add_argument("--step-id", required=True)
    is_passed.add_argument("--state-file", required=True, type=Path)
    is_passed.add_argument("--job-key", required=True)

    mark = sub.add_parser("mark-step", help="Record a unit as passed (or clear it if failed) in the resume state file.")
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
            shell_cmd=args.shell_cmd,
        )

    if args.subcommand == "run-ctest-sharded":
        return run_ctest_sharded(
            state_file=args.state_file,
            job_key=args.job_key,
            ctest_path=args.ctest_path,
            config=args.config,
            cwd=args.cwd,
            timeout=args.timeout,
            parallel_jobs=args.parallel,
            sharded_target=args.sharded_target,
            shard_count=args.shard_count,
            unit_prefix=args.unit_prefix,
            setup_onnx_models=args.setup_onnx_models,
        )

    if args.subcommand == "is-step-passed":
        prior = load_resume_state(args.state_file, expected_job_key=args.job_key, allow_same_attempt=True)
        if prior and args.step_id in prior.get("passed", []):
            return 0
        return 1

    if args.subcommand == "mark-step":
        state = _load_or_init_state(args.state_file, args.job_key)
        passed: list[str] = state["passed"]
        if args.status == "passed":
            if args.step_id not in passed:
                passed.append(args.step_id)
        elif args.step_id in passed:
            passed.remove(args.step_id)
        save_resume_state(args.state_file, state)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
