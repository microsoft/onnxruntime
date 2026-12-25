#!/usr/bin/env python
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Runs one ONNX Runtime libFuzzer-based fuzzer and triages what it finds.

1. Fuzzes in libFuzzer fork mode for --max_total_time seconds. New coverage-increasing inputs are added to --corpus,
   and fuzzing continues after crashes, out-of-memory errors and timeouts.
2. Minimizes --corpus with a libFuzzer merge so that it does not grow without bound across runs.
3. Reproduces each crash input, groups the inputs by the sanitizer summary, and writes summary.md plus one log per
   group to --artifacts.

Exits with 1 if fuzzing found a crash or did not complete. Memory exhaustion and timeouts are reported but do not
fail the run.
"""

from __future__ import annotations

import argparse
import collections
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

_SUMMARY_RE = re.compile(r"^SUMMARY: (.+)$", re.MULTILINE)
_FRAME_RE = re.compile(r"^\s*#\d+ 0x[0-9a-fA-F]+ in (.+)$", re.MULTILINE)
_ABSOLUTE_PATH_RE = re.compile(r"(?:[A-Za-z]:)?[\\/](?:[^\\/\s]+[\\/])+")
# Finding types that libFuzzer writes with -artifact_prefix, other than crashes.
_NON_CRASH_FINDINGS = ("oom", "timeout", "slow-unit")
# Sanitizer reports of memory exhaustion rather than memory errors, for example from inputs that make ONNX Runtime
# allocate a huge tensor. They are reported like libFuzzer's own out-of-memory findings instead of as crashes.
_MEMORY_EXHAUSTION_RE = re.compile(r"out-of-memory|allocation-size-too-big|rss-limit-exceeded|malloc-limit")
# libFuzzer's fork mode status line, for example "... oom/timeout/crash: 1/0/2 time: 60s job: 12 dft_time: 0".
_FORK_STATUS_RE = re.compile(r"oom/timeout/crash: (\d+)/(\d+)/(\d+) time: \d+s job: (\d+)")


def fork_mode_error(fuzz_log: str, jobs: int) -> str | None:
    """Returns why fork-mode fuzzing did not work, judging by libFuzzer's last status line, or None if it did."""
    statuses = _FORK_STATUS_RE.findall(fuzz_log)
    ooms, timeouts, crashes, last_job = (int(value) for value in statuses[-1]) if statuses else (0, 0, 0, 0)
    # Up to `jobs` jobs may still have been running when fuzzing stopped.
    finished_jobs = last_job - jobs
    if finished_jobs <= 0:
        return "No fuzzing job finished. --max_total_time may be too short for the first pass over the corpus."
    if finished_jobs > jobs and ooms + timeouts + crashes >= finished_jobs:
        # For example, because each run ends the process before libFuzzer can save the input.
        return "Every fuzzing job ended in a crash, out-of-memory error or timeout."
    return None


def run_and_tee(command: list[str], cwd: pathlib.Path, log_path: pathlib.Path) -> int:
    print(" ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8", errors="replace", buffering=1) as log:
        process = subprocess.Popen(
            command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return process.wait()


def minimize_corpus(args: argparse.Namespace, work_dir: pathlib.Path) -> None:
    minimized = work_dir / "minimized_corpus"
    minimized.mkdir()
    command = [
        str(args.fuzzer),
        "-merge=1",
        f"-timeout={args.timeout}",
        f"-rss_limit_mb={args.rss_limit_mb}",
        f"-artifact_prefix={work_dir}{os.sep}",
        str(minimized),
        str(args.corpus),
    ]
    print(" ".join(command), flush=True)
    try:
        result = subprocess.run(command, cwd=work_dir, check=False, timeout=args.merge_timeout)
    except subprocess.TimeoutExpired:
        print(f"Corpus minimization timed out after {args.merge_timeout} seconds; keeping the corpus as is.")
        return
    if result.returncode != 0:
        print(f"Corpus minimization failed with exit code {result.returncode}; keeping the corpus as is.")
        return

    before = sum(1 for _ in args.corpus.iterdir())
    shutil.rmtree(args.corpus)
    shutil.copytree(minimized, args.corpus)
    print(f"Minimized the corpus from {before} to {sum(1 for _ in args.corpus.iterdir())} inputs.")


def crash_signature(output: str) -> str:
    summaries = _SUMMARY_RE.findall(output)
    if not summaries:
        return "did not reproduce"
    signature = _ABSOLUTE_PATH_RE.sub("", summaries[-1].strip())
    if " in " not in signature:
        # libFuzzer summaries such as "deadly signal" have no location, so add the top stack frame.
        frames = _FRAME_RE.findall(output)
        if frames:
            signature += " in " + _ABSOLUTE_PATH_RE.sub("", frames[0].strip())
    return signature


def triage_crashes(args: argparse.Namespace, work_dir: pathlib.Path) -> dict[str, list[pathlib.Path]]:
    groups: dict[str, list[pathlib.Path]] = collections.defaultdict(list)
    for crash in sorted(args.artifacts.glob("crash-*")):
        if crash.suffix == ".log":
            continue
        command = [
            str(args.fuzzer),
            f"-timeout={args.timeout}",
            f"-rss_limit_mb={args.rss_limit_mb}",
            f"-artifact_prefix={work_dir}{os.sep}",
            str(crash),
        ]
        try:
            result = subprocess.run(
                command,
                cwd=work_dir,
                check=False,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=args.timeout * 4,
            )
            output = result.stdout + result.stderr
        except subprocess.TimeoutExpired as e:
            output = f"Reproduction timed out after {e.timeout} seconds."
        signature = crash_signature(output)
        if signature not in groups:
            crash.with_name(crash.name + ".log").write_text(output, encoding="utf-8")
        groups[signature].append(crash)
    return groups


def write_summary(args: argparse.Namespace, groups: dict[str, list[pathlib.Path]]) -> dict[str, list[pathlib.Path]]:
    """Writes summary.md and returns the groups that are crashes rather than memory exhaustion."""
    crashes = {s: inputs for s, inputs in groups.items() if not _MEMORY_EXHAUSTION_RE.search(s)}
    exhaustion = {s: inputs for s, inputs in groups.items() if s not in crashes}

    fuzzer_name = args.fuzzer.stem
    lines = [f"# {fuzzer_name} findings", ""]
    lines.append(f"- Crash inputs: {sum(len(i) for i in crashes.values())}, distinct crashes: {len(crashes)}")
    lines.append(f"- Crash inputs that exhausted memory: {sum(len(i) for i in exhaustion.values())} (not failures)")
    for kind in _NON_CRASH_FINDINGS:
        count = sum(1 for _ in args.artifacts.glob(f"{kind}-*"))
        lines.append(f"- {kind} inputs: {count} (not failures)")
    for title, section in (("Crashes", crashes), ("Memory exhaustion", exhaustion)):
        if section:
            lines += ["", f"## {title}"]
        for signature, inputs in section.items():
            lines += [
                "",
                f"### {signature}",
                "",
                f"- Log: {inputs[0].name}.log",
                "- Inputs: " + ", ".join(i.name for i in inputs),
            ]
    summary = "\n".join(lines) + "\n"
    (args.artifacts / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)

    # Azure Pipelines annotations.
    if os.environ.get("TF_BUILD"):
        for signature in crashes:
            print(f"##vso[task.logissue type=error]{fuzzer_name}: {signature}")
    return crashes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fuzzer", required=True, type=pathlib.Path, help="Path to the fuzzer executable.")
    parser.add_argument(
        "--corpus",
        required=True,
        type=pathlib.Path,
        help="Corpus directory. It is created if needed, and new inputs are added to it.",
    )
    parser.add_argument(
        "--seed_corpus",
        action="append",
        default=[],
        type=pathlib.Path,
        help="Read-only seed corpus directory. Can be repeated.",
    )
    parser.add_argument(
        "--artifacts", required=True, type=pathlib.Path, help="Directory for crash inputs, logs and summary.md."
    )
    parser.add_argument("--max_total_time", type=int, default=600, help="Seconds to fuzz for. Default: 600.")
    parser.add_argument("--jobs", type=int, default=1, help="Number of fuzzing processes. Default: 1.")
    parser.add_argument("--timeout", type=int, default=30, help="Seconds before an input is a timeout. Default: 30.")
    parser.add_argument("--rss_limit_mb", type=int, default=4096, help="Memory limit per process. Default: 4096.")
    parser.add_argument(
        "--merge_timeout", type=int, default=1800, help="Seconds allowed for corpus minimization. Default: 1800."
    )
    parser.add_argument("--no_minimize", action="store_true", help="Do not minimize the corpus after fuzzing.")
    parser.add_argument(
        "libfuzzer_args", nargs="*", help="Additional libFuzzer options, after '--', for example -max_len=65536."
    )
    args = parser.parse_args()

    args.fuzzer = args.fuzzer.resolve()
    args.corpus = args.corpus.resolve()
    args.artifacts = args.artifacts.resolve()
    args.corpus.mkdir(parents=True, exist_ok=True)
    args.artifacts.mkdir(parents=True, exist_ok=True)

    # Fuzzed models can refer to external data files relative to the working directory, so run in a scratch one.
    with tempfile.TemporaryDirectory(prefix="ort_fuzz_") as temp_dir:
        work_dir = pathlib.Path(temp_dir)
        command = [
            str(args.fuzzer),
            f"-fork={args.jobs}",
            "-ignore_crashes=1",
            "-ignore_ooms=1",
            "-ignore_timeouts=1",
            f"-max_total_time={args.max_total_time}",
            f"-timeout={args.timeout}",
            f"-rss_limit_mb={args.rss_limit_mb}",
            f"-artifact_prefix={args.artifacts}{os.sep}",
            "-print_final_stats=1",
            *args.libfuzzer_args,
            str(args.corpus),
            *(str(seed.resolve()) for seed in args.seed_corpus),
        ]
        exit_code = run_and_tee(command, work_dir, args.artifacts / "fuzz.log")
        fuzz_log = (args.artifacts / "fuzz.log").read_text(encoding="utf-8")
        # Fork mode exits with the exit code of the last crashing job, even with -ignore_crashes, so a missing
        # completion message is what indicates that fuzzing itself failed, for example because a DLL is missing.
        fuzzing_completed = "INFO: exiting:" in fuzz_log
        if not fuzzing_completed:
            print(f"Fuzzing did not complete (exit code {exit_code}).")
        elif error := fork_mode_error(fuzz_log, args.jobs):
            print(error)
            fuzzing_completed = False

        if not args.no_minimize:
            minimize_corpus(args, work_dir)

        crashes = write_summary(args, triage_crashes(args, work_dir))

    return 0 if fuzzing_completed and not crashes else 1


if __name__ == "__main__":
    sys.exit(main())
