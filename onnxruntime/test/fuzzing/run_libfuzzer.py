#!/usr/bin/env python
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Runs one ONNX Runtime libFuzzer-based fuzzer and triages what it finds.

1. Fuzzes in libFuzzer fork mode for --max_total_time seconds. New coverage-increasing inputs are added to --corpus,
   and fuzzing continues after crashes, out-of-memory errors and timeouts.
2. Minimizes --corpus with a libFuzzer merge so that it does not grow without bound across runs. The merge runs the
   seed corpora too, and the corpus keeps only the inputs that add coverage beyond them.
3. Reproduces each crash input, groups the inputs by the sanitizer report, and writes summary.md plus one log per
   group to --artifacts, which must be a new or empty directory.

Exits with 1 if fuzzing or minimization found a crash, including inputs that crashed without an error report, or if
fuzzing did not complete. Memory exhaustion and timeouts are reported but do not fail the run.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

_SUMMARY_RE = re.compile(r"^SUMMARY: (.+)$", re.MULTILINE)
# A sanitizer summary with the location of the error, "<sanitizer>: <error type> <location> in <function>".
_LOCATED_SUMMARY_RE = re.compile(r"^(\w+: [A-Za-z][\w-]*) .+ in .+$")
_FRAME_RE = re.compile(r"^\s*#\d+ 0x[0-9a-fA-F]+ in (.+)$", re.MULTILINE)
# Frames in libFuzzer, the sanitizer runtimes, the C and C++ runtimes and libraries that ONNX Runtime calls into, which
# do not identify where a crash comes from. Frames of modules without symbols have no " in " and are not matched at all.
_RUNTIME_FRAME_RE = re.compile(
    r"^(?:fuzzer::|__sanitizer|__asan|__interceptor|__ubsan|std::|Eigen::|absl::|gsl::|operator (?:new|delete)\b|"
    r"(?:malloc|calloc|realloc|free|_aligned_malloc|_aligned_free|memcpy|memmove|memset|memcmp|abort|raise|terminate|"
    r"_invoke_watson|_CxxThrowException|RaiseException)\b)"
)
# A frame with only a module and offset, such as "RtlUserThreadStart+0x21 (C:\Windows\SYSTEM32\ntdll.dll+0x18005b2bb)".
_NO_SOURCE_FRAME_RE = re.compile(r"\+0x[0-9a-fA-F]+\)$")
_ABSOLUTE_PATH_RE = re.compile(r"(?:[A-Za-z]:)?[\\/](?:[^\\/\s]+[\\/])+")
# Finding types that libFuzzer writes with -artifact_prefix, other than crashes.
_NON_CRASH_FINDINGS = ("oom", "timeout", "slow-unit")
# Sanitizer reports of memory exhaustion rather than memory errors, for example from inputs that make ONNX Runtime
# allocate a huge tensor. They are reported like libFuzzer's own out-of-memory findings instead of as crashes.
_MEMORY_EXHAUSTION_RE = re.compile(r"out-of-memory|allocation-size-too-big|rss-limit-exceeded|malloc-limit")
# The same in the first line of a sanitizer or libFuzzer report, for example "==123==ERROR: AddressSanitizer: requested
# allocation size 0x71e0a6000000 (...) exceeds maximum supported size of 0x10000000000 (thread T0)".
_MEMORY_EXHAUSTION_ERROR_RE = re.compile(r"exceeds maximum supported size|out[ -]of[ -]memory|malloc-limit|rss-limit")
# The status line that libFuzzer's fork mode prints for each fuzzing job that finishes, for example
# "#1234: cov: 0 ft: 5678 corp: 90 exec/s: 12 oom/timeout/crash: 1/0/2 time: 60s job: 12 dft_time: 0".
_FORK_STATUS_RE = re.compile(r"oom/timeout/crash: (\d+)/(\d+)/(\d+) time: \d+s job: \d+")
# The last line that fork mode prints, with the exit code of the last fuzzing job that finished.
_FORK_EXIT_RE = re.compile(r"^INFO: exiting: (-?\d+) time: \d+s$", re.MULTILINE)
# The lines of a crashed job's log that fork mode copies to its own output.
_FORK_JOB_ERROR_RE = re.compile(r"ERROR:|runtime error:")
# libFuzzer's default exit codes for timeouts and out-of-memory errors.
_TIMEOUT_EXIT_CODE = 70
_OOM_EXIT_CODE = 71
# libFuzzer options that change the features of an input: value profiling, counters, and the length that inputs are
# truncated to. Other options, such as -fork and -runs, select what libFuzzer does.
_COVERAGE_OPTIONS = ("use_value_profile", "use_counters", "max_len")
_OPTION_RE = re.compile(r"^-(\w+)=")


@dataclasses.dataclass
class ForkModeResult:
    """What libFuzzer's fork mode reports about its fuzzing jobs."""

    finished_jobs: int = 0
    ooms: int = 0
    timeouts: int = 0
    # All crashed jobs, including the next two kinds.
    crashes: int = 0
    # Crashed jobs whose error report is memory exhaustion, which is not a failure.
    exhaustion_crashes: int = 0
    # Crashed jobs without an error report. libFuzzer saves a crashing input when it or a sanitizer reports the error,
    # so these inputs were not saved. For example, __fastfail ends the process without a report.
    unreported_crashes: int = 0


def parse_fork_mode_log(fuzz_log: str) -> ForkModeResult | None:
    """Returns what fork-mode fuzzing reported, or None if it did not complete."""
    exit_codes = _FORK_EXIT_RE.findall(fuzz_log)
    if not exit_codes or "libFuzzer: a child was interrupted" in fuzz_log:
        return None
    lines = fuzz_log.splitlines()
    status_lines = [(index, match) for index, line in enumerate(lines) if (match := _FORK_STATUS_RE.search(line))]
    if not status_lines:
        return ForkModeResult()
    # libFuzzer prints a job's status line before it counts the job's result and copies the error lines of its log, so
    # a job crashed if the next status line counts one more crash, and its error lines follow its status line. The
    # counts on the last status line do not include the last job, whose result is the exit code that fork mode exits
    # with.
    ooms, timeouts, _ = (int(value) for value in status_lines[-1][1].groups())
    last_exit_code = int(exit_codes[-1])
    if last_exit_code == _TIMEOUT_EXIT_CODE:
        timeouts += 1
    elif last_exit_code == _OOM_EXIT_CODE:
        ooms += 1
    result = ForkModeResult(len(status_lines), ooms, timeouts)
    for job, (index, match) in enumerate(status_lines):
        if job + 1 < len(status_lines):
            next_index, next_match = status_lines[job + 1]
            crashed = int(next_match.group(3)) > int(match.group(3))
        else:
            next_index = len(lines)
            crashed = last_exit_code not in (0, _TIMEOUT_EXIT_CODE, _OOM_EXIT_CODE)
        if not crashed:
            continue
        result.crashes += 1
        errors = [line for line in lines[index + 1 : next_index] if _FORK_JOB_ERROR_RE.search(line)]
        if not errors:
            result.unreported_crashes += 1
        elif all(_MEMORY_EXHAUSTION_ERROR_RE.search(line) for line in errors):
            result.exhaustion_crashes += 1
    return result


def fuzzing_errors(result: ForkModeResult | None, jobs: int, saved_crashes: int) -> list[str]:
    """Returns why fork-mode fuzzing failed or did not work, other than the crashes that triage found.

    saved_crashes is the number of saved crash inputs that triage found to be crashes rather than memory exhaustion,
    or did not reproduce in time.
    """
    if result is None:
        return ["Fuzzing did not complete. See fuzz.log."]
    errors = []
    if result.finished_jobs == 0:
        errors.append("No fuzzing job finished. See fuzz.log.")
    elif result.finished_jobs > jobs and result.ooms + result.timeouts + result.crashes >= result.finished_jobs:
        errors.append("Every fuzzing job ended in a crash, out-of-memory error or timeout.")
    if result.unreported_crashes:
        errors.append(
            f"Fuzzing jobs that crashed without an error report, so their inputs were not saved: "
            f"{result.unreported_crashes}. See fuzz.log."
        )
    reported_crashes = result.crashes - result.exhaustion_crashes - result.unreported_crashes
    if reported_crashes and not saved_crashes:
        errors.append(
            f"Fuzzing jobs that reported a crash that no saved input reproduced: {reported_crashes}. See fuzz.log."
        )
    return errors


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


def run_with_timeout(
    command: list[str], cwd: pathlib.Path, timeout: float, capture_output: bool = False
) -> tuple[int, str]:
    """Returns the exit code and, with capture_output, the combined output of a command.

    On timeout, ends the processes that the command started as well, then raises subprocess.TimeoutExpired.
    """
    kwargs = {}
    if capture_output:
        kwargs = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True, "errors": "replace"}
    if os.name != "nt":
        kwargs["start_new_session"] = True
    with subprocess.Popen(command, cwd=cwd, **kwargs) as process:
        try:
            output, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # libFuzzer merges in a child process, which would otherwise keep running and keep cwd in use.
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], check=False, capture_output=True)
            else:
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise
    return process.returncode, output or ""


def overlapping_directories(
    corpus: pathlib.Path, artifacts: pathlib.Path, seed_corpora: list[pathlib.Path]
) -> str | None:
    """Returns an error if the corpus or artifacts directory is the same as, or contains, another directory."""
    named = [("--corpus", corpus), ("--artifacts", artifacts)] + [("--seed_corpus", seed) for seed in seed_corpora]
    normalized = [(name, path, pathlib.PurePath(os.path.normcase(path))) for name, path in named]
    for index, (name, path, normalized_path) in enumerate(normalized[:2]):
        for other_name, other, normalized_other in normalized[index + 1 :]:
            if normalized_path.is_relative_to(normalized_other) or normalized_other.is_relative_to(normalized_path):
                return f"{name} {path} and {other_name} {other} must not be the same directory or contain each other."
    return None


def coverage_options(libfuzzer_args: list[str]) -> list[str]:
    """Returns the libFuzzer options that change which features an input covers, which a corpus merge must also use."""
    return [arg for arg in libfuzzer_args if (match := _OPTION_RE.match(arg)) and match[1] in _COVERAGE_OPTIONS]


def merge_failures(control_file: pathlib.Path, stopped: bool) -> list[pathlib.Path]:
    """Returns the inputs that a libFuzzer merge started but did not finish, because the process running them ended.

    The merge control file lists the inputs, then records "STARTED <index> <size>" before an input runs and
    "FT <index> <features>" after it. If the merge was stopped, the last input that started was still running.
    """
    try:
        lines = control_file.read_text(encoding="utf-8", errors="replace").splitlines()
        files = lines[2 : 2 + int(lines[0])]
    except (OSError, ValueError, IndexError):
        return []
    started: list[int] = []
    finished: set[int] = set()
    for line in lines[2 + len(files) :]:
        record = line.split()
        if len(record) >= 2 and record[1].isdigit():
            if record[0] == "STARTED":
                started.append(int(record[1]))
            elif record[0] in ("FT", "DONE"):
                finished.add(int(record[1]))
    failed = [index for index in started if index not in finished and index < len(files)]
    if stopped and failed and failed[-1] == started[-1]:
        failed.pop()
    return [pathlib.Path(files[index]) for index in failed]


def save_unreported_failures(args: argparse.Namespace, failures: list[pathlib.Path]) -> int:
    """Saves the inputs that failed without a finding of their own in --artifacts as crash inputs.

    libFuzzer saves an input that crashes, times out or exhausts memory as a finding named by its SHA-1, of the input
    truncated to -max_len, when it or a sanitizer reports the error. Returns how many inputs had no finding.
    """
    max_len = next((int(m[1]) for arg in args.libfuzzer_args if (m := re.match(r"^-max_len=(\d+)$", arg))), 0)
    saved = 0
    for path in failures:
        try:
            data = path.read_bytes()
        except OSError:
            continue
        name = hashlib.sha1(data).hexdigest()
        names = {name, hashlib.sha1(data[:max_len]).hexdigest()} if max_len else {name}
        if any((args.artifacts / f"{kind}-{n}").exists() for kind in ("crash", *_NON_CRASH_FINDINGS) for n in names):
            continue
        (args.artifacts / f"crash-{name}").write_bytes(data)
        saved += 1
    return saved


def minimize_corpus(args: argparse.Namespace, work_dir: pathlib.Path) -> list[str]:
    """Replaces --corpus with a minimized copy of it, if minimizing works, and returns errors.

    The merge also runs the seed corpora, as its initial corpus, so the corpus keeps only the inputs that add coverage
    beyond them. Findings of the merge go to --artifacts, and inputs that made it fail without a finding are saved
    there as crash inputs, so that a corpus input that crashes without an error report is reported instead of only
    being left out of the minimized corpus.
    """
    minimized = work_dir / "minimized_corpus"
    minimized.mkdir()
    seed_copies = []
    for index, seed_dir in enumerate(args.seed_corpus):
        if seed_dir.is_dir():
            seed_copies.append(minimized / f"seeds_{index}")
            shutil.copytree(seed_dir, seed_copies[-1])
    control_file = work_dir / "merge_control.txt"
    command = [
        str(args.fuzzer),
        "-merge=1",
        f"-merge_control_file={control_file}",
        f"-timeout={args.timeout}",
        f"-rss_limit_mb={args.rss_limit_mb}",
        f"-artifact_prefix={args.artifacts}{os.sep}",
        *coverage_options(args.libfuzzer_args),
        str(minimized),
        str(args.corpus),
    ]
    print(" ".join(command), flush=True)
    exit_code = None
    try:
        exit_code, _ = run_with_timeout(command, work_dir, args.merge_timeout)
    except subprocess.TimeoutExpired:
        print(f"Corpus minimization timed out after {args.merge_timeout} seconds; keeping the corpus as is.")
    errors = []
    if unreported := save_unreported_failures(args, merge_failures(control_file, stopped=exit_code is None)):
        errors.append(
            f"Inputs that crashed corpus minimization without an error report: {unreported}. They are saved as crash "
            "inputs."
        )
    if exit_code is None:
        return errors
    if exit_code != 0:
        print(f"Corpus minimization failed with exit code {exit_code}; keeping the corpus as is.")
        return errors
    for seed_copy in seed_copies:
        shutil.rmtree(seed_copy)

    before = sum(1 for _ in args.corpus.iterdir())
    # Copy the minimized corpus next to the corpus before replacing it, so that a failure leaves the corpus intact.
    staging = pathlib.Path(tempfile.mkdtemp(prefix=f"{args.corpus.name}.", dir=args.corpus.parent))
    previous = staging / "previous"
    try:
        shutil.copytree(minimized, staging / "minimized")
        args.corpus.rename(previous)
    except OSError as e:
        shutil.rmtree(staging, ignore_errors=True)
        print(f"Replacing the corpus with the minimized one failed ({e}); keeping the corpus as is.")
        return errors
    try:
        (staging / "minimized").rename(args.corpus)
    except OSError as e:
        try:
            previous.rename(args.corpus)
        except OSError as restore_error:
            # The staging directory has the only copy of the corpus, so it is kept.
            errors.append(
                f"Replacing the corpus with the minimized one failed ({e}), and so did restoring it ({restore_error}). "
                f"The corpus is in {previous}."
            )
            return errors
        print(f"Replacing the corpus with the minimized one failed ({e}); keeping the corpus as is.")
    else:
        print(f"Minimized the corpus from {before} to {sum(1 for _ in args.corpus.iterdir())} inputs.")
    shutil.rmtree(staging, ignore_errors=True)
    return errors


def _is_runtime_frame(frame: str) -> bool:
    return bool(_RUNTIME_FRAME_RE.match(frame) or _NO_SOURCE_FRAME_RE.search(frame))


def crash_signature(output: str, exit_code: int | None = None) -> str:
    """Returns the type of a crash and the first stack frame in the code under test, without paths."""
    summaries = _SUMMARY_RE.findall(output)
    if not summaries:
        if exit_code:
            # For example, __fastfail ends the process without a report.
            code = f"{exit_code:#010x}" if exit_code > 0xFF else str(exit_code)
            return f"crashed without an error report (exit code {code})"
        return "did not reproduce"
    summary = summaries[-1].strip()
    # Sanitizer summaries name the top stack frame, which is often in the C++ library, Eigen or a sanitizer
    # interceptor. libFuzzer's summaries, such as "libFuzzer: deadly signal", name no location at all.
    located = _LOCATED_SUMMARY_RE.match(summary)
    if located is None and " in " in summary:
        return _ABSOLUTE_PATH_RE.sub("", summary)
    error_type = located.group(1) if located else summary
    frame = next((frame.strip() for frame in _FRAME_RE.findall(output) if not _is_runtime_frame(frame.strip())), None)
    if frame is None:
        return _ABSOLUTE_PATH_RE.sub("", summary)
    return f"{_ABSOLUTE_PATH_RE.sub('', error_type)} in {_ABSOLUTE_PATH_RE.sub('', frame)}"


def triage_crashes(
    args: argparse.Namespace, work_dir: pathlib.Path, crash_inputs: list[pathlib.Path]
) -> tuple[dict[str, list[pathlib.Path]], list[pathlib.Path]]:
    """Reproduces crash inputs until --triage_time runs out.

    Returns the reproduced inputs grouped by crash signature, and the inputs that were not reproduced in time.
    """
    groups: dict[str, list[pathlib.Path]] = collections.defaultdict(list)
    deadline = time.monotonic() + args.triage_time
    for index, crash in enumerate(crash_inputs):
        if time.monotonic() > deadline:
            return groups, crash_inputs[index:]
        command = [
            str(args.fuzzer),
            f"-timeout={args.timeout}",
            f"-rss_limit_mb={args.rss_limit_mb}",
            f"-artifact_prefix={work_dir}{os.sep}",
            str(crash),
        ]
        try:
            exit_code, output = run_with_timeout(command, work_dir, args.timeout * 4, capture_output=True)
        except subprocess.TimeoutExpired as e:
            exit_code, output = None, f"Reproduction timed out after {e.timeout} seconds."
        signature = crash_signature(output, exit_code)
        if signature not in groups:
            crash.with_name(crash.name + ".log").write_text(output, encoding="utf-8")
        groups[signature].append(crash)
    return groups, []


def split_memory_exhaustion(
    groups: dict[str, list[pathlib.Path]],
) -> tuple[dict[str, list[pathlib.Path]], dict[str, list[pathlib.Path]]]:
    """Splits triaged crash groups into crashes and memory exhaustion."""
    crashes = {s: inputs for s, inputs in groups.items() if not _MEMORY_EXHAUSTION_RE.search(s)}
    exhaustion = {s: inputs for s, inputs in groups.items() if s not in crashes}
    return crashes, exhaustion


def write_summary(
    args: argparse.Namespace,
    fuzzing: ForkModeResult | None,
    errors: list[str],
    crashes: dict[str, list[pathlib.Path]],
    exhaustion: dict[str, list[pathlib.Path]],
    untriaged: list[pathlib.Path],
) -> None:
    fuzzer_name = args.fuzzer.stem
    lines = [f"# {fuzzer_name} findings", ""]
    if fuzzing is not None:
        lines.append(
            f"- Fuzzing jobs finished: {fuzzing.finished_jobs}; crashed: {fuzzing.crashes} (memory exhaustion: "
            f"{fuzzing.exhaustion_crashes}, without an error report: {fuzzing.unreported_crashes}), out of memory: "
            f"{fuzzing.ooms}, timed out: {fuzzing.timeouts}"
        )
    lines.append(f"- Crash inputs: {sum(len(i) for i in crashes.values())}, distinct crashes: {len(crashes)}")
    lines.append(f"- Crash inputs that exhausted memory: {sum(len(i) for i in exhaustion.values())} (not failures)")
    if untriaged:
        lines.append(f"- Crash inputs not reproduced within --triage_time: {len(untriaged)}")
    for kind in _NON_CRASH_FINDINGS:
        count = sum(1 for _ in args.artifacts.glob(f"{kind}-*"))
        lines.append(f"- {kind} inputs: {count} (not failures)")
    if errors:
        lines += ["", "## Errors", ""]
        lines += [f"- {error}" for error in errors]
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
    if untriaged:
        lines += ["", "## Not reproduced", "", "- Inputs: " + ", ".join(i.name for i in untriaged)]
    summary = "\n".join(lines) + "\n"
    (args.artifacts / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)

    # Azure Pipelines annotations.
    if os.environ.get("TF_BUILD"):
        for message in [*errors, *crashes]:
            print(f"##vso[task.logissue type=error]{fuzzer_name}: {message}")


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
        "--artifacts",
        required=True,
        type=pathlib.Path,
        help="New or empty directory for crash inputs, logs and summary.md.",
    )
    parser.add_argument("--max_total_time", type=int, default=1800, help="Seconds to fuzz for. Default: 1800.")
    parser.add_argument("--jobs", type=int, default=1, help="Number of fuzzing processes. Default: 1.")
    parser.add_argument("--timeout", type=int, default=30, help="Seconds before an input is a timeout. Default: 30.")
    parser.add_argument("--rss_limit_mb", type=int, default=4096, help="Memory limit per process. Default: 4096.")
    parser.add_argument(
        "--merge_timeout", type=int, default=1800, help="Seconds allowed for corpus minimization. Default: 1800."
    )
    parser.add_argument(
        "--triage_time",
        type=int,
        default=900,
        help="Seconds after which no more crash inputs are reproduced. Default: 900.",
    )
    parser.add_argument("--no_minimize", action="store_true", help="Do not minimize the corpus after fuzzing.")
    parser.add_argument(
        "libfuzzer_args",
        nargs="*",
        help="Additional libFuzzer options, after '--', for example -max_len=65536. Corpus minimization also uses "
        "-use_value_profile, -use_counters and -max_len.",
    )
    args = parser.parse_args()

    args.fuzzer = args.fuzzer.resolve()
    args.corpus = args.corpus.resolve()
    args.artifacts = args.artifacts.resolve()
    args.seed_corpus = [seed.resolve() for seed in args.seed_corpus]
    if error := overlapping_directories(args.corpus, args.artifacts, args.seed_corpus):
        parser.error(error)
    if args.artifacts.is_dir() and any(args.artifacts.iterdir()):
        parser.error(f"--artifacts {args.artifacts} must be a new or empty directory.")
    args.corpus.mkdir(parents=True, exist_ok=True)
    args.artifacts.mkdir(parents=True, exist_ok=True)

    # Fuzzed models can refer to external data files relative to the working directory, so run in a scratch one.
    with tempfile.TemporaryDirectory(prefix="ort_fuzz_", ignore_cleanup_errors=True) as temp_dir:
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
            *(str(seed) for seed in args.seed_corpus),
        ]
        exit_code = run_and_tee(command, work_dir, args.artifacts / "fuzz.log")
        # Fork mode exits with the exit code of the last fuzzing job, even with -ignore_crashes, so the log tells
        # whether fuzzing worked, rather than the exit code.
        fuzzing = parse_fork_mode_log((args.artifacts / "fuzz.log").read_text(encoding="utf-8"))
        if fuzzing is None:
            print(f"Fuzzing did not complete (exit code {exit_code}).")
        elif 0 < fuzzing.finished_jobs <= args.jobs:
            print(
                f"Only {fuzzing.finished_jobs} fuzzing jobs finished. --max_total_time may be too short for the "
                "first pass over the corpus."
            )
        minimize_errors = [] if args.no_minimize else minimize_corpus(args, work_dir)

        # After minimization, which can find crashes too.
        crash_inputs = sorted(path for path in args.artifacts.glob("crash-*") if path.suffix != ".log")
        groups, untriaged = triage_crashes(args, work_dir, crash_inputs)
        crashes, exhaustion = split_memory_exhaustion(groups)
        errors = fuzzing_errors(fuzzing, args.jobs, sum(len(i) for i in crashes.values()) + len(untriaged))
        errors += minimize_errors
        write_summary(args, fuzzing, errors, crashes, exhaustion, untriaged)

    return 0 if not errors and not crashes and not untriaged else 1


if __name__ == "__main__":
    sys.exit(main())
