# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import argparse
import hashlib
import os
import pathlib
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "onnxruntime" / "test" / "fuzzing"))

import run_libfuzzer


def _status(job: int, ooms: int = 0, timeouts: int = 0, crashes: int = 0) -> str:
    return (
        f"#{job * 100}: cov: 10 ft: 20 corp: 30 exec/s: 40 oom/timeout/crash: {ooms}/{timeouts}/{crashes} "
        f"time: {job}s job: {job} dft_time: 0"
    )


def _fork_log(*lines: str, exit_code: int = 0) -> str:
    return "\n".join(["INFO: -fork=4: fuzzing in separate process(s)", *lines, f"INFO: exiting: {exit_code} time: 99s"])


_ASAN_REPORT = textwrap.dedent(
    r"""
    ==1234==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x12345678 at pc 0x7ff6a1b2c3d4
    READ of size 4 at 0x12345678 thread T0
        #0 0x7ff6a1b2c3d4 in Eigen::internal::{function}(float const *) C:\src\eigen\Eigen\src\Core\Packet.h:{line}
        #1 0x7ff6a1b2c3d5 in std::_Copy_unchecked<float *>(float *, float *) C:\VS\include\xutility:4321
        #2 0x7ff6a1b2c3d6 in onnxruntime::Foo::Compute(class onnxruntime::OpKernelContext *) const C:\src\ort\foo.cc:42
        #3 0x7ff6a1b2c3d7 in fuzzer::Fuzzer::ExecuteCallback(unsigned char const *) D:\a\_work\1\s\FuzzerLoop.cpp:636
        #4 0x7ffdaee9dda6  (C:\Windows\System32\KERNEL32.DLL+0x18002dda6)
    SUMMARY: AddressSanitizer: heap-buffer-overflow C:\src\eigen\Eigen\src\Core\Packet.h:{line} in Eigen::internal::{function}(float const *)
    """
)

_DEADLY_SIGNAL_REPORT = textwrap.dedent(
    r"""
    ==5678== ERROR: libFuzzer: deadly signal
        #0 0x7ff6a1b20001 in __sanitizer_print_stack_trace C:\src\vctools\asan\asan_stack.cpp:87
        #1 0x7ff6a1b20002 in fuzzer::PrintStackTrace(void) D:\a\_work\1\s\FuzzerUtil.cpp:210
        #2 0x7ff6a1b20003 in fuzzer::Fuzzer::CrashCallback(void) D:\a\_work\1\s\FuzzerLoop.cpp:231
        #3 0x7ffdaee90004 in KiUserExceptionDispatcher+0x2e (C:\Windows\SYSTEM32\ntdll.dll+0x1800a3c3e)
        #4 0x7ff6a1b20005 in onnxruntime::Bar(int) C:\src\ort\bar.cc:7
    SUMMARY: libFuzzer: deadly signal
    """
)


_DEADLY_SIGNAL_ERROR = "==10== ERROR: libFuzzer: deadly signal"
_OVERFLOW_ERROR = "==11==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x12345678 at pc 0x7ff6a1b2c3d4"
_ALLOCATION_SIZE_ERROR = (
    "==12==ERROR: AddressSanitizer: requested allocation size 0x71e0a6000000 (0x71e0a6001040 after adjustments for "
    "alignment, red zones etc.) exceeds maximum supported size of 0x10000000000 (thread T0)"
)


class ForkModeTest(unittest.TestCase):
    def test_counts_every_finished_job_and_the_last_jobs_result(self):
        # Jobs finish out of order, and the last status line does not count the last job's crash.
        log = _fork_log(
            *(_status(job) for job in (1, 2, 3, 5, 6, 7)), _status(4), _DEADLY_SIGNAL_ERROR, exit_code=-2147483645
        )
        result = run_libfuzzer.parse_fork_mode_log(log)
        self.assertEqual(result, run_libfuzzer.ForkModeResult(finished_jobs=7, crashes=1))
        self.assertEqual(run_libfuzzer.fuzzing_errors(result, jobs=4, saved_crashes=1), [])

    def test_last_job_timeout_and_out_of_memory_are_not_crashes(self):
        for exit_code, expected in (
            (70, run_libfuzzer.ForkModeResult(finished_jobs=1, timeouts=1)),
            (71, run_libfuzzer.ForkModeResult(finished_jobs=1, ooms=1)),
        ):
            with self.subTest(exit_code=exit_code):
                self.assertEqual(
                    run_libfuzzer.parse_fork_mode_log(_fork_log(_status(1), exit_code=exit_code)), expected
                )

    def test_incomplete_fuzzing(self):
        self.assertIsNone(run_libfuzzer.parse_fork_mode_log(_status(1)))
        interrupted = _fork_log(_status(1), "==12== libFuzzer: a child was interrupted; exiting", exit_code=72)
        self.assertIsNone(run_libfuzzer.parse_fork_mode_log(interrupted))
        self.assertEqual(
            run_libfuzzer.fuzzing_errors(None, jobs=4, saved_crashes=0),
            ["Fuzzing did not complete. See fuzz.log."],
        )

    def test_no_finished_job_is_an_error(self):
        result = run_libfuzzer.parse_fork_mode_log(_fork_log())
        self.assertEqual(result, run_libfuzzer.ForkModeResult())
        self.assertEqual(
            run_libfuzzer.fuzzing_errors(result, jobs=4, saved_crashes=0),
            ["No fuzzing job finished. See fuzz.log."],
        )

    def test_some_failed_jobs_are_not_an_error(self):
        result = run_libfuzzer.ForkModeResult(finished_jobs=9, ooms=5)
        self.assertEqual(run_libfuzzer.fuzzing_errors(result, jobs=4, saved_crashes=0), [])

    def test_every_job_failing_is_an_error(self):
        result = run_libfuzzer.ForkModeResult(finished_jobs=9, ooms=5, timeouts=4)
        self.assertEqual(
            run_libfuzzer.fuzzing_errors(result, jobs=4, saved_crashes=0),
            ["Every fuzzing job ended in a crash, out-of-memory error or timeout."],
        )

    def test_classifies_each_crashed_job_by_its_error_report(self):
        # Job 2 exhausts memory, job 4 ends without an error report (for example __fastfail), and job 5 reports a
        # memory error. Each job's error lines follow its status line, and the next status line counts its crash.
        log = _fork_log(
            _status(1),
            _status(2),
            _ALLOCATION_SIZE_ERROR,
            _status(3, crashes=1),
            _status(4, crashes=1),
            _status(5, crashes=2),
            _OVERFLOW_ERROR,
            _status(6, crashes=3),
        )
        self.assertEqual(
            run_libfuzzer.parse_fork_mode_log(log),
            run_libfuzzer.ForkModeResult(finished_jobs=6, crashes=3, exhaustion_crashes=1, unreported_crashes=1),
        )

    def test_saved_memory_exhaustion_does_not_hide_a_crash_without_a_saved_input(self):
        # Two crashed jobs: one exhausted memory and saved its input, the other ended without an error report, so its
        # input was not saved. Triage finds only memory exhaustion, which is not a failure, so no saved crash
        # accounts for the second job.
        log = _fork_log(
            _status(1),
            _status(2),
            _ALLOCATION_SIZE_ERROR,
            _status(3, crashes=1),
            _status(4, crashes=1),
            _status(5, crashes=2),
            _status(6, crashes=2),
        )
        result = run_libfuzzer.parse_fork_mode_log(log)
        self.assertEqual(
            run_libfuzzer.fuzzing_errors(result, jobs=4, saved_crashes=0),
            ["Fuzzing jobs that crashed without an error report, so their inputs were not saved: 1. See fuzz.log."],
        )

    def test_crashes_without_an_error_report_are_an_error_even_with_saved_crashes(self):
        log = _fork_log(_status(1), _status(2), _status(3, crashes=1), exit_code=-1073740791)
        result = run_libfuzzer.parse_fork_mode_log(log)
        self.assertEqual(result, run_libfuzzer.ForkModeResult(finished_jobs=3, crashes=2, unreported_crashes=2))
        self.assertEqual(
            run_libfuzzer.fuzzing_errors(result, jobs=1, saved_crashes=1),
            ["Fuzzing jobs that crashed without an error report, so their inputs were not saved: 2. See fuzz.log."],
        )

    def test_reported_crashes_need_a_saved_crash(self):
        log = _fork_log(_status(1), _OVERFLOW_ERROR, _status(2, crashes=1))
        result = run_libfuzzer.parse_fork_mode_log(log)
        self.assertEqual(
            run_libfuzzer.fuzzing_errors(result, jobs=1, saved_crashes=0),
            ["Fuzzing jobs that reported a crash that no saved input reproduced: 1. See fuzz.log."],
        )
        self.assertEqual(run_libfuzzer.fuzzing_errors(result, jobs=1, saved_crashes=1), [])

    def test_memory_exhaustion_crashes_are_not_errors(self):
        log = _fork_log(_status(1), _ALLOCATION_SIZE_ERROR, _status(2, crashes=1))
        result = run_libfuzzer.parse_fork_mode_log(log)
        self.assertEqual(result, run_libfuzzer.ForkModeResult(finished_jobs=2, crashes=1, exhaustion_crashes=1))
        self.assertEqual(run_libfuzzer.fuzzing_errors(result, jobs=1, saved_crashes=0), [])


class CrashSignatureTest(unittest.TestCase):
    def test_sanitizer_reports_use_the_first_frame_in_the_code_under_test(self):
        signatures = {
            run_libfuzzer.crash_signature(_ASAN_REPORT.format(function=function, line=line))
            for function, line in (("pload<float>", 12), ("ploadu<float>", 34))
        }
        self.assertEqual(
            signatures,
            {
                "AddressSanitizer: heap-buffer-overflow in "
                "onnxruntime::Foo::Compute(class onnxruntime::OpKernelContext *) const foo.cc:42"
            },
        )

    def test_libfuzzer_reports_skip_libfuzzer_and_system_frames(self):
        self.assertEqual(
            run_libfuzzer.crash_signature(_DEADLY_SIGNAL_REPORT),
            "libFuzzer: deadly signal in onnxruntime::Bar(int) bar.cc:7",
        )

    def test_output_without_a_summary_did_not_reproduce(self):
        self.assertEqual(
            run_libfuzzer.crash_signature("Reproduction timed out after 120 seconds."), "did not reproduce"
        )
        self.assertEqual(run_libfuzzer.crash_signature("", exit_code=0), "did not reproduce")

    def test_crash_without_a_report(self):
        self.assertEqual(
            run_libfuzzer.crash_signature("", exit_code=0xC0000409),
            "crashed without an error report (exit code 0xc0000409)",
        )


class DirectoryTest(unittest.TestCase):
    def test_overlapping_directories(self):
        root = pathlib.Path(tempfile.gettempdir()) / "fuzz"
        corpus, artifacts, seeds = root / "corpus", root / "findings", root / "seeds"
        self.assertIsNone(run_libfuzzer.overlapping_directories(corpus, artifacts, [seeds, seeds]))
        for overlapping in (
            (corpus, corpus / "findings", [seeds]),
            (corpus, artifacts, [root]),
            (corpus, artifacts, [artifacts]),
        ):
            with self.subTest(overlapping=overlapping):
                self.assertIsNotNone(run_libfuzzer.overlapping_directories(*overlapping))

    @staticmethod
    def _corpus_with_files(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, argparse.Namespace]:
        corpus = root / "corpus"
        corpus.mkdir()
        for name in ("a", "b"):
            (corpus / name).write_bytes(name.encode())
        work_dir = root / "work"
        work_dir.mkdir()
        artifacts = root / "findings"
        artifacts.mkdir()
        args = argparse.Namespace(
            fuzzer=root / "fuzzer.exe",
            corpus=corpus,
            seed_corpus=[],
            artifacts=artifacts,
            timeout=1,
            rss_limit_mb=1,
            merge_timeout=1,
            libfuzzer_args=[],
        )
        return corpus, work_dir, args

    @staticmethod
    def _merge(command, cwd, timeout):
        (pathlib.Path(command[-2]) / "a").write_bytes(b"a")
        return 0, ""

    def test_minimization_uses_the_options_that_change_coverage(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            _, work_dir, args = self._corpus_with_files(pathlib.Path(temp_dir))
            args.libfuzzer_args = ["-use_value_profile=1", "-fork=8", "-max_len=65536", "-runs=5", "-dict=onnx.dict"]
            with (
                mock.patch.object(run_libfuzzer, "run_with_timeout", side_effect=self._merge) as merge,
                mock.patch("sys.stdout"),
            ):
                run_libfuzzer.minimize_corpus(args, work_dir)
            command = merge.call_args.args[0]
            self.assertIn("-merge=1", command)
            self.assertEqual(
                [arg for arg in command if arg in args.libfuzzer_args], ["-use_value_profile=1", "-max_len=65536"]
            )

    def test_minimized_corpus_replaces_the_corpus(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            corpus, work_dir, args = self._corpus_with_files(root)
            with (
                mock.patch.object(run_libfuzzer, "run_with_timeout", side_effect=self._merge),
                mock.patch("sys.stdout"),
            ):
                self.assertEqual(run_libfuzzer.minimize_corpus(args, work_dir), [])
            self.assertEqual(sorted(path.name for path in corpus.iterdir()), ["a"])
            self.assertEqual(sorted(path.name for path in root.iterdir()), ["corpus", "findings", "work"])

    def test_minimization_runs_the_seed_corpora_as_the_initial_corpus(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            corpus, work_dir, args = self._corpus_with_files(root)
            seeds = root / "seeds"
            seeds.mkdir()
            (seeds / "s").write_bytes(b"s")
            args.seed_corpus = [seeds]

            def merge(command, cwd, timeout):
                output = pathlib.Path(command[-2])
                # The merge reads the output directory recursively, as the initial corpus.
                self.assertEqual(
                    sorted(p.relative_to(output).as_posix() for p in output.rglob("*")), ["seeds_0", "seeds_0/s"]
                )
                (output / "a").write_bytes(b"a")
                return 0, ""

            with mock.patch.object(run_libfuzzer, "run_with_timeout", side_effect=merge), mock.patch("sys.stdout"):
                self.assertEqual(run_libfuzzer.minimize_corpus(args, work_dir), [])
            self.assertEqual(sorted(path.name for path in corpus.iterdir()), ["a"])
            self.assertEqual(sorted(path.name for path in seeds.iterdir()), ["s"])

    def test_minimization_saves_inputs_that_crash_without_a_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            corpus, work_dir, args = self._corpus_with_files(root)
            (corpus / "c").write_bytes(b"c")
            # c failed with a report, so libFuzzer saved it; b failed without one.
            reported = args.artifacts / f"crash-{hashlib.sha1(b'c').hexdigest()}"
            reported.write_bytes(b"c")

            def merge(command, cwd, timeout):
                control_file = next(arg.split("=", 1)[1] for arg in command if arg.startswith("-merge_control_file="))
                files = [corpus / name for name in ("a", "b", "c")]
                records = ["STARTED 0 1", "FT 0 1", "STARTED 1 1", "STARTED 2 1"]
                pathlib.Path(control_file).write_text("\n".join(["3", "0", *map(str, files), *records]) + "\n")
                (pathlib.Path(command[-2]) / "a").write_bytes(b"a")
                return 0, ""

            with mock.patch.object(run_libfuzzer, "run_with_timeout", side_effect=merge), mock.patch("sys.stdout"):
                errors = run_libfuzzer.minimize_corpus(args, work_dir)
            self.assertEqual(
                errors,
                ["Inputs that crashed corpus minimization without an error report: 1. They are saved as crash inputs."],
            )
            unreported = args.artifacts / f"crash-{hashlib.sha1(b'b').hexdigest()}"
            self.assertEqual(sorted(args.artifacts.iterdir()), sorted([reported, unreported]))
            self.assertEqual(unreported.read_bytes(), b"b")

    def test_merge_failures(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            control_file = pathlib.Path(temp_dir) / "merge.txt"
            records = ["STARTED 0 5", "FT 0 1 2", "COV 0 3", "STARTED 1 5", "STARTED 2 5", "FT 2 4", "STARTED 3 5"]
            control_file.write_text("\n".join(["4", "1", "w", "x", "y", "z", *records]) + "\n")
            failed = run_libfuzzer.merge_failures(control_file, stopped=False)
            self.assertEqual(failed, [pathlib.Path("x"), pathlib.Path("z")])
            # A stopped merge was still running its last input.
            self.assertEqual(run_libfuzzer.merge_failures(control_file, stopped=True), [pathlib.Path("x")])
            self.assertEqual(run_libfuzzer.merge_failures(pathlib.Path(temp_dir) / "missing", stopped=False), [])

    def _minimize_with_failing_renames(self, failing_sources: set[str]):
        rename = pathlib.Path.rename

        def failing_rename(path, target):
            if path.name in failing_sources:
                raise OSError(f"cannot rename {path.name}")
            return rename(path, target)

        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        root = pathlib.Path(temp_dir.name)
        corpus, work_dir, args = self._corpus_with_files(root)
        with (
            mock.patch.object(run_libfuzzer, "run_with_timeout", side_effect=self._merge),
            mock.patch.object(pathlib.Path, "rename", autospec=True, side_effect=failing_rename),
            mock.patch("sys.stdout"),
        ):
            errors = run_libfuzzer.minimize_corpus(args, work_dir)
        return root, corpus, errors

    def test_failed_replacement_restores_the_corpus(self):
        root, corpus, errors = self._minimize_with_failing_renames({"minimized"})
        self.assertEqual(errors, [])
        self.assertEqual(sorted(path.name for path in corpus.iterdir()), ["a", "b"])
        self.assertEqual(sorted(path.name for path in root.iterdir()), ["corpus", "findings", "work"])

    def test_failed_restoration_keeps_the_only_copy_of_the_corpus(self):
        root, corpus, errors = self._minimize_with_failing_renames({"minimized", "previous"})
        self.assertFalse(corpus.exists())
        [staging] = [path for path in root.iterdir() if path.name not in ("corpus", "findings", "work")]
        self.assertEqual(sorted(path.name for path in (staging / "previous").iterdir()), ["a", "b"])
        [error] = errors
        self.assertIn(str(staging / "previous"), error)


class TriageTest(unittest.TestCase):
    def test_triage_stops_after_the_time_limit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = pathlib.Path(temp_dir)
            crash_inputs = [root / f"crash-{i}" for i in range(3)]
            for crash in crash_inputs:
                crash.write_bytes(b"x")
            args = argparse.Namespace(fuzzer=root / "fuzzer.exe", timeout=1, rss_limit_mb=1, triage_time=10)
            with (
                mock.patch.object(run_libfuzzer.time, "monotonic", side_effect=[0, 0, 100]),
                mock.patch.object(run_libfuzzer, "run_with_timeout", return_value=(1, _DEADLY_SIGNAL_REPORT)) as run,
            ):
                groups, untriaged = run_libfuzzer.triage_crashes(args, root, crash_inputs)
            run.assert_called_once()
            self.assertEqual(dict(groups), {run_libfuzzer.crash_signature(_DEADLY_SIGNAL_REPORT): crash_inputs[:1]})
            self.assertEqual(untriaged, crash_inputs[1:])
            self.assertTrue((root / "crash-0.log").is_file())


class RunWithTimeoutTest(unittest.TestCase):
    def test_timeout_ends_child_processes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pid_file = pathlib.Path(temp_dir) / "pid"
            # Like a libFuzzer merge, the command runs the work in a child process.
            script = (
                "import pathlib, subprocess, sys\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid))\n"
                "child.wait()\n"
            )
            with self.assertRaises(subprocess.TimeoutExpired):
                run_libfuzzer.run_with_timeout([sys.executable, "-c", script], pathlib.Path(temp_dir), timeout=5)
            child_pid = int(pid_file.read_text())
            deadline = time.monotonic() + 10
            while _process_exists(child_pid) and time.monotonic() < deadline:
                time.sleep(0.1)
            self.assertFalse(_process_exists(child_pid))


def _process_exists(pid: int) -> bool:
    if os.name == "nt":
        tasks = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"], capture_output=True, text=True, check=True
        )
        return f'"{pid}"' in tasks.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


if __name__ == "__main__":
    unittest.main()
