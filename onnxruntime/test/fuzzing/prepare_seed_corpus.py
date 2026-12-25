#!/usr/bin/env python
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Collects seed corpora for the ONNX Runtime libFuzzer-based fuzzers.

Writes <output>/onnx (ONNX models, for onnxruntime_libfuzzer_fuzz and onnxruntime_proto_libfuzzer) and <output>/ort
(ORT format models, for onnxruntime_ort_format_libfuzzer). Seeds come from onnxruntime/test/testdata and any extra
directories given, for example the ONNX node tests that tools/python/materialize_onnx_node_tests.py generates. Files
are deduplicated by content and named by their SHA-1, like libFuzzer names corpus files.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_SOURCE_DIRS = [REPO_ROOT / "onnxruntime" / "test" / "testdata"]
# Larger models slow every fuzzing iteration down and make libFuzzer's default maximum input length large.
DEFAULT_MAX_SIZE_BYTES = 256 * 1024
CORPORA = {".onnx": "onnx", ".ort": "ort"}


def collect_seeds(source_dirs: list[pathlib.Path], output_dir: pathlib.Path, max_size_bytes: int) -> dict[str, int]:
    counts = dict.fromkeys(CORPORA.values(), 0)
    for corpus in CORPORA.values():
        (output_dir / corpus).mkdir(parents=True, exist_ok=True)

    for source_dir in source_dirs:
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Seed source directory does not exist: {source_dir}")
        for path in sorted(source_dir.rglob("*")):
            corpus = CORPORA.get(path.suffix.lower())
            if corpus is None or not path.is_file() or path.stat().st_size > max_size_bytes:
                continue
            data = path.read_bytes()
            destination = output_dir / corpus / hashlib.sha1(data).hexdigest()
            if not destination.exists():
                destination.write_bytes(data)
                counts[corpus] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, type=pathlib.Path, help="Directory to write the corpora to.")
    parser.add_argument(
        "--source_dir",
        action="append",
        default=[],
        type=pathlib.Path,
        help="Additional directory to search for .onnx and .ort files. Can be repeated.",
    )
    parser.add_argument(
        "--max_size_bytes",
        type=int,
        default=DEFAULT_MAX_SIZE_BYTES,
        help=f"Skip models larger than this. Default: {DEFAULT_MAX_SIZE_BYTES}.",
    )
    args = parser.parse_args()

    counts = collect_seeds(DEFAULT_SOURCE_DIRS + args.source_dir, args.output, args.max_size_bytes)
    for corpus, count in counts.items():
        print(f"{args.output / corpus}: {count} new seeds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
