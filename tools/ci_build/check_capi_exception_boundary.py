#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Report possible exception-boundary gaps in ORT_API_STATUS_IMPL definitions.

This advisory source audit looks for API_IMPL_BEGIN (or a tensor opener) and
API_IMPL_END in each recognized function body, even if both macros are absent.
It does not enumerate exports, check functions defined without ORT_API_STATUS_IMPL,
or evaluate C++ preprocessor branches. Findings are warnings, not a CI gate.

By default, scan .cc files under onnxruntime/core and orttraining/orttraining/training_api.
Use --root for a targeted scan (repository-relative or absolute). Findings do not
affect the exit status; missing or unreadable scan paths and empty scans are errors.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

_ORT_API_DEFINITION_RE = re.compile(r"\bORT_API_STATUS_IMPL\s*\(")
_ORT_API_BODY_START_RE = re.compile(r"\s*\{")
_ORT_API_OPEN_RE = re.compile(r"\b(?:API_IMPL_BEGIN|TENSOR_READ_API_BEGIN|TENSOR_READWRITE_API_BEGIN)\b")
_ORT_API_CLOSE_RE = re.compile(r"\bAPI_IMPL_END\b")
_ORT_API_DIRECTIVE_RE = re.compile(r"(?m)^[ \t]*#[^\n]*(?:\n|$)")
_ORT_API_IGNORED_RE = re.compile(
    r"(?m)^[ \t]*#define\b(?:[^\n]*\\\n)*[^\n]*"
    r'|R"(?P<delimiter>[^()\s\\]{0,16})\([\s\S]*?\)(?P=delimiter)"'
    r'|"(?:\\[\s\S]|[^"\\\n])*"'
    r"|(?<!\w)(?:u8|[uUL])?'(?:\\[\s\S]|[^'\\\n])*'"
    r"|//[^\n]*"
    r"|/\*[\s\S]*?\*/"
)


def _code_only(text: str) -> str:
    """Mask comments, literals, and macro definitions without changing offsets."""
    return _ORT_API_IGNORED_RE.sub(lambda match: re.sub(r"[^\n]", " ", match.group()), text)


def _matching_delimiter(text: str, start: int, opening: str, closing: str) -> int:
    depth = 0
    for offset in range(start, len(text)):
        if text[offset] == opening:
            depth += 1
        elif text[offset] == closing:
            depth -= 1
            if depth == 0:
                return offset
    raise ValueError(f"unclosed {opening}")


def check_source(text: str) -> tuple[int, list[str]]:
    """Return the number of analyzed definitions and their advisory findings."""
    code = _code_only(text)
    findings = []
    checked = 0
    for match in _ORT_API_DEFINITION_RE.finditer(code):
        open_paren = match.end() - 1
        line = code.count("\n", 0, match.start()) + 1
        try:
            end_paren = _matching_delimiter(code, open_paren, "(", ")")
        except ValueError as exc:
            findings.append(f"line {line}: could not read ORT_API_STATUS_IMPL signature: {exc}")
            continue
        name = code[open_paren + 1 : end_paren].split(",", 1)[0].strip()
        body_match = _ORT_API_BODY_START_RE.match(code, end_paren + 1)
        if body_match is None:
            findings.append(f"line {line}: {name}: could not locate ORT_API_STATUS_IMPL body")
            continue
        body_start = body_match.end() - 1
        try:
            body_end = _matching_delimiter(code, body_start, "{", "}")
        except ValueError as exc:
            findings.append(f"line {line}: {name}: could not read ORT_API_STATUS_IMPL body: {exc}")
            continue
        checked += 1
        body = code[body_start + 1 : body_end]
        opens = list(_ORT_API_OPEN_RE.finditer(body))
        closes = list(_ORT_API_CLOSE_RE.finditer(body))
        if len(opens) != 1 or len(closes) != 1 or opens[0].start() >= closes[0].start():
            findings.append(
                f"line {line}: {name}: expected one opening and one closing boundary "
                f"(found {len(opens)} opening, {len(closes)} closing)"
            )
            continue
        if any(body[: macro.start()].count("{") != body[: macro.start()].count("}") for macro in (*opens, *closes)):
            findings.append(f"line {line}: {name}: boundary macros are inside a nested block")
            continue
        before = _ORT_API_DIRECTIVE_RE.sub("", body[: opens[0].start()]).strip()
        after = _ORT_API_DIRECTIVE_RE.sub("", body[closes[0].end() :]).strip()
        if before or after not in ("", "return nullptr;"):
            findings.append(f"line {line}: {name}: unexpected code outside the boundary macros")
    return checked, findings


def display_path(path: Path, repo_root: Path) -> str:
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return path.as_posix()


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--root",
        type=Path,
        action="append",
        help="Directory to scan (may be repeated; default: onnxruntime/core and orttraining/orttraining/training_api).",
    )
    parser.add_argument("--list", action="store_true", help="Print per-file ORT_API_STATUS_IMPL definition counts.")
    args = parser.parse_args()
    roots = args.root or [
        repo_root / "onnxruntime" / "core",
        repo_root / "orttraining" / "orttraining" / "training_api",
    ]
    roots = [(repo_root / root).resolve() for root in roots]
    required = (
        roots
        if args.root
        else [
            repo_root / "onnxruntime" / "core" / "session",
            repo_root / "onnxruntime" / "core" / "framework",
            repo_root / "onnxruntime" / "core" / "providers",
            repo_root / "onnxruntime" / "core" / "util",
            roots[1],
        ]
    )
    for root in required:
        if not root.is_dir():
            print(f"error: root directory not found: {display_path(root, repo_root)}", file=sys.stderr)
            return 2

    scan_errors = []
    findings = []
    counts = dict.fromkeys(required, 0)
    checked = 0

    def report_walk_error(exc: OSError) -> None:
        scan_errors.append(f"could not enumerate sources: {exc}")

    paths = {
        Path(directory) / name
        for root in roots
        for directory, _, files in os.walk(root, onerror=report_walk_error)
        for name in files
        if name.endswith(".cc")
    }
    for path in sorted(paths):
        rel = display_path(path, repo_root)
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            scan_errors.append(f"{rel}: could not read source: {exc}")
            continue
        count, diagnostics = check_source(text)
        checked += count
        for root in required:
            if path.is_relative_to(root):
                counts[root] += count
        if args.list and count:
            print(f"{rel}: {count} ORT_API_STATUS_IMPL definition(s)")
        findings.extend(f"{rel}: {diagnostic}" for diagnostic in diagnostics)

    for finding in findings:
        print(f"warning: {finding}", file=sys.stderr)
    print(f"Audited {checked} ORT_API_STATUS_IMPL definition(s); {len(findings)} advisory finding(s).")
    for root, count in counts.items():
        if count == 0:
            scan_errors.append(f"{display_path(root, repo_root)}: no ORT_API_STATUS_IMPL definitions found")
    for error in scan_errors:
        print(f"error: {error}", file=sys.stderr)
    return 2 if scan_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
