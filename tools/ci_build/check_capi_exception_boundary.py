#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Verify exception boundaries on status-returning C API entry points.

Each ORT_API_STATUS_IMPL definition must contain an ORT_API_IMPL_BEGIN (or a
legacy API_IMPL_BEGIN or tensor opener) followed by ORT_API_IMPL_END in the
same function.
Unlike counting macros per file, this also detects a function missing both.
Void and other non-status C APIs are not covered by this check.

The default scan includes onnxruntime/core and orttraining/orttraining/training_api.
Use --root to scan a different directory (relative to the repository or absolute).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_ORT_API_ENTRY_RE = re.compile(r"\bORT_API_STATUS_IMPL\s*\(")
_ORT_API_OPEN_RE = re.compile(
    r"\b(?:ORT_API_IMPL_BEGIN|API_IMPL_BEGIN|ORT_TENSOR_READ_API_BEGIN|ORT_TENSOR_READWRITE_API_BEGIN)\b"
)
_ORT_API_CLOSE_RE = re.compile(r"\b(?:ORT_API_IMPL_END|API_IMPL_END)\b")
_ORT_API_DIRECTIVE_RE = re.compile(r"(?m)^[ \t]*#[^\n]*(?:\n|$)")
_ORT_API_IGNORED_RE = re.compile(
    r"(?m)^[ \t]*#define\b(?:[^\n]*\\\n)*[^\n]*"
    r'|R"(?P<delimiter>[^()\s\\]{0,16})\([\s\S]*?\)(?P=delimiter)"'
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])*'"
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
    raise ValueError(f"unclosed {opening} at line {text.count(chr(10), 0, start) + 1}")


def check_source(text: str) -> tuple[int, list[str]]:
    """Return the number of entry points and diagnostics for unguarded definitions."""
    code = _code_only(text)
    errors = []
    checked = 0
    for match in _ORT_API_ENTRY_RE.finditer(code):
        open_paren = code.index("(", match.start(), match.end())
        try:
            end_paren = _matching_delimiter(code, open_paren, "(", ")")
        except ValueError as exc:
            errors.append(str(exc))
            continue
        body_start = code.find("{", end_paren + 1)
        if body_start < 0 or ";" in code[end_paren + 1 : body_start]:
            errors.append(f"line {code.count(chr(10), 0, match.start()) + 1}: entry point has no body")
            continue
        try:
            body_end = _matching_delimiter(code, body_start, "{", "}")
        except ValueError as exc:
            errors.append(str(exc))
            continue
        checked += 1
        body = code[body_start + 1 : body_end]
        opens = list(_ORT_API_OPEN_RE.finditer(body))
        closes = list(_ORT_API_CLOSE_RE.finditer(body))
        if len(opens) != 1 or len(closes) != 1 or opens[0].start() >= closes[0].start():
            name = text[open_paren + 1 : end_paren].split(",", 1)[0].strip()
            line = code.count("\n", 0, match.start()) + 1
            errors.append(
                f"line {line}: {name}: expected one opening and one closing boundary "
                f"(found {len(opens)} opening, {len(closes)} closing)"
            )
            continue
        name = text[open_paren + 1 : end_paren].split(",", 1)[0].strip()
        line = code.count("\n", 0, match.start()) + 1
        if any(body[: macro.start()].count("{") != body[: macro.start()].count("}") for macro in (*opens, *closes)):
            errors.append(f"line {line}: {name}: boundary must enclose the entry point, not a nested block")
        before = _ORT_API_DIRECTIVE_RE.sub("", body[: opens[0].start()]).strip()
        after = _ORT_API_DIRECTIVE_RE.sub("", body[closes[0].end() :]).strip()
        if before or after not in ("", "return nullptr;"):
            errors.append(f"line {line}: {name}: executable code lies outside the exception boundary")
    return checked, errors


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
        help="Directory to scan (may be repeated; default: core/session and core/framework).",
    )
    parser.add_argument("--list", action="store_true", help="Print per-file entry-point counts.")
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
            print(f"error: root directory not found: {root}", file=sys.stderr)
            return 2

    errors = []
    checked = 0
    counts = dict.fromkeys(required, 0)
    for path in sorted({path for root in roots for path in root.rglob("*.cc")}):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            errors.append(f"{display_path(path, repo_root)}: could not read source: {exc}")
            continue
        count, diagnostics = check_source(text)
        checked += count
        for root in required:
            if path.is_relative_to(root):
                counts[root] += count
        rel = display_path(path, repo_root)
        if args.list and count:
            print(f"{rel}: {count} status-returning C API entry point(s)")
        errors.extend(f"{rel}: {diagnostic}" for diagnostic in diagnostics)

    print(f"Checked {checked} status-returning C API entry point(s).")
    for root, count in counts.items():
        if count == 0:
            errors.append(f"{display_path(root, repo_root)}: no C API entry points found; scan coverage is incomplete")
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
