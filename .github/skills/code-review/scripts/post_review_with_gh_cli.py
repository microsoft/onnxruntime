#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Validate and post inline pull request review comments as a single review with the gh CLI.

Input is a JSON file:

    {
      "repo": "microsoft/onnxruntime",
      "pr": 12345,
      "commit": "<reviewed head commit SHA>",
      "body": "Optional review summary.",
      "comments": [
        {"path": "onnxruntime/core/foo.cc", "line": 42, "body": "Finding text."},
        {"path": "onnxruntime/core/bar.cc", "start_line": 10, "line": 12, "side": "RIGHT",
         "body_file": "bar_finding.md"}
      ]
    }

`repo` defaults to the current gh repository. `side` defaults to RIGHT. `body_file` is resolved relative to the input
file. Writing comment bodies in files or JSON strings avoids shell quoting and newline escaping problems.

The script previews the review by default. Pass --post to submit it, then read it back and verify each comment's
placement and body.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

SIDES = ("LEFT", "RIGHT")
EVENTS = ("COMMENT", "REQUEST_CHANGES", "APPROVE")
PAGE_SIZE = 100

_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")

_REVIEW_THREADS_QUERY = """
query($owner: String!, $name: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviewThreads(first: 100, after: $cursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          path line diffSide startLine startDiffSide
          comments(first: 1) { nodes { databaseId } }
        }
      }
    }
  }
}
"""

GhRunner = Callable[[Sequence[str], str | None], str]


class ReviewError(Exception):
    """A validation, GitHub, or read-back failure."""


class UsageError(Exception):
    """Malformed input."""


def run_gh(args: Sequence[str], stdin: str | None = None) -> str:
    result = subprocess.run(
        ["gh", *args],
        input=stdin.encode("utf-8") if stdin is not None else None,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise ReviewError(f"gh {' '.join(args)} failed: {stderr}")
    return result.stdout.decode("utf-8")


@dataclass
class Comment:
    path: str
    line: int
    side: str
    body: str
    start_line: int | None = None

    def location(self) -> str:
        lines = f"{self.start_line}-{self.line}" if self.start_line is not None else str(self.line)
        return f"{self.path}:{lines} ({self.side})"

    def to_payload(self) -> dict:
        payload = {"path": self.path, "line": self.line, "side": self.side, "body": self.body}
        if self.start_line is not None:
            payload["start_line"] = self.start_line
            payload["start_side"] = self.side
        return payload


@dataclass
class Review:
    pr: int
    commit: str
    body: str
    comments: list[Comment]
    repo: str | None = None


@dataclass
class DiffLines:
    """Commentable lines mapped to the containing hunk and diff position."""

    lines: dict[str, dict[int, int]] = field(default_factory=lambda: {side: {} for side in SIDES})
    positions: dict[str, dict[int, int]] = field(default_factory=lambda: {side: {} for side in SIDES})


def parse_patch(patch: str) -> DiffLines:
    diff_lines = DiffLines()
    left = right = 0
    hunk = -1
    position = 0
    for text in patch.splitlines():
        header = _HUNK_HEADER.match(text)
        if header:
            hunk += 1
            left, right = int(header.group(1)), int(header.group(2))
            continue
        if hunk < 0 or text.startswith("\\"):
            continue
        position += 1
        if text.startswith("-"):
            diff_lines.lines["LEFT"][left] = hunk
            diff_lines.positions["LEFT"][left] = position
            left += 1
        elif text.startswith("+"):
            diff_lines.lines["RIGHT"][right] = hunk
            diff_lines.positions["RIGHT"][right] = position
            right += 1
        else:
            diff_lines.lines["LEFT"][left] = hunk
            diff_lines.lines["RIGHT"][right] = hunk
            diff_lines.positions["LEFT"][left] = position
            diff_lines.positions["RIGHT"][right] = position
            left += 1
            right += 1
    return diff_lines


# (path, line, side, (start_line, start_side) for multi-line comments, else None)
Placement = tuple[str, int, str, tuple[int, str] | None]


def _placement(path, line, side, start_line, start_side) -> Placement | None:
    if line is None or side is None:
        return None
    start = None if start_line is None or start_line == line else (start_line, start_side or side)
    return (path, line, side, start)


def _require_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise UsageError(f"{name} must be a positive integer")
    return value


def _load_comment(raw, name: str, base_dir: Path) -> Comment:
    if not isinstance(raw, dict):
        raise UsageError(f"{name} must be an object")
    path = raw.get("path")
    if not isinstance(path, str) or not path:
        raise UsageError(f"{name}.path must be a non-empty string")
    line = _require_int(raw.get("line"), f"{name}.line")
    side = raw.get("side", "RIGHT")
    if side not in SIDES:
        raise UsageError(f"{name}.side must be LEFT or RIGHT")
    start_line = raw.get("start_line")
    if start_line is not None:
        start_line = _require_int(start_line, f"{name}.start_line")
        if start_line >= line:
            raise UsageError(f"{name}.start_line must be less than line")

    if ("body" in raw) == ("body_file" in raw):
        raise UsageError(f"{name} must have exactly one of body or body_file")
    if "body" in raw:
        body = raw["body"]
        if not isinstance(body, str):
            raise UsageError(f"{name}.body must be a string")
    else:
        body_file = base_dir / str(raw["body_file"])
        try:
            body = body_file.read_text(encoding="utf-8")
        except OSError as e:
            raise UsageError(f"cannot read {name}.body_file {body_file}: {e}") from e
    if not body.strip():
        raise UsageError(f"{name} has an empty body")

    return Comment(path, line, side, body, start_line)


def load_review(path: Path) -> Review:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise UsageError(f"cannot read {path}: {e}") from e
    if not isinstance(data, dict):
        raise UsageError("input must be a JSON object")

    pr = _require_int(data.get("pr"), "pr")
    commit = data.get("commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-fA-F]{7,40}", commit):
        raise UsageError("commit must be a commit SHA")
    repo = data.get("repo")
    if repo is not None and (not isinstance(repo, str) or not re.fullmatch(r"[^/\s]+/[^/\s]+", repo)):
        raise UsageError("repo must have the form owner/name")
    body = data.get("body", "")
    if not isinstance(body, str):
        raise UsageError("body must be a string")

    raw_comments = data.get("comments")
    if not isinstance(raw_comments, list) or not raw_comments:
        raise UsageError("comments must be a non-empty list")
    comments = [_load_comment(raw, f"comments[{i}]", path.parent) for i, raw in enumerate(raw_comments)]

    return Review(pr=pr, commit=commit.lower(), body=body, comments=comments, repo=repo)


class GitHub:
    def __init__(self, runner: GhRunner = run_gh):
        self._runner = runner

    def get(self, endpoint: str):
        return json.loads(self._runner(["api", endpoint], None))

    def get_all(self, endpoint: str) -> list:
        items = []
        page = 1
        separator = "&" if "?" in endpoint else "?"
        while True:
            batch = self.get(f"{endpoint}{separator}per_page={PAGE_SIZE}&page={page}")
            items.extend(batch)
            if len(batch) < PAGE_SIZE:
                return items
            page += 1

    def post(self, endpoint: str, payload: dict):
        return json.loads(self._runner(["api", "--method", "POST", endpoint, "--input", "-"], json.dumps(payload)))

    def review_threads(self, repo: str, pr: int) -> dict[int, Placement]:
        """Map each review thread's first comment ID to the thread's placement."""
        owner, name = repo.split("/")
        threads = {}
        cursor = None
        while True:
            request = {
                "query": _REVIEW_THREADS_QUERY,
                "variables": {"owner": owner, "name": name, "number": pr, "cursor": cursor},
            }
            response = json.loads(self._runner(["api", "graphql", "--input", "-"], json.dumps(request)))
            if response.get("errors"):
                raise ReviewError(f"GraphQL review thread query failed: {response['errors']}")
            connection = response["data"]["repository"]["pullRequest"]["reviewThreads"]
            for thread in connection["nodes"]:
                first_comments = thread["comments"]["nodes"]
                if first_comments:
                    threads[first_comments[0]["databaseId"]] = _placement(
                        thread["path"], thread["line"], thread["diffSide"], thread["startLine"], thread["startDiffSide"]
                    )
            if not connection["pageInfo"]["hasNextPage"]:
                return threads
            cursor = connection["pageInfo"]["endCursor"]

    def current_repo(self) -> str:
        return self._runner(["repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"], None).strip()


def validate(review: Review, github: GitHub, repo: str) -> tuple[str, list[str]]:
    """Return the full head SHA and any warnings. Raise ReviewError if the review cannot be posted as written."""
    pr_endpoint = f"repos/{repo}/pulls/{review.pr}"
    head = github.get(pr_endpoint)["head"]["sha"]
    if not head.lower().startswith(review.commit):
        raise ReviewError(f"PR head is {head}, but the review is for {review.commit}; review the new head first")

    patches = {item["filename"]: item.get("patch") for item in github.get_all(f"{pr_endpoint}/files")}
    diffs: dict[str, DiffLines] = {}
    errors = []
    for comment in review.comments:
        if comment.path not in patches:
            errors.append(f"{comment.location()}: file is not changed in the PR")
            continue
        if patches[comment.path] is None:
            errors.append(f"{comment.location()}: GitHub provides no diff for this file; comment in the review body")
            continue
        if comment.path not in diffs:
            diffs[comment.path] = parse_patch(patches[comment.path])
        hunks = diffs[comment.path].lines[comment.side]
        if comment.line not in hunks:
            errors.append(f"{comment.location()}: line {comment.line} is not in the diff")
        elif comment.start_line is not None:
            if comment.start_line not in hunks:
                errors.append(f"{comment.location()}: start_line {comment.start_line} is not in the diff")
            elif hunks[comment.start_line] != hunks[comment.line]:
                errors.append(f"{comment.location()}: start_line and line are in different diff hunks")
    if errors:
        raise ReviewError("invalid comment anchors:\n  " + "\n  ".join(errors))

    warnings = []
    existing = github.get_all(f"{pr_endpoint}/comments")
    for comment in review.comments:
        position = diffs[comment.path].positions[comment.side][comment.line]
        if any(
            item.get("path") == comment.path
            and (
                (item.get("line"), item.get("side")) == (comment.line, comment.side) or item.get("position") == position
            )
            for item in existing
        ):
            warnings.append(f"{comment.location()}: an existing review comment is on this line; check for duplicates")
    for name, text in [("review body", review.body)] + [(c.location(), c.body) for c in review.comments]:
        if "\\n" in text and "\n" not in text:
            warnings.append(f"{name}: contains a literal \\n but no line breaks; check the escaping")
    return head, warnings


def build_payload(review: Review, head: str, event: str) -> dict:
    payload = {"commit_id": head, "event": event, "comments": [c.to_payload() for c in review.comments]}
    if review.body:
        payload["body"] = review.body
    return payload


def preview(review: Review, repo: str, head: str, event: str) -> str:
    lines = [f"Review of {repo}#{review.pr} at {head} ({event}, {len(review.comments)} comments)"]
    if review.body:
        lines += ["", "Review body:", *(f"  {line}" for line in review.body.splitlines())]
    for comment in review.comments:
        lines += ["", comment.location(), *(f"  {line}" for line in comment.body.splitlines())]
    return "\n".join(lines)


def _normalize_body(body: str) -> str:
    return body.replace("\r\n", "\n").strip()


def post(review: Review, github: GitHub, repo: str, head: str, event: str) -> str:
    """Post the review, verify each comment's placement and body, and return the review URL."""
    pr_endpoint = f"repos/{repo}/pulls/{review.pr}"
    response = github.post(f"{pr_endpoint}/reviews", build_payload(review, head, event))
    review_ref = response.get("html_url") or str(response["id"])
    posted = github.get_all(f"{pr_endpoint}/reviews/{response['id']}/comments")

    if len(posted) != len(review.comments):
        raise ReviewError(
            f"review {review_ref} was posted, but read-back returned {len(posted)} of {len(review.comments)} comments"
        )

    placements = {
        item["id"]: _placement(
            item.get("path"), item.get("line"), item.get("side"), item.get("start_line"), item.get("start_side")
        )
        for item in posted
    }
    # The REST API can omit line and side metadata and return only a diff position; GraphQL review threads keep them.
    if any(placement is None for placement in placements.values()):
        threads = github.review_threads(repo, review.pr)
        for comment_id, placement in placements.items():
            if placement is None and comment_id in threads:
                placements[comment_id] = threads[comment_id]

    expected = Counter(
        (_placement(c.path, c.line, c.side, c.start_line, c.side), _normalize_body(c.body)) for c in review.comments
    )
    actual = Counter((placements[item["id"]], _normalize_body(item.get("body", ""))) for item in posted)
    if expected != actual:
        missing = [_describe(key) for key in (expected - actual).elements()]
        unexpected = [_describe(key) for key in (actual - expected).elements()]
        raise ReviewError(
            f"review {review_ref} was posted, but read-back does not match the request; "
            f"missing: {missing}, unexpected: {unexpected}"
        )
    return review_ref


def _describe(key: tuple[Placement | None, str]) -> str:
    placement, body = key
    snippet = body.splitlines()[0][:60] if body else ""
    if placement is None:
        return f"<unknown placement> {snippet!r}"
    path, line, side, start = placement
    lines = f"{start[0]}-{line}" if start else str(line)
    return f"{path}:{lines} ({side}) {snippet!r}"


def main(argv: Sequence[str] | None = None, runner: GhRunner = run_gh) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="review JSON file")
    parser.add_argument("--post", action="store_true", help="submit the review; without this, only preview it")
    parser.add_argument("--event", choices=EVENTS, default="COMMENT", help="review event (default: COMMENT)")
    args = parser.parse_args(argv)

    try:
        review = load_review(args.input)
    except UsageError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_USAGE

    github = GitHub(runner)
    try:
        repo = review.repo or github.current_repo()
        head, warnings = validate(review, github, repo)
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        print(preview(review, repo, head, args.event))
        if not args.post:
            print("\nDry run only. Rerun with --post to submit this review.")
            return EXIT_OK
        review_ref = post(review, github, repo, head, args.event)
    except ReviewError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR

    print(f"\nPosted and verified {len(review.comments)} comments: {review_ref}")
    return EXIT_OK


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
