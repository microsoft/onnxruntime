# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import post_review_with_gh_cli as post_review

REPO = "owner/repo"
HEAD = "abcdef1234567890abcdef1234567890abcdef12"
PR = f"repos/{REPO}/pulls/7"

# Two hunks. RIGHT lines 10-13 are in hunk 0 (11 and 12 added); RIGHT lines 30-31 are in hunk 1.
# LEFT lines 10-12 are in hunk 0 (11 removed); LEFT lines 28-29 are in hunk 1.
PATCH = "\n".join(
    [
        "@@ -10,3 +10,4 @@ void F() {",
        " a",
        "-b",
        "+c",
        "+d",
        " e",
        "@@ -28,2 +30,2 @@",
        " f",
        " g",
        "\\ No newline at end of file",
    ]
)


class FakeGh:
    def __init__(self, head=HEAD, files=None, existing=None, posted=None, threads=None):
        self.responses = {
            PR: {"head": {"sha": head}},
            f"{PR}/files": files if files is not None else [{"filename": "src/a.cc", "patch": PATCH}],
            f"{PR}/comments": existing or [],
            f"{PR}/reviews/99/comments": posted,
        }
        self.threads = threads or []
        self.calls = []

    def __call__(self, args, stdin):
        self.calls.append((list(args), stdin))
        if args[:2] == ["api", "graphql"]:
            connection = {"pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": self.threads}
            return json.dumps({"data": {"repository": {"pullRequest": {"reviewThreads": connection}}}})
        if args[:3] == ["api", "--method", "POST"]:
            if self.responses[f"{PR}/reviews/99/comments"] is None:
                payload = json.loads(stdin)
                self.responses[f"{PR}/reviews/99/comments"] = [
                    {
                        "id": 1000 + i,
                        "path": c["path"],
                        "line": c["line"],
                        "side": c["side"],
                        "start_line": c.get("start_line"),
                        "start_side": c.get("start_side"),
                        "body": c["body"],
                    }
                    for i, c in enumerate(payload["comments"])
                ]
            return json.dumps({"id": 99, "html_url": "https://example/review/99"})
        endpoint, _, query = args[1].partition("?")
        response = self.responses[endpoint]
        if "page=" in query and not query.endswith("page=1"):
            response = []
        return json.dumps(response)

    def posts(self):
        return [json.loads(stdin) for args, stdin in self.calls if "POST" in args]

    def graphql_calls(self):
        return [args for args, _ in self.calls if args[:2] == ["api", "graphql"]]


def thread(comment_id, line, side, start_line=None, start_side=None, path="src/a.cc"):
    return {
        "path": path,
        "line": line,
        "diffSide": side,
        "startLine": start_line,
        "startDiffSide": start_side,
        "comments": {"nodes": [{"databaseId": comment_id}]},
    }


class PostReviewTest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.dir = Path(self._dir.name)

    def tearDown(self):
        self._dir.cleanup()

    def run_main(self, review, gh, *args):
        input_path = self.dir / "review.json"
        input_path.write_text(json.dumps(review), encoding="utf-8")
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = post_review.main([str(input_path), *args], runner=gh)
        return code, stdout.getvalue(), stderr.getvalue()

    @staticmethod
    def review(*comments, commit=HEAD[:12], body=""):
        return {"repo": REPO, "pr": 7, "commit": commit, "body": body, "comments": list(comments)}

    def test_parse_patch_maps_lines_to_sides_and_hunks(self):
        parsed = post_review.parse_patch(PATCH)
        lines = parsed.lines
        self.assertEqual(lines["RIGHT"], {10: 0, 11: 0, 12: 0, 13: 0, 30: 1, 31: 1})
        self.assertEqual(lines["LEFT"], {10: 0, 11: 0, 12: 0, 28: 1, 29: 1})
        self.assertEqual(parsed.positions["RIGHT"], {10: 1, 11: 3, 12: 4, 13: 5, 30: 6, 31: 7})
        self.assertEqual(parsed.positions["LEFT"], {10: 1, 11: 2, 12: 5, 28: 6, 29: 7})

    def test_post_submits_one_comment_review_and_verifies_it(self):
        gh = FakeGh()
        review = self.review(
            {"path": "src/a.cc", "line": 12, "body": "first\nsecond"},
            {"path": "src/a.cc", "start_line": 30, "line": 31, "body": "range"},
            {"path": "src/a.cc", "line": 11, "side": "LEFT", "body": "removed"},
            body="summary",
        )
        code, stdout, _ = self.run_main(review, gh, "--post")

        self.assertEqual(code, post_review.EXIT_OK)
        self.assertIn("https://example/review/99", stdout)
        posts = gh.posts()
        self.assertEqual(len(posts), 1)
        self.assertEqual(posts[0]["commit_id"], HEAD)
        self.assertEqual(posts[0]["event"], "COMMENT")
        self.assertEqual(posts[0]["body"], "summary")
        self.assertEqual(posts[0]["comments"][0]["body"], "first\nsecond")
        self.assertEqual(
            posts[0]["comments"][1],
            {"path": "src/a.cc", "line": 31, "side": "RIGHT", "body": "range", "start_line": 30, "start_side": "RIGHT"},
        )

    def test_dry_run_does_not_post(self):
        gh = FakeGh()
        code, stdout, _ = self.run_main(self.review({"path": "src/a.cc", "line": 12, "body": "x"}), gh)
        self.assertEqual(code, post_review.EXIT_OK)
        self.assertIn("src/a.cc:12 (RIGHT)", stdout)
        self.assertEqual(gh.posts(), [])

    def test_head_mismatch_fails(self):
        gh = FakeGh(head="1" * 40)
        code, _, stderr = self.run_main(self.review({"path": "src/a.cc", "line": 12, "body": "x"}), gh, "--post")
        self.assertEqual(code, post_review.EXIT_ERROR)
        self.assertIn("PR head", stderr)
        self.assertEqual(gh.posts(), [])

    def test_invalid_anchors_fail(self):
        gh = FakeGh(files=[{"filename": "src/a.cc", "patch": PATCH}, {"filename": "img.png"}])
        review = self.review(
            {"path": "src/a.cc", "line": 20, "body": "outside diff"},
            {"path": "src/a.cc", "line": 13, "side": "LEFT", "body": "wrong side"},
            {"path": "src/a.cc", "start_line": 13, "line": 30, "body": "spans hunks"},
            {"path": "src/other.cc", "line": 1, "body": "not in PR"},
            {"path": "img.png", "line": 1, "body": "no patch"},
        )
        code, _, stderr = self.run_main(review, gh, "--post")

        self.assertEqual(code, post_review.EXIT_ERROR)
        self.assertIn("src/a.cc:20 (RIGHT): line 20 is not in the diff", stderr)
        self.assertIn("src/a.cc:13 (LEFT): line 13 is not in the diff", stderr)
        self.assertIn("different diff hunks", stderr)
        self.assertIn("file is not changed in the PR", stderr)
        self.assertIn("no diff for this file", stderr)
        self.assertEqual(gh.posts(), [])

    def test_warns_on_existing_comment_and_literal_newline(self):
        gh = FakeGh(existing=[{"path": "src/a.cc", "line": 12, "side": "RIGHT"}])
        code, _, stderr = self.run_main(self.review({"path": "src/a.cc", "line": 12, "body": "a\\nb"}), gh)
        self.assertEqual(code, post_review.EXIT_OK)
        self.assertIn("existing review comment", stderr)
        self.assertIn("literal \\n", stderr)

    def test_warns_on_existing_comment_with_legacy_position(self):
        gh = FakeGh(existing=[{"path": "src/a.cc", "position": 4}])
        code, _, stderr = self.run_main(self.review({"path": "src/a.cc", "line": 12, "body": "x"}), gh)
        self.assertEqual(code, post_review.EXIT_OK)
        self.assertIn("existing review comment", stderr)

    def test_read_back_placement_mismatch_fails(self):
        gh = FakeGh(posted=[{"id": 1, "path": "src/a.cc", "line": 13, "side": "RIGHT", "body": "x"}])
        code, _, stderr = self.run_main(self.review({"path": "src/a.cc", "line": 12, "body": "x"}), gh, "--post")
        self.assertEqual(code, post_review.EXIT_ERROR)
        self.assertIn("does not match the request", stderr)
        self.assertIn("src/a.cc:12 (RIGHT)", stderr)

    def test_read_back_body_mismatch_fails(self):
        gh = FakeGh(posted=[{"id": 1, "path": "src/a.cc", "line": 12, "side": "RIGHT", "body": "first\\nsecond"}])
        review = self.review({"path": "src/a.cc", "line": 12, "body": "first\nsecond"})
        code, _, stderr = self.run_main(review, gh, "--post")
        self.assertEqual(code, post_review.EXIT_ERROR)
        self.assertIn("does not match the request", stderr)

    def test_position_only_read_back_uses_graphql_threads(self):
        posted = [
            {"id": 1, "path": "src/a.cc", "position": 2, "body": "single line"},
            {"id": 2, "path": "src/a.cc", "position": 7, "body": "range\r\n"},
        ]
        gh = FakeGh(posted=posted, threads=[thread(1, 11, "LEFT", 11), thread(2, 31, "RIGHT", 30, "RIGHT")])
        review = self.review(
            {"path": "src/a.cc", "line": 11, "side": "LEFT", "body": "single line"},
            {"path": "src/a.cc", "start_line": 30, "line": 31, "body": "range"},
        )

        code, stdout, stderr = self.run_main(review, gh, "--post")

        self.assertEqual(code, post_review.EXIT_OK, stderr)
        self.assertIn("Posted and verified 2 comments", stdout)
        self.assertEqual(len(gh.graphql_calls()), 1)

    def test_position_only_read_back_with_wrong_thread_range_fails(self):
        posted = [{"id": 2, "path": "src/a.cc", "position": 7, "body": "range"}]
        gh = FakeGh(posted=posted, threads=[thread(2, 31, "RIGHT", 31)])
        review = self.review({"path": "src/a.cc", "start_line": 30, "line": 31, "body": "range"})

        code, _, stderr = self.run_main(review, gh, "--post")

        self.assertEqual(code, post_review.EXIT_ERROR)
        self.assertIn("src/a.cc:30-31 (RIGHT)", stderr)

    def test_body_file_is_relative_to_input(self):
        (self.dir / "finding.md").write_text("line one\n\n`code`\n", encoding="utf-8")
        gh = FakeGh()
        code, _, _ = self.run_main(
            self.review({"path": "src/a.cc", "line": 12, "body_file": "finding.md"}), gh, "--post"
        )
        self.assertEqual(code, post_review.EXIT_OK)
        self.assertEqual(gh.posts()[0]["comments"][0]["body"], "line one\n\n`code`\n")

    def test_malformed_input_is_usage_error(self):
        gh = FakeGh()
        code, _, stderr = self.run_main(
            self.review({"path": "src/a.cc", "line": 12, "body": "x", "body_file": "y"}), gh
        )
        self.assertEqual(code, post_review.EXIT_USAGE)
        self.assertIn("exactly one of body or body_file", stderr)
        self.assertEqual(gh.calls, [])


if __name__ == "__main__":
    unittest.main()
