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
HOST = "github.example"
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
    def __init__(self, head=HEAD, files=None, existing=None, posted=None, threads=None, *, next_head=None):
        self.responses = {
            PR: {"head": {"sha": head}},
            f"{PR}/files": files if files is not None else [{"filename": "src/a.cc", "patch": PATCH}],
            f"{PR}/comments": existing or [],
            f"{PR}/reviews/99/comments": posted,
        }
        self.threads = threads or []
        self.next_head = next_head
        self.calls = []

    def __call__(self, args, stdin):
        self.calls.append((list(args), stdin))
        if args[:2] == ["repo", "view"]:
            return json.dumps({"url": f"https://{HOST}/{REPO}", "nameWithOwner": REPO})
        if args[:3] != ["api", "--hostname", HOST]:
            raise AssertionError(f"unscoped GitHub API call: {args}")
        endpoint, _, query = args[3].partition("?")
        if endpoint == "graphql":
            connection = {"pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": self.threads}
            return json.dumps({"data": {"repository": {"pullRequest": {"reviewThreads": connection}}}})
        if args[4:6] == ["--method", "POST"]:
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
        response = self.responses[endpoint]
        if endpoint == PR and self.next_head is not None:
            self.responses[PR] = {"head": {"sha": self.next_head}}
        if "page=" in query and not query.endswith("page=1"):
            response = []
        return json.dumps(response)

    def posts(self):
        return [json.loads(stdin) for args, stdin in self.calls if "POST" in args]

    def graphql_calls(self):
        return [args for args, _ in self.calls if args[:4] == ["api", "--hostname", HOST, "graphql"]]


def thread(comment_id, line, side, start_line=None, start_side=None, path="src/a.cc", *, outdated=False):
    return {
        "path": path,
        "line": line,
        "diffSide": side,
        "startLine": start_line,
        "startDiffSide": start_side,
        "isOutdated": outdated,
        "comments": {"nodes": [{"id": comment_id}]},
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
        lines = post_review.parse_patch(PATCH)
        self.assertEqual(lines["RIGHT"], {10: 0, 11: 0, 12: 0, 13: 0, 30: 1, 31: 1})
        self.assertEqual(lines["LEFT"], {10: 0, 11: 0, 12: 0, 28: 1, 29: 1})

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
        post_index = next(i for i, (args, _) in enumerate(gh.calls) if "POST" in args)
        self.assertEqual(gh.calls[post_index - 1][0], ["api", "--hostname", HOST, PR])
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

    def test_head_change_after_initial_read_blocks_post_even_with_same_prefix(self):
        gh = FakeGh(next_head=HEAD[:-1] + "3")
        code, _, stderr = self.run_main(self.review({"path": "src/a.cc", "line": 12, "body": "x"}), gh, "--post")
        self.assertEqual(code, post_review.EXIT_ERROR)
        self.assertIn("PR head changed", stderr)
        self.assertEqual(gh.posts(), [])

    def test_checkout_and_host_qualified_targets_keep_host_through_read_back(self):
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                gh = FakeGh(
                    posted=[{"node_id": "comment-x", "path": "src/a.cc", "position": 4, "body": "x"}],
                    threads=[thread("comment-x", 12, "RIGHT")],
                )
                review = self.review({"path": "src/a.cc", "line": 12, "body": "x"})
                if explicit:
                    review["repo"] = f"{HOST}/{REPO}"
                else:
                    del review["repo"]
                code, stdout, stderr = self.run_main(review, gh, "--post")
                self.assertEqual(code, post_review.EXIT_OK, stderr)
                self.assertIn(f"{HOST}/{REPO}#7", stdout)
                self.assertEqual(f"{HOST}/{REPO}" in gh.calls[0][0], explicit)
                self.assertEqual(len(gh.posts()), 1)
                self.assertEqual(len(gh.graphql_calls()), 1)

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

    def test_position_only_existing_comment_blocks_exact_duplicate_at_submission(self):
        gh = FakeGh(
            existing=[{"node_id": "comment-x", "path": "src/a.cc", "position": 8, "body": "range"}],
            threads=[thread("comment-x", 31, "RIGHT", 30, "RIGHT")],
        )
        review = self.review({"path": "src/a.cc", "start_line": 30, "line": 31, "body": "range"})
        code, _, stderr = self.run_main(review, gh)
        self.assertEqual(code, post_review.EXIT_OK)
        self.assertIn("warning: exact duplicate", stderr)

        code, _, stderr = self.run_main(review, gh, "--post")
        self.assertEqual(code, post_review.EXIT_ERROR)
        self.assertIn("error: exact duplicate", stderr)
        self.assertEqual(gh.posts(), [])

    def test_outdated_thread_does_not_match_current_anchor(self):
        gh = FakeGh(
            existing=[{"node_id": "comment-x", "path": "src/a.cc", "position": None, "body": "x"}],
            threads=[thread("comment-x", 12, "RIGHT", outdated=True)],
        )
        review = self.review({"path": "src/a.cc", "line": 12, "body": "x"})
        code, _, stderr = self.run_main(review, gh, "--post")
        self.assertEqual(code, post_review.EXIT_OK)
        self.assertEqual(stderr, "")
        self.assertEqual(len(gh.posts()), 1)

    def test_unicode_separator_and_terminal_lf_do_not_create_diff_lines(self):
        gh = FakeGh(files=[{"filename": "src/a.cc", "patch": "@@ -1 +1 @@\n-old\n+new\u2028text\n"}])
        code, _, stderr = self.run_main(self.review({"path": "src/a.cc", "line": 2, "body": "x"}), gh)
        self.assertEqual(code, post_review.EXIT_ERROR)
        self.assertIn("line 2 is not in the diff", stderr)

    def test_duplicate_found_at_submission_blocks_entire_review(self):
        comment = {"path": "src/a.cc", "start_line": 30, "line": 31, "side": "RIGHT", "body": "range"}
        review = self.review(comment, {"path": "src/a.cc", "line": 12, "body": "new finding"})
        gh = FakeGh()
        code, _, _ = self.run_main(review, gh)
        self.assertEqual(code, post_review.EXIT_OK)
        gh.responses[f"{PR}/comments"] = [{**comment, "start_side": "RIGHT"}]
        code, _, stderr = self.run_main(review, gh, "--post")
        self.assertEqual(code, post_review.EXIT_ERROR)
        self.assertIn("exact duplicate", stderr)
        self.assertEqual(gh.posts(), [])

    def test_same_line_overlap_with_different_range_or_body_does_not_block_post(self):
        existing = {"path": "src/a.cc", "line": 31, "side": "RIGHT", "body": "range"}
        review = self.review({**existing, "start_line": 30})
        for gh in (
            FakeGh(existing=[existing]),
            FakeGh(
                existing=[{"node_id": "comment-x", "path": "src/a.cc", "position": 8, "body": "other"}],
                threads=[thread("comment-x", 31, "RIGHT", 30, "RIGHT")],
            ),
        ):
            with self.subTest(existing=gh.responses[f"{PR}/comments"]):
                code, _, stderr = self.run_main(review, gh, "--post")
                self.assertEqual(code, post_review.EXIT_OK)
                self.assertIn("existing review comment", stderr)
                self.assertEqual(len(gh.posts()), 1)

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
            {"id": 2**31, "node_id": "comment-x", "path": "src/a.cc", "position": 2, "body": "single line"},
            {"id": 2, "node_id": "comment-y", "path": "src/a.cc", "position": 8, "body": "range\r\n"},
        ]
        gh = FakeGh(
            posted=posted, threads=[thread("comment-x", 11, "LEFT", 11), thread("comment-y", 31, "RIGHT", 30, "RIGHT")]
        )
        review = self.review(
            {"path": "src/a.cc", "line": 11, "side": "LEFT", "body": "single line"},
            {"path": "src/a.cc", "start_line": 30, "line": 31, "body": "range"},
        )

        code, stdout, stderr = self.run_main(review, gh, "--post")

        self.assertEqual(code, post_review.EXIT_OK, stderr)
        self.assertIn("Posted and verified 2 comments", stdout)
        self.assertEqual(len(gh.graphql_calls()), 1)

    def test_position_only_read_back_with_wrong_thread_range_fails(self):
        posted = [{"id": 2, "node_id": "comment-y", "path": "src/a.cc", "position": 8, "body": "range"}]
        gh = FakeGh(posted=posted, threads=[thread("comment-y", 31, "RIGHT", 31)])
        review = self.review({"path": "src/a.cc", "start_line": 30, "line": 31, "body": "range"})

        code, _, stderr = self.run_main(review, gh, "--post")

        self.assertEqual(code, post_review.EXIT_ERROR)
        self.assertIn("src/a.cc:30-31 (RIGHT)", stderr)

    def test_failed_read_back_reports_posted_review_and_cause(self):
        review = self.review({"path": "src/a.cc", "line": 12, "body": "x"})

        def make_runner(fail_graphql, gh):
            def runner(args, stdin):
                if args[3].partition("?")[0] == ("graphql" if fail_graphql else f"{PR}/reviews/99/comments"):
                    if fail_graphql:
                        return json.dumps({"errors": [{"message": "read-back unavailable"}]})
                    raise post_review.ReviewError("HTTP 502: read-back unavailable")
                return gh(args, stdin)

            return runner

        for fail_graphql in (False, True):
            with self.subTest(fail_graphql=fail_graphql):
                gh = FakeGh(posted=[{"node_id": "comment-x", "path": "src/a.cc", "position": 4, "body": "x"}])
                code, _, stderr = self.run_main(review, make_runner(fail_graphql, gh), "--post")
                self.assertEqual(code, post_review.EXIT_ERROR)
                self.assertIn("https://example/review/99 was posted, not verified", stderr)
                self.assertIn("read-back unavailable", stderr)
                self.assertEqual(len(gh.posts()), 1)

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
