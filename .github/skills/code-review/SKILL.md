---
name: code-review
description: "Review ONNX Runtime pull requests, branches, commits, patches, and working-tree changes for actionable findings and missing tests."
---

# Reviewing ONNX Runtime Code Changes

Use this skill for code review. The [Review standards](#review-standards) apply to every review, including reviews
performed with other review skills. The [Workflow](#workflow) is the single-agent review procedure.

## Review standards

### Applicable instructions and skills

Read every `.github/instructions/**/*.instructions.md` file whose `applyTo` scope matches a changed path. Also load each
domain skill whose description matches the changed subsystem or behavior.

If no instructions file or domain skill matches a changed path, proceed using general ONNX Runtime and
language-specific conventions.

### Analysis

Review the diff in context, including controlling code, relevant callers, and affected tests. Trace inputs through the
changed behavior to externally visible results or failure modes.

Distinguish defects introduced by the change from pre-existing issues.

Ensure coverage of all the following:

- correctness and security;
- ABI and API compatibility;
- memory safety and concurrency;
- portability across supported platforms and configurations;
- missing tests for behavior changed by the diff.

Also report actionable clarity and maintainability concerns, even when they are not correctness defects.

Do not report formatting issues already enforced by repository tooling.

Do not modify reviewed code unless the user explicitly requests it.

### Findings

Report each actionable finding separately. Each finding must include:

- the file and line where the finding applies;
- concrete evidence or a triggering scenario;
- the resulting impact;
- an actionable correction.

If no actionable findings are found, say so explicitly.

### Posting comments

Post each finding as an inline comment when supported. In interactive sessions, report findings to the user first and
post review comments only after the user confirms.

Before posting:

- confirm the review covered exactly the pull request's current head commit, with no local changes. If it did not, do
  not post; report the findings to the user instead;
- confirm each comment anchor is a line in the pull request diff;
- check existing review comments and drop or adjust findings they already cover;
- submit all comments as one review with event `COMMENT`, unless the user requests otherwise.

Use the host's pull request review tool when one is available. Otherwise use
[`scripts/post_review_with_gh_cli.py`](scripts/post_review_with_gh_cli.py), which performs these checks with the `gh`
CLI. The script requires Python and an authenticated `gh` CLI session. Run it without `--post` first to preview
the review. After posting, read the review back and confirm each comment's placement and body; the script does
this automatically.

## Workflow

### 1. Establish the review scope

Determine the review base before analyzing the change. Identify the exact commits or working-tree state being reviewed,
then enumerate all changed files.

If no changed files are found, respond with: "No changes detected. Please specify a commit range, branch, or patch to
review."

Load the [applicable instructions and skills](#applicable-instructions-and-skills) for the changed paths.

### 2. Choose the review type

- If the user requests a lead-plus-specialists, deep, or orchestrated review and you can launch independent
  subagents, switch to the `orchestrated-code-review` skill.
- If the user requests one but you cannot launch independent subagents, continue with this workflow and tell the user
  that an orchestrated review is not available in this environment.
- Otherwise, if the change makes substantial changes in at least three areas, continue with this workflow and
  recommend an orchestrated follow-up in step 4.
- Otherwise, continue with this workflow.

Areas are parts of the codebase that need different expertise to review, such as public API headers, core runtime, an
individual execution provider, build and CI, language bindings, tests and test tooling, or documentation. A
substantial change adds or changes behavior that a reviewer must trace on its own, such as new logic, a new component,
or a reworked code path, not incidental edits such as plumbing an option through, renames, or small call-site updates.
A large change confined to one or two areas, and a small change that touches several areas lightly, do not need an
orchestrated follow-up. An orchestrated review costs several times as much and takes several times as long, so do not
start one without the user's agreement.

### 3. Analyze changed behavior

Analyze the change as described in [Analysis](#analysis).

### 4. Report findings

Present the findings to the user as described in [Findings](#findings) and [Posting comments](#posting-comments).

If step 2 called for an orchestrated follow-up, begin your response with the following sentence. Do not include it in
posted comments.

> This change makes substantial changes in <areas>. I recommend a follow-up review with the
> `orchestrated-code-review` skill, started in a new session so that it has a fresh context.
