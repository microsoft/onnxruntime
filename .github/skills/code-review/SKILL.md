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

## Workflow

### 1. Establish the review scope

Determine the review base before analyzing the change. Identify the exact commits or working-tree state being reviewed,
then enumerate all changed files.

If no changed files are found, respond with: "No changes detected. Please specify a commit range, branch, or patch to
review."

Load the [applicable instructions and skills](#applicable-instructions-and-skills) for the changed paths.

If you can launch independent subagents, switch to the `orchestrated-code-review` skill when the change is a large PR,
an architectural change, a public API plus implementation change, or spans multiple providers, build configurations,
or platforms, or when the user requests a lead-plus-specialists, deep, or orchestrated review. Unless the user requests
it, do not switch for a small diff whose correctness follows one continuous call path.

### 2. Analyze changed behavior

Analyze the change as described in [Analysis](#analysis).

### 3. Report findings

Report findings as described in [Findings](#findings) and [Posting comments](#posting-comments).
