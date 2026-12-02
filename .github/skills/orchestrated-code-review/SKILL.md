---
name: orchestrated-code-review
description: |
  Coordinate high-coverage reviews of large or cross-cutting ONNX Runtime changes using bounded domain specialist
  subagents, an adversarial integration review, and independent verification of every finding. Requires an agent
  environment that can launch independent subagents. Use for large PRs, architectural changes, public API plus
  implementation changes, changes spanning multiple providers, build configurations, or platforms, or when the user
  requests a lead-plus-specialists, deep, or orchestrated review. Do not use for a small diff whose correctness follows
  one continuous call path unless the user requests it.
---

# Orchestrated ONNX Runtime Code Review

Use this workflow to review changes that are too broad or cross-cutting for one agent to examine deeply within one
context window.

The lead agent owns the review from scope selection through the final report. Dividing work across subagents bounds
the context each agent needs: domain specialists provide depth, an adversarial reviewer looks for missed interactions,
and independent verification controls false positives.

Load these references only when the corresponding step needs them:

- [`references/schemas.md`](references/schemas.md) - review plan, candidate, and verification formats.
- [`references/prompts.md`](references/prompts.md) - specialist, adversarial, and verifier prompts.

## When to use

This workflow requires the ability to launch independent subagents that can read the repository. If subagents are
unavailable, do not attempt a single-context approximation; follow the `code-review` skill's workflow instead and tell
the user that the orchestrated review was not performed.

If the user explicitly requests an orchestrated review, proceed unless subagents are unavailable. Otherwise, if the
diff follows one coherent call path in one subsystem, has no meaningful configuration cross-product, and does not
introduce public API or architectural changes, follow the `code-review` skill's workflow instead.

## Core rules

1. Load the `code-review` skill and apply its Review standards. This skill replaces its Workflow and adds the rules in
   [Relationship to `code-review`](#relationship-to-code-review).
2. Keep the current agent as the lead. Launch subagents directly; do not delegate the lead role to a nested agent.
3. Keep the lead's context small. Subagents write full results to review artifacts and return only compact summaries.
4. Give each subagent only the context it needs, including the specific guidance files that apply to it. Do not give
   specialists the full plan or ask them to discover applicable guidance themselves.
5. Do not expose one specialist's conclusions to another.
6. Every candidate finding needs a concrete trigger, a reachable path, an impact, and a correction.
7. A reviewer other than the originator verifies every candidate.
8. Do not modify reviewed code unless the user explicitly requests it.

## Relationship to `code-review`

- **Posting:** follow the `code-review` posting rules, but post only accepted findings.
- **Maintainability:** specialists report localized, actionable maintainability concerns. The adversarial reviewer
  reviews the design of substantial new architecture. All maintainability candidates must meet the acceptance bar in
  [step 6](#6-verify-candidates).
- **Missing tests:** changed behavior with no test that would detect its regression is a finding. A *validation gap*
  is different: supported behavior that neither the change's executed tests nor this review exercised. Report them
  separately.

## 1. Freeze the scope

Resolve immutable commits. For a GitHub pull request, for example:

```text
git fetch origin main
git fetch origin pull/<N>/head:refs/review/pr-<N>
head       = git rev-parse refs/review/pr-<N>
base       = git rev-parse origin/main          # or the PR's actual target branch
merge_base = git merge-base <base> <head>
diff       = git diff <merge_base> <head>
```

All reviewers use the same range. Do not let subagents choose the base.

Every reviewer must read head-revision content. If the working tree is not at `head`, either create a detached worktree
with `git worktree add --detach <path> <head>` and point every subagent at it, or read files with
`git show <head>:<path>`. Submodules (`cmake/external/onnx`, `emsdk`, ...) need not be initialized for read-only review
unless the change touches them.

Do not check out `head` over a dirty working tree. Record any dirty paths; no agent may modify them.

Use existing PR comments or known findings only when the user asks to address or validate them.

## 2. Plan the review

Write a review plan (`plan.yaml`, format in [`references/schemas.md`](references/schemas.md)) that partitions the
change into domains. Each domain gets one specialist, so the number of specialists follows the breadth of the change.

Partition by coherent technical boundaries, such as a kernel family, an execution provider, an API surface, or build
files, not by generic labels such as security or performance. For each domain, record its paths, the instruction files
and skills that govern it, its contracts, the interfaces to trace, and the configurations to consider.

Before launching specialists, verify:

- every changed file belongs to one domain or has an explicit exclusion;
- generated files (for example, operator docs) and build registrations are accounted for;
- declarations, implementations, wrappers, and tests are connected;
- every cross-boundary contract has an owner;
- every matching instruction file and domain skill is assigned to at least one domain.

Ownership files are hints, not substitutes for tracing behavior. If the lead would own a long cross-boundary trace,
give it to its own specialist instead.

### Configurations to consider

Select only configuration axes that can change behavior for this change, and assign combinations by risk. Focus on
corners where several axes interact. Candidate ONNX Runtime axes:

| Axis | Example values |
|---|---|
| Build mode | full, `--minimal_build`, `--minimal_build extended` |
| Build options | `--disable_exceptions`, `--disable_contrib_ops`, `--disable_ml_ops`, training enabled |
| EP packaging | in-tree statically linked, shared-library provider, plugin EP |
| Target | Windows, Linux, macOS, iOS, Android, WebAssembly |
| Architecture | x64, arm64, x86 (32-bit) |
| Provider | CPU, CUDA, TensorRT, DirectML, WebGPU, QNN, CoreML, other |
| Lifecycle | success, partial failure, teardown, recreation after failure |
| Threading | same thread, cross thread, concurrent `Run` calls |
| Data | dtype (including fp16, bf16, quantized), rank, zero-size, dynamic shape, optional input/output |
| Input trust | well-formed model, malformed or adversarial model (shapes, attributes, external data paths) |
| API surface | C, C++, Python, C#, Java, JavaScript, Objective-C |

Rules:

- Treat a configuration as unsupported only with code or documented-contract evidence.
- Do not equate a successful build with runtime coverage.
- Statically reviewed but unexecuted behavior is a validation gap, not automatically a defect.
- List deliberately omitted combinations with a one-line reason.

## 3. Run specialist reviews

Launch specialists in parallel using the specialist prompt in [`references/prompts.md`](references/prompts.md). Give
each one its domain's paths, contracts, interfaces, configurations, guidance files, head-revision access, and artifact
path. Limit returned summaries to about 300 words.

While specialists run, the lead traces only the cross-boundary contracts it owns.

## 4. Audit coverage

When specialist summaries return:

1. Check that every planned path, contract, and configuration was covered, using the evidence in each specialist's
   artifact rather than its summary's claims.
2. Launch at most one follow-up round of narrowly scoped specialists for material gaps, splitting any domain its
   specialist could not cover. Record gaps remaining after that round as validation gaps.
3. Merge candidates with the same root cause, keeping the strongest trigger, impact, and correction. Keep correctness
   defects, missing tests, and maintainability concerns separate.

## 5. Run the adversarial integration review

After the audit, launch a distinct reviewer using the adversarial prompt in
[`references/prompts.md`](references/prompts.md). Give it the plan and the list of coverage gaps, but not the
specialists' conclusions. It owns omissions and cross-domain interactions, not a directory.

When the change introduces substantial architecture, such as a framework, registry, factory system, extension point,
significant indirection, competing mechanisms for the same operation, or cross-provider duplication, include the
design-review section of the prompt.

## 6. Verify candidates

Assign severity to every unique candidate:

| Severity | Meaning |
|---|---|
| critical | Memory-safety issue, exploitable behavior from untrusted models or inputs, hang or deadlock, or silent wrong results in a supported configuration. |
| high | Crash, ABI or public API break, resource leak on a common path, or regression of a supported configuration. |
| medium | Incorrect behavior on an uncommon supported path, missing error handling, or missing test for risky changed behavior. |
| low | Minor correctness or clarity issue with limited impact. |

Then verify each candidate with a reviewer other than its originator:

- **Low severity:** the lead verifies directly, unless the lead originated it.
- **Medium and above, or lead-originated:** send to a verifier subagent using the verifier prompt in
  [`references/prompts.md`](references/prompts.md). Candidates sharing a contract may be batched in one verifier.

Give the verifier the candidate's location, trigger, claimed impact, proposed correction, and relevant contract, but
not the originator's reasoning or a desired verdict.

Classify each candidate:

- **Accepted:** verdict Valid with confidence of at least 7. For critical and high findings, the lead also re-reads
  the cited code.
- **Validation gap:** a Plausible candidate, of any severity, that depends on an unexercised supported configuration.
  Report the configuration and the check that would exercise it.
- **Unresolved:** the lead's re-read contradicts a Valid verdict, a critical or high candidate is judged Valid with
  confidence below 7, or a critical or high candidate is judged Plausible at any confidence. Plausible means not
  disproven, so do not reject it. Report it with the evidence that would resolve it.
- **Rejected:** all others.

Accept a maintainability recommendation only when its cost is concrete and material, the simpler direction preserves
proven constraints, it is more than a naming or style preference, and it does not add a larger abstraction merely to
remove localized duplication.

Where practical, validate accepted findings with the smallest check that exercises the trigger: a targeted existing
test, a focused reproducer in a temporary or test-only context, or the affected build configuration. Otherwise rely on
static proof and say so. Do not claim runtime validation from a build-only CI lane. Use the `ort-build`, `ort-test`,
and `ort-lint` skills for commands.

## 7. Report

Keep artifacts under `<session-storage>/reviews/<change>-<head>/`, outside the repository unless the user asks
otherwise, using the layout in [`references/schemas.md`](references/schemas.md). Never include credentials, private
data, or unrelated source content.

The final report contains:

1. the commit range and a summary of the plan's domains;
2. configuration coverage, including omitted combinations and validation gaps;
3. accepted findings by severity, each with linked file and line, trigger, impact, correction, confidence, and a
   suggested regression test;
4. missing-test findings and maintainability recommendations;
5. unresolved candidates and the evidence needed to resolve them;
6. rejected candidates with short reasons;
7. validation performed and its limitations;
8. the artifact location.

If no actionable findings remain after verification, state that explicitly.
