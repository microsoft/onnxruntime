---
name: orchestrated-code-review
description: |
  Coordinate high-coverage reviews of large ONNX Runtime changes that make substantial changes in several areas, using
  bounded domain specialist subagents, an adversarial integration review, and independent verification of every
  finding. Requires an agent environment that can launch independent subagents. Use when the user requests a
  lead-plus-specialists, deep, or orchestrated review, or agrees to one recommended by the `code-review` skill. Do not
  use for a change confined to one area, however large, unless the user requests it.
---

# Orchestrated ONNX Runtime Code Review

Use this workflow to review changes that are too broad or cross-cutting for one agent to examine deeply within one
context window.

The lead agent owns the review from scope selection through the final report. Dividing work across subagents bounds
the context each agent needs: domain specialists provide depth, an adversarial reviewer looks for missed interactions,
and independent verification controls false positives.

Load these references only when the corresponding step needs them:

- [`references/schemas.md`](references/schemas.md) - review plan and ledger formats.
- [`references/prompts.md`](references/prompts.md) - specialist, adversarial, and verifier prompts, including what
  each report must contain.

## When to use

This workflow requires the ability to launch independent subagents that can read the repository. If subagents are
unavailable, do not attempt a single-context approximation; follow the `code-review` skill's workflow instead and tell
the user that the orchestrated review was not performed.

## Core rules

1. Load the `code-review` skill and apply its Review standards. Follow this skill's workflow instead of
   `code-review`'s.
2. Keep the current agent as lead. It owns scope, specialist coordination, coverage, verification, and the final
   report. Launch specialists directly rather than delegating the lead role to a nested agent. If the session context
   is already long, recommend starting the review in a fresh session.
3. Keep reports concise and return them directly to the lead.
4. Give each subagent only the context it needs, including the specific guidance files that apply to it. Do not give
   specialists the full plan or ask them to discover applicable guidance themselves.
5. Do not expose one specialist's conclusions to another.
6. Every candidate finding needs a concrete trigger, a reachable path, an impact, and a correction.
7. A reviewer other than the originator verifies every candidate.

## 1. Freeze the scope

Resolve the base and head commits. For a GitHub pull request, for example:

```text
git fetch origin main
git fetch origin pull/<N>/head
head       = git rev-parse FETCH_HEAD        # resolve now; the next fetch overwrites FETCH_HEAD
base       = git rev-parse origin/main       # or the PR's actual target branch
merge_base = git merge-base <base> <head>
diff       = git diff <merge_base> <head>
```

All reviewers use the same range. Do not let subagents choose the base.

To review uncommitted changes, use the working tree as the head: diff it with `git diff <base>`, include untracked files
that belong to the change (`git status` lists them; `git diff` does not), and have reviewers read files from the
working tree. For staged changes only, use `git diff --cached <base>` and read files with `git show :<path>`. These
changes are not frozen, so tell the user at the start that edits made before the review finishes can make findings
inaccurate, and state in the final report that the review covered uncommitted changes.

Every reviewer must read head-revision content. If the working tree is not at `head`, either create a detached worktree
with `git worktree add --detach <path> <head>` and point every subagent at it, or read files with
`git show <head>:<path>`. Submodules (`cmake/external/onnx`, `emsdk`, ...) need not be initialized for read-only review
unless the change touches them.

Do not check out `head` over a dirty working tree. Record any dirty paths; no agent may modify them.

Use existing PR comments or known findings only when the user asks to address or validate them.

## 2. Plan the review

Write a review plan (`plan.yaml`, format in [`references/schemas.md`](references/schemas.md)) that divides the review
into domains. Each domain gets one specialist.

The review as a whole must cover every focus area in the `code-review` Analysis standard. The lead decides how to divide
that work. A domain may be a technical boundary, such as a kernel family, an execution provider, an API surface, or
build files; a focus area applied to defined paths, such as memory safety across a set of kernels; or both. Domains may
share paths when their focus areas differ. Never assign only a generic label, such as "security", without paths,
contracts, and interfaces.

For each domain, record its focus areas, paths, the instruction files and skills that govern it, its contracts, the
interfaces to trace, and the configurations to consider.

The plan is an initial assignment, not a complete map. Relevant code can extend well beyond the diff, so contracts,
dependencies, and sizing are best estimates. Specialists report what they discover and what they could not cover, and
the lead updates the plan during the coverage audit.

Before launching specialists, verify what is knowable from the diff:

- every changed file belongs to at least one domain or has an explicit exclusion;
- every Analysis focus area is assigned to at least one domain;
- every matching instruction file and domain skill is assigned to at least one domain;
- generated files (for example, operator docs) and build registrations are accounted for;
- every known cross-boundary contract has an owner.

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
each one its domain's focus areas, paths, contracts, interfaces, configurations, guidance files, and head-revision
access. Ask for one concise report directly to the lead.

While specialists run, the lead traces only the cross-boundary contracts it owns.

## 4. Audit coverage

When specialist reports return:

1. Add contracts and dependencies that specialists discovered outside their assignments to the plan, with owners.
2. Compare each report's coverage and configuration status against its assignment in the plan. Check every assigned
   focus area, path, contract, interface, and configuration; treat an omitted item as a coverage gap, not as covered.
   Do not infer coverage from a candidate list or a general claim that the domain was reviewed.
3. Decide how to handle each material gap: a gap that could hide a defect affecting merge readiness, including
   discovered contracts and assigned scope that specialists covered only partially or not at all. For each, either:
   - launch a follow-up specialist with a narrower domain;
   - run a targeted check, as described in [step 7](#7-triage-validation); or
   - accept the residual uncertainty, recording why and the check that would resolve it.

   Bound the number of follow-up rounds according to the change's risk and the remaining gaps. Record every gap left
   open as a validation gap with its disposition.
4. Record every candidate in the ledger (format in [`references/schemas.md`](references/schemas.md)) and keep it
   current through the final report. Merge candidates with the same root cause, keeping the strongest trigger, impact,
   and correction, and record which IDs were merged. Keep correctness defects, missing tests, and maintainability
   concerns separate.

Complete this coverage audit and record dispositions for material gaps before launching the adversarial reviewer.

## 5. Run the adversarial integration review

After the audit, launch a distinct reviewer using the adversarial prompt in
[`references/prompts.md`](references/prompts.md). Give it the plan and the list of coverage gaps, but not the
specialists' conclusions. It owns omissions and cross-domain interactions, not a directory. It returns one concise
report directly to the lead. Add its candidates to the ledger and include any new coverage gaps in the plan.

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

Record each candidate's reach separately from its severity: whether it affects a common path or only specific
supported configurations. Narrow reach does not lower severity; it informs priority and how the finding is reported.

Then verify each candidate with a reviewer other than its originator:

- **Low severity:** the lead verifies directly, unless the lead originated it.
- **Medium and above, or lead-originated:** send to a verifier subagent using the verifier prompt in
  [`references/prompts.md`](references/prompts.md). Candidates sharing a contract may be batched in one verifier.

Verify every distinct low-severity candidate, even when there are many. Give each a ledger disposition and include
accepted low-severity findings in the report.

Give the verifier the candidate's location, trigger, claimed impact, proposed correction, and relevant contract, but
not the originator's reasoning or a desired verdict. Verifiers return a compact result for each candidate, which the
lead records in the ledger. For critical and high candidates, also request concise code-based proof and the other
details listed in the verifier prompt; the lead records the decisive evidence in the ledger and final report.

Before classifying a candidate, the lead investigates material disagreements between reviewers against the pinned
revision. Record the decisive evidence in the ledger rather than choosing a verdict by majority vote. If code
inspection cannot settle the disagreement, use a targeted check where practical. If it remains unsettled, treat
the claim as `unconfirmed` and record the evidence still needed.

Classify each candidate using the first matching disposition:

- **Accepted:** verdict `valid`. For critical and high findings, the lead also re-reads the cited code and resolves
  any material disagreement before accepting the finding.
- **Validation gap:** an `unconfirmed` candidate that depends on an unexercised supported configuration.
  Report the configuration and the check that would exercise it.
- **Unresolved:** an `unconfirmed` candidate that is critical or high, or has a material disagreement the lead
  could not settle. Report it with the evidence that would resolve it.
- **Rejected:** verdict `invalid`, or an `unconfirmed` candidate that meets neither of the preceding rules.
  Record the reason; insufficient evidence is not disproof.

Accept a maintainability recommendation only when its cost is concrete and material, the simpler direction preserves
proven constraints, it is more than a naming or style preference, and it does not add a larger abstraction merely to
remove localized duplication.

## 7. Triage validation

Identify the accepted and unresolved candidates and the open material gaps most likely to affect merge readiness. For
each, where practical, run the smallest check that can confirm or refute it: a targeted existing test, a focused
reproducer in a temporary or test-only context, or the affected build configuration. Update the candidate's
classification or the gap's disposition with the result. Prefer these checks over additional static passes on low-risk
details.

When no check is practical, rely on static proof and say so. Do not claim runtime validation from a build-only CI lane.
Use the `ort-build`, `ort-test`, and `ort-lint` skills for commands.

## 8. Report

Keep the plan, ledger, and final report under `<session-storage>/reviews/<change>-<head>/`, outside the repository
unless the user asks otherwise, using the layout in [`references/schemas.md`](references/schemas.md). Never include
credentials, private data, or unrelated source content.

Write the complete `final-report.md` to the review artifact directory before presenting results. In chat, summarize
the outcome and link to the report.

The final report contains:

1. the reviewed range, including whether it covered uncommitted or staged changes, and a summary of the plan's domains;
2. coverage and validation: for each material configuration and gap, its support status, how it was validated
   (runtime-tested, build-only, statically reviewed, or not checked), and its disposition, plus deliberately omitted
   combinations;
3. accepted findings by severity, each with linked file and line, reach, trigger, impact, correction, how
   it was validated, and a suggested regression test;
4. missing-test findings and maintainability recommendations;
5. unresolved candidates and the evidence needed to resolve them;
6. rejected candidates with short reasons;
7. the artifact location.

If no actionable findings remain after verification, state that explicitly.

When posting review comments, follow the `code-review` posting rules and post only accepted findings.
