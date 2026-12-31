# Extending Agent Coding Guidance

ONNX Runtime uses layered agent customizations so that guidance is available to GitHub Copilot and local agents without
duplicating subsystem knowledge. This document explains how maintainers should extend that system.

## Guidance Layers

| Location | Purpose |
|---|---|
| [`AGENTS.md`](../AGENTS.md) | Repository-wide guidance. |
| [`.github/instructions/`](../.github/instructions/) | Guidance for working with specific paths. |
| [`.github/skills/code-review/SKILL.md`](../.github/skills/code-review/SKILL.md) | Generic code review workflow. |
| [`.github/skills/`](../.github/skills/) | Deeper workflows and knowledge for particular tasks or subsystems. |

Keep each piece of guidance in one canonical location. Other layers should point to it rather than restating it.

Keep `.github/copilot-instructions.md` minimal. It should route GitHub Copilot to canonical guidance in AGENTS.md
rather than contain guidance that other agents cannot discover.

## Adding Path-Scoped Instructions

Create a descriptively named `*.instructions.md` file under `.github/instructions/`. Include YAML frontmatter with a
meaningful `description` and an `applyTo` string. Separate multiple patterns with commas.

```markdown
---
description: "Guidance for Example subsystem changes."
applyTo: "onnxruntime/core/example/**/*.cc,onnxruntime/core/example/**/*.h"
---

# Example Subsystem

State the invariant, why it matters when that is not obvious, and what a correct change must update.
```

Use the narrowest paths that reliably identify relevant changes. Avoid `applyTo: "**"`; repository-wide guidance belongs
in `AGENTS.md`. Unless the text explicitly limits their scope, matching instructions apply to both implementation and
review.

Prefer actionable invariants over broad reminders. Good guidance identifies a concrete failure mode and the required
correction. Link to existing design documentation or domain skills for detailed background instead of copying it.

## Keeping Subsystem Guidance Selective and Complete

Use a short path instruction to point to the owning skill. Describe when it applies in the skill description
and check scope before reading references. A shared filename or keyword alone is insufficient. Trace a changed
caller, test, build input or artifact to the subsystem. Limit checks in mixed PRs to the affected behavior.

Keep shared procedure and completion criteria in `SKILL.md`. Give each reference a clear purpose and say when to
update it. Make reading conditions specific enough to select every applicable reference from the task or diff.
For example, [`code-review-webgpu`](../.github/skills/code-review-webgpu/SKILL.md) keeps kernel host code and WGSL
together under computation. A change can also affect execution or platform support. Test and performance evidence
is shared across those categories. The [generic review workflow](../.github/skills/code-review/SKILL.md) owns
reporting.

When refining guidance, update the owning reference and its selection criteria together. Preserve each verified
check's trigger, failure mode, correction, exceptions and regression coverage. Use examples to clarify ambiguous
rules. When reorganizing material, map the original checks, workflows, validation commands and sources to their
destinations. Resolve gaps, verify links and try both relevant and unrelated changes. Keep the map, historical
evidence and experiments in the task handoff. Hosted reviewers need the reusable checks in the repository.

## Copilot Pull Request Reviews on GitHub

GitHub Copilot code review reads instructions and skills from the **head branch** of the pull request.
Include the entry points, `SKILL.md` and linked references there. Use a review-focused skill directory name
under `.github/skills` and check whether custom instructions are enabled. Personal skills and ignored files
are unavailable to the hosted reviewer.

See GitHub's [skill setup](https://docs.github.com/en/copilot/how-tos/copilot-on-github/customize-copilot/customize-cloud-agent/add-skills),
[repository instruction settings](https://docs.github.com/en/copilot/how-tos/copilot-on-github/customize-copilot/add-custom-instructions/add-repository-instructions),
and [Copilot review guidance](https://docs.github.com/en/copilot/how-tos/use-copilot-agents/use-code-review)
for current support. IDE review capabilities may differ.

### Trial before merging

On authorized draft PRs, compare the same code revision with and without the guidance. Include real subsystem
changes and unrelated controls. A documentation-only PR can test the guidance itself but cannot show whether
reviewers detect defects in a kernel. Requesting a review can produce real comments. Changing settings or
inviting reviewers requires separate authorization.

Record code and guidance revisions, review links, findings, false positives and validation gaps. Check available
comment attributions and review sessions for evidence of skill use. Local link checks cannot establish which
references a hosted reviewer used. For WebGPU reviews, inspect existing tests and CI results without starting
builds, installing dependencies, running workloads or dispatching CI.

Refine the guidance using verified results. Merging makes it available to branches that include it. Selection
still depends on the review context and settings.
