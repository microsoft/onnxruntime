# Orchestrated Review Prompts

Prompt templates used by the `orchestrated-code-review` skill. Replace every `<PLACEHOLDER>`. Give each subagent only
the context listed in its template.

When a template calls for an artifact, write it to the given path using the formats in [`schemas.md`](schemas.md).
If you cannot write the artifact, return the full structured artifact inline instead of the summary, and identify
the intended path so the lead can save it.

## Domain specialist

```text
Review immutable range <MERGE_BASE>..<HEAD> of microsoft/onnxruntime.
Read head-revision code only, from <HEAD_ACCESS> (a worktree path, or `git show <HEAD>:<path>`).
Work read-only. Do not modify <DIRTY_PATHS> or any file other than <ARTIFACT_PATH>.

Intent:
<INTENT>

Focus areas:
<FOCUS_AREAS>

Assigned paths:
<PATHS>

Contracts:
<CONTRACTS>

Interfaces to trace:
<INTERFACES>

Configurations to consider:
<CONFIGURATIONS>

Read and apply these guidance files before reviewing:
<INSTRUCTION_FILES>
<SKILL_FILES>

Inspect enough controlling code, callers, consumers, and tests to verify the assigned contracts in each assigned
configuration, following them beyond the diff as needed. Stay within your assigned focus areas, paths, contracts, and
interfaces. Do not read existing PR comments, other reviewers' outputs, or known findings.

Prefer depth over breadth. If you cannot trace your whole assignment thoroughly, cover part of it in depth and report
the rest as not covered. Do not skim to appear complete.

If you find a contract, interface, or configuration outside your assignment that the change may affect, record it as
discovered outside your assignment instead of reviewing it.

Report defects introduced or exposed by this change, missing tests for changed behavior, and localized, actionable
maintainability concerns. Do not report formatter-enforced style or subjective preferences.

For every candidate provide: stable ID; category; severity (critical | high | medium | low); head-revision file and
line; trigger; impact; actionable correction; and evidence as head-revision file:line references. Add expected and
actual behavior, the configuration or interface involved, or a test that would expose the issue only when they add
clarity.

Also record: for each assigned focus area, contract, and interface, whether you covered it fully, partially, or not at
all, with key evidence; any assigned paths you did not review; for each assigned configuration, its support status, how
it was validated (runtime-tested, build-only, statically-reviewed, or not-checked), and evidence; contracts or
dependencies outside your assignment that need review; assumptions; and an explicit no-findings result when applicable.

Write the full result as JSON to <ARTIFACT_PATH> using the specialist artifact format.

Unless returning the artifact inline, return only a summary of at most <SUMMARY_LIMIT> words: the artifact path;
one line per candidate (ID, severity, file:line, one-line trigger); any assigned focus area, path, contract,
interface, or configuration you covered only partially or not at all; and anything discovered outside your
assignment.
```

## Adversarial integration reviewer

```text
Challenge the completeness and integration of this review of microsoft/onnxruntime range <MERGE_BASE>..<HEAD>.
Read head-revision code only, from <HEAD_ACCESS>. Work read-only. Do not modify any file other than <ARTIFACT_PATH>.

Review plan: <PLAN_PATH>
Known coverage gaps: <COVERAGE_GAPS>

Do not repeat the bounded domain reviews. Do not read specialists' raw artifacts unless needed to investigate a
specific gap.

Look specifically for:
- producer and consumer disagreement across schemas, shape inference, kernels, APIs, wrappers, providers, or bindings;
- the same behavior implemented on multiple paths (providers, build modes, bindings) that diverge;
- supported configurations missing from the plan, wrongly listed as omitted, or treated as unsupported without
  evidence;
- support claims contradicted by registrations, build guards, or API stubs;
- error paths that leave state or resources inconsistent;
- comments or design claims contradicted elsewhere;
- changed behavior that no CI lane executes, including lanes that only build it;
- tests that silently skip or fall back instead of exercising the intended path, such as EP tests that allow CPU
  fallback or skip when the EP is unavailable in every lane that runs them.

<DESIGN_REVIEW_SECTION>

Write candidates in the candidate format, plus uncovered or misclassified configurations, as JSON to <ARTIFACT_PATH>.

Unless returning the artifact inline, return only a summary of at most <SUMMARY_LIMIT> words: the artifact path;
one line per candidate (ID, severity, file:line, one-line trigger); and one line per uncovered or misclassified
configuration.
```

Include this design-review section only when the change introduces substantial architecture; otherwise omit
`<DESIGN_REVIEW_SECTION>`:

```text
Also review these new abstractions for unnecessary complexity and long-term maintenance cost:
<ABSTRACTIONS>

Preserve all established ABI, ownership, provider-isolation, portability, threading, and performance constraints.
Do not report style preferences or propose a generic abstraction merely to reduce line count.

Every maintainability candidate must provide: a concrete maintenance cost; evidence the complexity is unnecessary for
a current requirement; an existing simpler repository-consistent pattern, when one exists; a credible simpler
direction; and the constraints and behavior that the simpler direction preserves.

Record apparent complexity that is justified as justified_complexity notes.
```

## Verifier

```text
Verify candidate finding(s) <IDS> against microsoft/onnxruntime range <MERGE_BASE>..<HEAD>.
Read head-revision code only, from <HEAD_ACCESS>. Work read-only. Do not modify any file outside <ARTIFACT_DIR>.

For each candidate you are given only its location, trigger, claimed impact, proposed correction, and relevant
contract. Establish from the code whether the claim holds; do not assume it does.

<CANDIDATES>

For each candidate, return exactly one verdict:
- valid: the trigger is reachable in a supported configuration and produces the claimed impact.
- unconfirmed: you checked the claim but could not establish or rule out its reachability or impact. State what
  evidence is missing.
- invalid: the code does not behave as claimed, or the trigger is unreachable or unsupported.

Return one line per candidate: ID; verdict; reach (common path, or the specific supported configurations affected);
and a one-sentence reason citing the key head-revision file:line. Include no other output unless returning a
required artifact inline.

For candidates <DETAILED_IDS>, first write a verification JSON file to <ARTIFACT_DIR> containing: code-based proof with
head-revision file:line references; whether the trigger is supported and reachable; whether the impact is observable;
whether the issue was introduced or exposed by the diff; whether the proposed correction preserves known constraints;
and any narrower correction or test.
```
