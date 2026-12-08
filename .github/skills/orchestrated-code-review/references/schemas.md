# Orchestrated Review Schemas

Formats used by the `orchestrated-code-review` skill.

## Artifact layout

```text
<session-storage>/reviews/<change>-<head>/
  plan.yaml
  raw/
    <domain>.json
    adversarial.json
  verification/
    <candidate>.json
  final-report.md
```

## Review plan (`plan.yaml`)

```yaml
scope:
  repository: microsoft/onnxruntime
  change: <PR number, branch, or description>
  base: <immutable commit>
  head: <immutable commit>
  merge_base: <immutable commit>
  head_access: <worktree path, or "git show <head>:<path>">
  intent: <behavioral purpose>
  dirty_paths: []            # user's working-tree changes that must not be touched
  changed_files: 0
  additions: 0
  deletions: 0

domains:
  - id: <domain-id>          # a technical boundary, a focus area over defined paths, or both
    focus_areas: []          # code-review Analysis areas, e.g. memory safety and concurrency
    paths: []
    guidance:                # instruction files and skills the specialist must read
      instructions: []       # e.g. .github/instructions/c-api.instructions.md
      skills: []             # e.g. .github/skills/<name>/SKILL.md
    contracts: []            # behavioral contracts this domain must uphold (see examples below)
    interfaces: []           # producer -> consumer traces the specialist must follow
    configurations: []       # e.g. "minimal build + CUDA", "fp16 + zero-size input"

excluded_paths:
  - path: <path>
    reason: <why no review is needed>

cross_boundary_contracts:
  - id: <contract-id>
    contract: <producer> -> <consumer>: <contract>
    owner: <domain-id or lead>

omitted_configurations:
  - configuration: <combination>
    reason: <why it was not selected>

coverage_gaps: []            # filled in during the coverage audit
```

Derive contracts from the change rather than from a fixed list. Examples:

- **Operator kernels:** schema and shape inference agree with the kernel; dtype, rank, broadcasting, zero-size, and
  optional-input handling; numerical equivalence across providers.
- **Execution providers:** capability claims match kernel registrations; fallback and partitioning behavior; device
  memory and stream usage.
- **Public API and bindings:** ABI compatibility; ownership of returned objects; error propagation across the C API
  boundary; consistency across language bindings.
- **Graph and optimizer:** transformations preserve semantics; pattern-match preconditions; behavior at each
  optimization level.
- **Build configuration:** supported flag combinations; compile definitions, linkage, and exported symbols; platform
  guards.
- **Tests and CI:** mapping from changed behavior to tests; which lanes execute versus only build the tests; tests that
  skip or fall back silently.

## Candidate

```json
{
  "id": "DOMAIN-1",
  "origin": "<domain-id | adversarial | lead>",
  "category": "correctness | missing-test | maintainability",
  "severity": "critical | high | medium | low",
  "confidence": 9,
  "location": { "file": "path/to/file.cc", "line": 123 },
  "trigger": "Concrete reachable conditions",
  "expected": "Expected behavior",
  "actual": "Actual behavior",
  "impact": "Observable consequence",
  "correction": "Actionable correction",
  "test_gap": "Test that would expose the issue",
  "configuration": "<configuration, if relevant>",
  "interface": "<contract-id, if relevant>",
  "root_cause_key": "stable-root-cause-name"
}
```

## Specialist artifact (`raw/<domain>.json`)

```json
{
  "domain": "<domain-id>",
  "focus_areas": [],
  "reviewed_files": [],
  "interfaces_traced": [],
  "configurations": [
    {
      "configuration": "<combination>",
      "support": "supported | unsupported | unknown",
      "validation": "runtime-tested | build-only | statically-reviewed | not-checked",
      "evidence": []
    }
  ],
  "assumptions": [],
  "not_covered": [],
  "discovered_outside_assignment": [],
  "candidates": [],
  "no_findings": false
}
```

The adversarial artifact (`raw/adversarial.json`) has `candidates`, `uncovered_configurations`, and, when design review
was requested, `justified_complexity` notes.

## Verification (`verification/<candidate>.json`)

```json
{
  "candidate": "DOMAIN-1",
  "verifier": "<agent id>",
  "verdict": "valid | plausible | invalid",
  "confidence": 8,
  "proof": "Code-based reasoning with head-revision file:line references",
  "trigger_reachable": true,
  "impact_observable": true,
  "introduced_or_exposed": true,
  "correction_preserves_constraints": true,
  "narrower_correction_or_test": ""
}
```
