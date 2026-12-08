# Orchestrated Review Schemas

Formats used by the `orchestrated-code-review` skill.

## Artifact layout

```text
<session-storage>/reviews/<change>-<head>/
  plan.yaml
  ledger.md
  raw/
    <domain>.json
    adversarial.json
  verification/
    <candidate>.json         # critical and high candidates only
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
    contracts: []            # contracts within this domain; list cross-boundary contracts only below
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

coverage_gaps:               # filled in during the coverage audit
  - gap: <uncovered scope or configuration>
    disposition: <follow-up | targeted check | accepted>
    result: <outcome, or why the residual uncertainty is acceptable and the check that would resolve it>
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
  "impact": "Observable consequence",
  "correction": "Actionable correction",
  "evidence": ["path/to/file.cc:123", "path/to/caller.cc:45"],
  "root_cause_key": "stable-root-cause-name"
}
```

Optional fields, used only when they add clarity: `expected`, `actual`, `configuration`, `interface` (a contract ID),
and `test_gap` (a test that would expose the issue).

## Ledger (`ledger.md`)

The lead records every candidate from merge through final disposition, including rejected candidates:

| ID | Origin | Severity | Reach | Verifier | Verdict | Confidence | Key evidence | Validation | Disposition | Reason |
|---|---|---|---|---|---|---|---|---|---|---|
| DOMAIN-1 | domain-id | high | CUDA plugin EP only | verifier-2 | valid | 8 | file.cc:123 | targeted test | accepted | |
| DOMAIN-2 | domain-id | medium | common path | | | | | | merged into DOMAIN-1 | same root cause |

Disposition is `accepted`, `validation gap`, `unresolved`, `rejected`, or `merged into <ID>`. Validation is how the
candidate was checked: `runtime-tested`, `build-only`, `static`, or `not checked`.

## Specialist artifact (`raw/<domain>.json`)

```json
{
  "domain": "<domain-id>",
  "coverage": [
    {
      "item": "<assigned focus area, contract, or interface>",
      "status": "covered | partial | not-covered",
      "evidence": [],
      "note": ""
    }
  ],
  "unreviewed_paths": [],
  "configurations": [
    {
      "configuration": "<combination>",
      "support": "supported | unsupported | unknown",
      "validation": "runtime-tested | build-only | statically-reviewed | not-checked",
      "evidence": []
    }
  ],
  "discovered_outside_assignment": [],
  "assumptions": [],
  "candidates": [],
  "no_findings": false
}
```

The adversarial artifact (`raw/adversarial.json`) has `candidates`, `uncovered_configurations`, and, when design review
was requested, `justified_complexity` notes.

## Verification (`verification/<candidate>.json`)

Written only for critical and high candidates. Other verifications are recorded in the ledger.

```json
{
  "candidate": "DOMAIN-1",
  "verifier": "<agent id>",
  "verdict": "valid | plausible | invalid",
  "confidence": 8,
  "reach": "<common path, or the specific supported configurations affected>",
  "proof": "Code-based reasoning with head-revision file:line references",
  "trigger_reachable": true,
  "impact_observable": true,
  "introduced_or_exposed": true,
  "correction_preserves_constraints": true,
  "narrower_correction_or_test": ""
}
```
