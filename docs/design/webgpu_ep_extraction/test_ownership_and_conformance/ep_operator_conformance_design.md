# Execution Provider Operator Conformance Suite

Status: Revised design addressing the agreed pilot review and CI organization. The bounded implementation passes local
checks; isolated CPU CI is implemented and locally rehearsed, but has not run on GitHub. Source-kit packaging,
main-build integration, and EP workflow rollout remain planned. Supports
[Test Ownership and Operator Conformance](test_ownership_and_conformance_workstream.md). Local commands are in the
[pilot README](../../../../onnxruntime/test/ep_op_conformance/README.md).

## Purpose

Define a reusable ONNX Runtime (ORT) operator conformance suite that can validate in-tree and external execution
providers (EPs) against common operator semantics.

The short name is **EP op conformance**. The broader term **EP conformance** is reserved for tests of other provider
contracts, such as registration, device discovery, and lifecycle. This suite checks assignment and fallback only to
establish which EP executes the operator cases; its infrastructure regression checks do not broaden the suite's scope.

The primary external audience is EP implementers. They should be able to build a standalone runner from a source kit
and test their plugin without cloning or building the ORT repository or linking private ORT libraries. Native
execution must not require Python or the source kit. The suite should also preserve the value of ORT's existing
operator tests while separating portable test cases from ORT-private C++ test infrastructure.

This facility is general to all EPs. WebGPU is an initial consumer and a useful migration test case, not a special
case in the design.

## Background

PR [#25689](https://github.com/microsoft/onnxruntime/pull/25689) created `onnxruntime_provider_test`, moved provider
and operator tests into that executable, and allowed tests using `OpTester` or `ModelTester` to run with a dynamically
registered plugin EP.

That established two useful foundations:

- Provider tests can run separately from the main ORT unit-test executable.
- An EP can be selected at runtime instead of being statically known to each test.

`onnxruntime_provider_test` remains an in-tree ORT test binary. Its tests link private framework, graph, optimizer,
provider, and test libraries, and many cases are expressed as compiled C++ code. External EP repositories cannot
consume it as a stable release interface.

## Scope and decisions

- Establish one shared tester, then integrate **all supported built-in EPs** in their applicable CI lanes using the
  same canonical corpus and explicit, reviewable support exclusions. CPU CI is the starting integration, not the
  adoption target. Plugin EPs use the same cases, execution, and comparison through plugin setup.
- Incrementally migrate the repository's existing **generic operator C++ tests**. Add tester functionality only as
  concrete migration cases require it, with focused tests for each extension. Do not require every capability upfront.
- The population is the repository's generic operator tests, including additions and changes during migration.
- Before WebGPU extraction, migrate **all WebGPU-applicable generic operator tests**, preserving equivalent execution
  and relevant assertions in applicable WebGPU lanes. Export alone or a skip for missing tester functionality is not
  migration. Broader repository migration continues after that milestone.
- Use public ORT APIs at the consumer boundary and ORT 1.24 as the minimum for graph-assignment APIs. Check actual
  runtime/adapter compatibility; this minimum does not guarantee operator, opset, device, or provider support.
- Deliver native dynamic runtime/plugin execution first. Browser/Wasm coverage and EP-specific test continuity have
  separate owners and gates; a native pass does not replace them. A native static host/SDK is deferred.
- Maintain one canonical authored definition per case and shared validators. Generated binaries are derived outputs,
  never a second maintained corpus. External execution must not require an ORT checkout/build or Python.

EP-specific unit-test migration belongs to provider code migration. This work does not expose `OpTester`,
`ModelTester`, or private ORT libraries as a public ABI, require every EP to implement every case, replace all
provider regression tests, or define operator semantics independently from ONNX.

## Proposed components

The design separates case authorship, case distribution, and execution:

1. **Canonical source** for new portable cases is readable JSON. An existing C++ variant remains canonical until its
  migration and all-consumer retirement gate are satisfied.
2. **Producers**: the JSON-to-artifact generator is the only producer of runnable models, tensors, and manifests. The
  ORT-private C++ exporter is offline migration tooling that writes readable authoring JSON from an existing
  `OpTester` test; its output is reviewed and checked in, then generated like any other definition.
3. **Shared conformance library and hosts**: an exception-free library loads and validates those artifacts, runs the
  per-case protocol (session policy, assignment checks, execution, comparison), and builds the report. Hosts supply
  only a target that creates a session for a case on one EP. The standalone runner hosts plugin EPs, plus the CPU EP
  as a baseline, through the public API. A GoogleTest adapter in `onnxruntime_provider_test` hosts built-in EPs with
  `OpTester`'s provider factories, in every lane and build variant that runs that test binary. See the
  [migration readiness plan](migration_readiness_plan.md#conformance-hosts).
4. **Provider profile** supplies target setup, options, and explicit support expectations, not alternate models,
  inputs, expected values, or validator implementations.
5. **EP op conformance kit** will supply versioned standalone runner source, immutable generated cases, contracts, and
  provenance for external use. Prebuilt runners are optional conveniences for tested platforms.

The portable contract is the artifact format and execution/result semantics. The chosen initial consumer is a
standalone native C++20 executable using public ORT headers, ONNX protobuf, and nlohmann JSON. It loads the ORT runtime
dynamically and does not link private ORT test libraries. Python is producer/test tooling only, not a runner runtime
dependency.

## Relationship to `onnxruntime_provider_test`

`onnxruntime_provider_test` should remain the comprehensive in-tree provider regression executable. It can use
ORT-private helpers and cover implementation details that are inappropriate for an external contract.

The EP op conformance suite should be a second layer:

| Layer | Purpose | Dependencies |
| --- | --- | --- |
| `onnxruntime_provider_test` | In-tree provider and operator regression testing | ORT-private libraries and helpers |
| `ep_op_conformance_test_runner` | Portable EP operator conformance | Public ORT APIs and released case data |

## Case ownership and storage

ORT owns canonical portable cases, producer tools, shared execution/validation code, and migration verification.
The current pilot lives under `onnxruntime/test/ep_op_conformance/`, with `cases/basic.json`, `tools/create_cases_from_json.py`,
`runner/`, and `examples/`. The private producer is in `unittest_util/ep_op_conformance_export.cc` and `base_tester`.
The current draft contracts below describe the bounded pilot; they are not formal JSON Schema implementations.
Broader schemas and release-kit packaging remain future work.

Standard ONNX cases should reuse or derive from ONNX backend test data where practical. ORT owns cases for ORT contrib
operators and generic ORT EP behavior.

Generated models, tensors, and manifests are immutable derived outputs, never a second hand-maintained golden corpus.
Producer CI should freeze concrete bytes and generation seeds and verify repeatability. Check in exact serialized
models only when serialization itself matters or deterministic generation is impractical. Keep authored expected
values; a CPU or plugin fetch must not silently replace them.

Provider repositories own their profiles and implementation-specific tests. For example:

```text
webgpu-ep/tests/ep_op_conformance/
  provider-profile.json
```

## Case representation and authorship

The authoring JSON is readable source; the generated manifest is an execution index, not another authored test.

```text
existing C++ -> opt-in offline exporter -> review and check in ----------------> readable JSON
new portable cases -------------------------------------------------------> readable JSON

readable JSON (canonical at transfer)
  -> JSON-to-artifact generator
  -> model.onnx + tensors + case.json
  -> shared native runner + target profile
  -> JSON report + exit status
```

Both paths reach executable artifacts only through the generator; CI never runs the exporter. See the
[exporter-to-JSON plan](cpp_exporter_json_plan.md).

The model owns graph structure, attributes, opsets, graph types/shapes, and initializer roles. Named ONNX
`TensorProto` files own concrete input/expected-output payloads. The manifest owns identity, paths, comparisons,
assignment requirements, and source provenance. Do not duplicate values in the generated manifest. The generator
uses `test_data_set_0/`; manifests record relative paths, so other layouts remain valid.

### Authoring JSON (revised draft)

The bounded generator represents one node in an authored domain with typed attributes, without subgraphs or functions. Its model
uses IR version 10, one opset import for that domain, and node name `node1`. This is not yet a general ONNX graph language.
Unknown fields and unsupported representations must be rejected, not silently ignored. Authoring JSON has no version
field because only the generator in the same source tree reads it. The generator accepts one or more definition files
or directories of `*.json` files and enforces unique case IDs across all of them.

| Object | Fields and constraints |
| --- | --- |
| Document | Nonempty `cases` array |
| Case | Required `id`, `operator`, `opset`, `inputs`, `outputs`; no run-count field |
| `id` | Structured case ID following the convention below; unique ignoring ASCII case; stable semantic identity, not an ordinal |
| `domain` | Optional string, default `""` (ONNX); `"ai.onnx"` is normalized to `""`; other domains are preserved |
| `attributes` | Optional nonempty map from attribute name to `{type, value}`; `int` (int64) and `ints` (int64 array) only; unlisted attributes take schema defaults |
| `migrated_from` | Optional `{suite, test}` naming the Google Test the case was exported from; copied into manifest `source` |
| `operator`, `opset` | Operator name and positive integer opset within the selected domain; generated model must pass ONNX checking; custom-domain schemas are validated by the target runtime |
| `inputs` | Ordered array of tensor definitions; order is the node input order; unique nonempty names |
| `outputs` | Nonempty ordered array of authored expected tensors covering all outputs; unique names |
| Tensor | Required `name`, `shape`, `values`; optional boolean `initializer` for an input, default false |
| `shape`, `values` | Concrete nonnegative integer dimensions; `[]` means scalar; float32 values with exactly the shape's element count; zero dimensions imply zero elements |
| `initializer` | True retains that input in the model's initializers and omits it from runtime feeds; not a comparison option |
| `comparison` | Optional; optional `atol` (default 1e-5), `rtol` (default 1e-4) as finite nonnegative numbers and `nan_equal` (default true); resolved and expanded to a policy for each output |

New IDs follow the [case ID convention](../../../../onnxruntime/test/ep_op_conformance/docs/TEST_CONTRACTS.md#case-ids):
`<domain>.<operator>.opset<version>.<descriptive_variant>`, with no mandatory dtype slot. IDs are stable and
provider-neutral, while the model and tensors remain authoritative. Dots separate components, and the final variant
contains only ASCII letters, digits, and underscores. The generator validates the structured syntax and
case-insensitive uniqueness, then writes `case-<id>` directories. This prefix avoids Windows reserved device names
without restricting domain prefixes. Manifests, reports, and skip profiles retain the unprefixed logical ID.

This subset has implicit float32 type, finite JSON values representable as finite float32, one generated dataset, and
one execution per dataset. No `repeat_count` exists in authoring JSON or manifest v1. JSON definitions cannot express
missing optional slots, other attribute types, arbitrary graphs, expected errors, or custom validators.
The generator must reject these rather than coerce them into this subset. Authored values are converted to float32
once; generation must not obtain expected values by executing the EP under test.

```json
{
  "cases": [{
    "id": "ai.onnx.Mul.opset13.float32_scalar",
    "operator": "Mul",
    "opset": 13,
    "inputs": [
      {"name": "X", "shape": [], "values": [2]},
      {"name": "Y", "shape": [], "values": [3], "initializer": true}
    ],
    "outputs": [{"name": "Z", "shape": [], "values": [6]}],
    "comparison": {"atol": 0, "rtol": 0, "nan_equal": false}
  }]
}
```

### Generated manifest v1 (revised draft)

| Field | Meaning and constraints |
| --- | --- |
| `schema_version` | Required integer `1`; unknown versions fail |
| `id` | Required nonempty stable ID; duplicate IDs within a selection fail |
| `model` | Required relative path to the serialized ONNX model |
| `required_nodes` | Nonempty array of unique nonempty node names present in the model; all must be assigned to the selected target |
| `datasets` | Nonempty array; each object has `inputs` and `outputs` arrays of relative TensorProto paths |
| `comparison` | Output-name to `{atol, rtol, nan_equal}` map; one float32 policy per expected output, no extra entries or mode selection |
| `source` | Producer provenance object; retain it with artifacts, not as a runtime dependency on the original source |

Each dataset supplies named feeds and every authored expected output exactly once. Initializers remain in the
model, not the feed list. Tensor names, not filenames or list positions alone, identify model inputs/outputs.
Paths must stay inside the case directory, including after symlink resolution; absolute paths and traversal fail.
Missing files/datasets, duplicate tensor names, malformed tensors, unknown fields, and unsupported versions fail
closed. There is no execution-count field or implicit repeated-run protocol.

```json
{
  "schema_version": 1,
  "id": "ai.onnx.Mul.opset13.float32_scalar",
  "model": "model.onnx",
  "required_nodes": ["node1"],
  "datasets": [{"inputs": ["test_data_set_0/input_0.pb"], "outputs": ["test_data_set_0/output_0.pb"]}],
  "comparison": {"Z": {"atol": 0, "rtol": 0, "nan_equal": false}},
  "source": {"definition": "example.json"}
}
```

The pilot tensor encoding is named, inline, dense float32 only: concrete dimensions, checked element/byte counts,
either `float_data` or correctly sized `raw_data`, no external data or segments. Raw float bytes require a
little-endian host in this pilot. Sparse tensors, containers, optional values, strings, other dtypes, and mixed-type
storage are not implemented. Operator domains and their opset imports are preserved; the runtime must
provide the schemas and execution support. Producer checks and runtime validation must not silently remove unsupported
semantics.

### Temporary C++ canonical source

Export is explicit opt-in through `ConfigEpOpConformanceExport(json_path, id)`. `BaseTester::RunWithConfig` captures
once per configured tester, after model construction and feed preparation but before the provider loop and its
assignment mutations. It writes one authoring JSON definition with `migrated_from` provenance, then continues original
inference and assertions. It is capture-and-continue, not export-and-return or C++ source translation. Reusing that
tester does not export a second invocation; separate variants need explicit identities and capture instances.

Export accepts a test only when its model is exactly what the generator rebuilds from the emitted JSON: one node
whose attributes are either authored by the test (exported as typed `int`/`ints`) or equal to the schema default,
inputs and outputs matching the authored data in order, initializers only as
initializers, and float32 tensors with concrete declared shapes. It also rejects `num_run_calls_ != 1`, custom or
disabled verification, expected failures, custom registries, custom session/run/resolve settings, sorted outputs,
missing optional values, non-finite values, tensors above 1,024 elements, and differing per-output tolerances.
Only explicitly set tolerances are written, and training builds, whose defaults differ, are rejected. Floats are written as
the shortest text that round-trips through the generator's double parse, preserving signed zero. It never overwrites
an existing file. These checks prevent silent weakening of supported exports;
they do not discover arbitrary assertions after `Run()`/`GetFetches()`, provider-dependent guards, or applicability.
Those require source audit and equivalence checks before claiming the original test's coverage is preserved.
Excluded or restricted providers are reported for the migration audit, which records applicability in profiles.

### C++ migration workflow (proposed)

The target set of generic C++ tests defines migration scope, including parameter/loop variants and additions or
changes during migration. Preserved coverage means equivalent execution and assertions to the original C++ test for
every applicable existing EP consumer and CI lane. Migration moves the test to the canonical conformance form and
removes the original C++ case. It requires verified equivalent coverage in blocking CI for every applicable existing
EP consumer and lane. A retained C++ copy, including a placeholder, means the test is not fully migrated; passing a
selected subset of portable cases is not sufficient.

1. Identify the concrete generic test variant, applicable EP consumers/lanes, and every protected assertion. Export
  readable JSON directly: the unassigned graph, named inputs, authored expected outputs, explicit comparison
  policies, and `migrated_from` provenance; the generator derives required nodes. Run original checks; never
  substitute observed CPU/plugin outputs for authored expectations.
2. Review and check in the exported JSON. Preserve stable identity, graph semantics, opsets/attributes, graph
  types/shapes, concrete payloads, initializer-versus-feed roles, assignment requirements, and comparison/assertion
  meaning. The exporter rejects any form the JSON contract cannot faithfully represent. The current single-node JSON
  subset cannot represent every C++ test graph.
3. Add only the missing tester/encoding/validator capability demanded by that case, with focused positive and
  negative tests. Unsupported export is a migration blocker, not a support exclusion for parity.
4. Generate artifacts from the exported JSON and validate them against the original test. Compare typed payloads,
  graph semantics, initializer roles, assignment and comparison policies; verify repeatable generation and exact
  values, including float32 round trips and, once supported, non-finite encodings. Execute generated artifacts using
  the same runner and applicable EP lanes alongside the original C++ checks.
5. Audit C++ assertions outside export, including custom callbacks, `GetFetches()` assertions, inferred shape checks,
  guards, provider-dependent tolerances/options, errors, and lifecycle behavior. Prove equivalent checks/execution,
  not merely equivalent output bytes. Classify tests by behavior: portable operator tests belong in conformance;
  provider-specific and host-specific tests remain in their respective suites. Split mixed tests where useful.
6. Transfer canonical ownership to JSON and remove the original C++ case **only after every applicable existing EP
  consumer executes the equivalent replacement in blocking CI in its applicable lanes**. Until then, keep C++
  canonical and preserve its execution. An artifact consumer may reuse shared validators, but must not retain a copy
  or placeholder of the original C++ case. Keep unrelated variants intact.

Temporary differential execution is useful; permanently maintaining C++ and JSON definitions of the same case is
not. Generated ONNX/tensor/manifest files remain immutable derived outputs. JSON export is implemented; no existing
repository case has been migrated yet.

## Execution semantics

For an ordinary operator conformance case, the runner should:

1. Load a compatible ORT runtime and configure the requested target through its public setup adapter.
2. Apply the requested EP options.
3. Create a session with CPU fallback disabled through `session.disable_cpu_ep_fallback`, unless the CPU EP is
   itself the target.
4. Load the generated or packaged model.
5. Enable `session.record_ep_graph_assignment_info` and use public assignment APIs to require the named nodes on the
  named target EP. Default to `ORT_DISABLE_ALL`; required transforms can still occur, so missing nodes cannot pass.
6. Execute once per input dataset, in order, on that case's session. There is no repeat loop or run-count option.
7. Compare every output according to the case's comparison policy.
8. Record diagnostics without changing the defined outcome.

Disabling CPU fallback is essential. A correct result produced by the CPU EP does not demonstrate conformance of the
target EP. The exception is the CPU reference run, where the CPU EP is the target: there is nothing to fall back
from, and ORT rejects a session that disables CPU fallback while nodes are assigned to the CPU EP.

Public assignment evidence plus successful execution establishes dispatch under this contract, not the EP's internal
hardware execution. The pilot rejects every reported assignment to another EP. Future cases intentionally requiring
partial assignment need explicit node-scoped contracts, separately classified from strict cases; do not implicitly
allow CPU helpers for an entire provider.

Target setup is the only provider-dependent runner boundary:

| Target | Public setup | Fallback and assignment |
| --- | --- | --- |
| Built-in CPU | Implicit CPU registration on an ordinary session | Do not disable CPU fallback; require `CPUExecutionProvider` |
| Other built-in EP | Internal provider-specific public adapter, or generic append with canonical `ep_name` where supported | Forbid CPU fallback and require the canonical target EP name |
| Plugin EP | Register library, `GetEpDevices`, select device, `AppendExecutionProvider_V2` | Forbid CPU fallback and require the reported target EP name |

Do not register legacy provider-bridge DLLs as plugin API libraries or assume all legacy EPs support `GetEpDevices` or
generic string append. A missing requested adapter/provider/device fails explicitly, never substitutes CPU. Compatible
runtime/provider dependencies and platform-specific adapter builds remain necessary; one corpus does not imply one
universal runtime package.

## Result semantics

Each selected case should produce exactly one result:

- `PASS`: The target EP executed the required graph and all outputs matched.
- `FAIL`: Output mismatch, or the target EP did not execute the required graph.
- `SKIP`: The provider profile says the case is not expected to run, with a documented reason.

A skip is legitimate only when the provider profile says so. If the profile does not skip a case and the target EP
will not run it, that is a failure.

A skip should identify a stable case ID, a reason, and preferably a tracking issue. Broad wildcard skip lists
should be discouraged because they obscure coverage loss.

If no compatible device is available, the run fails rather than reporting every case as skipped.

Invalid versions/profiles, corrupt cases, unknown skip IDs, absent datasets, and empty selection must fail closed.
The pilot records run-level setup/input errors separately and returns nonzero for them; per-case session, assignment,
or output errors are failures. An all-skipped run is not a successful run. Migration/parity acceptance must additionally
verify equivalent execution and assertions for every C++ test in the target set, not trust a selected-case pass count.

## Comparison semantics

The case owns the default comparison policy. The policy may specify:

- Exact comparison.
- Absolute and relative tolerances.
- NaN and infinity handling.
- Type-specific rules.
- Ordering rules where the operator permits multiple valid orders.

A provider may eventually define a narrow override when implementation precision requires it. Every override must
include a reason, be visible in the report, and not waive the migration/parity gate without review. Provider-wide
tolerance inflation is not acceptable. Profile comparison overrides are not implemented in the pilot.

The shared comparator requires an actual dense float32 output with exactly the expected rank, dimensions, and element
count, without broadcasting or dtype conversion. The pilot has one comparison policy, without a `mode` field:

$$
|a-e| \leq \mathrm{atol} + \mathrm{rtol}\,|e|
$$

Here $a$ is actual and $e$ is authored expected, with finite nonnegative tolerances no greater than the largest finite
float32 value. Tolerances are rounded to float32, and the relative product and sum are computed in float32 before
comparison against the double-precision absolute difference. The threshold may overflow. This preserves `OpTester`
finite-value arithmetic. Both tolerances zero gives exact numeric equality, not byte equality; positive and negative
zero match. NaNs match only when both are NaN and `nan_equal` is true; a lone NaN always fails. Infinities match only
when both are infinite with the same sign; finite/infinite pairs fail regardless of tolerance. The legacy `OpTester`
exception accepting actual infinity for expected positive `FLT_MAX` is deliberately not preserved. Migrating cases
that rely on that exception require explicit review rather than a claim of equivalent comparison semantics.

Use the positive acceptance condition so a NaN cannot accidentally pass an inverted mismatch check. Other types,
correlated-output rules, sorting, signed-zero-specific checks, and custom portable validators remain future work.
Broader dtype support must use per-tensor types and dtype-specific comparison, preserving integer precision and
initializer roles. Mixed inputs/outputs must not pass through float32 storage. Add it when concrete migrations need it.

## Target profile v1 (revised draft)

A profile selects setup and declares reviewable support exclusions; it never supplies alternate models, expected
values, or validators. It must not become a second `GetCapability()` implementation. Unknown fields fail.

| Field | Meaning and constraints |
| --- | --- |
| `schema_version` | Required integer `1` |
| `kind` | Required `builtin` or `plugin` only; CPU is `builtin`, not a third kind |
| `ep_name` | Required canonical full EP name for availability, assignment, and generic append; the only provider identity field |
| `options` | Optional string-to-string EP options map, default empty; CPU accepts no options |
| `skips` | Optional exact selected-case-ID to nonempty reason map, default empty; unknown IDs fail; include a tracking issue where practical |
| `library` | Plugin-only required library path; relative to the profile directory unless absolute |
| `registration_name` | Plugin-only required library registration name, distinct from the EP's canonical identity |
| `device_index` | Plugin-only nonnegative integer, default zero, indexing devices matching `ep_name` |

`provider_name` is not a supported field. Built-in profiles cannot contain plugin fields. CPU uses implicit
registration while retaining output and assignment checks. Built-in availability uses the same full `ep_name` used
in reports and assignment, such as `CUDAExecutionProvider` or `DmlExecutionProvider`.

Dedicated adapters are internal compatibility details: CUDA uses `AppendExecutionProvider_CUDA_V2`; DirectML uses
the public `OrtSessionOptionsAppendExecutionProvider_DML` export required for the 1.24 path, disables memory patterns,
and accepts only a nonnegative integer string `device_id` (default `"0"`). Other supported built-ins use generic
`AppendExecutionProvider(ep_name, options)` with the canonical full name, not an alias from a second profile field.
Adapter availability and minimum-runtime behavior must be verified against ORT 1.24, not inferred from current-source
headers. Generic append is not universal; unsupported runtime/provider combinations fail explicitly. Actual
ORT 1.24.4 checks cover CPU execution and canonical `AzureExecutionProvider` generic append reaching the expected
CPU-fallback session rejection. DirectML's entry point resolves but device setup fails on this host; CUDA execution
is unchecked. These are separate from successful non-CPU inference, which remains outstanding.

Plugins register the library, enumerate `GetEpDevices()`, filter by `ep_name`, select the index, and append via
`AppendExecutionProvider_V2`. No matching device is an error, never CPU substitution or mass skip. Broader capability
declarations, tags, and tolerance overrides require future explicit contracts; they are not accepted pilot fields.

## Distribution

The required distribution is source-first: a versioned kit that bundles standalone runner source with the cases
generated from the same commit, plus contracts and provenance. EP implementers may compile the runner; they do not
need an ORT source build, private libraries, or producer tooling to consume the cases. Prebuilt runners may be
offered for tested platforms, built from the kit's commit, but are not a universal release obligation.

Runner and cases are supported only as a same-commit pair; there is no compatibility promise between a runner and
cases from different commits. Authoring JSON and case manifests therefore need no format versioning, and their
`schema_version` fields are planned for removal; strict unknown-field rejection remains. Provider profiles and run
reports cross kit versions, because EP implementers maintain profiles in their own repositories and external tools
parse reports, so they keep `schema_version` and are the formats that need a compatibility policy.

CI currently packages the runner source kit and the case archive separately; merging them into one kit is follow-up
work. The current source-kit layout is:

```text
onnxruntime-ep-op-conformance-<ORT_VERSION>/
  runner/
    CMakeLists.txt
    main.cc
    case_io.h
    comparison.h
    test/comparison_test.cc
    ort_1_24_4/
  README.md
  artifact.json
  LICENSE
  ThirdPartyNotices.txt
  VERSION_NUMBER
```

The source kit includes only runner sources, standalone build files, dependency declarations, applicable notices,
build documentation, and the vendored ORT 1.24.4 public headers (API 24) under `runner/ort_1_24_4`. Case definitions,
profiles, Python tooling/tests/requirements, and CI scripts remain in the repository. Both standalone and
parent ORT builds use this fixed header baseline independently of the runtime under test. No external ORT SDK
header input is required. Building requires C++20, CMake, and public dependencies; Python may be needed for dependency generation
at build time. A built runner requires only cases, a profile, a compatible native runtime/provider, and their native
dependencies at execution. Offline dependency acquisition is not an initial requirement.

Runner binaries are platform-specific; generated cases and contracts should be platform-neutral. Source availability
does not establish portability on untested platforms. The initial source-kit CI target is Windows x64. Packages
record their source commit, file-path inventories, and compatible runtime/API/operator requirements; the source
commit identifies the runner/case pairing. Third-party dependency downloads retain their checksums;
source/case/native packages do not use custom content hashes. API 24 is the runner minimum, not a promise
that a particular plugin built against newer headers works on ORT 1.24.

Packaging in PR CI should exercise the eventual release-preparation path, but ephemeral CI artifacts are not published
release kits. Release/nightly ownership, version policy, publication, and platform coverage remain separate follow-up
work. `tools/package_cases.py` implements reusable creation and verification of versioned archives from existing
generated case directories, preserving case/model/tensor bytes and recording the source commit,
file paths, provenance, and model IR/opset requirements. It validates supported structure and dependency closure, not mathematical
correctness or EP compatibility. CI reuses its archive mechanics for a separate, explicitly CI-only negative
fixture archive; public canonical-case commands do not bypass validation. `tools/create_cases_from_json.py` supports
fresh output only, with no caching or incremental generation. Publish the complete shared case set for a commit;
profiles declare reasoned provider exclusions. `tools/package_source_kit.py` creates the runner-only source kit.
Runtime fixture packaging and bundle checks remain CI-only in `tools/ci/`; a release installation/publication interface
is not implemented.

An external EP should test against at least:

- The minimum ORT release it supports.
- The current ORT release used for packaging.
- An ORT `main` or nightly conformance kit as an early-warning lane.

## Dynamic plugin usage

A plugin profile supplies the library, registration name, canonical EP name, device index, options, and skips.
The pilot CLI is:

```powershell
ep_op_conformance_test_runner `
  --runtime .\runtime\onnxruntime.dll `
  --profile .\provider-profile.json `
  --cases .\cases `
  --report .\results.json
```

The registration name is chosen by the caller; the EP name must match the factory's reported identity. Plugin library
paths are resolved relative to the profile when not absolute. This illustrates the implemented interface, not a claim
of successful WebGPU plugin execution. The README includes a plugin-profile template.

## Deferred hosts

Browser/Wasm execution and a native static-linkage host/SDK are deferred. Future hosts must consume the same case
meaning and validator contracts without separately authored goldens or weaker result rules. The native pilot does
not validate ORT Web assembly, browser loading, static registration, or static/dynamic parity. Do not remove existing
browser coverage on the strength of a native-only pilot; host-specific continuity remains separately owned.

## Runner inputs and reports

The CLI takes exactly four option/value pairs: `--runtime` (ORT shared library), `--profile` (JSON target profile),
`--cases` (one case directory or a directory with immediate case children), and `--report` (JSON output path whose
parent exists). Discovery is not recursive; selection must be nonempty with unique case IDs. Runtime/provider
dependencies must be staged or discoverable. There is no dependency on authoring JSON or producer tools at execution.

| Report v1 field | Meaning |
| --- | --- |
| `schema_version` | Integer `1` |
| `status` | Run `PASS` or `FAIL` |
| `runtime_version`, `profile` | Loaded ORT version and parsed target profile |
| `results` | One terminal result per selected valid case |
| Result `id`, `status`, `duration_ms` | Stable case ID, `PASS`/`FAIL`/`SKIP`, elapsed milliseconds |
| Result `source` | Manifest provenance object retained unchanged, including on skips/failures |
| Result `reason`, `phase` | Skip/failure reason; failures identify `session`, `assignment`, or `execution_or_comparison` |
| Result `assignment` | Successful assignment evidence entries with `node`, `ep_name`, `operator`; not an internal hardware trace |
| `passed`, `failed`, `skipped` | Totals for a completed case loop |

The runner writes the report file and prints its JSON to stdout; report-write failure is an error, not a pass. Exit `0`
requires at least one pass and no failures; exit `1` means case failure or zero passes (including all skipped);
exit `2` means setup/input/report error, with a plain-text diagnostic on stdout and no error-report write attempt.
No report file is guaranteed for exit `2`; callers must check the exit code before reading it.
A profile skip does not avoid artifact validation. No device, corrupt artifacts, unknown skips, empty selection,
and invalid profiles cannot turn into a successful skipped run.

Producer provenance is `source: {definition}` for JSON generation, with the top-level `id` identifying the authored
entry; definitions exported from C++ add `migrated_from: {suite, test}`. Keep source metadata with the artifact. These are not complete
reproducibility records or runtime source-file dependencies. Full reports/kits should additionally record suite and
schema revisions, source commit, generator version/seeds, runtime and EP/plugin versions, selected device/environment,
per-dataset/check evidence, and coverage selection. Unknown EP provenance stays unknown, not fabricated.
The single-run infrastructure job uses the main-build binaries and generated cases directly. Package manifests and prepared-bundle metadata are not needed for same-run CI.
Its consumer checks that staged files exist. Complete device/plugin provenance, release metadata, richer summaries, and migration equivalence checks
remain future work; a selected-case PASS does not prove migration completeness.

## Dependencies and CI

| Stage | Dependencies and outputs |
| --- | --- |
| Author/build | JSON-to-artifact generation needs Python, NumPy, and ONNX. Offline C++ export to authoring JSON needs the ORT-private test build and is migration tooling only. Native build needs C++20, CMake, public ORT headers, nlohmann JSON, and matching ONNX/protobuf headers and libraries. |
| Preparation | Generate immutable positive cases and separate derived negative fixtures. Package source, cases, profiles, provenance, and compatible native runtime/provider fixtures. Python and checkout access are permitted here. |
| Consumer build | Build the standalone packaged source outside the checkout using its bundled ORT public headers and public dependencies. CI preparation scripts and Python requirements come from the checkout. Compiler, CMake, Python, and hash-pinned dependency downloads are permitted. |
| Execution | Run the native executable against generated artifacts, runtime, and optional plugin. No source checkout, Python, generator, or private ORT test libraries are required. Dynamic native dependencies still must be present. |

### CI responsibilities

Existing EP workflows own ordinary conformance execution against their source-built runtime/provider in applicable
runtime lanes. They use their normal checkout, Python/build tools, native dependencies, and device provisioning;
neither staged-directory execution nor PATH isolation is required. CPU is a first-class target. Built-in and plugin
profiles use the same case bytes, assignment rules, and comparator. Do not add a central all-EP matrix duplicating
those workflows. Compilation-only lanes do not establish execution coverage.

Shared infrastructure regression checks run once in the designated source-build/infrastructure path, not in every
EP lane. These cover generation, validation, comparison, source-kit buildability, plugin setup, assignment/fallback
rejection, skip/error semantics, and minimum-runtime compatibility. A limited sample plugin is important here: CPU's
broad operator support cannot alone demonstrate that unsupported nodes fail rather than fall back.
Private exporter and shared producer regression checks stay in source CI, not external consumption. Workflow triggers
must route corpus, producer, runner, profile, and relevant public API changes to the applicable execution lanes.

### Shared build and case artifacts

The standalone CMake runner is exposed through `onnxruntime_BUILD_EP_OP_CONFORMANCE_TEST_RUNNER=ON` as an opt-in ORT subproject.
Both modes build the same
sources and public API boundary. The parent build supplies public ONNX/protobuf/JSON targets and includes, without
private ORT libraries, a second dependency-fetch stack, or a second runner implementation. C++20 stays target-local.
Case generation and provider execution remain separate from executable definition.

The current runner requires dynamic native-library loading and ONNX model loading. Static-only and minimal runtimes
do not meet that contract; Emscripten requires a separate WebAssembly host. Cross-compilation and Android/iOS deployment
are not yet enabled or validated, rather than inherently incompatible with portable operator conformance.
Configuration errors distinguish these integration gaps from runner contract requirements; all remain rejected in
the current main-build path. Building the executable does not
register a provider run with CTest. Provider CI jobs invoke the runner directly with an explicit source-built runtime,
profile, generated cases, and writable report path. Comparator/exporter unit tests retain CTest integration.
Per-EP corpus execution does not invoke the full Python developer/negative harness.

Generate cases into a fresh output directory once per workflow, sharing the complete case set and source commit
between build/test jobs. Generation reuses the ORT build's Python environment and dependency policy; it does not use
an installed ORT wheel as an output oracle.
There is no generation cache or incremental update. Existing output directories are rejected; never hand-edit
generated files. Negative fixtures remain separate from canonical positives. CI preparation records installed NumPy,
ONNX, and protobuf versions. The dedicated CPU job invokes only the native runner against the canonical corpus.

Independent EP workflows may initially regenerate using the same source revision and compatible producer dependencies,
recording their actual versions. PR changes use their own cases/generator, not a mutable latest-main archive or a cache
treated as authority. No
cross-workflow artifact service is required. Profiles contain setup and reasoned support exclusions, never alternate
goldens, models, tolerances, or validators. Retain reports/logs even on failure, with exact case selection, revisions,
runtime/profile identity, and available plugin/device provenance.

### Source-kit and plugin validation

Source-kit validation uses a matching shared runtime and limited sample plugin built from the same revision and
configuration. Reuse an existing source-build producer rather than adding a full ORT build solely for this fixture.
The external consumer depends on that producer and downloads narrow source-kit, case/scenario, and native-fixture
artifacts by immutable IDs. This publication and reusable consumer are implemented in the Windows CPU workflow DAG;
remote workflow execution remains pending.

Preparation checks out the same commit for CI scripts and compiles the packaged source outside that checkout, not a
staged prebuilt runner. Build-time tooling is allowed; isolation is a focused final native-execution check with
source/build directories unavailable and Python removed from the execution environment.
Verify source revision agreement, safe paths, supported structure, and native dependency closure;
retain configure/build/test logs even on failure. Reuse existing canonical cases, fixture helpers, native comparison,
and scenario checks rather than maintaining a second corpus or validation framework.

Use an explicit bounded selection: the sample plugin supports static equal-shape float32 Mul, including scalar and
initializer cases, but not Add. Require known-supported IDs to pass with target assignment. Wrong expected Mul must
fail comparison; unskipped Add must fail session creation because CPU fallback is disabled. A reasoned Add skip must
coexist with mandatory supported passes. Invalid libraries/devices, malformed artifacts/profiles, unknown skip IDs,
and all-skipped selections must produce their intended failure or error, not merely any nonzero exit. Missing runtime
dependencies cannot satisfy a negative test. Do not auto-skip failures or require this fixture to support the growing
entire corpus.

Keep a small separate CPU smoke against pinned ORT 1.24.4 to prove the minimum API path. The current-source sample
plugin requests the current header API and must run only with its matching runtime, not be forced onto 1.24 by
weakening compatibility declarations. This integration smoke proves harness behavior, not real WebGPU or GPU use.

### Current CI implementation

[Windows CPU source CI](../../../../.github/workflows/windows_x64_release_build_x64_release.yml) enables the main-build
subproject and publishes separate build handoffs for two independent reusable workflows. The
[generic provider workflow](../../../../.github/workflows/windows-ep-op-conformance.yml), called with
`ep-name: CPUExecutionProvider`, receives the main-build runner/runtime,
the complete canonical case set, CPU profile, and source commit. It runs the native executable directly, without checkout,
Python setup, the example plugin, or infrastructure tests, and retains its report even on failure.
Other Windows EP callers reuse the same bundle layout with a target-specific profile and compatible native libraries.
Inputs supply the expected `ep-name` for job/report naming and runner labels; successful execution must report that
exact profile EP name. Callers provide required hardware/drivers/dependencies.
The profile, not the display label, selects the EP. This does not add provider adapters or non-Windows host support.

The [infrastructure workflow](../../../../.github/workflows/windows-ep-op-conformance-infrastructure.yml) checks out the same
revision, tests generation, packaging, and replay using relocated main-build binaries, and publishes exact
positives, derived scenarios/profiles, runner source with vendored public headers, and matching runtime/plugin fixtures. Source/case/fixture
manifests independently record source commits, versions, API, and path inventories. Its preparation job uses scripts
from a same-commit checkout, verifies agreement, builds packaged sources outside the checkout against the vendored
ORT 1.24.4 headers and hash-pinned public dependencies,
and validates the native comparator. It stages bundles for a fresh execution job without source/build directories or
Python setup. PATH is restricted to System32. Matching-runtime plugin scenarios enforce two mandatory
Mul passes, comparison failure, unskipped Add session failure with fallback prohibited, reasoned skips, and intended
library/device/profile/artifact/skip errors. A separate bundle runs nine CPU checks on ORT 1.24.4; the current plugin
never runs against that older runtime. Package provenance is retained with native reports; configure,
build, and test logs are uploaded even on failure. No remote workflow result is claimed. The Windows host supplies
PowerShell and the MSVC redistributable. CPU conformance and infrastructure validation depend only on the common ORT
build, not on each other's test results. Branch-protection owners must review their separate check names.

This proves bounded infrastructure, not release publication or WebGPU parity. The
[workstream](test_ownership_and_conformance_workstream.md#work-packages) owns deliverables, workflow changes,
dependencies, and completion checks. Its work packages are distinct from the migration phases below.

## Migration approach

### Phase 1: Shared tester and EP adoption

Land the bounded tester and CPU CI, then require all supported built-in EPs in applicable CI lanes. Use one canonical
corpus and explicit, reviewable support exclusions, not target-specific cases or inflated tolerances. Exercise CPU,
plugin setup, and an available non-plugin non-CPU EP with the same artifacts and checks. Include output mutations,
missing-provider/device failures, and assignment rejection. A sample plugin is harness evidence, not WebGPU evidence.

### Phase 2: Incremental generic C++ migration

Use the workflow above to migrate generic repository operator tests incrementally. The population includes generic
ONNX/contrib tests wherever authored, not just WebGPU directories. Account for parameter/loop variants, additions,
changed models/data/tolerances/settings/guards, and assertions throughout migration. Extend the tester only for
concrete needs with focused tests. Preserve existing coverage until every applicable consumer meets retirement.

Verify each portable replacement against the original C++ test's execution and assertions in every applicable EP
lane. CPU-only, optimized-away, bypassed, skipped, partial, or failing execution cannot stand in for required target
execution. Actual EP assignment and execution establish applicability, not a passing gtest that may bypass the EP.
Stable case IDs and reviewed semantic changes must survive reorderings and additions.

### Phase 3: WebGPU parity before extraction

Migrate all WebGPU-applicable generic tests with equivalent execution and applicable assertions in all applicable
WebGPU lanes, including isolated plugin execution for native plugin lanes. Account for additions and changes up to
extraction. Verify equivalent replacements for every C++ test in the WebGPU-applicable target set. Missing cases,
filter gaps, weakened checks, or skips caused by missing tester functionality block parity. Legitimate support
exclusions remain explicit and reviewable; they cannot erase existing WebGPU coverage. Successful JSON export or
generation alone is insufficient. EP-specific and browser/Wasm continuity remain separate gates.

### Phase 4: Continue migration and publish kits

Continue broader repository generic-test migration after the WebGPU milestone. Publish immutable source-kit/case
previews, then compatible release/nightly kits with optional prebuilt runners for external CI. Migration completes
when every generic C++ test in the target set has an equivalent portable replacement in its applicable EP lanes,
including additions and changes during migration. Clean external runs use only the native runner and dependencies,
corpus/profile, runtime, and plugin, without private test binaries or Python. Kit publication alone proves neither
WebGPU parity nor repository migration completion.

## Validation status

The revised implementation uses C++20, executes once per dataset, rejects authoring/manifest `repeat_count`, accepts
two profile kinds, and uses only canonical `ep_name`. Local Windows checks pass: 35 exporter tests, 29 generator
tests, 43 runner integration checks without skips using the matching runtime/sample plugin, and 10 comparator checks.
CPU and the sample plugin replay the same generated artifacts; staged native runs work without Python
or source tools on PATH. Minimum-runtime CPU checks pass on ORT 1.24.4, with optional plugin tests reported as
skipped when not supplied. The pinned-dependency CPU CI bundle passes all nine local native scenarios; the workflow
has not been run on GitHub. Canonical Azure generic append on 1.24.4 reaches expected CPU-fallback rejection, not
successful non-CPU inference.

DirectML on ORT 1.24.4 failed setup because no usable display adapter was available. No successful existing non-plugin
non-CPU EP run or real WebGPU run is established. Assignment proves ORT target dispatch, not internal hardware use.
No existing generic C++ definition has been retired, full generic migration/WebGPU parity established, or release
kit published. Broader dtype/error/validator support and deferred hosts remain future work.

See the [pilot README](../../../../onnxruntime/test/ep_op_conformance/README.md) for commands to reproduce or extend
validation. Pilot completion is infrastructure evidence only, not extraction readiness.

## Remaining design work

- Identify the target generic C++ tests and applicable EP lanes, and verify migration equivalence against them.
- Add concrete-migration-required encodings/validators, negative-stage semantics, and explicit partial-assignment rules.
- Define the compatibility policy for provider profiles and run reports, and finalize provenance and deterministic
  conversion/generation checks.
- Merge runner source and generated cases into one kit per commit, and remove `schema_version` from case manifests.
  Its removal from authoring JSON is part of the [exporter-to-JSON plan](cpp_exporter_json_plan.md).
- Define release artifacts, dependency packaging, large-data distribution, and later host integration separately.
