# Workstream `test-conformance`: Test Ownership and Operator Conformance

Status: In progress. See [Implementation status](#implementation-status).

[WebGPU EP extraction overview](../webgpu_ep_extraction.md)

## Objective

Move the repository's generic operator tests to an EP op conformance suite: portable cases that every EP runs with the
same models, data, and checks. The suite runs on built-in EPs in their existing CI lanes and on plugin EPs through a
standalone runner that uses only public ORT APIs. CPU is the first EP to run it, not the end state.

Before the WebGPU EP is extracted, every WebGPU-applicable generic operator test must be migrated. This is the
[WebGPU parity gate](#webgpu-parity-gate). Migration of the remaining generic tests continues after extraction.

The primary external audience is EP implementers. They build the runner from an EP op conformance kit, without an ORT
checkout, an ORT source build, or private libraries. Building the kit may use Python; running the cases needs neither
Python nor the kit's sources. Prebuilt runners are optional.

Provider-specific tests are out of scope. The `provider-isolation` workstream owns their inventory, classification,
relocation, and extraction gate; see [Provider-specific tests](#provider-specific-tests).

Related documents:

- [Execution Provider Operator Conformance Suite](ep_operator_conformance_design.md): the design of the cases, hosts,
  comparison, and CI.
- [Migration plan](migration_plan.md): the EP lane inventory, the work to make each lane run the cases, and how and
  in what order tests are migrated.
- [EP op conformance README](../../../../onnxruntime/test/ep_op_conformance/README.md): build and execution commands.

## Implementation status

**Status last reviewed:** 2026-12-14.

Use **Planned**, **In progress**, **Blocked**, or **Done**. On the default branch, **Done** means the changes are
merged and the required validation is complete. An implementing pull request may mark its milestone **Done** once its
other changes are approved and its validation has passed, keeping the pull request link. Keep progress updates here;
the sections below define requirements.

| Milestone | Status | Remaining work |
| --- | --- | --- |
| EP op conformance library, runner, and `onnxruntime_provider_test` conformance host | Done ([#33928](https://github.com/microsoft/onnxruntime/pull/33928)) | |
| Exporter and JSON case generation | Done ([#33928](https://github.com/microsoft/onnxruntime/pull/33928)) | |
| [1. Main-build integration](#1-main-build-integration) | Done ([#33928](https://github.com/microsoft/onnxruntime/pull/33928)) | |
| [2. Kit and plugin validation CI](#2-kit-and-plugin-validation-ci) | Done ([#33928](https://github.com/microsoft/onnxruntime/pull/33928)) | |
| [3. Existing EP CI adoption](#3-existing-ep-ci-adoption) | In progress | Built-in EPs run the cases in every lane that runs `onnxruntime_provider_test`, and the Windows WebGPU plugin lane runs them through the runner. The CUDA plugin lanes, the browser, and no-exception lanes remain; see the [migration plan](migration_plan.md#lane-readiness). |
| [4. Incremental generic migration](#4-incremental-generic-migration) | In progress | The pilot tests (`SoftmaxOperator.Simple`, `SoftmaxOperator.ThreeAndFourDimsLastAxis`, `TransposeOpTest.TwoDim`) and the float32 variants of `MathOpTest.Mul_float` and `MathOpTest.Add_Broadcast_Axis` are migrated; see the [migration plan](migration_plan.md#migration). |
| [5. WebGPU parity gate](#5-webgpu-parity-gate) | Planned | |
| [6. Broader migration and kit publication](#6-broader-migration-and-kit-publication) | Planned | Kit publication and release ownership are not yet established. |

In this pull request's CI, the cases pass on the built-in EPs in every lane that runs `onnxruntime_provider_test`,
including DirectML, TensorRT, and WebGPU on GPUs, and on the WebGPU plugin through the runner. The infrastructure
workflow builds the kit outside the checkout and runs its tests. Assignment checks prove that ORT dispatched each
required node to the EP, not how the EP used its hardware.

## Terminology

| Term | Meaning |
| --- | --- |
| EP op conformance suite | The portable operator cases, together with how they are executed and how results are checked |
| Definition | A checked-in JSON description of one or more cases; the single canonical source of a migrated case |
| Generated case | A case directory generated from a definition: an ONNX model, tensor data, and a manifest. Never edited by hand |
| Conformance host | A program that runs the cases through the EP op conformance library: the `onnxruntime_provider_test` conformance host for built-in EPs, and the standalone runner for plugin EPs |
| EP op conformance kit | A distribution packaged from an ORT build. It contains the generated cases, the runner and library sources with ORT's public headers, build files, and documentation, and supports its ORT version and later |
| Provider profile | An EP's setup options and its reviewed case exclusions. It cannot change expected outputs or comparison tolerances |
| Migration target set | The generic C++ operator tests to migrate, with their variants and assertions, including tests added or changed during migration |
| Preserved coverage | Execution and assertions equivalent to the original C++ test, in every applicable EP lane where it ran |

## Desired end state

- Every supported built-in EP runs the suite in its applicable CI lanes. All EPs use one set of cases, and each EP's
  exclusions are explicit and reviewed.
- Plugin EPs run the same cases with the same checks through the standalone runner.
- ORT owns one set of cases and one implementation of loading, execution, and comparison, shared by CPU, built-in, and
  plugin EPs. EPs differ only in setup and declared support, not in models, data, or assertions.
- CPU is a conformance subject like any other EP, not only a reference.
- Each case has one canonical source. A test stays in C++ until it is migrated; then its JSON definition replaces it.
  No test is maintained in both forms.
- EPs other than CPU must run each required node themselves: CPU fallback fails the case, and required node
  assignment is checked through public ORT APIs.
- Existing EP workflows run the cases for their EPs, in their normal environments. Checks of the shared
  infrastructure run once, not in every EP lane.
- ORT publishes a versioned kit for each release, so external CI can run the cases independently.
- The WebGPU parity gate is met before extraction, and the remaining generic tests are migrated afterwards.

Native dynamic hosts come first. Browser/Wasm and native static-linkage hosts are deferred.

## Test classification

The migration target set is the repository's generic C++ operator tests, not only tests under WebGPU directories. It
includes the shared ONNX and contrib operator tests under the CPU and contrib directories, and tests added or changed
during migration.

Decide whether a test applies to an EP from where its nodes actually ran, not from a passing test: `OpTester` may have
skipped the EP or run the node on CPU.

Each test has one long-term owner:

| Class | Long-term owner | Examples |
| --- | --- | --- |
| Portable operator conformance | ORT, through this workstream | ONNX and contrib operator semantics, type and shape combinations |
| WebGPU-specific implementation | WebGPU repository, through `provider-isolation` | Shaders, Dawn behavior, device limits, caches, provider options, and EP-specific operator behavior |
| ORT/plugin integration | ORT | Registration, session integration, loading errors, generic lifecycle |
| Host integration | Owning host repository | ORT Web module assembly, generic Node loading, package-host behavior |

Until a generic test is migrated, its C++ form remains the canonical source.

### Provider-specific tests

The `provider-isolation` workstream owns the inventory, classification, relocation, and extraction gate for
provider-specific tests: `onnxruntime/test/providers/webgpu`, `onnxruntime/test/webgpu`, and provider-specific browser
tests. See its [Test relocation](../provider_isolation_and_repository_migration/provider_isolation_and_repository_migration_workstream.md#test-relocation)
section. This workstream supplies the [coverage continuity rules](#coverage-continuity-rules) that apply to every
moved or replaced test.

When a migrated generic test also makes provider-specific assertions, record their owner rather than dropping them.

### Browser lanes

While JSEP and the native WebGPU EP coexist, `onnxruntime-web` runs one browser test list against both. Which
implementation a bundle uses, and which bundles the browser suite runs, is described in the JSEP migration doc's
[bundle map](../../onnxruntime_web_jsep_to_webgpu_ep_migration.md#41-current-bundle--export-map-jswebpackagejson) and
[implementation status](../../onnxruntime_web_jsep_to_webgpu_ep_migration.md#11-implementation-status). Which
implementation a browser test exercises is therefore a property of the CI lane, not of the test, and does not change
the test's class or owner. Record the implementation each lane exercises, and treat JSEP lanes as following JSEP
removal rather than this extraction.

## Migrating a test

The [migration procedure](../../../../onnxruntime/test/ep_op_conformance/README.md#migration-procedure) in the EP op
conformance README describes how to migrate a generic C++ test using the
[exporter](../../../../onnxruntime/test/ep_op_conformance/README.md#converting-existing-c-tests). A migration pull
request adds the JSON definitions and deletes the C++ test in the same change.

When reviewing a migration, check:

- Every parameter and loop variant of the C++ test has a corresponding case.
- Every assertion is preserved, including checks made after `Run()` or `GetFetches()` that the exporter does not
  capture.
- Session and run settings, data types, shapes, attributes, and initializer roles match.
- Expected errors and lifecycle behavior are preserved. The suite doesn't support them yet, so tests that check them
  can't be migrated until it does.
- The case runs, blocking, in every lane and on every EP where the C++ test ran, with its nodes assigned to that EP.
  A pass on CPU only, or with the node optimized away, skipped, or run on another EP, does not count.
- Provider-specific or host-specific assertions have a recorded owner.

To reproduce a C++ test's applicability and execution, record its source revision, build configuration, test filter,
random seed, runtime, device, and CI lane.

A required assertion that the suite cannot represent blocks the migration. Extend the suite instead of weakening or
skipping the check.

## Coverage continuity rules

- A test may be deleted only after its replacement is blocking in every CI lane where the test ran, not only in
  WebGPU lanes. Tests that don't apply to WebGPU keep their C++ form until they are migrated.
- A moved or replaced test must protect the same behavior on the same platforms, unless a reduction is explicitly
  approved.
- Forking a shared ORT helper transfers the behavior it implements to the provider. If that behavior was covered only
  incidentally by tests of another consumer, the migration review decides whether existing coverage follows the fork
  or new provider-side coverage is needed.
- Track tests added to or changed in the migration target set throughout migration, and identify which apply to
  WebGPU before extraction. CI should expose untracked tests where practical.
- Case IDs identify semantic variants and stay stable when source tests are reordered. Generated cases are never
  edited independently of their definitions.
- Compilation-only and non-blocking lanes are not evidence of runtime coverage. Browser, package, and
  implementation-specific lanes keep their coverage; results from native lanes do not justify reducing them.

## Current implementation

The pilot established the infrastructure, not migration coverage. Its contract:

- **Hosts.** The standalone runner is a C++20 program that uses only ORT's public headers, ONNX protobuf, and
  nlohmann JSON. It loads an ORT runtime dynamically and runs plugin EPs through `RegisterExecutionProviderLibrary`,
  `GetEpDevices`, and `AppendExecutionProvider_V2`, and fails if the requested EP or device is unavailable. The
  `onnxruntime_provider_test` conformance host runs built-in EPs, using the same EP factories as `OpTester`. Python is
  used only to generate and test data.
- **Cases.** Inputs and outputs are inline, dense float32 tensors. Every case expects success, in a domain the runtime
  supports. Outputs must match the expected type and shape exactly, and values must be within an absolute-plus-relative
  tolerance, with explicit rules for NaN and infinity. Each dataset runs once.
- **Assignment.** Every required node must be assigned to the EP under test, and EPs other than CPU run with CPU
  fallback disabled.
- **Profiles.** A profile has one of two kinds: `builtin`, read by the `onnxruntime_provider_test` conformance host,
  or `plugin`, read by the runner. Each names its EP by its canonical `ep_name`.
- **Export.** `ConfigEpOpConformanceExport(json_path, id)` on an `OpTester` writes one JSON definition if the test
  passes; the test still runs as before. The exporter rejects custom verifiers, expected failures, unsupported
  settings, more than one `Run()` call, and models the generator cannot rebuild.

Add, Mul, Softmax, and Transpose definitions exist, each migrated from an existing C++ test, and the exporter's tests
cover Mul, Split, and contrib Gelu fixtures. All cases use one loader and comparator.

CI runs the suite in three places:

- Every lane that runs `onnxruntime_provider_test` runs the cases on its built-in EPs.
- The [Windows WebGPU plugin lane](../../../../.github/workflows/windows_webgpu.yml) runs them on the WebGPU plugin
  through the runner.
- The [Windows x64 CPU workflow](../../../../.github/workflows/windows_x64_release_build_x64_release.yml) builds the
  runner, the runtime, and the example plugin, and passes them to the
  [infrastructure workflow](../../../../.github/workflows/windows-ep-op-conformance-infrastructure.yml). That workflow
  tests the generator, kit packaging, and the runner, including assignment checks, fallback rejection, failure phases,
  the all-skipped verdict, and setup errors. It then builds the kit packaged by the main build outside the checkout,
  runs the kit's unit tests, and reruns the runner tests with the kit's runner. It does not run the C++ exporter.

Windows system libraries and the MSVC redistributable are prerequisites on the machine that runs the runner.

## Work packages

The [design](ep_operator_conformance_design.md#dependencies-and-ci) defines the CI architecture and requirements; these
packages define deliverables and dependencies. Package numbers do not imply a strict order, and are distinct from the
design's migration phases. Progress is tracked in [Implementation status](#implementation-status).

### 1. Main-build integration

**Deliverables:** build the standalone runner from the main [CMake entry](../../../../cmake/CMakeLists.txt) with
`onnxruntime_BUILD_EP_OP_CONFORMANCE_TEST_RUNNER=ON`, using the parent build's public dependency targets, and enable it
in the [Windows x64 CPU workflow](../../../../.github/workflows/windows_x64_release_build_x64_release.yml). The CPU EP
runs the cases through the `onnxruntime_provider_test` conformance host, not the runner.

**Dependencies:** the design's
[build and generation requirements](ep_operator_conformance_design.md#building-the-runner-and-generating-cases).

**Completion:** direct-target and workflow builds pass, and the infrastructure workflow receives the main build's
outputs.

### 2. Kit and plugin validation CI

**Deliverables:** an infrastructure workflow that reuses the Windows x64 CPU build's outputs to validate the kit and
the runner with the example plugin, without another full ORT build.

**Dependencies:** package 1's outputs. The infrastructure workflow is called from the same workflow run, with a `needs`
dependency on the producer, and downloads the outputs by immutable artifact ID; `needs` cannot span workflow runs.

**Completion:** on Windows x64, the kit builds outside the ORT checkout and passes the
[plugin validation scenarios](ep_operator_conformance_design.md#kit-and-plugin-validation), including supported cases
and intended negative outcomes, with build diagnostics retained. This proves the kit can be consumed and the harness
behaves correctly. It does not prove release publication or WebGPU parity.

### 3. Existing EP CI adoption

**Deliverables:** run the suite on every supported built-in EP in its existing runtime lanes. Lanes that already run
`onnxruntime_provider_test` need only the generated cases and, for EPs that don't support a case, a skip with a reason
in the EP's built-in profile. Plugin lanes run the standalone runner with a plugin profile. The
[migration plan](migration_plan.md) lists the lanes and hosts, and the work for each.

**Dependencies:** package 1's build and generation. Adoption need not wait for package 2. For each EP, establish its
owner, lanes and devices, profile and options, reviewed exclusions, and remaining work. Add hosts only for concrete
lane needs.

**Completion per lane:** the cases run blocking and meet the design's
[CI requirements](ep_operator_conformance_design.md#ci-responsibilities): artifacts reach the test job, target
assignment is verified, fallback is prohibited, and the workflow triggers cover the lane. Runner lanes keep the
[report](../../../../onnxruntime/test/ep_op_conformance/docs/TEST_CONTRACTS.md#cli-and-results). The
[Linux WebGPU workflow](../../../../.github/workflows/linux_webgpu.yml) only builds, so it is not execution evidence.

### 4. Incremental generic migration

**Deliverables:** migrate generic C++ tests to JSON definitions, deleting each C++ test in the same change. Extend the
suite with focused tests as concrete migrations need.

**Dependencies:** each migrated test's lanes must already run the suite blocking (package 3); this is the migration
plan's [per-test rule](migration_plan.md#the-per-test-rule). The exporter and trial exports may proceed earlier, with
the C++ test remaining canonical. The [migration plan](migration_plan.md#migration) describes the order.

### 5. WebGPU parity gate

**Deliverables:** meet the [WebGPU parity gate](#webgpu-parity-gate).

**Dependencies:** WebGPU lane adoption (package 3) and the WebGPU-applicable migrations (package 4). It does not depend
on other EPs' adoption or on unrelated migrations.

### 6. Broader migration and kit publication

**Deliverables:** continue migrating the remaining generic tests after the WebGPU milestone. Publish immutable kit
previews, then release and nightly kits, using package 2's validated packaging, with optional prebuilt runners.

**Dependencies:** kit publication does not depend on completed migration. Publication and release ownership remain to
be established. Static-linkage hosts and an SDK are deferred.

## Interfaces with other workstreams

### Plugin boundary and Web/Wasm integration

- `plugin-boundary` supplies registration, device discovery, and lifetime contracts for dynamic and static plugin EPs.
- `test-conformance` supplies the portable cases and the execution, assignment, fallback, and comparison
  requirements.
- The workstreams must agree how the suite runs statically registered EPs, and which host-specific checks remain
  separate.

### Provider isolation and repository migration

- `provider-isolation` owns the inventory, classification, relocation, and extraction gate for provider-specific tests,
  and supplies provider artifacts, test targets, and CI environments.
- `test-conformance` owns the generic operator tests and supplies the coverage continuity rules.

## Extraction gates

### WebGPU parity gate

This workstream's gate for extraction is met when:

- Every WebGPU-applicable generic operator test in the migration target set, including tests added or changed up to
  extraction, is migrated with all of its variants and assertions.
- Each migrated case runs, blocking, in every applicable WebGPU lane, including native plugin lanes that run the
  isolated or external plugin.
- Target assignment is checked and CPU fallback is prohibited.
- The kit runs independently of the ORT source tree, private test binaries, and Python.

The following do not count toward the gate: exported or generated cases that don't run, a representative subset,
continued execution in a private test binary, skips for missing suite functionality, and weakened checks. A missing
variant or an assertion the suite cannot represent blocks the gate.

The gate does not require migrating generic tests that don't apply to WebGPU; their existing coverage stays intact.
The `provider-isolation` workstream's gates for provider-specific tests apply separately. Loss of any applicable
existing coverage blocks extraction.

## Completion criteria

- Every supported built-in EP runs the suite in its applicable CI lanes; CPU alone is not complete adoption.
- The [WebGPU parity gate](#webgpu-parity-gate) is met before extraction.
- Every generic C++ operator test in the repository has been migrated, with preserved coverage for its applicable EPs
  and lanes, including tests added or changed during migration.
- ORT publishes immutable kits. Each bundles the runner source with the cases generated from the same commit, and
  records its runtime requirements and provenance.
- CPU, built-in, and plugin EPs share case data and checks; no EP has its own expected outputs or validation path.

## Open questions

- Which CI checks best expose tests added to or changed in the migration target set?
- Which upcoming migrations need more data types, bounded validators, expected-error stages, or partial assignment?
- What compatibility policy should provider profiles and run reports follow across kit versions? Definitions and
  generated cases need none, because the runner and cases ship together.
- Which later hosts, such as the browser, can reuse the portable cases without changing their meaning?
