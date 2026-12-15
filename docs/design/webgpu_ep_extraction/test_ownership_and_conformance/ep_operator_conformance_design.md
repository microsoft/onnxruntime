# Execution Provider Operator Conformance Suite

Status: Implemented for the pilot scope; see the workstream's
[implementation status](test_ownership_and_conformance_workstream.md#implementation-status). Part of
[Test Ownership and Operator Conformance](test_ownership_and_conformance_workstream.md). Build and run commands are in
the [EP op conformance README](../../../../onnxruntime/test/ep_op_conformance/README.md).

## Purpose

Define a reusable ONNX Runtime (ORT) operator conformance suite that can validate in-tree and external execution
providers (EPs) against common operator semantics.

The short name is **EP op conformance**. The broader term **EP conformance** is reserved for tests of other provider
contracts, such as registration, device discovery, and lifecycle. This suite checks assignment and fallback only to
establish which EP executes the operator cases; its infrastructure regression checks do not broaden the suite's scope.

The primary external audience is EP implementers. They should be able to build a standalone runner from an EP op
conformance kit and test their plugin without cloning or building the ORT repository or linking private ORT
libraries. Running the cases must not require Python or the kit's sources. The suite should also preserve the value
of ORT's existing operator tests while separating portable test cases from ORT-private C++ test infrastructure.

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

- Build one shared tester, then run it on **all supported built-in EPs** in their applicable CI lanes. All EPs use the
  same cases, and each EP's exclusions are explicit and reviewed. CPU is the first EP, not the goal. Plugin EPs use
  the same cases, execution, and comparison.
- Incrementally migrate the repository's **generic operator C++ tests**, including tests added or changed during
  migration. Add tester functionality only when a concrete migration needs it, with focused tests for each extension.
- Before WebGPU extraction, meet the workstream's
  [WebGPU parity gate](test_ownership_and_conformance_workstream.md#webgpu-parity-gate). Migration of the remaining
  generic tests continues afterwards.
- Use only public ORT APIs at the consumer boundary. A kit supports the ORT version it is packaged from and later
  versions; a plugin that supports earlier ORT versions tests each of them with that version's kit.
- Deliver native execution with dynamically loaded runtimes and plugins first. Browser/Wasm coverage and
  provider-specific tests have their own owners and gates, which a native pass does not satisfy. A native
  static-linkage host is deferred.
- Keep one canonical definition per case and one implementation of each check. Generated files are derived outputs,
  never a second maintained corpus. Running the cases must not require an ORT checkout, an ORT build, or Python.

Provider-specific tests belong to the provider isolation workstream. This work does not:

- Expose `OpTester`, `ModelTester`, or private ORT libraries as a public ABI.
- Require every EP to support every case.
- Replace provider-specific regression tests.
- Define operator semantics independently from ONNX.

## Proposed components

The design separates case authorship, case distribution, and execution:

1. **Definitions.** Readable JSON is the canonical source of each migrated or new case. A C++ test remains canonical
   until it is migrated.
2. **Producers.** The JSON-to-case generator is the only producer of runnable models, tensors, and manifests. The
   ORT-private C++ exporter is an offline migration tool: it writes a JSON definition from an existing `OpTester`
   test, which is reviewed and checked in, then generated like any other definition.
3. **EP op conformance library and conformance hosts.** An exception-free library loads and validates cases and
   profiles, runs each case (skips, session settings, assignment checks, execution, and comparison), and builds the
   report. Conformance hosts derive from the library's `EpCaseRunner` and supply only session creation for their EP:
   - The standalone runner runs plugin EPs through the public API.
   - The `onnxruntime_provider_test` conformance host, a parameterized GoogleTest, runs built-in EPs with `OpTester`'s
     EP factories, in every lane and build variant that runs that test binary.

   See the [migration readiness plan](migration_readiness_plan.md#conformance-hosts).
4. **Provider profiles** supply an EP's setup, options, and reviewed exclusions. They cannot supply alternate models,
   inputs, expected values, or checks.
5. **EP op conformance kits** supply the runner source, generated cases, contracts, and provenance for external use.
   Prebuilt runners are optional conveniences for tested platforms.

The portable contract is the case format and the execution and result semantics. The standalone runner is a native
C++20 executable that uses public ORT headers, ONNX protobuf, and nlohmann JSON. It loads the ORT runtime dynamically
and links no private ORT libraries. Python is used only to generate and test cases, never to run them.

## Relationship to `onnxruntime_provider_test`

`onnxruntime_provider_test` should remain the comprehensive in-tree provider regression executable. It can use
ORT-private helpers and cover implementation details that are inappropriate for an external contract.

The EP op conformance suite should be a second layer:

| Layer | Purpose | Dependencies |
| --- | --- | --- |
| `onnxruntime_provider_test` | In-tree provider and operator regression testing | ORT-private libraries and helpers |
| `ep_op_conformance_test_runner` | Portable EP operator conformance | Public ORT APIs and released case data |

## Case ownership and storage

ORT owns the canonical cases, the producer tools, the shared execution and comparison code, and migration
verification. The suite lives under `onnxruntime/test/ep_op_conformance/`: definitions in `definitions/`, the
generator in `tools/create_cases_from_json.py`, and the C++ library and runner under `src/`. The private exporter is in
`unittest_util/ep_op_conformance_export.cc` and `base_tester`. The formats below describe the pilot's bounded scope;
they are not formal JSON Schemas. Broader formats and kit publication remain future work.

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

A JSON definition is the readable source of a case. The generated manifest indexes the case for execution; it is not
another authored test.

```text
existing C++ test -> exporter (offline) -> review and check in --> JSON definition
new case ---------------------------------------------------------> JSON definition

JSON definition
  -> generator
  -> model.onnx + tensors + case.json
  -> conformance host + provider profile
  -> report
```

Both paths reach runnable cases only through the generator; CI never runs the exporter. See
[Converting existing C++ tests](../../../../onnxruntime/test/ep_op_conformance/README.md#converting-existing-c-tests).

### Definition format

The generator builds a model with one node, in one domain, with typed attributes and no subgraphs or functions. The
model uses IR version 10, imports the node's domain, and names the node `node1`. A case in a domain other than ONNX
also imports ONNX opset 21, so that ORT's layout transformation can run on it. This is not a general ONNX graph
language. Unknown fields and unsupported representations are rejected, not ignored. Definitions have no version field,
because only the generator in the same source tree reads them. The generator accepts definition files or directories
of `*.json` files, and requires case IDs to be unique across all of them.

The [definition format](../../../../onnxruntime/test/ep_op_conformance/docs/DEFINITION_FORMAT.md) defines the fields
and their rules. In summary, a case names its operator, opset, and optional domain and `int`/`ints` attributes, and
lists its inputs and expected outputs as float32 tensors with concrete shapes and finite values. An input may be an
initializer. A case may set its comparison tolerances. A case exported from C++ records the test it came from in
`migrated_from`.

Definitions cannot express other data types or attribute types, missing optional inputs, graphs of more than one
node, expected errors, custom checks, or repeated runs. The generator rejects these rather than approximating them.
Expected values are always authored: generation never runs an EP to obtain them.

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

Case IDs follow the [case ID convention](../../../../onnxruntime/test/ep_op_conformance/docs/TEST_CONTRACTS.md#case-ids),
`<domain>.<operator>.opset<version>.<variant>`. IDs are provider-neutral and stable: they name a semantic variant, not
a position, and profiles maintained outside ORT refer to them. The generator writes each case to a `case-<id>`
directory; the prefix avoids Windows reserved device names without restricting domain names. Manifests, reports, and
skips use the unprefixed ID.

### Generated cases

A generated case is a directory with a manifest (`case.json`), an ONNX model, and named TensorProto files for each
dataset's inputs and expected outputs. The
[runnable case artifacts](../../../../onnxruntime/test/ep_op_conformance/docs/TEST_CONTRACTS.md#runnable-case-artifacts)
contract defines them. The design choices behind it:

- **Fail closed.** Unknown fields, unknown versions, missing files, malformed tensors, and duplicate names are errors.
  Paths must stay inside the case directory, even after symlink resolution.
- **One source for each fact.** The model holds the graph, attributes, opsets, and initializers. The tensor files hold
  the data. The manifest holds the case ID, file paths, comparison policies, required nodes, and provenance, and does
  not repeat values.
- **Names, not positions.** Tensors are matched to model inputs and outputs by name, not by file name or order.
- **One run per dataset.** There is no run-count field or repeated-run protocol.
- **Dense float32 only.** Tensors are named, inline, and dense, with no external data. Other data types, sparse
  tensors, and optional values are not implemented yet.
- **Domains are preserved.** The loaded runtime must provide the schemas and kernels for the model's domains and
  opsets.

### C++ exporter

Export is opt-in: a test calls `ConfigEpOpConformanceExport(json_path, id)` on its `OpTester`.
`BaseTester::RunWithConfig` captures the test once, after building the model and preparing the feeds but before
running it on each EP, and rejects unsupported tests at that point. After the run, if the test has not failed, it
writes one JSON definition with `migrated_from` provenance. The test then continues as before, including its later
assertions. Reusing the tester for another `Run()` does not export again; each variant needs its own ID and capture.

The exporter accepts a test only if the generator would rebuild exactly the same model from the emitted definition:
one node, attributes that are set by the test (exported as `int` or `ints`) or equal to the schema default, inputs and
outputs matching the test's data in order, initializers only as initializers, and float32 tensors with concrete
shapes. It also rejects:

- More than one `Run()` call, custom or disabled verification, and expected failures.
- Custom kernel registries and custom session, run, or graph-resolution settings.
- Sorted-output comparison, missing optional values, non-finite values, and tensors over 1,024 elements.
- Different tolerances for different outputs, and training builds, whose default tolerances differ.

Only explicitly set tolerances are written. Floats are written as the shortest text that round-trips through the
generator, preserving signed zero. The exporter never overwrites an existing file. EPs that the test excludes or
restricts are reported, so the migration can record them as profile skips.

These checks stop a supported export from silently weakening the test. They cannot find assertions made after
`Run()` or `GetFetches()`, or EP-dependent guards in the test source; the migration review must check those.

### C++ migration workflow

The [migration procedure](../../../../onnxruntime/test/ep_op_conformance/README.md#migration-procedure) in the EP op
conformance README describes how to migrate a generic C++ test. The C++ test may be deleted only when every EP and CI
lane where it ran executes the replacement case as a blocking check.

## Execution semantics

For each case, a conformance host:

1. Creates the requested EP: a plugin EP through its library and device, or a built-in EP through its factory.
2. Applies the profile's EP options.
3. Disables CPU fallback with `session.disable_cpu_ep_fallback`, unless the CPU EP is the target, which only the
   `onnxruntime_provider_test` conformance host tests.
4. Loads the generated model with graph optimizations disabled (`ORT_DISABLE_ALL`).
5. Enables `session.record_ep_graph_assignment_info`, and uses the public assignment APIs to require each required
   node on the target EP. Transformations that still run, such as layout transformation, cannot make a missing node
   pass.
6. Runs each dataset once, in order, on the case's session.
7. Compares every output with its comparison policy.
8. Records diagnostics without changing the outcome.

The [execution and comparison](../../../../onnxruntime/test/ep_op_conformance/docs/TEST_CONTRACTS.md#execution-and-comparison)
contract defines the exact rules.

Disabling CPU fallback is essential: a correct result produced by the CPU EP says nothing about the target EP. When
the CPU EP is itself the target, there is nothing to fall back from, and ORT rejects a session that disables CPU
fallback while nodes are assigned to the CPU EP.

Assignment checks and successful execution prove that ORT dispatched the nodes to the EP, not how the EP used its
hardware. The pilot rejects any assignment to another EP. Cases that intentionally allow partial assignment would need
an explicit, per-node contract, classified separately from strict cases; they must not let an EP use CPU helpers in
general.

Session creation is the only part that depends on the EP. The library's `EpCaseRunner` does the rest and passes each
host the session settings to apply:

| Target | Host and setup | Fallback and assignment |
| --- | --- | --- |
| Built-in CPU | `onnxruntime_provider_test` conformance host, with `OpTester`'s CPU factory | CPU fallback stays enabled; nodes must be on `CPUExecutionProvider` |
| Other built-in EP | `onnxruntime_provider_test` conformance host, with `OpTester`'s `DefaultXxxExecutionProvider()` factory | CPU fallback disabled; nodes must be on the EP's canonical name |
| Plugin EP | Standalone runner: register the library, enumerate `GetEpDevices`, select a device, and call `AppendExecutionProvider_V2` | CPU fallback disabled; nodes must be on the EP name the plugin reports |

Legacy provider-bridge DLLs are not plugin EP libraries and must not be registered as such. A missing EP or device
fails the run; the host never substitutes CPU. The runtime and EP must still be compatible: one set of cases does not
imply one universal runtime package.

## Result semantics

Each selected case produces exactly one result:

- `PASS`: the target EP ran every required node and every output matched.
- `FAIL`: an output did not match, or the target EP did not run a required node.
- `SKIP`: the provider profile excludes the case, with a documented reason.

A skip is legitimate only when the profile declares it. If the profile doesn't skip a case and the EP won't run it,
the case fails. A skip names a stable case ID or an operator, and gives a reason. Wildcard skips are not supported,
because they hide coverage loss.

A run must not succeed without testing anything:

- A missing device, an invalid profile, a corrupt case, a missing dataset, or an empty selection is an error.
- A run in which every case is skipped is unsuccessful.
- A skip that names no selected case is listed in `unmatched_skips` rather than failing the run. The case it may have
  been meant for still runs, so it cannot hide a result.

Setup and input errors are reported separately from case failures. A passing run covers only the selected cases.
Migration review must still verify every C++ test in the target set; a pass count is not evidence of migration.

## Comparison semantics

Each case owns its comparison policy. A policy can express absolute and relative tolerances and how NaN is treated.
Exact comparison is both tolerances set to zero. Type-specific rules, ordering rules for operators with several valid
output orders, and custom checks are future work, to be added when a migration needs them.

The comparator requires each output to be a dense float32 tensor with exactly the expected shape, without broadcasting
or type conversion, and accepts an element when:

$$
|a-e| \leq \mathrm{atol} + \mathrm{rtol}\,|e|
$$

where $a$ is the actual value and $e$ the expected value. The comparator tests this acceptance condition directly, so
a NaN cannot pass by failing an inverted mismatch check. The finite-value arithmetic matches `OpTester`'s float32
policy. The [contract](../../../../onnxruntime/test/ep_op_conformance/docs/TEST_CONTRACTS.md#execution-and-comparison)
defines the precision of each step and the rules for NaN, infinity, and signed zero.

`OpTester` accepts an actual infinity where positive `FLT_MAX` is expected; the suite deliberately doesn't. Migrating a
test that relies on that exception needs review rather than a claim of equivalent comparison.

Supporting more data types will need per-tensor types and type-specific comparison that preserves integer precision.
Mixed-type inputs and outputs must not pass through float32 storage.

A provider might eventually need a narrow tolerance override where its precision requires it. Such an override would
need a reason, appear in the report, and be reviewed against the migration gates. Provider-wide tolerance inflation
is not acceptable. The pilot has no overrides.

## Provider profiles

A profile selects an EP's setup and declares its reviewed exclusions. It never supplies alternate models, expected
values, or checks, and it must not become a second implementation of the EP's `GetCapability()`. The
[target profile](../../../../onnxruntime/test/ep_op_conformance/docs/TEST_CONTRACTS.md#target-profiles) contract is
the single definition of the format.

Profiles contain nothing specific to a platform or machine, so one profile serves an EP on every platform. The plugin
library's location differs by platform and installation, so it is a runner argument (`--ep-library`), like the
runtime's. There are two kinds of profile:

- **Plugin profiles**, read by the standalone runner. The runner registers the library, enumerates `GetEpDevices()`,
  keeps the devices whose EP name matches the profile's `ep_name`, and appends the selected one with
  `AppendExecutionProvider_V2`. No matching device is an error, never a CPU substitution or a skip.
- **Built-in profiles**, read by the `onnxruntime_provider_test` conformance host. It creates EPs with `OpTester`'s
  factories and uses built-in profiles only for their skips. Built-in profiles cannot contain plugin fields.

Capability declarations, tags, and tolerance overrides would need future explicit contracts; profiles don't accept
them.

## Distribution

The suite is distributed as source: a versioned EP op conformance kit, packaged from an ORT build by
`tools/package_kit.py`. EP implementers build the runner from the kit; they don't need an ORT source build, private
libraries, or the producer tools. Prebuilt runners, built from the kit's commit, may be offered for tested platforms,
but are not required for every release.

The kit's layout:

```text
onnxruntime-ep-op-conformance-<ORT_VERSION>/
  README.md            EP developer guide (KIT_README.md in the repository)
  docs/                BUILDING.md and TEST_CONTRACTS.md
  cases/               generated cases
  src/
    CMakeLists.txt
    common/            sources shared by the library and runner
    library/           EP op conformance library and its unit tests
    runner/            standalone runner and its unit tests
      ort_include/     ORT's public C and C++ API headers
  LICENSE
  ThirdPartyNotices.txt
  VERSION_NUMBER
```

The headers under `src/runner/ort_include` are copied from the ORT build the kit is packaged from. ORT's own build
stages the same flat header set, as in an ORT release package, so the in-repository and kit builds of the runner use
the same headers. Definitions, Python tools and their tests, and CI scripts stay in the repository.

Building the kit needs C++20, CMake, and the public dependencies it downloads, whose checksums are pinned. Running the
built runner needs only the cases, a profile, a compatible runtime and EP, and their native dependencies. Offline
dependency acquisition is not required yet.

### Versioning and compatibility

The runner and the cases are supported only as a pair from the same commit. Definitions and case manifests therefore
need no format versioning; the manifests' `schema_version` is planned for removal, and unknown fields stay rejected.
Provider profiles and reports do cross kit versions, because EP implementers keep profiles in their own repositories
and external tools parse reports. They keep `schema_version`, and they are the formats that need a compatibility
policy.

A kit supports the ORT version it was packaged from and later versions. Its runner requires a runtime that supports
the ORT API version of its headers, and its cases may use operator versions that earlier runtimes don't support. An
external EP should test against at least:

- The minimum ORT release it supports, with that release's kit.
- The current ORT release.
- An ORT `main` or nightly kit, as an early warning.

Runner binaries are platform-specific; cases and contracts are platform-neutral. Source availability does not
establish portability to untested platforms. Kit CI currently builds the kit on Windows x64.

Kits packaged in pull request CI exercise the release-preparation path, but they are not published. Release and
nightly ownership, version policy, publication, and platform coverage are follow-up work.

## Running a plugin EP

A plugin profile supplies the registration name, the EP name, the device index, options, and skips. The runner's
arguments supply the runtime and the plugin library:

```powershell
ep_op_conformance_test_runner `
  --runtime .\runtime\onnxruntime.dll `
  --ep-library .\provider\my_ep.dll `
  --profile .\provider-profile.json `
  --cases .\cases `
  --report .\results.json
```

The caller chooses the registration name; the EP name must match the name the plugin's factory reports. The EP
developer guide (the kit's README) includes a profile template. The
[CLI and results](../../../../onnxruntime/test/ep_op_conformance/docs/TEST_CONTRACTS.md#cli-and-results) contract
defines the arguments, the report format, and the exit codes. In short:

- The report lists one result per selected case, with its status, reason, failure phase, and provenance, plus totals
  and `unmatched_skips`.
- Exit code `0` requires at least one passing case and no failures. Exit code `1` means a case failed or none passed,
  including an all-skipped run. Exit code `2` means a setup, input, or report-writing error; no report is guaranteed.

## Deferred hosts

Browser/Wasm execution and a native static-linkage host are deferred. Future hosts must use the same cases and
checks, without separately authored expected outputs or weaker result rules. The native hosts don't validate ORT Web
assembly, browser loading, static registration, or parity between static and dynamic builds, so existing browser
coverage must not be removed on the strength of native results.

## Provenance

A generated case records its definition file in `source`, and a definition exported from C++ adds `migrated_from`
with the original test's suite and name. Results carry the case's `source` unchanged. This is not a complete
reproducibility record. Published reports and kits should also record the suite and format revisions, source commit,
generator version, runtime and EP versions, the selected device and environment, and the case selection. Unknown EP
provenance stays unknown rather than being guessed.

## Dependencies and CI

| Stage | Dependencies |
| --- | --- |
| Generation | Python, NumPy, and ONNX. Exporting a C++ test to JSON needs ORT's private test build, and is an offline migration step. |
| Build | C++20, CMake, public ORT headers, nlohmann JSON, and matching ONNX and protobuf headers and libraries. A kit build downloads these, with pinned checksums. |
| Execution | The built runner or test binary, the cases, a profile, the runtime, the plugin EP if any, and their native dependencies. No source checkout, Python, generator, or private ORT test libraries. |

### CI responsibilities

Existing EP workflows run the cases on their EPs, in their applicable runtime lanes, using their source-built runtime
and EPs. They keep their normal checkout, Python and build tools, native dependencies, and devices. CPU is a target
like any other. Built-in and plugin EPs use the same cases, assignment rules, and comparator. There is no central
matrix of all EPs duplicating those workflows. Lanes that only compile don't provide execution coverage.

Checks of the shared infrastructure run once, in one designated workflow, not in every EP lane. They cover
generation, case validation, comparison, the kit build, plugin setup, assignment and fallback rejection, and skip and
error handling. They need a limited sample plugin: the CPU EP supports almost every operator, so it can't show that an
unsupported node fails rather than falling back. The exporter's tests also run in source CI.

Workflow triggers must route changes to the cases, the producers, the runner, profiles, and the relevant public APIs
to the lanes that run them.

### Building the runner and generating cases

The main ORT build builds the standalone runner when `onnxruntime_BUILD_EP_OP_CONFORMANCE_TEST_RUNNER=ON`. It builds
the same sources as a kit build, against the same public API: the parent build supplies the public ONNX, protobuf,
and JSON targets, without private ORT libraries, a second dependency-fetch stack, or a second runner implementation.

This in-repository runner build exists for the plugin EPs built in this repository, such as the CUDA and WebGPU
plugins. Their lanes already build ORT and the plugin, so building the runner alongside reuses the build's
dependencies and takes seconds; building it from a kit would fetch and build them again. Plugin EPs maintained
outside the repository use a kit. When the in-repository plugin EPs move out, the in-repository runner build and its
header staging can be removed. ORT's build will then need only the EP op conformance library, for the
`onnxruntime_provider_test` conformance host, and kits can be packaged from `cmake --install` output, whose `include`
directory holds the same flat public header set that release packages contain.

The runner needs dynamic library loading and ONNX model loading, so static-only and minimal runtimes can't use it;
WebAssembly needs a separate host. Cross-compilation and Android and iOS deployment of the runner are not enabled or
validated yet. The build rejects these configurations with errors that say which case applies.

Building the runner does not register an EP run with CTest; plugin lanes invoke the runner directly with an explicit
runtime, profile, cases, and report path. The library's and runner's unit tests are registered with CTest.

Builds with unit tests generate the cases by default (`onnxruntime_GENERATE_EP_OP_CONFORMANCE_TEST_CASES`), into the
test binary's `testdata/ep_op_conformance`, using the build's Python environment. Lanes that build and test in
separate jobs carry that directory to the test job. Generation writes fresh output each time, with no cache or
incremental update, and doesn't run an installed ORT to produce expected values. Generated files are never edited by
hand. Negative test fixtures stay separate from the canonical cases.

Pull requests generate from their own definitions and generator, never from a mutable archive of `main` or a cache.
Keep reports and logs even on failure, with the case selection, revisions, runtime and profile, and the available
plugin and device provenance.

### Kit and plugin validation

Kit validation uses a shared runtime and a limited sample plugin built from the same revision and configuration. It
reuses an existing source build rather than adding a full ORT build for this purpose: the Windows x64 CPU workflow
packages the kit from its build, and the infrastructure workflow it calls downloads the kit, runtime, and sample plugin
by immutable artifact ID.

The infrastructure workflow checks out the same commit for its scripts and tests, and builds the kit outside that
checkout; it does not use a prebuilt runner. It keeps configure, build, and test logs even on failure, and reuses the
canonical cases and the native comparison rather than a second corpus or validation framework.

The sample plugin supports equal-shape float32 Mul, including scalar and initializer inputs, but not Add. The tests
check that:

- Supported Mul cases pass, with their nodes assigned to the plugin.
- A Mul case with a wrong expected value fails comparison.
- An unskipped Add case fails at session creation, because CPU fallback is disabled.
- A skipped Add case, with its reason, coexists with passing Mul cases.
- Invalid libraries and devices, malformed cases and profiles, and all-skipped selections produce their intended
  failure or error, not merely any nonzero exit code.
- Unmatched skips appear in `unmatched_skips`.

A missing runtime dependency must not satisfy a negative test. The sample plugin isn't expected to support the growing
set of cases, and its failures are never skipped automatically. It runs only with its matching runtime, and proves the
harness's behavior, not WebGPU or GPU execution.

The [workstream](test_ownership_and_conformance_workstream.md#work-packages) owns the deliverables, workflow changes,
and completion checks, and describes the current CI wiring. Its work packages are distinct from the migration phases
below.

## Migration approach

### Phase 1: Shared tester and EP adoption

Land the tester and CPU CI, then run the cases on all supported built-in EPs in their applicable lanes, with one set
of cases and reviewed exclusions rather than EP-specific cases or inflated tolerances. Exercise CPU, plugin setup, and
at least one other built-in EP with the same cases and checks, including output mismatches, missing EPs and devices,
and assignment rejection. The sample plugin tests the harness, not WebGPU.

### Phase 2: Incremental generic C++ migration

Migrate the repository's generic operator tests incrementally, using the workflow above. The migration target set
includes generic ONNX and contrib tests wherever they are written, not only under WebGPU directories, and tests added
or changed during migration. Extend the tester only for concrete needs, with focused tests.

Verify each replacement against the original test's execution and assertions in every applicable EP lane. Decide
applicability from where the nodes actually ran, not from a passing test, which may have bypassed the EP. Execution
on CPU only, with the node optimized away, skipped, or partly or wholly failing, doesn't count. Keep case IDs stable
when tests are reordered or added, and review semantic changes. Keep existing coverage until every applicable lane
runs the replacement.

### Phase 3: WebGPU parity before extraction

Meet the workstream's [WebGPU parity gate](test_ownership_and_conformance_workstream.md#webgpu-parity-gate).
Legitimate support exclusions stay explicit and reviewed; they cannot remove existing WebGPU coverage. Provider-specific
and browser/Wasm coverage have their own gates.

### Phase 4: Continue migration and publish kits

Migrate the remaining generic tests after the WebGPU milestone. Publish immutable kit previews, then release and
nightly kits, with optional prebuilt runners, for external CI. Migration is complete when every generic C++ test in
the target set has an equivalent replacement in its applicable EP lanes. External runs use only the native runner and
its dependencies, the cases and profile, the runtime, and the plugin, without private test binaries or Python. Kit
publication alone proves neither WebGPU parity nor complete migration.

## Remaining design work

- Identify the generic C++ tests in the migration target set and their applicable EP lanes, and verify migration
  equivalence against them.
- Add the data types and checks that concrete migrations need, expected-error stages, and explicit rules for partial
  assignment.
- Define the compatibility policy for provider profiles and reports, and finalize provenance and deterministic
  generation checks.
- Remove `schema_version` from case manifests. Definitions no longer have it.
- Define release artifacts, dependency packaging, large-data distribution, and later hosts separately.
