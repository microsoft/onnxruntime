# EP Operator Conformance

Execution provider (EP) operator conformance tests validate EP operator outputs using portable test cases.

A standalone native runner loads an ONNX Runtime (ORT) library, registers a plugin EP, executes the selected cases, and
reports results as JSON. Built-in EPs run the same cases in ORT's own tests.

**Plugin EP developers:** start with [KIT_README.md](KIT_README.md). It is the README of the EP op conformance kit,
which contains the runner sources and the generated cases, and describes how to run them on your EP.

This README is for ORT developers. It covers authoring shared operator cases, migrating existing C++ tests, and
maintaining test parity for built-in EPs in the ORT repository.

## Overview

```text
definitions/*.json --create_cases_from_json.py--> cases --+--> onnxruntime_provider_test --> built-in EPs
                                                          +--> kit --> standalone runner --> plugin EPs
```

- **Definition:** a JSON description of one or more cases, in `definitions/`.
- **Case:** a generated directory with an ONNX model, one or more datasets, and a manifest, `case.json`. A **dataset**
  is one set of inputs and expected outputs for one run of the model.
- **Required nodes:** the nodes of a case's model that must be assigned to the EP under test. **Assignment** is ORT's
  choice of EP for each node.
- **Target profile:** JSON that selects the EP under test and its options, and lists cases to skip with reasons. The
  runner takes a plugin profile; the `onnxruntime_provider_test` conformance host reads built-in profiles.
- **Conformance host:** a program that runs the cases through the EP op conformance library. There are two:
  - The **`onnxruntime_provider_test` conformance host**, the GoogleTest suite `EpOpConformanceTest` in
    `onnxruntime_provider_test`, runs the cases on built-in EPs.
  - The **runner**, a standalone executable, runs the cases on a plugin EP.
- **Kit:** the runner's sources and the generated cases, packaged with their documentation for plugin EP developers.

## References

- [Case definition format](docs/DEFINITION_FORMAT.md): the JSON format in which cases are authored.
- [Test contracts](docs/TEST_CONTRACTS.md): case formats, target profiles, execution rules, comparisons, and reports.
- [Building the runner](docs/BUILDING.md): build requirements, ORT headers, and dependency options.

## Repository setup

Run the examples from the ORT repository root, in bash or PowerShell. Create a Python virtual environment once, or
activate an existing development environment, and install the dependencies used by the tools and Python tests:

```shell
python -m venv .venv
source .venv/bin/activate         # Linux and macOS
# .venv\Scripts\Activate.ps1      # Windows PowerShell
python -m pip install -r onnxruntime/test/ep_op_conformance/tools/requirements.txt
```

The examples use the `Release` configuration; substitute your own throughout. `build.py` builds ORT in
`<build directory>/<configuration>`, so with `--build_dir build` its CMake build tree is `build/Release`. Visual Studio
builds put ORT's binaries, including the test executables, in a further `Release` subdirectory, `build/Release/Release`;
other generators put them in `build/Release`. The examples write their other outputs under
`build/ep_op_conformance_out`, which is separate from `build/Release/ep_op_conformance`, where ORT's build puts the
runner. The case generator
(`tools/create_cases_from_json.py`) and the kit packager (`tools/package_kit.py`) fail if their output directory
already exists, so remove earlier output first.

## Authoring operator tests

Keep models, inputs, authored expected outputs, and comparisons provider-neutral. Put EP-specific options and
exclusions in target profiles, each with its reason, so that every provider runs the same cases.

Author cases as JSON definitions in `definitions/`, one file per operator, for example `definitions/ai.onnx.Mul.json`.
It contains one case, an elementwise multiplication of two 3x3 tensors migrated from `MathOpTest.Mul_float`:

```json
{
  "cases": [
    {
      "id": "ai.onnx.Mul.opset7.float32_3x3",
      "operator": "Mul",
      "opset": 7,
      "inputs": [
        {"name": "A", "shape": [3, 3], "values": [1, 2, -1, 0.0, 1.5, -100, -5, 9.3, -10000]},
        {"name": "B", "shape": [3, 3], "values": [-1, 4.4, 432.3, 0.0, 3.5, 64, -5.4, 9, 10000]}
      ],
      "outputs": [
        {"name": "C", "shape": [3, 3], "values": [-1, 8.8, -432.3, 0.0, 5.25, -6400, 27, 83.7, -1e+08]}
      ],
      "migrated_from": {"suite": "MathOpTest", "test": "Mul_float"}
    }
  ]
}
```

The [case definition format](docs/DEFINITION_FORMAT.md) specifies the fields, their defaults, and the cases generated
from them. Expected outputs come from test authors; generation does not establish their mathematical correctness.

ORT's build generates the cases when case generation is enabled; see
[built-in EP integration](#built-in-ep-integration). To generate them separately:

```shell
python onnxruntime/test/ep_op_conformance/tools/create_cases_from_json.py --definitions onnxruntime/test/ep_op_conformance/definitions --output build/ep_op_conformance_out/cases
```

Generation produces one `case-<id>` directory per case, containing `case.json`, `model.onnx`, and TensorProto input and
expected-output files. Generated cases are derived outputs: regenerate them when definitions change rather than
editing them.

To add a case, add its object to the `cases` array of its operator's definition file, creating the file for a new
operator. Then rebuild `onnxruntime_provider_test` in the build from [building with ORT](#building-with-ort), which
regenerates the cases, and run the case on the built-in EPs, for example the Mul case above:

```shell
python tools/ci_build/build.py --config Release --build_dir build --build --parallel --targets onnxruntime_provider_test
# From the directory with ORT's binaries:
./onnxruntime_provider_test '--gtest_filter=EpOpConformanceTest.*ai_onnx_Mul_opset7_float32_3x3'
```

## Building with ORT

Configure and build ORT with the runner and the generated cases:

```shell
python tools/ci_build/build.py --config Release --build_dir build --build_shared_lib --update --build --parallel --cmake_extra_defines onnxruntime_BUILD_EP_OP_CONFORMANCE_TEST_RUNNER=ON
```

The rest of this README uses this build. Its later commands rebuild individual targets with `--build --targets`, which
reuses this configuration. Case generation needs the Python packages installed under
[repository setup](#repository-setup); see [built-in EP integration](#built-in-ep-integration).

The runner is `build/Release/ep_op_conformance/runner/Release/ep_op_conformance_test_runner.exe` in Visual Studio
builds and `build/Release/ep_op_conformance/runner/ep_op_conformance_test_runner` otherwise. The ORT runtime library,
`onnxruntime.dll`, `libonnxruntime.so`, or `libonnxruntime.dylib`, is in the directory with ORT's binaries.

Building the runner also builds the shared runtime. The runner uses ORT's dependency targets and builds against ORT's
public headers. It requires a full (not minimal) shared-library build with C++ exceptions enabled, and is not supported
when cross-compiling or for Android, iOS, or WebAssembly. To build the runner on its own, see
[building the runner](docs/BUILDING.md).

## Migrating C++ tests

Migrating a generic C++ `OpTester` test moves it to a case definition and deletes the C++ test in the same pull
request. The case must preserve the test's execution and assertions on every EP and in every CI lane where the test
runs. Keeping the C++ test, or a copy of it, means the test is not migrated. The
[migration plan](../../../docs/design/webgpu_ep_extraction/test_ownership_and_conformance/migration_plan.md) describes when a test can be migrated and the order of migration, and the
[workstream](../../../docs/design/webgpu_ep_extraction/test_ownership_and_conformance/test_ownership_and_conformance_workstream.md) describes the extraction requirements.

### Exporting a test

The ORT-private exporter converts an existing `OpTester` test into a JSON definition, once. It is an offline
developer tool: export locally, review the JSON, and check it in. CI never runs the exporter; it generates
cases only from checked-in definitions.

Enable export for one tester by calling `ConfigEpOpConformanceExport(json_path, id)` before running it, for example in
`MathOpTest.Sub_float`:

```c++
OpTester test("Sub");  // ONNX opset 7, OpTester's default
test.ConfigEpOpConformanceExport("sub_float.json", "ai.onnx.Sub.opset7.float32_3x3");
```

The exporter writes a definition file with one case, with the stable case `id`, to a new file at `json_path`, recording
the Google Test suite and test names as `migrated_from`. A relative `json_path` is resolved against the test's working
directory. It captures the model, inputs, authored expected outputs, and comparison policy, and writes the file only
if the test has not failed after its run; normal inference and follow-up assertions continue. It never overwrites an
existing file. If the test excludes or restricts execution providers, the exporter reports them on stderr.

### Supported subset

Export accepts a test only when its model is exactly what the generator rebuilds from the emitted JSON:

- One node in one domain. Attributes the test sets with `AddAttribute` are exported, including ones equal to the
  default; `int` and `ints` are supported. Every other attribute must equal the operator schema's default.
- Node inputs and outputs matching the authored inputs and outputs in order, with no missing optional inputs.
- Float32 tensors with concrete declared shapes matching the data; no symbolic or undeclared dimensions.
- Initializer inputs stored only as initializers; other inputs as graph inputs.
- Finite values and at most 1,024 elements per tensor.
- One comparison policy shared by all outputs. Only tolerances the test set are written; unset ones are omitted and
  take the generator's defaults, which match `OpTester`'s inference defaults. `AddOutput` treats a `0.0f` tolerance
  argument as unset; use `SetOutputAbsErr`/`SetOutputRelErr` for an exact 0. Export from `ENABLE_TRAINING` builds,
  whose defaults differ, is rejected.
- One run with the standard verifier and baseline session, run, and resolve options.
- A case ID starting with `<domain>.<operator>.opset<version>.` for the exported node and opset. `OpTester` defaults
  to ONNX opset 7 when a test does not pass one, so check the reported prefix.

Anything else is rejected instead of being dropped or approximated: custom verifiers, expected failures, disabled or
sorted verification, repeated runs, custom registries or options, and unsupported graph, attribute, or value forms.
The supported subset is expected to grow as migration proceeds. Other attribute types, dtypes, and model forms are
added to the exporter, the generator, and the [case definition format](docs/DEFINITION_FORMAT.md) together with the
first case that needs them, each with focused tests; see the
[migration plan](../../../docs/design/webgpu_ep_extraction/test_ownership_and_conformance/migration_plan.md). A test that cannot be exported is
blocked until support is added; it is not excluded from migration.

### Migration procedure

1. Select the concrete C++ test variant and a case ID. Keep IDs stable when tests are reordered or added. Confirm
   it is generic operator coverage rather than provider-specific or host-specific behavior; split a test that mixes
   the two, and migrate only the generic part.
   Likewise, a test that also checks data types the exporter does not support keeps those checks, as
   `MathOpTest.Mul_float16` and `MathOpTest.Mul_bfloat16` do for the float32 case migrated from `MathOpTest.Mul_float`.
2. Add the export call locally and run the test on CPU; the exporter writes the JSON only if the test passes. Remove
   the export call afterwards.
   Review the JSON: it must reflect authored expected values and comparison policy, not observed EP outputs.
3. Add the exported case object, from the `cases` array of the exported file, to its operator's definition file. Run
   the generated case on the built-in EPs with `onnxruntime_provider_test`, alongside the original C++ test. Audit
   assertions outside the exported data, such as custom checks on fetched outputs, guards, error expectations, and
   provider-dependent behavior. For each provider the C++ test excludes, add a profile exclusion for the case, with its
   reason, or drop a stale exclusion.
4. Check in the definition file and delete the C++ test in the same pull request. CI generates the cases from every
   file in `definitions/` and runs them in each enabled EP lane.
5. Confirm in the pull request's CI that the cases run, blocking, in every lane and on every EP where the C++ test ran
   (see [Checking EP coverage](#checking-ep-coverage)), and record that evidence in the pull request. A test that runs
   in a lane that doesn't run the cases yet can't be migrated.

For example, with the export call above added to `MathOpTest.Sub_float`, rebuild and run the test to export it:

```shell
python tools/ci_build/build.py --config Release --build_dir build --build --parallel --targets onnxruntime_provider_test
# From the directory with ORT's binaries:
./onnxruntime_provider_test '--gtest_filter=MathOpTest.Sub_float'
```

After adding the exported case to its definition file, rebuild to regenerate the cases, then run the case:

```shell
python tools/ci_build/build.py --config Release --build_dir build --build --parallel --targets onnxruntime_provider_test
# From the directory with ORT's binaries:
./onnxruntime_provider_test '--gtest_filter=EpOpConformanceTest.*ai_onnx_Sub_opset7_float32_3x3'
```

Exported data does not capture arbitrary follow-up C++ assertions. The
[comparison contract](docs/TEST_CONTRACTS.md#execution-and-comparison) also identifies the legacy infinity-comparison
behavior that portable replay does not retain.

### Checking EP coverage

Decide which EPs and lanes a test applies to from where its nodes actually ran, not from a passing test, which may
have bypassed the EP. `OpTester` runs a test that passes no EP exclusions on every EP in the build, and silently skips
an EP or falls back to CPU where the EP doesn't take a node. Check each EP's kernel registrations or op builders
first, then confirm in CI. A run on CPU only, or with the node optimized away, skipped, or failing, doesn't count.

An EP that doesn't support a case skips it in its profile, with a reason. The
[Windows x64 CPU workflow](../../../.github/workflows/windows_x64_release_build_x64_release.yml) also runs the C++
tests on the example plugin EP, which the `onnxruntime_provider_test` conformance host doesn't run. Add cases for
tests that ran there to the example plugin step of the
[infrastructure workflow](../../../.github/workflows/windows-ep-op-conformance-infrastructure.yml), which runs them
through the runner.

### Reviewing a migration

Check that:

- Every parameter and loop variant of the C++ test has a corresponding case.
- Every assertion is preserved, including checks made after `Run()` or `GetFetches()` that the exporter does not
  capture.
- Session and run settings, data types, shapes, attributes, and initializer roles match.
- Expected errors and lifecycle behavior are preserved. The suite doesn't support them yet, so tests that check them
  can't be migrated until it does.
- The case runs, blocking, in every lane and on every EP where the C++ test ran, with its nodes assigned to that EP.
  A pass on CPU only, or with the node optimized away, skipped, or run on another EP, does not count.
- Each profile skip added for the case has a reason, and the EP doesn't support the case.
- Provider-specific or host-specific assertions have a recorded owner.

To reproduce a C++ test's applicability and execution, record its source revision, build configuration, test filter,
random seed, runtime, device, and CI lane.

A required assertion that the suite cannot represent blocks the migration. Extend the suite instead of weakening or
skipping the check.

## Built-in EP integration

Built-in EPs are tested inside ORT's own test build, not through the standalone runner. The
`onnxruntime_provider_test` conformance host ([ep_op_conformance_test.cc](../providers/ep_op_conformance_test.cc))
runs the generated cases with the same EP factories `OpTester` uses, in every lane and build variant that runs that
test binary; see the
[migration plan](../../../docs/design/webgpu_ep_extraction/test_ownership_and_conformance/migration_plan.md#conformance-hosts).

Builds with unit tests generate the cases by default, through `onnxruntime_GENERATE_EP_OP_CONFORMANCE_TEST_CASES`,
which is on unless the build is minimal or reduced-operator. Generation needs a Python with the packages in
`tools/requirements.txt`; configuration fails if they are missing. Set the option `OFF` to build without the cases.
The build generates the cases from `definitions/` into `testdata/ep_op_conformance/cases` next to the test binary
whenever a definition or the generator changes, so the existing test-data delivery reaches Android, iOS, and Wasm.

```shell
./onnxruntime_provider_test '--gtest_filter=EpOpConformanceTest.*'
```

There is one test per built-in EP in the build and case, named `<EP label>_<case ID>` with non-alphanumeric
characters replaced by `_`. The EP label is the EP name, or `CUDANHWCExecutionProvider` and
`CoreMLExecutionProvider_MLProgram` for those `OpTester` variants. In TensorRT builds, as with `OpTester`, only the
TensorRT EP runs. A build without generated cases reports a single skipped test; a build that generated them fails
if they are missing at run time. An EP whose factory returns no provider in the current environment is skipped.

Exclusions for built-in EPs live in [built-in profiles](docs/TEST_CONTRACTS.md#built-in-profiles) in
[`profiles/`](profiles/README.md). Plugin EPs are tested with the standalone runner and
[plugin profiles](KIT_README.md#configure-your-plugin).

The runner and the `onnxruntime_provider_test` conformance host share the EP op conformance library under
`src/library/`, in namespace `ort_ep_op_conformance`. Its public headers are in
`src/library/include/ort_ep_op_conformance/`; everything else is internal:

| Header | Purpose |
| --- | --- |
| `status.h` | `Status` and `Result<T>`: errors returned as values |
| `case.h` | The case model and `LoadCases` |
| `profile.h` | `Profile` and `LoadProfile` |
| `ep_case_runner.h` | `EpCaseRunner`, `CaseSession`, and `SessionSettings`: running cases on one EP |
| `report.h` | Case results, run reports, and their JSON form |

A host derives from `EpCaseRunner` and implements its private `CreateSession(test_case, settings)`, which creates a
session for the case on the host's EP, applying the settings it is given. It can instead return `SkipCase` with a
reason, to skip a case when that is not a failure for the host; the `onnxruntime_provider_test` conformance host
does this for an EP that is not available in the current environment. `EpCaseRunner` handles everything else: skips,
session settings, assignment checks, execution, and comparison. Each host decides which profiles and EPs it accepts.

Header-only utilities that the library and the runner share, but that are not part of the library's API, are in
`src/common/`.

`src/CMakeLists.txt` is one CMake project containing the library (`src/library/`), the runner (`src/runner/`), and
`src/common/`. As in ORT, sources include the project's headers by their paths from `src/`, for example
`"library/json_util.h"`, and the library's public headers as `"ort_ep_op_conformance/<header>"`.

- **Built on its own,** as from a kit, the project fetches its dependencies.
- **In ORT's build,** the project is added once, whenever ORT builds `onnxruntime_provider_test` or the runner. ORT
  supplies the dependency targets and C++ standard, and applies its own compile settings to the project's targets,
  since `onnxruntime_provider_test` links the library. It does not add ORT's internal include directories, so the code
  builds against ORT's public headers only, as in the kit.

The library reports errors as values rather than throwing them, so it also works in ORT builds with exceptions
disabled, where it is compiled with those builds' settings. The standalone runner requires exceptions; it can still
test a runtime built without them, since it calls ORT only through the C API.

## Debugging a failing case

- **On a built-in EP**, run its test alone, for example
  `'--gtest_filter=EpOpConformanceTest.*CPUExecutionProvider_ai_onnx_Mul_opset7_float32_3x3'`. A failing test
  prints the case's result, whose `phase` says whether session creation, assignment, or execution and comparison
  failed, and whose `reason` gives the details.
- **On a plugin EP**, run the runner as the plugin's CI lane does, with that plugin's profile and the single case's
  directory as `--cases`, for example `testdata/ep_op_conformance/cases/case-ai.onnx.Mul.opset7.float32_3x3` in
  the directory with ORT's binaries. The case's result in the report has the same `phase` and `reason`. For the
  WebGPU plugin, see the run step in [windows_webgpu.yml](../../../.github/workflows/windows_webgpu.yml).

## Packaging an EP op conformance kit

Package a kit from the ORT source tree:

```shell
python onnxruntime/test/ep_op_conformance/tools/package_kit.py --output build/ep_op_conformance_out/kit
```

A kit contains the cases generated from `definitions/`, the runner and EP op conformance library sources with ORT's
public headers, build files, test contracts, build instructions, and notices. [KIT_README.md](KIT_README.md), the
guide for plugin EP developers, becomes its README. The kit contains no definitions or Python tools: its cases are
already generated. Its [compatibility](KIT_README.md#compatibility) section states which ORT runtimes a kit supports.

## Checking the infrastructure

In ORT's build, the runner and EP op conformance library unit tests are built with the runner when unit tests are
enabled, as they are by default. The exporter tests, `EpOpConformanceExportTest.*` in `onnxruntime_provider_test`, are
built only in full desktop builds: not in training, minimal, reduced-operator, exceptions-disabled, WebAssembly, iOS, or
Android builds. These commands use the build from [building with ORT](#building-with-ort):

```shell
python tools/ci_build/build.py --config Release --build_dir build --build --parallel --targets ep_op_conformance_unit_tests ep_op_conformance_runner_unit_tests onnxruntime_provider_test
ctest --test-dir build/Release/ep_op_conformance -C Release --output-on-failure -R '^ep_op_conformance_(runner_)?unit_tests$'
python onnxruntime/test/ep_op_conformance/tools/test_create_cases_from_json.py
python onnxruntime/test/ep_op_conformance/tools/test_package_kit.py
python onnxruntime/test/ep_op_conformance/test/test_runner_integration.py --runner <runner> --runtime <ORT runtime library> --plugin-library <example plugin EP library> -v
```

The runner and the ORT runtime library are described in [building with ORT](#building-with-ort). The example plugin EP
library, `example_plugin_ep.dll`, `libexample_plugin_ep.so`, or `libexample_plugin_ep.dylib`, is in the directory
with ORT's binaries. Run the exporter tests from that directory:

```shell
./onnxruntime_provider_test '--gtest_filter=EpOpConformanceExportTest.*'
```

The exporter tests and the generator tests share a golden definition,
`onnxruntime/test/testdata/ep_op_conformance/exporter_golden.json`, which pins the JSON the exporter writes and the
generator reads; it is a test fixture, not part of the case corpus. It is edited by hand; after changing it, run both
the exporter tests and the generator tests. The runner integration tests run the runner on
generated cases with a real runtime and the `example_plugin_ep` library from the same ORT build; they test the
harness, not a production EP. CTest checks the library and the runner's argument handling, not provider conformance,
so run the integration tests explicitly.

## CI integration

- **Every lane that runs `onnxruntime_provider_test`** runs the cases on its built-in EPs through the
  `onnxruntime_provider_test` conformance host, since builds with unit tests generate them by default. Lanes install
  the packages in `tools/requirements.txt` before configuring, and lanes that build and test in separate jobs carry
  `testdata/ep_op_conformance` to the test job with the rest of the test data.
- **Plugin EP lanes** also build the runner and the shared runtime, run the cases on the plugin with its target
  profile, and keep the report as an artifact. The Windows WebGPU plugin lane does this with
  [its profile](../../../plugin-ep-webgpu/test/ep_op_conformance_profile.json).
- **The infrastructure** is tested by the
  [infrastructure workflow](../../../.github/workflows/windows-ep-op-conformance-infrastructure.yml), with the
  runner, runtime, example plugin, and kit from the Windows x64 release lane. It runs the Python tool tests and the
  runner integration tests, and builds and tests the packaged kit.

## Remaining work

The [migration plan](../../../docs/design/webgpu_ep_extraction/test_ownership_and_conformance/migration_plan.md) tracks the remaining work,
including which lanes are enabled next.
