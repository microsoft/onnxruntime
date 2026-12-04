# ORT Developer Guide

This guide covers authoring shared operator cases, converting existing C++ tests, and maintaining test parity for
built-in execution providers (EPs) in the ORT repository. Plugin EP developers validating their provider should
start with the [EP developer guide](EP_DEVELOPER_GUIDE.md). File formats and execution rules are defined in the
[test contracts](TEST_CONTRACTS.md).

## Repository setup

Run the examples from the ORT repository root, in any shell. Create a Python virtual environment once, or activate an
existing development environment, and install the dependencies used by the tools and Python tests:

```shell
python -m venv .venv
source .venv/bin/activate         # Linux and macOS
# .venv\Scripts\Activate.ps1      # Windows PowerShell
python -m pip install -r onnxruntime/test/ep_op_conformance/tools/requirements.txt
```

The examples use the `Release` configuration; substitute your own throughout. `build.py` builds ORT in
`<build directory>/<configuration>`, so with `--build_dir build` its CMake build tree is `build/Release`. Visual Studio
builds put ORT's binaries, including the test executables, in a further `Release` subdirectory, `build/Release/Release`;
other generators put them in `build/Release`. Other outputs go under `build/ep_op_conformance`. The case generator
(`tools/create_cases_from_json.py`) and the kit packager (`tools/package_kit.py`) fail if their output directory
already exists, so remove earlier output first.

## Authoring operator tests

Keep models, inputs, authored expected outputs, and comparisons provider-neutral. Put EP-specific options and
reasoned exclusions in target profiles so the same case artifacts can be used across providers.

Author definitions as JSON. For example, this defines a scalar multiplication:

```json
{
  "cases": [
    {
      "id": "ai.onnx.Mul.opset14.float32_scalar",
      "operator": "Mul",
      "opset": 14,
      "inputs": [
        {"name": "A", "shape": [], "values": [2]},
        {"name": "B", "shape": [], "values": [3]}
      ],
      "outputs": [{"name": "Y", "shape": [], "values": [6]}],
      "comparison": {"atol": 0, "rtol": 0, "nan_equal": true}
    }
  ]
}
```

Pass definition files or directories to `tools/create_cases_from_json.py --definitions PATH... --output PATH`. A
directory contributes every `*.json` file directly inside it, and case IDs must be unique across all inputs. To
generate the checked-in cases:

```shell
python onnxruntime/test/ep_op_conformance/tools/create_cases_from_json.py --definitions onnxruntime/test/ep_op_conformance/definitions --output build/ep_op_conformance/cases
```

The generator supports a single node with typed `int` and `ints` attributes and one float32 dataset. The optional
`domain` field defaults to the ONNX domain (`ai.onnx`). For an ORT contrib operator, for example, use
`"domain": "com.microsoft"`, `"operator": "Gelu"`, and `"opset": 1`. The opset version applies to the selected domain.
Give each attribute an explicit type, for example `"attributes": {"axis": {"type": "int", "value": 1}}`; omitted
attributes take the schema defaults. `comparison` and each of its fields are optional and default to `atol` 1e-5,
`rtol` 1e-4, and `nan_equal` true.

Mark a constant input with `"initializer": true` to embed it in the model rather than feed it at runtime. Use stable,
provider-neutral IDs of the form `<domain>.<operator>.opset<version>.<variant>`, unique without case-only differences.
Use `ai.onnx` in IDs for the ONNX domain. Expected outputs come from test authors; generation does not establish
their mathematical correctness.

Generation produces one `case-<id>` directory containing `case.json`, `model.onnx`, and TensorProto input/expected
files. JSON definitions are not runner inputs. Treat generated artifacts as immutable and regenerate them when
definitions change. The [authoring contract](TEST_CONTRACTS.md#authoring-json) specifies supported values and fields.

Generate the complete shared case set for each run. Provider-specific skips belong in target profiles, not in the
published case set.

## Building with ORT

Enable the runner in the normal ORT build:

```shell
python tools/ci_build/build.py --config Release --build_dir build --build_shared_lib --update --build --parallel --cmake_extra_defines onnxruntime_BUILD_EP_OP_CONFORMANCE_TEST_RUNNER=ON
```

The runner is `build/Release/ep_op_conformance/runner/Release/ep_op_conformance_test_runner.exe` in Visual Studio
builds and `build/Release/ep_op_conformance/runner/ep_op_conformance_test_runner` otherwise. The ORT runtime library,
`onnxruntime.dll`, `libonnxruntime.so`, or `libonnxruntime.dylib`, is in the directory with ORT's binaries.

The runner target also builds the shared runtime; case generation remains separate. It reuses parent dependency
targets and builds against ORT's public headers, which the build copies flat into `ep_op_conformance/ort_include`, as
in an ORT release package. Parent integration requires a nonminimal shared-library
build with C++ exceptions enabled. Cross-compilation, Android/iOS, and Emscripten integration are not enabled.
For a runner-only build, see [building the runner](BUILDING.md).

## Converting existing C++ tests

The ORT-private exporter transfers an existing `OpTester` test's authored intent into authoring JSON once. It is an
offline developer tool: export locally, review the JSON, and check it in. CI never runs the exporter; it generates
cases only from checked-in definitions.

Enable export for one tester by calling `ConfigEpOpConformanceExport(json_path, id)` before running it. The exporter
writes one authoring JSON document for the stable case `id` to a new file at `json_path`, recording the Google Test
suite and test names as `migrated_from`. It captures the model, inputs, authored expected outputs, and comparison
policy before the provider loop; normal inference and follow-up assertions continue. It never overwrites an existing
file. If the test excludes or restricts execution providers, the exporter reports them on stderr.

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
Format extensions such as other attribute types or dtypes are added only together with a case that needs them.

### Migration procedure

1. Select the concrete C++ test variant and a stable case ID. Confirm it is generic operator coverage rather than
   provider-specific or host-specific behavior.
2. Add the export call locally, run the test on CPU, and confirm the test passes in that run; the exporter writes its
   JSON before the test's checks run, so discard output from a failing run. Remove the export call afterwards.
   Review the JSON: it must reflect authored expected values and comparison policy, not observed EP outputs.
3. Add the JSON to the definitions and run the generated case on the built-in EPs with the adapter, alongside the
   original C++ test. Audit assertions outside the exported
   data, such as custom checks on fetched outputs, guards, error expectations, and provider-dependent behavior. For
   each provider the C++ test excludes, add a reasoned profile exclusion for the case, or drop a stale exclusion.
4. Check in the definition under `definitions/`, using one file per operator, for example
   `definitions/ai.onnx.Mul.json`. Add a
   new file for a new operator; otherwise add the case object to the existing file. CI generates every `*.json`
   file in `definitions/` and runs the cases in each enabled EP lane.
5. Delete the C++ test only when every lane where it runs executes the replacement as a blocking check. Until then,
   keep the C++ test running; the case is not migrated.

For example, with a test temporarily configured to export, in a build configured with case generation (see
[Built-in EP integration](#built-in-ep-integration)):

```shell
python tools/ci_build/build.py --config Release --build_dir build --build --parallel --targets onnxruntime_provider_test
# From the directory with ORT's binaries:
./onnxruntime_provider_test '--gtest_filter=MathOpTest.Mul'
```

After adding the exported case to its definition file, rebuild to regenerate the cases, then run the case:

```shell
python tools/ci_build/build.py --config Release --build_dir build --build --parallel --targets onnxruntime_provider_test
# From the directory with ORT's binaries:
./onnxruntime_provider_test '--gtest_filter=Generated/EpOpConformanceTest.*Mul*'
```

Exported data does not capture arbitrary follow-up C++ assertions. The
[comparison contract](TEST_CONTRACTS.md#execution-and-comparison) also identifies the legacy infinity-comparison
behavior that portable replay does not retain.

A retained C++ case plus a checked-in copy is not a completed migration. Begin migration in earnest only after the
[readiness gate](../../../../docs/design/webgpu_ep_extraction/test_ownership_and_conformance/migration_readiness_plan.md#migration-readiness-gate).
Broader migration and extraction requirements
are described in the [design](../../../../docs/design/webgpu_ep_extraction/test_ownership_and_conformance/ep_operator_conformance_design.md),
[workstream](../../../../docs/design/webgpu_ep_extraction/test_ownership_and_conformance/test_ownership_and_conformance_workstream.md),
and [migration readiness plan](../../../../docs/design/webgpu_ep_extraction/test_ownership_and_conformance/migration_readiness_plan.md).

## Built-in EP integration

Built-in EPs are tested inside ORT's own test build, not through the standalone runner. A GoogleTest adapter in
`onnxruntime_provider_test` ([ep_op_conformance_test.cc](../../providers/ep_op_conformance_test.cc)) runs the
generated cases with the same provider factories `OpTester` uses, in every lane and build variant that runs that test
binary; see the
[migration readiness plan](../../../../docs/design/webgpu_ep_extraction/test_ownership_and_conformance/migration_readiness_plan.md#conformance-hosts).

Case generation is opt-in. Configure with `onnxruntime_GENERATE_EP_OP_CONFORMANCE_TEST_CASES=ON` (for example,
`--cmake_extra_defines onnxruntime_GENERATE_EP_OP_CONFORMANCE_TEST_CASES=ON`) and a Python with the packages in
`tools/requirements.txt`; configuration fails if they are missing. The build then generates the cases from `definitions/` into
`testdata/ep_op_conformance/cases` next to the test binary whenever a definition or the generator changes, so the
existing test-data delivery reaches Android, iOS, and Wasm.

```shell
./onnxruntime_provider_test '--gtest_filter=Generated/EpOpConformanceTest.*'
```

There is one test per built-in EP in the build and case, named `<EP label>_<case ID>` with non-alphanumeric
characters replaced by `_`. The EP label is the EP name, or `CUDANHWCExecutionProvider` and
`CoreMLExecutionProvider_MLProgram` for those `OpTester` variants. In TensorRT builds, as with `OpTester`, only the
TensorRT EP runs. A build without generated cases reports a single skipped test; a build that generated them fails
if they are missing at run time. An EP whose factory returns no provider in the current environment is skipped.

Exclusions for built-in EPs live in
[built-in profiles](TEST_CONTRACTS.md#built-in-profiles) under `onnxruntime/test/testdata/ep_op_conformance/profiles`.

The standalone runner tests plugin EPs only, with [plugin profiles](EP_DEVELOPER_GUIDE.md#configure-your-plugin). A
skipped case requires an explicit reason, and plugin EPs cannot fall back to CPU.

The runner and the adapter share the EP op conformance library under `library/`, in namespace `ort_ep_op_conformance`.
Its public headers are in `library/include/ort_ep_op_conformance/`; everything else is internal:

| Header | Purpose |
| --- | --- |
| `status.h` | `Status` and `Result<T>`: errors returned as values |
| `case.h` | The case model and `LoadCases` |
| `profile.h` | `Profile` and `LoadProfile` |
| `ep_case_runner.h` | `EpCaseRunner`, `CaseSession`, and `SessionSettings`: running cases on one EP |
| `report.h` | Case results, run reports, and their JSON form |

A host derives from `EpCaseRunner` and implements its private `CreateSession(test_case, settings)`, which creates a
session for the case on the host's EP, applying the settings it is given. The runner owns everything else: skips,
session settings, assignment checks, execution, and comparison. Each host decides which profiles and EPs it accepts.

The conformance directory's `CMakeLists.txt` is one CMake project containing the library (`library/`) and the runner
(`runner/`). Built on its own, it fetches its dependencies. ORT's build adds it once, whenever it builds
`onnxruntime_provider_test` or the runner: ORT supplies the dependency targets and C++ standard, and applies its own
compile settings to `ep_op_conformance_library`, which `onnxruntime_provider_test` links. The library does not throw
exceptions, so it also works in ORT builds with exceptions disabled, where it is compiled with those builds' settings.
The standalone runner itself requires exceptions; it can still test a runtime built without them, since it calls ORT
only through the C API.

## Packaging an EP op conformance kit

Package a kit from an ORT build with the runner enabled, which provides the ORT public headers the kit's runner builds
against:

```shell
python onnxruntime/test/ep_op_conformance/tools/package_kit.py --output build/ep_op_conformance/kit --ort-include build/Release/ep_op_conformance/ort_include
```

A kit contains the cases generated from `definitions/`, the runner and EP op conformance library sources with ORT's
public headers, build files, the EP developer guide, test contracts, and build instructions, and notices.
[KIT_README.md](../KIT_README.md) becomes its README. Definitions, Python tools and tests, and CI scripts are not
included. A kit supports its own ORT version and later versions. Packaging needs the Python packages in
`tools/requirements.txt`. Release publication is not implemented.

## Checking the infrastructure

Runner and EP op conformance library unit tests are registered with CTest when `EP_OP_CONFORMANCE_BUILD_TESTS=ON` (the
default):

```shell
python tools/ci_build/build.py --config Release --build_dir build --build --parallel --targets ep_op_conformance_unit_tests ep_op_conformance_runner_unit_tests onnxruntime_ep_op_conformance_export_test
ctest --test-dir build/Release/ep_op_conformance -C Release --output-on-failure -R '^ep_op_conformance_(runner_)?unit_tests$'
ctest --test-dir build/Release -C Release --output-on-failure -R '^onnxruntime_ep_op_conformance_export_test$'
python onnxruntime/test/ep_op_conformance/tools/test_create_cases_from_json.py
python onnxruntime/test/ep_op_conformance/tools/test_package_kit.py
python onnxruntime/test/ep_op_conformance/test/test_runner_integration.py --runner <runner> --runtime <ORT runtime library> --plugin-library <example plugin EP library> -v
```

The runner and the ORT runtime library are described in [building with ORT](#building-with-ort). The example plugin EP
library, `example_plugin_ep.dll`, `libexample_plugin_ep.so`, or `libexample_plugin_ep.dylib`, is in the directory
with ORT's binaries.

The Python tests need the packages in `tools/requirements.txt`. CI installs ORT's Windows CI requirements
(`tools/ci_build/github/windows/python/requirements.txt`), which include them.

The exporter tests and the generator tests share a golden definition,
`onnxruntime/test/testdata/ep_op_conformance/exporter_golden.json`, which pins the JSON the exporter writes and the
generator reads; it is a test fixture, not part of the case corpus. The runner integration tests run the runner
executable on generated cases with a real runtime and require `--plugin-library PATH`, the `example_plugin_ep` built in
the matching ORT build.
That sample library must use its matching runtime. It tests the harness, not a production EP. CTest checks the
library and the runner's argument handling, not provider conformance; run the integration tests explicitly.

## CI integration

[Windows source CI](../../../../.github/workflows/windows_x64_release_build_x64_release.yml) generates the cases,
which its `onnxruntime_provider_test` run executes on CPU through the adapter. It also builds the runner,
packages a kit from the build, and hands the runner, runtime, example plugin, and kit to the
[infrastructure workflow](../../../../.github/workflows/windows-ep-op-conformance-infrastructure.yml). That workflow runs
the generator and kit packaging tests and the runner integration tests against the main build's runtime and example
plugin, then builds the kit outside the checkout, runs its unit tests, and reruns the integration tests with the kit's
runner. It does not run the C++ exporter; exporter unit tests run with the main build's tests.
Negative scenarios belong in infrastructure fixtures, not the shared case corpus. Keep diagnostics as CI artifacts.

Plugin EP lanes run the cases through the runner. The
[Windows WebGPU plugin lane](../../../../.github/workflows/windows_webgpu.yml) builds the shared runtime, the runner,
and the cases with the plugin, then runs the runner on the GPU test machine with
[its profile](../../../../plugin-ep-webgpu/test/ep_op_conformance_profile.json) and keeps the report as an artifact.

## Remaining work

Remaining work includes broader dtypes/model forms, attributes, expected-error cases, custom validators, broader EP CI
adoption, and release publication. The existing generic C++ test corpus has not been migrated into this suite.
Browser/Wasm hosting and EP-specific test migration are separate workstreams.
