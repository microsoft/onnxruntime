# ORT Developer Guide

This guide covers authoring shared operator cases, converting existing C++ tests, and maintaining test parity for
built-in execution providers (EPs) in the ORT repository. Plugin EP developers validating their provider should
start with the [EP developer guide](EP_DEVELOPER_GUIDE.md). File formats and execution rules are defined in the
[test contracts](TEST_CONTRACTS.md).

## Repository setup

Run the examples from the ORT repository root. Create a Python environment once, or activate an existing development
environment. Install the dependencies used by the tools and Python tests:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

$Repo = (Get-Location).Path
$Conformance = Join-Path $Repo 'onnxruntime/test/ep_op_conformance'
python -m pip install -r "$Conformance/tools/requirements.txt"
$RunRoot = Join-Path $Repo ('build/ep_op_conformance/run-' + (Get-Date -Format 'yyyyMMdd-HHmmssfff'))
$Cases = Join-Path $RunRoot 'cases'
$Reports = Join-Path $RunRoot 'reports'
New-Item -ItemType Directory -Force "$Reports" | Out-Null
```

The commands below use Windows x64 paths and the normal ORT build environment. Adapt paths and shared-library names
for other native platforms. Generation and packaging destinations must be fresh.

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

```powershell
python "$Conformance/tools/create_cases_from_json.py" `
  --definitions "$Conformance/cases" --output "$Cases"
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

```powershell
python tools/ci_build/build.py --config Release --build_dir build/Windows --build_shared_lib --update --build --parallel `
  --cmake_extra_defines onnxruntime_BUILD_EP_OP_CONFORMANCE_TEST_RUNNER=ON
$OrtBuild = Join-Path $Repo 'build/Windows/Release'
$Runner = Join-Path $OrtBuild 'ep_op_conformance/runner/Release/ep_op_conformance_test_runner.exe'
$Runtime = Join-Path $OrtBuild 'Release/onnxruntime.dll'
```

The runner target also builds the shared runtime; case generation remains separate. It reuses parent dependency
targets but builds against the bundled API 24 headers. Parent integration requires a nonminimal shared-library
build with C++ exceptions enabled. Cross-compilation, Android/iOS, and Emscripten integration are not enabled.
For a runner-only build, see the [source-kit guide](SOURCE_KIT.md#build).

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
3. Generate cases from the JSON and run them alongside the original C++ test. Audit assertions outside the exported
   data, such as custom checks on fetched outputs, guards, error expectations, and provider-dependent behavior. For
   each provider the C++ test excludes, add a reasoned profile exclusion for the case, or drop a stale exclusion.
4. Check in the definition under `cases/`, using one file per operator, for example `cases/ai.onnx.Mul.json`. Add a
   new file for a new operator; otherwise add the case object to the existing file. CI generates every `*.json`
   file in `cases/` and runs the cases in each enabled EP lane.
5. Delete the C++ test only when every lane where it runs executes the replacement as a blocking check. Until then,
   keep the C++ test running; the case is not migrated.

For example, with a test temporarily configured to export to `$Exported`:

```powershell
cmake --build "$OrtBuild" --config Release --target onnxruntime_provider_test
Push-Location "$OrtBuild/Release"
try { & ./onnxruntime_provider_test.exe '--gtest_filter=MathOpTest.Mul' } finally { Pop-Location }
python "$Conformance/tools/create_cases_from_json.py" --definitions "$Exported" --output "$RunRoot/exported-cases"
& $Runner --runtime "$Runtime" --profile "$Conformance/examples/cpu.json" `
  --cases "$RunRoot/exported-cases" --report "$Reports/exported-cpu.json"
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
`tools/requirements.txt`; configuration fails if they are missing. The build then regenerates `cases/` into
`testdata/ep_op_conformance/cases` next to the test binary whenever a definition or the generator changes, so the
existing test-data delivery reaches Android, iOS, and Wasm.

```powershell
& ./onnxruntime_provider_test.exe '--gtest_filter=Generated/EpOpConformanceTest.*'
```

There is one test per built-in EP in the build and case, named `<EP label>_<case ID>` with non-alphanumeric
characters replaced by `_`. The EP label is the EP name, or `CUDANHWCExecutionProvider` and
`CoreMLExecutionProvider_MLProgram` for those `OpTester` variants. In TensorRT builds, as with `OpTester`, only the
TensorRT EP runs. A build without generated cases reports a single skipped test; a build that generated them fails
if they are missing at run time. An EP whose factory returns no provider in the current environment is skipped.

Exclusions for built-in EPs live in
[built-in profiles](TEST_CONTRACTS.md#built-in-profiles) under `onnxruntime/test/testdata/ep_op_conformance/profiles`.

The standalone runner supports plugin EPs and, as a baseline, the built-in CPU EP, which needs only this profile:

```json
{"schema_version": 1, "kind": "builtin", "ep_name": "CPUExecutionProvider"}
```

Run the generated cases with the source-built runtime:

```powershell
& $Runner --runtime "$Runtime" --profile "$Conformance/examples/cpu.json" `
  --cases "$Cases" --report "$Reports/main-build-cpu.json"
```

Use [plugin profiles](EP_DEVELOPER_GUIDE.md#configure-your-plugin) for plugin EP validation. A skipped case requires
an explicit reason, and non-CPU targets cannot fall back to CPU.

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

## Packaging cases and sources

Case packaging preserves generated model/tensor bytes. It checks structure, path safety, dependency
closure, identities, and model/tensor formats, not mathematical correctness or runtime/provider compatibility:

```powershell
$Revision = git rev-parse HEAD
python "$Conformance/tools/package_cases.py" create --cases "$Cases" --output "$RunRoot/cases.zip" `
  --version preview-1 --revision "$Revision" --license "$Repo/LICENSE" --notices "$Repo/ThirdPartyNotices.txt"
python "$Conformance/tools/package_cases.py" verify --archive "$RunRoot/cases.zip" --revision "$Revision"
python "$Conformance/tools/package_source_kit.py" --output "$RunRoot/source-kit" --revision "$Revision"
```

Extracted case archives contain `cases/`, notices, and a manifest identifying the source commit and file paths.
Supply applicable notices for the inputs; `--provenance` optionally retains a producer JSON object. Model IR and per-domain opset requirements are
recorded, not validated against the installed package's schema ceiling.

Source kits contain only runner and EP op conformance library sources, bundled public headers, build files, build
instructions, and notices. Cases,
profiles, Python tools and requirements, repository tests, and CI scripts are not bundled. Case archives are separate
deliverables identified by the same source commit; the source commit is recorded without per-file content hashes.
Runtime/plugin fixtures and negative-scenario preparation remain CI-only under `tools/ci/`; release publication and
version policy are not implemented.

## Checking the infrastructure

Runner and EP op conformance library unit tests are registered with CTest when `EP_OP_CONFORMANCE_BUILD_TESTS=ON` (the
default):

```powershell
cmake --build "$OrtBuild" --config Release --target ep_op_conformance_unit_tests onnxruntime_ep_op_conformance_export_test
ctest --test-dir "$OrtBuild/ep_op_conformance" -C Release --output-on-failure -R '^ep_op_conformance_unit_tests$'
ctest --test-dir "$OrtBuild" -C Release --output-on-failure -R '^onnxruntime_ep_op_conformance_export_test$'
python -m unittest discover -s "$Conformance/tools" -p 'test_infrastructure.py'
python -m unittest discover -s "$Conformance/tools" -p 'test_package_cases.py'
python "$Conformance/tools/test_runner.py" --runner "$Runner" --runtime "$Runtime" -v
```

The exporter tests and the generator tests share a golden definition,
`onnxruntime/test/testdata/ep_op_conformance/exporter_golden.json`, which pins the JSON the exporter writes and the
generator reads; it is a test fixture, not part of the case corpus. The replay suite optionally accepts
`--plugin-library PATH`; when omitted, the plugin tests are skipped. Build `example_plugin_ep` in the matching ORT
build for the plugin fixture.
That sample library must use its matching runtime. It tests the harness, not a production EP. CTest checks the
library, not provider conformance; invoke the runner/replay suite explicitly.

## CI integration

[Windows source CI](../../../../.github/workflows/windows_x64_release_build_x64_release.yml) generates cases from
every definition file in `cases/` and hands off runner/runtime artifacts. The reusable [provider workflow](../../../../.github/workflows/windows-ep-op-conformance.yml)
executes a prepared bundle without a checkout or Python. Callers supply an immutable `bundle-id`, the actual
`ep-name` matching the profile, and `runs-on` labels for a compatible Windows host with the required devices/drivers.

The separate [infrastructure workflow](../../../../.github/workflows/windows-ep-op-conformance-infrastructure.yml)
tests generation, replay, and packaging, builds the standalone source kit, and checks native staged execution. It
does not run the C++ exporter; exporter unit tests run with the main build's tests.
Preparation uses scripts and requirements from a repository checkout while building a source kit outside that
checkout. Native execution requires neither the checkout nor the kit.
Infrastructure CI uses the main-build runtime/plugin and generated cases directly. Negative scenarios belong in
infrastructure fixtures, not the shared case corpus. Keep native reports and diagnostics as CI artifacts.
Provider execution and infrastructure validation have separate check results.

## Remaining work

Remaining work includes broader dtypes/model forms, attributes, expected-error cases, custom validators, broader EP CI
adoption, and release publication. The existing generic C++ test corpus has not been migrated into this suite.
Browser/Wasm hosting and EP-specific test migration are separate workstreams.
