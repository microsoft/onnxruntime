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

The generator supports a single node without attributes and one float32 dataset. The optional `domain` field
defaults to the ONNX domain (`ai.onnx`). For an ORT contrib operator, for example, use `"domain": "com.microsoft"`,
`"operator": "Gelu"`, and `"opset": 1`. The opset version applies to the selected domain.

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
$Runner = Join-Path $OrtBuild 'ep_op_conformance/Release/ep_op_conformance_test_runner.exe'
$Runtime = Join-Path $OrtBuild 'Release/onnxruntime.dll'
```

The runner target also builds the shared runtime; case generation remains separate. It reuses parent dependency
targets but builds against the bundled API 24 headers. Parent integration requires a nonminimal shared-library
build with C++ exceptions enabled. Cross-compilation, Android/iOS, and Emscripten integration are not enabled.
For a runner-only build, see the [source-kit guide](SOURCE_KIT.md#build).

## Converting existing C++ tests

The ORT-private exporter is enabled per tester by `ConfigEpOpConformanceExport(directory, id)`. Add this call to a
supported `OpTester` before running it. The exporter captures the model, inputs, authored expectations, and comparison
policies before the provider loop; normal inference and follow-up assertions continue. An environment variable alone
does not enable export for arbitrary tests.

The supplied positive Mul fixture honors `ORT_EP_OP_CONFORMANCE_EXPORT_DIR`. From an ORT build with unit tests enabled:

```powershell
cmake --build "$OrtBuild" --config Release --target onnxruntime_ep_op_conformance_export_test
$CppCases = Join-Path $RunRoot 'cpp-cases'
$env:ORT_EP_OP_CONFORMANCE_EXPORT_DIR = $CppCases
try {
  & "$OrtBuild/Release/onnxruntime_ep_op_conformance_export_test.exe" '--gtest_filter=EpOpConformanceExportTest.*'
} finally {
  Remove-Item Env:ORT_EP_OP_CONFORMANCE_EXPORT_DIR -ErrorAction SilentlyContinue
}
& $Runner --runtime "$Runtime" --profile "$Conformance/examples/cpu.json" `
  --cases "$CppCases" --report "$Reports/exported-cpu.json"
```

Export rejects unsupported assertions/settings, multiple run calls, and model/value forms rather than dropping
semantics. Custom verifiers, expected failures, and disabled/sorted verification are not exportable. Exported bytes
do not capture arbitrary follow-up C++ assertions. The [comparison contract](TEST_CONTRACTS.md#execution-and-comparison)
also identifies the legacy infinity-comparison behavior that portable replay does not retain.

The current exporter writes replay artifacts, not authoring JSON. Direct JSON export from `OpTester` is proposed
migration tooling, not implemented yet. Before retiring a test:

1. Export and replay it while keeping the original test running.
2. Preserve each authored variant, expected result, comparison policy, and any additional assertions in an equivalent
   supported form. The current exporter does not write authoring JSON, and no artifact-to-JSON converter is planned;
   the proposed migration tooling will export JSON directly from `OpTester`.
3. Establish equivalent blocking execution in every applicable EP CI lane before removing the original coverage.

A retained C++ case plus an exported copy is not a completed migration. Begin migration in earnest only after the
[readiness gate](../../../../docs/design/webgpu_ep_extraction/test_ownership_and_conformance/migration_readiness_plan.md#migration-readiness-gate).
Broader migration and extraction requirements
are described in the [design](../../../../docs/design/webgpu_ep_extraction/test_ownership_and_conformance/ep_operator_conformance_design.md),
[workstream](../../../../docs/design/webgpu_ep_extraction/test_ownership_and_conformance/test_ownership_and_conformance_workstream.md),
and [migration readiness plan](../../../../docs/design/webgpu_ep_extraction/test_ownership_and_conformance/migration_readiness_plan.md).

## Built-in EP integration

Built-in EP execution primarily supports test parity inside the ORT repository. The built-in adapters are limited
to the public append APIs supported by the loaded runtime; they are not the primary integration path for external
EP developers. Use [plugin profiles](EP_DEVELOPER_GUIDE.md#configure-your-plugin) for plugin EP validation.

CPU needs only this profile:

```json
{"schema_version": 1, "kind": "builtin", "ep_name": "CPUExecutionProvider"}
```

Run the generated cases with the source-built runtime:

```powershell
& $Runner --runtime "$Runtime" --profile "$Conformance/examples/cpu.json" `
  --cases "$Cases" --report "$Reports/main-build-cpu.json"
```

For other built-ins, use the canonical provider name and optional string-valued `options`. CUDA uses
`CUDAExecutionProvider` and the public CUDA V2 append API; other providers require an applicable adapter or generic
public append support. The runtime must include the provider and have usable device/driver dependencies.
The [profile contract](TEST_CONTRACTS.md#target-profiles) describes the available adapters and their options.

Use the same artifacts across providers. A skipped case requires an explicit reason, and non-CPU targets cannot
fall back to CPU. A passing CPU run alone does not establish parity for another provider or replace its CI coverage.

## Packaging cases and sources

Case packaging preserves generated or exported model/tensor bytes. It checks structure, path safety, dependency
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

Source kits contain only runner sources, bundled public headers, build files, build instructions, and notices. Cases,
profiles, Python tools and requirements, repository tests, and CI scripts are not bundled. Case archives are separate
deliverables identified by the same source commit; the source commit is recorded without per-file content hashes.
Runtime/plugin fixtures and negative-scenario preparation remain CI-only under `tools/ci/`; release publication and
version policy are not implemented.

## Checking the infrastructure

Runner unit tests are registered with CTest when `EP_OP_CONFORMANCE_BUILD_TESTS=ON` (the default):

```powershell
cmake --build "$OrtBuild" --config Release --target ep_op_conformance_unit_tests
ctest --test-dir "$OrtBuild/ep_op_conformance" -C Release --output-on-failure -R '^ep_op_conformance_unit_tests$'
python -m unittest discover -s "$Conformance/tools" -p 'test_infrastructure.py'
python -m unittest discover -s "$Conformance/tools" -p 'test_package_cases.py'
python "$Conformance/tools/test_runner.py" --runner "$Runner" --runtime "$Runtime" -v
```

The replay suite optionally accepts `--plugin-library PATH` and `--exported-cases PATH`; omitted inputs cause the
corresponding tests to be skipped. Build `example_plugin_ep` in the matching ORT build for the plugin fixture.
That sample library must use its matching runtime. It tests the harness, not a production EP. CTest checks the
comparator, not provider conformance; invoke the runner/replay suite explicitly.

## CI integration

[Windows source CI](../../../../.github/workflows/windows_x64_release_build_x64_release.yml) generates cases and hands
off runner/runtime artifacts. The reusable [provider workflow](../../../../.github/workflows/windows-ep-op-conformance.yml)
executes a prepared bundle without a checkout or Python. Callers supply an immutable `bundle-id`, the actual
`ep-name` matching the profile, and `runs-on` labels for a compatible Windows host with the required devices/drivers.

The separate [infrastructure workflow](../../../../.github/workflows/windows-ep-op-conformance-infrastructure.yml)
tests export/replay and packaging, builds the standalone source kit, and checks native staged execution.
Preparation uses scripts and requirements from a repository checkout while building a source kit outside that
checkout. Native execution requires neither the checkout nor the kit.
Infrastructure CI uses the main-build runtime/plugin and generated cases directly. Negative scenarios belong in
infrastructure fixtures, not the shared case corpus. Keep native reports and diagnostics as CI artifacts.
Provider execution and infrastructure validation have separate check results.

## Remaining work

Remaining work includes broader dtypes/model forms, expected-error cases, custom validators, direct JSON export from
`OpTester`, broader EP CI adoption, and release publication. The existing generic C++ test corpus has not been
migrated into this suite. Browser/Wasm hosting and EP-specific test migration are separate workstreams.
