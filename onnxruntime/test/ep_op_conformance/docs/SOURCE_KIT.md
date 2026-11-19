# EP Operator Conformance Source Kit

Use this source kit to build a standalone native runner and validate your plugin EP against portable operator cases.
It includes public ORT headers, tools, examples, and case definitions. Supply prepared case artifacts, an ORT runtime
compatible with your plugin, and your plugin libraries separately. The [test contracts](TEST_CONTRACTS.md) define
case artifacts, target profiles, comparisons, and reports.

## Build

On Windows x64 with Visual Studio 2022, CMake 3.28+, and Python 3.10+:

```powershell
$Build = 'C:/ep-conformance-work/native'
cmake -S runner -B "$Build" -G 'Visual Studio 17 2022' -A x64 -DEP_OP_CONFORMANCE_BUILD_TESTS=OFF
cmake --build "$Build" --config Release --target ep_op_conformance_test_runner --parallel 4
$Runner = Join-Path $Build 'Release/ep_op_conformance_test_runner.exe'
```

Run these commands from the kit root and keep build outputs outside it. The example builds only the runner and its
dependencies. To include comparator self-tests, configure with `-DEP_OP_CONFORMANCE_BUILD_TESTS=ON`, build all targets,
and run `ctest --test-dir "$Build" -C Release --output-on-failure`. These tests check the harness, not your provider.
For other native platforms, adapt the generator and executable/shared-library names. `Release` is an example build
configuration, not a requirement; single-configuration generators select it with `-DCMAKE_BUILD_TYPE=Release`.

The kit bundles ORT 1.24.4 public headers (API 24) under `runner/ort_1_24_4`, with upstream provenance recorded there.
Both standalone and parent builds use this fixed baseline. No separate ORT SDK input is needed.
CMake downloads hash-pinned public ONNX, protobuf, and JSON dependencies. No ORT checkout, source build, private
headers, or private libraries are needed.
Python may be used by dependency generation during the build. The license, third-party notices, and version file
accompany these sources. Build dependencies and archive hashes are declared in `runner/CMakeLists.txt`.

Alternatively, provide all five explicit dependency paths: `EP_OP_CONFORMANCE_JSON_INCLUDE_DIR`,
`EP_OP_CONFORMANCE_ONNX_PROTO_INCLUDE_DIR`, `EP_OP_CONFORMANCE_PROTOBUF_INCLUDE_DIR`,
`EP_OP_CONFORMANCE_ONNX_PROTO_LIBRARY`, and `EP_OP_CONFORMANCE_PROTOBUF_LIBRARY`.
The include directories provide JSON, generated ONNX protobuf, and matching protobuf headers; the libraries must
be compatible static ONNX protobuf and protobuf libraries. Set all five paths to use existing dependencies, or
leave all five unset to fetch them; partial inputs are rejected. There is no separate fetch toggle.
The same bundled ORT headers are used in either mode.

## Prepare cases and a plugin profile

Obtain a prepared case archive from your test producer and extract it into a fresh directory. The kit's authoring
JSON definitions are not runnable artifacts:

```powershell
$CaseRoot = 'C:/ep-conformance-work/suite'
Expand-Archive -LiteralPath 'C:/tests/cases.zip' -DestinationPath "$CaseRoot"
$Cases = Join-Path $CaseRoot 'cases'
```

If you already have runnable cases, point `$Cases` at their parent directory instead. Keep all model, tensor, and
manifest files together. Case archives preserve those files and record their hashes and model requirements.

A profile such as `C:/ep/profile.json` selects your plugin:

```json
{
  "schema_version": 1,
  "kind": "plugin",
  "ep_name": "YourExecutionProvider",
  "library": "./myprovider.dll",
  "registration_name": "ep_op_conformance_plugin",
  "device_index": 0,
  "options": {}
}
```

Replace the example library and provider identity with yours. Library paths are relative to the profile file unless
absolute; `ep_name` must match devices exposed by the registered library. `device_index` selects within the newly
registered matching devices. `options` contains provider-specific string keys and values. Optional `skips` maps
selected case IDs to nonempty reasons; exclusions cannot turn an all-skipped run into a pass.

## Execute

```powershell
$Reports = 'C:/ep-conformance-work/reports'
New-Item -ItemType Directory -Force "$Reports" | Out-Null
& $Runner --runtime 'C:/ort/onnxruntime.dll' --profile 'C:/ep/profile.json' `
  --cases "$Cases" --report "$Reports/plugin.json"
if ($LASTEXITCODE -ne 0) { throw 'Conformance run failed; inspect stdout and any report produced' }
```

Native execution needs no Python or source kit. Runtime/provider dependencies must be loadable, including the MSVC
x64 redistributable on Windows and your provider's device/driver dependencies. The runtime must support API 24,
your plugin, and the cases' model/operator requirements. Your plugin cannot pass by falling back to CPU.

Completed runs write JSON to the report and stdout. Exit `0` requires at least one passing case and no failures;
`1` indicates case failure or an all-skipped run. Exit `2` prints a setup/input/report error without guaranteeing
a valid report. See the [execution and result contracts](TEST_CONTRACTS.md#cli-and-results).

The source manifest identifies the revision and every packaged file hash, including the bundled headers and contract
reference. Keep the report with the tested plugin build identity, case version, and profile when using the runner
in CI. A passing run establishes conformance for the selected cases, not complete operator coverage or device
certification. Supported model/tensor forms and profile rules are defined in the test contracts.
