# EP Developer Guide

EP operator conformance tests let plugin execution provider (EP) developers check provider assignment and operator
outputs using portable test cases. A standalone native runner loads an ONNX Runtime (ORT) library, registers your
plugin EP, executes the selected cases, and reports results as JSON.

Use the same models, inputs, authored expected outputs, and comparison policies across providers. Your target profile
selects the plugin, its device and options, and any reasoned case exclusions.

- [Quick start](#quick-start): build the runner and validate your plugin with prepared cases.
- [Case selection](#case-selection-and-exclusions): select cases and declare exclusions.
- [Results](#results-and-automation): interpret reports and use the runner in CI.
- [Test contracts](TEST_CONTRACTS.md): formats, execution rules, comparisons, and reports.
- [Source kit](SOURCE_KIT.md): standalone build requirements and dependency options.

## How it works

```text
case artifacts + plugin target profile
                  |
                  v
native runner + ORT runtime + your plugin
                  |
                  v
assignment and output checks -> JSON report
```

Each test case packages an ONNX model with one or more datasets of inputs and authored expected outputs.
The model describes the computation, including constant inputs (initializers); each dataset supplies the remaining
inputs and the expected results. Comparison policies define the permitted numerical differences for each output.

A case passes when its required nodes are assigned to the selected EP and every dataset produces outputs that
meet the comparison policies. Each dataset represents one execution of the model. Graph optimizations are disabled
to keep the test focused on the supplied graph, and your plugin cannot pass by falling back to CPU. Assignment
checks establish ORT provider dispatch, not the plugin's internal hardware execution.

Cases are generated from checked-in JSON definitions in a development environment and can then be tested on a
separate machine. Execution
requires the native runner, the ORT runtime and provider libraries, the case artifacts, and a target profile selecting
the EP and its options. Python and an ORT source checkout are not required to run prepared cases.

## Quick start

You need a native runner, prepared case artifacts, and an ORT runtime compatible with your plugin. Match the host
architecture and make the plugin's runtime, driver, and library dependencies available.

The examples below use Windows x64. Start in the source kit root, or in `onnxruntime/test/ep_op_conformance` in an ORT checkout.
Choose a work directory outside the sources and replace the example runtime, plugin, and case paths with yours.

```powershell
$Conformance = (Get-Location).Path
$Work = 'C:/ep-conformance-work'
```

### Build or obtain the runner

If you already have a compatible runner executable, use it as `$Runner` and skip the build. Otherwise, with Visual
Studio 2022 C++ tools, CMake 3.28+, and Python 3.10+ available:

```powershell
$Build = Join-Path $Work 'native'
cmake -S "$Conformance" -B "$Build" -G 'Visual Studio 17 2022' -A x64 `
  -DEP_OP_CONFORMANCE_BUILD_TESTS=OFF
cmake --build "$Build" --config Release --target ep_op_conformance_test_runner --parallel 4
$Runner = Join-Path $Build 'runner/Release/ep_op_conformance_test_runner.exe'
```

Build dependencies, runtime API compatibility, and options for other native platforms are covered in the
[source-kit guide](SOURCE_KIT.md#build).
Python is not needed to execute prepared cases.

### Obtain case artifacts

Use the complete set of generated cases for the selected commit, prepared by your test producer. Cases are
distributed separately from the runner source kit; your provider profile specifies any skips. In an ORT checkout with
Python, you can also generate them from the checked-in definitions:

```powershell
$Cases = Join-Path $Work 'cases'
python "$Conformance/tools/create_cases_from_json.py" --definitions "$Conformance/definitions" --output "$Cases"
```

Set `$Cases` to a directory containing case directories, or to a single case directory. Keep the model, tensor, and
manifest files together; do not pass an authoring JSON file to the runner.

### Configure your plugin

A target profile such as `C:/ep/profile.json` identifies your library and the EP it exposes:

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

`library` is relative to the profile file unless absolute. In this example, the library is `C:/ep/myprovider.dll`.
`registration_name` identifies the library registration; `ep_name` must match the name reported by the devices that
your library exposes. `device_index` selects within the newly registered matching devices, defaulting to zero.
`options` contains provider-specific string keys and values. Missing libraries, providers, or devices fail the run
rather than substituting CPU. See the [profile contract](TEST_CONTRACTS.md#target-profiles) for all fields.

### Run the cases

```powershell
$Runtime = 'C:/ort/onnxruntime.dll'
$Profile = 'C:/ep/profile.json'
$Reports = Join-Path $Work 'reports'
New-Item -ItemType Directory -Force "$Reports" | Out-Null
& $Runner --runtime "$Runtime" --profile "$Profile" --cases "$Cases" --report "$Reports/plugin.json"
if ($LASTEXITCODE -ne 0) { throw 'Conformance run failed; inspect stderr and any report produced' }
```

Run the runner with `--help` for a description of its options and exit codes.

The runtime is supplied separately; building the standalone runner does not build or download it. Use a runtime
compatible with your plugin and the cases' operator schemas and model versions.

## Case selection and exclusions

`--cases` selects either one directory containing `case.json` or the immediate case-directory children of a
directory. Selection is not recursive. Choose the case set for your validation run without changing its expected
outputs or comparison policies. For shared-suite validation, run the complete case set and declare provider exclusions
in the profile rather than removing case directories.

The profile can include `skips`, a map from exact case IDs to nonempty reasons. A skip that names no selected case,
for example after a case is renamed or when you run a subset, has no effect and is listed in the report's
`unmatched_skips`, so you can clean it up; skipped artifacts are still validated, and an all-skipped run cannot pass.
Exclusions do not modify comparisons or
allow fallback. Keep exclusions explicit and review them as your provider's coverage changes.

## Results and automation

The runner writes a JSON report to the `--report` file, or to stdout if `--report` is omitted; diagnostics and a
one-line summary go to stderr. The report records the runtime version, target profile, and per-case results. Failed
cases identify whether the problem occurred during session creation, assignment checking, or execution/output
comparison; an assignment failure names every node that was not on your EP.

| Exit code | Meaning |
| --- | --- |
| `0` | At least one case passed and none failed |
| `1` | A case failed, or all selected cases were skipped |
| `2` | CLI, setup, artifact validation, or report-writing error |

Exit `2` prints a plain-text diagnostic to stderr, and a valid report is not guaranteed. In CI, check the exit code and retain
the report with the tested plugin build identity, case version, and profile. The same native invocation can be used
on a test host without Python or an ORT checkout. See the [result contract](TEST_CONTRACTS.md#cli-and-results).

## Supported cases

Cases currently use dense float32 tensors and successful models in domains supported by the loaded runtime.
The runtime must provide the required operator schemas and your EP must support execution. Profiles do not currently
configure custom-op library registration. See [supported models and tensors](TEST_CONTRACTS.md#models-and-tensors)
for the exact format limits.
