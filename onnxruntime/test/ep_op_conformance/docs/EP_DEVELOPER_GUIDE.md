# EP Developer Guide

EP operator conformance tests let plugin execution provider (EP) developers check provider assignment and operator
outputs using portable test cases. A standalone native runner loads an ONNX Runtime (ORT) library, registers your
plugin EP, executes the selected cases, and reports results as JSON.

Use the same models, inputs, authored expected outputs, and comparison policies across providers. Your target profile
selects the plugin, its device and options, and any reasoned case exclusions.

- [Quick start](#quick-start): build the runner and validate your plugin with the kit's cases.
- [Case selection](#case-selection-and-exclusions): select cases and declare exclusions.
- [Results](#results-and-automation): interpret reports and use the runner in CI.
- [Test contracts](TEST_CONTRACTS.md): formats, execution rules, comparisons, and reports.
- [Building the runner](BUILDING.md): build requirements, ORT headers, and dependency options.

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

The cases are generated from JSON definitions in the ORT repository and distributed, with the runner's sources, in an
EP op conformance kit for each ORT version. A kit supports its own ORT version and later versions. Running the cases
requires the native runner, the ORT runtime and provider libraries, the cases, and a target profile selecting the EP and
its options. Python and an ORT source checkout are not required.

## Quick start

You need an EP op conformance kit and a full (not minimal) ORT runtime of the kit's version or later that is
compatible with your plugin. Match the host architecture and make the plugin's runtime, driver, and library
dependencies available.

The examples below use Windows x64. Start in the kit root. Choose a work directory outside the kit and replace the
example runtime and plugin paths with yours.

```powershell
$Kit = (Get-Location).Path
$Work = 'C:/ep-conformance-work'
```

### Build or obtain the runner

If you already have a compatible runner executable, use it as `$Runner` and skip the build. Otherwise, with Visual
Studio 2022 C++ tools, CMake 3.28+, and Python 3.10+ available:

```powershell
$Build = Join-Path $Work 'native'
cmake -S "$Kit" -B "$Build" -G 'Visual Studio 17 2022' -A x64 `
  -DEP_OP_CONFORMANCE_BUILD_TESTS=OFF
cmake --build "$Build" --config Release --target ep_op_conformance_test_runner --parallel 4
$Runner = Join-Path $Build 'runner/Release/ep_op_conformance_test_runner.exe'
```

Build dependencies, the ORT headers, and options for other native platforms are covered in
[building the runner](BUILDING.md). Python is not needed to run the cases.

### The cases

The kit's `cases/` directory contains the complete set of cases for the kit's ORT version, one directory per case;
your profile specifies any skips.

```powershell
$Cases = Join-Path $Kit 'cases'
```

To run a subset, set `$Cases` to a single case directory instead. Keep each case's model, tensor, and manifest files
together.

### Configure your plugin

A target profile such as `C:/ep/profile.json` identifies the EP your library exposes and how to select it:

```json
{
  "schema_version": 1,
  "kind": "plugin",
  "ep_name": "YourExecutionProvider",
  "registration_name": "ep_op_conformance_plugin",
  "device_index": 0,
  "options": {}
}
```

A profile contains nothing specific to a platform or machine, so one profile can be used everywhere; the library
itself is given to the runner with `--ep-library`. `registration_name` identifies the library registration; `ep_name`
must match the name reported by the devices that your library exposes. `device_index` selects within the newly
registered matching devices, defaulting to zero. `options` contains provider-specific string keys and values. Missing
libraries, providers, or devices fail the run rather than substituting CPU. See the
[profile contract](TEST_CONTRACTS.md#target-profiles) for all fields.

### Run the cases

```powershell
$Runtime = 'C:/ort/onnxruntime.dll'
$EpLibrary = 'C:/ep/myprovider.dll'
$Profile = 'C:/ep/profile.json'
$Reports = Join-Path $Work 'reports'
New-Item -ItemType Directory -Force "$Reports" | Out-Null
& $Runner --runtime "$Runtime" --ep-library "$EpLibrary" --profile "$Profile" --cases "$Cases" `
  --report "$Reports/plugin.json"
if ($LASTEXITCODE -ne 0) { throw 'Conformance run failed; inspect stderr and any report produced' }
```

Run the runner with `--help` for a description of its options and exit codes.

The runtime is supplied separately; building the standalone runner does not build or download it. Use a runtime of
the kit's ORT version or later that is compatible with your plugin.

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
