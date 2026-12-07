# ONNX Runtime EP Operator Conformance Kit

This kit tests a plugin execution provider (EP) with ONNX Runtime's (ORT's) operator conformance cases. A standalone
native runner loads an ORT runtime, registers your plugin EP, runs the cases on it, and reports the results as JSON.

The kit contains:

- `cases/`: the generated conformance cases, one directory per case.
- `src/`: the runner's sources and the `CMakeLists.txt` that builds them, with ORT's public C/C++ API headers in
  `src/runner/ort_include`.
- `docs/`: how to [build the runner](docs/BUILDING.md), and the [test contracts](docs/TEST_CONTRACTS.md), which define
  the formats and execution rules.
- `VERSION_NUMBER`: the ORT version the kit was packaged from.
- `LICENSE` and `ThirdPartyNotices.txt`.

## Compatibility

A kit supports the ORT version in `VERSION_NUMBER` and later versions. Its runner requires a runtime that supports the
ORT API version of the kit's headers, and its cases may use operator versions that earlier runtimes don't support. To
test with an earlier ORT version, use the kit for that version. The runtime must be a full ORT build.

## How it works

Use the same models, inputs, authored expected outputs, and comparison policies across providers. Your target profile
selects the plugin, its device and options, and any case exclusions, each with its reason.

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
EP op conformance kit for each ORT version. Running the cases requires the native runner, the ORT runtime and provider
libraries, the cases, and a target profile selecting the EP and its options. Running the cases needs neither Python nor
an ORT source checkout; building the runner needs a Python interpreter, as described in
[building the runner](docs/BUILDING.md).

## Quick start

You need an ORT runtime that meets the kit's [compatibility](#compatibility) requirements and is compatible with your
plugin. Match the host architecture and make the plugin's runtime, driver, and library
dependencies available.

Run the commands below from the kit root. They work in any shell; replace the placeholders in angle brackets with
your paths.

### Build or obtain the runner

If you already have a compatible runner executable, use it and skip the build. Otherwise, build it as described in
[building the runner](docs/BUILDING.md), which also covers the ORT headers and the build's dependencies. Below,
`<runner>` is the path of the runner executable.

### The cases

The kit's `cases/` directory contains the complete set of cases for the kit's ORT version, one directory per case;
your profile specifies any skips. To run a subset, pass a single case directory to `--cases` instead. Keep each case's
model, tensor, and manifest files together.

### Configure your plugin

A target profile such as `profile.json` identifies the EP your library exposes and how to select it:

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
itself is given to the runner with `--ep-library`. `registration_name` is a name of your choice under which the runner
registers the library with ORT; `ep_name` must match the name reported by the devices that your library exposes.
`device_index` selects within the newly registered matching devices, defaulting to zero. `options` contains
provider-specific string keys and values. Missing libraries, providers, or devices fail the run rather than
substituting CPU. See the [profile contract](docs/TEST_CONTRACTS.md#target-profiles) for all fields.

### Run the cases

```shell
<runner> --runtime <ORT runtime library> --ep-library <plugin EP library> --profile profile.json --cases cases --report report.json
```

Pass the paths of the libraries themselves. The ORT runtime library is named:

| Platform | ORT runtime library |
| --- | --- |
| Windows | `onnxruntime.dll` |
| Linux | `libonnxruntime.so` |
| macOS | `libonnxruntime.dylib` |

The run passed if the runner exits with code 0; otherwise, check stderr and any report it wrote (see
[results](#results-and-automation)). Run the runner with `--help` for a description of its options and exit codes.

The runtime is supplied separately; building the standalone runner does not build or download it.

## Case selection and exclusions

`--cases` selects either one directory containing `case.json` or the immediate case-directory children of a
directory. Selection is not recursive. Choose the case set for your validation run without changing its expected
outputs or comparison policies. For shared-suite validation, run the complete case set and declare provider exclusions
in the profile rather than removing case directories.

The profile can include `skips`, a map from skip keys to nonempty reasons. A key is a case ID, or a group of cases:
`<domain>.<operator>.*` for every case of an operator, or `<domain>.<operator>.opset<version>.*` for one opset; see
[skips](docs/TEST_CONTRACTS.md#skips). A skip that selects no case, for example after a case is renamed or when you
run a subset, has no effect and is listed in the report's
`unmatched_skips`, so you can clean it up; skipped artifacts are still validated, and an all-skipped run cannot pass.
Exclusions do not modify comparisons or allow fallback. Keep exclusions explicit and review them as your provider's
coverage changes.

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

Exit `2` prints a plain-text diagnostic to stderr, and a valid report is not guaranteed. In CI, check the exit code
and retain the report with the tested plugin build identity, case version, and profile. The same native invocation can
be used on a test host without Python or an ORT checkout. See the
[result contract](docs/TEST_CONTRACTS.md#cli-and-results).

## Supported cases

Cases currently use dense float32 tensors, and models in domains supported by the loaded runtime that are expected to
run successfully; there are no expected-failure cases.
The runtime must provide the required operator schemas and your EP must support execution. Profiles do not currently
configure custom-op library registration. See [supported models and tensors](docs/TEST_CONTRACTS.md#models-and-tensors)
for the exact format limits.
