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
test with an earlier ORT version, use the kit for that version. The runtime must be a full ORT build, not a minimal
build.

## How it works

- **Cases** (`cases/`): each test case is an ONNX model with one or more datasets of inputs and expected outputs, and a
  comparison policy for each output. Every EP runs the same cases; they're generated from definitions in the ORT
  repository for each ORT version.
- **Target profile**: your EP-specific configuration, such as the EP to select, its options, and case exclusions with
  their reasons.
- **Runner**: runs the cases with the ORT runtime and plugin library you supply. It's built from `src/`.
- **Report**: JSON results for each case. The runner's exit code gives the overall result.

The runner:

1. Loads the ORT runtime (`--runtime`) and registers your plugin library (`--ep-library`) with it.
2. For each case in `--cases` that the profile doesn't skip, runs the case on your EP.
3. Writes the JSON report if `--report` is given, and exits with code 0 if the run passed (see
   [results](#results-and-automation)).

## Quick start

You need an ORT runtime that meets the kit's [compatibility](#compatibility) requirements and is compatible with your
plugin. Match the host architecture and make the plugin's runtime, driver, and library dependencies available.
Running the cases needs the runner, the ORT runtime, your plugin library, the cases, and a target profile.

### Build or obtain the runner

If you already have a compatible runner executable, use it and skip the build. Otherwise, build it as described in
[building the runner](docs/BUILDING.md), which also covers the ORT headers and the build's dependencies. Below,
`<runner>` is the path of the runner executable.

### The cases

The kit's `cases/` directory contains the complete set of cases for the kit's ORT version, one directory per case;
your profile specifies any skips. To run a subset, pass a single case directory to `--cases` instead. Keep each case's
model, tensor, and manifest files together.

### Configure your plugin

A target profile such as `profile.json` identifies the EP your library exposes and how to configure it:

```json
{
  "schema_version": 1,
  "kind": "plugin",
  "ep_name": "YourExecutionProvider",
  "registration_name": "ep_op_conformance_plugin",
  "options": {}
}
```

A profile contains nothing specific to a platform or machine, so one profile can be used everywhere; the library
itself is given to the runner with `--ep-library`. `registration_name` is a name of your choice under which the runner
registers the library with ORT; `ep_name` must match the name of the EP that your library exposes. `options` contains
provider-specific string keys and values. A missing library or EP fails the run rather than substituting CPU. See the
[profile contract](docs/TEST_CONTRACTS.md#target-profiles) for all fields.

### Run the cases

Run the commands below from the kit root, replacing the placeholders in angle brackets with your paths. Quote paths
that contain spaces as your shell requires.

```shell
<runner> --runtime <ORT runtime library> --ep-library <plugin EP library> --profile <plugin EP profile> --cases cases --report report.json
```

Pass the paths of the libraries themselves. The ORT runtime library is named:

| Platform | ORT runtime library |
| --- | --- |
| Windows | `onnxruntime.dll` |
| Linux | `libonnxruntime.so` |
| macOS | `libonnxruntime.dylib` |

For example, on Windows, with a runner built using the Visual Studio generator in Release configuration:

```powershell
build/runner/Release/ep_op_conformance_test_runner.exe --runtime path/to/onnxruntime.dll --ep-library path/to/my_ep.dll --profile path/to/my_ep_profile.json --cases cases --report report.json
```

For each hardware device that your EP supports, it exposes an EP device (`OrtEpDevice`), and the runner passes your EP
all of its EP devices by default. On a machine with two GPUs, for example, a GPU EP may have two EP devices. To use
only some of them, add `--ep-device-indices` with their indices, for example `--ep-device-indices 0`. To see your EP's
EP devices and their indices, run the runner with `--list-ep-devices` instead of `--cases` and `--report`.

The run passed if the runner exits with code 0; otherwise, check stderr and any report it wrote (see
[results](#results-and-automation)). Run the runner with `--help` for a description of its options and exit codes.

The runtime is supplied separately; building the standalone runner does not build or download it.

## Case selection and exclusions

`--cases` selects either one directory containing `case.json` or the immediate case-directory children of a
directory. Selection is not recursive. Choose the case set for your validation run without changing its expected
outputs or comparison policies. For shared-suite validation, run the complete case set and declare provider exclusions
in the profile rather than removing case directories.

The profile can include `skips`, an array of entries that each skip one case (`{"case": ..., "reason": ...}`) or
every case of an operator (`{"domain": ..., "operator": ..., "reason": ...}`); see
[skips](docs/TEST_CONTRACTS.md#skips). A case entry that selects no case, for example after a case is renamed or when
you run a subset, has no effect and is listed in the report's
`unmatched_skips`, so you can clean it up; skipped artifacts are still validated, and an all-skipped run cannot pass.
Exclusions do not modify comparisons or allow fallback. Keep exclusions explicit and review them as your provider's
coverage changes.

## How cases run

Each case runs in its own session on your EP, with:

- CPU fallback disabled, so a node that your EP doesn't take fails the case instead of running on CPU.
- Graph optimizations disabled, so your EP receives the case's graph as supplied.
- Strict shape and type inference.

A case passes when its required nodes are assigned to your EP and every dataset's outputs meet the case's comparison
policies. The assignment check shows that ORT dispatched the nodes to your EP, not how your EP executes them
internally. See [execution and comparison](docs/TEST_CONTRACTS.md#execution-and-comparison).

## Results and automation

The runner writes a JSON report to the `--report` file, or to stdout if `--report` is omitted; diagnostics and a
one-line summary go to stderr. The report records the runtime version, target profile, and per-case results. Failed
cases identify whether the problem occurred during session creation, assignment checking, or execution and output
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
