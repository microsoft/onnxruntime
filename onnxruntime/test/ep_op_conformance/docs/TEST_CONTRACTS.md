# EP Operator Test Contracts

This document defines the formats and execution rules of EP operator conformance runs: case artifacts, EP
profiles, execution and comparison, and results. Unknown fields are rejected by each reader. Case manifests, EP
profiles, and reports use `schema_version: 1`, and unknown versions are rejected.

## Case IDs

A case ID identifies a case in its manifest, in reports, and in profile skips. Case IDs are provider-neutral and have
the form `<domain>.<operator>.opset<version>.<variant>`, for example `ai.onnx.Mul.opset14.float32_scalar`, matching the
case's node. A case with an ID of another form is rejected:

- Domain components contain ASCII letters, digits, `_`, or `-`, separated by dots. The ONNX domain is `ai.onnx`.
- The operator contains ASCII letters, digits, or `_`, with its capitalization preserved, and is not of the form
  `opset<version>`.
- The opset is positive decimal without leading zeros.
- The variant contains ASCII letters, digits, or `_`, without dots.

An ID therefore splits unambiguously at `.` from the right: the last part is the variant, the one
before it `opset<version>`, and the one before that the operator. The rest is the domain, the only part that may
contain `.`, for example `ai.onnx.ml` in `ai.onnx.ml.LabelEncoder.opset2.basic`.

The generator stores each case in a directory named `case-<id>`, and rejects IDs that differ only in letter case, since
some file systems ignore it. The runner reads the manifest ID, not an ID inferred from the directory name. IDs are kept
stable: profiles maintained outside the ORT repository, such as plugin EP profiles, refer to cases by ID, so renaming or
removing a case leaves their skips for it unmatched.

## Runnable Case Artifacts

A case directory contains `case.json`, an ONNX model, and named TensorProto input/expected-output files. A cases
directory contains `cases.json`, which lists its cases, and one case directory per case. The runner accepts either. The
generator writes a cases directory and uses this case layout; other relative paths recorded in a case manifest are also
valid:

```text
cases/
  cases.json
  case-ai.onnx.Mul.opset14.float32_initializer/
    ...
  case-ai.onnx.Mul.opset14.float32_scalar/
    case.json
    model.onnx
    test_data_set_0/
      input_0.pb
      input_1.pb
      output_0.pb
```

### Cases Manifest

`cases.json`, in a cases directory, lists the IDs of the cases in that directory:

```json
{"schema_version": 1, "case_ids": ["ai.onnx.Mul.opset14.float32_initializer", "ai.onnx.Mul.opset14.float32_scalar"]}
```

| Field | Contract |
| --- | --- |
| `schema_version` | Integer `1` |
| `case_ids` | Nonempty array of unique [case IDs](#case-ids) |

Both fields are required. The case directories directly inside the cases directory must hold exactly the listed cases: a
listed case without a case directory, or a case directory whose case isn't listed, is an error. This detects a cases
directory that was copied incompletely or contains stale cases.

### Case Manifest

`case.json`, in a case directory, describes that case's model, datasets, and comparisons:

```json
{
  "schema_version": 1,
  "id": "ai.onnx.Mul.opset14.float32_scalar",
  "model": "model.onnx",
  "required_nodes": ["node1"],
  "datasets": [
    {
      "inputs": ["test_data_set_0/input_0.pb", "test_data_set_0/input_1.pb"],
      "outputs": ["test_data_set_0/output_0.pb"]
    }
  ],
  "comparison": {"Y": {"atol": 0, "rtol": 0, "nan_equal": true}},
  "source": {"definition": "ai.onnx.Mul.json"}
}
```

| Field | Contract |
| --- | --- |
| `schema_version` | Integer `1` |
| `id` | [Case ID](#case-ids), unique within the selected run |
| `model` | Relative path to an ONNX ModelProto |
| `required_nodes` | Nonempty array of unique, nonempty node names present in the model |
| `datasets` | Nonempty array of objects with `inputs` and `outputs` arrays of relative TensorProto paths |
| `comparison` | Map from every graph output name to its comparison policy; no extra entries |
| `source` | Nonempty provenance object. Generated cases record the definition file name as `definition` and, when present, the definition's `migrated_from` object |

All manifest fields are required. Paths resolve from the case directory, must exist, and must remain inside that
directory after symlink resolution. Absolute paths and `..` traversal are rejected.

Tensor identity comes from the TensorProto name, not the filename or array position. Input and output names are unique
within each dataset's respective array and contain no NUL characters. Every dataset must feed every graph input that is
not also an initializer, and only graph inputs, and must include expected data for every graph output, with no extra
outputs. The runner requests and compares outputs by name, independently of graph-output order.

### Models and Tensors

Runnable models have a nonempty graph of uniquely named nodes. Operator domains and per-domain opset imports are
preserved; models may use more than one domain. Artifact validation does not require locally registered schemas for
every domain. The loaded runtime must support the model's IR and domain/opset requirements, provide the necessary
operator schemas, and support execution on the selected EP. Missing operators fail at session creation. Profiles do
not currently configure custom-op library registration.

Declared graph inputs, outputs, and intermediate value information must describe float32 tensors. Initializers and
tensor-valued attributes must use the supported dense float32 representation. Functions, training graphs, sparse
initializers, nested graphs, and sparse attributes are not supported.

Dataset TensorProtos must be named, inline, dense float32 tensors with concrete nonnegative dimensions and exact
element counts. Data uses either `float_data` or little-endian `raw_data`, not both. Raw data requires a little-endian
host and exactly four bytes per element. External data, segments, and other tensor types are rejected.

TensorProto artifacts can represent NaNs and infinities, even though JSON definitions accept only finite float32
values.

## EP Profiles

EP profiles select the EP under test without changing case artifacts. There are two kinds: plugin EP profiles, read by
the standalone runner, and built-in EP profiles, read by the `onnxruntime_provider_test` conformance host, a GoogleTest
suite in ORT's own test build. Common fields are:

| Field | Contract |
| --- | --- |
| `schema_version` | Required integer `1` |
| `kind` | Required `plugin` for a plugin EP or `builtin` for a built-in EP |
| `ep_name` | Required nonempty canonical provider name, used for selection and assignment checks |
| `skips` | Optional array of [skip entries](#skips) |

### Plugin EP profiles

The standalone runner tests plugin EPs only. Plugin EP profiles also have these fields:

| Field | Contract |
| --- | --- |
| `registration_name` | Required library registration name passed to ORT; distinct from the provider's reported name |
| `options` | Optional map of string keys to string values; provider-specific |

Profiles contain nothing specific to a platform or machine; the plugin library's location is given to the runner
with `--ep-library`. The runner registers the library and passes the EP only EP devices (`OrtEpDevice`) that the
library adds for `ep_name`: all of them, or those that [`--ep-device-indices`](#cli-and-results) selects. If the
library can't be registered, or it adds no EP devices for `ep_name`, the run fails with a setup error rather than
skipping the cases.

A case entry in `skips` that selects no selected case, such as one for a case outside a selected subset or for a
renamed or removed case, has no effect and is listed in the report's `unmatched_skips`. It isn't an error, since plugin
EP profiles are maintained separately from the cases. Operator entries are never listed, since they describe the EP
rather than particular cases. A run in which every selected case is skipped executes nothing and is unsuccessful.

```json
{
  "schema_version": 1,
  "kind": "plugin",
  "ep_name": "ExampleExecutionProvider",
  "registration_name": "example_ep",
  "options": {"example_option": "1"},
  "skips": [
    {"case": "ai.onnx.Softmax.opset7.axis2_3d", "reason": "Example EP supports Softmax only on 2D inputs"},
    {"domain": "ai.onnx", "operator": "Transpose", "reason": "Example EP has no Transpose kernel"}
  ]
}
```

### Built-in EP profiles

The `onnxruntime_provider_test` conformance host reads exclusions for a built-in EP from
`onnxruntime/test/ep_op_conformance/profiles/<EP label>.json` in the ORT repository, which the build copies, together
with the generated cases, to the test data next to the test binary. A missing file means no exclusions. A built-in EP
profile contains only the common fields; the host creates built-in EPs with their default options. A case entry in
`skips` that selects no case is an error: built-in EP profiles change together with the cases, and the host always runs
every generated case. A built-in EP profile may skip every case; the host then reports each of them as a skipped test.

```json
{
  "schema_version": 1,
  "kind": "builtin",
  "ep_name": "XnnpackExecutionProvider",
  "skips": [
    {"domain": "ai.onnx", "operator": "Transpose", "reason": "XNNPACK EP has no Transpose kernel"}
  ]
}
```

### Skips

A profile's `skips` is an array of skip entries. Each entry selects cases not to run on the EP and gives the reason,
using one of these forms:

| Entry | Selects |
| --- | --- |
| `{"case": <case ID>, "reason": ...}` | That case |
| `{"domain": <domain>, "operator": <operator>, "reason": ...}` | Every case of that operator |

All fields are nonempty strings, and other fields or combinations are rejected, so new forms can be added later without
changing what existing entries mean. A case entry selects the case whose ID equals its `case` exactly. An operator entry
compares its `domain` and `operator` exactly with the domain and operator parts of case IDs, so it uses `ai.onnx` for
the ONNX domain. Use an operator entry when its reason applies to every case of the operator, for example an operator
the EP does not implement, and case entries otherwise. If a case entry and an operator entry both select a case, the
case entry's reason is reported. Two entries for the same case, or for the same operator, are an error.

All cases are loaded and validated before exclusions are applied. A skipped case has no session or execution, but its
artifact validation is not bypassed. How skips that select no case are handled depends on the kind of profile; see
[plugin EP profiles](#plugin-ep-profiles) and [built-in EP profiles](#built-in-ep-profiles).

## Execution and Comparison

The runner creates one session per unskipped case and makes one `Run` call per dataset, in manifest order, on that
session. Graph optimizations are disabled, strict shape and type inference is enabled
(`session.strict_shape_type_inference=1`, as in `OpTester`), and `session.record_ep_graph_assignment_info=1` is
enabled. Every required
node must appear in assignment information, and every reported node must belong to the profile's `ep_name`. Non-CPU
targets also set `session.disable_cpu_ep_fallback=1`. Assignment verifies ORT dispatch, not the EP's internal
hardware execution.

Each actual output must be a dense float32 tensor with exactly the expected shape and element count. There is no
comparison-time broadcasting, sorting, or dtype coercion. Each element uses that output's policy:

$$
|a-e| \leq \mathrm{atol} + \mathrm{rtol}\,|e|
$$

- `atol` and `rtol` must be finite, nonnegative, and no greater than the largest finite float32 value.
- Tolerances are rounded to float32. The relative product and tolerance sum use float32 arithmetic; the absolute
  difference uses double precision. An overflowing tolerance sum remains an infinite threshold.
- Zero tolerances require numeric equality; positive and negative zero compare equal.
- NaNs compare equal only when both values are NaN and `nan_equal` is `true`.
- Infinities compare equal only with the same sign. A finite/infinite pair always fails, regardless of tolerance.

The finite-value arithmetic matches the existing `OpTester` float32 policy. Its legacy special handling of expected
positive `FLT_MAX` versus infinity is not retained; review that difference when exporting existing tests.

## CLI and Results

```text
ep_op_conformance_test_runner --runtime PATH --ep-library PATH --profile PATH --cases PATH
    [--ep-device-indices N[,N...]] [--report PATH]
ep_op_conformance_test_runner --runtime PATH --ep-library PATH --profile PATH --list-ep-devices
```

`--runtime`, `--ep-library`, `--profile`, and `--cases` are required, and `--ep-device-indices` and `--report` are
optional; each may be given once, in any order.

`--runtime` is the ORT shared library to load. It must support the ORT API version of the ORT headers the runner is
built against. `--ep-library` is the plugin EP library to register. The native dependencies of both must be loadable.

`--profile` is a [plugin EP profile](#plugin-ep-profiles).

`--cases` selects either a case directory, containing `case.json`, or a [cases directory](#runnable-case-artifacts),
containing `cases.json`, whose immediate child directories are loaded; selection is not recursive. A directory
containing both or neither is an error. A child directory without a case manifest, duplicate case IDs, and cases that
don't match the cases manifest are errors.

`--ep-device-indices` selects the EP devices (`OrtEpDevice`) to use, by their indices among the EP's EP devices, in the
order that ORT lists them. The indices are distinct nonnegative integers, separated by commas. Without it, the EP gets
all of its EP devices. An index out of range is a setup error. EP device indices can differ between machines, so they
are a runner argument rather than a profile field.

`--list-ep-devices` registers the library as a run does, writes the EP's EP devices to stdout as a JSON array, and exits
with code `0` without running cases. It cannot be combined with `--cases`, `--ep-device-indices`, or `--report`. Each
entry contains `index`, the index that `--ep-device-indices` uses; `ep_name`, `ep_vendor`, and `ep_metadata` from the
`OrtEpDevice`; and `device`, with `type` (`CPU`, `GPU`, or `NPU`), `vendor_id`, `device_id`, `vendor`, and `metadata`
from its `OrtHardwareDevice`. Metadata are objects of string keys and values.

`--help` (or `-h`) prints usage, the options, and the exit codes.

For a completed run, the runner writes the JSON report to the `--report` file, whose parent directory must already
exist, or to stdout if `--report` is not given. Diagnostics and a one-line summary go to stderr. Libraries the runner
loads, such as plugin EPs, may also write to stdout; use `--report` when the report must be parsed. The report contains
`schema_version: 1`, `runtime_version`, the supplied `profile`, overall `status`, `passed`/`failed`/`skipped` counts,
`unmatched_skips` (the sorted IDs of case entries that selected no case; always present, possibly empty), and a
`results` array. Each result contains `id`, `source`, `status`, and `duration_ms`:

| Case status | Meaning and additional fields |
| --- | --- |
| `PASS` | Session, assignment, and every dataset's output checks succeeded |
| `FAIL` | Includes `reason` and `phase`: `session`, `assignment`, or `execution_or_comparison` |
| `SKIP` | Profile exclusion; includes its `reason` |

An `assignment` failure's reason lists every node assigned to another EP, or every required node that was not
assigned. Overall status is `PASS` only with at least one passing case and no failures; skips alone cannot pass.

| Exit code | Meaning |
| --- | --- |
| `0` | At least one case passed and none failed; with `--list-ep-devices`, the EP devices were listed |
| `1` | A case failed, or no case passed, including an all-skipped run |
| `2` | Invalid arguments, profile, or cases, or another setup or report-writing error |

For exit `2`, the runner prints a plain-text diagnostic to stderr and does not generate a structured error report.
A valid report file is not guaranteed. Check the exit code before reading a report. A passing run establishes
conformance only for the selected cases and checks, not complete operator coverage or device certification.
