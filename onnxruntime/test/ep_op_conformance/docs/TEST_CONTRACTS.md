# EP Operator Test Contracts

This document defines the formats and execution rules used by the EP operator conformance tools. Unknown fields are
rejected by each reader. Case manifests, target profiles, and reports use `schema_version: 1`, and unknown versions
are rejected. Authoring JSON has no version field: only the generator in the same source tree reads it. There is no
separate JSON Schema file.

## Authoring JSON

The JSON generator accepts one or more definition files or directories. For a directory, it reads every `*.json`
file directly inside it, in sorted order; subdirectories are not searched and a directory without definition files
is rejected. Case IDs must be unique across all inputs, and either every case is generated or none is. Each
document contains the following fields. All fields are required unless noted.

| Object | Fields and rules |
| --- | --- |
| Document | Nonempty `cases` array |
| Case | `id`, nonempty `operator` string, positive integer `opset`, `inputs`, nonempty `outputs` |
| Case addition | Optional string `domain`, default `""` (ONNX); `"ai.onnx"` is normalized to `""` |
| Case addition | Optional nonempty `attributes` object mapping each attribute name to `{"type": ..., "value": ...}` |
| Case addition | Optional nonempty `comparison` object; see below |
| Case addition | Optional `migrated_from` object with nonempty `suite` and `test` strings naming the Google Test the case was exported from |
| Tensor | Nonempty `name`, concrete `shape`, flat numeric `values` array |
| Input addition | Optional boolean `initializer`, default `false`; not allowed on outputs |
| Attribute | `type` `"int"` with an int64 `value`, or `"ints"` with an array of int64 values; other types are rejected |
| Comparison | Optional numeric `atol` (default `1e-5`) and `rtol` (default `1e-4`), optional boolean `nan_equal` (default `true`); each omitted field takes its default; applied to every output of this authored case |

The generator creates one node in the selected domain with the authored attributes and one dataset per case.
Attributes carry an explicit type because JSON does not reliably distinguish integer and floating-point numbers;
attributes that are not listed take the operator schema's defaults. The comparison defaults match `OpTester`'s
float32 inference defaults, so tests that rely on those defaults can omit `comparison`. The node's domain
and its opset import use the same domain; `opset` is the version within that domain, not always the ONNX opset.
For example, `"domain": "com.microsoft"`, `"operator": "Gelu"`, and `"opset": 1` select the ORT contrib Gelu operator.
Omitting `domain` or spelling the ONNX domain as `""` or `"ai.onnx"` produces identical artifacts. All tensors are
float32. Dimensions are nonnegative integers; the value count must equal the product of the dimensions. A scalar
has `shape: []` and one value; a zero-sized tensor has no values. Values must remain finite after conversion to
float32. Tensor names must be unique across the authored inputs and outputs.

An initializer is stored in the ONNX graph and omitted from dataset feeds. Other inputs become graph inputs and
dataset tensors. Expected outputs are supplied by the author; generation checks the ONNX model but does not run
inference to establish correctness. For custom domains, generation does not establish operator-specific validity;
the target runtime must validate the operator schema. The generator emits ONNX IR version 10.

### Case IDs

Use the provider-neutral form `<domain>.<operator>.opset<version>.<variant>`, for example
`ai.onnx.Mul.opset14.float32_scalar`. Use `ai.onnx` for the ONNX domain and preserve operator capitalization.
Choose a descriptive variant, preferably `snake_case`; do not encode the provider, outcome, or content hash.

- Domain components contain ASCII letters, digits, `_`, or `-`, separated by dots.
- The operator contains ASCII letters, digits, or `_`.
- The opset is positive decimal without leading zeros.
- The variant contains ASCII letters, digits, or `_`, without dots.

The generator rejects case-insensitive ID collisions. It stores a case under `case-<id>`, while manifests,
reports, and profile exclusions use the unprefixed ID. Keep IDs stable and paths short enough for the target
filesystem: profiles maintained outside this repository, such as plugin EP profiles, refer to cases by ID, so renaming
or removing a case leaves their skips for it unmatched. The runner reads the manifest ID, not an ID inferred from the
directory name.

## Runnable Case Artifacts

A case directory contains `case.json`, an ONNX model, and named TensorProto input/expected-output files. The
generator uses this layout; other relative paths recorded in the manifest are also valid:

```text
case-ai.onnx.Mul.opset14.float32_scalar/
  case.json
  model.onnx
  test_data_set_0/
    input_0.pb
    input_1.pb
    output_0.pb
```

### Manifest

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
  "source": {"definition": "mul.json"}
}
```

| Field | Contract |
| --- | --- |
| `schema_version` | Integer `1` |
| `id` | Nonempty case identity, unique within the selected run |
| `model` | Relative path to an ONNX ModelProto |
| `required_nodes` | Nonempty array of unique, nonempty node names present in the model |
| `datasets` | Nonempty array of objects with `inputs` and `outputs` arrays of relative TensorProto paths |
| `comparison` | Map from every graph output name to its comparison policy; no extra entries |
| `source` | Nonempty provenance object. Generated cases record the definition file name as `definition` and, when present, the authoring `migrated_from` object |

All manifest fields are required. Paths resolve from the case directory, must exist, and must remain inside that
directory after symlink resolution. Absolute paths and `..` traversal are rejected. Distributable case archives
also reject symlinks, extra files, and case-insensitive identity collisions.

Tensor identity comes from the TensorProto name, not the filename or array position. Input and output names are
unique within each dataset's respective array. Every dataset must include expected data for every graph output,
with no extra outputs. The runner requests and compares outputs by name, independently of graph-output order.

### Models and Tensors

Runnable models have a nonempty graph of uniquely named nodes. Operator domains and per-domain opset imports are
preserved; models may use more than one domain. Artifact validation does not require locally registered schemas for
every domain. The loaded runtime must support the model's IR and domain/opset requirements, provide the necessary
operator schemas, and support execution on the selected EP. Missing operators fail at session creation rather than
being rejected solely for their domain. Profiles do not currently configure custom-op library registration.

Declared graph inputs, outputs, and intermediate value information must describe float32 tensors. Initializers and
tensor-valued attributes must use the supported dense float32 representation. Functions, training graphs, sparse
initializers, nested graphs, and sparse attributes are not supported.

Dataset TensorProtos must be named, inline, dense float32 tensors with concrete nonnegative dimensions and exact
element counts. Data uses either `float_data` or little-endian `raw_data`, not both. Raw data requires a little-endian
host and exactly four bytes per element. External data, segments, and other tensor types are rejected.

TensorProto artifacts can represent NaNs and infinities even though authoring JSON accepts only finite float32 values.

## Target Profiles

Profiles select the provider without changing case artifacts. Common fields are:

| Field | Contract |
| --- | --- |
| `schema_version` | Required integer `1` |
| `kind` | Required `plugin`, or `builtin` for the CPU EP baseline |
| `ep_name` | Required nonempty canonical provider name, used for selection and assignment checks |
| `options` | Optional map of string keys to string values; provider-specific |
| `skips` | Optional map from exact case IDs to nonempty reason strings |

The standalone runner supports plugin EPs and, as a baseline, the built-in CPU EP: `builtin` requires
`ep_name: CPUExecutionProvider`, and its `options` must be empty or omitted. Other built-in EPs are tested inside ORT's
own test build, through the GoogleTest adapter in `onnxruntime_provider_test`, not through runner profiles.

Plugin profiles require these additional fields; built-in profiles cannot contain them:

| Field | Contract |
| --- | --- |
| `library` | Plugin library path; relative to the profile directory unless absolute |
| `registration_name` | Library registration name passed to ORT; distinct from the provider's reported name |
| `device_index` | Optional nonnegative integer, default `0` |

The runner registers the library and selects only newly exposed devices whose reported EP name matches `ep_name`.
`device_index` indexes that matching list. An unavailable library, provider, or requested device fails the run;
the runner does not substitute a preexisting provider or turn the selection into skips.

All cases are loaded and validated before exclusions are applied. A skip must provide a nonempty reason. A skip that
names no selected case, such as one for a case outside a selected subset or a stale or mistyped ID, has no effect and
is listed in the report's `unmatched_skips`; the case a mistyped skip was meant for still runs, so it cannot hide a
result. A skipped case has no session or execution, but its artifact validation
is not bypassed. A run in which every selected case is skipped executes nothing and is unsuccessful.

### Built-in profiles

The `onnxruntime_provider_test` adapter reads exclusions for a built-in EP from
`onnxruntime/test/testdata/ep_op_conformance/profiles/<EP label>.json`, delivered with the rest of the test data. A
missing file means no exclusions. A built-in profile contains only `schema_version` (`1`), `kind` (`builtin`),
`ep_name` (the EP's canonical name), and `skips`, under the same skip rules, except that a skip naming no case is an
error: built-in profiles change together with the cases, and the adapter always runs every generated case. A built-in
profile may skip every case; the adapter then reports each of them as a skipped test.

```json
{
  "schema_version": 1,
  "kind": "builtin",
  "ep_name": "XnnpackExecutionProvider",
  "skips": {"ai.onnx.Transpose.opset7.perm_1_0": "XNNPACK has no Transpose kernel"}
}
```

## Execution and Comparison

The runner creates one session per unskipped case and makes one `Run` call per dataset, in manifest order, on that
session. There is no repeat-count field. Graph optimizations are disabled, and
`session.record_ep_graph_assignment_info=1` is enabled. Every required node must appear in assignment information,
and every reported node must belong to the profile's `ep_name`. Non-CPU targets also set
`session.disable_cpu_ep_fallback=1`. Assignment verifies ORT dispatch, not the EP's internal hardware execution.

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
ep_op_conformance_test_runner --runtime PATH --profile PATH --cases PATH [--report PATH]
```

`--runtime`, `--profile`, and `--cases` are required and `--report` is optional; each may be given once, in any order.
`--help` (or `-h`) prints usage, the options, and the exit codes. Invalid arguments are reported with the usage line
and exit code `2`.

`--cases` selects either a directory containing `case.json` or its immediate child directories containing manifests;
selection is not recursive. Case directories are sorted before loading. Empty selection and duplicate case IDs
are errors. The report's parent directory must already exist. The supplied runtime must support the ORT API version
of the runner's bundled headers (24); runtime and provider native dependencies must also be loadable.

For a completed run, the runner writes the JSON report to the `--report` file, or to stdout if `--report` is not
given. Diagnostics and a one-line summary go to stderr. Libraries the runner loads, such as plugin EPs, may also write
to stdout; use `--report` when the report must be parsed. The report contains `schema_version: 1`,
`runtime_version`, the supplied `profile`, overall `status`, `passed`/`failed`/`skipped` counts, `unmatched_skips` (the
sorted IDs of skips that named no selected case; always present, possibly empty), and a `results` array.
Each result retains `id`, `source`, `status`, and `duration_ms`:

| Case status | Meaning and additional fields |
| --- | --- |
| `PASS` | Session, assignment, and every dataset's output checks succeeded |
| `FAIL` | Includes `reason` and `phase`: `session`, `assignment`, or `execution_or_comparison` |
| `SKIP` | Profile exclusion; includes its `reason` |

An `assignment` failure's reason lists every node assigned to another EP, or every required node that was not
assigned. Overall status is `PASS` only with at least one passing case and no failures; skips alone cannot pass.

| Exit code | Meaning |
| --- | --- |
| `0` | At least one case passed and none failed |
| `1` | A case failed, or no case passed, including an all-skipped run |
| `2` | CLI, setup, artifact validation, or report-writing error |

For exit `2`, the runner prints a plain-text diagnostic to stderr and does not generate a structured error report.
A valid report file is not guaranteed. Check the exit code before reading a report. A passing run establishes
conformance only for the selected cases and checks, not complete operator coverage or device certification.
