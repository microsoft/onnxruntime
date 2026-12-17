# EP Op Conformance Case Definitions

Shared operator cases are authored as JSON definitions in `definitions/`, from which
`tools/create_cases_from_json.py` generates the runnable cases. This document defines the definition format. The
generated cases, target profiles, and execution rules are defined in the [test contracts](TEST_CONTRACTS.md), and
authoring and migrating cases is described in the [README](../README.md).

Unknown fields are rejected. Definitions have no version field: only the generator in the same source tree reads them.

## Generator inputs

The generator accepts one or more definition files or directories. For a directory, it reads every `*.json` file
directly inside it, in sorted order; subdirectories are not searched, and a directory without definition files is
rejected. Case IDs must be unique across all inputs, and either every case is generated or none is.

## Fields

Each document contains the following fields. All fields are required unless noted.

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

## Generated cases

The generator creates one node in the selected domain with the authored attributes, and one dataset, for each case.
Attributes carry an explicit type because JSON does not reliably distinguish integer and floating-point numbers;
attributes that are not listed take the operator schema's defaults. The comparison defaults match `OpTester`'s
float32 inference defaults, so tests that rely on those defaults can omit `comparison`.

The node's domain and its opset import use the same domain; `opset` is the version within that domain, not always the
ONNX opset. For example, `"domain": "com.microsoft"`, `"operator": "Gelu"`, and `"opset": 1` select the ORT contrib
Gelu operator. Omitting `domain` or spelling the ONNX domain as `""` or `"ai.onnx"` produces identical cases. A case in
another domain also imports the ONNX domain at opset 21: ORT offers a model to EPs that prefer the NHWC layout, such as
WebGPU, only if it imports a version of the ONNX domain that ORT's layout transformer supports.

All tensors are float32. Dimensions are nonnegative integers; the value count must equal the product of the
dimensions. A scalar has `shape: []` and one value; a zero-sized tensor has no values. Values must remain finite after
conversion to float32. Tensor names must be unique across the authored inputs and outputs.

An initializer is stored in the ONNX graph and omitted from dataset feeds. Other inputs become graph inputs and
dataset tensors. Expected outputs are supplied by the author; generation checks the ONNX model but does not run
inference to establish correctness. For custom domains, generation does not establish operator-specific validity;
the target runtime must validate the operator schema. The generator emits ONNX IR version 10, or the minimum version
that the case's opsets require if that is higher.

## Case IDs

Case IDs use the form described under [case IDs](TEST_CONTRACTS.md#case-ids) in the test contracts, for example
`ai.onnx.Mul.opset14.float32_scalar`. Use `ai.onnx` for the ONNX domain and preserve operator capitalization. Choose a
descriptive variant, preferably `snake_case`; do not encode the provider, outcome, or content hash.

The generator rejects IDs that differ only in case, and IDs whose domain, operator, or opset differs from the case's
node. It writes each case to a directory named `case-<id>`.
