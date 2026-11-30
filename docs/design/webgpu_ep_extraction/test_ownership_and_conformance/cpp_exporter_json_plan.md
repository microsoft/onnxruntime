# C++ OpTester Exporter to JSON Plan

Status: In progress. Commits 1 through 5 are implemented; the pilot C++ tests are retained pending lane enablement
(see the next step). This plan
describes work for one pull request: change the exporter to write authoring JSON, then
use it to add one or more pilot cases exported from real C++ tests. Pilot cases are not migrations: their C++ tests
are retained until the relevant EP lanes run the conformance corpus, after which a follow-up step deletes them. The
commits below partition the work.

Part of the [test ownership and conformance workstream](test_ownership_and_conformance_workstream.md) and its
[migration readiness plan](migration_readiness_plan.md). The exporter is temporary offline migration tooling; it is
not a CI case producer.

## Goal and workflow

Use the existing C++ `OpTester` as a source of authored test intent, then transfer that intent once into checked-in
authoring JSON. The exporter must not generate the runnable ONNX/tensor artifact layout itself.

```text
OpTester -> offline exporter -> readable authoring JSON -> review and check in
                                                   -> normal JSON generation and EP CI
```

During migration, the original C++ test continues to run while the checked-in JSON replacement is validated. The
migration change removes the original C++ case only after equivalent blocking coverage is established in every
applicable EP CI lane. CI generates runnable artifacts from checked-in JSON; it does not run the exporter and then
feed its output into the runner.

## Initial format scope

The first implementation should emit only cases representable by the authoring JSON and its generator. The current
format supports a single node without attributes, one float32 dataset, finite values, and feed or initializer inputs.
Preserve the exporter’s fail-closed behavior: reject unsupported graphs, values, verifiers, and execution semantics
instead of silently dropping or approximating them.

Broader graph forms, attributes, dtypes, non-finite values, optional inputs, and large-tensor references can be added
when a concrete migration requires them. Such extensions need explicit format rules, generator support, and focused
tests before the exporter emits them, and land together with a pilot or migrated case that exercises them.

Format support for this pull request stays minimal, driven by the pilot cases in commit 5:

- **Typed attributes.** An optional case-level `attributes` map gives each attribute an explicit `type` and `value`,
  since JSON does not reliably distinguish `1` from `1.0`. The pilot needs `int` and `ints`; other types are rejected
  until a case needs them. The exporter writes exactly the attributes the test authored, recovered from `OpTester`'s
  recorded attribute setters before graph resolution adds schema defaults. Every other attribute in the resolved node
  must equal the schema default, looked up from the operator schema rather than hardcoded.
- **Optional comparison.** Case-level `comparison` and each of its fields are optional, defaulting to `atol` 1e-5,
  `rtol` 1e-4, and `nan_equal` true, the `OpTester` float32 inference defaults. The exporter writes only the
  tolerances the test set explicitly; `OpTester` treats a `0.0f` tolerance argument to `AddOutput` as unset, while
  `SetOutputAbsErr`/`SetOutputRelErr` can set an exact 0.

Per-output comparison overrides, other attribute types, and other dtypes remain candidates for later cases.

## Commit sequence

All commits are part of one pull request. The commits partition the work for local development and review; only
the final pull request state must build and pass CI.

### 1. Extend the authoring JSON contract

- Add an optional case field `migrated_from: {"suite": ..., "test": ...}` recording the Google Test suite and test
  names, as reported by Google Test (parameterized names are recorded as-is). Do not record source line numbers or
  file paths. Keep hand-authored definitions valid without it.
- Carry `migrated_from` into the generated manifest's `source` object alongside `definition`. The manifest format is
  otherwise unchanged; the runner does not interpret `source` contents.
- Remove `schema_version` from the authoring JSON document, including `basic.json` and the generator's check. The
  authoring JSON is read only by the generator in the same source tree, so it needs no format versioning; strict
  unknown-field rejection remains.
- Let `create_cases_from_json.py --definitions` accept one or more definition files or directories. For a directory,
  read every `*.json` file directly inside it in sorted order. Reject duplicate case IDs across all inputs
  (case-insensitive) and generate all cases or none. Each manifest keeps the originating file name in
  `source.definition`.
- Update the contract and generator tests for omitted/present `migrated_from`, multiple inputs, cross-file duplicate
  IDs, and empty directories.
- Update `TEST_CONTRACTS.md`, the normative format reference, for the new authoring fields, the removed authoring
  `schema_version`, multi-input `--definitions`, and the manifest `source` shape (C++ provenance no longer records
  file or line).

**Exit:** existing definitions generate byte-identical artifacts, `migrated_from` produces the expected manifest
metadata, and a directory of definition files generates one combined case set.

### 2. Change the C++ exporter to write authoring JSON

- Replace runnable artifact serialization in `ep_op_conformance_export.cc` with a single authoring JSON document
  accepted by `create_cases_from_json.py`.
- Preserve stable case ID, operator/domain/opset, input/output names and shapes, authored values, initializer flags,
  comparison policies, and suite/test provenance.
- Export explicitly authored tolerances unchanged. For tolerances left to `OpTester` defaults, write the fixed
  inference float32 defaults (`atol` 1e-5, `rtol` 1e-4) regardless of build, and reject export from
  `ENABLE_TRAINING` builds, whose C++ defaults are looser. Provider-specific default adjustments are handled in the
  migration audit.
- Serialize the authoring document with authoring field order. Write each float32 value as its shortest decimal
  text when parsing that text as a double and converting to float32 recovers the same bits; otherwise write 9
  significant digits, which always round-trips. Write zeros with a decimal point so `-0.0` keeps its sign (JSON `-0`
  parses as integer zero in Python). Reject NaN and infinity until the authoring contract defines their encoding;
  string values such as `"inf"`, `"nan"`, or hex floats can be considered then.
- Reject tensors above an inline element limit, initially 1,024 elements per tensor, until large-tensor references
  are defined. External `.npy` files are the expected extension.
- Keep the existing eligibility checks for custom verifiers, expected failures, repeated runs, custom session
  behavior, unsupported tensor types, and other unrepresentable cases.
- Replace scattered graph checks with a single allowlist: export only when the `OpTester` model matches, field by
  field, the model the generator would build from the emitted JSON, and reject everything else. Fields the generator
  normalizes (IR version, unrelated opset imports, graph and node names, doc strings) are ignored. Extend the
  allowlist together with the authoring format.
- Do not reject tests with excluded execution providers; applicability belongs in EP profiles. Report the excluded
  providers so the developer can carry them into profiles during migration.
- Keep output atomic and non-overwriting. No partial JSON document should remain after an export failure.
- Update exporter unit tests to inspect the authoring document, while verifying that ordinary `OpTester` execution
  and follow-up assertions remain unchanged.
- Add a shared golden authoring JSON file as a contract fixture between the exporter and the generator. It covers an
  initializer, signed zero, and `7.038531e-26` (a float32 whose shortest decimal text does not round-trip through a
  double), plus any format extensions added for the initial cases. The C++ exporter test exports the matching
  `OpTester` fixture and compares the parsed result with the golden file; a Python generator test generates cases
  from the golden file and checks exact float32 values. The golden file is a test fixture only and is never added to
  the CI case corpus.

**Exit:** supported fixtures produce valid, faithful authoring JSON; unsupported fixtures fail explicitly without
publishing partial output.

### 3. Remove CI's live export-to-replay path

- Remove the infrastructure workflow step that runs the exporter fixture and passes its output to the runner, and
  stop copying `onnxruntime_ep_op_conformance_export_test.exe` into the infrastructure bundle in the main build
  workflow.
- Remove the `--exported-cases` option and exporter-replay tests from `test_runner.py`.
- Remove export-directory environment handling that exists only to connect that workflow to the exporter.
- Keep focused exporter unit tests in source CI. They may invoke the exporter into a temporary location and inspect
  its JSON, but CI must not dynamically create the conformance corpus from that output or replay it as a CI case set.
- Point the standard CI generation step at the `cases/` directory instead of `cases/basic.json`, so newly checked-in
  definition files are generated and executed without workflow edits. Otherwise keep the normal case-generation
  and EP workflows unchanged.

**Exit:** infrastructure CI no longer depends on running C++ export to provide cases, and checked-in JSON remains
the only CI case source.

### 4. Document offline migration and readiness

- Update the developer guide with the offline procedure: export a case locally, review the JSON, generate runnable
  artifacts from it, compare behavior with the original C++ test, check in the JSON, and remove the C++ case only
  when applicable CI coverage is blocking.
- Explain the exporter’s initial supported subset and fail-closed behavior.
- Document the case-file convention: one definition file per operator under `cases/`, for example
  `cases/ai.onnx.Mul.json`. An exported case for a new operator becomes a new file; otherwise its case object is
  added to the existing operator file. The convention is not enforced by the generator.
- Update `EP_DEVELOPER_GUIDE.md` so runnable cases are described as generated from checked-in JSON only, not exported.
- Align the design, workstream, and readiness plan: the exporter is temporary migration tooling; no artifact-to-JSON
  converter is planned; no CI workflow dynamically exports cases.

**Exit:** documentation describes the same ownership transfer and CI source-of-truth as the implementation.

### 5. Add pilot cases

- Add the pilot cases, exported from these existing tests:

  | Case ID | Source test | Exercises |
  | --- | --- | --- |
  | `ai.onnx.Softmax.opset7.simple` | `SoftmaxOperator.Simple` | No authored attributes |
  | `ai.onnx.Softmax.opset7.axis2_3d` | `SoftmaxOperator.ThreeAndFourDimsLastAxis` | `int` attribute |
  | `ai.onnx.Softmax.opset7.axis3_4d` | `SoftmaxOperator.ThreeAndFourDimsLastAxis` | `int` attribute |
  | `ai.onnx.Transpose.opset7.perm_1_0` | `TransposeOpTest.TwoDim` | `ints` attribute |
  | `ai.onnx.Transpose.opset21.perm_1_0` | `TransposeOpTest.TwoDim` | `ints` attribute, newer opset |

- Add the format extensions above, each with generator support, exporter support, allowlist extension, golden-file
  coverage, and focused tests.
- Apply steps 1 through 4 of the offline case migration procedure below to each case and check in the resulting
  JSON under `cases/`. These tests create testers in helpers, so export by temporarily editing the helper locally to
  configure export with an ID derived from its parameters; the edit is not committed.
- Retain every original C++ test. Pilot cases are not migrated: the lanes that run the C++ tests do not yet run the
  conformance corpus, so deleting them would lose coverage.

**Exit:** each pilot case runs from checked-in JSON in the lanes currently running the conformance corpus, with
checks equivalent to its C++ test, while the original C++ test continues to run.

## Next step: migrate the pilot cases

Migration requires the conformance corpus to run blocking in every EP lane where the pilot's C++ tests run; that
enablement is phases R0 through R4 of the [migration readiness plan](migration_readiness_plan.md). Once those lanes
are enabled, migrate each pilot case by completing procedure step 5: confirm passing results on every applicable lane
and delete the C++ test in the same change. This can be done in the same pull request if lane enablement lands
there, or in a follow-up pull request.

### Pilot lane inventory

The pilot's C++ tests pass no provider exclusions, so `OpTester` runs them on every EP in the build that claims the
node. Support was checked against each EP's kernel registrations or op builders; whether a compiling EP actually
claims the node can still depend on its runtime or device and must be confirmed by the first CI run.

| EP | Softmax-7 (3 cases) | Transpose-7 and -21 | Lanes running the C++ tests | Readiness work |
| --- | --- | --- | --- | --- |
| CPU | Kernel | Kernels | Windows x64 Release (corpus enabled), Debug, ASan; Linux; macOS; Android emulator; iOS simulator; Wasm | R0 decides which variants count; Linux and macOS need R1; Android, iOS, and Wasm need R4 |
| CUDA | Kernel | Kernels | [Windows](../../../../.github/workflows/windows_cuda.yml), [Linux](../../../../.github/workflows/linux_cuda_ci.yml), no-cuDNN variants, and CUDA plugin lanes ([Windows](../../../../.github/workflows/windows_cuda_plugin.yml), [Linux](../../../../.github/workflows/linux_cuda_plugin_ci.yml)) | R1 for the Linux build/test split; profiles for built-in and plugin CUDA |
| DirectML | Kernel | Kernels | [Windows GPU](../../../../.github/workflows/windows_dml.yml) | Establish a passing run on the GPU lane |
| WebGPU | Kernel | Kernels | [Windows built-in and plugin](../../../../.github/workflows/windows_webgpu.yml), macOS | R1 for macOS; Linux test job is disabled; browser needs R4 |
| XNNPACK | Kernel, last axis only (all three cases) | Not supported | [Windows x64](../../../../.github/workflows/windows_x64_release_xnnpack.yml), macOS arm64 Debug, iOS simulator | R1 for macOS; iOS needs R4; Softmax only |
| QNN | Op builder; opset below 13 reshapes to 2D | Op builder | [Windows x64 shared and static](../../../../.github/workflows/windows_qnn_x64.yml); Android QNN on Azure Pipelines | Profile `backend_path`; static builds and Android need R4 |
| CoreML | Op builder; opset below 13 reshapes to 2D | Op builder | macOS (NeuralNetwork and ML Program formats) | Profiles for both formats; R1 for macOS; iOS lane not required |
| NNAPI | Op builder; opset below 13 reshapes to 2D | Op builder, rank 1 to 4 | [Android emulator full build](../../../../.github/workflows/android.yml) | Adapter and Android host (R4); minimal-build lane not required |
| TensorRT | ONNX parser | ONNX parser | [Windows](../../../../.github/workflows/windows_tensorrt.yml), [Linux](../../../../.github/workflows/linux_tensorrt_ci.yml) (TensorRT-only `OpTester` runs) | Open: whether built-in lanes are required |
| OpenVINO | Supported op | Supported op | [Windows](../../../../.github/workflows/windows_openvino.yml), [Linux](../../../../.github/workflows/linux_openvino_ci.yml), CPU device | Open: whether built-in lanes are required |

The example plugin EP lane also runs the C++ tests, but the example plugin claims only Mul, so it does not execute
the pilot's nodes.

## Offline case migration procedure

For each migration:

1. Select the concrete C++ test variant and stable case ID. Confirm that it is generic operator coverage rather than
   provider-specific or host-specific behavior.
2. Run the exporter locally on CPU and confirm the C++ test passes in that run; the exporter writes its JSON before
   the test's checks run, so discard output from a failing run. Inspect the JSON diff and confirm it reflects
   authored expected values and comparison policy, not values observed from executing an EP.
3. Generate runnable artifacts from the exported JSON and run the original C++ test and generated case. Audit
   assertions outside the exported data, including custom verifiers, fetch checks, guards, error expectations, and
   provider-dependent behavior. For each execution provider the C++ test excludes, add a profile exclusion for the
   case with a reason, or drop the exclusion if it is stale.
4. Check in the reviewed JSON definition under `cases/`, either as a new operator file or added to the existing one.
   CI exercises this checked-in definition through the normal generator and every applicable EP lane.
5. Delete the migrated C++ test in the same migration change only after equivalent blocking coverage is established.
   Until then, retain and run the C++ test; do not mark the case migrated.

## Validation for the exporter change

- Run the focused C++ exporter test target and confirm positive and negative JSON serialization cases pass, including
  the golden-file comparison.
- Run the generator unit tests, including compatibility checks for existing checked-in definitions and generation
  from the shared golden file.
- Manually run one exported fixture through the generator and runner during development to prove the offline flow.
- Confirm each pilot case exported from its real C++ test generates and passes in the lanes currently running the
  conformance corpus.
- Confirm infrastructure CI no longer passes exporter output through `--exported-cases`, while normal checked-in
  cases continue through generation and EP replay.

The manual end-to-end exporter-to-runner check validates the developer workflow; it is not a CI corpus-generation
step.
