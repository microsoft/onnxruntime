# Migrating C++ Tests to EP Op Conformance Cases

Migrating a generic C++ `OpTester` test moves it to a case definition and deletes the C++ test in the same pull
request. The case must preserve the test's execution and assertions on every EP and in every CI lane where the test
runs. Keeping the C++ test, or a copy of it, means the test is not migrated.

## Exporting a test

The ORT-private exporter converts an existing `OpTester` test into a JSON definition, once. It is an offline
developer tool: export locally, review the JSON, and check it in. CI never runs the exporter; it generates
cases only from checked-in definitions.

Enable export for one tester by calling `ConfigEpOpConformanceExport(json_path, id)` before running it, for example in
`MathOpTest.Sub_float`:

```c++
OpTester test("Sub");  // ONNX opset 7, OpTester's default
test.ConfigEpOpConformanceExport("sub_float.json", "ai.onnx.Sub.opset7.float32_3x3");
```

The exporter writes a definition file with one case, with the stable case `id`, to a new file at `json_path`, recording
the Google Test suite and test names as `migrated_from`. A relative `json_path` is resolved against the test's working
directory. It captures the model, inputs, authored expected outputs, and comparison policy, and writes the file only
if the test has not failed after its run; normal inference and follow-up assertions continue. It never overwrites an
existing file. If the test excludes or restricts execution providers, the exporter reports them on stderr.

## Supported subset

Export accepts a test only when its model is exactly what the generator rebuilds from the emitted JSON:

- One node in one domain. Attributes the test sets with `AddAttribute` are exported, including ones equal to the
  default; `int` and `ints` are supported. Every other attribute must equal the operator schema's default.
- Node inputs and outputs matching the authored inputs and outputs in order, with no missing optional inputs.
- Float32 tensors with concrete declared shapes matching the data; no symbolic or undeclared dimensions.
- Initializer inputs stored only as initializers; other inputs as graph inputs.
- Finite values and at most 1,024 elements per tensor.
- One comparison policy shared by all outputs. Only tolerances the test set are written; unset ones are omitted and
  take the generator's defaults, which match `OpTester`'s inference defaults. `AddOutput` treats a `0.0f` tolerance
  argument as unset; use `SetOutputAbsErr`/`SetOutputRelErr` for an exact 0. Export from `ENABLE_TRAINING` builds,
  whose defaults differ, is rejected.
- One run with the standard verifier and baseline session, run, and resolve options.
- A case ID starting with `<domain>.<operator>.opset<version>.` for the exported node and opset. `OpTester` defaults
  to ONNX opset 7 when a test does not pass one, so check the reported prefix.

Anything else is rejected instead of being dropped or approximated: custom verifiers, expected failures, disabled or
sorted verification, repeated runs, custom registries or options, and unsupported graph, attribute, or value forms.
The supported subset is expected to grow as migration proceeds. Other attribute types, dtypes, and model forms are
added to the exporter, the generator, and the [case definition format](DEFINITION_FORMAT.md) together with the
first case that needs them, each with focused tests. A test that cannot be exported is blocked until support is
added; it is not excluded from migration.

## Migration procedure

1. Select the concrete C++ test variant and a case ID. Keep IDs stable when tests are reordered or added. Confirm
   it is generic operator coverage rather than provider-specific or host-specific behavior; split a test that mixes
   the two, and migrate only the generic part.
   Likewise, a test that also checks data types the exporter does not support keeps those checks, as
   `MathOpTest.Mul_float16` and `MathOpTest.Mul_bfloat16` do for the float32 case migrated from `MathOpTest.Mul_float`.
2. Add the export call locally and run the test on CPU; the exporter writes the JSON only if the test passes. Remove
   the export call afterwards.
   Review the JSON: it must reflect authored expected values and comparison policy, not observed EP outputs.
3. Add the exported case object, from the `cases` array of the exported file, to its operator's definition file. Run
   the generated case on the built-in EPs with `onnxruntime_provider_test`, alongside the original C++ test. Audit
   assertions outside the exported data, such as custom checks on fetched outputs, guards, error expectations, and
   provider-dependent behavior. For each provider the C++ test excludes, add a profile exclusion for the case, with its
   reason, or drop a stale exclusion.
4. Check in the definition file and delete the C++ test in the same pull request. CI generates the cases from every
   file in `definitions/` and runs them in each enabled EP lane.
5. Confirm in the pull request's CI that the cases run, blocking, in every lane and on every EP where the C++ test ran
   (see [Checking EP coverage](#checking-ep-coverage)), and record that evidence in the pull request. A test that runs
   in a lane that doesn't run the cases yet can't be migrated.

For example, with the export call above added to `MathOpTest.Sub_float`, rebuild and run the test to export it:

```shell
python tools/ci_build/build.py --config Release --build_dir build --build --parallel --targets onnxruntime_provider_test
# From the directory with ORT's binaries:
./onnxruntime_provider_test '--gtest_filter=MathOpTest.Sub_float'
```

After adding the exported case to its definition file, rebuild to regenerate the cases, then run the case:

```shell
python tools/ci_build/build.py --config Release --build_dir build --build --parallel --targets onnxruntime_provider_test
# From the directory with ORT's binaries:
./onnxruntime_provider_test '--gtest_filter=EpOpConformanceTest.*ai_onnx_Sub_opset7_float32_3x3'
```

Exported data does not capture arbitrary follow-up C++ assertions. The
[comparison contract](TEST_CONTRACTS.md#execution-and-comparison) also identifies the legacy infinity-comparison
behavior that portable replay does not retain.

## Checking EP coverage

Decide which EPs and lanes a test applies to from where its nodes actually ran, not from a passing test, which may
have bypassed the EP. `OpTester` runs a test that passes no EP exclusions on every EP in the build, and silently skips
an EP or falls back to CPU where the EP doesn't take a node. Check each EP's kernel registrations or op builders
first, then confirm in CI. A run on CPU only, or with the node optimized away, skipped, or failing, doesn't count.

An EP that doesn't support a case skips it in its profile, with a reason. The
[Windows x64 CPU workflow](../../../../.github/workflows/windows_x64_release_build_x64_release.yml) also runs the C++
tests on the example plugin EP, which the `onnxruntime_provider_test` conformance host doesn't run. Add cases for
tests that ran there to the example plugin step of the
[infrastructure workflow](../../../../.github/workflows/windows-ep-op-conformance-infrastructure.yml), which runs them
through the runner.

## Reviewing a migration

Check that:

- Every parameter and loop variant of the C++ test has a corresponding case.
- Every assertion is preserved, including checks made after `Run()` or `GetFetches()` that the exporter does not
  capture.
- Session and run settings, data types, shapes, attributes, and initializer roles match.
- Expected errors and lifecycle behavior are preserved. The suite doesn't support them yet, so tests that check them
  can't be migrated until it does.
- The case runs, blocking, in every lane and on every EP where the C++ test ran, with its nodes assigned to that EP.
  A pass on CPU only, or with the node optimized away, skipped, or run on another EP, does not count.
- Each profile skip added for the case has a reason, and the EP doesn't support the case.
- Provider-specific or host-specific assertions have a recorded owner.

To reproduce a C++ test's applicability and execution, record its source revision, build configuration, test filter,
random seed, runtime, device, and CI lane.

A required assertion that the suite cannot represent blocks the migration. Extend the suite instead of weakening or
skipping the check.
