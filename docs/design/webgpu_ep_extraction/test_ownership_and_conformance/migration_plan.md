# EP Op Conformance Migration Readiness Plan

Status: Proposed, and partly implemented. R1 (the EP op conformance library), R2 (the `onnxruntime_provider_test`
conformance host), and R5's exporter and pilot cases are done. R3 is in progress:

- Builds with unit tests generate the cases by default, so every lane that runs `onnxruntime_provider_test` runs them
  on its built-in EPs.
- The Windows WebGPU plugin lane runs them on the WebGPU plugin through the standalone runner.
- The pilot tests and the float32 variants of `MathOpTest.Mul_float` and `MathOpTest.Add_Broadcast_Axis` are
  migrated: their C++ tests are deleted. The float16 and bfloat16 checks of those two tests remain in C++, because the
  exporter doesn't support those types.

Part of the [test ownership and conformance workstream](test_ownership_and_conformance_workstream.md). See the
[EP op conformance design](ep_operator_conformance_design.md) for execution, comparison, and CI semantics.

## Purpose

Migrating a generic C++ `OpTester` test moves it to a JSON definition and deletes the C++ test in the same change, so
the two forms cannot drift. A test can be deleted only if its replacement runs in every CI lane where the C++ test
ran. This plan establishes that precondition up front: every EP with runtime test coverage in CI gets a blocking EP op
conformance path before migration begins in earnest. Each migration then becomes a per-test review rather than a
per-test infrastructure project.

## Scope

In scope:

- EPs whose tests execute at runtime in at least one CI lane, and those lanes.
- The EP op conformance library, conformance hosts, and workflow changes needed to run the cases in those lanes.
- Migration tooling needed before the first real migration.

Out of scope:

- Migrating tests, other than the pilot cases (see R5), which are migrated.
- EPs with no runtime test lane, which may adopt the suite later.
- Release publication of EP op conformance kits.

## Conformance hosts

A conformance host runs the cases through the **EP op conformance library**. The library loads and validates cases
and profiles, runs each case (skips, session settings, required-node assignment, execution, and comparison), and
builds the report. It is exception-free, so it also works in builds with C++ exceptions disabled. Hosts derive from
its `EpCaseRunner` and supply only session creation for their EP; each session reports node assignments and runs a
dataset. Two hosts exist:

- The **`onnxruntime_provider_test` conformance host** is a parameterized GoogleTest in `onnxruntime_provider_test`
  that runs the cases on built-in EPs. It creates sessions with the same `DefaultXxxExecutionProvider()` factories
  that `OpTester` uses, so EP configuration matches the C++ tests being replaced. It runs wherever
  `onnxruntime_provider_test` already runs, including Android, iOS, and Wasm, and in every build variant.
- The **standalone runner** runs plugin EPs only, through the public API. It replaces `onnxruntime_provider_test`'s
  dynamic plugin EP support for conformance. Built-in EPs, including CPU, use the `onnxruntime_provider_test`
  conformance host.

Browser and native static-linkage hosts are deferred (R4).

## EP lane inventory

Derived from checked-in workflow files. R0 re-verifies it against recent CI runs. Build-only lanes do not count. In the
Host column, `onnxruntime_provider_test` means the `onnxruntime_provider_test` conformance host.

| EP | Lanes executing tests today | Host | Readiness work |
| --- | --- | --- | --- |
| CPU | Windows, Linux, macOS, Android emulator, iOS simulator, Wasm | `onnxruntime_provider_test` | No-exception lanes (R4) |
| CUDA | Windows; Linux (build/test split); no-cuDNN variants; Windows and Linux CUDA plugin lanes | `onnxruntime_provider_test` for built-in lanes; runner for plugin lanes | Plugin lanes need a runner step with a CUDA plugin profile |
| TensorRT | Windows; Linux (build/test split) | `onnxruntime_provider_test` | TensorRT builds restrict `OpTester` to TensorRT only. Whether built-in TensorRT lanes are required is open; see open questions. |
| OpenVINO | Windows and Linux, CPU device | `onnxruntime_provider_test` | Whether built-in OpenVINO lanes are required is open; see open questions. |
| DirectML | Windows GPU | `onnxruntime_provider_test` | None |
| WebGPU | Windows (built-in and plugin), macOS arm64, browser | `onnxruntime_provider_test` for built-in lanes; runner for the plugin lane. The static plugin build does not run the cases on WebGPU: it shares the plugin's kernels, which the plugin lane tests | The Linux test job is disabled (build-only); decide whether to re-enable it. The browser needs R4. |
| XNNPACK | Windows x64, macOS arm64 Debug, iOS simulator | `onnxruntime_provider_test` | None |
| CoreML | macOS, iOS simulator | `onnxruntime_provider_test` | Both model formats, as `OpTester` runs them. The macOS desktop lanes provide CoreML coverage; the iOS simulator lane is not required. |
| NNAPI | Android x86_64 emulator (full and minimal builds) | `onnxruntime_provider_test` | The NNAPI minimal-build lane is not required. |

Not in scope: QNN (its workflow and build definitions no longer run in CI), Vitis AI and Azure (built or smoke-tested
only), and DNNL, CANN, MIGraphX, RKNPU, SNPE, and VSINPU (no CI lane found). `base_tester.cc` still tries some of
these, so R0 confirms no hidden lane exists.

## Pilot lane inventory

The migrated tests (R5) run in every lane where their C++ tests ran, and the C++ tests are deleted. Those tests
passed no EP exclusions in their float32 runs, so `OpTester` ran them on every EP in the build, and silently fell back
to CPU for nodes an EP did not take. Support was first checked against each EP's kernel registrations or op builders,
then confirmed in CI. EPs that don't run a case skip it in their built-in profile: XNNPACK skips Transpose, Add, and
Mul, and CoreML skips Transpose.

| EP | Softmax-7 (3 cases) | Transpose-7 and -21 | Add-7 and Mul-7 | Lanes running the C++ tests | Host and skips |
| --- | --- | --- | --- | --- | --- |
| CPU | Kernel | Kernels | Kernels | Windows x64 Release, Debug, ASan; Linux; macOS; Android emulator; iOS simulator; Wasm | `onnxruntime_provider_test` |
| CUDA | Kernel | Kernels | Kernels | [Windows](../../../../.github/workflows/windows_cuda.yml), [Linux](../../../../.github/workflows/linux_cuda_ci.yml), no-cuDNN variants, and CUDA plugin lanes ([Windows](../../../../.github/workflows/windows_cuda_plugin.yml), [Linux](../../../../.github/workflows/linux_cuda_plugin_ci.yml)) | `onnxruntime_provider_test` for built-in lanes; plugin lanes need the runner with a plugin profile |
| DirectML | Kernel | Kernels | Kernels | [Windows GPU](../../../../.github/workflows/windows_dml.yml) | `onnxruntime_provider_test` |
| WebGPU | Kernel | Kernels | Kernels | [Windows built-in and plugin](../../../../.github/workflows/windows_webgpu.yml), macOS | `onnxruntime_provider_test` for built-in lanes; runner for the plugin lane; the browser needs a JS host |
| XNNPACK | Kernel, last axis only (all three cases) | Not supported | Not supported | [Windows x64](../../../../.github/workflows/windows_x64_release_xnnpack.yml), macOS arm64 Debug, iOS simulator | `onnxruntime_provider_test`; skips Transpose, Add, and Mul |
| QNN | Op builder; opset below 13 reshapes to 2D | Op builder | Op builder | None: QNN workflows no longer run in CI | Not in scope |
| CoreML | Op builder; opset below 13 reshapes to 2D | Op builder, but partitions of only trivial ops such as Transpose are left to CPU | Op builder | macOS (NeuralNetwork and ML Program formats) | `onnxruntime_provider_test`, both formats; skips Transpose; iOS lane not required |
| NNAPI | Op builder; opset below 13 reshapes to 2D | Op builder, rank 1 to 4 | Op builder | [Android emulator full build](../../../../.github/workflows/android.yml) | `onnxruntime_provider_test`; minimal-build lane not required |
| TensorRT | ONNX parser | ONNX parser | ONNX parser | [Windows](../../../../.github/workflows/windows_tensorrt.yml), [Linux](../../../../.github/workflows/linux_tensorrt_ci.yml) (TensorRT-only `OpTester` runs) | `onnxruntime_provider_test`; open whether built-in lanes are required |
| OpenVINO | Supported op | Supported op | Supported ops | [Windows](../../../../.github/workflows/windows_openvino.yml), [Linux](../../../../.github/workflows/linux_openvino_ci.yml), CPU device | `onnxruntime_provider_test`; open whether built-in lanes are required |

The [Windows x64 CPU workflow](../../../../.github/workflows/windows_x64_release_build_x64_release.yml) also ran the
C++ tests on the example plugin EP, through `onnxruntime_provider_test`'s dynamic plugin EP support. The example plugin
claims only equal-shape float32 Mul, so of the migrated tests it ran only `MathOpTest.Mul_float`'s float32 runs. The
`onnxruntime_provider_test` conformance host doesn't run plugin EPs. Instead, the
[infrastructure workflow](../../../../.github/workflows/windows-ep-op-conformance-infrastructure.yml), which the same
workflow calls, runs `ai.onnx.Mul.opset7.float32_3x3` on the example plugin through the runner.

## Phases

R0 comes first. R1 precedes R2 and R3. R4 and R5 may proceed in parallel.

### R0: Inventory and decisions

- Confirm the inventory against recent CI runs. For each lane, record workflow, OS/arch, device, build variant
  (shared/static, Debug/Release, sanitizer, no-exceptions), and whether `OpTester` executes there.
- The goal is that migrated tests keep running in every build variant that runs them today, including Debug, ASan,
  x86, and no-cuDNN lanes, and no-exception CPU lanes once those run unit tests; dropping a variant needs explicit
  approval. Minimal builds are out of scope: they disable many operator tests.
- Decide where EP-specific comparison tolerances live. The design forbids tolerances in profiles, so tests that vary
  tolerance by EP need a case-level mechanism or another reviewed approach.
- Define the support-exclusion policy: who reviews skips, how reasons are recorded, and how stale skips are found.

**Exit:** inventory and decisions are recorded here and reviewed by the affected EP owners.

### R1: EP op conformance library

- Extract case loading and validation, comparison, the per-case protocol, and report generation from the runner into
  a library compiled by both the standalone runner project and ORT's unit-test build.
- Make the library exception-free: errors are returned as values, JSON is parsed without throwing, and file system
  calls use error-code overloads.
- Define the host interface: create a session for a case under the shared session settings (CPU fallback disabled,
  graph optimizations disabled), report node-to-EP assignment, and run a dataset. This is `EpCaseRunner`, whose
  private `CreateSession` hook hosts implement, and `CaseSession`.
- Reduce the runner to plugin EPs, removing its built-in EP paths. Its CPU EP baseline was later removed as well,
  since the `onnxruntime_provider_test` conformance host covers the CPU EP.

**Exit:** the runner uses the library and its existing tests pass; the library has focused unit tests. Building and
testing it with exceptions disabled is left to the no-exception lanes in R4.

### R2: `onnxruntime_provider_test` conformance host

- Add a parameterized GoogleTest to `onnxruntime_provider_test` over each built-in EP in the build and each generated
  case, with targets built on `OpTester`'s `DefaultXxxExecutionProvider()` factories.
- Make generated cases available in each build's test data, so existing test-data delivery reaches Android, iOS, and
  Wasm.
- Keep per-EP skip lists with reasons. An EP that does not claim a case's node needs an explicit skip; it is not
  silently ignored as in `OpTester`.

**Exit:** the host passes the cases for the CPU EP on Windows, with the same results as the runner.

Done:

- `onnxruntime_GENERATE_EP_OP_CONFORMANCE_TEST_CASES` controls generation. It fails configuration if Python lacks
  onnx or numpy, and generates the cases at build time into the test binary's `testdata/ep_op_conformance/cases`.
- With the option off, the host reports one skipped test. With it on, missing cases fail.
- Built-in profiles live under `onnxruntime/test/ep_op_conformance/profiles`. The build copies them next to the
  generated cases, replacing any earlier copy.
- On Windows x64 Release CPU, the host and the runner both pass all cases.

### R3: Lane enablement

Built-in lanes need only the generated cases and built-in profiles, since they already run
`onnxruntime_provider_test`.

`onnxruntime_GENERATE_EP_OP_CONFORMANCE_TEST_CASES` is on by default for builds with unit tests, because deleting a
migrated C++ test requires its cases in every lane that ran it. As a result:

- Every lane that builds the unit tests installs onnx and numpy, listed in
  `onnxruntime/test/ep_op_conformance/tools/requirements.txt`, before configuring.
- Lanes that build and test in separate jobs carry `testdata/ep_op_conformance` (the cases and built-in profiles) to
  the test job.
- An EP that fails a case gets a skip, with its reason, in its built-in profile, rather than turning generation off.

Builds that don't run the unit tests have two options:

- Packaging builds don't need the unit tests, and set `onnxruntime_BUILD_UNIT_TESTS=OFF`.
- Builds that compile the unit tests without running them can set
  `onnxruntime_GENERATE_EP_OP_CONFORMANCE_TEST_CASES=OFF`. The full and training Android AAR builds do this, because
  they publish test executables.

Some Azure packaging builds still build the unit tests without onnx installed, and need one of these changes (or the
packages) once they run with this default: the Linux C API packaging (including `c-api-linux-cpu.yml`), Node.js
packaging (including `nodejs-win-packaging-stage.yml`), the npm Wasm build (`linux-wasm-ci.yml`), and CUDA plugin
packaging.

Plugin lanes add a runner step with a plugin profile. They also build the shared ORT runtime that the runner loads, and
set `onnxruntime_BUILD_EP_OP_CONFORMANCE_TEST_RUNNER=ON`. The Windows WebGPU plugin lane
([windows_webgpu.yml](../../../../.github/workflows/windows_webgpu.yml)) is the first, with the profile
[`plugin-ep-webgpu/test/ep_op_conformance_profile.json`](../../../../plugin-ep-webgpu/test/ep_op_conformance_profile.json).
Its options match those ORT's WebGPU op tests use, for parity with the migrated tests, so the WebGPU EP's default
options are not tested through the runner.

Linux CI's x64 Release job and the macOS CPU Release job also build the runner and run its unit tests. The runner
integration tests and the standalone kit build run only on Windows so far.

Order of enablement:

1. CPU in all lanes and variants, including Android, iOS, and Wasm under Node.
2. CUDA, DirectML, WebGPU, XNNPACK, CoreML, and NNAPI built-in lanes.
3. Plugin lanes (CUDA and WebGPU plugins) through the runner, starting with the Windows WebGPU plugin lane; then retire
   `onnxruntime_provider_test`'s dynamic plugin EP support for conformance.
4. TensorRT and OpenVINO if required, and Linux WebGPU if its test job is re-enabled.

**Exit per lane:** all canonical cases execute blocking with retained results, verified target assignment, fallback
prohibition, and trigger routing.

### R4: Remaining hosts

- Browser WebGPU needs a JS host, coordinated with the Web/Wasm workstream.
- No-exception CPU lanes need CI that builds and runs `onnxruntime_provider_test` with exceptions disabled. Those
  lanes are also what validates that the EP op conformance library and `onnxruntime_provider_test` conformance host
  work without exceptions; no other build
  checks this. The standalone runner requires exceptions, but it can test a runtime built without them through the C
  API.

**Exit:** each remaining lane either runs the shared corpus blocking or has an approved, recorded coverage decision.

### R5: Migration tooling

- Change the temporary C++ exporter to write readable authoring JSON directly. Export is an offline developer tool:
  the developer reviews and checks in its output, and CI generates cases only from checked-in JSON. No artifact-to-JSON
  converter is planned, and CI does not dynamically export cases. The exporter and the offline migration procedure
  are described in
  [Converting existing C++ tests](../../../../onnxruntime/test/ep_op_conformance/README.md#converting-existing-c-tests).
- Extend the authoring format for the pilot family's needs: attributes, required dtypes, exact float round trips,
  non-finite value encoding, optional inputs, and large-tensor references as required.
- Add a case-ID filter and a documented single-case debug workflow to replace `--gtest_filter` usage.
- Document the per-test migration checklist, including the CI evidence required in a migration pull request.
- Choose a pilot operator family that runs on most in-scope EPs. The pilot is Softmax and Transpose: five cases
  exported from `SoftmaxOperator.Simple`, `SoftmaxOperator.ThreeAndFourDimsLastAxis`, and `TransposeOpTest.TwoDim`
  into `definitions/ai.onnx.Softmax.json` and `definitions/ai.onnx.Transpose.json`. Validate by exporting locally,
  checking in the JSON while keeping the C++ test, and confirming JSON generation and execution in EP CI; do not add a
  CI path that exports and replays. Done: once their applicable lanes ran the cases blocking, the pilot's C++ tests
  were deleted.

**Exit:** the pilot JSON is generated and passes on every enabled lane with checks equivalent to its C++ test, and
the pilot is migrated by deleting its C++ tests, ahead of the full readiness gate. Done.

## Migration readiness gate

Migration begins in earnest when:

- Every in-scope lane runs the shared corpus blocking (R3) or has an approved coverage decision (R4).
- Skip lists and profiles are reviewed, every skip has a reason, and the R0 tolerance and exclusion policies are in
  place.
- R5 tooling is complete and the pilot family passes.

The pilot cases are the exception: each may be migrated before the gate once every lane where its C++ test runs
executes the corpus blocking. This is the same per-test rule every migration follows; the gate only ensures that
rule is already satisfied for all lanes before broad migration starts.

After the gate, each migration pull request adds the JSON definitions, deletes the C++ tests, and shows passing
results on every applicable lane. Format or runner extensions needed by a family land before or with its migration.

## Risks

| Risk | Mitigation |
| --- | --- |
| Corpus cases fail on EPs that `OpTester` silently ran on CPU | Assignment checks surface this; record skips with their reasons instead of weakening checks |
| One EP's enablement stalls the gate | Enable in independent waves; track each lane separately |
| GPU and device runner capacity | Reuse existing test jobs rather than adding jobs |
| Generated cases must reach every lane's test data | Generate cases in the build so existing test-data delivery carries them |
| JSON format grows ad hoc | Extend only for a concrete family's needs, with focused tests |

## Open questions

- Can every build variant that runs migrated tests today keep running them, or do some need an approved exception?
- Are the built-in TensorRT and OpenVINO lanes required? Both run `OpTester` tests on every pull request today, so
  excluding them means deleting migrated C++ tests reduces their coverage. Both EPs also exist as plugin EPs, which
  could adopt the corpus instead; if so, record the reduction as an approved R0 decision.
- Where EP-specific tolerances live.
- How to check target assignment for layout-sensitive operators (Conv, pooling, and others) on EPs that prefer the
  NHWC layout, such as XNNPACK, NNAPI, QNN, and CUDA's NHWC variant. Settle this before the first such operator
  migrates. ORT's layout transformer replaces the case's node with one under a generated name (`node1` becomes
  `node1_token_0`), so the required-node check fails, and it inserts Transposes, which an EP without a Transpose kernel
  leaves to the CPU. Candidates are accepting the generated names, or requiring that every node is assigned to the
  target EP instead of naming required nodes; the inserted Transposes need a separate decision.
