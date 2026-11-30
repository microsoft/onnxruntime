# EP Op Conformance Migration Readiness Plan

Status: Proposed. Beyond the existing Windows x64 CPU integration, only R5's exporter-to-JSON tooling and pilot cases
are implemented.

Part of the [test ownership and conformance workstream](test_ownership_and_conformance_workstream.md). See the
[EP op conformance design](ep_operator_conformance_design.md) for execution, comparison, and CI semantics.

## Purpose

Migrating a generic C++ `OpTester` test moves it to a canonical JSON definition and deletes the C++ test in the same
change, so the two forms cannot drift. A test can be deleted only if its replacement runs in every CI lane where the
C++ test ran. This plan establishes that precondition up front: every EP with runtime test coverage in CI gets a
blocking EP op conformance path before migration begins in earnest. Each migration then becomes a per-test review
rather than a per-test infrastructure project.

## Scope

In scope:

- EPs whose tests execute at runtime in at least one CI lane, and those lanes.
- Runner, profile, adapter, and workflow changes needed to execute the shared corpus in those lanes.
- Migration tooling needed before the first real migration.

Out of scope:

- Migrating tests, other than the pilot cases (see R5). Pilot cases are validated first with their C++ tests
  retained, then migrated once every lane where those C++ tests run executes the corpus blocking.
- EPs with no runtime test lane, which may adopt conformance later.
- Release publication of source kits or case archives.

## EP lane inventory

Derived from checked-in workflow files. R0 re-verifies it against recent CI runs. Build-only lanes do not count.

| EP | Lanes executing tests today | Runner setup path | Readiness work |
| --- | --- | --- | --- |
| CPU | Windows, Linux, macOS, Android emulator, iOS simulator, Wasm | Implicit | Windows x64 is enabled. Other desktop OSes need R1; mobile and Wasm need R4. |
| CUDA | Windows; Linux (build/test split); Windows and Linux CUDA plugin lanes | `AppendExecutionProvider_CUDA_V2` | Verify on GPU lanes; carry runner and cases across the Linux build/test split. |
| TensorRT | Windows; Linux (build/test split) | None | Add a `AppendExecutionProvider_TensorRT_V2` adapter. TensorRT builds restrict `OpTester` to TensorRT only. Whether built-in TensorRT lanes are required is open; see open questions. |
| OpenVINO | Windows and Linux, CPU device | Generic append | Validate options and device selection on existing lanes. Whether built-in OpenVINO lanes are required is open; see open questions. |
| DirectML | Windows GPU | `OrtSessionOptionsAppendExecutionProvider_DML` | Local setup failed without a display adapter; establish a passing run on the GPU lane. |
| QNN | Windows x64 static and shared; Android QNN on Azure Pipelines | Generic append | Profile sets `backend_path` (CPU backend by default, HTP where tests use it). Static builds need a shared-library equivalent or R4. |
| WebGPU | Windows (built-in and plugin), macOS arm64, browser | Generic append or plugin | Enable Windows and macOS. Linux test job is disabled (build-only); decide whether to re-enable it. Browser needs R4. |
| XNNPACK | Windows x64, macOS arm64 Debug, iOS simulator | Generic append | Desktop lanes need R1; iOS needs R4. |
| CoreML | macOS, iOS simulator | Generic append | Profiles select compute units and model format matching existing tests (CPUOnly, plus ML Program). The macOS desktop lanes provide CoreML coverage; the iOS simulator lane is not required. |
| NNAPI | Android x86_64 emulator (full and minimal builds) | None | Add an adapter for the NNAPI append entry point; needs Android host support (R4) for the full-build lane. The NNAPI minimal-build lane is not required. |

The generic append path is `SessionOptionsAppendExecutionProvider`, which accepts canonical EP names for QNN, OpenVINO,
XNNPACK, WebGPU, and CoreML. It is implemented in the runner but untested on real lanes for these EPs.

Not in scope: Vitis AI and Azure (built or smoke-tested only), and DNNL, CANN, MIGraphX, RKNPU, SNPE, and VSINPU (no
CI lane found). `base_tester.cc` still tries some of these, so R0 confirms no hidden lane exists.

## Phases

R0 comes first. R1 through R3 are sequential for each EP but independent across EPs. R4 and R5 may proceed in parallel
with R1 through R3.

### R0: Inventory and decisions

- Confirm the inventory against recent CI runs. For each lane, record workflow, OS/arch, device, build variant
  (shared/static, Debug/Release, sanitizer, minimal, no-exceptions), and whether `OpTester` executes there.
- Decide which build variants count as applicable lanes. For example, decide whether ASan, Debug, minimal, and
  no-exception CPU lanes must run replacements, or whether dropping them needs explicit approval.
- Choose the host approach for each lane the native runner cannot serve (see R4).
- Decide where EP-specific comparison tolerances live. The design forbids tolerances in profiles, so tests that vary
  tolerance by EP need a case-level mechanism or another reviewed approach.
- Define the support-exclusion policy: who reviews profile skips, how reasons are recorded, and how stale skips are
  found.

**Exit:** inventory and decisions are recorded here and reviewed by the affected EP owners.

### R1: Runner and workflow portability

- Build the runner as part of the main build on Linux and macOS, including containerized Linux builds.
- Generalize the [provider workflow](../../../../.github/workflows/windows-ep-op-conformance.yml), or add OS-specific
  siblings, so any EP workflow can pass the runner, runtime, cases, profile, and source commit, and retain reports.
- Carry the runner and generated cases as artifacts across build/test job splits, such as Linux CUDA and TensorRT.
- Make sure each enabled lane produces the shared ORT library that the runner loads.
- Route corpus, generator, runner, profile, and relevant public API changes to all enabled lanes through workflow
  triggers.

**Exit:** CPU conformance runs blocking on at least one Windows, Linux, and macOS lane.

### R2: Provider setup and profiles

- Add adapters only where the generic append path does not apply: TensorRT and NNAPI. Verify the generic path for
  QNN, OpenVINO, XNNPACK, WebGPU, and CoreML on real devices.
- Add a profile for each EP and lane configuration, with options matching that lane's `OpTester` defaults.
- Start every profile with no skips. Add a skip only for a case that fails on that EP, with a reason. A skip must not
  hide a runner or harness defect.
- Add focused runner tests for each new adapter's option validation and failure modes.

**Exit:** each in-scope EP has a reviewed profile and passes the shared corpus with verified target assignment and no
CPU fallback on a machine with the real device.

### R3: Desktop lane enablement

Enable blocking execution in the existing EP workflows, in waves so that one EP's failures do not stall others:

1. CPU on Linux and macOS; CUDA on Windows and Linux; DirectML.
2. TensorRT, OpenVINO, QNN, WebGPU on Windows and macOS, desktop XNNPACK, macOS CoreML, and the CUDA plugin lanes.
3. Any additional build variants chosen in R0, and Linux WebGPU if its test job is re-enabled.

**Exit per lane:** all canonical cases execute blocking with retained reports, verified target assignment, fallback
prohibition, and trigger routing.

### R4: Lanes outside the native runner

The runner needs C++ exceptions, dynamic library loading, and full ONNX model loading. These lanes need another host
or an approved coverage decision:

| Lane | Candidate approaches |
| --- | --- |
| Android emulator (CPU, NNAPI, QNN) | Cross-compile the runner and run it through `adb`; or replay cases through a GoogleTest adapter in an existing test binary |
| iOS simulator (CPU, XNNPACK) | GoogleTest adapter in the existing test app; or a simulator-hosted runner. CoreML is covered on macOS desktop. |
| No-exception and minimal builds | GoogleTest adapter, with ORT-format conversion for minimal builds; or an approved coverage reduction |
| Wasm and browser (CPU, WebGPU) | Separate Wasm/browser host, coordinated with the Web/Wasm workstream |

A GoogleTest adapter would replay the same generated artifacts through the shared comparator. It must not become a
second corpus or validator.

**Exit:** each lane either runs the shared corpus blocking or has an approved, recorded coverage decision.

### R5: Migration tooling

- Change the temporary C++ exporter to write readable authoring JSON directly. Export is an offline developer tool:
  the developer reviews and checks in its output, and CI generates cases only from checked-in JSON. No artifact-to-JSON
  converter is planned, and CI does not dynamically export cases. See the
  [exporter-to-JSON plan](cpp_exporter_json_plan.md) for the one-PR commit sequence and offline migration procedure.
- Extend the authoring format for the pilot family's needs: attributes, required dtypes, exact float round trips,
  non-finite value encoding, optional inputs, and large-tensor references as required.
- Add a case-ID filter and a documented single-case debug workflow to replace `--gtest_filter` usage.
- Document the per-test migration checklist, including the CI evidence required in a migration pull request.
- Choose a pilot operator family that runs on most in-scope EPs. The pilot is Softmax and Transpose: five cases
  exported from `SoftmaxOperator.Simple`, `SoftmaxOperator.ThreeAndFourDimsLastAxis`, and `TransposeOpTest.TwoDim`
  into `cases/ai.onnx.Softmax.json` and `cases/ai.onnx.Transpose.json`. Validate by exporting locally, checking in the JSON
  while retaining the C++ test, and confirming standard JSON generation and EP CI execution; do not add a CI
  export-to-replay path. Pilot cases with retained C++ tests are not migrated. Once their applicable lanes run the
  corpus blocking, the first migration deletes the pilot's C++ tests.

**Exit:** the pilot JSON is generated and passes on every enabled lane with checks equivalent to its C++ test. The
original C++ test remains active until every lane where it runs executes the corpus blocking; the pilot is then
migrated by deleting it, ahead of the full readiness gate.

## Migration readiness gate

Migration begins in earnest when:

- Every in-scope lane runs the shared corpus blocking (R3) or has an approved R4 decision.
- Profiles are reviewed, every skip has a reason, and the R0 tolerance and exclusion policies are in place.
- R5 tooling is complete and the pilot family passes.

The pilot cases are the exception: each may be migrated before the gate once every lane where its C++ test runs
executes the corpus blocking. This is the same per-test rule every migration follows; the gate only ensures that
rule is already satisfied for all lanes before broad migration starts.

After the gate, each migration pull request adds the JSON definitions, deletes the C++ tests, and shows passing
results on every applicable lane. Format or runner extensions needed by a family land before or with its migration.

## Risks

| Risk | Mitigation |
| --- | --- |
| Corpus cases fail on EPs that `OpTester` silently ran on CPU | Assignment checks surface this; record reasoned skips instead of weakening checks |
| One EP's enablement stalls the gate | Enable in independent waves; track each lane separately |
| GPU and device runner capacity | Reuse existing test jobs rather than adding jobs |
| Mobile, minimal, and Wasm hosts take longest | Start R0 decisions early and run R4 in parallel |
| JSON format grows ad hoc | Extend only for a concrete family's needs, with focused tests |

## Open questions

- Which build variants are applicable lanes (R0)?
- Are the built-in TensorRT and OpenVINO lanes required? Both run `OpTester` tests on every pull request today, so
  excluding them means deleting migrated C++ tests reduces their coverage. Both EPs also exist as plugin EPs, which
  could adopt the corpus instead; if so, record the reduction as an approved R0 decision.
- Which R4 approach is used for each mobile, minimal, and Wasm lane?
- Where EP-specific tolerances live.
- Whether `package_cases.py` is needed before release publication.
