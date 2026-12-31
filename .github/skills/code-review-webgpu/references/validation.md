# Test and performance evidence

**Owns:** Shared review steps for test coverage, existing CI evidence, shader-key
validation evidence, and performance claims. This is not a subsystem category.
**Update when:** Test tools/routing, CI coverage, or measurement methods change.
Read relevant sections for every WebGPU behavior/build review. Do not configure,
build, install dependencies, run workloads/commands below, or dispatch CI.
CI bots execute validation; reviewers assess its evidence and record gaps.

## Select tests that execute the change

Match the test to the changed contract. Require WebGPU assignment and execution
for each new shader variant. For packaging, options, tooling or callbacks, check
the affected artifact or interface directly. Cover applicable f16/f32, vector
and scalar paths, supported ranks, broadcasts, empty tensors and indexing limits.

- A shared `OpTester` pass can come from another EP even when WebGPU skipped
  unsupported FP16. Check `BaseTester` provider selection, exclusions, per-EP
  skips and nonzero execution counts. Require a reason for excluding
  `kWebGpuExecutionProvider` and error analysis for tolerance changes,
  especially relaxed f32 comparisons.
- For [shared conformance cases](../../../../onnxruntime/test/ep_op_conformance/README.md),
  check required node assignment, comparison results and skips in the affected
  host. Compare built-in coverage with the cases selected by the
  [plugin profile](../../../../plugin-ep-webgpu/test/ep_op_conformance_profile.json).
- Acquire provider/capabilities **before** constructing `OpTester`. `GTEST_SKIP()`
  returns only from its function; helper skips after construction can leave an
  unrun tester that traps in Debug. Disable CPU fallback for isolated WebGPU
  regressions. For partition tests verify the expected EP for each relevant node.
- Provider availability does not prove f16/subgroup-matrix support. Guard native
  probes/includes in plugin adapter builds and use supported capability APIs.
  Choose nonzero, distinguishable data exposing row/head/component/stride/order errors.
- Cache tests need both orders in one context, controlled cold/warm state and
  earlier-session lifetimes. Tiled tests must check output from every new wave,
  BK choice, and tail, including active lanes.
- Prefer test-only storage limits to huge allocations for segmentation coverage.
  Count every segmented binding; gate optional-output cases on device limits
  before constructing `OpTester`, retaining cases supported by minimum limits.
- Test moves/extraction must preserve provider setup, fallbacks/options,
  tolerances, guards, fixtures, and source registration. Check consumers before
  deleting generators/binaries; review other providers for shared tests.
  Relocation alone adds no coverage.

## Coverage and claims

- Assess source, tests, and existing CI evidence; record unverified requirements
  for CI/author follow-up. Intentionally manual tests do not require new
  CI wiring unless the repository contract or changed behavior requires it.
- Inspect current jobs' hardware/backend/workload; separate compilation,
  software adapters, and hardware runs. Vendor changes need that hardware's
  results or an explicit gap.
- Check CI configuration against `ort-build`/`ort-test` and checkout instructions.
  CPU fallback or another branch's binary is not WebGPU evidence; build-only
  proves compilation.
- Local and hosted reviews inspect tests/CI without launching validation. Name unavailable
  GPU/backend/dependencies and the needed check. Distinguish missing tests from
  tests present but unexecuted; source inspection proves no runtime result.
- For Linux software-adapter evidence, consult `webgpu-local-testing` only for
  lavapipe's scope/limits; its build/run workflow is outside review, and its
  results do not establish hardware/vendor coverage.

## Shader generation and cache keys

For code generation or key changes, inspect [CI](../../../../.github/workflows/webgpu_shader_validation.yml)
or author evidence for the reviewed revision. Check which variants actually ran.

- **Cache reuse.** Look for [`ORT_WEBGPU_EP_VALIDATE_SHADER_CACHE=1`](../../../../docs/debugging/webgpu_shader_cache.md)
  before the first session and both variants in one `ProgramManager` lifetime.
  This compares regenerated WGSL, pipeline overrides, bindings and host uniform
  layouts on pending and completed hits. It is independent of `validationMode`.
  Replay alone does not regenerate shaders. Check numerical results separately.
- **Separate builds.** A fresh `ORT_WEBGPU_EP_SHADER_DUMP_FILE` from affected
  provider tests goes to `node .github/actions/webgpu-validate-shader-key/validate-shader-key.js`
  on stdin from the repository root. Verify exit status and nonempty records.
  It compares WGSL for the same configuration and key across builds, including
  independent contexts. It misses cache hits and override-only or layout-only
  differences. A clean dump cannot rule out a collision.

For WebGPU errors, evidence should use `validationMode`
(`ep.webgpuexecutionprovider.validationMode`) set to `full`; inspect effective
defaults/options in `WebGpuContextConfig` and public parsers. Template-generator
changes need results from `python tools/python/wgsl_template/test/run_tests.py`.

## Performance evidence

- Claims need before/after model/shapes/dtype, GPU/backend/driver, options/build,
  warmup/repetitions/method (`docs/PR_Guidelines.md`). Separate initialization/
  prepack/compile, steady runs, and replay; control partitions, CPU fallback,
  transfers, and cold/warm caches.
- For GPU-resident I/O binding, identify what waits for the owning queue to
  finish. Trace `SynchronizeOutputs` through the provider's `Sync` implementation.
  A successful no-op can measure submission alone. Report readback costs and
  GPU timestamps separately. Disable shader-cache diagnostics for timing.
- Tie regression concerns to per-run compilation, readback/copies, lost
  vectorization, padded waves, or retained memory. Less theoretical work does
  not prove lower latency.
