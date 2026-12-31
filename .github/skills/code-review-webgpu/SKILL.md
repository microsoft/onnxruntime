---
name: code-review-webgpu
description: Review and implement native ONNX Runtime WebGPU EP changes, including shaders, execution, plugin and build integration. Use for direct WebGPU changes or affected shared consumers, including native defects exposed by JSEP fixes. Skip unrelated changes and JSEP-only maintenance.
---

# Native WebGPU EP review

Derived from [Devang Patel's contribution](https://github.com/microsoft/onnxruntime/commit/4453ec99843d2561e1f99071525db8a2c5ce48eb).

## Scope gate

Identify the affected native WebGPU behavior, caller, build input, test or
shipped artifact. This includes the plugin and native EP compiled to WebAssembly.
For shared code, trace a concrete effect before opening references. Stop here
for unrelated CPU/CUDA changes, optimizers excluding WebGPU, or a passing
mention in a shared file. In mixed PRs apply these checks only to WebGPU effects.

The JavaScript backend name `webgpu` can also mean deprecated JSEP. Check the
build, import and WASM artifact. Follow the [JSEP policy](../../instructions/jsep-deprecated.instructions.md)
and [deprecation notice](../../../docs/JSEP_Deprecation.md). For a JSEP kernel
fix, inspect the native counterpart. If it shares the defect, apply the native
checks and flag a missing equivalent fix or regression test. Otherwise skip
native references for JSEP-only work.

For **review**, follow [code-review](../code-review/SKILL.md). Inspect the base
and changed functions in full, controlling code, callers, tests and available
CI results. Reviewers do not configure or build ORT/Dawn, install dependencies,
run tests or validation workloads, or dispatch CI. Commands below describe
evidence to inspect. CI bots execute validation.

For **implementation**, use the same technical checks and follow the task's
authorized build and test workflow.

## Select the checks

Read the relevant sections of **every affected category**. Keep host code and
WGSL for one computation together. Check callers against unchanged APIs and
expand the selection if the change affects another contract.

| Category | When to read | Reference |
| --- | --- | --- |
| Operators and computation | Schema, host inputs and shapes, registration, native/plugin acceptance, WGSL and templates, dispatch, barriers, cache keys, numerics, layouts, prepacking, fusion or partitioning | [Computation](references/computation.md) |
| Execution and memory | Submission, threads, callbacks, allocation, transfers, external data, capture or replay, cache lifetime, profiling or traces | [Execution](references/execution.md) |
| Platform support and release | Options, devices, features and hardware restrictions, host/plugin API or ABI, native/WASM integration, Dawn or DXC rolls, patches, manifests, builds, packages or release tools | [Platform](references/platform.md) |

For example, a prepack change can affect both layout math and when GPU work
is submitted. A cache key determines which pipeline to use. Cache ownership
and synchronization determine when it is safe to reuse it.

Also check [test and performance evidence](references/validation.md) for
WebGPU behavior and builds. Check shader validation for code generation or
key changes and measurements for performance claims. Test-only changes can
use these shared steps alone when no implementation contract needs inspection.

## Complete the review

Account for each category as checked, inapplicable or unverified. Keep the
report focused on findings and material gaps. Identify inaccessible references,
unverified targets and the specific evidence that would settle each gap.

- Follow the generic finding format. For kernel defects include the relevant
  dtype, rank, shape, component count, feature or option. For integration
  defects identify the failing target and configuration.
- Treat wrong results (including incorrect cache reuse), out-of-bounds access,
  crashes, hangs, supported-backend validation errors, broken builds and missing
  regression coverage for changed behavior as blocking. Distinguish missing
  tests from missing run evidence.
- Tie performance concerns to a mechanism such as per-run compilation,
  readback or lost vectorization. Require measurable churn for redundant keys.
- Separate regressions from pre-existing defects.

When updating this skill, follow [the maintenance guidance](../../../docs/Agent_Coding_Guidance.md#keeping-subsystem-guidance-selective-and-complete).
