---
name: code-review-webgpu
description: >-
  Review or implement native ONNX Runtime WebGPU EP changes. Include shared code only when a WebGPU
  consumer is affected. Skip unrelated changes and JSEP-only maintenance.
---

# Native WebGPU review

Pick the questions relevant to the diff. Trace the answers in the current source, generated shader, tests
and build configuration. Use the operator or API contract to decide what should happen. A checklist item
alone is never grounds for a finding.

For reviews, follow [code-review](../code-review/SKILL.md). Inspect existing evidence without installing
dependencies, building, running workloads or triggering CI. During implementation, use the questions to design
regression tests and follow the task's normal validation workflow.

## Which path actually runs?

- Trace the changed behavior from the model or public option to the selected provider, kernel and device.
  For shared changes, identify a concrete WebGPU caller, test or shipped artifact. Stop if none is affected.
- In browser builds, identify the implementation from the loaded artifact. The backend name `webgpu` is
  ambiguous. For a [JSEP](../../instructions/jsep-deprecated.instructions.md) kernel fix, check the native
  counterpart and flag a missing equivalent fix or regression test if it shares the defect.
- Can registration, capability checks or a graph rewrite admit a case the kernel cannot execute? Compare
  built-in and plugin paths. Check a rejected case as well as an accepted one, including CPU partition boundaries.
- For a fusion, compare the unfused graph with the actual replacement. Try an extra consumer, an optional
  output, an empty input slot or a dynamic shape. Preserve intermediate rounding and any observable state.

## Can a previous call change the answer?

- Pick two valid calls A and B that differ in a shape, layout or option. Compare their isolated results
  with A then B and B then A. Start each sequence cold and share the cache within it. Check both pending
  builds and completed pipelines.
- For a suspected collision, show that the calls can share the **complete key** yet require different WGSL,
  pipeline overrides, bindings or host uniform layouts. Another keyed field may already determine the difference.
  Distinguish a harmless text difference from a change that affects execution. Vary only a uniform value
  as a control for safe reuse.
- Check which tests exercise both variants with [cache validation](../../../docs/debugging/webgpu_shader_cache.md)
  enabled. Trace the diagnostic setting from the implementation to the CI job that actually runs the tests.
  Verbose shader logs can compare separate builds but miss cache hits. Identical WGSL alone cannot establish
  pipeline compatibility.
- For prepacked weights, compare the initializer path with dynamic weights and disabled prepacking.
  Check that queued work is submitted before first use even when the original initializer must stay alive.

## What happens at a boundary?

- Before narrowing model-derived sizes, pads or offsets, explicitly check the destination range and return
  a clear `Status` on failure. A checked cast can throw with exceptions enabled or terminate the process
  with exceptions disabled. Try the first out-of-range value and check intermediate products and signed differences.
- Follow tensor-derived indices through any permitted negative wrapping and bounds checks before access.
  Check both operands of WGSL `select`. Both are evaluated.
- Try an empty output, a reduction with empty input and nonempty output, a partial tile, and the first grid
  that exceeds a dispatch dimension. After reshaping and padding, can a lane wrap its index or touch invalid data?
- Can a tail lane exit before a barrier its peers reach? Guard the memory access and keep the lane at the
  barrier. A uniform exit of the entire workgroup can be valid. Check subgroup lane ownership using
  subgroup coordinates, including devices with a different subgroup size.
- Follow precision through partial results, storage and final casts. Try a large reduction, cancellation or
  tied scores. A small floating-point error can select a different index even when a tolerance check passes.

## Can this device bind and execute the work?

- Check enabled features and effective limits on the actual device, including caller-supplied devices.
  Adapter capabilities may be higher. Count workgroup bytes, invocations and bindings after tiling or fusion.
- Count storage segments per buffer owner, including optional outputs. Try a reduced binding limit with a
  tensor just over the boundary. Determine eligibility before modifying aliased outputs. Verify the fallback
  or check that rejection leaves the original state intact.
- Use the [tensor access helpers](../../../onnxruntime/core/providers/webgpu/wgsl_templates/README.md)
  for storage, including small tensors. Trace the view offset exactly once. Scalar/vector accessors can handle
  segmentation. For atomic and subgroup matrix pointers, check single-segment eligibility, 32-bit alignment
  and fallback. Atomic offsets count 32-bit words. Subgroup matrix offsets count storage elements.
  Check stride and tile bounds.
- For two bindings of one buffer, compare effective byte ranges including dynamic offsets and whole-buffer
  sizes. Overlap is invalid if either binding is writable. Disjoint writable segments are valid.

## Who owns the work until it finishes?

- Trace allocation, clear, upload, dispatch, copy and reuse in queue order. Can an independent session or
  streamless operation observe stale data, flush another recording or recycle a buffer still in flight?
- Check the [plugin concurrency contract](../../../onnxruntime/core/providers/webgpu/ep/README.md) for the
  host and mode under review. Separate same-session runs from independent sessions. A recording lock alone
  cannot protect caller-owned storage or a graph-private pool.
- Compare ordinary execution with capture, replay and recapture. Are clears and copies recorded? Can a failed
  capture publish a partial graph? Check retry and release while buffers are still referenced.
- Trace callbacks through failed waits, device loss and teardown. A failed wait may leave a callback pending.
  Check result lifetime, exception containment and whether completion needs a lock held by the waiter.

## What would demonstrate the change?

- Verify node assignment, actual shader variant, per-provider skips and outputs. A shared test can pass on
  another provider while WebGPU skips FP16. Use distinguishable values across rows, vector tails and groups.
- For a Dawn roll or plugin change, follow the affected API or dependency through compilation, linking and
  the shipped artifact. Check the host and backend that consume it. A successful build cannot prove loading,
  shader compilation or execution on another configuration.
- For performance claims, compare the same device, shapes, options and cache state. Separate initialization,
  transfers and steady execution. With GPU-resident outputs, identify what waits for queue completion.
  Otherwise the reported time may measure submission alone.

When a check reveals a defect, give the smallest triggering case and explain its impact using the code or
test results. If evidence is missing, say which observation would resolve the uncertainty.

When maintaining this skill, keep questions that expose recurring mistakes. Put reproducible cases in tests
and leave changing implementation details and commands in their owning source or documentation.
