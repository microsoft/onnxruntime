# Operators and computation

**Owns:** What models/operators WebGPU accepts and what values it computes:
host validation, registration, WGSL, cache keys, numerics, layouts, and graph changes.
**Update when:** Operator support, algorithms, shader generation, or graph rewrites change.
Scheduling/resource lifetime belongs to [execution](execution.md); device negotiation,
ABI and artifacts belong to [platform support and release](platform.md).

## Author a new native kernel

1. Establish schema/reference semantics: domain/opset, attributes/defaults,
   optional inputs, host placement, types/ranks/layouts, and output shape.
   Similar CPU/JSEP names do not prove equivalence. Leave unsupported cases
   on another provider rather than over-registering support.
2. Reuse matching native helpers. Standard/contrib sources belong under
   `onnxruntime/core/providers/webgpu` / `onnxruntime/contrib_ops/webgpu`.
   Shader kernels use `WebGpuKernel::ComputeInternal` and
   `Program`/`GenerateShaderCode`; keep invocation data local. Follow the
   [template workflow](../../../../onnxruntime/core/providers/webgpu/wgsl_templates/README.md),
   without editing generated headers. View/copy kernels may reuse context paths.
3. Trace the stages below. Allocate/run through the context; apply
   [capture/ownership](execution.md#graph-capture), [shader](#dispatch-and-wgsl), and
   [feature eligibility](platform.md#devices-and-options) checks as applicable.
   Runtime values use inputs/uniforms; code specializations need cache identity.
   Retain fallbacks for optional fast paths.
4. Complete [registration](#registration) and separately gated
   capability/optimizer predicates. Check [source and template discovery](platform.md#build-and-artifact-checks)
   for affected built-in, shared/static plugin, and WASM targets.
5. Add [validation](validation.md) for the advertised contract and specializations:
   malformed inputs, scalars/empty tensors, tails, broadcasts, dtype/opset
   boundaries, feature fallbacks, and same-context input/shape changes.
   Assess CI evidence of WebGPU execution and [performance evidence](validation.md#performance-evidence).
   Record target gaps; compilation or CPU fallback is insufficient.

## Trace each changed kernel

Read changed functions in full, including their base versions, then trace:

1. **Host:** host-read inputs, validation, output shape, early exits, 64-bit narrowing.
2. **Setup:** `AddInput`/`AddOutput`, `ProgramTensorMetadataDependency`, components,
   `SetDispatchGroupSize`, `SetWorkgroupSize`, `SetSubgroupSize`, `CacheHint`,
   `AddUniformVariables`, overrides, and `SetIndirectDispatchTensor`.
3. **Shader:** `GenerateShaderCode` or `.wgsl.template` and C++ parameters;
   trace generated code and pipeline layout to [cache identity](#cache-identity).
4. **Registration:** macro/table, domain/opsets/types, and host-input declarations.
5. **Tests:** WebGPU execution of each variant via [validation](validation.md).

## Validate inputs and narrowing

- Validate every size/index-producing attribute or host input for range, sign,
  rank, and divisibility, including empty/rank-0 shapes. Return `Status` through
  `ORT_RETURN_IF`/`ORT_RETURN_IF_NOT` in `ComputeInternal`; do not throw.
- Before narrowing model-derived dimensions, pads, axes, offsets or other
  attributes for shader uniforms, explicitly check the destination type's
  range in the source type. Return a clear `Status` with `ORT_RETURN_IF_NOT`
  before casting, as in [Pad](../../../../onnxruntime/core/providers/webgpu/tensor/pad.cc).
  A failed `onnxruntime::narrow` throws when exceptions are enabled and calls
  `std::terminate` under `ORT_NO_EXCEPTIONS`. Test values at and just beyond
  the limits.
- Use overflow-safe element/byte arithmetic (`SafeInt` for bytes). A count of
  2^32 already exceeds `u32`. Reject unrepresentable values with a clear `Status`
  or prove segmented access without narrowing the total. Check intermediate
  products and cast operands to signed types before potentially negative differences.
- Determine optional input presence from the tensor. An empty slot still counts
  toward `InputCount()`. Test omitted, explicitly empty, and populated slots.
- Guard GPU-read indices, positions, sequence lengths, and offsets before use.
  Wrap negative indices only where the operator permits it, then check bounds
  and preserve the specified out-of-range behavior. Avoid host readback. Use
  [capture-safe interaction](execution.md#graph-capture).

## Registration

- Compare native `GetCapability` and plugin `ep/ep.cc` predicates for affected
  operators/attributes/dtypes/features/layouts. Shared source does not prove
  acceptance parity. Check evidence of graph acceptance/execution, rejection, and
  supported CPU partition boundaries.

- Register standard kernels in `onnxruntime/core/providers/webgpu/webgpu_execution_provider.cc`,
  contrib kernels in `onnxruntime/contrib_ops/webgpu/webgpu_contrib_kernels.cc`.
- Keep opset ranges contiguous/non-overlapping: close the prior range at the
  new version minus one; update forward declarations and `BuildKernelCreateInfo`.
- Check corresponding `kMSInternalNHWCDomain` registrations for preferred NHWC.
- Match type constraints to WGSL. Its lack of int64 requires an explicit,
  tested range contract consistent with `GetOpTypeConstraints` and `enableInt64`.
- Declare **every host-read input** with `InputMemoryType(OrtMemTypeCPUInput, index)`
  in every affected registration/opset range.
- Regenerate `docs/OperatorKernels.md` when changing registrations. During
  review check the generated diff. `windows_gpu_doc_gen.yml` validates
  WebGPU-enabled generation. `js/web/docs/webgpu-operators.md` describes
  deprecated JSEP and does not establish native support.
- Prove tests reach the advertised domain/opsets/types on WebGPU.

## Cache identity

1. Compare WGSL, pipeline overrides, binding layouts and host uniform packing.
   Trace differences to attributes, dtype, rank, components, shape, feature/vendor
   branches, options and template parameters.
2. Inspect the full key in `CalculateProgramCacheKey` (`program_cache_key.cc`).
   Check `CacheHint`, `ProgramTensorMetadataDependency` (`Type`, `Rank`, `Shape`),
   workgroup/subgroup settings, uniform lengths, segments and view owners.
   Setting an override does not automatically key its value.
3. For a collision, show two reachable calls sharing a cache and a complete key
   that require different pipelines or layouts. A missing hint may be implied by
   another field. Distinguish harmless source differences from incorrect reuse
   and report diagnostic failures separately.

The `WebGpuContext` owns the cache: device-fixed features/limits need no extra
key; options varying between sessions sharing it do. Check concrete loop/unroll/
`const`-array dimensions with `TypeAndRank`/`None`, component/shape branches,
new generator members/parameters, and float identity (`std::to_string` loses
precision at six decimals; encode exactly).

Use `WEBGPU_PROGRAM_DEFINE_UNIFORM_VARIABLES` / `AddUniformVariables` for per-run
sizes, strides, offsets, and scalar attributes. Embedding them in WGSL creates
per-value pipelines. Redundant keys need measurable compile-churn evidence.
Check [cache reuse and generated WGSL](validation.md#shader-generation-and-cache-keys)
with both specializations exercised.

## Dispatch and WGSL

### Addressing and resource access

- Use bounded `global_idx`/`workgroup_idx`/`local_idx` for linear work.
  `ProgramManager::NormalizeDispatchGroupSize` reshapes/pads grids exceeding
  `maxComputeWorkgroupsPerDimension`; raw `global_id`/`workgroup_id` addressing
  can fail. Explicit `workgroup_id.x/y/z` requires each dimension within limits.
- Guard padded workgroups and tail lanes before memory access while preserving
  barrier participation. Check flattened indices for overflow after padding.
  ORT rejects zero direct dispatch dimensions. Skip empty work while preserving
  required outputs, including reductions over empty axes. Check rank-0,
  broadcast dimensions of 1, and empty spatial dimensions.
- Bounds-check partial M/N/K loads/stores, including subgroup-matrix tiles;
  configurable `enableRobustness` is no substitute.
- Uniform-array indexing uses `GetElementAt` (`getElementAt` in templates) for vec4 packing.
- Check workgroup storage in bytes, per-axis sizes and total invocations against
  `WebGpuContext::DeviceLimits()`. A supplied device can expose lower limits
  than its adapter. Include any reduced limits in the context.
- Count storage segments per buffer owner, including optional outputs, against
  `maxStorageBuffersPerShaderStage`. Count all entries including uniforms against
  `maxBindingsPerBindGroup`. For dynamic shapes, check limits at runtime and
  preserve a working fallback when fusion or tiling would exceed them.
- Use only `ShaderVariableHelper` for tensor storage in kernels and templates,
  even for small tensors. Extend the API instead of indexing storage directly.
  Helper internals and workgroup/private arrays are exempt.
- For scalar/vector access, `Get`, `GetByOffset`, `GetByIndices`, `Set`,
  `SetByOffset` and `SetByIndices` handle segmented storage, view offsets
  and storage/value conversion.
- For pointer access, require a single storage segment and a 32-bit-aligned
  view before selecting the fast path. `AtomicPointer` requires an atomic output
  binding and takes offsets in 32-bit words. `SubgroupMatrixLoad` and
  `SubgroupMatrixStore` take offsets in storage
  elements (f16/f32 scalars or packed u32 words for int8). Check stride, layout
  and tile bounds. Verify a fallback for supported shapes with segmented storage
  or misaligned views.
- Do not bind overlapping byte ranges of the same buffer when either binding is
  writable. Resolve dynamic offsets and whole-buffer sizes. Disjoint segmented
  bindings are allowed.

### Synchronization

- Keep barriers/subgroup operations uniform in their required scope, including
  loops. Predicate invocation-dependent bounds work rather than return before
  a workgroup barrier (`GuardAgainstOutOfBoundsWorkgroupSizes` included).
  A whole-workgroup early exit is valid when WGSL analysis proves uniformity;
  retain all participants needed by workgroup memory/barriers.
- Subgroup-size assumptions require `SetSubgroupSize` plus subgroup-size-control,
  or handling every supported size. Even fixed-size subgroup lane order need
  not match local order: derive shuffle/reduction ownership from subgroup
  coordinates, gate subgroup-ID features, and never infer rows from `local_idx`.
- Weak atomic CAS must retry until `exchanged`; old-value equality can accompany
  spurious failure. Check contention, retry updates, and float/packed bitcasts.
- `select` evaluates both operands; clamp potentially out-of-range indices.

## Numerical semantics

- Trace storage, accumulator, partial storage, divisor, and final cast separately.
  f16 overflows above 65504; use f32 reduction/dot accumulation unless the
  precision contract differs. Wider accumulators do not fix f16 Split-K partials
  or divisors. Follow `enableMatmulFp32Accumulation` through MatMul/Gemm/MatMulNBits,
  shared helpers, Conv/other callers, and generated type aliases.
- WGSL signed `/`/`%` truncate toward zero; preserve ONNX floor semantics (`Mod`,
  `fmod=0`), negative-index wrapping, and full-width integer math. Two-u32 int64
  needs proven carries/signs/comparisons/quotients; low-word conversion or
  saturation is insufficient.
- Preserve absent versus explicit-zero attributes, absent versus present optional
  slots, and domain/opset-specific scale/epsilon/axis/mask/cache semantics.
- `min`/`max`/`clamp` do not guarantee NaN propagation; `round` is half-to-even.
  Preserve NaN/infinity, saturation, and ties. Quantization thresholds and values
  need the same arithmetic domain. Cover below/at/above odd/even ties,
  non-power-of-two scales, subnormals, signed extremes, and relevant bit encodings.
- Precision before TopK/ArgMax/routing can alter indices despite small numeric
  error. Distinguish finite negative maximum from negative infinity; make padded/
  masked candidates lose before stable-index tie rules.
- Normalization needs constant/nearly constant, large-offset, cancellation, and
  permuted rows, non-unit Scale, and optional Mean/InvStd. Raw second moments or
  premature mean rounding fail even in f32. Preserve LayerNorm/RMSNorm differences
  and independent Q/K epsilons.
- Force eligible scalar/packed/subgroup-matrix/Split-K paths and sufficiently
  long reductions. Require error analysis for tolerance changes and evidence
  for performance tradeoffs.

## Tensor layout and prepacking

- Separate logical ONNX shape from packed/padded dimensions/strides. Validate
  rank, channels/groups, bias, and output geometry logically; retain original
  metadata after prepack rather than interpreting permuted filter dimensions.
- Identify operand, timing, and lifetime: initializer prepack, lazy constant
  cache, or runtime activation preparation. Check dynamic/disabled-prepack
  fallbacks, session reuse, failure cleanup, and constant ownership through capture.
- Check [submission](execution.md#allocation-transfers-and-external-data) even
  when prepacking retains the original initializer for validation or fallback.
- Promote rank-1 MatMul to matrix views before dispatch and restore output rank;
  check scalar/broadcast Gemm bias independently.
- Respect per-group channels/output layout: packed u32 input does not imply vec4
  output. Audit scalar/vec2/vec4 tails, odd N/K, rank layouts, bit widths, scales,
  zero points, and physical row strides in generic and hardware fallbacks.
- Trace views through owner bindings, offsets and segments. Check
  [accessor requirements](#addressing-and-resource-access), writable aliases
  and lifetime. Ensure each backing-buffer offset is applied exactly once.
- Prove initializer/dynamic/disabled-prepack paths via counts or equivalent
  evidence. Use distinguishable data across partial tiles, group boundaries,
  and every new row/column wave. Separate initialization from steady inference.
  Layout/component codegen changes need cache checks, same-context variants,
  and both invocation orders.

Inspect `nn/conv*`, `math/matmul*`, `shader_variable.cc`, and contrib
`quantization/matmul_nbits*` under WebGPU provider roots.

## Graph transformations

- Trace original graph → selector → replacement → provider → executed kernel.
  Inspect optimized domain/opset/type/layout and partitions; preferred NHWC does
  not prove execution. Count added casts/transposes/readbacks in performance claims.
- Preserve optional inputs/outputs, graph outputs, extra consumers, subgraphs,
  symbolic shapes, initializer/overridable inputs, and attribute presence/defaults.
  Reject unrepresentable semantics, including mixed dtypes or distinct Q/K epsilons.
- Preserve already-fused activation/behavior when composing another, or reject
  fusion. Test activation chains, explicit-zero parameters, optional bias slots,
  and parameter semantics independently of operator names.
- Trace legal empty LoRA/adapter branches, zero-sized weights, dynamic/overridable
  inputs, and fallbacks through the whole rewrite; dense-export assumptions fail.
- Compare optimized and unfused controls with identical exported arithmetic,
  I/O, dtype, and options, including auxiliary/cache outputs and discrete
  decisions. Test accepted/rejected patterns and prove the expected graph rewrite
  and WebGPU execution; CPU or unfused success is insufficient.
- Review other providers/minimal builds for shared optimizer edits. Align
  native/plugin predicates through [operator support](#registration).

Inspect `core/optimizer/graph_transformer_utils.cc`, `conv_activation_fusion.cc`,
`group_query_attention_pre_norm_fusion.cc`, `matmul_nbits_*fusion*`, capability
discovery, and `test/optimizer/`; recheck schemas/guards at the reviewed head.
