# WebGPU storage binding budget

The compute stage shares one `maxStorageBuffersPerShaderStage` budget across
read-only inputs and writable outputs. A tensor larger than
`maxStorageBufferBindingSize` needs one binding per segment. Multiple views
of the same input backing tensor share those bindings. Uniforms and CPU-only
inputs do not use this budget. The effective limit comes from the device used
for this dispatch, including when the application supplies the device.

## Choosing a strategy

Use `context.RunProgram(program)` for ordinary dispatches. Before shader
generation and cache lookup, the runtime counts the physical bindings while
calculating the segment layout. When the dispatch fits, it performs no packing
allocations or copies.

* **Batch independent work.** Concat reserves the output's segments and adds
  inputs until the next one would exceed the budget. Split does the converse.
  Both keep the full axis stride across batches. With one segment per tensor
  and an eight-binding limit, 17 inputs or outputs can use groups of 7, 7 and 3.
* **Let the framework pack ordinary reads.** If a shader needs simultaneous
  inputs, register them with `AddInput` or `AddInputs` as usual. For example,
  with nine bindings on an eight-binding device, two small inputs of the same
  type can share one binding. No packing is performed on a device with room
  for all nine.

## Automatic input packing

The planner considers smaller inputs first and groups compatible tensor and
shader storage types until the dispatch fits. Ordinary packing uses one
binding per packed buffer and can create several such buffers. It pads
scalar FP16 view offsets to 32-bit word boundaries because subgroup matrix
loads require aligned offsets and a single segment. These constraints apply
before shader generation, when the planner cannot yet see the access pattern.

The planner skips empty tensors, existing buffer views, sub-byte types, and
buffers shared with outputs or indirect dispatch arguments. If a shader needs
a dedicated binding for another reason, opt that input out explicitly.

```cpp
program.AddInput(ProgramInput::NoPack({input, ProgramTensorMetadataDependency::Type}));
return context.RunProgram(program);
```

If packing the smallest inputs first saves bindings but still exceeds the
limit, the planner retries once in descending size order. For example, six
80-byte vectors and seven 160-byte matrices plus one output need 14 bindings.
With a 256-byte binding size, packing the vectors in groups of three leaves
10 bindings. Pairing each vector with a different matrix brings the count to 8.

Programs that support segmented views on every input can opt in with
`SupportsSegmentedInputPacking`. If either plan is one binding over budget,
Einsum can combine one remaining small input with an already segmented input
without adding segments. The planner tries this on the descending plan first
and keeps the original plan as a fallback. The copy must fit all source and
destination segments in a single dispatch.

Each ordinary copy dispatch reserves one binding for the packed destination
and uses the remaining bindings for sources. On an eight-binding device, 27 compatible
inputs that fit in one destination take four copy dispatches. Only the copies
are batched. The operator still runs once. Copies participate in graph capture
and replay. Dispatch-local views preserve logical shapes and supply offsets
in storage elements, including vector elements. The original program remains
unchanged. The runtime recomputes segments and the cache key for the new layout.

Packing cannot reduce output bindings or the segments of a large input. If
the planner cannot fit the dispatch, it returns `NOT_IMPLEMENTED` with the
program, binding demand and device limit before recording packing copies.
Use `ValidateStorageBindings` to check a later dispatch before modifying
caller-owned state, as DynamicSparseAttention does before appending K/V.
Some kernels need smaller batches or a different algorithm. For example,
stepwise LSTM can write its sequence output in a separate dispatch.

## Checks

Run `WebGpuDispatchExecutionTest.StorageBinding*` for exact-limit, over-limit,
opt-out and aliasing cases. `WebGpuStorageBindingTest.*` requests a real eight-binding
device, disables CPU fallback and exercises segmented tensors and graph replay.
The sparse-attention suites also exercise the EP's eight-binding cap.
