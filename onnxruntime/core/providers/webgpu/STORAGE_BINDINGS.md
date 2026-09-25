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
* **Mark compatible reads.** When a shader needs simultaneous inputs, mark
  candidates at registration. Prefer small state, scale or metadata tensors
  over weights and KV caches. For example, two rotary tables can share storage.

```cpp
program.AddInputs({
    ProgramInput::Packable({cos_cache, ProgramTensorMetadataDependency::TypeAndRank}),
    ProgramInput::Packable({sin_cache, ProgramTensorMetadataDependency::TypeAndRank}),
});
return context.RunProgram(program);
```

A packable input must support arbitrary storage-element offsets and segmented
reads through the shader accessors. Keep inputs with special pointer, alignment
or aliasing requirements unmarked. Existing views and indirect dispatch
arguments retain their original bindings.

The planner groups matching tensor and shader storage types. Each compute copy
writes into a temporary tensor using storage values, so the copies participate
in graph capture and replay. Dispatch-local views preserve the logical shapes
and supply offsets in storage elements, including vector elements. The original
program remains unchanged. The runtime recomputes segments and the cache key
from the resulting layout.

The packed allocation, element offsets and each copy must fit the device.
Packing cannot reduce the number of output bindings or eliminate the segments
needed to store the data itself. If the planner cannot fit the dispatch, it
reports the program, binding demand and device limit before creating a pipeline.
Such a kernel needs smaller batches or an alternate implementation.

## Examples and checks

| Path | Candidates or fallback |
| --- | --- |
| Einsum | Variadic operands |
| GRU and LSTM | Recurrent states, gates, biases and peepholes. The stepwise LSTM can write the sequence separately. |
| GQA and quantized rotary cache updates | Cosine and sine tables |
| DynamicSparseAttention | Rotary tables during cache append, then selection indices, counts and sequence lengths during attention |
| SparsePagedAttention | Slot mapping, selection indices and counts during main attention |
| SparseAttentionIndexer | Rotary tables during compressed-key generation |
| VarlenNGramHashMapping | Hash parameters, EOS and history inputs |
| VarlenCausalConvWithState | Weight and bias |
| MatMulNBitsQkv | Three scale tensors after separate normalization |

Run `WebGpuDispatchExecutionTest.StorageBindingBudget` for exact-limit, over-limit
and unresolvable cases. `WebGpuStorageBindingTest.*` requests a real eight-binding
device, disables CPU fallback and exercises segmented tensors and graph replay.
The sparse-attention suites also exercise the EP's eight-binding cap.
