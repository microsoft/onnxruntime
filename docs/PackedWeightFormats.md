# Packed-weight format contract

This contract defines the packed-format attributes of version 1 of the `com.microsoft`
[GatherPacked](./ContribOperators.md#com.microsoft.GatherPacked),
[MatMulPacked](./ContribOperators.md#com.microsoft.MatMulPacked), and
[MoEPacked](./ContribOperators.md#com.microsoft.MoEPacked) operators.

## Stable identifiers and upstream layout revision

The IDs, block layouts, quantization arithmetic, and codebooks below are stable ORT model-format meanings,
not a request to interpret whichever ggml enum or decoder happens to be current. ORT updates must preserve
these meanings for existing models. An incompatible layout, codebook, or decoding change requires a new
format ID or operator version; an upstream enum or layout change must not silently reinterpret an existing
ORT model.

The reference layouts are the ggml implementation included in
[llama.cpp commit `970b51ce7c9ba5fff0726c5e9994f1c2f0e4eedc`](https://github.com/ggml-org/llama.cpp/tree/970b51ce7c9ba5fff0726c5e9994f1c2f0e4eedc):

- [ggml.h](https://github.com/ggml-org/llama.cpp/blob/970b51ce7c9ba5fff0726c5e9994f1c2f0e4eedc/ggml/include/ggml.h)
  defines the corresponding type numbers.
- [ggml-common.h](https://github.com/ggml-org/llama.cpp/blob/970b51ce7c9ba5fff0726c5e9994f1c2f0e4eedc/ggml/src/ggml-common.h)
  defines the packed block fields and IQ lookup tables, with `QK_K = 256`.
- [ggml-quants.c](https://github.com/ggml-org/llama.cpp/blob/970b51ce7c9ba5fff0726c5e9994f1c2f0e4eedc/ggml/src/ggml-quants.c)
  defines the bit assignments, sign decoding, scale arithmetic, and logical element order.
- [gguf-py/gguf/quants.py](https://github.com/ggml-org/llama.cpp/blob/970b51ce7c9ba5fff0726c5e9994f1c2f0e4eedc/gguf-py/gguf/quants.py)
  provides the independent decoder used to verify ORT's fixed known-answer tests.

Only the IDs in this table are supported, subject to the per-operator restriction for NVFP4 below. All other values, including unlisted
IDs in the range `0..99`, negative IDs, and unlisted IDs `>=100`, are unsupported and rejected. A known upstream
enum value does not imply ORT support.

In the field descriptions, `f16` is IEEE binary16, `f32` is IEEE binary32, `bf16` is the upper 16 bits
of an IEEE binary32 representation, and `u8`, `i8`, and `u16` are unsigned or signed integers of the
stated width. Arrays are in stored field order, without padding.

| ID | Name | Elements per block | Bytes per block | Stored block fields |
|---|---|---:|---:|---|
| 0 | F32 | 1 | 4 | One `f32` value |
| 1 | F16 | 1 | 2 | One `f16` value |
| 2 | Q4_0 | 32 | 18 | `d: f16`, `qs: u8[16]` |
| 6 | Q5_0 | 32 | 22 | `d: f16`, `qh: u8[4]`, `qs: u8[16]` |
| 8 | Q8_0 | 32 | 34 | `d: f16`, `qs: i8[32]` |
| 11 | Q3_K | 256 | 110 | `hmask: u8[32]`, `qs: u8[64]`, `scales: u8[12]`, `d: f16` |
| 12 | Q4_K | 256 | 144 | `d: f16`, `dmin: f16`, `scales: u8[12]`, `qs: u8[128]` |
| 13 | Q5_K | 256 | 176 | `d: f16`, `dmin: f16`, `scales: u8[12]`, `qh: u8[32]`, `qs: u8[128]` |
| 14 | Q6_K | 256 | 210 | `ql: u8[128]`, `qh: u8[64]`, `scales: i8[16]`, `d: f16` |
| 16 | IQ2_XXS | 256 | 66 | `d: f16`, `qs: u16[32]` (codebook indices, signs, and scales) |
| 17 | IQ2_XS | 256 | 74 | `d: f16`, `qs: u16[32]` (codebook indices and signs), `scales: u8[8]` |
| 18 | IQ3_XXS | 256 | 98 | `d: f16`, `qs: u8[96]` (64 index bytes followed by 32 sign/scale bytes) |
| 19 | IQ1_S | 256 | 50 | `d: f16`, `qs: u8[32]`, `qh: u16[8]` (3-bit high grid bits, 3-bit sub-block scale, and 1-bit center offset) |
| 20 | IQ4_NL | 32 | 18 | `d: f16`, `qs: u8[16]` |
| 21 | IQ3_S | 256 | 110 | `d: f16`, `qs: u8[64]`, `qh: u8[8]`, `signs: u8[32]`, `scales: u8[4]` |
| 22 | IQ2_S | 256 | 82 | `d: f16`, `qs: u8[64]` (32 index bytes followed by 32 sign bytes), `qh: u8[8]`, `scales: u8[8]` |
| 23 | IQ4_XS | 256 | 136 | `d: f16`, `scales_h: u16`, `scales_l: u8[4]`, `qs: u8[128]` |
| 30 | BF16 | 1 | 2 | One `bf16` value |
| 40 | NVFP4 | 64 | 36 | `d: u8[4]` (UE4M3 scale per 16 elements), `qs: u8[32]` (E2M1 codes; each group's elements 0-7 use low nibbles, 8-15 high nibbles) |
| 42 | Q2_0 | 64 | 18 | `d: f16`, `qs: u8[16]`; consecutive two-bit codes `0,1,2,3` decode to `d * (-1,0,1,2)` |
| 111..118 | EXL3_MUL1_1..8 | 16 | 2..16 | Input-tile-major `16x16` native EXL3 `mul1`, 1..8 bits/weight (`117`, `118`: `GatherPacked` and `MatMulPacked` only) |
| 122 | EXL3_MUL1_2_5 | 16 | 5 | Input-tile-major `16x16` native EXL3 `mul1`, alternating 2/3-bit steps (`40 u16` per tile) |
| 123 | EXL3_MUL1_3_5 | 16 | 7 | Input-tile-major `16x16` native EXL3 `mul1`, alternating 3/4-bit steps (`56 u16` per tile) |
| 143 | PTQ1_0 | 128 | 28 | `qs: u8[24]`, `qh: u8[2]`, `d: f16`; base-3 trits decoding to `d * (-1, 0, 1)` (see [PTQ1_0](#ptq1_0); `GatherPacked` and `MatMulPacked` only) |

Unlisted IDs in `100..199` (including `101..106`) remain reserved and unsupported.

### PTQ1_0

ID `143` is PrismML's ternary format (`GGML_TYPE_PTQ1_0` in
[PrismML-Eng/llama.cpp commit `43f31f400c66dd44ce52a044119db77c271fed06`](https://github.com/PrismML-Eng/llama.cpp/tree/43f31f400c66dd44ce52a044119db77c271fed06));
it is not part of the upstream ggml revision above. Each 128-element block stores
`qs: u8[24]`, `qh: u8[2]`, then `d: f16`. A byte `b` holds base-3 digits in fixed-point
order: digit `n` is `t(b, n) = ((u8(b * 3^n) * 3) >> 8) - 1`, which is in `{-1, 0, 1}`.
Block element `i` decodes to `d * t`, where:

- `i = 16*n + m` uses `t(qs[m], n)` for `n` in `0..4`, `m` in `0..15`;
- `i = 80 + 8*n + m` uses `t(qs[16+m], n)` for `n` in `0..4`, `m` in `0..7`;
- `i = 120 + 2*n + h` uses `t(qh[h], n)` for `n` in `0..3`, `h` in `0..1`.

`MoEPacked` rejects PTQ1_0. On SM80+ CUDA `MatMulPacked` (FP16 or BF16 activations,
no `global_scale`), activations are quantized per 32 elements to INT8 with step
`amax / 127` and multiplied against the signed trits with INT32 accumulation
(`dp4a` for `M <= 8`, INT8 tensor cores for `M > 8`), then scaled by `d` in FP32. This
mirrors llama.cpp's `Q8_1` path and is approximate relative to floating-point
multiplication; `d` is not rounded to the activation dtype, and
`ep.cuda.matmul_packed_allow_unrounded_gemv` does not apply. For `M <= 8`, the
per-32 activation step is stored as FP16. A sub-block containing NaN or Inf yields NaN
outputs. Set `ORT_MATMUL_PACKED_PTQ1_FAST=0` before process startup to use the
generic dequantizing kernels, which follow the default rounding contract.

For `M > 8`, when tiling by output tiles would leave the last wave of CTAs mostly empty,
the INT8 tensor-core path runs one persistent stream-K wave: a tile's K range can be split
across CTAs whose FP32 partial sums are added in K order before the epilogue. The result
is deterministic for a given device but can round differently from a single K pass. Set
`ORT_MATMUL_PACKED_PTQ1_STREAMK=0` before process startup to always tile by output
tiles (`2` forces stream-K wherever it applies).

With `input_hadamard_block_size = 1024`, the PTQ1_0 fast path applies the input
Hadamard inside its INT8 activation quantization and produces exactly the result of a
separate `FastWalshHadamard` node followed by `MatMulPacked`; other block sizes and other
paths transform A into a temporary first.

For Q4_0 (`2`) with `M <= 8`, `N >= 256`, and `K >= 256`, SM80+ CUDA `MatMulPacked`
uses a tensor-core GEMV that rounds weights to the activation dtype (the default
contract) when `ep.cuda.matmul_packed_allow_unrounded_gemv=0`. When `K % 1024 == 0` and
the weight rows are 16-byte aligned, it stages weights through shared memory with the same
arithmetic and summation order (`ORT_MATMUL_PACKED_Q4_STAGED=0` disables staging). Set
`ORT_MATMUL_PACKED_Q4_TC=0` before process startup to use the scalar GEMV instead.

### Native EXL3 mul1

IDs `111..118`, `122`, and `123` store `(K/16, N/16, 16*bits)` little-endian `uint16` words **input-tile-major**
in tensor `[N, row_bytes]` (`N % 16 == 0`, `K % 16 == 0` on `GatherPacked`, `K % 128 == 0` on CUDA `MatMulPacked`).
Integer rates advance `bits` bits per ring position in tensor-core fragment order;
fractional rates (`2.5` and `3.5`) alternate `floor(bits)` new bits at even ring positions and
`ceil(bits)` at odd positions (mask `0xAAAA`); each tile is a tail-biting ring of
`256*bits` bits. Position `p` reads the 16 bits ending after its new bits, MSB first.

For a 16-bit state `s`, `x = uint32(s * 0x83DCD12D)` and `b` is the sum of all four unsigned bytes of `x`.
The decoded value is the **FP16 fused multiply-add**
`half_fma(half(1024+b), half_from_bits(0x1EEE), half_from_bits(0xC931))`.

Native EXL3 is supported by CPU/CUDA `GatherPacked` and SM80+ CUDA `MatMulPacked`
under `onnxruntime_USE_TRELLIS`. `GatherPacked` requires unrotated output rows (`rows_kind=0`).
EXL3 `MatMulPacked` and `MoEPacked` have no CPU or pre-SM80 CUDA fallback: when built with
`onnxruntime_USE_TRELLIS=OFF`, when the CUDA binary lacks SM80+ EXL3 kernels, or on devices with
compute capability below 8.0, session creation fails explicitly even if `CPUExecutionProvider` is
also registered.
Each side in `trellis_desc` (`[rows_kind, rows_block, rows_shards, cols_kind, cols_block, cols_shards, 0]`)
must be either identity (`kind=0`) or a 128-point normalized Sylvester Hadamard (`kind=1, block=128, shards=1`).
EXL3 linear checkpoints normally use `trellis_desc=[1,128,1,1,128,1,0]`, `trellis_pre=float32(suh)`,
and `trellis_post=float32(svh)`.
No decoded dense weight cache is allocated; the CUDA EXL3 tensor-core GEMV/prefill kernels decode
fragments in registers.

For small dense projections stored as F16 (`packed_type=1`), CUDA `MatMulPacked`
uses one output row per CTA when `M<=8` and `N<=256`, with either FP16 or BF16
activations. This includes EXL3's A/B gate projections. Weights retain their F16
precision and accumulation stays FP32; fused activation rounding and
`output_dtype` follow the operator contract. This fast path adds no dense weight
cache or precision-conversion nodes.

#### MoEPacked EXL3 expert slab

SM80+ CUDA `MoEPacked` accepts EXL3 IDs `111..116`, `122`, and `123` for `gate_type`, `up_type`, and `down_type`
(gate and down must both be EXL3; `up_type` must equal `gate_type`; `swiglu` or
`situ` activation; `hidden` and `inter` multiples of 128 and at most 4096; `up_w`
required). Each weight input is `uint8[E, N, row_bytes]`, where every expert is one
contiguous `N*row_bytes` byte slab:

1. trellis words in the input-tile-major order above (`N*K*bits/8` bytes);
2. `suh` as `fp16[K]`;
3. `svh` as `fp16[N]`;
4. zero padding.

`row_bytes = K*bits/8 + side`, where `side` is the smallest value with
`N*side >= 2K+2N` and `N*row_bytes` a multiple of 16. Each projection computes
`y = H(H(x*suh) @ W) * svh`, with `H` the normalized 128-point Sylvester transform.
The CUDA EP decodes resident experts in registers. With expert offload, cold
experts run on the CPU with the same codebook: an AVX2/FMA/F16C kernel on x86-64
CPUs that support it, otherwise a scalar decoder. Both decode the same fp16
weights as the CUDA path and accumulate in fp32. Setting `ep.cuda.moe_packed_exl3_cpu_int8="1"` (or environment
`ORT_MOE_PACKED_EXL3_CPU_INT8=1`) opts into an approximate AVX-VNNI kernel that
quantizes each rotated 128-element input block to int8 with a per-block scale; it
is faster but not bit-exact, and CPUs without AVX-VNNI keep the fp32 kernel. The
GGUF Q8 CPU paths and CPU prefill split do not apply to EXL3.

NVFP4 is supported by CUDA MatMulPacked and MoEPacked; GatherPacked rejects ID 40.
Its `K` must be a positive multiple of 64. Scale bytes must have bit 7 clear (values
`0x00..0x7f`); bytes with bit 7 set are outside this contract. For scale byte `s`,
`0x00` and `0x7f` decode to zero. Otherwise, with `e = s >> 3` and `m = s & 7`,
the scale is `m * 2^-9` when `e == 0`, and `(1 + m/8) * 2^(e-7)` otherwise.
Thus `0x01` is `2^-9` and `0x7e` is 448. The code nibble indexes the doubled E2M1
table `[0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12]`; the decoded weight is
`table[code] * 0.5 * scale`. Blocks concatenate four 16-element groups.

On SM12.0/12.1, the fast MoEPacked NVFP4 prefill path is enabled by default when
available. It also quantizes activations to NVFP4 for both expert projections,
so its outputs can differ from the BF16 fallback; validate model-level quality
for accuracy-sensitive uses. Set `ORT_MOE_PACKED_SM120A_NVFP4=0` before process
startup to use the BF16-activation prefill path instead.

## Byte order and tensor layout

Every multi-byte scalar and packed integer field is **little-endian**, including scales and sign/scale
words assembled from byte arrays. Sub-byte fields use the bit positions and logical element order of
the pinned upstream decoder; for example, Q4_0 stores the first 16 values in the low nibbles and the next
16 values in the high nibbles, not adjacent low/high-nibble pairs.

Inputs are contiguous, row-major ONNX `uint8` tensors containing only packed block bytes. They do not
contain GGUF headers, tensor metadata, inter-tensor alignment gaps, or per-row padding. For a logical
row of `K` elements:

```text
K % block_elements == 0
row_bytes = (K / block_elements) * block_bytes
```

Each row is the concatenation of whole blocks in logical element order. GatherPacked and MatMulPacked
use `[vocab_size, row_bytes]` and `[N, row_bytes]`, respectively. MoEPacked uses
`[num_experts, inter_size, gate_row_bytes]`, `[num_experts, inter_size, up_row_bytes]`, and
`[num_experts, hidden_size, down_row_bytes]`; gate and up rows have `hidden_size` logical elements, and
down rows have `inter_size` logical elements. Its three format IDs may differ.

GatherPacked requires a positive `K` containing whole blocks. MatMulPacked additionally requires `K`
to be a positive multiple of 32 on CUDA. MoEPacked requires positive `hidden_size` and `inter_size`
that are multiples of 32 and whole blocks for their respective weight formats. CUDA execution
requires device-resident packed weights; host-backed external initializers are copied to device memory.

## CUDA MatMulPacked weight rounding

For block-packed (non-Trellis) formats, the packed layout is independent of the activation dtype and dispatch path. By default, every
complete decoded weight is rounded to the activation dtype before multiplication, for both decode
and prefill, except for the small-N F16 GEMV described below. Scale factors are combined in FP32
before that rounding, not rounded separately.
This also applies to FP16 prefill when its scratch buffers store the rounded weights in FP32.
Activation-dtype overflow and underflow apply to this rounding; for example, weights beyond the
finite FP16 range can overflow even if an unrounded FP32 dot product would have been finite.

The CUDA session option `ep.cuda.matmul_packed_allow_unrounded_gemv` controls an optional GEMV
precision relaxation. It accepts only the strings `"0"` and `"1"` and is resolved when the kernel
is created. Here, `M` is the product of the activation tensor's leading dimensions (one for a vector).

| Session option | Decode/GEMV, `M <= 8` | Prefill/GEMM, `M > 8` |
|---|---|---|
| Unset or `"0"` (default) | Activation-dtype-rounded weights | Activation-dtype-rounded weights |
| `"1"` | Eligible kernels may use unrounded FP32-decoded weights | Activation-dtype-rounded weights |

Setting `"1"` permits skipping rounding; it does not force a particular kernel or guarantee
unrounded weights. Tensor-core paths may still use activation-dtype-rounded weights.

For F16 weights (`packed_type=1`) with BF16 activations, `M <= 8` and `N <= 256`,
the small-N GEMV always multiplies the original F16 weights without BF16 rounding,
regardless of `ep.cuda.matmul_packed_allow_unrounded_gemv`. At `M > 8`, prefill
rounds them to BF16, so results can change at the decode/prefill boundary.

For NVFP4 only, the optional scalar FP32 `global_scale` multiplies the FP32
accumulated result before the final activation-dtype cast, on every dispatch path;
it is not folded into the per-weight rounding. Omitting it is equivalent to 1.

Block-packed paths accumulate and reduce in FP32 and return the activation dtype. Consistent operand rounding
does not imply bitwise-identical results across kernels: their accumulation and reduction orders
can still differ.

Native EXL3 formats are an exception to this rounding policy, and the session option above does not
change their computation. Their scales and 128-point Sylvester rotations are factored around the
matrix multiply rather than materializing the complete effective weights, using the FP16-rounded
mul1 codebook. Rotated activations are scaled per 128-element block (GEMV) or per row (prefill)
and rounded to FP16 for tensor-core multiplication. Most paths accumulate in FP32; on SM89 and
SM120+, prefill with at least 33 rows uses FP16 partial sums over pairs of 16-element tiles before
accumulating those partials in FP32. These approximations can differ from rounding complete effective
weights to the input dtype.
