# MatMulBlockQuantizedFp4Weight - CUDA Operator Documentation

This document describes the CUDA execution-provider implementation of
**MatMulBlockQuantizedFp4Weight** (`com.microsoft::MatMulBlockQuantizedFp4Weight`): its tensor
format, dispatch chain, Blackwell kernels, and test / benchmark workflow.

MatMulBlockQuantizedFp4Weight computes `Y = A * dequant(B)^T (+ bias)` where `A` is
FP16 or BF16 and `B` is an `N x K` weight matrix stored as packed NVIDIA FP4
E2M1 values with block-wise E4M3 scales. The default semantics are weight-only
FP4: activations stay FP16/BF16. On SM 12.x, prompts can opt in to activations
rounded to NVFP4, which run on the FP4 tensor cores (section 6).

**GatedMlpBlockQuantizedFp4Weight** is an MLP of two such products, which it can run as
a pipeline (section 4.2).

Source files:

- [onnxruntime/contrib_ops/cuda/math/matmul_block_scaled_fp4.cc](../../../onnxruntime/contrib_ops/cuda/math/matmul_block_scaled_fp4.cc) - operator, validation and dispatch.
- [onnxruntime/contrib_ops/cuda/math/matmul_block_scaled_fp4.h](../../../onnxruntime/contrib_ops/cuda/math/matmul_block_scaled_fp4.h) - kernel class and CUDA launcher declarations.
- [onnxruntime/contrib_ops/cuda/math/matmul_block_scaled_fp4.cu](../../../onnxruntime/contrib_ops/cuda/math/matmul_block_scaled_fp4.cu) - dequantization, bias add, and decode GEMV kernels.
- [onnxruntime/contrib_ops/cuda/math/matmul_block_scaled_fp4_sm120.cu](../../../onnxruntime/contrib_ops/cuda/math/matmul_block_scaled_fp4_sm120.cu) - SM 12.x products on the FP4 tensor cores: prompts, and 2 to 64 rows.
- [onnxruntime/contrib_ops/cuda/math/nvfp4_terms.h](../../../onnxruntime/contrib_ops/cuda/math/nvfp4_terms.h) - activations as sums of NVFP4 values: layout and encoder, also used by `SandwichNorm` and `PagedAttention`.
- [onnxruntime/contrib_ops/cuda/llm/common/tma_gemv_sm120.cu](../../../onnxruntime/contrib_ops/cuda/llm/common/tma_gemv_sm120.cu) - SM 12.x decode kernel for large constant weights, shared with `MatMulNBits`.
- [onnxruntime/test/python/contrib_ops/profile_matmul_block_scaled.py](../../../onnxruntime/test/python/contrib_ops/profile_matmul_block_scaled.py) - opt-in accuracy and latency harness.

---

## Table of Contents

1. [Operator Schema](#1-operator-schema)
2. [Weight Format](#2-weight-format)
3. [Dispatch Chain](#3-dispatch-chain)
4. [Decode Path - Fused GEMV](#4-decode-path---fused-gemv)
   - [4.1 Large weights on SM 12.x](#41-large-weights-on-sm-12x)
   - [4.2 Encoded activations and the fused MLP](#42-encoded-activations-and-the-fused-mlp)
5. [Default Path - Dequantize + cuBLAS](#5-default-path---dequantize--cublas)
   - [5.1 Vectorized dequantization](#51-vectorized-dequantization)
6. [Prompts on the FP4 Tensor Cores](#6-prompts-on-the-fp4-tensor-cores)
7. [Options](#7-options)
8. [Testing and Benchmarking](#8-testing-and-benchmarking)

---

## 1. Operator Schema

| Attribute | Meaning |
|-----------|---------|
| `block_size` | Quantization group size along `K`. Current CUDA paths are optimized for `16`; default is `16`. |
| `activation` | `""` (default) or `"swiglu"`: the rows of `B` alternate blocks of 4 gate and 4 up rows, and `Y = SiLU(gate) * up` has `N / 2` columns. Not combined with `bias`. |
| `input_terms` | NVFP4 values per activation where prompts round the activations to NVFP4 (section 6): 1 (default) or 2. The second holds what the first leaves. |
| `terms` | NVFP4 values per activation for products of a few rows (sections 4.1 and 4.2): 2, or 3 (default). |
| `weight_prepacked` | `1`: the codes of `B` are in the order of [2.1](#21-prepacked-weights); default is `0`. |

`N` and `K` are not attributes. They are derived from the weight shape:
`N = B.shape[0]` and `K = 2 * B.shape[1]`.

| Input | Index | Type | Notes |
|-------|-------|------|-------|
| `A` | 0 | FP16 or BF16 | Activation tensor with last dimension `K`. Leading dimensions are flattened into `M`. |
| `B` | 1 | UINT8 | Packed NVFP4 E2M1 weight, shape `[N, K / 2]`. Two FP4 values per byte, low nibble first. |
| `weight_scale` | 2 | UINT8 | Raw E4M3 per-block scales, shape `[N, ceil(K / block_size)]`. |
| `weight_scale_2` | 3 | FP32 scalar | Global weight scale. |
| `input_scale` | 4 | Optional FP32 scalar | Unit of the NVFP4 block scales of the activations: their calibrated largest magnitude over 2688 (448 x 6). Used where prompts are encoded in NVFP4 (section 6; a value that is not a positive normal number counts as 1), and marks products whose 17 to 64 rows may take three NVFP4 terms (section 4.1), which derive the unit of each row from the row itself; other paths ignore it. |
| `bias` | 5 | Optional FP16/BF16 | Bias of shape `[N]`, same type as `A`. |
| `encoded_A` | 6 | Optional UINT8 | `A` in NVFP4 values, from the operator that computed it (section 4.2). |

Output `Y` has the same leading dimensions as `A` and last dimension `N`. Its
type matches `A`.

---

## 2. Weight Format

`B` is a row-major logical `[N, K]` matrix packed to `[N, K / 2]` bytes. Each
byte contains two E2M1 values:

- low nibble: even K element,
- high nibble: odd K element.

`weight_scale[n, kb]` is a raw E4M3 byte for output row `n` and K block `kb`.
The dequantized value is:

```
B_dequant[n, k] = fp4_e2m1(B[n, k]) * e4m3(weight_scale[n, k / block_size]) * weight_scale_2
```

`K` must be even because two FP4 values are packed per byte. The decode and
SM 12.x paths additionally require `block_size == 16` and `K % 32 == 0`.

### 2.1 Prepacked weights

With `weight_prepacked = 1` the bytes of `B` are stored in another order, chosen for the decode kernel
([matmul_block_scaled_fp4_decode.cuh](../../../onnxruntime/contrib_ops/cuda/math/matmul_block_scaled_fp4_decode.cuh)).
The size, the shape `[N, K / 2]` and the scales do not change. It needs `block_size == 16`, `N % 16 == 0`,
`K % 128 == 0` and scales that are not negative (flip the signs of a block's codes instead).

1. **Four columns are interleaved.** The array is `[N / 4, K / 128, 4, 64]` bytes: for four output columns and 128 `K`
   values, the 64 bytes of each column. A thread block then reads 256 consecutive bytes instead of 64.
2. **The 2-bit fields of the two halves of every little-endian 32-bit word alternate.** Field `2 i` is field `i` of the
   word in the default order, and field `2 i + 1` is field `i + 8`. One E2M1 code is two such fields, sign with high
   exponent bit and low exponent bit with significand bit. With this order two mask operations and three shifts per word give the
   selectors of four `prmt` instructions, each of which builds two complete BF16 numbers
   ([fp4_prepacked_codes.cuh](../../../onnxruntime/contrib_ops/cuda/math/fp4_prepacked_codes.cuh)): 13
   instructions for eight weights including the scaling, against 17 in the default order and 12 for INT4.

```python
def spread(half):  # eight 2-bit fields to every other field of a word
    half = (half | half << 8) & 0x00FF00FF
    half = (half | half << 4) & 0x0F0F0F0F
    return (half | half << 2) & 0x33333333

words = codes.view("<u4").reshape(N // 4, 4, K // 128, 16).transpose(0, 2, 1, 3)
prepacked = (spread(words & 0xFFFF) | spread(words >> 16) << 2).reshape(N, K // 8).view("u1")
```

H200, the four projections of a layer with 6656 columns (q/k/v 6656 to 8704, o 4096 to 6656, gate/up 6656 to 2 x 19968 with
SwiGLU, down 19968 to 6656), BF16, weights streamed from DRAM:

| Rows | default order | prepacked | INT4, blocks of 32 |
| ---: | ---: | ---: | ---: |
| 8 | 111 us | 89 us | 91 us |
| 16 | 133 us | 113 us | 107 us |

The decoded weights are identical, and the sums are rounded in another order. Both orders read the same number of bytes, so
the gain is smaller on GPUs that wait for their memory. Prepacked weights with FP16 activations, with a bias or with more than
128 rows are dequantized as in the default order. The general GEMV of section 4 and the native SM120 path do not support them.

---

## 3. Dispatch Chain

`MatMulBlockQuantizedFp4Weight::ComputeImpl` tries the cheapest applicable path first. For standard (`weight_prepacked == 0`)
large constant weights on SM 12.x, the TMA GEMV / NVFP4 terms kernels (section 4.1) run first. Next, the
tensor-core decode kernel (`matmul_block_scaled_fp4_decode.cuh`) handles `M <= 16` (or `M <= 128` in passes of up to 32 rows
for `weight_prepacked == 1` with BF16 activations) on SM80+ with `K % 128 == 0`, `N % 16 == 0`, and no bias
(`ORT_FP4_DECODE_GEMV=0` turns it off for default-order weights). Then:

```mermaid
flowchart TD
  A[ComputeImpl] --> T{SM 12.x, constant weights,<br/>block_size == 16, no bias}
  T -- "M <= 32, no input_scale,<br/>or M <= 16" --> TMA[TMA GEMV, 4.1]
  T -- "17 <= M <= 64, or encoded_A,<br/>and constant input_scale" --> V[2 or 3 NVFP4 terms, 4.1]
  T -- no --> W{SM 12.x, prompt option,<br/>input_scale, M >= 65}
  W -- yes --> P[NVFP4 x NVFP4 product, 6]
  W -- no --> G{small M<br/>block_size == 16<br/>K % 32 == 0}
  G -- yes --> GEMV[fused FP4 weight-only GEMV, 4]
  G -- no --> DQ[dequantize B, then cuBLAS GEMM, 5]
```

Sections 4.1 and 6 apply SwiGLU to the sums of a tile before they write it. The
other paths compute the plain product into a staging buffer, from which a second
kernel computes the SwiGLU.

---

## 4. Decode Path - Fused GEMV

`LaunchMatMulBlockQuantizedFp4WeightGemv` is used when:

- `0 < M <= 8`,
- `block_size == 16`,
- `K % 32 == 0`.

Each warp computes one output column `col`. A lane consumes 32 K
elements per iteration, which is exactly two 16-element scale blocks. The kernel
loads:

- 16 packed FP4 bytes from one row of `B`,
- 32 FP16/BF16 activation values from `A`,
- two contiguous E4M3 scale bytes from `weight_scale[col, :]`.

The per-block scales are folded into the partial sums and `weight_scale_2` is
applied once after the warp reduction. Optional bias is fused in lane 0.

### Row tiling

A warp produces `RowsPerBlock` rows of `Y` at once (1, 2 or 4). The packed weight
load and the E2M1 decode are shared by all rows in the tile, which matters for
speculative decoding / MTP verify where `M = N_spec + 1 > 1`. This trades grid
parallelism for reuse, because `M` no longer contributes to `gridDim.y`, so it is
only enabled when the column grid `ceil(N / 8)` covers at least one full wave of
SMs on its own. Measured on H200 (132 SMs, `M = 4`, FP16):

| Shape | N | column blocks | `RowsPerBlock = 4` vs `1` |
| --- | --- | --- | --- |
| `lm_head` | 248320 | 31040 | 615.8 -> 537.7 us (1.15x) |
| shared `down_proj` | 2048 | 256 | 4.30 -> 3.33 us (1.29x) |
| shared `gate_up_proj` | 512 | 64 | 3.47 -> 4.27 us (0.81x) - gated off |

Per-row fp32 accumulation order does not depend on `RowsPerBlock`, so results are
bit-identical across tilings. Set `ORT_FP4_GEMV_ROW_TILING=0` to force
`RowsPerBlock == 1`.

Note that the tensor-core sub-path below takes precedence on SM80+ whenever
`K % 128 == 0`, which covers most production shapes. Row tiling is therefore what
actually runs on pre-SM80 devices or when `K` is not a multiple of 128.

### Tensor-core sub-path (SM80+)

On SM80 and newer, when `K % 128 == 0` and `M <= 8`, the warp reduction above is
replaced by `mma.m16n8k16`, so a warp produces **16 output columns** at once
instead of one. Set `ORT_FP4_GEMV_MMA=0` to fall back to the scalar path.

The scalar path re-reads the whole `A` tile once per output column: at
`RowsPerBlock = 4` a warp pulls 16 KB of activation for 1 KB of weight, a 16:1
amplification that dominates `lm_head`. Producing 16 columns per warp cuts those
re-reads by 16x.

The fragments are free because the **weight goes in the mma `A` slot** and the
**activation in the mma `B` slot**: `B` is `[N, K]` row-major, which is exactly the
`A`-row-major fragment, and `A` is `[M, K]` row-major, which is exactly the
`B`-col-major fragment. No transpose, no `ldmatrix`, no shared-memory staging. The
mma `M` extent becomes the column count (16) and the mma `N` extent becomes `M`.

A lane does not own a whole dot product: with `g = lane >> 2` and `t = lane & 3`,
it supplies the weights of output columns `g` and `g + 8` (the `A` fragment) and
activation row `g` (the `B` fragment), and the accumulator it receives back covers
output rows `2t` and `2t + 1` of those two columns. Loads are therefore keyed off
`g` and stores off `t`; the kernel source carries the full fragment table, and the
`GemvTensorCoreLaneOwnership*` tests probe the mapping with a one-hot activation.

The K axis is then permuted so the four k-slots a lane needs are contiguous in
memory, which is legal because K is a reduction axis and the same permutation is
applied to both operands. A window is 128 K elements = 64 packed bytes; lane
`(g, t)` owns elements `[32t, 32t + 32)`, i.e. one `uint4` of weight and one
`uint4` of activation, spanning exactly two 16-element scale blocks.

Because the mma sums across the four `t` lanes, which hold *different* scale
blocks, the accumulator cannot be flushed per block. The E4M3 scale is instead
folded into the decoded weight before the mma. That is exact in both FP16 and
BF16: E2M1 magnitudes carry 2 significand bits and E4M3 scales carry 4, so the
product needs at most 6, inside FP16's 11 and BF16's 8; the range is safe too
(max `6 * 448 = 2688`, min `0.5 * 2^-9 = 2^-10`).

`KSplit` warps per block take a strided share of the K windows and reduce through
shared memory. Without it, 16 columns per warp yields 16x fewer warps than the
scalar path and the small MLP shapes lose more to idle SMs than they gain. The
launcher targets four waves of SMs before using one-column blocks, and uses eight
waves for four-column blocks when the reduction is long (`K / 128 >= 64`):

| Grid condition | Reduction | Configuration |
|---|---|---|
| four-column grid covers four waves | ordinary or wide enough long reduction | `ColTiles = 4, KSplit = min(2, K / 128)` |
| four-column grid does not cover four waves, but one-column grid does | `K / 128 < 64` | `ColTiles = 1, KSplit = min(2, K / 128)` |
| four-column grid does not cover eight waves, but one-column grid covers four waves | `K / 128 >= 64` | `ColTiles = 1, KSplit = 8` |
| one-column grid does not cover four waves | any | `ColTiles = 1`, up to 16 K-split warps |

The extra grid-wave requirement avoids collapsing a medium-wide GEMV into too
few blocks. On H200, this keeps the Qwen3.8 MTP `N=17408,K=5120` shape at
`KSplit=2,ColTiles=1`, while the long `K=8192` sibling uses `KSplit=8`.

Measured on H200 (132 SMs, `M = 4`, FP16), scalar -> tensor core:

| Shape | N | K | scalar | tensor core | speedup |
| --- | --- | --- | --- | --- | --- |
| `lm_head` | 248320 | 2048 | 537.6 us | 108.3 us | **4.96x** |
| shared `gate_up_proj` | 512 | 2048 | 3.48 us | 2.99 us | 1.17x |
| shared `down_proj` | 2048 | 512 | 3.32 us | 2.52 us | 1.32x |

Over a Qwen3.6 NVFP4 MTP decode step (121 FP4 GEMV launches) this is
0.949 -> 0.448 ms/step, and 9.54 -> 8.99 ms/step end to end.

The fp32 accumulation order differs from the scalar path, so this path is not
bit-identical to it. Max relative error against an fp64 reference is unchanged
(2.4e-04 .. 3.5e-04, i.e. NVFP4 quantization noise, not accumulation noise).

This kernel reads the original unswizzled `[N, K / 16]` scale layout. Experiments
with the native SM120 swizzled scale layout for GEMV were slower; see
[matmul_block_scaled_fp4_experiments.md](matmul_block_scaled_fp4_experiments.md).

### 4.1 Large weights on SM 12.x

On every SM 12.x device (RTX 50, RTX PRO Blackwell and the SM 12.1 RTX/DGX Spark),
products that stream at least 14 MB of constant weights take a kernel that is
limited by the memory of the device (`tma_gemv_sm120.cu`). A block computes 128
columns: TMA copies bring their weights in pieces of 256 K values, a second set of
copies the activations once for all columns, and the first pieces are requested
before the kernel in front has finished. Where fewer than half of the SMs would
have a column tile, two blocks of a cluster share the K range.

- **1 to 16 rows** (up to 32 without `input_scale`): weights are dequantized to
  the type of the activations and multiplied on the FP16/BF16 tensor cores.
- **17 to 64 rows** with a constant `input_scale`: the FP16/BF16 tensor cores of
  an RTX 5090 run at an eighth of the FP4 rate and would limit the product. One
  kernel encodes every activation as `terms` NVFP4 values, and the FP4 tensor cores
  multiply the stored weights with them. Three are as exact as BF16 (error per value
  about 0.1%), two as exact as 8-bit activations (0.9%). The unit of a row's block
  scales is its largest magnitude over 2688, found by a cluster of eight blocks per
  row, so no value clips and the E4M3 scales of the later terms keep the range of
  the row. Activations that come encoded (`encoded_A`, the product inside the gated
  MLP) keep the unit their producer used, `input_scale`, and clip as calibrated.
  Negative E4M3 weight scales, which the default layout allows, move their sign
  into the FP4 codes of their block.

RTX 5090, times in us, BF16 (one graph of 16 products; with the encoding):

| N x K | 16 rows | 32 rows, BF16 | 32 rows, three terms |
|---|---:|---:|---:|
| 39936 x 6656, SwiGLU | 96 | 118 | 98 |
| 6656 x 19968 | 53 | about 88 | 54 |
| 8704 x 6656 | 23 | 32 | 26 |

Verifying a draft tree of 32 rows therefore takes 1.06x the step of 16 rows.
`ORT_TMA_GEMV=0` turns these kernels off.

### 4.2 Encoded activations and the fused MLP

The encoding kernel in front of every product costs about 3 us, much of it launch
overhead. Two changes to a graph remove it, both for 2 to 64 rows on SM 12.x; other
devices and row counts take the paths they had.

- `SandwichNorm` (`terms`, `encoding_scale`, `encoded_Y`) and `PagedAttention` (`terms`,
  `encoding_scale`, `encoded_output`) write their result a second time, in NVFP4 values.
  `encoded_A` takes it. The scale must be the constant `input_scale` of the product, and
  `terms` must be the same in both. The tensor is empty where the producer does not
  write it; the product then encodes `A` itself. With `encoded_A`, products of 2 to 16
  rows take the FP4 tensor cores as well.
- `GatedMlpBlockQuantizedFp4Weight` is the gate/up product with SwiGLU and the down
  product in one operator. Both kernels run side by side: a block of the first writes
  its columns in NVFP4 values and sets a flag, and a block of the second has its
  weights in shared memory by the time the flags of its K range are set. Its inputs are
  `A`, the four weight inputs of each product, and `encoded_A`.

RTX 5090, Muse Glimmer 1.5 30B NVFP4 (52 layers), time of a speculative step with 16
nodes verified, including the drafter:

| Graph | ms per step |
|---|---:|
| separate operators, three terms | 14.62 |
| fused MLP and encoded activations, three terms | 14.03 |
| the same with two terms | 13.54 |

The KL divergence from the BF16 model is 0.0492 with three terms and 0.0495 with two.

---

## 5. Default Path - Dequantize + cuBLAS

When none of the other paths applies, the operator uses a
portable weight-only fallback:

1. `LaunchDequantizeNvFp4` expands `B` into a scratch `[N, K]` buffer of the
   activation type (FP16 or BF16).
2. cuBLAS computes `Y = A * B_dequant^T`.
3. `LaunchAddBiasNvFp4` adds optional bias.

This path keeps full-precision activations and runs on CUDA devices with NVFP4
conversion intrinsic support in the configured CUDA toolkit. It is the default
prefill path unless the option of section 6 is set.

### 5.1 Vectorized dequantization

When `K % 8 == 0` and `block_size` is even - the layout every real NVFP4 model
uses - `LaunchDequantizeNvFp4` picks `DequantizeNvFp4Vec8Kernel` instead of the
scalar kernel. Each thread owns exactly one 8-element K chunk of one row, so a
warp issues one contiguous 128-byte packed load and one contiguous 512-byte
store. Widening the per-thread chunk beyond one `uint4` store was measured to be
about 2x slower because each store instruction then strides across lanes
(1.9 vs 3.9 TB/s on H200). The row index comes from `blockIdx.y`, which removes
the 64-bit division of the scalar kernel, `weight_scale_2` is hoisted into a
register, and codes are decoded with the same branch-free `Fp4Cvt` `prmt`
lookup the decode GEMV uses rather than the software-emulated
`__nv_cvt_fp4x2_to_halfraw2()`.

The output is bitwise identical to the scalar kernel. Measured on H200 for
`M = 1024`, BF16, `block_size = 16` (median dequant kernel time):

| N | K | scalar | vectorized | speedup |
|---:|---:|---:|---:|---:|
| 4096 | 4096 | 60.7 us | 15.5 us | 3.93x |
| 6144 | 2048 | 46.1 us | 12.1 us | 3.81x |
| 2048 | 6144 | 46.2 us | 11.9 us | 3.88x |

The scalar kernel remains for odd `block_size` or `K % 8 != 0`.

---

## 6. Prompts on the FP4 Tensor Cores

`ep.cuda.matmul_fp4_w4a4_prefill` = `1` lets products of at least 65 rows round
their activations to NVFP4 on SM 12.x. They need `input_scale`, `block_size == 16`,
`K % 128 == 0`, `N % 64 == 0` and no bias; captured CUDA graphs keep the other
paths. The kernels, three per product:

1. `RepackWeightScalesKernel` writes the weight scales in the order in which the
   MMAs read them, into scratch (1% of the time; keeping them would cost a ninth of
   the weights).
2. `QuantizeRowsKernel` encodes the activations, `input_terms` NVFP4 values each.
3. `MultiplyKernel`: a block computes 256 rows x 128 columns. TMA copies stream the
   weights in their stored layout, and a second term is multiplied in the same pass.

RTX 5090 at 4096 rows, one term: 1.28 to 1.43 PFLOPS (a 4-bit multiply-add counted
as two), e.g. 1.7 ms for 39936 x 6656 with SwiGLU.

Rounding changes the result: with random activations, the relative error of the
product is about 0.1 with one term and 0.01 with two. Checkpoints released in NVFP4
are calibrated for one term in the projections they carry an `input_scale` for.

---

## 7. Options

| Session option / variable | Default | Meaning |
|----------|---------|---------|
| `ep.cuda.matmul_fp4_w4a4_prefill`, `ORT_MATMUL_FP4_W4A4_PREFILL` | `0` | `1` rounds the activations of prompts to NVFP4 (section 6). The session option overrides the variable. |
| `ORT_TMA_GEMV` | `1` | `0` turns off the kernels of sections 4.1 and 4.2, also for `MatMulNBits`. |
| `ORT_FP4_DECODE_GEMV` | `1` | Set to `0` to skip the tensor-core decode kernel for up to 16 rows (weights in the default order only). |
| `ORT_FP4_GEMV_MMA` | `1` | Set to `0` to disable the decode GEMV tensor-core sub-path (`mma.m16n8k16`, SM80+, `K % 128 == 0`) and use the scalar warp-reduction path. |
| `ORT_FP4_GEMV_ROW_TILING` | `1` | Set to `0` to force `RowsPerBlock == 1` in the scalar decode GEMV. |
| `ORT_FP4_GEMV_KSPLIT` | `0` | Benchmark override for the tensor-core GEMV K-split value (`1, 2, 4, 8, or 16`). |
| `ORT_FP4_GEMV_COL_TILES` | `0` | Benchmark override for tensor-core GEMV column tiles (`1` or `4`). |
| `ORT_FP4_GEMV_MATCH_N` / `ORT_FP4_GEMV_MATCH_K` | `0` | Restrict the two benchmark overrides to one `N`/`K` shape; zero means any shape. |

---

## 8. Testing and Benchmarking

The commands below use two environment variables so they can be copied without
editing developer-specific paths. Set them once to your repo root and build
output directory:

```bash
export ORT_REPO=$(git rev-parse --show-toplevel)
export ORT_BUILD="$ORT_REPO/build/cu130/Release"
```

Focused C++ tests:

```bash
CUDA_VISIBLE_DEVICES=0 "$ORT_BUILD/onnxruntime_provider_test" \
  --gtest_filter='MatMulBlockQuantizedFp4WeightOpTest.*'
```

The `Gemv*` cases cover the decode path and the `PrefillDequant*` cases cover the
dequantize + cuBLAS path, with `M > 8` so the GEMV is skipped: `*Vectorized*` for
`DequantizeNvFp4Vec8Kernel` and `OddBlockSize` / `KNotMultipleOf8` for the scalar
fallback, each in both FP16 and BF16. `LargeConstantWeights` covers sections 4.1
and 6.

Python harness examples:

```bash
# Decode GEMV
cd /tmp && PYTHONPATH="$ORT_BUILD" CUDA_VISIBLE_DEVICES=0 \
  python "$ORT_REPO/onnxruntime/test/python/contrib_ops/profile_matmul_block_scaled.py" \
  --op fp4 --activation-dtype fp16 --m 1 --n 11008 --k 4096 --warmup 100 --repeat 500

# Default prefill: dequantize + cuBLAS
cd /tmp && PYTHONPATH="$ORT_BUILD" CUDA_VISIBLE_DEVICES=0 \
  python "$ORT_REPO/onnxruntime/test/python/contrib_ops/profile_matmul_block_scaled.py" \
  --op fp4 --activation-dtype fp16 --m 16 --n 11008 --k 4096 --warmup 50 --repeat 200

# Prompt with NVFP4 activations (SM 12.x)
cd /tmp && PYTHONPATH="$ORT_BUILD" CUDA_VISIBLE_DEVICES=0 \
  ORT_MATMUL_FP4_W4A4_PREFILL=1 \
  python "$ORT_REPO/onnxruntime/test/python/contrib_ops/profile_matmul_block_scaled.py" \
  --op fp4 --activation-dtype fp16 --m 1024 --n 11008 --k 4096 --warmup 50 --repeat 200
```

After rebuilding `libonnxruntime_providers_cuda.so`, sync the provider into the
Python load locations before Python benchmarks:

```bash
cp "$ORT_BUILD/libonnxruntime_providers_cuda.so" \
  "$ORT_BUILD/onnxruntime/capi/libonnxruntime_providers_cuda.so"
cp "$ORT_BUILD/libonnxruntime_providers_cuda.so" \
  "$ORT_BUILD/build/lib/onnxruntime/capi/libonnxruntime_providers_cuda.so"
```
