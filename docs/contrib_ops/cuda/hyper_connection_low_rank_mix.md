# CUDA HyperConnectionLowRankMix decode tuning

By default, the CUDA kernel has two implementations. The operator schema, output layout, and
accumulation semantics are identical for both.

* **Fused path** (two kernels, `HcDownKernel` + `HcUpPreKernel`): 16-bit types
  (FP16/BF16), compute capability 8.0+, `rows <= 8`, `num_branches` in
  {1, 2, 4, 8}, `hidden % 8 == 0`, `hidden <= 4096`, `rank % 8 == 0`,
  `8 <= rank <= 512`, and 16-byte aligned tensors. The row group handled by one
  CTA depends on the row count (down rows x up rows):

  | rows | row groups |
  | ---- | ---------- |
  | 1    | 1 x 1      |
  | 2..7 | 2 x 2 (this includes four-row inputs) |
  | 8    | 4 x 2      |

  The 4 x 2 configuration is the speculative-decode shape for 8 rows
  (`batch * speculative tokens`). The fused path has no dedicated four-row
  configuration, and the row grouping is not configurable.
* **Unfused path** (any other shape, any type): branch-wise RMS norm, cuBLAS GEMMs
  with FP32 accumulation, and elementwise kernels. It supports an arbitrary
  `num_branches`, any row count, and unaligned tensors. 16-bit inputs with
  `hidden % 8 == 0`, `hidden <= 4096` and 16-byte aligned tensors use vectorized
  norm and pre-mix kernels. The inject GEMV and post-gate are fused in one
  deterministic kernel: a four-row kernel for 16-bit `num_branches == 4` with an
  8-byte aligned `inject_weight`, otherwise a one-row kernel tiled over groups of
  eight branches (so `num_branches > 8` is supported).

## Opt-in HC8 decode

With `ep.cuda.hyper_connection_hc8=1`, eligible constant down and up weights are
packed in INT8 with one FP16 scale per 32 rows. For `rows = 8`, `num_branches = 4`,
BF16, and `(hidden, rank)` of `(2560, 320)` or `(2048, 256)`:

* **SM 9.0+ (Hopper / Blackwell)**: uses the cluster-fused `HcDownHc8Tc8Kernel` +
  `HcUpPreHc8Tc8Kernel` pair when the device and loaded image support 8-CTA clusters
  (otherwise falls back to the non-cluster `Tc8Hc8` pair, or when
  `ORT_HC8_NONCLUSTER=1`).
* **SM 8.x (Ampere / Ada), `rows = 8, num_branches = 4, hidden = 2048, rank = 256`**:
  Uses the split HC8 path when `pre_output` is 4-byte aligned. An unaligned
  `pre_output` or `ORT_HC8_NONCLUSTER=1` selects the `Tc8Hc8` pair instead.
  1. `NormVec8FixedKernel` optionally post-mixes the streams and materializes
     the BF16 branch-wise RMSNorm result before any projection.
  2. `HcDownSplitKernel` reads one quarter of a normalized branch (512 features)
     per block and emits FP32 down and inject projection partial sums.
  3. `HcReduceSplitKernel` sums all slices once, writes `post_gate`, and stores
     the BF16 ScaledSiLU-activated `[8, 256]` bottleneck.
  4. `HcUpSplitKernel` projects that bottleneck and uses the same normalized
     BF16 streams in the sigmoid and PreMix epilogue.

  The split path uses `67,072` floats (262 KiB) of scratch for
  `partial[8][16][260]`, `activated[8][256]` (BF16), and
  `normalized[8][4][2048]` (BF16).
## Lazy pre-norm prefill (SM 9.0)

RMSNorm multiplies every row of a branch by one number, so it can be applied after the matrix product instead of before
it: `(s * inv_rms * norm_scale) @ down = inv_rms * (s @ (norm_scale * down))`. On SM 9.0 with at least 1,024 rows, BF16,
`num_branches = 4`, `hidden = 2048`, `rank = 256` and hc8 down and up weights
(`ep.cuda.hyper_connection_hc8=1`), the kernels in
[hyper_connection_lazy_norm_sm90.cu](../../../onnxruntime/contrib_ops/cuda/bert/hyper_connection_lazy_norm_sm90.cu) use
this to fuse the post-mix and the norm into the down GEMM (the squares are added up while the tensor cores run), and the
sigmoid and the pre-mix into the up GEMM. The normalized streams and the up projection (134 MB each for 8,192 rows) are
never written to device memory.

The path is opt-in: set `ep.cuda.hyper_connection_lazy_norm=1` (or `ORT_HC_LAZY_NORM=1`). It then takes precedence over
`ep.cuda.hyper_connection_hc8_fused_up`. `streams_out` is bit-identical to the
cuBLAS path; `pre_output` and `post_gate` differ by rounding, because fewer intermediates are rounded to BF16. Each
branch is multiplied by its gate before it is added to the others. The gates are computed with `ex2.approx` and
`rcp.approx`, whose relative error on an H200 is below 4e-6 down to gates of 2^-126 (smaller ones are zero). With gate
inputs from -80 to -2, the largest error of `pre_output` against FP64 is about a fifth of that of the cuBLAS path, which
also rounds `up` and the gate to BF16.

The operator checks once per device that the SM 9.0 image of the kernels loads and that they get their shared memory;
otherwise the other prefill paths run. A run that uses the path says so in a VERBOSE log message.

`norm_scale` is folded into the weights. `norm_scale * down` is rounded to BF16, which changes each hc8 down weight by
less than 2^-8 of it, within the bound of the hc8 rounding itself (1/254 of the largest weight of its group of 32).
`norm_scale * inject_weight` is kept as the sum of two BF16 numbers, which is exact from 2^-118 on. Because the streams
are multiplied before they are normalized, the raw products must stay in the FP32 range. The path therefore also needs
`norm_scale` and `inject_weight` as constant initializers, and it falls back to the cuBLAS path unless `max|norm_scale|`
times the largest 2-norm of a branch's column of the inject weights, and of the hc8 down weights (below 2^28.5 with
finite FP16 scales), is at most 2^62. Any row whose sum of squares is finite in FP32 then keeps every product and
partial sum below 2^127. If the sum of squares of a branch overflows, normalizing first gives zeros, or NaN where the
branch is infinite; the down kernel checks such a row for infinities and gives the same result. `epsilon` must be
positive, so that squares that underflow do not make `inv_rms` infinite.

A folded weight can also underflow. BF16 has no bits below 2^-133, so each one can lose up to 2^-134. Because the
magnitudes of a normalized branch add up to at most 2,048, the products of a row lose about 2^-121 at most with the
usual `epsilon`, and less than 2^-60 with any, whatever the weights and streams are. Only a tiny `gate_div` or a huge
`silu_alpha` could make that visible, so the path falls back unless `|gate_div| >= 2^-40` and `|silu_alpha| <= 2^8`. The
input of a gate then changes by less than 2^-20.

H200, one node, random BF16 inputs (error of `pre_output` relative to an FP64 evaluation in parentheses):

| rows  | cuBLAS path        | lazy pre-norm      |
| ----- | ------------------ | ------------------ |
| 8,192 | 389 µs (2.6e-3)    | 245 µs (1.7e-3)    |
| 4,096 | 218 µs (2.6e-3)    | 129 µs (1.7e-3)    |
| 2,048 | 132 µs (2.6e-3)    | 96 µs (1.7e-3)     |
| 1,024 | 84 µs (2.6e-3)     | 80 µs (1.7e-3)     |

Qwen4-35B-A3B INT4 on an H200, SPEED-Bench median TTFT at 8K / 32K / 100K prompt tokens: 366 / 1,524 / 5,879 ms with the
cuBLAS path, 379 / 1,592 / 6,063 ms with `ep.cuda.hyper_connection_hc8_fused_up=1`, 351 / 1,475 / 5,700 ms with this path.

## Opt-in HC8 prefill

With `ep.cuda.hyper_connection_hc8=1`, eligible constant down and up weights are
packed in INT8 with one scale per 32 inputs. Set
`ep.cuda.hyper_connection_hc8_fused_up=1` to also quantize the down projection's
output (one scale per row) for the fused INT8 up kernel, which is eligible
starting at 64 rows.

On SM 12.0+ with at least 256 rows, `ep.cuda.hyper_connection_hc8_w8a8_down_prefill=1`
additionally quantizes the normalized streams to INT8 with one scale per row and
requantizes the down weights with one scale per column. The INT8 streams feed the
down GEMM, the pre-output mix, and the injection gate, and no 16-bit copy of the
normalized streams is written: that halved stream traffic is where the time is
saved. (An INT8 down GEMM that kept the 16-bit streams for the pre-output mix and
the injection measured no faster than the fused up path alone.) The trade-off is
that a large normalized value lowers the precision of the smaller values in its
row. Rows whose normalized streams are not finite are recomputed from the inputs
in 16 bits, so signed infinities and NaN propagate as they do without the option.
The projection keeps the grouped weights (the fused up path) when a group scale
is not finite, when the group scales of a column differ by more than 127x, or, for
float16, when a grouped weight decodes beyond the float16 range. Rows run in chunks
of 8,192, which bounds the scratch (about 84 MiB for C = 4, H = 2048, R = 256).
The option is off by default, accepts `0` or `1`, and overrides
`ORT_HC8_W8A8_DOWN_PREFILL`.

## Environment variables

Read once per process, so set it before starting it.

* `ORT_HYPER_CONNECTION_PDL` (default `1`): controls Hopper programmatic dependent
  launch (`cudaLaunchAttributeProgrammaticStreamSerialization`) between `HcDownKernel`
  and `HcUpPreKernel` of the fused path. It applies on `SM90+` with CUDA 12.3+, when the
  weight inputs (`norm_scale`, `down_weight`, `up_weight`, `inject_weight`) are
  constant initializers; `0` forces plain launches.

`ProjectedSigmoidGateMulKernel`
([gated_add_impl.cu](../../../onnxruntime/contrib_ops/cuda/bert/gated_add_impl.cu)),
which precedes `HcDownKernel` in the Qwen3.8 decode graph, issues
`griddepcontrol.launch_dependents` at its start on `SM90+`. When `HcDownKernel`
is launched with PDL, its prologue (constant-weight prefetch) then overlaps with
the gate-mul kernel, while its reads of the gate-mul output still wait for
`griddepcontrol.wait`. The trigger has no effect for plain launches, changes no
result and has no switch. Together with the same early trigger in the fpA_intB GEMV
kernels (MatMulNBits) it shortened a Qwen3.8-Flash-Next `S = 8` decode cycle by 1.4-1.7% in a
preliminary end-to-end A/B on an H200 (one round, not alternated, no confidence interval).

`SigmoidF32` evaluates `expf(-|v|)` once and selects the numerator,
`e = expf(-|v|); (v >= 0 ? 1 : e) / (1 + e)`. The textbook two-branch form passes the
same argument to `expf` (`-v` for `v >= 0`, `v` otherwise), so the result is
bit-identical for all 2^32 `float` values (checked exhaustively in a standalone harness,
no fast-math). The branch itself was the cost: in the prefill pre-mix neighbouring
elements have different signs, so nearly every warp executed both sides. For hidden
2560, 4 branches and an 8192-token prefill chunk on an H200, `PreMixVec8Kernel` takes
82.7 µs instead of 112.1 µs per launch and `ScaledSiluKernel` 6.1 µs instead of 7.3 µs.
The TTFT shortened by 0.3-1.1% in a preliminary end-to-end A/B (median of 5 repetitions,
faster in 9 of 9 package and context cells), which is about the size of the roughly 1%
noise between repetitions, so the kernel times are the firmer evidence. The fused decode
kernels call the same function for at most eight rows, and decode time is unchanged within
the noise of 0.3%.

The rank-320 decode test (`HyperConnectionLowRankMixTest.FusedDecodeShapeRank320`)
covers 1, 2, 3, 4, 7 and 8 rows.

## Benchmark

rc3 model, INT4, H200, DFlash2 S=8 decode, ms per cycle at 2K / 8K / 32K context
(5 repetitions, noise about +-0.03 ms):

| configuration                      | 2K    | 8K    | 32K   |
| ---------------------------------- | ----- | ----- | ----- |
| default (4 x 2 rows, PDL on)       | 14.93 | 15.07 | 15.30 |
| 2 x 2 rows for 8 rows              | 15.00 | 15.11 | 15.38 |
| `ORT_HYPER_CONNECTION_PDL=0`       | 15.09 | 15.25 | 15.48 |

The PDL comparison pass measured 14.92 / 15.10 / 15.33 ms with PDL against
15.09 / 15.25 / 15.48 ms without, so PDL gives about 1%. The 2 x 2 variant for 8 rows
was 0.04-0.08 ms slower, so the row grouping is fixed at 4 x 2 and is no longer
configurable.
