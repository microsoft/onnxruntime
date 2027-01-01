// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace onnxruntime {
namespace contrib {
namespace cuda {

// Largest decode tile (rows) that tail expert substitution handles; covers speculative verify steps.
constexpr int kQMoETailSubstitutionMaxRows = 16;

struct QMoEOffloadTelemetry {
  uint64_t layer_calls;
  uint64_t zero_cold_short_circuits;
  uint64_t cold_routes;
  uint64_t substituted_routes_count[kQMoETailSubstitutionMaxRows];
  uint64_t zero_cold_conversions_count[kQMoETailSubstitutionMaxRows];
  int last_route_count;
  int last_cold_count;
  int last_indices[256];
  float last_weights[256];
};

void LaunchSoftmaxTopK(
    const float* logits,
    float* topk_scales,
    int* topk_indices,
    int num_rows,
    int num_experts,
    int k,
    bool normalize_scales,
    cudaStream_t stream,
    float min_expert_weight = 0.0f,
    bool renormalize_after_prune = false);

void LaunchSoftmaxTopK(
    const half* logits,
    float* topk_scales,
    int* topk_indices,
    int num_rows,
    int num_experts,
    int k,
    bool normalize_scales,
    cudaStream_t stream,
    float min_expert_weight = 0.0f,
    bool renormalize_after_prune = false);

void LaunchSoftmaxTopK(
    const __nv_bfloat16* logits,
    float* topk_scales,
    int* topk_indices,
    int num_rows,
    int num_experts,
    int k,
    bool normalize_scales,
    cudaStream_t stream,
    float min_expert_weight = 0.0f,
    bool renormalize_after_prune = false);

void LaunchSigmoidBiasTopK(
    const void* logits,
    int logits_dtype,
    const void* router_bias,
    int bias_dtype,
    float* topk_scales,
    int* topk_indices,
    int num_rows,
    int num_experts,
    int k,
    bool normalize_scales,
    float routed_scaling_factor,
    cudaStream_t stream,
    float min_expert_weight = 0.0f,
    bool renormalize_after_prune = false);

// Decode-only fused routing: softmax + top-k (bit-identical to LaunchSoftmaxTopK) and the (expert, token)-sorted expert
// maps of fusedBuildExpertMapsSortFirstToken in one single-CTA launch. Returns false (nothing launched) outside its
// envelope: (1..8 rows, 512 experts, k in {1, 2, 4, 6, 8, 10}) or (1..8 rows, 256 experts, k in {1, 2, 4, 6, 8}),
// 8-byte aligned logits. CanUseFusedRouteMaps checks only the shape part of the 512-expert envelope, which is the one
// shared with the generic runner; the 256-expert kernel is used by the NVFP4 GEMV decode path alone.
bool CanUseFusedRouteMaps(int64_t num_rows, int64_t num_experts, int64_t k);
bool LaunchFusedRouteMaps(const half* logits, float* topk_scales, int* topk_indices, int* permuted_row_to_unpermuted_row,
                          int* unpermuted_row_to_permuted_row, int* permuted_expert, int64_t* expert_first_token_offset,
                          int num_rows, int num_experts, int k, bool normalize_scales, bool pdl, cudaStream_t stream,
                          const int64_t* d_active_rows = nullptr);
bool LaunchFusedRouteMaps(const __nv_bfloat16* logits, float* topk_scales, int* topk_indices,
                          int* permuted_row_to_unpermuted_row, int* unpermuted_row_to_permuted_row,
                          int* permuted_expert, int64_t* expert_first_token_offset, int num_rows, int num_experts,
                          int k, bool normalize_scales, bool pdl, cudaStream_t stream,
                          const int64_t* d_active_rows = nullptr);

bool LaunchFusedInt3RouteGroups(const half* logits, float* topk_scales, int* topk_indices, int2* route_groups,
                                int num_rows, int num_experts, int k, bool normalize_scales, cudaStream_t stream);
bool LaunchFusedInt3RouteGroups(const __nv_bfloat16* logits, float* topk_scales, int* topk_indices, int2* route_groups,
                                int num_rows, int num_experts, int k, bool normalize_scales, cudaStream_t stream);
void LaunchBuildInt3RouteGroups(const int* topk_indices, int2* route_groups, int num_pairs, cudaStream_t stream);

cudaError_t LaunchQMoEOffloadGather(
    const half* input, const int* route_ids, half* gathered,
    int route_count, int hidden_size, int k, cudaStream_t stream);
cudaError_t LaunchQMoEOffloadGather(
    const __nv_bfloat16* input, const int* route_ids, __nv_bfloat16* gathered,
    int route_count, int hidden_size, int k, cudaStream_t stream);

cudaError_t LaunchQMoEOffloadScatter(
    const half* wave_output, const int* route_ids, half* contributions,
    int route_count, int hidden_size, int tile_rows, int k, cudaStream_t stream);
cudaError_t LaunchQMoEOffloadScatter(
    const __nv_bfloat16* wave_output, const int* route_ids, __nv_bfloat16* contributions,
    int route_count, int hidden_size, int tile_rows, int k, cudaStream_t stream);

cudaError_t LaunchQMoEOffloadMetadata(
    float* unit_scales, int* identity_permutation, int route_count, cudaStream_t stream);

cudaError_t LaunchQMoEOffloadSourceRows(
    int* source_rows, int route_count, int k, cudaStream_t stream);

// `source_row_count` is the number of valid rows of `wave_bias`; a `compact_experts` entry outside [0, source_row_count)
// yields a zero bias row.
cudaError_t LaunchQMoEOffloadScatterBias(
    const half* wave_bias, const int* compact_experts, const int* route_ids, half* route_bias,
    int route_count, int hidden_size, int source_row_count, cudaStream_t stream);
cudaError_t LaunchQMoEOffloadScatterBias(
    const __nv_bfloat16* wave_bias, const int* compact_experts, const int* route_ids, __nv_bfloat16* route_bias,
    int route_count, int hidden_size, int source_row_count, cudaStream_t stream);

// `expert_slot` has `num_experts` entries. A routed index outside [0, num_experts) is classified as a miss (never
// reads `expert_slot`) and is forwarded unchanged through `host_indices_out` so the host can reject the invocation.
cudaError_t LaunchQMoEOffloadClassify(
    int* topk_indices, const int* expert_slot, int num_experts, int route_count, int row_count,
    int* hit_ids, int* hit_compact, int* hit_flag, cudaStream_t stream,
    int dummy_slot = 0, float* unit_scales = nullptr, int* identity_permutation = nullptr,
    int k_for_source_rows = 0, int* host_indices_out = nullptr,
    const void* input_dev = nullptr, void* host_input_out = nullptr, int input_vec4_count = 0,
    uint64_t* doorbell_seq_dev = nullptr, volatile uint64_t* doorbell_req_host = nullptr,
    volatile int32_t* doorbell_tile_rows_host = nullptr, int tile_rows = 0,
    bool skip_zero_cold = false, volatile uint64_t* doorbell_done_host = nullptr,
    QMoEOffloadTelemetry* telemetry = nullptr,
    float* topk_scales_for_cold_prune = nullptr, float min_cold_expert_weight = 0.0f,
    int top_k_for_cold_prune = 0, const float* topk_scales_for_telemetry = nullptr,
    const int* peer_expert_slot = nullptr, volatile uint64_t* peer_doorbell_req_host = nullptr,
    int num_peers = 0, const int64_t* d_active_rows = nullptr);

cudaError_t LaunchQMoETailSubstitution(
    const float* logits, float* topk_scales, int* topk_indices, const int* expert_slot,
    int num_rows, int num_experts, int k, int min_rank, float threshold,
    bool normalize_scales, cudaStream_t stream, QMoEOffloadTelemetry* telemetry = nullptr,
    const int64_t* d_active_rows = nullptr);
cudaError_t LaunchQMoETailSubstitution(
    const half* logits, float* topk_scales, int* topk_indices, const int* expert_slot,
    int num_rows, int num_experts, int k, int min_rank, float threshold,
    bool normalize_scales, cudaStream_t stream, QMoEOffloadTelemetry* telemetry = nullptr,
    const int64_t* d_active_rows = nullptr);
cudaError_t LaunchQMoETailSubstitution(
    const __nv_bfloat16* logits, float* topk_scales, int* topk_indices, const int* expert_slot,
    int num_rows, int num_experts, int k, int min_rank, float threshold,
    bool normalize_scales, cudaStream_t stream, QMoEOffloadTelemetry* telemetry = nullptr,
    const int64_t* d_active_rows = nullptr);
cudaError_t LaunchQMoESigmoidTailSubstitution(
    const void* logits, int logits_dtype, const void* router_bias, int bias_dtype,
    float* topk_scales, int* topk_indices, const int* expert_slot,
    int num_rows, int num_experts, int k, int min_rank, float threshold,
    bool normalize_scales, float routed_scaling_factor,
    cudaStream_t stream, QMoEOffloadTelemetry* telemetry = nullptr,
    float routing_epsilon = 0.0f, const int64_t* d_active_rows = nullptr);
cudaError_t LaunchQMoERemapExpertIndicesInPlace(
    int* expert_indices, const int* slot_table_dev, int64_t count, cudaStream_t stream);
cudaError_t LaunchQMoEOffloadMerge(
    const half* wave_output, const half* cpu_rows, const int* hit_flag, half* contributions,
    int route_count, int hidden_size, int tile_rows, int k, cudaStream_t stream,
    const uint64_t* doorbell_seq_dev = nullptr, const volatile uint64_t* doorbell_done_host = nullptr,
    const volatile uint64_t* peer_doorbell_done_host = nullptr, int num_peers = 0);
cudaError_t LaunchQMoEOffloadMerge(
    const __nv_bfloat16* wave_output, const __nv_bfloat16* cpu_rows, const int* hit_flag, __nv_bfloat16* contributions,
    int route_count, int hidden_size, int tile_rows, int k, cudaStream_t stream,
    const uint64_t* doorbell_seq_dev = nullptr, const volatile uint64_t* doorbell_done_host = nullptr,
    const volatile uint64_t* peer_doorbell_done_host = nullptr, int num_peers = 0);

cudaError_t LaunchQMoEOffloadMergeFinalizeCombine(
    const __nv_bfloat16* wave_output, const __nv_bfloat16* cpu_rows, const int* hit_flag,
    const float* scales, __nv_bfloat16* routed_out, __nv_bfloat16* shared_out,
    int hidden_size, int tile_rows, int k, cudaStream_t stream,
    const uint64_t* doorbell_seq_dev = nullptr, const volatile uint64_t* doorbell_done_host = nullptr,
    int trigger = 0, const volatile uint64_t* peer_doorbell_done_host = nullptr, int num_peers = 0);

cudaError_t LaunchQMoEPeerWaitAndClassify(
    const int* host_indices_mapped, const void* host_input_mapped, int input_vec4_count,
    const volatile uint64_t* peer_req_mapped, uint64_t* d_peer_last_seq,
    const int* d_peer_expert_slot, int num_experts, int route_count, int k,
    int* d_peer_orig_indices, int* d_peer_hit_ids, int* d_peer_hit_compact, int* d_peer_is_hit,
    void* d_peer_input, cudaStream_t peer_stream, const volatile int32_t* cancel_flag);

cudaError_t LaunchQMoEPeerScatterAndDone(
    const half* d_peer_wave_output, half* host_result_mapped,
    const int* d_peer_is_hit, const uint64_t* d_peer_last_seq,
    unsigned int* d_peer_arrive, volatile uint64_t* peer_done_mapped,
    int route_count, int hidden_size, int tile_rows, int k, cudaStream_t peer_stream);
cudaError_t LaunchQMoEPeerScatterAndDone(
    const __nv_bfloat16* d_peer_wave_output, __nv_bfloat16* host_result_mapped,
    const int* d_peer_is_hit, const uint64_t* d_peer_last_seq,
    unsigned int* d_peer_arrive, volatile uint64_t* peer_done_mapped,
    int route_count, int hidden_size, int tile_rows, int k, cudaStream_t peer_stream);

// FP32 partial sums from peer GPUs, laid out [tile_rows, hidden_size], added before the final cast.
constexpr int kQMoEMaxPeerPartials = 8;
struct QMoEPeerPartials {
  const float* ptr[kQMoEMaxPeerPartials];
  int count;
};

cudaError_t LaunchQMoEPrefillFinalizeSparseRoutes(
    const half* contributions, const half* route_bias, const float* scales,
    half* output, int tile_rows, int hidden_size, int k, cudaStream_t stream,
    const QMoEPeerPartials* peer_partials = nullptr);
cudaError_t LaunchQMoEPrefillFinalizeSparseRoutes(
    const __nv_bfloat16* contributions, const __nv_bfloat16* route_bias, const float* scales,
    __nv_bfloat16* output, int tile_rows, int hidden_size, int k, cudaStream_t stream,
    const QMoEPeerPartials* peer_partials = nullptr);

cudaError_t LaunchQMoEPrefillFinalizeSparseRoutesF32(
    const half* contributions, const half* route_bias, const float* scales,
    float* output, int tile_rows, int hidden_size, int k, cudaStream_t stream);
cudaError_t LaunchQMoEPrefillFinalizeSparseRoutesF32(
    const __nv_bfloat16* contributions, const __nv_bfloat16* route_bias, const float* scales,
    float* output, int tile_rows, int hidden_size, int k, cudaStream_t stream);

cudaError_t LaunchQMoESharedExpertCombine(
    __nv_bfloat16* shared_out, const __nv_bfloat16* routed_out,
    int count, int trigger, cudaStream_t stream);
void LaunchSparseMixerTop2(
    const float* input,
    float* output,
    int* indices,
    int* source_rows,
    int num_rows,
    int num_experts,
    cudaStream_t stream);

void LaunchSparseMixerTop2(
    const half* input,
    float* output,
    int* indices,
    int* source_rows,
    int num_rows,
    int num_experts,
    cudaStream_t stream);

void LaunchSparseMixerTop2(
    const __nv_bfloat16* input,
    float* output,
    int* indices,
    int* source_rows,
    int num_rows,
    int num_experts,
    cudaStream_t stream);

void LaunchQMoEPrePackZP(
    const uint8_t* zp,
    const float* scales,
    float* output,
    int num_elements,
    cudaStream_t stream);

void LaunchQMoEPrePackZP(
    const uint8_t* zp,
    const half* scales,
    half* output,
    int num_elements,
    cudaStream_t stream);

void LaunchQMoEPrePackZP(
    const uint8_t* zp,
    const __nv_bfloat16* scales,
    __nv_bfloat16* output,
    int num_elements,
    cudaStream_t stream);

// Fills a buffer with a constant value (used to build a per-block float zero-point from the scalar
// fractional zero_point_offset for the dense int dequant path).
void LaunchQMoEConstantFill(float* output, int num_elements, float value, cudaStream_t stream);
void LaunchQMoEConstantFill(half* output, int num_elements, float value, cudaStream_t stream);
void LaunchQMoEConstantFill(__nv_bfloat16* output, int num_elements, float value, cudaStream_t stream);

void LaunchQMoEPrePackPacked4BitZPKernel(
    const uint8_t* packed_zp,
    const float* scales,
    float* output,
    int num_elements,
    int N,
    cudaStream_t stream);

void LaunchQMoEPrePackPacked4BitZPKernel(
    const uint8_t* packed_zp,
    const half* scales,
    half* output,
    int num_elements,
    int N,
    cudaStream_t stream);

void LaunchQMoEPrePackPacked4BitZPKernel(
    const uint8_t* packed_zp,
    const __nv_bfloat16* scales,
    __nv_bfloat16* output,
    int num_elements,
    int N,
    cudaStream_t stream);

void LaunchQMoEPrePackOffsetBias(
    const uint8_t* zp,
    const float* scales,
    float* output,
    int num_elements,
    float offset,
    cudaStream_t stream);

void LaunchQMoEPrePackOffsetBias(
    const uint8_t* zp,
    const half* scales,
    half* output,
    int num_elements,
    float offset,
    cudaStream_t stream);

void LaunchQMoEPrePackOffsetBias(
    const uint8_t* zp,
    const __nv_bfloat16* scales,
    __nv_bfloat16* output,
    int num_elements,
    float offset,
    cudaStream_t stream);

// Batched 4-bit packed zero-point scaled bias computation.
// ZP layout: [experts, n, packed_k_blocks] (packed_k_blocks = (k_blocks+1)/2)
// Scale/Output layout: [experts, k_blocks, n]
// Computes: output[e][row][col] = scale[e][row][col] * (-unpack4(zp[e][col][row/2]) + default_zp)
void LaunchQMoEScaledZP4BitBatched(
    const uint8_t* packed_zp,
    const half* transposed_scale,
    half* scaled_zero_point,
    int experts, int n, int k_blocks,
    float default_zero_point,
    cudaStream_t stream);

void LaunchQMoEScaledZP4BitBatched(
    const uint8_t* packed_zp,
    const __nv_bfloat16* transposed_scale,
    __nv_bfloat16* scaled_zero_point,
    int experts, int n, int k_blocks,
    float default_zero_point,
    cudaStream_t stream);

void LaunchQMoEShiftWeights(
    const uint8_t* input,
    uint8_t* output,
    int num_elements,
    cudaStream_t stream);

void LaunchQMoETranspose2D(
    const float* input,
    float* output,
    int batch_size,
    int rows,
    int cols,
    cudaStream_t stream);

void LaunchQMoETranspose2D(
    const half* input,
    half* output,
    int batch_size,
    int rows,
    int cols,
    cudaStream_t stream);

void LaunchQMoETranspose2D(
    const __nv_bfloat16* input,
    __nv_bfloat16* output,
    int batch_size,
    int rows,
    int cols,
    cudaStream_t stream);

void LaunchQMoETranspose2D(
    const uint8_t* input,
    uint8_t* output,
    int batch_size,
    int rows,
    int cols,
    cudaStream_t stream);

void LaunchQMoEBlockScaleInterleave(
    const uint8_t* input,
    uint8_t* output,
    int batch_size,
    int rows,
    int cols,
    int rows_padded,
    int cols_padded,
    int multi_processor_count,
    cudaStream_t stream);

void LaunchQMoEDequantizeFp4Weights(
    const uint8_t* packed_weights,
    const uint8_t* block_scales,
    const float* global_scales,
    half* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream);

void LaunchQMoEDequantizeFp4Weights(
    const uint8_t* packed_weights,
    const uint8_t* block_scales,
    const float* global_scales,
    __nv_bfloat16* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream);

// Converts MXFP4 expert weights ([E, K, N/2] n-packed E2M1 nibbles, Float8E8M0 block scales of
// group size 32, per-expert fp32 global scale) into the e4m3 weights + fp32 per-[128 N, 128 K]
// block scales the QMoE DeepGEMM FP8 kernel consumes. ``output`` is [E, N, K] e4m3 bytes and
// ``output_scales`` is [E, N/128, K/128] fp32.
//
// The block scale retains the per-expert global scale and rounds the remaining factor up to a
// power of two, which makes the conversion bit-exact for E2M1 inputs. ``inexact_flag`` (one
// device int, zeroed by the caller) is set to 1 if any weight fails to round-trip, which can only
// happen if a block's MXFP4 group exponents span more than e4m3's range.
void LaunchQMoEQuantizeFp4WeightsToFp8(
    const uint8_t* packed_weights,
    const uint8_t* block_scales,
    const float* global_scales,
    uint8_t* output,
    float* output_scales,
    int* inexact_flag,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream);

// Packs MXFP4 e8m0 block scales from [experts, n, k_blocks] into the SM90 TMA WS
// WFP4A16 layout. The currently dispatched native WFP4A16 K tile is 256, so one
// TMA scale element contains 8 adjacent k_blocks for one output row.
void LaunchQMoEPackFp4ScalesForTmaWs(
    const uint8_t* input,
    uint8_t* output,
    int experts,
    int n,
    int k_blocks,
    cudaStream_t stream);

// Keeps the original routing IDs intact. Unused compact_to_expert slots are -1.
// By default one launch compacts every routed expert, so `expert_capacity` must be at least
// min(num_experts, num_routes) and `pass_offset` must be 0. With `partial_pass` the launch is one pass of a multi-pass
// sequence: it maps only the routed experts whose rank in ascending expert order falls in
// [pass_offset, pass_offset + expert_capacity), and routes to experts of other passes are mapped to -1.
void LaunchQMoECompactExperts(
    const int* expert_indices,
    int* compact_indices,
    int* expert_to_compact,
    int* compact_to_expert,
    int num_experts,
    int expert_capacity,
    int64_t num_routes,
    cudaStream_t stream,
    int pass_offset = 0,
    bool partial_pass = false);

void LaunchQMoEMarkActiveExperts(
    const int* expert_indices,
    int* expert_active_mask,
    int num_experts,
    int64_t num_routes,
    cudaStream_t stream);

void LaunchQMoERemapExpertRange(
    const int* expert_indices,
    int* compact_indices,
    int64_t num_routes,
    int pass_start,
    int expert_capacity,
    cudaStream_t stream);

void LaunchQMoEAccumulateExpertHistogram(
    const int* expert_indices,
    int64_t num_routes,
    int num_experts,
    int* global_hist,
    cudaStream_t stream);

void LaunchQMoEAccumulatePassOutput(
    float* accum,
    const half* pass_output,
    half* final_output,
    int64_t count,
    bool write_final,
    cudaStream_t stream);

void LaunchQMoEAccumulatePassOutput(
    float* accum,
    const __nv_bfloat16* pass_output,
    __nv_bfloat16* final_output,
    int64_t count,
    bool write_final,
    cudaStream_t stream);

struct QMoEFp8ProjectionParams {
  const uint8_t* weights = nullptr;
  const uint8_t* up_weights = nullptr;
  const void* scales = nullptr;
  const void* up_scales = nullptr;
  int scale_type = 0;
  int up_scale_type = 0;
  const int* row_to_unpermuted = nullptr;
  const int* experts = nullptr;
  const int64_t* expert_offsets = nullptr;
  const int* tile_offsets = nullptr;
  int num_experts = 0;
  int num_rows = 0;
  int expanded_rows = 0;
  int n = 0;
  int k = 0;
  int block_size = 0;
  int fusion = 0;
};

void LaunchQMoEFp8ExpertTiles(const int64_t* expert_offsets, int* tile_offsets,
                              int num_experts, cudaStream_t stream);

template <typename T, typename OutputT = T>
void LaunchQMoEFp8Projection(const QMoEFp8ProjectionParams& params,
                             const T* input, OutputT* output, cudaStream_t stream);

bool QMoEFp8GemvSupportsNativeDecode();
bool QMoEFp8GemvKernelUsesNativeDecode(const void* kernel);

template <typename T, typename InputT = T>
void LaunchQMoEFp8Activation(const InputT* input, const T* bias, T* output,
                             const int* experts, int rows, int inter_size, int fusion,
                             float alpha, float beta, float limit, bool limit_after_activation, cudaStream_t stream);

void LaunchQMoEDequantizeFp8Weights(
    const uint8_t* weights,
    const float* scales,
    half* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream,
    int block_size = 0,
    bool split_fc1 = false,
    bool block_fused_fc1 = false,
    const int* compact_to_expert = nullptr,
    const half* bias = nullptr,
    half* output_bias = nullptr);

void LaunchQMoEDequantizeFp8Weights(
    const uint8_t* weights,
    const float* scales,
    __nv_bfloat16* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream,
    int block_size = 0,
    bool split_fc1 = false,
    bool block_fused_fc1 = false,
    const int* compact_to_expert = nullptr,
    const __nv_bfloat16* bias = nullptr,
    __nv_bfloat16* output_bias = nullptr);

struct QMoEResidentLayerSlabView {
  const uint8_t* fc1_weights = nullptr;
  const uint8_t* fc1_scales = nullptr;
  const uint8_t* fc2_weights = nullptr;
  const uint8_t* fc2_scales = nullptr;
  const int* slot_table_dev = nullptr;
  const float* fc1_global_scales = nullptr;
  const float* fc2_global_scales = nullptr;
  const uint8_t* host_fc1_weights = nullptr;
  const uint8_t* host_fc1_scales = nullptr;
  const uint8_t* host_fc2_weights = nullptr;
  const uint8_t* host_fc2_scales = nullptr;
  size_t host_expert_stride = 0;
  const int* host_slot_table_dev = nullptr;
  bool all_experts_cached = false;
};

struct QMoEPrefillPassDmaView {
  void* dequant_fc1_weights = nullptr;
  void* dequant_fc2_weights = nullptr;
  const uint8_t* staging_fc1_weights = nullptr;
  const uint8_t* staging_fc1_scales = nullptr;
  const float* staging_fc1_global_scales = nullptr;
  const uint8_t* staging_fc2_weights = nullptr;
  const uint8_t* staging_fc2_scales = nullptr;
  const float* staging_fc2_global_scales = nullptr;
  const uint8_t* resident_fc1_weights = nullptr;
  const uint8_t* resident_fc1_scales = nullptr;
  const uint8_t* resident_fc2_weights = nullptr;
  const uint8_t* resident_fc2_scales = nullptr;
  const int* slot_table_dev = nullptr;
  const uint8_t* host_fc1_weights = nullptr;
  const uint8_t* host_fc1_scales = nullptr;
  const uint8_t* host_fc2_weights = nullptr;
  const uint8_t* host_fc2_scales = nullptr;
  size_t host_expert_stride = 0;
  const int* host_slot_table_dev = nullptr;
  int* prefill_layer_hist_dev = nullptr;
};

struct QMoEHostBankSignature {
  const void* fc1_w = nullptr;
  const void* fc2_w = nullptr;
  const void* fc1_s = nullptr;
  const void* fc2_s = nullptr;
  const void* fc1_g = nullptr;
  const void* fc2_g = nullptr;
  const void* fc1_b = nullptr;
  const void* fc2_b = nullptr;
  const void* expert_blocks = nullptr;

  bool MatchesAllPresent(const QMoEHostBankSignature& other) const noexcept {
    return fc1_w == other.fc1_w && fc2_w == other.fc2_w &&
           fc1_s == other.fc1_s && fc2_s == other.fc2_s &&
           fc1_g == other.fc1_g && fc2_g == other.fc2_g &&
           fc1_b == other.fc1_b && fc2_b == other.fc2_b &&
           expert_blocks == other.expert_blocks;
  }
};

bool TryGetQMoEResidentLayerSlabView(
    int device_id,
    int64_t layer_index,
    int num_experts,
    int hidden_size,
    int inter_size,
    QMoEResidentLayerSlabView* out_view,
    cudaStream_t stream = nullptr,
    const uint8_t* fc1_w_id = nullptr,
    const void* session_scope = nullptr,
    const QMoEHostBankSignature* host_sig = nullptr);

void RegisterQMoEDenseLayerHostWeights(
    int device_id, int64_t layer_index, int num_experts, int hidden_size, int inter_size,
    const uint8_t* fc1_w, const uint8_t* fc1_s, const float* fc1_g,
    const uint8_t* fc2_w, const uint8_t* fc2_s, const float* fc2_g);

void UnregisterQMoEDenseLayerHostWeights(
    int device_id, int64_t layer_index, const uint8_t* fc1_w = nullptr);

// Exclusive per-device lease over the shared prefill DMA state (staging buffers, dense-layer table and
// workspace). Hold it from TryPrepareQMoEPrefillDmaLayer through the last pass of a layer so concurrent
// sessions cannot interleave their prepare/begin/dequant steps. Releasing the lease orders the next owner's
// work after everything this owner enqueued on its stream.
class QMoEPrefillDmaLease {
 public:
  QMoEPrefillDmaLease(int device_id, cudaStream_t exec_stream);
  ~QMoEPrefillDmaLease();
  QMoEPrefillDmaLease(const QMoEPrefillDmaLease&) = delete;
  QMoEPrefillDmaLease& operator=(const QMoEPrefillDmaLease&) = delete;

 private:
  int device_id_;
  cudaStream_t exec_stream_;
};

bool TryPrepareQMoEPrefillDmaLayer(
    int device_id, int64_t layer_index, int num_experts, int hidden_size, int inter_size,
    int runner_num_experts, int64_t tile_rows, size_t elem_size,
    const uint8_t* fc1_w, const uint8_t* fc1_s, const float* fc1_g,
    const uint8_t* fc2_w, const uint8_t* fc2_s, const float* fc2_g,
    cudaStream_t exec_stream, QMoEPrefillPassDmaView* out_view,
    const void* session_scope = nullptr,
    // Device bytes the caller keeps live for the whole prefill call besides the dequantized weights (runner scratch,
    // compaction maps, biases and multi-pass buffers). Counted with the DMA workspace against device_working_bytes.
    size_t caller_working_bytes = 0);

bool BeginQMoEPrefillDmaPass(
    int device_id, int64_t layer_index, int pass_idx, int num_passes, int runner_num_experts,
    cudaStream_t exec_stream, QMoEPrefillPassDmaView* out_view,
    const int* expert_active_mask_dev = nullptr);

void PrefetchNextQMoEPrefillDmaPass(
    int device_id, int64_t layer_index, int pass_idx, int num_passes, int runner_num_experts,
    cudaStream_t exec_stream = nullptr);

void EndQMoEPrefillDmaPassDequant(
    int device_id, int pass_idx, cudaStream_t exec_stream);

void OnQMoEDeviceArenasShrunk(int device_id, const void* session_scope) noexcept;
void FinalizeQMoEPrefillAndSeedDecode(int device_id, cudaStream_t stream = nullptr,
                                      const void* caller_scope = nullptr);

// NVFP4 weight dequantization: E2M1 4-bit weights with Float8E4M3FN block scales
// (block size 16) and per-expert float32 global scales. Weight layout [E, K, N/2],
// block-scale layout [E, N, K/16]. Mirrors LaunchQMoEDequantizeFp4Weights (MXFP4).
void LaunchQMoEDequantizeNvfp4Weights(
    const uint8_t* packed_weights,
    const uint8_t* block_scales,
    const float* global_scales,
    half* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream,
    const int* compact_to_expert = nullptr,
    const half* bias = nullptr,
    half* output_bias = nullptr,
    bool weights_row_major = false,
    const uint8_t* resident_packed_weights = nullptr,
    const uint8_t* resident_block_scales = nullptr,
    const int* resident_expert_to_slot = nullptr,
    int pass_start_expert = -1,
    const int* expert_active_mask = nullptr,
    const uint8_t* host_packed_weights = nullptr,
    const uint8_t* host_block_scales = nullptr,
    size_t host_expert_stride = 0,
    const int* host_expert_to_slot = nullptr);

void LaunchQMoEDequantizeNvfp4Weights(
    const uint8_t* packed_weights,
    const uint8_t* block_scales,
    const float* global_scales,
    __nv_bfloat16* output,
    int num_experts,
    int n,
    int k,
    cudaStream_t stream,
    const int* compact_to_expert = nullptr,
    const __nv_bfloat16* bias = nullptr,
    __nv_bfloat16* output_bias = nullptr,
    bool weights_row_major = false,
    const uint8_t* resident_packed_weights = nullptr,
    const uint8_t* resident_block_scales = nullptr,
    const int* resident_expert_to_slot = nullptr,
    int pass_start_expert = -1,
    const int* expert_active_mask = nullptr,
    const uint8_t* host_packed_weights = nullptr,
    const uint8_t* host_block_scales = nullptr,
    size_t host_expert_stride = 0,
    const int* host_expert_to_slot = nullptr);

// Repack column-major FP4 packed weights to row-major layout on GPU.
// Input shape interpretation: [experts, k, n/2] (col-major packed),
// output: [experts, n, k/2] (row-major packed).
// Each byte holds two 4-bit values. k and n must be even.
void LaunchQMoERepackFP4ColToRow(
    const uint8_t* input,
    uint8_t* output,
    int experts,
    int64_t k,
    int64_t n,
    cudaStream_t stream);

void LaunchQMoECombineFp4ScalesForGemv(
    const uint8_t* block_scales,
    const float* global_scales,
    half* output,
    int experts,
    int n,
    int k_blocks,
    cudaStream_t stream);

void LaunchQMoECombineFp4ScalesForGemv(
    const uint8_t* block_scales,
    const float* global_scales,
    __nv_bfloat16* output,
    int experts,
    int n,
    int k_blocks,
    cudaStream_t stream);

void LaunchQMoECombineNvfp4ScalesForGemv(
    const uint8_t* block_scales,
    const float* global_scales,
    half* output,
    int experts,
    int n,
    int k_blocks,
    cudaStream_t stream);

void LaunchQMoECombineNvfp4ScalesForGemv(
    const uint8_t* block_scales,
    const float* global_scales,
    __nv_bfloat16* output,
    int experts,
    int n,
    int k_blocks,
    cudaStream_t stream);

struct Int3Projection {
  const uint8_t* weights = nullptr;
  const void* scales = nullptr;
  const uint8_t* zeros = nullptr;
  const void* bias = nullptr;
  int bits = 0;
};

struct Int3ExpertTileDesc {
  int expert;
  int start_idx;
  int count;
};

struct Int3MoeParams {
  int tensor_core_min_routes = 33;  // 0 disables the tensor-core decode path.
  float tensor_core_compatibility_error = 0.0f;
  float tensor_core_compatibility_fc2_error = 0.0f;
  int* tensor_core_compatibility_workspace = nullptr;
  bool tensor_core_compatibility_verify = false;
  const void* input = nullptr;
  void* output = nullptr;
  void* activation = nullptr;
  void* fc2_partial = nullptr;
  const int* experts = nullptr;
  const float* routing_scales = nullptr;
  const void* router_weights = nullptr;
  const int2* route_groups = nullptr;
  int num_experts = 0;
  Int3Projection fc1{};
  Int3Projection fc2{};
  int rows = 0;
  int hidden = 0;
  int intermediate = 0;
  int top_k = 0;
  int block_size = 0;
  float alpha = 1.0f;
  float beta = 0.0f;
  float limit = 0.0f;
  bool is_bfloat16 = false;
  bool tc_prepacked = false;
  const int* source_route_ids = nullptr;
  // Maps a row to its original route index (token * top_k + slot) for the fc2_bias_expert_indices lookup. Null means
  // the row index already is the original route index. Never pass token indices here.
  const int* fc2_bias_route_ids = nullptr;
  const int* fc2_bias_expert_indices = nullptr;
  bool input_is_gathered = false;
  int total_routes_override = 0;
  int* grouped_workspace = nullptr;
  size_t grouped_shared_memory_limit = 48 * 1024;
  int grouped_rows = 8;
  bool allow_compact_grouped_workspace = false;
};

// Kernel family LaunchInt3Moe dispatches for `params`. Only the vectorized GEMV kernels read
// Int3MoeParams::route_groups, so callers use this to skip building route groups for the other families.
enum class Int3DecodeKernel {
  kScalar,
  kFast,
  kGrouped,
  kFastVectorized,
  kTensorCore,
};

Int3DecodeKernel SelectInt3DecodeKernel(const Int3MoeParams& params);

bool CanUseInt3TcPrePack();
void LaunchPrePackInt3Weights(const uint8_t* raw_weights, uint8_t* packed_weights,
                              int num_experts, int n, int k, cudaStream_t stream);
void LaunchPrePackInt3Scales(const __nv_bfloat16* raw_scales, __nv_bfloat16* packed_scales,
                             int num_experts, int n, int k, cudaStream_t stream);

cudaError_t LaunchInt3Moe(const Int3MoeParams& params, cudaStream_t stream,
                          bool* used_grouped = nullptr, bool* used_tensor_core = nullptr);
cudaError_t ValidateInt3MoeContent(const Int3Projection& projection, size_t rows,
                                   int logical_k, int block_size, bool is_bfloat16,
                                   int* invalid, cudaStream_t stream);

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime

namespace onnxruntime::llm::kernels {
void LaunchBatchedTranspose(cudaStream_t stream, const void* input, void* output, int batch, int rows, int cols, int element_size);
}
