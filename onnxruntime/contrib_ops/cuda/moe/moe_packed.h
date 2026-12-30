// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/providers/cuda/cuda_kernel.h"
#include "core/framework/moe_offload_plan.h"
#include "core/providers/cuda/qmoe_session_controller.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

using namespace onnxruntime::cuda;

inline constexpr int kMoEPackedMaxChunkRows = 4096;
inline constexpr int kMoEPackedMaxOffloadChunkRows = 8192;
// Covers 512/640-element K-loop increments and rounded 2048-element finalize tiles.
inline constexpr int64_t kMoEPackedMaxDimension = std::numeric_limits<int>::max() - 2047;
constexpr int kMoEPackedMaxDecodeRows = 16;
constexpr int kMoEPackedMaxDecodeK = 16;
constexpr int kMoEPackedMaxDecodeRoutes = kMoEPackedMaxDecodeRows * kMoEPackedMaxDecodeK;
constexpr int kMoEPackedMaxHiddenSize = 4096;
constexpr int kMaxMoEPackedPeerDevices = 7;  // 1 primary + up to 7 peer GPUs = up to 8 GPUs total

struct alignas(16) MoEPackedTile {
  int expert;
  int start_route;
  int count;
  int pad;
};

struct MoEPackedSlotWeights {
  const uint8_t* gate{};
  const uint8_t* up{};
  const uint8_t* down{};
};

struct alignas(64) MoEPackedDecodePinned {
  volatile int32_t doorbell_seq{0};
  volatile int32_t doorbell_done{0};
  int32_t num_rows{0};
  int32_t cold_count{0};
  int32_t routed_count{0};
  int32_t cold_routes[kMoEPackedMaxDecodeRoutes];
  int32_t cold_experts[kMoEPackedMaxDecodeRoutes];
  int32_t all_topk_experts[kMoEPackedMaxDecodeRoutes];
  float cold_scales[kMoEPackedMaxDecodeRoutes];
  int32_t staged_expert_to_slot[512];
  alignas(16) uint16_t host_input[kMoEPackedMaxDecodeRows * kMoEPackedMaxHiddenSize];
  // FP32 sum of the scaled cold-route outputs per token. The finalize kernel adds it to the FP32 resident sum and
  // rounds to T once, as the GPU-only path does; rounding this partial sum to T first would round the output twice.
  alignas(16) float host_cold_output[kMoEPackedMaxDecodeRows * kMoEPackedMaxHiddenSize];
};

// Portable mapped pinned mailbox for parallel Tier-1..7 peer-GPU decode execution (allocated per active peer in peer_device_ids).
struct alignas(64) MoEPackedPeerDecodePinned {
  volatile int32_t peer_doorbell_seq{0};
  volatile int32_t peer_doorbell_done{0};
  int32_t num_rows{0};
  int32_t peer_count{0};
  int32_t peer_routes[kMoEPackedMaxDecodeRoutes];
  int32_t peer_slots[kMoEPackedMaxDecodeRoutes];
  float peer_scales[kMoEPackedMaxDecodeRoutes];
  alignas(16) float host_peer_output[kMoEPackedMaxDecodeRows * kMoEPackedMaxHiddenSize];
};

struct MoEPackedParams {
  int num_rows{0};
  int num_experts{0};
  int hidden_size{0};
  int inter_size{0};
  int k{0};
  bool normalize_routing_weights{true};
  float routed_scaling_factor{1.0f};
  float routing_epsilon{0.0f};
  bool bf16_tc_supported{false};
  bool sm90_wgmma_supported{false};
  bool relu_squared{false};
  float relu2_softcap{0.0f};  // > 0 selects relu(c * tanh(x / c))^2
  bool situ_activation{false};
  float situ_beta{4.0f};
  float situ_linear_beta{25.0f};
  bool sigmoid_routing{false};
  bool router_is_float{false};
  const void* router_weights{nullptr};
  const float* router_bias{nullptr};
  const float* gate_up_scales{nullptr};
  const float* down_scales{nullptr};
  const int* expert_to_slot{nullptr};
  int physical_slots{0};
  int gate_type{0};
  int up_type{0};
  int down_type{0};
  int64_t gate_row_bytes{0};
  int64_t up_row_bytes{0};
  int64_t down_row_bytes{0};
  int64_t gate_exp_stride_bytes{0};
  int64_t up_exp_stride_bytes{0};
  int native_slots{0};
  const MoEPackedSlotWeights* borrowed_weights{nullptr};
  // Per-slot/per-expert variable-rate CPTC metadata (used when gate_type/down_type == kPackedTypeCptcInt8Var).
  const uint8_t* const* var_gate_ptrs{nullptr};
  const uint8_t* const* var_up_ptrs{nullptr};
  const uint8_t* const* var_down_ptrs{nullptr};
  const uint8_t* var_gate_bits{nullptr};
  const uint8_t* var_down_bits{nullptr};
};

inline constexpr int kMoEPackedL2PrefetchMaxRanges = 16;

struct MoEPackedL2PrefetchRanges {
  const char* ptr[kMoEPackedL2PrefetchMaxRanges];
  unsigned long long bytes[kMoEPackedL2PrefetchMaxRanges];
  int count;
};

// Weights pulled into L2 on a side stream while this layer's GPU work waits for its CPU experts (see
// decode_l2_prefetch.h). The fork follows the resident experts, so the prefetch does not compete with them.
struct MoEPackedL2Prefetch {
  MoEPackedL2PrefetchRanges ranges{};
  cudaStream_t side{};
  cudaEvent_t fork{};
  cudaEvent_t join{};
};

enum class MoEPackedWorkspaceMode {
  FullDispatch,
  GroupTiles,
};
Status GetMoEPackedWorkspaceBytes(const MoEPackedParams& params, size_t elem_bytes,
                                  MoEPackedWorkspaceMode mode, size_t& workspace_bytes);

Status GetMoEPackedBf16KernelSupport(int device_id, bool& supported, bool* sm90_wgmma_supported = nullptr);

#ifdef ORT_ENABLE_BLOCKQUANT_SM120
bool IsMoEPackedMxf4Sm120Available();

bool LaunchMoEPackedFc1Mxf4Sm120(
    cudaStream_t stream,
    int max_subtiles,
    int launch_tiles,
    const void* input,
    const uint8_t* gate_weights,
    const uint8_t* up_weights,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& params,
    void* quant_ws,
    void* fc1_out);

bool LaunchMoEPackedFc2Mxf4Sm120(
    cudaStream_t stream,
    int max_subtiles,
    int launch_tiles,
    const void* fc1_out,
    const uint8_t* down_weights,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& params,
    void* quant_ws,
    void* fc2_out);

bool CanLaunchMoEPackedFc1PipeNvfp4Sm120(
    const MoEPackedParams& params,
    const void* input,
    const uint8_t* gate_bank,
    const uint8_t* up_bank);

bool CanLaunchMoEPackedFc2PipeNvfp4Sm120(
    const MoEPackedParams& params,
    const uint8_t* down_bank);

bool LaunchMoEPackedFc1PipeNvfp4Sm120(
    cudaStream_t stream,
    const void* input,
    const uint8_t* gate_bank,
    const uint8_t* up_bank,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& params,
    void* fc1_out);

bool LaunchMoEPackedFc2PipeNvfp4Sm120(
    cudaStream_t stream,
    const void* fc1_out,
    const uint8_t* down_bank,
    const int* sorted_routes,
    const MoEPackedTile* tiles,
    const int* d_num_tiles,
    const MoEPackedParams& params,
    void* fc2_out);
#endif

Status LaunchMoEPackedCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* input,
    const void* router_probs,
    const uint8_t* gate_weights,
    const uint8_t* up_weights,
    const uint8_t* down_weights,
    const MoEPackedParams& params,
    void* workspace,
    void* output,
    const int64_t* d_active_rows = nullptr);

Status LaunchMoEPackedOffloadDecodeCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* input,
    const void* router_probs,
    const uint8_t* gpu_gate_bank,
    const uint8_t* gpu_up_bank,
    const uint8_t* gpu_down_bank,
    const int* d_expert_to_slot,
    int resident_slots,
    const MoEPackedParams& params,
    float tail_sub_threshold,
    int tail_sub_min_rank,
    float min_expert_weight,
    bool skip_tail_cold_only,
    void* d_decode_ws,
    MoEPackedDecodePinned* pinned_dev,
    void* output,
    const uint8_t* const* d_uva_gate_ptrs = nullptr,
    const uint8_t* const* d_uva_up_ptrs = nullptr,
    const uint8_t* const* d_uva_down_ptrs = nullptr,
    int uva_share_256 = 0,
    int active_rows = 0,
    const int64_t* d_active_rows = nullptr,
    const MoEPackedL2Prefetch* l2_prefetch = nullptr,
    const int* d_peer_expert_to_slot = nullptr,
    int num_peers = 0,
    MoEPackedPeerDecodePinned* peer_pinned_dev = nullptr,
    bool defer_wait_finalize = false);

Status LaunchMoEPackedDeferredFinalizeCuda(
    cudaStream_t stream,
    bool is_bf16,
    int num_rows,
    int hidden_size,
    int inter_size,
    int k,
    void* d_decode_ws,
    MoEPackedDecodePinned* pinned_dev,
    int num_peers,
    MoEPackedPeerDecodePinned* peer_pinned_dev,
    void* output);

Status LaunchMoEPackedPeerDecodeStepCuda(
    cudaStream_t peer_stream,
    bool is_bf16,
    const uint8_t* peer_gate_bank,
    const uint8_t* peer_up_bank,
    const uint8_t* peer_down_bank,
    int peer_resident_slots,
    const MoEPackedParams& params,
    void* d_peer_decode_ws,
    const MoEPackedDecodePinned* primary_pinned_on_peer,
    MoEPackedPeerDecodePinned* peer_pinned_on_peer,
    const volatile int32_t* cancel_flag);

Status LaunchMoEPackedAddInplaceCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* addend,
    int64_t num_elements,
    void* inout);

Status LaunchMoEPackedSoftmaxTopKCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* router_probs,
    float* topk_scales,
    int* topk_indices,
    int num_rows,
    int num_experts,
    int k,
    bool normalize_scales);

Status LaunchMoEPackedRoutingCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* router_probs,
    const MoEPackedParams& params,
    float* topk_scales,
    int* topk_indices);

struct MoEPackedWaveExperts {
  int32_t ids[32];
};

Status LaunchMoEPackedBuildResidentTilesCuda(
    cudaStream_t stream,
    int tile_cap,
    const int* d_topk_indices,
    const int* d_expert_to_slot,
    int active_physical_slots,
    int total_routes,
    int num_experts,
    int* d_sorted_routes,
    MoEPackedTile* d_tiles,
    int* d_num_tiles,
    int* d_exp_counts = nullptr);

Status LaunchMoEPackedBuildWaveTilesCuda(
    cudaStream_t stream,
    int tile_cap,
    const int* d_topk_indices,
    const MoEPackedWaveExperts& wave_experts,
    int w_cnt,
    int total_routes,
    int num_experts,
    int* d_sorted_routes,
    MoEPackedTile* d_tiles,
    int* d_num_tiles);

Status LaunchMoEPackedGroupTilesCuda(
    cudaStream_t stream,
    bool is_bf16,
    bool use_prefill_tiles,
    const void* input,
    const uint8_t* gate_bank,
    const uint8_t* up_bank,
    const uint8_t* down_bank,
    const int* d_sorted_routes,
    const MoEPackedTile* d_tiles,
    const int* d_num_tiles,
    int max_tiles,
    const MoEPackedParams& params,
    void* d_fc1_out,
    void* d_fc2_out);

Status LaunchMoEPackedScatterRoutesCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* d_src_rows,
    const int32_t* d_dst_route_indices,
    int num_cpu_routes,
    int hidden_size,
    void* d_fc2_out);

Status LaunchMoEPackedFinalizeOnlyCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* d_fc2_out,
    const float* d_topk_scales,
    int num_rows,
    int hidden_size,
    int k,
    void* output);

// FP32 partial sums [num_rows, hidden_size] produced by peer GPUs during parallel prefill.
struct MoEPackedPeerPartials {
  const float* ptr[kMaxMoEPackedPeerDevices];
  int count;
};

// Finalize like LaunchMoEPackedFinalizeOnlyCuda, writing FP32 output (a peer's partial sum).
Status LaunchMoEPackedFinalizeOnlyF32Cuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* d_fc2_out,
    const float* d_topk_scales,
    int num_rows,
    int hidden_size,
    int k,
    float* output);

// Finalize the primary routes and add the peers' FP32 partials before the single cast to the output type.
Status LaunchMoEPackedFinalizeWithPeerPartialsCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* d_fc2_out,
    const float* d_topk_scales,
    int num_rows,
    int hidden_size,
    int k,
    const MoEPackedPeerPartials& peer_partials,
    void* output);

struct MoEPackedOffloadState;

// Offload decode settings of a MoEPacked node. Each comes from its ep.cuda.moe_packed_* session config entry when the
// session has it, else from the ORT_MOE_PACKED_* environment variable of the same name, else the default; see
// ResolveMoEPackedSessionSettings in moe_packed.cc.
struct MoEPackedSessionSettings {
  static constexpr int kDefaultPromosPerStep = 16;
  static constexpr int kDefaultPromosPerLayer = 2;
  static constexpr int kDefaultCpuSpinUs = 2000;
  static constexpr int kDefaultPromoPaceGbps = 48;

  bool cpu_wide_rows{false};                     // ep.cuda.moe_packed_cpu_wide_rows
  bool cross_layer{false};                       // ep.cuda.moe_packed_cross_layer
  bool pooled_host_spares{false};                // ep.cuda.moe_packed_slot_policy is "pooled"
  int promos_per_step{kDefaultPromosPerStep};    // ep.cuda.moe_packed_promo_max
  int promos_per_layer{kDefaultPromosPerLayer};  // ep.cuda.moe_packed_promo_per_layer
  int promo_pace_gbps{kDefaultPromoPaceGbps};    // ep.cuda.moe_packed_promo_pace_gbps
  bool host_vmm_prefault{false};                 // ep.cuda.moe_packed_host_vmm_prefault
  int cpu_spin_us{kDefaultCpuSpinUs};            // ep.cuda.moe_packed_cpu_spin_us
  bool l2_prefetch{false};                       // ep.cuda.moe_packed_l2_prefetch
  bool exl3_cpu_int8{false};                     // ep.cuda.moe_packed_exl3_cpu_int8
  // ep.cuda.moe_packed_cpu_thread_priority is "highest" (ORT_QMOE_CPU_THREAD_PRIORITY=highest raises the threads too).
  bool raise_cpu_thread_priority{false};
};

template <typename T>
class MoEPacked final : public CudaKernel, public onnxruntime::moe_offload::IMoeOffloadNode {
 public:
  explicit MoEPacked(const OpKernelInfo& info);
  ~MoEPacked() override;
  Status ComputeInternal(OpKernelContext* context) const override;

  const onnxruntime::moe_offload::MoeExpertSourceDescriptor& GetSourceDescriptor() const noexcept override {
    return offload_source_desc_;
  }
  const onnxruntime::moe_offload::MoeBackendCapabilities& GetBackendCapabilities() const noexcept override {
    return offload_capabilities_;
  }
  Status InitializeAdmittedPlan(const onnxruntime::moe_offload::MoeOffloadSessionPolicy& policy,
                                const onnxruntime::moe_offload::MoeNodeExecutionPlan& plan) override;
  bool HasElasticSlab() const noexcept override;
  Status TryEvictElasticBytes(size_t target_bytes_to_free, size_t& out_freed) noexcept override;
  Status TryRestoreElasticBytes(size_t& out_restored) noexcept override;
  int NumPeerDevices() const noexcept override;
  bool HasPeerDecode() const noexcept override;
  int PeerDeviceId(int peer_idx = 0) const noexcept override;
  Status RecordPeerDecodeStep(int peer_idx, void* peer_stream, int num_rows,
                              const volatile int32_t* cancel_flag) override;
  size_t EvictElasticBytes(size_t target_bytes_to_free) noexcept override;
  size_t RestoreElasticBytes() noexcept override;
  size_t CurrentElasticEvictedBytes() const noexcept override;

 private:
  static int LaunchDeferredFinalizeStatic(void* ctx, cudaStream_t stream, void* shared_out_ptr, int trigger);
  std::string output0_name_;
  int64_t k_{1};
  int64_t normalize_routing_weights_{1};
  float routed_scaling_factor_{1.0f};
  float routing_epsilon_{0.0f};
  std::string activation_type_;
  std::string routing_type_;
  float situ_beta_{4.0f};
  float relu2_softcap_{0.0f};
  float situ_linear_beta_{25.0f};
  int64_t gate_type_{-1};
  int64_t up_type_{-1};
  bool has_up_type_{false};
  int64_t down_type_{-1};
  bool bf16_tc_supported_{false};
  bool sm90_wgmma_supported_{false};

  // Cached device metadata for non-offload full-GPU kPackedTypeCptcInt8Var constant weight tensors.
  int32_t var_num_experts_{0};
  int32_t var_inter_size_{0};
  int32_t var_hidden_size_{0};
  const uint8_t* var_cached_gate_base_{nullptr};
  const uint8_t* var_cached_up_base_{nullptr};
  const uint8_t* var_cached_down_base_{nullptr};
  IAllocatorUniquePtr<const uint8_t*> d_var_gate_ptrs_;
  IAllocatorUniquePtr<const uint8_t*> d_var_up_ptrs_;
  IAllocatorUniquePtr<const uint8_t*> d_var_down_ptrs_;
  IAllocatorUniquePtr<uint8_t> d_var_gate_bits_;
  IAllocatorUniquePtr<uint8_t> d_var_down_bits_;

  onnxruntime::moe_offload::MoeOffloadSessionPolicy offload_policy_{};
  onnxruntime::moe_offload::MoeExpertSourceDescriptor offload_source_desc_{};
  onnxruntime::moe_offload::MoeBackendCapabilities offload_capabilities_{};
  onnxruntime::moe_offload::MoeNodeExecutionPlan offload_plan_{};
  int32_t offload_layer_index_{-1};
  bool offload_node_registered_{false};
  MoEPackedSessionSettings settings_{};
  std::shared_ptr<MoEPackedOffloadState> offload_state_;
};

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
