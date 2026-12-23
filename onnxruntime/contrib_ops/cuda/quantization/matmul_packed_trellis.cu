// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#ifdef USE_TRELLIS
#include "contrib_ops/cuda/quantization/matmul_packed.h"

#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <limits>
#include <type_traits>

#include "contrib_ops/cuda/quantization/trellis/trellis_kernels.h"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {

inline size_t AlignUp256(size_t n) {
  return (n + size_t{255}) & ~size_t{255};
}

inline char* AlignPtr256(void* p) {
  const auto addr = reinterpret_cast<uintptr_t>(p);
  return reinterpret_cast<char*>((addr + uintptr_t{255}) & ~uintptr_t{255});
}

trellis::DeviceInfo MakeDeviceInfo(int sm_count, int sm_arch) {
  return trellis::DeviceInfo{sm_count > 0 ? sm_count : 1, sm_arch >= 80 ? sm_arch : 80};
}

trellis::MatrixView MakeMatrixView(const MatMulPackedTrellisParams& p) {
  trellis::MatrixView view{};
  view.codes = p.codes;
  view.pre = p.pre;
  view.post = p.post;
  view.rate_code = p.rate_code;
  view.k = p.k;
  view.n = p.n;
  view.had_in = p.had_in;
  view.had_out = p.had_out;
  view.codebook = p.is_cptc ? trellis::CodebookKind::kCptcInt8 : trellis::CodebookKind::kExl3Mul1;
  return view;
}

trellis::MatrixView MakeGroupMemberView(const MatMulPackedGroupMember& m, int k) {
  trellis::MatrixView view{};
  view.codes = m.codes;
  view.pre = m.pre;
  view.post = m.post;
  view.rate_code = m.rate_code;
  view.k = k;
  view.n = m.n;
  view.had_in = m.had_in;
  view.had_out = m.had_out;
  view.codebook = m.is_cptc ? trellis::CodebookKind::kCptcInt8 : trellis::CodebookKind::kExl3Mul1;
  return view;
}

size_t ComputeChunkWorkspaceBytes(const MatMulPackedTrellisParams& p, int rows) {
  if (rows <= 0) return 0;
  const trellis::DeviceInfo dev = MakeDeviceInfo(p.sm_count, p.sm_arch);
  size_t raw = 0;
  if (rows <= trellis::kMaxGemvRows) {
    raw = trellis::GetGemvWorkspaceBytes(p.k, p.n, rows);
  } else if (p.is_cptc) {
    raw = trellis::GetCptcGemmWorkspaceBytes(dev, p.k, p.n, rows);
  } else {
    raw = trellis::GetGemmWorkspaceBytes(dev, p.k, p.n, rows);
  }
  return raw > 0 ? (AlignUp256(raw) + size_t{256}) : size_t{0};
}

size_t ComputeGroupChunkWorkspaceBytes(const MatMulPackedGroupParams& p, int rows) {
  if (rows <= 0 || p.count <= 0) return 0;
  const trellis::DeviceInfo dev = MakeDeviceInfo(p.sm_count, p.sm_arch);
  if (rows <= trellis::kMaxGemvRows) {
    trellis::MatrixView views[kMaxTrellisGroupMembers]{};
    for (int i = 0; i < p.count; ++i) {
      views[i] = MakeGroupMemberView(p.members[i], p.k);
    }
    const size_t raw = trellis::GetGemvGroupWorkspaceBytes(p.count, views, rows);
    return raw > 0 ? (AlignUp256(raw) + size_t{256}) : size_t{0};
  }
  size_t max_bytes = 0;
  for (int i = 0; i < p.count; ++i) {
    const size_t raw = p.members[i].is_cptc ? trellis::GetCptcGemmWorkspaceBytes(dev, p.k, p.members[i].n, rows)
                                            : trellis::GetGemmWorkspaceBytes(dev, p.k, p.members[i].n, rows);
    if (raw == 0) return 0;
    max_bytes = std::max(max_bytes, raw);
  }
  return max_bytes > 0 ? (AlignUp256(max_bytes) + size_t{256}) : size_t{0};
}

template <typename CudaT, typename OutT>
Status DispatchMatMulPackedExl3(
    cudaStream_t stream,
    const CudaT* a,
    const MatMulPackedTrellisParams& p,
    void* scratch_w,
    size_t scratch_bytes,
    OutT* y,
    int64_t m) {
  if (m == 0) return Status::OK();
  size_t required_bytes = 0;
  ORT_RETURN_IF_ERROR(GetMatMulPackedTrellisWorkspaceBytes(p, m, required_bytes));
  ORT_RETURN_IF_NOT(scratch_w != nullptr && scratch_bytes >= required_bytes,
                    "MatMulPacked EXL3 scratch workspace is smaller than required");
  char* ws_aligned = AlignPtr256(scratch_w);
  const size_t ws_usable = scratch_bytes - static_cast<size_t>(ws_aligned - static_cast<char*>(scratch_w));

  const trellis::DeviceInfo dev = MakeDeviceInfo(p.sm_count, p.sm_arch);
  const trellis::MatrixView mat = MakeMatrixView(p);
  constexpr trellis::ElementType kInType =
      std::is_same_v<CudaT, __nv_bfloat16> ? trellis::ElementType::kBFloat16 : trellis::ElementType::kFloat16;
  constexpr trellis::ElementType kOutType =
      std::is_same_v<OutT, float>
          ? trellis::ElementType::kFloat32
          : (std::is_same_v<OutT, __nv_bfloat16> ? trellis::ElementType::kBFloat16 : trellis::ElementType::kFloat16);
  const trellis::EpilogueParams epilogue{p.activation_type, p.softcap, kInType};

  constexpr int64_t kMaxChunkRows = 65535;
  for (int64_t m0 = 0; m0 < m; m0 += kMaxChunkRows) {
    const int chunk = static_cast<int>(std::min<int64_t>(kMaxChunkRows, m - m0));
    const CudaT* a_chunk = a + m0 * static_cast<int64_t>(p.k);
    OutT* y_chunk = y + m0 * static_cast<int64_t>(p.n);
    if (chunk <= trellis::kMaxGemvRows) {
      ORT_RETURN_IF_ERROR(trellis::LaunchGemv(stream, dev, mat, a_chunk, kInType, p.k, chunk, y_chunk, kOutType, p.n,
                                              epilogue, ws_aligned, ws_usable));
    } else if (p.is_cptc) {
      ORT_RETURN_IF_ERROR(trellis::LaunchCptcGemm(stream, dev, mat, a_chunk, kInType, p.k, chunk, y_chunk, kOutType, p.n,
                                                  epilogue, ws_aligned, ws_usable));
    } else {
      ORT_RETURN_IF_ERROR(trellis::LaunchGemm(stream, dev, mat, a_chunk, kInType, p.k, chunk, y_chunk, kOutType, p.n,
                                              epilogue, ws_aligned, ws_usable));
    }
  }
  return Status::OK();
}

template <typename CudaT>
Status DispatchMatMulPackedExl3Group(
    cudaStream_t stream,
    const CudaT* a,
    const MatMulPackedGroupParams& p,
    void* scratch_w,
    size_t scratch_bytes,
    void* const* outputs,
    int64_t m) {
  if (m == 0) return Status::OK();
  size_t required_bytes = 0;
  ORT_RETURN_IF_ERROR(GetMatMulPackedGroupWorkspaceBytes(p, m, required_bytes));
  ORT_RETURN_IF_NOT(scratch_w != nullptr && scratch_bytes >= required_bytes,
                    "MatMulPackedGroup scratch workspace is smaller than required");
  char* ws_aligned = AlignPtr256(scratch_w);
  const size_t ws_usable = scratch_bytes - static_cast<size_t>(ws_aligned - static_cast<char*>(scratch_w));

  const trellis::DeviceInfo dev = MakeDeviceInfo(p.sm_count, p.sm_arch);
  constexpr trellis::ElementType kType =
      std::is_same_v<CudaT, __nv_bfloat16> ? trellis::ElementType::kBFloat16 : trellis::ElementType::kFloat16;

  trellis::MatrixView views[kMaxTrellisGroupMembers]{};
  trellis::EpilogueParams epilogues[kMaxTrellisGroupMembers]{};
  int64_t out_strides[kMaxTrellisGroupMembers]{};
  for (int i = 0; i < p.count; ++i) {
    views[i] = MakeGroupMemberView(p.members[i], p.k);
    epilogues[i] = trellis::EpilogueParams{p.members[i].activation_type, 0.0f, kType};
    out_strides[i] = p.members[i].out_stride;
  }

  constexpr int64_t kMaxChunkRows = 65535;
  for (int64_t m0 = 0; m0 < m; m0 += kMaxChunkRows) {
    const int chunk = static_cast<int>(std::min<int64_t>(kMaxChunkRows, m - m0));
    const CudaT* a_chunk = a + m0 * static_cast<int64_t>(p.k);

    void* outs[kMaxTrellisGroupMembers]{};
    for (int i = 0; i < p.count; ++i) {
      const auto& gm = p.members[i];
      CudaT* out_base = static_cast<CudaT*>(outputs[gm.output_index]);
      outs[i] = out_base + m0 * static_cast<int64_t>(gm.out_stride) + gm.col_offset;
    }

    if (chunk <= trellis::kMaxGemvRows) {
      ORT_RETURN_IF_ERROR(trellis::LaunchGemvGroup(stream, dev, p.count, views, a_chunk, kType, p.k, chunk, outs, kType,
                                                   out_strides, ws_aligned, ws_usable, epilogues));
    } else {
      for (int i = 0; i < p.count; ++i) {
        if (p.members[i].is_cptc) {
          ORT_RETURN_IF_ERROR(trellis::LaunchCptcGemm(stream, dev, views[i], a_chunk, kType, p.k, chunk, outs[i], kType,
                                                      out_strides[i], epilogues[i], ws_aligned, ws_usable));
        } else {
          ORT_RETURN_IF_ERROR(trellis::LaunchGemm(stream, dev, views[i], a_chunk, kType, p.k, chunk, outs[i], kType,
                                                  out_strides[i], epilogues[i], ws_aligned, ws_usable));
        }
      }
    }
  }
  return Status::OK();
}

}  // namespace

Status GetMatMulPackedTrellisKernelSupport(int device_id, bool& supported) {
  return trellis::CheckKernelPtxSupport(device_id, supported);
}

Status GetMatMulPackedTrellisWorkspaceBytes(const MatMulPackedTrellisParams& params, int64_t m,
                                            size_t& workspace_bytes) {
  if (m == 0) {
    workspace_bytes = 0;
    return Status::OK();
  }
  constexpr int64_t kMaxChunkRows = 65535;
  const int main_rows = static_cast<int>(std::min<int64_t>(m, kMaxChunkRows));
  const size_t main_bytes = ComputeChunkWorkspaceBytes(params, main_rows);
  const int64_t remainder = m % kMaxChunkRows;
  const size_t tail_bytes =
      (m > kMaxChunkRows && remainder > 0) ? ComputeChunkWorkspaceBytes(params, static_cast<int>(remainder)) : 0;
  workspace_bytes = std::max(main_bytes, tail_bytes);
  ORT_RETURN_IF_NOT(main_bytes > 0 && (m <= kMaxChunkRows || remainder == 0 || tail_bytes > 0) &&
                        workspace_bytes <= static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()),
                    "MatMulPacked EXL3 workspace size computation failed");
  return Status::OK();
}

Status LaunchMatMulPackedTrellisCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* a,
    const MatMulPackedTrellisParams& params,
    void* scratch_w,
    size_t scratch_bytes,
    void* y,
    int64_t m) {
  if (is_bf16) {
    if (params.output_float) {
      return DispatchMatMulPackedExl3<__nv_bfloat16, float>(
          stream, static_cast<const __nv_bfloat16*>(a), params, scratch_w, scratch_bytes, static_cast<float*>(y), m);
    }
    return DispatchMatMulPackedExl3<__nv_bfloat16, __nv_bfloat16>(
        stream, static_cast<const __nv_bfloat16*>(a), params, scratch_w, scratch_bytes,
        static_cast<__nv_bfloat16*>(y), m);
  }
  if (params.output_float) {
    return DispatchMatMulPackedExl3<half, float>(
        stream, static_cast<const half*>(a), params, scratch_w, scratch_bytes, static_cast<float*>(y), m);
  }
  return DispatchMatMulPackedExl3<half, half>(
      stream, static_cast<const half*>(a), params, scratch_w, scratch_bytes, static_cast<half*>(y), m);
}

Status GetMatMulPackedGroupWorkspaceBytes(
    const MatMulPackedGroupParams& params, int64_t m, size_t& workspace_bytes) {
  if (m == 0) {
    workspace_bytes = 0;
    return Status::OK();
  }
  constexpr int64_t kMaxChunkRows = 65535;
  const int main_rows = static_cast<int>(std::min<int64_t>(m, kMaxChunkRows));
  const size_t main_bytes = ComputeGroupChunkWorkspaceBytes(params, main_rows);
  const int64_t remainder = m % kMaxChunkRows;
  const size_t tail_bytes =
      (m > kMaxChunkRows && remainder > 0) ? ComputeGroupChunkWorkspaceBytes(params, static_cast<int>(remainder)) : 0;
  workspace_bytes = std::max(main_bytes, tail_bytes);
  ORT_RETURN_IF_NOT(main_bytes > 0 && (m <= kMaxChunkRows || remainder == 0 || tail_bytes > 0) &&
                        workspace_bytes <= static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()),
                    "MatMulPackedGroup workspace size computation failed");
  return Status::OK();
}

Status LaunchMatMulPackedGroupCuda(
    cudaStream_t stream,
    bool is_bf16,
    const void* a,
    const MatMulPackedGroupParams& params,
    void* scratch_w,
    size_t scratch_bytes,
    void* const* outputs,
    int64_t m) {
  if (is_bf16) {
    return DispatchMatMulPackedExl3Group<__nv_bfloat16>(
        stream, static_cast<const __nv_bfloat16*>(a), params, scratch_w, scratch_bytes, outputs, m);
  }
  return DispatchMatMulPackedExl3Group<half>(
      stream, static_cast<const half*>(a), params, scratch_w, scratch_bytes, outputs, m);
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
#endif  // USE_TRELLIS
