// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/math/top_k.h"

#include <limits>

#include "core/providers/common.h"
#include "core/providers/webgpu/shader_helper.h"
#include "core/providers/webgpu/webgpu_supported_types.h"
#include "core/providers/webgpu/webgpu_utils.h"
#include "core/providers/webgpu/tensor/transpose.h"
#include "core/providers/cpu/tensor/utils.h"

namespace onnxruntime {
namespace webgpu {

// Opset 1-9: K is an attribute, no "I" type constraint
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    TopK,
    kOnnxDomain,
    1, 9,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedFloatTypes()),
    TopK);

// Opset 10: K is an input (CPU), largest=true, sorted=true
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    TopK,
    kOnnxDomain,
    10, 10,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedFloatTypes())
        .TypeConstraint("I", DataTypeImpl::GetTensorType<int64_t>())
        .InputMemoryType(OrtMemTypeCPU, 1),
    TopK);

// Opset 11-23: adds largest and sorted attributes
ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    TopK,
    kOnnxDomain,
    11, 23,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedFloatTypes())
        .TypeConstraint("I", DataTypeImpl::GetTensorType<int64_t>())
        .InputMemoryType(OrtMemTypeCPU, 1),
    TopK);

// Opset 24+
ONNX_OPERATOR_KERNEL_EX(
    TopK,
    kOnnxDomain,
    24,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", WebGpuSupportedFloatTypes())
        .TypeConstraint("I", DataTypeImpl::GetTensorType<int64_t>())
        .InputMemoryType(OrtMemTypeCPU, 1),
    TopK);

Status TopKProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& input = shader.AddInput("x", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& values_var = shader.AddOutput("values", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);
  const auto& indices_out = shader.AddOutput("indices", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);

  const std::string max_float = is_fp16_ ? "65504.0h" : "3.4028234663852886e+38f";
  const std::string pad_value = largest_ ? ("-" + max_float) : max_float;
  // For largest (descending): flip the ascending bit so biggest values come first.
  const std::string asc_expr = largest_ ? "((i / block_size) & 1u) != 0u" : "((i / block_size) & 1u) == 0u";

  // Composite key for stable sort per ONNX spec: "the element with the lower
  // index will appear first" among tied values.
  //
  // For largest=true (descending): key = (value, -index) so lower index sorts first.
  // For largest=false (ascending): key = (value, index) so lower index sorts first.
  // The index tiebreaker flips direction based on largest_ to achieve this.
  const std::string asc_tiebreak = largest_ ? "ia < ib" : "ia > ib";
  const std::string desc_tiebreak = largest_ ? "ia > ib" : "ia < ib";
  const std::string asc_swap = "va > vb || (va == vb && " + asc_tiebreak + ")";
  const std::string desc_swap = "va < vb || (va == vb && " + desc_tiebreak + ")";

  // Declare shared memory for bitonic sort
  shader.AdditionalImplementation()
      << "var<workgroup> shared_vals: array<x_element_t, " << shared_size_ << ">;\n"
      << "var<workgroup> shared_idxs: array<i32, " << shared_size_ << ">;\n";

  shader.MainFunctionBody()
      << "let row = workgroup_idx;\n"
      << "let cols = uniforms.cols;\n"
      << "let k = uniforms.k;\n"
      << "\n"
      // Stride-load all elements into shared memory
      << "for (var idx = local_idx; idx < " << shared_size_ << "u; idx += " << wg_ << "u) {\n"
      << "  if (i32(idx) < cols) {\n"
      << "    shared_vals[idx] = x_element_t(" << input.GetByOffset("u32(i32(row) * cols + i32(idx))") << ");\n"
      << "    shared_idxs[idx] = i32(idx);\n"
      << "  } else {\n"
      << "    shared_vals[idx] = x_element_t(" << pad_value << ");\n"
      << "    shared_idxs[idx] = -1;\n"
      << "  }\n"
      << "}\n"
      << "workgroupBarrier();\n"
      << "\n"
      // Bitonic sort
      << "for (var block_size = 2u; block_size <= " << shared_size_ << "u; block_size <<= 1u) {\n"
      << "  for (var gap = block_size >> 1u; gap > 0u; gap >>= 1u) {\n"
      << "    for (var tid = local_idx; tid < " << shared_size_ / 2 << "u; tid += " << wg_ << "u) {\n"
      << "      let block = tid / gap;\n"
      << "      let pos = tid % gap;\n"
      << "      let i = block * 2u * gap + pos;\n"
      << "      let j = i + gap;\n"
      << "      let asc = " << asc_expr << ";\n"
      << "      let va = shared_vals[i];\n"
      << "      let vb = shared_vals[j];\n"
      << "      let ia = shared_idxs[i];\n"
      << "      let ib = shared_idxs[j];\n"
      << "      let do_swap = select(" << desc_swap << ", " << asc_swap << ", asc);\n"
      << "      if (do_swap) {\n"
      << "        shared_vals[i] = vb;\n"
      << "        shared_vals[j] = va;\n"
      << "        shared_idxs[i] = ib;\n"
      << "        shared_idxs[j] = ia;\n"
      << "      }\n"
      << "    }\n"
      << "    workgroupBarrier();\n"
      << "  }\n"
      << "}\n"
      << "\n"
      // Write top-K results (stride-write for K > wg_size case)
      << "for (var idx = local_idx; idx < u32(k); idx += " << wg_ << "u) {\n"
      << "  let out_offset = u32(i32(row) * k + i32(idx));\n"
      << "  " << values_var.SetByOffset("out_offset", "shared_vals[idx]") << "\n"
      << "  " << indices_out.SetByOffset("out_offset", "shared_idxs[idx]") << "\n"
      << "}\n";

  return Status::OK();
}

Status TopKInitProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& input = shader.AddInput("x", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& vals_buf_var = shader.AddOutput("vals_buf", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);
  const auto& idxs_buf_var = shader.AddOutput("idxs_buf", ShaderUsage::UseUniform);

  const std::string max_float = is_fp16_ ? "65504.0h" : "3.4028234663852886e+38f";
  const std::string pad_value = largest_ ? ("-" + max_float) : max_float;

  shader.MainFunctionBody()
      << "let row = workgroup_idx;\n"
      << "let cols = uniforms.cols;\n"
      << "let pcols = uniforms.padded_cols;\n"
      << "for (var idx = local_idx; idx < u32(pcols); idx += 256u) {\n"
      << "  let out_idx = u32(i32(row) * pcols + i32(idx));\n"
      << "  if (i32(idx) < cols) {\n"
      << vals_buf_var.SetByOffset("out_idx", "x_element_t(" + input.GetByOffset("u32(i32(row) * cols + i32(idx))") + ")") << "\n"
      << "    " << idxs_buf_var.SetByOffset("out_idx", "i32(idx)") << "\n"
      << "  } else {\n"
      << vals_buf_var.SetByOffset("out_idx", "x_element_t(" + pad_value + ")") << "\n"
      << "    " << idxs_buf_var.SetByOffset("out_idx", "-1") << "\n"
      << "  }\n"
      << "}\n";

  return Status::OK();
}

Status TopKSortStepProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& vals_buf_var = shader.AddOutput("vals_buf", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const auto& idxs_buf_var = shader.AddOutput("idxs_buf", ShaderUsage::UseUniform);

  // Same composite-key tiebreaker as shared-memory path
  // Use within-row position (i - base) for direction, not global index
  const std::string asc_expr = largest_ ? "(((i - base) / uniforms.block_size) & 1u) != 0u" : "(((i - base) / uniforms.block_size) & 1u) == 0u";
  const std::string asc_tiebreak = largest_ ? "ia < ib" : "ia > ib";
  const std::string desc_tiebreak = largest_ ? "ia > ib" : "ia < ib";
  const std::string asc_swap = "va > vb || (va == vb && " + asc_tiebreak + ")";
  const std::string desc_swap = "va < vb || (va == vb && " + desc_tiebreak + ")";

  shader.MainFunctionBody()
      << "if (global_idx >= uniforms.total_threads) { return; }\n"
      << "let pcols = uniforms.padded_cols;\n"
      << "let threads_per_row = pcols / 2u;\n"
      << "let row = global_idx / threads_per_row;\n"
      << "let tid = global_idx % threads_per_row;\n"
      << "let gap = uniforms.gap;\n"
      << "let block = tid / gap;\n"
      << "let pos = tid % gap;\n"
      << "let base = row * pcols;\n"
      << "let i = base + block * 2u * gap + pos;\n"
      << "let j = i + gap;\n"
      << "let asc = " << asc_expr << ";\n"
      << "let va = " << vals_buf_var.GetByOffset("i") << ";\n"
      << "let vb = " << vals_buf_var.GetByOffset("j") << ";\n"
      << "let ia = " << idxs_buf_var.GetByOffset("i") << ";\n"
      << "let ib = " << idxs_buf_var.GetByOffset("j") << ";\n"
      << "let do_swap = select(" << desc_swap << ", " << asc_swap << ", asc);\n"
      << "if (do_swap) {\n"
      << "  " << vals_buf_var.SetByOffset("i", "vb") << "\n"
      << "  " << vals_buf_var.SetByOffset("j", "va") << "\n"
      << "  " << idxs_buf_var.SetByOffset("i", "ib") << "\n"
      << "  " << idxs_buf_var.SetByOffset("j", "ia") << "\n"
      << "}\n";

  return Status::OK();
}

Status TopKOutputProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& vals_buf_var = shader.AddInput("vals_buf", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);
  const auto& idxs_buf_var = shader.AddInput("idxs_buf", ShaderUsage::UseUniform);
  const auto& values_var = shader.AddOutput("values", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);
  const auto& indices_out = shader.AddOutput("indices", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);

  shader.MainFunctionBody()
      << "let row = workgroup_idx;\n"
      << "let pcols = uniforms.padded_cols;\n"
      << "let k = uniforms.k;\n"
      << "for (var idx = local_idx; idx < u32(k); idx += 256u) {\n"
      << "  let in_idx = u32(i32(row) * pcols + i32(idx));\n"
      << "  let out_idx = u32(i32(row) * k + i32(idx));\n"
      << "  " << values_var.SetByOffset("out_idx", vals_buf_var.GetByOffset("in_idx")) << "\n"
      << "  " << indices_out.SetByOffset("out_idx", idxs_buf_var.GetByOffset("in_idx")) << "\n"
      << "}\n";

  return Status::OK();
}

Status TopKChunkProgram::GenerateShaderCode(ShaderHelper& shader) const {
  const auto& x = shader.AddInput("x", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias | ShaderUsage::UseElementTypeAlias);
  const ShaderVariableHelper* xi = first_ ? nullptr : &shader.AddInput("xi", ShaderUsage::UseUniform);
  const auto& vals = shader.AddOutput("vals", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);
  const auto& idxs = shader.AddOutput("idxs", ShaderUsage::UseUniform | ShaderUsage::UseValueTypeAlias);

  // Elements are ordered by key (descending for largest, ascending otherwise), then by the lower index. The sentinel
  // index marks an empty slot that loses to every element, whatever its value. The first level sorts each element's key,
  // computed once at load, and reloads the winning values by index, which also keeps the sign of zero.
  // Later levels sort the values of the candidates. The padding key sorts last, and its sentinel index loses ties
  // even when the key equals the key of a NaN.
  const char* padding_key = largest_ ? "0u" : "0xffffffffu";
  const char* sentinel_value = first_ ? padding_key : (is_fp16_ ? "x_element_t(0.0h)" : "x_element_t(0.0)");
  const char* key_better = largest_ ? "ka > kb" : "ka < kb";
  shader.AdditionalImplementation()
      << "const SENT: i32 = 2147483647;\n"
      << "var<workgroup> sv: array<" << (first_ ? "u32" : "x_element_t") << ", " << kChunk << ">;\n"
      << "var<workgroup> si: array<i32, " << kChunk << ">;\n"
      << "fn topk_key(v: x_element_t) -> u32 {\n";
  // Match CPU TopK by ordering NaNs above all numbers and treating signed zeros as equal.
  if (is_fp16_) {
    shader.AdditionalImplementation()
        << "  let bits = bitcast<u32>(vec2<f16>(v, 0.0h)) & 0xffffu;\n"
        << "  let mag = bits & 0x7fffu;\n"
        << "  let key = select(~bits & 0xffffu, bits | 0x8000u, (bits & 0x8000u) == 0u);\n"
        << "  return select(select(key, 0x8000u, mag == 0u), 0xffffu, mag > 0x7c00u);\n";
  } else {
    shader.AdditionalImplementation()
        << "  let bits = bitcast<u32>(v);\n"
        << "  let mag = bits & 0x7fffffffu;\n"
        << "  let key = select(~bits, bits | 0x80000000u, (bits & 0x80000000u) == 0u);\n"
        << "  return select(select(key, 0x80000000u, mag == 0u), 0xffffffffu, mag > 0x7f800000u);\n";
  }
  shader.AdditionalImplementation() << "}\n";
  if (first_) {
    shader.AdditionalImplementation() << "fn better(ka: u32, ia: i32, kb: u32, ib: i32) -> bool {\n";
  } else {
    shader.AdditionalImplementation()
        << "fn better(va: x_element_t, ia: i32, vb: x_element_t, ib: i32) -> bool {\n"
        << "  if (ib == SENT) { return ia != SENT; }\n"
        << "  if (ia == SENT) { return false; }\n"
        << "  let ka = topk_key(va);\n"
        << "  let kb = topk_key(vb);\n";
  }
  shader.AdditionalImplementation()
      << "  return " << key_better << " || (ka == kb && ia < ib);\n"
      << "}\n"
      // Orders the pair (i, j), i < j: the better one first if best_first, else the worse one first.
      << "fn cmpx(i: u32, j: u32, best_first: bool) {\n"
      << "  let va = sv[i];\n"
      << "  let vb = sv[j];\n"
      << "  let ia = si[i];\n"
      << "  let ib = si[j];\n"
      << "  let sw = select(better(va, ia, vb, ib), better(vb, ib, va, ia), best_first);\n"
      << "  if (sw) {\n"
      << "    sv[i] = vb;\n"
      << "    sv[j] = va;\n"
      << "    si[i] = ib;\n"
      << "    si[j] = ia;\n"
      << "  }\n"
      << "}\n";

  auto& body = shader.MainFunctionBody();
  // A large dispatch spread over more dimensions has workgroups past the last one.
  body << "if (workgroup_idx >= uniforms.total_workgroups) {\n"
       << "  return;\n"
       << "}\n"
       << "let row = workgroup_idx / uniforms.num_chunks;\n"
       << "let chunk = workgroup_idx % uniforms.num_chunks;\n"
       << "let base = chunk * " << kChunk << "u;\n"
       << "let in_row = row * uniforms.in_len;\n";

  // The first level reads input elements with their positions as indices. Later levels read sorted lists of
  // kp candidates, odd lists reversed so that each pair of lists forms a bitonic sequence.
  body << "for (var t = local_idx; t < " << kChunk << "u; t += " << kWorkgroup << "u) {\n"
       << "  var v = " << sentinel_value << ";\n"
       << "  var id = SENT;\n";
  if (first_) {
    body << "  let p = base + t;\n"
         << "  if (p < uniforms.in_len) {\n"
         << "    v = topk_key(" << x.GetByOffset("in_row + p") << ");\n"
         << "    id = i32(p);\n"
         << "  }\n";
  } else {
    body << "  let r = t / " << kp_ << "u;\n"
         << "  let o = t % " << kp_ << "u;\n"
         << "  let p = base + select(t, r * " << kp_ << "u + " << kp_ - 1 << "u - o, (r & 1u) == 1u);\n"
         << "  if (p < uniforms.in_len) {\n"
         << "    v = " << x.GetByOffset("in_row + p") << ";\n"
         << "    id = i32(" << xi->GetByOffset("in_row + p") << ");\n"
         << "  }\n";
  }
  body << "  sv[t] = v;\n"
       << "  si[t] = id;\n"
       << "}\n"
       << "workgroupBarrier();\n";

  // One compare-exchange stage over the first n elements, each block of `dir_bit` alternating direction.
  auto stage = [&](uint32_t n, uint32_t gap, uint32_t dir_bit) {
    body << "for (var tid = local_idx; tid < " << n / 2 << "u; tid += " << kWorkgroup << "u) {\n"
         << "  let i = (tid / " << gap << "u) * " << 2 * gap << "u + tid % " << gap << "u;\n"
         << "  cmpx(i, i + " << gap << "u, (i & " << dir_bit << "u) == 0u);\n"
         << "}\n"
         << "workgroupBarrier();\n";
  };

  // The first level sorts every run of kp, even runs best first and odd runs worst first.
  if (first_) {
    for (uint32_t bs = 2; bs <= kp_; bs <<= 1) {
      for (uint32_t gap = bs >> 1; gap > 0; gap >>= 1) {
        stage(kChunk, gap, bs);
      }
    }
  }

  // Each level halves the runs until one is left, keeping the better of element o of run 2p and element o of run
  // 2p+1 (the best kp of the bitonic pair, itself bitonic) as run p, then sorts each run, alternating direction.
  for (uint32_t n = kChunk; n > kp_; n >>= 1) {
    const uint32_t half = n / 2;
    const uint32_t per_thread = (half + kWorkgroup - 1) / kWorkgroup;
    // Each level is in its own scope, so the names below can repeat.
    body << "{\n";
    for (uint32_t q = 0; q < per_thread; ++q) {
      body << "let t" << q << " = local_idx + " << q * kWorkgroup << "u;\n"
           << "var wv" << q << " = " << sentinel_value << ";\n"
           << "var wi" << q << " = SENT;\n"
           << "if (t" << q << " < " << half << "u) {\n"
           << "  let i = (t" << q << " / " << kp_ << "u) * " << 2 * kp_ << "u + t" << q << " % " << kp_ << "u;\n"
           << "  let j = i + " << kp_ << "u;\n"
           << "  let a = select(i, j, better(sv[j], si[j], sv[i], si[i]));\n"
           << "  wv" << q << " = sv[a];\n"
           << "  wi" << q << " = si[a];\n"
           << "}\n";
    }
    body << "workgroupBarrier();\n";
    for (uint32_t q = 0; q < per_thread; ++q) {
      body << "if (t" << q << " < " << half << "u) {\n"
           << "  sv[t" << q << "] = wv" << q << ";\n"
           << "  si[t" << q << "] = wi" << q << ";\n"
           << "}\n";
    }
    body << "workgroupBarrier();\n";
    for (uint32_t gap = kp_ >> 1; gap > 0; gap >>= 1) {
      stage(half, gap, kp_);
    }
    body << "}\n";
  }

  if (last_) {
    body << "for (var t = local_idx; t < uniforms.k; t += " << kWorkgroup << "u) {\n"
         << "  let o_off = row * uniforms.k + t;\n"
         << "  " << vals.SetByOffset("o_off", "vals_value_t(sv[t])") << "\n"
         << "  " << idxs.SetByOffset("o_off", "idxs_value_t(si[t])") << "\n"
         << "}\n";
  } else {
    // The first level holds keys, so it reloads each candidate's value by index. Padding reads a safe offset and
    // keeps its sentinel index.
    const auto value = first_ ? x.GetByOffset("in_row + select(u32(si[t]), 0u, si[t] == SENT)")
                              : std::string{"vals_value_t(sv[t])"};
    body << "for (var t = local_idx; t < " << kp_ << "u; t += " << kWorkgroup << "u) {\n"
         << "  let o_off = row * uniforms.num_chunks * " << kp_ << "u + chunk * " << kp_ << "u + t;\n"
         << "  " << vals.SetByOffset("o_off", value) << "\n"
         << "  " << idxs.SetByOffset("o_off", "idxs_value_t(si[t])") << "\n"
         << "}\n";
  }

  return Status::OK();
}

static uint32_t NextPowerOf2(uint32_t v) {
  v--;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  v++;
  return v;
}

// The chunked path needs 16 KiB of workgroup storage and workgroups of kWorkgroup threads. Each level binds its inputs
// and outputs. A tensor larger than maxStorageBufferBindingSize takes one binding per segment so every level must fit
// its segments in maxStorageBuffersPerShaderStage.
static bool UseChunkedTopK(ComputeContext& context, int64_t rows, int64_t cols, int64_t k, size_t element_size) {
  if (k < 1 || k > TopKChunkProgram::kMaxK || cols >= std::numeric_limits<int32_t>::max() ||
      rows > std::numeric_limits<uint32_t>::max() / cols) {
    return false;
  }
  const auto& limits = context.DeviceLimits();
  if (limits.maxComputeWorkgroupStorageSize < 2 * TopKChunkProgram::kChunk * sizeof(uint32_t) ||
      limits.maxComputeWorkgroupSizeX < TopKChunkProgram::kWorkgroup ||
      limits.maxComputeInvocationsPerWorkgroup < TopKChunkProgram::kWorkgroup) {
    return false;
  }
  const auto segments = [&limits](uint64_t bytes) {
    return GetStorageBufferSegmentCount(bytes, limits.maxStorageBufferBindingSize);
  };
  const uint64_t kp = std::max(2u, NextPowerOf2(static_cast<uint32_t>(k)));
  uint64_t in_len = static_cast<uint64_t>(cols);
  for (bool first = true;; first = false) {
    const uint64_t num_chunks = (in_len + TopKChunkProgram::kChunk - 1) / TopKChunkProgram::kChunk;
    const bool last = num_chunks == 1;
    const uint64_t out_len = last ? static_cast<uint64_t>(k) : num_chunks * kp;
    const uint64_t bindings = segments(rows * in_len * element_size) +
                              (first ? 0 : segments(rows * in_len * sizeof(int32_t))) +
                              segments(rows * out_len * element_size) +
                              segments(rows * out_len * (last ? sizeof(int64_t) : sizeof(int32_t)));
    if (bindings > limits.maxStorageBuffersPerShaderStage) {
      return false;
    }
    if (last) {
      return true;
    }
    in_len = num_chunks * kp;
  }
}

Status TopK::ComputeInternal(ComputeContext& context) const {
  const auto* input_tensor = context.Input(0);
  const TensorShape& input_shape = input_tensor->Shape();
  const size_t input_rank = input_shape.NumDimensions();

  // Get K value
  int64_t k;
  if (opset_ <= 9) {
    k = attr_k_;
  } else {
    const auto* k_tensor = context.Input(1);
    ORT_ENFORCE(k_tensor != nullptr, "K input tensor is required for TopK opset >= 10");
    ORT_ENFORCE(k_tensor->Shape().Size() == 1, "K tensor should be a scalar or 1-element tensor");
    k = k_tensor->Data<int64_t>()[0];
  }

  ORT_ENFORCE(k >= 0, "k must be non-negative, got ", k);

  // Normalize axis
  const int64_t axis = HandleNegativeAxis(axis_, static_cast<int64_t>(input_rank));

  ORT_ENFORCE(k <= input_shape[onnxruntime::narrow<size_t>(axis)],
              "k (", k, ") must not be greater than the axis dimension (", input_shape[onnxruntime::narrow<size_t>(axis)], ")");

  // Compute output shape
  TensorShape output_shape = input_shape;
  output_shape[onnxruntime::narrow<size_t>(axis)] = k;

  if (output_shape.Size() == 0) {
    context.Output(0, output_shape);
    context.Output(1, output_shape);
    return Status::OK();
  }

  // Determine if transpose is needed (when axis is not the last dimension)
  const bool is_transpose_required = static_cast<size_t>(axis) < input_rank - 1;

  // Build permutation for transpose
  InlinedVector<size_t> perm(input_rank);
  std::iota(perm.begin(), perm.end(), 0);
  if (is_transpose_required) {
    perm[static_cast<size_t>(axis)] = static_cast<size_t>(input_rank - 1);
    perm[static_cast<size_t>(input_rank - 1)] = static_cast<size_t>(axis);
  }

  // Prepare input (transpose if needed)
  const Tensor* effective_input = input_tensor;
  Tensor transposed_input;
  TensorShape effective_input_shape = input_shape;

  if (is_transpose_required) {
    TensorShapeVector transposed_dims;
    for (auto e : perm) {
      transposed_dims.push_back(input_shape[e]);
    }
    effective_input_shape = TensorShape(transposed_dims);
    transposed_input = context.CreateGPUTensor(input_tensor->DataType(), effective_input_shape);
    ORT_RETURN_IF_ERROR(Transpose::DoTranspose(context, perm, *input_tensor, transposed_input));
    effective_input = &transposed_input;
  }

  // Dimensions for the kernel
  const int64_t cols = effective_input_shape[input_rank - 1];
  const int64_t rows = effective_input_shape.Size() / cols;
  const bool is_fp16 = input_tensor->GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;

  // Prepare output tensors
  Tensor* values_output;
  Tensor* indices_output;
  Tensor transposed_values;
  Tensor transposed_indices;

  TensorShape effective_output_shape = effective_input_shape;
  effective_output_shape[input_rank - 1] = k;

  if (is_transpose_required) {
    transposed_values = context.CreateGPUTensor(input_tensor->DataType(), effective_output_shape);
    transposed_indices = context.CreateGPUTensor(DataTypeImpl::GetType<int64_t>(), effective_output_shape);
    values_output = context.Output(0, output_shape);
    indices_output = context.Output(1, output_shape);
  } else {
    values_output = context.Output(0, output_shape);
    indices_output = context.Output(1, output_shape);
  }

  bool largest = largest_ != 0;
  uint32_t padded = NextPowerOf2(static_cast<uint32_t>(cols));

  // Determine which output tensors the sort kernels write to
  Tensor* sort_values_out = is_transpose_required ? &transposed_values : values_output;
  Tensor* sort_indices_out = is_transpose_required ? &transposed_indices : indices_output;

  if (padded <= 2048) {
    // Small path: single-dispatch shared-memory bitonic sort
    uint32_t wg_size = std::min(padded, 256u);
    TopKProgram program{wg_size, padded, largest, is_fp16};

    program
        .AddInputs({{effective_input, ProgramTensorMetadataDependency::TypeAndRank}})
        .AddOutputs({{sort_values_out, ProgramTensorMetadataDependency::TypeAndRank}})
        .AddOutputs({{sort_indices_out, ProgramTensorMetadataDependency::TypeAndRank}})
        .CacheHint(std::to_string(wg_size), std::to_string(padded), largest ? "largest" : "smallest", is_fp16 ? "fp16" : "fp32")
        .SetWorkgroupSize(wg_size)
        .SetDispatchGroupSize(static_cast<uint32_t>(rows))
        .AddUniformVariables({{static_cast<int32_t>(cols)},
                              {static_cast<int32_t>(k)}});

    ORT_RETURN_IF_ERROR(context.RunProgram(program));
  } else if (UseChunkedTopK(context, rows, cols, k, input_tensor->DataType()->Size())) {
    // The chunked path takes about log(cols) / log(2048 / kp) dispatches, 2 for cols up to 2048 * 2048 / kp.
    constexpr uint32_t kChunk = TopKChunkProgram::kChunk;
    const uint32_t u_rows = static_cast<uint32_t>(rows);
    const uint32_t u_k = static_cast<uint32_t>(k);
    // k = 1 uses the kernel of k = 2.
    const uint32_t kp = std::max(2u, NextPowerOf2(u_k));
    uint32_t in_len = static_cast<uint32_t>(cols);
    bool first = true;
    // Levels write their candidates to two pairs of buffers in turn. Each level is smaller than the one before so the
    // buffers made for the first two levels hold every later one.
    Tensor cand_vals[2];
    Tensor cand_idxs[2];
    uint32_t level = 0;
    const Tensor* in_vals = effective_input;
    const Tensor* in_idxs = nullptr;
    while (true) {
      const uint32_t num_chunks = (in_len + kChunk - 1) / kChunk;
      const bool last = num_chunks == 1;
      // The first level holds keys, not values, so it cannot write the outputs. It always has at least 2 chunks,
      // since this path runs only for more than 2048 columns.
      ORT_RETURN_IF(first && last, "TopK: the first level of the chunked path must have more than one chunk.");
      Tensor* out_vals = sort_values_out;
      Tensor* out_idxs = sort_indices_out;
      if (!last) {
        const uint32_t slot = level % 2;
        if (level < 2) {
          const int64_t n = static_cast<int64_t>(u_rows) * num_chunks * kp;
          cand_vals[slot] = context.CreateGPUTensor(input_tensor->DataType(), TensorShape{n});
          cand_idxs[slot] = context.CreateGPUTensor(DataTypeImpl::GetType<int32_t>(), TensorShape{n});
        }
        out_vals = &cand_vals[slot];
        out_idxs = &cand_idxs[slot];
      }
      TopKChunkProgram prog{kp, first, last, largest, is_fp16};
      prog.AddInput({in_vals, ProgramTensorMetadataDependency::TypeAndRank});
      if (!first) {
        prog.AddInput({in_idxs, ProgramTensorMetadataDependency::TypeAndRank});
      }
      prog.AddOutputs({{out_vals, ProgramTensorMetadataDependency::TypeAndRank},
                       {out_idxs, ProgramTensorMetadataDependency::TypeAndRank}})
          .CacheHint(std::to_string(kp), first ? "first" : "merge", last ? "last" : "mid",
                     largest ? "largest" : "smallest", is_fp16 ? "fp16" : "fp32")
          .SetWorkgroupSize(TopKChunkProgram::kWorkgroup)
          .SetDispatchGroupSize(u_rows * num_chunks)
          .AddUniformVariables({{in_len}, {num_chunks}, {u_k}, {u_rows * num_chunks}});
      ORT_RETURN_IF_ERROR(context.RunProgram(prog));
      if (last) {
        break;
      }
      in_vals = out_vals;
      in_idxs = out_idxs;
      in_len = num_chunks * kp;
      first = false;
      ++level;
    }
  } else {
    // Large path: multi-dispatch global-memory bitonic sort
    uint32_t u_rows = static_cast<uint32_t>(rows);

    // Allocate padded global buffers for sorting
    Tensor vals_buf = context.CreateGPUTensor(input_tensor->DataType(), TensorShape{static_cast<int64_t>(u_rows) * padded});
    Tensor idxs_buf = context.CreateGPUTensor(DataTypeImpl::GetType<int32_t>(), TensorShape{static_cast<int64_t>(u_rows) * padded});

    // 1. Init: load input + padding into global buffers
    TopKInitProgram init_prog{largest, is_fp16};
    init_prog
        .AddInputs({{effective_input, ProgramTensorMetadataDependency::TypeAndRank}})
        .AddOutputs({{&vals_buf, ProgramTensorMetadataDependency::TypeAndRank}})
        .AddOutputs({{&idxs_buf, ProgramTensorMetadataDependency::TypeAndRank}})
        .CacheHint(largest ? "largest" : "smallest", is_fp16 ? "fp16" : "fp32")
        .SetWorkgroupSize(256)
        .SetDispatchGroupSize(u_rows)
        .AddUniformVariables({{static_cast<int32_t>(cols)},
                              {static_cast<int32_t>(padded)}});
    ORT_RETURN_IF_ERROR(context.RunProgram(init_prog));

    // 2. Bitonic sort steps in global memory
    uint32_t total_threads = u_rows * (padded / 2);
    uint32_t num_wg = (total_threads + 255) / 256;

    for (uint32_t block_size = 2; block_size <= padded; block_size <<= 1) {
      for (uint32_t gap = block_size >> 1; gap > 0; gap >>= 1) {
        TopKSortStepProgram step_prog{largest};
        step_prog
            .AddOutputs({{&vals_buf, ProgramTensorMetadataDependency::TypeAndRank}})
            .AddOutputs({{&idxs_buf, ProgramTensorMetadataDependency::TypeAndRank}})
            .CacheHint(largest ? "largest" : "smallest")
            .SetWorkgroupSize(256)
            .SetDispatchGroupSize(num_wg)
            .AddUniformVariables({{block_size},
                                  {gap},
                                  {padded},
                                  {total_threads}});
        ORT_RETURN_IF_ERROR(context.RunProgram(step_prog));
      }
    }

    // 3. Output: copy top-K from sorted global buffer to output
    TopKOutputProgram out_prog{};
    out_prog
        .AddInputs({{&vals_buf, ProgramTensorMetadataDependency::TypeAndRank}})
        .AddInputs({{&idxs_buf, ProgramTensorMetadataDependency::TypeAndRank}})
        .AddOutputs({{sort_values_out, ProgramTensorMetadataDependency::TypeAndRank}})
        .AddOutputs({{sort_indices_out, ProgramTensorMetadataDependency::TypeAndRank}})
        .CacheHint("output")
        .SetWorkgroupSize(256)
        .SetDispatchGroupSize(u_rows)
        .AddUniformVariables({{static_cast<int32_t>(padded)},
                              {static_cast<int32_t>(k)}});
    ORT_RETURN_IF_ERROR(context.RunProgram(out_prog));
  }

  // Transpose outputs back if needed
  if (is_transpose_required) {
    ORT_RETURN_IF_ERROR(Transpose::DoTranspose(context, perm, transposed_values, *values_output));
    ORT_RETURN_IF_ERROR(Transpose::DoTranspose(context, perm, transposed_indices, *indices_output));
  }

  return Status::OK();
}

}  // namespace webgpu
}  // namespace onnxruntime
