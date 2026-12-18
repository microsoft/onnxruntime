// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <array>
#include <type_traits>

#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"
#ifdef USE_TRELLIS
#include "contrib_ops/cpu/quantization/trellis_quant.h"
#endif
#include "core/common/common.h"
#include "core/common/float16.h"
#include "core/common/inlined_containers.h"
#include "core/common/safeint.h"
#include "core/framework/op_kernel.h"
#include "core/framework/tensor_shape.h"
#include "core/platform/threadpool.h"

namespace onnxruntime {
namespace contrib {

template <typename T2, typename Tind>
class GatherPacked final : public OpKernel {
 public:
  explicit GatherPacked(const OpKernelInfo& info) : OpKernel(info) {
    ORT_ENFORCE(info.GetAttr<int64_t>("K", &k_).IsOK() && k_ > 0, "GatherPacked requires K > 0");
    ORT_ENFORCE(info.GetAttr<int64_t>("packed_type", &ggml_type_).IsOK(), "GatherPacked requires packed_type");
#ifdef USE_TRELLIS
    is_trellis_ = gguf_quant::IsExl3Type(ggml_type_);
    ORT_ENFORCE(gguf_quant::IsGgmlTypeSupported(ggml_type_) || is_trellis_,
                "GatherPacked: unsupported packed_type=", ggml_type_);
#else
    ORT_ENFORCE(gguf_quant::IsGgmlTypeSupported(ggml_type_), "GatherPacked: unsupported packed_type=", ggml_type_);
#endif
    row_bytes_ = gguf_quant::GgmlRowBytes(static_cast<int>(ggml_type_), k_);
    ORT_ENFORCE(row_bytes_ > 0, "GatherPacked: unsupported packed_type=", ggml_type_, " or invalid K=", k_);
#ifdef USE_TRELLIS
    if (is_trellis_) {
      ORT_ENFORCE((k_ % 16) == 0, "GatherPacked trellis requires K to be a multiple of 16");
      std::vector<int64_t> desc_attr;
      static_cast<void>(info.GetAttrs<int64_t>("trellis_desc", desc_attr));
      ORT_ENFORCE(trellis_quant::ParseGatherTrellisDesc(desc_attr, k_, trellis_desc_),
                  "GatherPacked: invalid trellis_desc for K=", k_,
                  "; rows_kind must be 0 and cols_kind 0 or 1 (block 128, 1 shard)");
    }
#endif
  }

  Status Compute(OpKernelContext* context) const override {
    const Tensor* data = context->Input<Tensor>(0);
    const Tensor* indices = context->Input<Tensor>(1);
    const Tensor* trellis_pre = context->InputCount() > 2 ? context->Input<Tensor>(2) : nullptr;
    const Tensor* trellis_post = context->InputCount() > 3 ? context->Input<Tensor>(3) : nullptr;
    const auto& data_shape = data->Shape();
    ORT_RETURN_IF_NOT(data_shape.NumDimensions() == 2, "GatherPacked data must be 2D [vocab_size, row_bytes]");
    const int64_t vocab_size = data_shape[0];
    ORT_RETURN_IF_NOT(data_shape[1] == row_bytes_,
                      "GatherPacked data.shape[1]=", data_shape[1], " does not match expected row_bytes=", row_bytes_);

    const auto& indices_shape = indices->Shape();
    TensorShapeVector out_dims = indices_shape.AsShapeVector();
    out_dims.push_back(k_);
    Tensor* output = context->Output(0, TensorShape(out_dims));

    const int64_t num_rows = indices_shape.Size();
    if (!is_trellis_) {
      ORT_RETURN_IF_NOT(trellis_pre == nullptr && trellis_post == nullptr,
                        "GatherPacked trellis side inputs require a supported native EXL3 packed_type");
    } else {
      // Validate the format and scale shapes before the empty-request return, as the CUDA kernel does.
      ORT_RETURN_IF_NOT((vocab_size % 16) == 0, "GatherPacked EXL3 requires vocab_size to be a multiple of 16");
      ORT_RETURN_IF_NOT(trellis_pre == nullptr ||
                            (trellis_pre->Shape().NumDimensions() == 1 && trellis_pre->Shape()[0] == k_),
                        "GatherPacked trellis_pre must have shape [K]");
      ORT_RETURN_IF_NOT(trellis_post == nullptr ||
                            (trellis_post->Shape().NumDimensions() == 1 && trellis_post->Shape()[0] == vocab_size),
                        "GatherPacked trellis_post must have shape [vocab_size]");
    }
    if (num_rows == 0) return Status::OK();
    ORT_RETURN_IF_NOT(vocab_size > 0, "GatherPacked requires a nonempty vocabulary for nonempty indices");

    const uint8_t* data_ptr = data->Data<uint8_t>();
    const Tind* idx_ptr = indices->Data<Tind>();
    T2* out_ptr = output->MutableData<T2>();

    auto* tp = context->GetOperatorThreadPool();
    const size_t k = SafeInt<size_t>(k_);
    const std::ptrdiff_t rows = SafeInt<std::ptrdiff_t>(num_rows);

    if (is_trellis_) {
#ifdef USE_TRELLIS
      const trellis_quant::TrellisDesc& desc = trellis_desc_;
      const float* pre_ptr = trellis_pre != nullptr ? trellis_pre->Data<float>() : nullptr;
      const float* post_ptr = trellis_post != nullptr ? trellis_post->Data<float>() : nullptr;
      const int rate_code = gguf_quant::TrellisBits(ggml_type_);

      concurrency::ThreadPool::TryBatchParallelFor(
          tp, rows,
          [&](std::ptrdiff_t r) {
            const int64_t raw_id = static_cast<int64_t>(idx_ptr[r]);
            const int64_t tok = (raw_id >= 0 && raw_id < vocab_size) ? raw_id : 0;
            T2* dst_row = out_ptr + static_cast<size_t>(r) * k;
            if constexpr (std::is_same_v<T2, float>) {
              ORT_ENFORCE(trellis_quant::GatherRowCpu(
                  data_ptr, rate_code, k_, vocab_size, tok, pre_ptr, post_ptr, desc, dst_row));
            } else {
              std::vector<float> row_f32(k);
              ORT_ENFORCE(trellis_quant::GatherRowCpu(
                  data_ptr, rate_code, k_, vocab_size, tok, pre_ptr, post_ptr, desc, row_f32.data()));
              for (size_t j = 0; j < k; ++j) {
                dst_row[j] = T2(row_f32[j]);
              }
            }
          },
          0);
      return Status::OK();
#else
      return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "GatherPacked EXL3 support is disabled in this build");
#endif
    }

    const int type_id = static_cast<int>(ggml_type_);
    const size_t rb = SafeInt<size_t>(row_bytes_);
    constexpr size_t kChunkSize = 256;
    int64_t block_elems = 0, block_bytes = 0;
    ORT_ENFORCE(gguf_quant::GgmlTypeBlockInfo(type_id, block_elems, block_bytes) &&
                    kChunkSize % block_elems == 0,
                "GatherPacked CPU conversion chunks must contain whole packed blocks");

    concurrency::ThreadPool::TryBatchParallelFor(
        tp, rows,
        [&](std::ptrdiff_t r) {
          const int64_t raw_id = static_cast<int64_t>(idx_ptr[r]);
          const int64_t tok = (raw_id >= 0 && raw_id < vocab_size) ? raw_id : 0;
          const uint8_t* src_row = data_ptr + static_cast<size_t>(tok) * rb;
          T2* dst_row = out_ptr + static_cast<size_t>(r) * k;
          if constexpr (std::is_same_v<T2, float>) {
            ORT_ENFORCE(gguf_quant::DequantizeGgufRowCpu(src_row, type_id, k_, dst_row));
          } else {
            std::array<float, kChunkSize> tmp;
            for (size_t offset = 0; offset < k;) {
              const size_t count = std::min(kChunkSize, k - offset);
              const uint8_t* src_chunk = src_row + (offset / block_elems) * block_bytes;
              ORT_ENFORCE(gguf_quant::DequantizeGgufRowCpu(src_chunk, type_id, count, tmp.data()));
              for (size_t j = 0; j < count; ++j) {
                dst_row[offset + j] = T2(tmp[j]);
              }
              offset += count;
            }
          }
        },
        0);

    return Status::OK();
  }

 private:
  int64_t k_{0};
  int64_t ggml_type_{-1};
  int64_t row_bytes_{0};
  bool is_trellis_{false};
#ifdef USE_TRELLIS
  trellis_quant::TrellisDesc trellis_desc_;
#endif
};

#define REGISTER_GATHER_PACKED_CPU(T2, Tind)                               \
  ONNX_OPERATOR_TWO_TYPED_KERNEL_EX(                                       \
      GatherPacked,                                                        \
      kMSDomain, 1,                                                        \
      T2, Tind,                                                            \
      kCpuExecutionProvider,                                               \
      (*KernelDefBuilder::Create())                                        \
          .TypeConstraint("T1", DataTypeImpl::GetTensorType<uint8_t>())    \
          .TypeConstraint("T2", DataTypeImpl::GetTensorType<T2>())         \
          .TypeConstraint("Tind", DataTypeImpl::GetTensorType<Tind>())     \
          .TypeConstraint("Tscale", DataTypeImpl::GetTensorType<float>()), \
      GatherPacked<T2, Tind>);

REGISTER_GATHER_PACKED_CPU(float, int32_t)
REGISTER_GATHER_PACKED_CPU(float, int64_t)
REGISTER_GATHER_PACKED_CPU(MLFloat16, int32_t)
REGISTER_GATHER_PACKED_CPU(MLFloat16, int64_t)
REGISTER_GATHER_PACKED_CPU(BFloat16, int32_t)
REGISTER_GATHER_PACKED_CPU(BFloat16, int64_t)

#undef REGISTER_GATHER_PACKED_CPU

}  // namespace contrib
}  // namespace onnxruntime
