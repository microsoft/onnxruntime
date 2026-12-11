// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cuda/quantization/gather_packed.h"

#include <type_traits>

#include "contrib_ops/cpu/quantization/gguf_quant_tables.h"
#ifdef USE_TRELLIS
#include "contrib_ops/cpu/quantization/trellis_quant.h"
#endif
#include "core/framework/allocator.h"
#include "core/providers/cuda/cuda_common.h"

namespace onnxruntime {
namespace contrib {
namespace cuda {

namespace {
bool PackedTensorBytesFit(int64_t rows, int64_t columns, size_t element_bytes) {
  size_t row_bytes = 0;
  size_t bytes = 0;
  return rows >= 0 && columns >= 0 &&
         IAllocator::CalcMemSizeForArray(static_cast<size_t>(columns), element_bytes, &row_bytes) &&
         IAllocator::CalcMemSizeForArray(static_cast<size_t>(rows), row_bytes, &bytes) &&
         bytes <= static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max());
}
}  // namespace

#define REGISTER_GATHER_PACKED_CUDA(T2, Tind)                              \
  ONNX_OPERATOR_TWO_TYPED_KERNEL_EX(                                       \
      GatherPacked,                                                        \
      kMSDomain, 1,                                                        \
      T2, Tind,                                                            \
      kCudaExecutionProvider,                                              \
      (*KernelDefBuilder::Create())                                        \
          .TypeConstraint("T1", DataTypeImpl::GetTensorType<uint8_t>())    \
          .TypeConstraint("T2", DataTypeImpl::GetTensorType<T2>())         \
          .TypeConstraint("Tind", DataTypeImpl::GetTensorType<Tind>())     \
          .TypeConstraint("Tscale", DataTypeImpl::GetTensorType<float>()), \
      GatherPacked<T2, Tind>);

REGISTER_GATHER_PACKED_CUDA(float, int32_t)
REGISTER_GATHER_PACKED_CUDA(float, int64_t)
REGISTER_GATHER_PACKED_CUDA(MLFloat16, int32_t)
REGISTER_GATHER_PACKED_CUDA(MLFloat16, int64_t)
REGISTER_GATHER_PACKED_CUDA(BFloat16, int32_t)
REGISTER_GATHER_PACKED_CUDA(BFloat16, int64_t)

#undef REGISTER_GATHER_PACKED_CUDA

template <typename T2, typename Tind>
GatherPacked<T2, Tind>::GatherPacked(const OpKernelInfo& info) : CudaKernel(info) {
  ORT_ENFORCE(info.GetAttr<int64_t>("K", &k_).IsOK() && k_ > 0, "GatherPacked requires K > 0");
  ORT_ENFORCE(k_ <= kGatherPackedMaxK, "GatherPacked requires K <= ", kGatherPackedMaxK);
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
    trellis_quant::TrellisDesc desc;
    ORT_ENFORCE(trellis_quant::ParseGatherTrellisDesc(desc_attr, k_, desc),
                "GatherPacked: invalid trellis_desc for K=", k_,
                "; rows_kind must be 0 and cols_kind 0 or 1 (block 128, 1 shard)");
    trellis_had_in_ = desc.had_in;
  }
#endif
}

template <typename T2, typename Tind>
Status GatherPacked<T2, Tind>::ComputeInternal(OpKernelContext* context) const {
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
  const int64_t num_rows = indices_shape.Size();
  ORT_RETURN_IF_NOT(num_rows >= 0 && num_rows <= kGatherPackedMaxRows &&
                        num_rows <= GetDeviceProp().maxGridSize[0],
                    "GatherPacked index count exceeds the CUDA grid limit");
  ORT_RETURN_IF_NOT(PackedTensorBytesFit(num_rows, k_, sizeof(T2)) &&
                        PackedTensorBytesFit(vocab_size, row_bytes_, 1),
                    "GatherPacked tensor byte size exceeds the supported address range");
  ORT_RETURN_IF_NOT(num_rows == 0 || vocab_size > 0,
                    "GatherPacked requires a nonempty vocabulary for nonempty indices");
  if (!is_trellis_) {
    ORT_RETURN_IF_NOT(trellis_pre == nullptr && trellis_post == nullptr,
                      "GatherPacked trellis side inputs require a supported native EXL3 packed_type");
  } else {
    // Validate the format and scale shapes before the empty-request return, so a malformed model does not pass an
    // empty request and then fail on the first nonempty one.
    ORT_RETURN_IF_NOT((vocab_size % 16) == 0, "GatherPacked EXL3 requires vocab_size to be a multiple of 16");
    ORT_RETURN_IF_NOT(trellis_pre == nullptr ||
                          (trellis_pre->Shape().NumDimensions() == 1 && trellis_pre->Shape()[0] == k_),
                      "GatherPacked trellis_pre must have shape [K]");
    ORT_RETURN_IF_NOT(trellis_post == nullptr ||
                          (trellis_post->Shape().NumDimensions() == 1 && trellis_post->Shape()[0] == vocab_size),
                      "GatherPacked trellis_post must have shape [vocab_size]");
  }

  TensorShapeVector out_dims = indices_shape.AsShapeVector();
  out_dims.push_back(k_);
  Tensor* output = context->Output(0, TensorShape(out_dims));

  if (num_rows == 0) return Status::OK();

  constexpr int out_dtype =
      std::is_same_v<T2, BFloat16> ? 16 : (std::is_same_v<T2, MLFloat16> ? 10 : 1);
  constexpr bool is_int64 = std::is_same_v<Tind, int64_t>;

  if (is_trellis_) {
#ifdef USE_TRELLIS
    GatherPackedTrellisParams params{};
    params.data = data->Data<uint8_t>();
    params.indices = indices->DataRaw();
    params.indices_are_int64 = is_int64;
    params.pre = trellis_pre != nullptr ? trellis_pre->Data<float>() : nullptr;
    params.post = trellis_post != nullptr ? trellis_post->Data<float>() : nullptr;
    params.num_rows = num_rows;
    params.vocab_size = vocab_size;
    params.k = k_;
    params.rate_code = gguf_quant::TrellisBits(ggml_type_);
    params.had_in = trellis_had_in_;

    return LaunchGatherPackedTrellisCuda(Stream(context), params, output->MutableDataRaw(), out_dtype);
#else
    return ORT_MAKE_STATUS(ONNXRUNTIME, NOT_IMPLEMENTED, "GatherPacked EXL3 support is disabled in this build");
#endif
  }

  return LaunchGatherPackedCuda(
      Stream(context),
      data->Data<uint8_t>(),
      indices->DataRaw(),
      is_int64,
      output->MutableDataRaw(),
      out_dtype,
      num_rows,
      vocab_size,
      k_,
      row_bytes_,
      static_cast<int>(ggml_type_));
}

}  // namespace cuda
}  // namespace contrib
}  // namespace onnxruntime
