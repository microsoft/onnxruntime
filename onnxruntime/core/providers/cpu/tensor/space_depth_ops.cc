// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/cpu/tensor/space_depth_ops.h"
#include "core/common/eigen_common_wrapper.h"
#include "core/platform/threadpool.h"
#include <array>

namespace onnxruntime {

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    SpaceToDepth,
    1,
    12,
    KernelDefBuilder()
        .TypeConstraint("T", {DataTypeImpl::GetTensorType<float>(),
                              DataTypeImpl::GetTensorType<double>(),
                              DataTypeImpl::GetTensorType<uint8_t>(),
                              DataTypeImpl::GetTensorType<int8_t>()}),
    SpaceToDepth);

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    SpaceToDepth,
    13,
    27,
    KernelDefBuilder()
        .TypeConstraint("T", {DataTypeImpl::GetTensorType<float>(),
                              DataTypeImpl::GetTensorType<double>(),
                              DataTypeImpl::GetTensorType<uint8_t>(),
                              DataTypeImpl::GetTensorType<int8_t>()}),
    SpaceToDepth);

ONNX_CPU_OPERATOR_KERNEL(
    SpaceToDepth,
    28,
    KernelDefBuilder()
        .TypeConstraint("T", {DataTypeImpl::GetTensorType<float>(),
                              DataTypeImpl::GetTensorType<double>(),
                              DataTypeImpl::GetTensorType<uint8_t>(),
                              DataTypeImpl::GetTensorType<int8_t>()}),
    SpaceToDepth);

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    DepthToSpace,
    1, 10,
    KernelDefBuilder()
        .TypeConstraint("T", {DataTypeImpl::GetTensorType<float>(),
                              DataTypeImpl::GetTensorType<double>()}),
    DepthToSpace);

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    DepthToSpace,
    11,
    12,
    KernelDefBuilder()
        .TypeConstraint("T", {DataTypeImpl::GetTensorType<float>(),
                              DataTypeImpl::GetTensorType<double>(),
                              DataTypeImpl::GetTensorType<uint8_t>(),
                              DataTypeImpl::GetTensorType<int8_t>()}),
    DepthToSpace);

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    DepthToSpace,
    13,
    27,
    KernelDefBuilder()
        .TypeConstraint("T", {DataTypeImpl::GetTensorType<float>(),
                              DataTypeImpl::GetTensorType<double>(),
                              DataTypeImpl::GetTensorType<uint8_t>(),
                              DataTypeImpl::GetTensorType<int8_t>()}),
    DepthToSpace);

ONNX_CPU_OPERATOR_KERNEL(
    DepthToSpace,
    28,
    KernelDefBuilder()
        .TypeConstraint("T", {DataTypeImpl::GetTensorType<float>(),
                              DataTypeImpl::GetTensorType<double>(),
                              DataTypeImpl::GetTensorType<uint8_t>(),
                              DataTypeImpl::GetTensorType<int8_t>()}),
    DepthToSpace);

// intermediate tensor shapes are:
// (batch, blocksize, blocksize, input_depth / (blocksize * blocksize), input_height, input_width) for DepthToSpace
// (batch, input_depth, input_height / blocksize, blocksize, input_width / blocksize, blocksize) for SpaceToDepth
constexpr int IntermediateTensorRank = 6;

template <typename T>
using EigenTensorMap = Eigen::TensorMap<Eigen::Tensor<T, IntermediateTensorRank, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned>;

template <typename T>
using ConstEigenTensorMap = Eigen::TensorMap<Eigen::Tensor<const T, IntermediateTensorRank, Eigen::RowMajor, Eigen::DenseIndex>, Eigen::Aligned>;

// helper method to fill in output buffer
// only this portion is templated to minimize binary size
template <typename T>
static void SpaceDepthOpCpuImpl(const T* input_data, T* output_data,
                                const std::array<Eigen::DenseIndex, IntermediateTensorRank>& permutation,
                                const Eigen::DenseIndex batch_size,  // dim0 in both input and output
                                const Eigen::DenseIndex in_dim1, const Eigen::DenseIndex in_dim2, const Eigen::DenseIndex in_dim3,
                                const Eigen::DenseIndex in_dim4, const Eigen::DenseIndex in_dim5,
                                const Eigen::DenseIndex out_dim1, const Eigen::DenseIndex out_dim2, const Eigen::DenseIndex out_dim3,
                                const Eigen::DenseIndex out_dim4, const Eigen::DenseIndex out_dim5) {
  EigenTensorMap<T>(output_data, batch_size, out_dim1, out_dim2, out_dim3, out_dim4, out_dim5) =
      ConstEigenTensorMap<T>(input_data, batch_size,
                             in_dim1, in_dim2, in_dim3, in_dim4, in_dim5)
          .shuffle(permutation);
}

namespace {

// Writes one DepthToSpace output row: element (w * kBlock + j) is column w of
// input row j, where consecutive input rows are src_stride elements apart.
template <typename T, std::ptrdiff_t kBlock>
void InterleaveRow(const T* src, std::ptrdiff_t src_stride, T* dst, std::ptrdiff_t width) {
  for (std::ptrdiff_t w = 0; w < width; ++w) {
    for (std::ptrdiff_t j = 0; j < kBlock; ++j) {
      dst[w * kBlock + j] = src[j * src_stride + w];
    }
  }
}

template <typename T>
void InterleaveRow(const T* src, std::ptrdiff_t src_stride, T* dst, std::ptrdiff_t width,
                   std::ptrdiff_t block) {
  for (std::ptrdiff_t w = 0; w < width; ++w) {
    for (std::ptrdiff_t j = 0; j < block; ++j) {
      dst[w * block + j] = src[j * src_stride + w];
    }
  }
}

// DepthToSpace written as row interleaves. A work item is one (batch, output
// channel, input row) and writes the `blocksize` output rows built from it, so
// every load and store walks contiguous memory.
template <typename T>
void DepthToSpaceImpl(const T* input, T* output, bool is_dcr, std::ptrdiff_t batch,
                      std::ptrdiff_t input_depth, std::ptrdiff_t height, std::ptrdiff_t width,
                      std::ptrdiff_t blocksize, concurrency::ThreadPool* thread_pool) {
  // The work item count below is derived from the dimensions, not from the
  // element count, so an empty tensor would otherwise schedule work for data
  // that does not exist.
  if (batch == 0 || input_depth == 0 || height == 0 || width == 0) {
    return;
  }

  const std::ptrdiff_t bs = blocksize;
  const std::ptrdiff_t output_depth = input_depth / (bs * bs);
  const std::ptrdiff_t plane = height * width;
  const std::ptrdiff_t output_row = width * bs;
  // Input channel for output (c, block row i, block column j):
  //   DCR: (i * bs + j) * output_depth + c
  //   CRD: c * bs * bs + i * bs + j
  const std::ptrdiff_t c_stride = (is_dcr ? 1 : bs * bs) * plane;
  const std::ptrdiff_t i_stride = (is_dcr ? bs * output_depth : bs) * plane;
  const std::ptrdiff_t j_stride = (is_dcr ? output_depth : 1) * plane;

  const double bytes = static_cast<double>(bs * bs * width) * sizeof(T);
  const TensorOpCost cost{bytes, bytes, static_cast<double>(bs * bs * width)};
  concurrency::ThreadPool::TryParallelFor(
      thread_pool, batch * output_depth * height, cost,
      [&](std::ptrdiff_t first, std::ptrdiff_t last) {
        for (std::ptrdiff_t item = first; item < last; ++item) {
          const std::ptrdiff_t h = item % height;
          const std::ptrdiff_t nc = item / height;  // n * output_depth + c
          const std::ptrdiff_t n = nc / output_depth;
          const std::ptrdiff_t c = nc % output_depth;
          const T* src = input + n * input_depth * plane + c * c_stride + h * width;
          T* dst = output + (nc * height + h) * bs * output_row;
          for (std::ptrdiff_t i = 0; i < bs; ++i) {
            switch (bs) {
              case 2:
                InterleaveRow<T, 2>(src, j_stride, dst, width);
                break;
              case 4:
                InterleaveRow<T, 4>(src, j_stride, dst, width);
                break;
              default:
                InterleaveRow<T>(src, j_stride, dst, width, bs);
                break;
            }
            // Guarded because on the last work item a further advance would
            // form a pointer past the end of the input.
            if (i + 1 < bs) {
              src += i_stride;
            }
            dst += output_row;
          }
        }
      });
}

}  // namespace

Status SpaceToDepth::Compute(OpKernelContext* context) const {
  const auto* tensor_pointer = context->Input<Tensor>(0);
  if (tensor_pointer == nullptr) return Status(common::ONNXRUNTIME, common::FAIL, "input count mismatch");
  const Tensor& input = *tensor_pointer;

  int64_t batch = -1;

  int64_t input_depth = -1;
  int64_t input_height = -1;
  int64_t input_width = -1;

  int64_t output_depth = -1;
  int64_t output_height = -1;
  int64_t output_width = -1;

  ORT_RETURN_IF_ERROR(InputValidationsAndOutputDimsCalc(input,
                                                        batch,
                                                        input_depth, input_height, input_width,
                                                        output_depth, output_height, output_width,
                                                        true));

  Tensor& output = *context->Output(0, {batch, output_depth, output_height, output_width});

  const auto permutation = is_dcr_ ? std::array<Eigen::DenseIndex, IntermediateTensorRank>{{0, 3, 5, 1, 2, 4}}
                                   : std::array<Eigen::DenseIndex, IntermediateTensorRank>{{0, 1, 3, 5, 2, 4}};
  const auto out_dim1 = onnxruntime::narrow<ptrdiff_t>(is_dcr_ ? blocksize_ : input_depth);
  const auto out_dim2 = onnxruntime::narrow<ptrdiff_t>(blocksize_);
  const auto out_dim3 = onnxruntime::narrow<ptrdiff_t>(is_dcr_ ? input_depth : blocksize_);

  if (input.IsDataType<float>()) {
    SpaceDepthOpCpuImpl<float>(input.Data<float>(), output.MutableData<float>(), permutation,
                               onnxruntime::narrow<ptrdiff_t>(batch),
                               onnxruntime::narrow<std::ptrdiff_t>(input_depth),
                               onnxruntime::narrow<std::ptrdiff_t>(input_height / blocksize_),
                               onnxruntime::narrow<std::ptrdiff_t>(blocksize_),
                               onnxruntime::narrow<std::ptrdiff_t>(input_width / blocksize_),
                               onnxruntime::narrow<std::ptrdiff_t>(blocksize_),
                               out_dim1, out_dim2, out_dim3,
                               onnxruntime::narrow<std::ptrdiff_t>(input_height / blocksize_),
                               onnxruntime::narrow<std::ptrdiff_t>(input_width / blocksize_));
  } else if (input.IsDataType<double>()) {
    SpaceDepthOpCpuImpl<double>(input.Data<double>(), output.MutableData<double>(), permutation,
                                onnxruntime::narrow<ptrdiff_t>(batch),
                                onnxruntime::narrow<std::ptrdiff_t>(input_depth),
                                onnxruntime::narrow<std::ptrdiff_t>(input_height / blocksize_),
                                onnxruntime::narrow<std::ptrdiff_t>(blocksize_),
                                onnxruntime::narrow<std::ptrdiff_t>(input_width / blocksize_),
                                onnxruntime::narrow<std::ptrdiff_t>(blocksize_),
                                out_dim1, out_dim2, out_dim3,
                                onnxruntime::narrow<std::ptrdiff_t>(input_height / blocksize_),
                                onnxruntime::narrow<std::ptrdiff_t>(input_width / blocksize_));
  } else if (input.IsDataType<uint8_t>() || input.IsDataType<int8_t>()) {
    // uint8_t and int8_t share a single implementation: the op only moves 8-bit
    // elements around, so the signedness of the data does not matter.
    SpaceDepthOpCpuImpl<uint8_t>(static_cast<const uint8_t*>(input.DataRaw()),
                                 static_cast<uint8_t*>(output.MutableDataRaw()), permutation,
                                 onnxruntime::narrow<ptrdiff_t>(batch),
                                 onnxruntime::narrow<std::ptrdiff_t>(input_depth),
                                 onnxruntime::narrow<std::ptrdiff_t>(input_height / blocksize_),
                                 onnxruntime::narrow<std::ptrdiff_t>(blocksize_),
                                 onnxruntime::narrow<std::ptrdiff_t>(input_width / blocksize_),
                                 onnxruntime::narrow<std::ptrdiff_t>(blocksize_),
                                 out_dim1, out_dim2, out_dim3,
                                 onnxruntime::narrow<std::ptrdiff_t>(input_height / blocksize_),
                                 onnxruntime::narrow<std::ptrdiff_t>(input_width / blocksize_));
  } else {
    // user will not see this as the kernel doesn't claim support for types other than float, double, uint8_t and int8_t
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Unsupported input type in SpaceToDepth op: ", input.DataType());
  }

  return Status::OK();
}

Status DepthToSpace::Compute(OpKernelContext* context) const {
  const auto* tensor_pointer = context->Input<Tensor>(0);
  if (tensor_pointer == nullptr) return Status(common::ONNXRUNTIME, common::FAIL, "input count mismatch");
  const Tensor& input = *tensor_pointer;

  int64_t batch = -1;

  int64_t input_depth = -1;
  int64_t input_height = -1;
  int64_t input_width = -1;

  int64_t output_depth = -1;
  int64_t output_height = -1;
  int64_t output_width = -1;

  ORT_RETURN_IF_ERROR(InputValidationsAndOutputDimsCalc(input,
                                                        batch,
                                                        input_depth, input_height, input_width,
                                                        output_depth, output_height, output_width,
                                                        false));

  Tensor& output = *context->Output(0, {batch, output_depth, output_height, output_width});

  const auto n = onnxruntime::narrow<std::ptrdiff_t>(batch);
  const auto c = onnxruntime::narrow<std::ptrdiff_t>(input_depth);
  const auto h = onnxruntime::narrow<std::ptrdiff_t>(input_height);
  const auto w = onnxruntime::narrow<std::ptrdiff_t>(input_width);
  const auto bs = onnxruntime::narrow<std::ptrdiff_t>(blocksize_);
  concurrency::ThreadPool* thread_pool = context->GetOperatorThreadPool();

  if (input.IsDataType<float>()) {
    DepthToSpaceImpl<float>(input.Data<float>(), output.MutableData<float>(), is_dcr_, n, c, h, w, bs,
                            thread_pool);
  } else if (input.IsDataType<double>()) {
    DepthToSpaceImpl<double>(input.Data<double>(), output.MutableData<double>(), is_dcr_, n, c, h, w, bs,
                             thread_pool);
  } else if (input.IsDataType<uint8_t>() || input.IsDataType<int8_t>()) {
    // uint8_t and int8_t share a single implementation: the op only moves 8-bit
    // elements around, so the signedness of the data does not matter.
    DepthToSpaceImpl<uint8_t>(static_cast<const uint8_t*>(input.DataRaw()),
                              static_cast<uint8_t*>(output.MutableDataRaw()), is_dcr_, n, c, h, w, bs,
                              thread_pool);
  } else {
    // user will not see this as the kernel doesn't claim support for types other than float, double, uint8_t and int8_t
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Unsupported input type in DepthToSpace op: ", input.DataType());
  }

  return Status::OK();
}

}  // namespace onnxruntime
