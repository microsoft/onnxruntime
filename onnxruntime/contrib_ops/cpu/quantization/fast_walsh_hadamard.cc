// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "core/common/common.h"
#include "core/common/float16.h"
#include "core/common/safeint.h"
#include "core/framework/op_kernel.h"
#include "core/framework/tensor_shape.h"
#include "core/platform/threadpool.h"

namespace onnxruntime {
namespace contrib {

template <typename T>
class FastWalshHadamard final : public OpKernel {
 public:
  explicit FastWalshHadamard(const OpKernelInfo& info) : OpKernel(info) {
    ORT_ENFORCE(info.GetAttr<int64_t>("block_size", &block_size_).IsOK(),
                "FastWalshHadamard requires block_size attribute");
    ORT_ENFORCE(block_size_ >= 1 && block_size_ <= 4096 && (block_size_ & (block_size_ - 1)) == 0,
                "FastWalshHadamard block_size must be a power of two in [1, 4096], got ", block_size_);
    inv_sqrt_ = static_cast<float>(std::pow(static_cast<double>(block_size_), -0.5));
  }

  Status Compute(OpKernelContext* context) const override {
    const Tensor* x = context->Input<Tensor>(0);
    const Tensor* pre_scale = context->InputCount() > 1 ? context->Input<Tensor>(1) : nullptr;
    const Tensor* post_scale = context->InputCount() > 2 ? context->Input<Tensor>(2) : nullptr;

    ORT_RETURN_IF_NOT(x != nullptr, "FastWalshHadamard requires input X");
    const auto& shape = x->Shape();
    ORT_RETURN_IF_NOT(shape.NumDimensions() >= 1, "FastWalshHadamard input X must have rank >= 1");

    const size_t last_axis = shape.NumDimensions() - 1;
    const int64_t k = shape[last_axis];
    const int64_t rows = shape.SizeToDimension(last_axis);
    ORT_RETURN_IF_NOT(k > 0 && (k % block_size_) == 0,
                      "FastWalshHadamard last dimension K=", k,
                      " must be positive and divisible by block_size=", block_size_);

    auto check_scale = [&](const Tensor* s, const char* name) -> Status {
      if (s == nullptr) return Status::OK();
      ORT_RETURN_IF_NOT(s->Shape().NumDimensions() == 1 && s->Shape()[0] == k,
                        "FastWalshHadamard ", name, " must have shape [K]");
      return Status::OK();
    };
    ORT_RETURN_IF_ERROR(check_scale(pre_scale, "pre_scale"));
    ORT_RETURN_IF_ERROR(check_scale(post_scale, "post_scale"));

    Tensor* y = context->Output(0, shape);
    if (rows == 0) return Status::OK();

    const T* x_ptr = x->Data<T>();
    T* y_ptr = y->MutableData<T>();
    const float* pre_ptr = pre_scale ? pre_scale->Data<float>() : nullptr;
    const float* post_ptr = post_scale ? post_scale->Data<float>() : nullptr;

    const int64_t blocks_per_row = k / block_size_;
    const std::ptrdiff_t total_blocks = SafeInt<std::ptrdiff_t>(rows) * SafeInt<std::ptrdiff_t>(blocks_per_row);
    const int bsz = static_cast<int>(block_size_);
    const float inv_sqrt = inv_sqrt_;
    auto* tp = context->GetOperatorThreadPool();

    concurrency::ThreadPool::TryBatchParallelFor(
        tp, total_blocks,
        [&](std::ptrdiff_t b_idx) {
          const int64_t row = static_cast<int64_t>(b_idx) / blocks_per_row;
          const int64_t col_base = (static_cast<int64_t>(b_idx) % blocks_per_row) * block_size_;
          const T* xr = x_ptr + static_cast<size_t>(row * k + col_base);
          T* yr = y_ptr + static_cast<size_t>(row * k + col_base);

          std::array<float, 4096> buf;
          for (int i = 0; i < bsz; ++i) {
            float val;
            if constexpr (std::is_same_v<T, float>) {
              val = xr[i];
            } else {
              val = xr[i].ToFloat();
            }
            if (pre_ptr != nullptr) {
              val *= pre_ptr[col_base + i];
            }
            buf[i] = val;
          }

          for (int h = 1; h < bsz; h <<= 1) {
            for (int i = 0; i < bsz; i += (h << 1)) {
              for (int j = i; j < i + h; ++j) {
                const float a = buf[j];
                const float b = buf[j + h];
                buf[j] = a + b;
                buf[j + h] = a - b;
              }
            }
          }

          for (int i = 0; i < bsz; ++i) {
            float val = buf[i] * inv_sqrt;
            if (post_ptr != nullptr) {
              val *= post_ptr[col_base + i];
            }
            if constexpr (std::is_same_v<T, float>) {
              yr[i] = val;
            } else {
              yr[i] = T(val);
            }
          }
        },
        0);

    return Status::OK();
  }

 private:
  int64_t block_size_{0};
  float inv_sqrt_{1.0f};
};

#define REGISTER_FAST_WALSH_HADAMARD_CPU(T)                                \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                           \
      FastWalshHadamard,                                                   \
      kMSDomain, 1,                                                        \
      T,                                                                   \
      kCpuExecutionProvider,                                               \
      (*KernelDefBuilder::Create())                                        \
          .MayInplace(0, 0)                                                \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())           \
          .TypeConstraint("Tscale", DataTypeImpl::GetTensorType<float>()), \
      FastWalshHadamard<T>);

REGISTER_FAST_WALSH_HADAMARD_CPU(float)
REGISTER_FAST_WALSH_HADAMARD_CPU(MLFloat16)
REGISTER_FAST_WALSH_HADAMARD_CPU(BFloat16)

#undef REGISTER_FAST_WALSH_HADAMARD_CPU

}  // namespace contrib
}  // namespace onnxruntime
