// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/cpu/nn/group_norm.h"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

#include "core/common/float16.h"
#include "core/common/safeint.h"
#include "core/framework/tensor.h"
#include "core/mlas/inc/mlas.h"
#include "core/platform/threadpool.h"
#include "core/providers/cpu/nn/group_norm_helper.h"
#include "core/util/force_inline.h"
#include "core/util/narrow_float_utils.h"

namespace onnxruntime {

// Native kernel for ONNX GroupNormalization-21. Differences from running the expanded ONNX function body, all of
// which make the result more accurate:
//  1. Statistics are numerically stable: blocked Welford (chunks reduced in two passes and merged), accumulated in
//     double. The function body uses E[x^2] - E[x]^2, which cancels badly when |mean| >> stddev.
//  2. y = (x - mean) * inv_std * scale + bias is evaluated in the compute type and rounded once to T, as in
//     LayerNormalization. The function body rounds after each of Cast, Mul and Add.
//  3. stash_type is treated as a minimum precision. The compute type is float, except double when T is double or
//     stash_type is 11 (DOUBLE). stash_type 10 (FLOAT16) and 16 (BFLOAT16) are computed in float.
#define REGISTER_ONNX_KERNEL_TYPED(T)                                           \
  ONNX_CPU_OPERATOR_TYPED_KERNEL(                                               \
      GroupNormalization,                                                       \
      21,                                                                       \
      T,                                                                        \
      KernelDefBuilder().TypeConstraint("T", DataTypeImpl::GetTensorType<T>()), \
      GroupNorm<T>);

REGISTER_ONNX_KERNEL_TYPED(float)
REGISTER_ONNX_KERNEL_TYPED(double)
REGISTER_ONNX_KERNEL_TYPED(MLFloat16)
REGISTER_ONNX_KERNEL_TYPED(BFloat16)

namespace {

// Converts a stored element to the arithmetic type U (float or double).
template <typename U, typename T>
ORT_FORCEINLINE U LoadAs(const T& v) {
  if constexpr (is_narrow_float_v<T>) {
    return static_cast<U>(v.ToFloat());
  } else {
    return static_cast<U>(v);
  }
}

// Converts an arithmetic value to the stored type T (round to nearest even for the 16-bit types).
template <typename T, typename U>
ORT_FORCEINLINE T StoreAs(const U& v) {
  if constexpr (is_narrow_float_v<T>) {
    return T(static_cast<float>(v));
  } else {
    return static_cast<T>(v);
  }
}

// Mean and sum of squared deviations (M2) of a set of elements, mergeable with Chan et al.'s formula.
struct RunningStats {
  double count = 0.0;
  double mean = 0.0;
  double m2 = 0.0;
};

// Elements per chunk: a chunk is reduced with two passes while it is hot in L1, then merged into the running
// statistics. This is Welford's algorithm in blocked form: stable, and a single pass over the group in memory.
constexpr int64_t kStatsChunkSize = 256;

// Statistics of n elements converted to C, accumulated in double.
template <typename C, typename T>
RunningStats ComputeStats(const T* data, int64_t n) {
  RunningStats stats;
  for (int64_t start = 0; start < n; start += kStatsChunkSize) {
    const int64_t len = std::min(kStatsChunkSize, n - start);
    const T* p = data + start;

    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int64_t i = 0;
    for (; i + 4 <= len; i += 4) {
      s0 += static_cast<double>(LoadAs<C>(p[i]));
      s1 += static_cast<double>(LoadAs<C>(p[i + 1]));
      s2 += static_cast<double>(LoadAs<C>(p[i + 2]));
      s3 += static_cast<double>(LoadAs<C>(p[i + 3]));
    }
    for (; i < len; ++i) {
      s0 += static_cast<double>(LoadAs<C>(p[i]));
    }
    const double chunk_count = static_cast<double>(len);
    const double chunk_mean = ((s0 + s1) + (s2 + s3)) / chunk_count;

    double q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0;
    i = 0;
    for (; i + 4 <= len; i += 4) {
      const double d0 = static_cast<double>(LoadAs<C>(p[i])) - chunk_mean;
      const double d1 = static_cast<double>(LoadAs<C>(p[i + 1])) - chunk_mean;
      const double d2 = static_cast<double>(LoadAs<C>(p[i + 2])) - chunk_mean;
      const double d3 = static_cast<double>(LoadAs<C>(p[i + 3])) - chunk_mean;
      q0 += d0 * d0;
      q1 += d1 * d1;
      q2 += d2 * d2;
      q3 += d3 * d3;
    }
    for (; i < len; ++i) {
      const double d = static_cast<double>(LoadAs<C>(p[i])) - chunk_mean;
      q0 += d * d;
    }
    const double chunk_m2 = (q0 + q1) + (q2 + q3);

    const double total = stats.count + chunk_count;
    const double delta = chunk_mean - stats.mean;
    stats.m2 += chunk_m2 + delta * delta * (stats.count * chunk_count / total);
    stats.mean += delta * (chunk_count / total);
    stats.count = total;
  }
  return stats;
}

// Normalizes one (n, group) slice of group_size = channels_per_group * spatial_size contiguous elements.
//   T: element type of X, Y, scale and bias.
//   C: compute type: float, or double (T is double, or stash_type is DOUBLE).
// y = (x - mean) * inv_std * scale + bias is evaluated in C and rounded once to T.
template <typename T, typename C>
void NormalizeGroup(const T* x, T* y, const T* scale, const T* bias,
                    int64_t channels_per_group, int64_t spatial_size, C epsilon) {
  const int64_t group_size = channels_per_group * spatial_size;

  const RunningStats stats = ComputeStats<C>(x, group_size);
  const C mean = static_cast<C>(stats.mean);
  const C inv_std = C(1) / std::sqrt(static_cast<C>(stats.m2 / stats.count) + epsilon);

  for (int64_t c = 0; c < channels_per_group; ++c) {
    const C s = LoadAs<C>(scale[c]);
    const C b = LoadAs<C>(bias[c]);
    const T* x_c = x + c * spatial_size;
    T* y_c = y + c * spatial_size;
    for (int64_t i = 0; i < spatial_size; ++i) {
      y_c[i] = StoreAs<T>((LoadAs<C>(x_c[i]) - mean) * inv_std * s + b);
    }
  }
}

template <typename T, typename C>
void RunGroupNorm(concurrency::ThreadPool* thread_pool, const T* x, const T* scale, const T* bias, T* y,
                  const GroupNormParams& p, float epsilon) {
  const ptrdiff_t num_tasks = SafeInt<ptrdiff_t>(p.batch_size) * p.num_groups;
  const double group_bytes = static_cast<double>(p.group_size) * static_cast<double>(sizeof(T));
  // Per (n, group): read X twice, write Y once; a few flops per element.
  const TensorOpCost cost{2.0 * group_bytes, group_bytes, 12.0 * static_cast<double>(p.group_size)};
  const C eps = static_cast<C>(epsilon);
  std::vector<float> scale_float, bias_float;
  if constexpr (is_narrow_float_v<T>) {
    const size_t channels = SafeInt<size_t>(p.num_channels);
    scale_float.resize(channels);
    bias_float.resize(channels);
    for (size_t c = 0; c < channels; ++c) {
      scale_float[c] = scale[c].ToFloat();
      bias_float[c] = bias[c].ToFloat();
    }
  }

  concurrency::ThreadPool::TryParallelFor(
      thread_pool, num_tasks, cost,
      [&](ptrdiff_t first, ptrdiff_t last) {
        for (ptrdiff_t task = first; task < last; ++task) {
          const int64_t n = task / p.num_groups;
          const int64_t g = task % p.num_groups;
          const int64_t first_channel = g * p.channels_per_group;
          const int64_t offset = (n * p.num_channels + first_channel) * p.spatial_size;
          if constexpr (is_narrow_float_v<T>) {
            // Convert the group to float once (vectorized for fp16), so both stats passes and y read float.
            const size_t count = SafeInt<size_t>(p.group_size);
            std::vector<float> scratch(count);
            if constexpr (std::is_same_v<T, MLFloat16>) {
              MlasConvertHalfToFloatBuffer(x + offset, scratch.data(), count);
            } else {
              for (size_t i = 0; i < count; ++i) {
                scratch[i] = x[offset + i].ToFloat();
              }
            }

            const RunningStats stats = ComputeStats<C>(scratch.data(), p.group_size);
            const C mean = static_cast<C>(stats.mean);
            const C inv_std = C(1) / std::sqrt(static_cast<C>(stats.m2 / stats.count) + eps);
            for (int64_t c = 0; c < p.channels_per_group; ++c) {
              const C s = static_cast<C>(scale_float[static_cast<size_t>(first_channel + c)]);
              const C b = static_cast<C>(bias_float[static_cast<size_t>(first_channel + c)]);
              float* data = scratch.data() + c * p.spatial_size;
              for (int64_t i = 0; i < p.spatial_size; ++i) {
                data[i] = static_cast<float>((static_cast<C>(data[i]) - mean) * inv_std * s + b);
              }
            }

            if constexpr (std::is_same_v<T, MLFloat16>) {
              MlasConvertFloatToHalfBuffer(scratch.data(), y + offset, count);
            } else {
              for (size_t i = 0; i < count; ++i) {
                y[offset + i] = T(scratch[i]);
              }
            }
          } else {
            NormalizeGroup<T, C>(x + offset, y + offset, scale + first_channel, bias + first_channel,
                                 p.channels_per_group, p.spatial_size, eps);
          }
        }
      });
}

}  // namespace

template <typename T>
GroupNorm<T>::GroupNorm(const OpKernelInfo& info) : OpKernel(info) {
  epsilon_ = info.GetAttrOrDefault<float>("epsilon", 1e-5f);
  ORT_ENFORCE(info.GetAttr<int64_t>("num_groups", &num_groups_).IsOK(), "Attribute num_groups is required.");
  ORT_ENFORCE(num_groups_ > 0, "Attribute num_groups must be > 0. num_groups=", num_groups_);
  stash_type_ = info.GetAttrOrDefault<int64_t>("stash_type", 1);
  ORT_THROW_IF_ERROR(GroupNormHelper::CheckStashType(stash_type_));
}

template <typename T>
Status GroupNorm<T>::Compute(OpKernelContext* context) const {
  const Tensor* X = context->Input<Tensor>(0);
  const Tensor* scale = context->Input<Tensor>(1);
  const Tensor* bias = context->Input<Tensor>(2);

  GroupNormParams params;
  ORT_RETURN_IF_ERROR(GroupNormHelper::CheckInputs(X->Shape(), scale->Shape(), bias->Shape(), num_groups_, params));

  Tensor* Y = context->Output(0, X->Shape());
  if (X->Shape().Size() == 0) {
    return Status::OK();
  }

  concurrency::ThreadPool* thread_pool = context->GetOperatorThreadPool();
  // stash_type is a minimum precision: double inputs are always computed in double.
  if constexpr (std::is_same_v<T, double>) {
    RunGroupNorm<T, double>(thread_pool, X->Data<T>(), scale->Data<T>(), bias->Data<T>(), Y->MutableData<T>(),
                            params, epsilon_);
  } else if (stash_type_ == 11) {
    RunGroupNorm<T, double>(thread_pool, X->Data<T>(), scale->Data<T>(), bias->Data<T>(), Y->MutableData<T>(),
                            params, epsilon_);
  } else {
    RunGroupNorm<T, float>(thread_pool, X->Data<T>(), scale->Data<T>(), bias->Data<T>(), Y->MutableData<T>(),
                           params, epsilon_);
  }
  return Status::OK();
}

}  // namespace onnxruntime
