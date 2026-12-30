/**
 * Copyright (c) 2016-present, Facebook, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
/* Modifications Copyright (c) Microsoft. */

#include "roialign.h"

#include <atomic>
#include <cmath>
#include <limits>
#include <core/common/safeint.h>
#include "core/util/math_cpuonly.h"
#include "core/common/common.h"
#include "core/framework/tensor.h"
#include "core/platform/threadpool.h"

using namespace onnxruntime::concurrency;

namespace onnxruntime {
#define ADD_VERSIONED_TYPED_ROIALIGN_OP(start_ver, end_ver, data_type)    \
  ONNX_CPU_OPERATOR_VERSIONED_TYPED_KERNEL(                               \
      RoiAlign,                                                           \
      start_ver,                                                          \
      end_ver,                                                            \
      data_type,                                                          \
      KernelDefBuilder()                                                  \
          .TypeConstraint("T1", DataTypeImpl::GetTensorType<data_type>()) \
          .TypeConstraint("T2", DataTypeImpl::GetTensorType<int64_t>()),  \
      RoiAlign<data_type>);

ADD_VERSIONED_TYPED_ROIALIGN_OP(10, 15, float);
ADD_VERSIONED_TYPED_ROIALIGN_OP(10, 15, double);
ADD_VERSIONED_TYPED_ROIALIGN_OP(16, 21, float);
ADD_VERSIONED_TYPED_ROIALIGN_OP(16, 21, double);

#define ADD_TYPED_ROIALIGN_OP(since_ver, data_type)                                                  \
  ONNX_CPU_OPERATOR_TYPED_KERNEL(RoiAlign, since_ver, data_type,                                     \
                                 KernelDefBuilder()                                                  \
                                     .TypeConstraint("T1", DataTypeImpl::GetTensorType<data_type>()) \
                                     .TypeConstraint("T2", DataTypeImpl::GetTensorType<int64_t>()),  \
                                 RoiAlign<data_type>);

ADD_TYPED_ROIALIGN_OP(22, float);
ADD_TYPED_ROIALIGN_OP(22, double);

namespace {
template <typename T>
struct PreCalc {
  int64_t pos1;
  int64_t pos2;
  int64_t pos3;
  int64_t pos4;
  T w1;
  T w2;
  T w3;
  T w4;
};
// TODO: fix the warnings
#if defined(_MSC_VER) && !defined(__clang__)
// Chance of arithmetic overflow could be reduced
#pragma warning(disable : 26451)
#endif
template <typename T>
static void PreCalcForBilinearInterpolate(const int64_t height, const int64_t width, const int64_t pooled_height,
                                          const int64_t pooled_width, const int64_t iy_upper, const int64_t ix_upper,
                                          T roi_start_h, T roi_start_w, T bin_size_h, T bin_size_w, int64_t roi_bin_grid_h,
                                          int64_t roi_bin_grid_w, std::vector<PreCalc<T>>& pre_calc) {
  int64_t pre_calc_index = 0;
  for (int64_t ph = 0; ph < pooled_height; ph++) {
    for (int64_t pw = 0; pw < pooled_width; pw++) {
      for (int64_t iy = 0; iy < iy_upper; iy++) {
        const T yy = roi_start_h + ph * bin_size_h +
                     static_cast<T>(iy + .5f) * bin_size_h / static_cast<T>(roi_bin_grid_h);  // e.g., 0.5, 1.5
        for (int64_t ix = 0; ix < ix_upper; ix++) {
          const T xx =
              roi_start_w + pw * bin_size_w + static_cast<T>(ix + .5f) * bin_size_w / static_cast<T>(roi_bin_grid_w);

          T x = xx;
          T y = yy;
          // deal with: inverse elements are out of feature map boundary
          if (y < -1.0 || y > height || x < -1.0 || x > width) {
            auto& pc = pre_calc[onnxruntime::narrow<size_t>(pre_calc_index)];
            pc.pos1 = 0;
            pc.pos2 = 0;
            pc.pos3 = 0;
            pc.pos4 = 0;
            pc.w1 = 0;
            pc.w2 = 0;
            pc.w3 = 0;
            pc.w4 = 0;
            pre_calc_index += 1;
            continue;
          }

          if (y <= 0) {
            y = 0;
          }
          if (x <= 0) {
            x = 0;
          }

          auto y_low = static_cast<int64_t>(y);
          auto x_low = static_cast<int64_t>(x);
          int64_t y_high;
          int64_t x_high;

          if (y_low >= height - 1) {
            y_high = y_low = height - 1;
            y = (T)y_low;
          } else {
            y_high = y_low + 1;
          }

          if (x_low >= width - 1) {
            x_high = x_low = width - 1;
            x = (T)x_low;
          } else {
            x_high = x_low + 1;
          }

          T ly = y - y_low;
          T lx = x - x_low;
          T hy = static_cast<T>(1.) - ly;
          T hx = static_cast<T>(1.) - lx;
          T w1 = hy * hx;
          T w2 = hy * lx;
          T w3 = ly * hx;
          T w4 = ly * lx;

          // save weights and indices
          PreCalc<T> pc;
          pc.pos1 = y_low * width + x_low;
          pc.pos2 = y_low * width + x_high;
          pc.pos3 = y_high * width + x_low;
          pc.pos4 = y_high * width + x_high;
          pc.w1 = w1;
          pc.w2 = w2;
          pc.w3 = w3;
          pc.w4 = w4;
          pre_calc[onnxruntime::narrow<size_t>(pre_calc_index)] = pc;

          pre_calc_index += 1;
        }
      }
    }
  }
}

template <typename T>
bool TryGetBinGridSize(int64_t sampling_ratio, T roi_extent, int64_t pooled_extent, int64_t& grid_size) {
  // Finite ROI coordinates can still give an infinite extent, which makes the sample positions NaN.
  if (!std::isfinite(roi_extent)) {
    return false;
  }

  if (sampling_ratio > 0) {
    grid_size = sampling_ratio;
    return true;
  }

  const T adaptive_size = std::ceil(roi_extent / pooled_extent);
  if (!(adaptive_size >= static_cast<T>(std::numeric_limits<int64_t>::min()) &&
        adaptive_size < static_cast<T>(std::numeric_limits<int64_t>::max()))) {
    return false;
  }

  grid_size = static_cast<int64_t>(adaptive_size);
  return true;
}

// Number of PreCalc entries written by PreCalcForBilinearInterpolate. Negative grid sizes produce no samples.
// The count must also fit the vector that holds them; allocation failure is handled where the vector is sized.
template <typename T>
bool TryGetPreCalcSize(int64_t roi_bin_grid_h, int64_t roi_bin_grid_w, int64_t pooled_height, int64_t pooled_width,
                       size_t& pre_calc_size) {
  int64_t size = 0;
  return SafeMultiply(std::max<int64_t>(roi_bin_grid_h, 0), std::max<int64_t>(roi_bin_grid_w, 0), size) &&
         SafeMultiply(size, pooled_height, size) &&
         SafeMultiply(size, pooled_width, size) &&
         SafeCast(size, pre_calc_size) &&
         pre_calc_size <= std::vector<PreCalc<T>>().max_size();
}

template <typename T>
Status RoiAlignForward(const TensorShape& output_shape, const T* bottom_data, float spatial_scale, int64_t height,
                       int64_t width, int64_t sampling_ratio, const T* bottom_rois, int64_t num_roi_cols, T* top_data,
                       RoiAlignMode mode, bool half_pixel, const int64_t* batch_indices_ptr, ThreadPool* ttp) {
  int64_t n_rois = output_shape[0];
  int64_t channels = output_shape[1];
  int64_t pooled_height = output_shape[2];
  int64_t pooled_width = output_shape[3];

  // 100 is a random chosed value, need be tuned
  double cost = static_cast<double>(channels * pooled_width * pooled_height * 100);

  // Exceptions cannot propagate out of the thread pool, so record failures and report them after the loop.
  std::atomic<bool> grid_too_large{false};

  ThreadPool::TryParallelFor(ttp, static_cast<ptrdiff_t>(n_rois), cost, [&](ptrdiff_t n, ptrdiff_t end) {
    for (; n != end; ++n) {
      int64_t index_n = n * channels * pooled_width * pooled_height;

      const T* offset_bottom_rois = bottom_rois + n * num_roi_cols;
      const auto roi_batch_ind = batch_indices_ptr[n];

      // Do not using rounding; this implementation detail is critical
      T offset = half_pixel ? (T)0.5 : (T)0.0;
      T roi_start_w = offset_bottom_rois[0] * spatial_scale - offset;
      T roi_start_h = offset_bottom_rois[1] * spatial_scale - offset;
      T roi_end_w = offset_bottom_rois[2] * spatial_scale - offset;
      T roi_end_h = offset_bottom_rois[3] * spatial_scale - offset;

      T roi_width = roi_end_w - roi_start_w;
      T roi_height = roi_end_h - roi_start_h;
      if (!half_pixel) {
        // Force malformed ROIs to be 1x1
        roi_width = std::max(roi_width, (T)1.);
        roi_height = std::max(roi_height, (T)1.);
      }

      T bin_size_h = static_cast<T>(roi_height) / static_cast<T>(pooled_height);
      T bin_size_w = static_cast<T>(roi_width) / static_cast<T>(pooled_width);

      // We use roi_bin_grid to sample the grid and mimic integral
      int64_t roi_bin_grid_h = 0;  // e.g., = 2
      int64_t roi_bin_grid_w = 0;
      int64_t bin_grid_size = 0;
      size_t pre_calc_size = 0;
      if (!TryGetBinGridSize(sampling_ratio, roi_height, pooled_height, roi_bin_grid_h) ||
          !TryGetBinGridSize(sampling_ratio, roi_width, pooled_width, roi_bin_grid_w) ||
          !SafeMultiply(roi_bin_grid_h, roi_bin_grid_w, bin_grid_size) ||
          !TryGetPreCalcSize<T>(roi_bin_grid_h, roi_bin_grid_w, pooled_height, pooled_width, pre_calc_size)) {
        grid_too_large.store(true, std::memory_order_relaxed);
        continue;
      }

      // We do average (integral) pooling inside a bin
      const int64_t count = std::max(bin_grid_size, static_cast<int64_t>(1));  // e.g. = 4

      // we want to precalculate indices and weights shared by all channels,
      // this is the key point of optimization
      std::vector<PreCalc<T>> pre_calc;
      ORT_TRY {
        pre_calc.resize(pre_calc_size);
      }
      ORT_CATCH(const std::exception&) {
        grid_too_large.store(true, std::memory_order_relaxed);
        continue;
      }
      PreCalcForBilinearInterpolate(height, width, pooled_height, pooled_width, roi_bin_grid_h, roi_bin_grid_w,
                                    roi_start_h, roi_start_w, bin_size_h, bin_size_w, roi_bin_grid_h,
                                    roi_bin_grid_w, pre_calc);

      for (int64_t c = 0; c < channels; c++) {
        int64_t index_n_c = index_n + c * pooled_width * pooled_height;
        const T* offset_bottom_data =
            bottom_data + static_cast<int64_t>((roi_batch_ind * channels + c) * height * width);
        int64_t pre_calc_index = 0;

        for (int64_t ph = 0; ph < pooled_height; ph++) {
          for (int64_t pw = 0; pw < pooled_width; pw++) {
            int64_t index = index_n_c + ph * pooled_width + pw;

            T output_val = 0.;
            if (mode == RoiAlignMode::avg) {  // avg pooling
              for (int64_t iy = 0; iy < roi_bin_grid_h; iy++) {
                for (int64_t ix = 0; ix < roi_bin_grid_w; ix++) {
                  const auto& pc = pre_calc[onnxruntime::narrow<size_t>(pre_calc_index)];
                  output_val += pc.w1 * offset_bottom_data[pc.pos1] + pc.w2 * offset_bottom_data[pc.pos2] +
                                pc.w3 * offset_bottom_data[pc.pos3] + pc.w4 * offset_bottom_data[pc.pos4];

                  pre_calc_index += 1;
                }
              }
              output_val /= count;
            } else {  // max pooling
              bool max_flag = false;
              for (int64_t iy = 0; iy < roi_bin_grid_h; iy++) {
                for (int64_t ix = 0; ix < roi_bin_grid_w; ix++) {
                  const auto& pc = pre_calc[onnxruntime::narrow<size_t>(pre_calc_index)];
                  T val = std::max(
                      std::max(std::max(pc.w1 * offset_bottom_data[pc.pos1], pc.w2 * offset_bottom_data[pc.pos2]),
                               pc.w3 * offset_bottom_data[pc.pos3]),
                      pc.w4 * offset_bottom_data[pc.pos4]);
                  if (!max_flag) {
                    output_val = val;
                    max_flag = true;
                  } else {
                    output_val = std::max(output_val, val);
                  }

                  pre_calc_index += 1;
                }
              }
            }

            top_data[index] = output_val;
          }  // for pw
        }  // for ph
      }  // for c
    }  // for n
  });

  ORT_RETURN_IF(grid_too_large.load(), "RoiAlign sampling grid size is too large. sampling_ratio: ", sampling_ratio,
                ", output_height: ", pooled_height, ", output_width: ", pooled_width);
  return Status::OK();
}
}  // namespace

template <typename T>
Status RoiAlign<T>::Compute(OpKernelContext* context) const {
  const auto* X_ptr = context->Input<Tensor>(0);
  const auto* rois_ptr = context->Input<Tensor>(1);
  const auto* batch_indices_ptr = context->Input<Tensor>(2);

  ORT_RETURN_IF_ERROR(CheckROIAlignValidInput(X_ptr, rois_ptr, batch_indices_ptr));

  const auto& x_dims = X_ptr->Shape();
  const auto& rois_dims = rois_ptr->Shape();
  const auto& batch_indices_dims = batch_indices_ptr->Shape();

  auto num_channels = x_dims[1];
  auto num_rois = batch_indices_dims[0];
  auto num_roi_cols = rois_dims[1];

  const T* rois_data = rois_ptr->Data<T>();
  const int64_t rois_size = rois_ptr->Shape().Size();
  for (int64_t i = 0; i < rois_size; ++i) {
    if (!std::isfinite(rois_data[i])) {
      return ORT_MAKE_STATUS(ONNXRUNTIME, INVALID_ARGUMENT, "All 'rois' values must be finite.");
    }
  }

  auto& Y = *context->Output(0, {num_rois, num_channels, this->output_height_, this->output_width_});
  if (Y.Shape().Size() == 0) {
    return Status::OK();
  }

  ORT_RETURN_IF_ERROR(CheckSpatialDimensions(x_dims[2], x_dims[3]));

  ORT_RETURN_IF_ERROR(RoiAlignForward<T>(Y.Shape(), X_ptr->Data<T>(), this->spatial_scale_,
                                         x_dims[2],  // height
                                         x_dims[3],  // width
                                         this->sampling_ratio_, rois_data, num_roi_cols, Y.template MutableData<T>(),
                                         this->mode_, this->half_pixel_, batch_indices_ptr->Data<int64_t>(),
                                         context->GetOperatorThreadPool()));

  return Status::OK();
}

}  // namespace onnxruntime
