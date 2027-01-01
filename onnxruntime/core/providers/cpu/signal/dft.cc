// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/cpu/signal/dft.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "core/common/narrow.h"
#include "core/common/safeint.h"
#include "core/framework/op_kernel.h"
#include "core/platform/threadpool.h"
#include "core/providers/common.h"
#include "core/providers/cpu/signal/fft.h"
#include "core/providers/cpu/signal/utils.h"

namespace onnxruntime {

ONNX_CPU_OPERATOR_VERSIONED_KERNEL(
    DFT,
    17, 19,
    KernelDefBuilder()
        .TypeConstraint("T1", BuildKernelDefConstraints<float, double>())
        .TypeConstraint("T2", BuildKernelDefConstraints<int32_t, int64_t>()),
    DFT);

ONNX_CPU_OPERATOR_KERNEL(DFT, 20,
                         KernelDefBuilder()
                             .TypeConstraint("T1", BuildKernelDefConstraints<float, double>())
                             .TypeConstraint("T2", BuildKernelDefConstraints<int32_t, int64_t>()),
                         DFT);

ONNX_CPU_OPERATOR_KERNEL(STFT, 17,
                         KernelDefBuilder()
                             .MayInplace(0, 0)
                             .TypeConstraint("T1", BuildKernelDefConstraints<float, double>())
                             .TypeConstraint("T2", BuildKernelDefConstraints<int32_t, int64_t>()),
                         STFT);

// Signals along one dimension of a tensor. The stride is in samples.
template <typename T>
struct DftSignals {
  T* data;
  size_t components;  // 1 (real) or 2 (complex)
  size_t stride;
  size_t length;
};

// Transforms `count` signals. get_offsets(i) returns the input and output offset of a signal.
template <typename T, typename GetOffsets>
static void TransformSignals(OpKernelContext* ctx, const DftSignals<const T>& input, const DftSignals<T>& output,
                             size_t dft_length, const T* window, bool is_onesided, bool inverse,
                             size_t count, const GetOffsets& get_offsets) {
  if (count == 0) {
    return;
  }

  const bool is_inverse_real = inverse && is_onesided;
  // The even and odd samples of a real signal are transformed as the real and imaginary part of one complex signal.
  const bool use_half_length = input.components == 1 && dft_length % 2 == 0;
  const size_t half_length = dft_length / 2;

  const signal::Fft<T> fft(use_half_length ? half_length : dft_length);

  // Short signals are transformed together.
  constexpr size_t kMaxLanes = 8;
  const size_t max_lanes = fft.BufferLength() <= 4096 ? std::min(count, kMaxLanes) : 1;

  std::vector<T> twiddle_re(use_half_length ? half_length + 1 : 0);
  std::vector<T> twiddle_im(twiddle_re.size());
  for (size_t k = 0; k < twiddle_re.size(); k++) {
    signal::Fft<T>::Twiddle(k, dft_length, twiddle_re[k], twiddle_im[k]);
  }

  const T scale = inverse ? T{1} / static_cast<T>(dft_length) : T{1};
  const size_t input_length = std::min(input.length, is_inverse_real ? half_length + 1 : dft_length);

  const auto transform = [&](size_t first, size_t lanes, T* buffer) {
    const size_t buffer_length = fft.BufferLength() * lanes;
    T* re = buffer;
    T* im = re + buffer_length;
    T* work_re = im + buffer_length;
    T* work_im = work_re + buffer_length;
    std::fill_n(buffer, 2 * buffer_length, T{0});

    std::array<const T*, kMaxLanes> x;
    std::array<T*, kMaxLanes> y;
    for (size_t lane = 0; lane < lanes; lane++) {
      const auto offsets = get_offsets(first + lane);
      x[lane] = input.data + offsets.first * input.components;
      y[lane] = output.data + offsets.second * output.components;
    }

    const size_t x_stride = input.stride * input.components;
    for (size_t n = 0; n < input_length; n++) {
      const T w = window != nullptr ? window[n] : T{1};
      T* row = use_half_length ? (n % 2 == 0 ? re : im) + n / 2 * lanes : re + n * lanes;
      for (size_t lane = 0; lane < lanes; lane++) {
        row[lane] = x[lane][n * x_stride] * w;
      }
      if (input.components == 2) {
        for (size_t lane = 0; lane < lanes; lane++) {
          im[n * lanes + lane] = x[lane][n * x_stride + 1] * w;
        }
      }
    }
    if (is_inverse_real) {
      // The other half of the spectrum is the complex conjugate.
      for (size_t n = 1; n < input_length && n < dft_length - n; n++) {
        for (size_t lane = 0; lane < lanes; lane++) {
          re[(dft_length - n) * lanes + lane] = re[n * lanes + lane];
          im[(dft_length - n) * lanes + lane] = -im[n * lanes + lane];
        }
      }
    }

    if (use_half_length || !inverse) {
      fft.Forward(re, im, work_re, work_im, lanes);
    } else {
      fft.Forward(im, re, work_im, work_re, lanes);
    }
    if (input.components == 1 && !use_half_length) {
      std::fill_n(im, lanes, T{0});  // The sum of real samples is real.
    }

    const size_t y_stride = output.stride * output.components;
    if (!use_half_length) {
      for (size_t k = 0; k < output.length; k++) {
        for (size_t lane = 0; lane < lanes; lane++) {
          y[lane][k * y_stride] = re[k * lanes + lane] * scale;
          if (output.components == 2) {
            y[lane][k * y_stride + 1] = im[k * lanes + lane] * scale;
          }
        }
      }
      return;
    }

    const T scale_im = inverse ? -scale : scale;
    for (size_t k = 0; k <= half_length; k++) {
      const size_t a = (k == half_length ? 0 : k) * lanes;
      const size_t b = (k == 0 ? 0 : half_length - k) * lanes;
      const T w_re = twiddle_re[k], w_im = twiddle_im[k];
      std::array<T, kMaxLanes> y_re, y_im;
      for (size_t lane = 0; lane < lanes; lane++) {
        const T a_re = re[a + lane] / 2, a_im = im[a + lane] / 2, b_re = re[b + lane] / 2, b_im = im[b + lane] / 2;
        const T even_re = a_re + b_re, even_im = a_im - b_im;
        const T odd_re = a_im + b_im, odd_im = b_re - a_re;
        y_re[lane] = (even_re + odd_re * w_re - odd_im * w_im) * scale;
        y_im[lane] = (even_im + odd_re * w_im + odd_im * w_re) * scale_im;
      }
      for (size_t lane = 0; lane < lanes; lane++) {
        y[lane][k * y_stride] = y_re[lane];
        y[lane][k * y_stride + 1] = y_im[lane];
      }
      if (!is_onesided && k > 0 && k < half_length) {
        for (size_t lane = 0; lane < lanes; lane++) {
          y[lane][(dft_length - k) * y_stride] = y_re[lane];
          y[lane][(dft_length - k) * y_stride + 1] = -y_im[lane];
        }
      }
    }
  };

  const size_t batch_count = (count + max_lanes - 1) / max_lanes;
  const size_t buffer_size = SafeInt<size_t>(fft.BufferLength()) * max_lanes * 4;
  const double samples = static_cast<double>(dft_length * max_lanes);
  const TensorOpCost cost{samples * sizeof(T) * input.components, samples * sizeof(T) * output.components,
                          samples * std::log2(static_cast<double>(dft_length) + 1)};
  concurrency::ThreadPool::TryParallelFor(
      ctx->GetOperatorThreadPool(), static_cast<ptrdiff_t>(batch_count), cost, [&](ptrdiff_t begin, ptrdiff_t end) {
        std::vector<T> buffer(buffer_size);
        const size_t last = std::min(static_cast<size_t>(end) * max_lanes, count);
        for (size_t first = static_cast<size_t>(begin) * max_lanes; first < last; first += max_lanes) {
          transform(first, std::min(last - first, max_lanes), buffer.data());
        }
      });
}

template <typename T>
static void discrete_fourier_transform(OpKernelContext* ctx, const Tensor& X, Tensor& Y, size_t axis,
                                       size_t dft_length, bool is_onesided, bool inverse) {
  const auto& X_shape = X.Shape();
  const auto& Y_shape = Y.Shape();
  const size_t X_components = narrow<size_t>(X_shape[X_shape.NumDimensions() - 1]);
  const size_t Y_components = narrow<size_t>(Y_shape[Y_shape.NumDimensions() - 1]);
  const size_t X_length = narrow<size_t>(X_shape[axis]);
  const size_t Y_length = narrow<size_t>(Y_shape[axis]);
  const size_t outer_count = narrow<size_t>(X_shape.SizeToDimension(axis));
  const size_t inner_count = narrow<size_t>(X_shape.SizeFromDimension(axis + 1)) / X_components;

  TransformSignals<T>(ctx, {X.Data<T>(), X_components, inner_count, X_length},
                      {Y.MutableData<T>(), Y_components, inner_count, Y_length},
                      dft_length, nullptr, is_onesided, inverse, outer_count * inner_count, [=](size_t i) {
                        const size_t outer = i / inner_count * inner_count, inner = i % inner_count;
                        return std::make_pair(outer * X_length + inner, outer * Y_length + inner);
                      });
}

static Status discrete_fourier_transform(OpKernelContext* ctx, int64_t axis, bool is_onesided, bool inverse) {
  // Get input shape
  const auto* X = ctx->Input<Tensor>(0);
  const auto* dft_length = ctx->Input<Tensor>(1);
  const auto& X_shape = X->Shape();
  const auto is_real_valued = X_shape[X_shape.NumDimensions() - 1] == 1;
  const auto is_complex_valued = X_shape[X_shape.NumDimensions() - 1] == 2;

  axis = HandleNegativeAxis(axis, X_shape.NumDimensions());
  ORT_RETURN_IF(axis == static_cast<int64_t>(X_shape.NumDimensions()) - 1,
                "DFT axis must refer to a signal dimension, not the last (real/imag) dimension.");

  // Validate input for IRFFT
  if (inverse && is_onesided) {
    ORT_RETURN_IF(!is_complex_valued,
                  "Inverse one-sided DFT (IRFFT) requires complex-valued input (last dimension must be 2)");
  } else {
    ORT_RETURN_IF(!(is_real_valued || is_complex_valued),
                  "Input layout not supported. The input tensor must have a last dimension of 1 (real) or 2 (complex).");
  }

  int64_t number_of_samples = static_cast<int64_t>(X_shape[onnxruntime::narrow<size_t>(axis)]);
  if (inverse && is_onesided) {
    number_of_samples = (number_of_samples - 1) << 1;
  }
  if (dft_length) {
    const auto& dft_length_shape = dft_length->Shape();
    ORT_RETURN_IF(!dft_length_shape.IsScalar(), "dft_length must be a scalar value.");
    number_of_samples = static_cast<int>(signal::get_scalar_value_from_tensor<int64_t>(dft_length));
    ORT_RETURN_IF(number_of_samples <= 0, "dft_length must be greater than zero.");
  }

  // Get the DFT output size. Onesided will return only the unique values!
  // note: x >> 1 === std::floor(x / 2.f)
  // For IRFFT (inverse && onesided), output is full-size real signal
  // For RFFT (!inverse && onesided), output is one-sided complex spectrum
  auto dft_output_size = (is_onesided && !inverse) ? ((number_of_samples >> 1) + 1) : number_of_samples;

  // Get output shape
  auto Y_shape = onnxruntime::TensorShape(X_shape);
  if (inverse && is_onesided) {
    // IRFFT: output is real-valued
    Y_shape[Y_shape.NumDimensions() - 1] = 1;  // Real output
  } else {
    // Complex output
    Y_shape[Y_shape.NumDimensions() - 1] = 2;
  }
  Y_shape[onnxruntime::narrow<size_t>(axis)] = dft_output_size;
  auto Y = ctx->Output(0, Y_shape);

  if (Y_shape.Size() == 0) {
    return Status::OK();
  }

  ORT_RETURN_IF(X_shape[onnxruntime::narrow<size_t>(axis)] == 0,
                "DFT input signal dimension must be greater than zero when the output is non-empty.");

  if (X->IsDataType<float>()) {
    discrete_fourier_transform<float>(ctx, *X, *Y, narrow<size_t>(axis), narrow<size_t>(number_of_samples),
                                      is_onesided, inverse);
  } else if (X->IsDataType<double>()) {
    discrete_fourier_transform<double>(ctx, *X, *Y, narrow<size_t>(axis), narrow<size_t>(number_of_samples),
                                       is_onesided, inverse);
  } else {
    ORT_THROW("Unsupported input data type of ", X->DataType());
  }

  return Status::OK();
}

Status DFT::Compute(OpKernelContext* ctx) const {
  int64_t axis = axis_;
  if (opset_ >= 20 && ctx->InputCount() >= 3) {
    const Tensor* axes_tensor = ctx->Input<Tensor>(2);
    axis = axes_tensor->Data<int64_t>()[0];
  }

  ORT_RETURN_IF_ERROR(discrete_fourier_transform(ctx, axis, is_onesided_, is_inverse_));
  return Status::OK();
}

template <typename T>
static Status short_time_fourier_transform(OpKernelContext* ctx, bool is_onesided) {
  // Attr("onesided"): default = 1
  // Input(0, "signal") type = T1
  // Input(1, "frame_step") type = T2
  // Input(2, "window") type = T1, optional
  // Input(3, "frame_length") type = T2
  // Output(0, "output") type = T1

  // Get signal
  const auto* signal = ctx->Input<Tensor>(0);
  const auto frame_step = signal::get_scalar_value_from_tensor<int64_t>(ctx->Input<Tensor>(1));
  ORT_RETURN_IF_NOT(frame_step > 0, "frame_step must be greater than zero.");
  const auto* window = ctx->Input<Tensor>(2);
  const auto* frame_length_tensor = ctx->Input<Tensor>(3);

  // Get input signal shape
  const auto& signal_shape = signal->Shape();
  const auto signal_rank = signal_shape.NumDimensions();
  ORT_RETURN_IF_NOT(signal_rank == 2 || (signal_rank == 3 && (signal_shape[2] == 1 || signal_shape[2] == 2)),
                    "signal must have the shape [batch, length], [batch, length, 1] (real) or [batch, length, 2] "
                    "(real, imaginary).");
  const auto batch_size = signal_shape[0];
  const auto signal_size = signal_shape[1];
  const auto signal_components = signal_rank == 2 ? 1 : signal_shape[2];

  // Get the frame length
  int64_t frame_length = std::numeric_limits<int64_t>::min();
  if (frame_length_tensor) {
    frame_length = signal::get_scalar_value_from_tensor<int64_t>(frame_length_tensor);
  }

  // Get window length
  int64_t window_length = std::numeric_limits<int64_t>::min();
  if (window) {
    window_length = window->Shape()[0];
  }

  // The frame_length and window inputs are generally used interchangeably, and should match!
  if (frame_length != std::numeric_limits<int64_t>::min() && window_length != std::numeric_limits<int64_t>::min()) {
    ORT_ENFORCE(
        frame_length == window_length,
        "If both frame_length and window are set, then the size of the window must be equal to the frame_length.");
  }

  // Calculate the window size with preference to the window input.
  const auto window_size = window ? window->Shape()[0] : frame_length;
  ORT_RETURN_IF_NOT(window_size > 0, "The frame length must be greater than zero.");
  ORT_ENFORCE(window_size <= signal_size, "Ensure that the dft size is smaller than the signal.");

  // Calculate the number of dfts to run
  const auto n_dfts =
      static_cast<int64_t>(std::floor((signal_size - window_size) / static_cast<float>(frame_step))) + 1;

  // Calculate the output spectra length (onesided will return only the unique values)
  // note: x >> 1 === std::floor(x / 2.f)
  const auto dft_output_size = is_onesided ? (window_size >> 1) + 1 : window_size;

  // Get/create the output mutable data
  auto output_spectra_shape = onnxruntime::TensorShape({batch_size, n_dfts, dft_output_size, 2});
  auto Y = ctx->Output(0, output_spectra_shape);

  // The last frame has to end within the signal.
  ORT_RETURN_IF_NOT((n_dfts - 1) * frame_step <= signal_size - window_size, "STFT input frame is out of bounds.");

  const size_t frame_count = narrow<size_t>(n_dfts);
  const size_t frame_size = narrow<size_t>(window_size);
  const size_t output_size = narrow<size_t>(dft_output_size);
  TransformSignals<T>(ctx, {signal->Data<T>(), narrow<size_t>(signal_components), 1, frame_size},
                      {Y->MutableData<T>(), 2, 1, output_size},
                      frame_size, window != nullptr ? window->Data<T>() : nullptr, is_onesided, false,
                      narrow<size_t>(batch_size) * frame_count, [=](size_t i) {
                        const size_t batch = i / frame_count, frame = i % frame_count;
                        return std::make_pair(batch * narrow<size_t>(signal_size) + frame * narrow<size_t>(frame_step),
                                              i * output_size);
                      });

  return Status::OK();
}

Status STFT::Compute(OpKernelContext* ctx) const {
  // Attr("onesided"): default = 1
  // Input(0, "signal") type = T1
  // Input(1, "frame_step") type = T2
  // Input(2, "window") type = T1, optional
  // Input(3, "frame_length") type = T2
  // Output(0, "output") type = T1

  const auto* signal = ctx->Input<Tensor>(0);
  if (signal->IsDataType<float>()) {
    return short_time_fourier_transform<float>(ctx, is_onesided_);
  }
  if (signal->IsDataType<double>()) {
    return short_time_fourier_transform<double>(ctx, is_onesided_);
  }
  ORT_THROW("Unsupported input data type of ", signal->DataType());
}

}  // namespace onnxruntime
