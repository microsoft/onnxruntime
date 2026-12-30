// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <utility>
#include <vector>

namespace onnxruntime {
namespace signal {

// Forward complex FFT for any length. Real and imaginary parts are stored in separate arrays, and the values of
// `lanes` signals are interleaved, so that all loops over the lanes can be vectorized by the compiler.
// The inverse transform (without scaling) is computed by swapping the real and imaginary arrays.
template <typename T>
class Fft {
 public:
  explicit Fft(size_t length) : length_(length) {
    size_t n = length;
    for (const int factor : {4, 2, 3, 5, 7, 11, 13}) {
      const size_t radix = static_cast<size_t>(factor);
      while (n % radix == 0 && n > 1) {
        AddPass(radix, n);
        n /= radix;
      }
    }
    if (n > 1) {
      passes_.clear();
      InitBluestein();
    }
  }

  // Number of elements that each of the four arrays must have for one lane.
  size_t BufferLength() const { return convolution_ ? convolution_->length_ : length_; }

  // The result replaces `re` and `im`. The pointers can be swapped with the work arrays.
  void Forward(T*& re, T*& im, T*& work_re, T*& work_im, size_t lanes) const {
    if (convolution_) {
      Bluestein(re, im, work_re, work_im, lanes);
      return;
    }
    size_t stride = lanes;
    for (const auto& pass : passes_) {
      switch (pass.radix) {
        case 2:
          Radix2(pass, re, im, work_re, work_im, stride);
          break;
        case 3:
          Radix3(pass, re, im, work_re, work_im, stride);
          break;
        case 4:
          Radix4(pass, re, im, work_re, work_im, stride);
          break;
        case 5:
          Radix5(pass, re, im, work_re, work_im, stride);
          break;
        default:
          RadixN(pass, re, im, work_re, work_im, stride);
          break;
      }
      std::swap(re, work_re);
      std::swap(im, work_im);
      stride *= pass.radix;
    }
  }

  // exp(-2 * pi * i * numerator / denominator) for numerator < denominator
  static void Twiddle(size_t numerator, size_t denominator, T& re, T& im) {
    if (numerator * 4 % denominator == 0) {
      // Multiples of 90 degrees are exact.
      const size_t quarter = numerator * 4 / denominator;
      re = static_cast<T>(quarter == 0 ? 1 : (quarter == 2 ? -1 : 0));
      im = static_cast<T>(quarter == 1 ? -1 : (quarter == 3 ? 1 : 0));
      return;
    }
    const double angle = 2 * std::numbers::pi * static_cast<double>(numerator) / static_cast<double>(denominator);
    re = static_cast<T>(std::cos(angle));
    im = static_cast<T>(-std::sin(angle));
  }

 private:
  // Stockham pass that splits transforms of length radix * count.
  struct Pass {
    size_t radix;
    size_t count;
    std::vector<T> re;  // twiddle factors [count][radix - 1], or [count * radix] for RadixN
    std::vector<T> im;
  };

  void AddPass(size_t radix, size_t n) {
    Pass pass{radix, n / radix, {}, {}};
    const bool is_direct = radix > 5;
    pass.re.resize(is_direct ? n : n - pass.count);
    pass.im.resize(pass.re.size());
    for (size_t i = 0; is_direct && i < n; i++) {
      Twiddle(i, n, pass.re[i], pass.im[i]);
    }
    for (size_t p = 0; !is_direct && p < pass.count; p++) {
      for (size_t k = 1; k < radix; k++) {
        const size_t i = p * (radix - 1) + k - 1;
        Twiddle(p * k, n, pass.re[i], pass.im[i]);
      }
    }
    passes_.push_back(std::move(pass));
  }

  static void Radix2(const Pass& pass, const T* xr, const T* xi, T* __restrict yr, T* __restrict yi, size_t s) {
    const size_t m = pass.count * s;
    for (size_t p = 0; p < pass.count; p++) {
      const T wr = pass.re[p], wi = pass.im[p];
      const T *ar = xr + p * s, *ai = xi + p * s;
      T *b0r = yr + 2 * p * s, *b0i = yi + 2 * p * s;
      T *b1r = b0r + s, *b1i = b0i + s;
      for (size_t q = 0; q < s; q++) {
        const T dr = ar[q] - ar[q + m], di = ai[q] - ai[q + m];
        b0r[q] = ar[q] + ar[q + m];
        b0i[q] = ai[q] + ai[q + m];
        b1r[q] = dr * wr - di * wi;
        b1i[q] = dr * wi + di * wr;
      }
    }
  }

  static void Radix3(const Pass& pass, const T* xr, const T* xi, T* __restrict yr, T* __restrict yi, size_t s) {
    const T h = static_cast<T>(0.86602540378443864676);
    const size_t m = pass.count * s;
    for (size_t p = 0; p < pass.count; p++) {
      const T *wr = &pass.re[p * 2], *wi = &pass.im[p * 2];
      const T w1r = wr[0], w1i = wi[0], w2r = wr[1], w2i = wi[1];
      const T *ar = xr + p * s, *ai = xi + p * s;
      T *br = yr + 3 * p * s, *bi = yi + 3 * p * s;
      for (size_t q = 0; q < s; q++) {
        const T sr = ar[q + m] + ar[q + 2 * m], si = ai[q + m] + ai[q + 2 * m];
        const T dr = h * (ar[q + m] - ar[q + 2 * m]), di = h * (ai[q + m] - ai[q + 2 * m]);
        const T tr = ar[q] - sr / 2, ti = ai[q] - si / 2;
        const T c1r = tr + di, c1i = ti - dr, c2r = tr - di, c2i = ti + dr;
        br[q] = ar[q] + sr;
        bi[q] = ai[q] + si;
        br[q + s] = c1r * w1r - c1i * w1i;
        bi[q + s] = c1r * w1i + c1i * w1r;
        br[q + 2 * s] = c2r * w2r - c2i * w2i;
        bi[q + 2 * s] = c2r * w2i + c2i * w2r;
      }
    }
  }

  static void Radix4(const Pass& pass, const T* xr, const T* xi, T* __restrict yr, T* __restrict yi, size_t s) {
    const size_t m = pass.count * s;
    for (size_t p = 0; p < pass.count; p++) {
      const T *wr = &pass.re[p * 3], *wi = &pass.im[p * 3];
      const T w1r = wr[0], w1i = wi[0], w2r = wr[1], w2i = wi[1], w3r = wr[2], w3i = wi[2];
      const T *ar = xr + p * s, *ai = xi + p * s;
      T *br = yr + 4 * p * s, *bi = yi + 4 * p * s;
      for (size_t q = 0; q < s; q++) {
        const T s0r = ar[q] + ar[q + 2 * m], s0i = ai[q] + ai[q + 2 * m];
        const T d0r = ar[q] - ar[q + 2 * m], d0i = ai[q] - ai[q + 2 * m];
        const T s1r = ar[q + m] + ar[q + 3 * m], s1i = ai[q + m] + ai[q + 3 * m];
        const T d1r = ar[q + m] - ar[q + 3 * m], d1i = ai[q + m] - ai[q + 3 * m];
        const T c1r = d0r + d1i, c1i = d0i - d1r;
        const T c2r = s0r - s1r, c2i = s0i - s1i;
        const T c3r = d0r - d1i, c3i = d0i + d1r;
        br[q] = s0r + s1r;
        bi[q] = s0i + s1i;
        br[q + s] = c1r * w1r - c1i * w1i;
        bi[q + s] = c1r * w1i + c1i * w1r;
        br[q + 2 * s] = c2r * w2r - c2i * w2i;
        bi[q + 2 * s] = c2r * w2i + c2i * w2r;
        br[q + 3 * s] = c3r * w3r - c3i * w3i;
        bi[q + 3 * s] = c3r * w3i + c3i * w3r;
      }
    }
  }

  static void Radix5(const Pass& pass, const T* xr, const T* xi, T* __restrict yr, T* __restrict yi, size_t s) {
    const T c1 = static_cast<T>(0.30901699437494742410), c2 = static_cast<T>(-0.80901699437494742410);
    const T s1 = static_cast<T>(0.95105651629515357212), s2 = static_cast<T>(0.58778525229247312917);
    const size_t m = pass.count * s;
    for (size_t p = 0; p < pass.count; p++) {
      const T *wr = &pass.re[p * 4], *wi = &pass.im[p * 4];
      const T w1r = wr[0], w1i = wi[0], w2r = wr[1], w2i = wi[1], w3r = wr[2], w3i = wi[2], w4r = wr[3], w4i = wi[3];
      const T *ar = xr + p * s, *ai = xi + p * s;
      T *br = yr + 5 * p * s, *bi = yi + 5 * p * s;
      // The outputs do not overlap, but there are too many of them for the compiler to check it.
#if defined(__clang__)
#pragma clang loop vectorize(assume_safety)
#elif defined(__GNUC__)
#pragma GCC ivdep
#elif defined(_MSC_VER)
#pragma loop(ivdep)
#endif
      for (size_t q = 0; q < s; q++) {
        const T p1r = ar[q + m] + ar[q + 4 * m], p1i = ai[q + m] + ai[q + 4 * m];
        const T d1r = ar[q + m] - ar[q + 4 * m], d1i = ai[q + m] - ai[q + 4 * m];
        const T p2r = ar[q + 2 * m] + ar[q + 3 * m], p2i = ai[q + 2 * m] + ai[q + 3 * m];
        const T d2r = ar[q + 2 * m] - ar[q + 3 * m], d2i = ai[q + 2 * m] - ai[q + 3 * m];
        const T e1r = ar[q] + c1 * p1r + c2 * p2r, e1i = ai[q] + c1 * p1i + c2 * p2i;
        const T e2r = ar[q] + c2 * p1r + c1 * p2r, e2i = ai[q] + c2 * p1i + c1 * p2i;
        const T o1r = s1 * d1r + s2 * d2r, o1i = s1 * d1i + s2 * d2i;
        const T o2r = s2 * d1r - s1 * d2r, o2i = s2 * d1i - s1 * d2i;
        const T b1r = e1r + o1i, b1i = e1i - o1r, b4r = e1r - o1i, b4i = e1i + o1r;
        const T b2r = e2r + o2i, b2i = e2i - o2r, b3r = e2r - o2i, b3i = e2i + o2r;
        br[q] = ar[q] + p1r + p2r;
        bi[q] = ai[q] + p1i + p2i;
        br[q + s] = b1r * w1r - b1i * w1i;
        bi[q + s] = b1r * w1i + b1i * w1r;
        br[q + 2 * s] = b2r * w2r - b2i * w2i;
        bi[q + 2 * s] = b2r * w2i + b2i * w2r;
        br[q + 3 * s] = b3r * w3r - b3i * w3i;
        bi[q + 3 * s] = b3r * w3i + b3i * w3r;
        br[q + 4 * s] = b4r * w4r - b4i * w4i;
        bi[q + 4 * s] = b4r * w4i + b4i * w4r;
      }
    }
  }

  // Direct transform for the remaining small prime factors.
  static void RadixN(const Pass& pass, const T* xr, const T* xi, T* __restrict yr, T* __restrict yi, size_t s) {
    const size_t radix = pass.radix;
    const size_t m = pass.count * s;
    for (size_t p = 0; p < pass.count; p++) {
      for (size_t k = 0; k < radix; k++) {
        T *br = yr + (radix * p + k) * s, *bi = yi + (radix * p + k) * s;
        std::fill_n(br, s, T{0});
        std::fill_n(bi, s, T{0});
        for (size_t j = 0; j < radix; j++) {
          const size_t i = k * (j * pass.count + p) % (radix * pass.count);
          const T wr = pass.re[i], wi = pass.im[i];
          const T *ar = xr + p * s + j * m, *ai = xi + p * s + j * m;
          for (size_t q = 0; q < s; q++) {
            br[q] += ar[q] * wr - ai[q] * wi;
            bi[q] += ar[q] * wi + ai[q] * wr;
          }
        }
      }
    }
  }

  // Lengths with a large prime factor are computed as a convolution of a length with small factors.
  void InitBluestein() {
    size_t n = std::numeric_limits<size_t>::max();
    for (size_t candidate : {size_t{4}, size_t{5}, size_t{6}}) {
      while (candidate < 2 * length_ - 1) candidate *= 2;
      n = std::min(n, candidate);
    }
    convolution_ = std::make_unique<Fft<T>>(n);
    chirp_re_.resize(length_);
    chirp_im_.resize(length_);
    for (size_t i = 0; i < length_; i++) {
      const uint64_t square = static_cast<uint64_t>(i) * i;
      Twiddle(static_cast<size_t>(square % (2 * length_)), 2 * length_, chirp_re_[i], chirp_im_[i]);
    }
    filter_re_.assign(n, T{0});
    filter_im_.assign(n, T{0});
    for (size_t i = 0; i < length_; i++) {
      const size_t j = i == 0 ? 0 : n - i;
      filter_re_[i] = filter_re_[j] = chirp_re_[i] / static_cast<T>(n);
      filter_im_[i] = filter_im_[j] = -chirp_im_[i] / static_cast<T>(n);
    }
    std::vector<T> work(2 * n);
    T *re = filter_re_.data(), *im = filter_im_.data(), *work_re = work.data(), *work_im = work.data() + n;
    convolution_->Forward(re, im, work_re, work_im, 1);
    if (re != filter_re_.data()) {
      std::copy_n(re, n, filter_re_.data());
      std::copy_n(im, n, filter_im_.data());
    }
  }

  static void Multiply(T* re, T* im, const std::vector<T>& by_re, const std::vector<T>& by_im, size_t lanes) {
    for (size_t i = 0; i < by_re.size(); i++) {
      const T wr = by_re[i], wi = by_im[i];
      for (size_t q = i * lanes; q < (i + 1) * lanes; q++) {
        const T r = re[q] * wr - im[q] * wi;
        im[q] = re[q] * wi + im[q] * wr;
        re[q] = r;
      }
    }
  }

  void Bluestein(T*& re, T*& im, T*& work_re, T*& work_im, size_t lanes) const {
    const size_t n = convolution_->length_;
    Multiply(re, im, chirp_re_, chirp_im_, lanes);
    std::fill(re + length_ * lanes, re + n * lanes, T{0});
    std::fill(im + length_ * lanes, im + n * lanes, T{0});
    convolution_->Forward(re, im, work_re, work_im, lanes);
    Multiply(re, im, filter_re_, filter_im_, lanes);
    convolution_->Forward(im, re, work_im, work_re, lanes);
    Multiply(re, im, chirp_re_, chirp_im_, lanes);
  }

  size_t length_;
  std::vector<Pass> passes_;
  std::unique_ptr<Fft<T>> convolution_;
  std::vector<T> chirp_re_, chirp_im_, filter_re_, filter_im_;
};

}  // namespace signal
}  // namespace onnxruntime
