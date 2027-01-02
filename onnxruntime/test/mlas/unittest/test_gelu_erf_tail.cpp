// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "test_util.h"
#include "core/mlas/lib/mlasi.h"

#include <cmath>

namespace {

//
// GELU(erf) = 0.5 * x * (1 + erf(x / sqrt(2))) cancels for negative x: 1 + erf tends to 0,
// and the result used to be exactly 0 below x = -5.55 instead of a small normal value.
// Check the negative tail against 0.5 * x * erfc(-x / sqrt(2)) with a relative tolerance.
//

class MlasGeluErfTailTest : public MlasTestBase {
 private:
  MatrixGuardBuffer<float> input_buffer_;
  MatrixGuardBuffer<float> output_buffer_;

  static float Reference(float x) {
    return static_cast<float>(0.5 * static_cast<double>(x) * std::erfc(-static_cast<double>(x) / std::sqrt(2.0)));
  }

  void Check(MLAS_COMPUTE_UNARY_FLOAT_KERNEL* kernel, const char* name) {
    constexpr size_t N = 1021;
    float* input = input_buffer_.GetBuffer(N);
    float* output = output_buffer_.GetBuffer(N);

    // x in [-12.9, -1]: below -13.1 the true value is under FLT_MIN.
    for (size_t i = 0; i < N; ++i) {
      input[i] = -1.0f - 11.9f * static_cast<float>(i) / static_cast<float>(N - 1);
    }

    kernel(input, output, N);

    for (size_t i = 0; i < N; ++i) {
      const float expected = Reference(input[i]);
      ASSERT_LE(std::fabs(output[i] - expected), 1e-4f * std::fabs(expected))
          << name << " GELU(erf) tail mismatch at index " << i
          << ", input=" << input[i]
          << ", output=" << output[i]
          << ", expected=" << expected;
    }

    // x = -13.1 is still a normal float (about -2.16e-38). Check it alone and in a batch,
    // since a kernel may take another path for a single element.
    constexpr float tail_x = -13.1f;
    const float tail_expected = Reference(tail_x);
    for (size_t n : {size_t{1}, size_t{17}}) {
      for (size_t i = 0; i < n; ++i) {
        input[i] = tail_x;
      }
      kernel(input, output, n);
      for (size_t i = 0; i < n; ++i) {
        ASSERT_LE(std::fabs(output[i] - tail_expected), 1e-4f * std::fabs(tail_expected))
            << name << " GELU(erf) at x = -13.1 with " << n << " element(s), index " << i
            << ", output=" << output[i]
            << ", expected=" << tail_expected;
      }
    }
  }

 public:
  static const char* GetTestSuiteName() {
    static const std::string suite_name("ActivationGeluErfTail");
    return suite_name.c_str();
  }

  void ExecuteShort(void) override {
    Check(MlasGeluErfKernel, "generic");
    Check(MlasComputeGeluErf, "public");
#if defined(MLAS_TARGET_AMD64)
    if (GetMlasPlatform().GeluErfKernelRoutine == MlasGeluErfKernelAvx512F) {
      Check(MlasGeluErfKernelAvx512F, "avx512");
    }
#endif
#if defined(MLAS_TARGET_RISCV64) && defined(MLAS_USE_RVV)
    if (GetMlasPlatform().GeluErfKernelRoutine == MlasGeluErfKernelRvv) {
      Check(MlasGeluErfKernelRvv, "rvv");
    }
#endif
  }
};

}  // namespace

static UNUSED_VARIABLE bool added_to_main = AddTestRegister([](bool is_short_execute) {
  return is_short_execute ? MlasDirectShortExecuteTests<MlasGeluErfTailTest>::RegisterShortExecute() : 0;
});
