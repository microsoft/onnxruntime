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

  void Check(void (*kernel)(const float*, float*, size_t), const char* name) {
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
  }

 public:
  static const char* GetTestSuiteName() {
    static const std::string suite_name("GeluErfTail");
    return suite_name.c_str();
  }

  void ExecuteShort(void) override {
    Check(MlasGeluErfKernel, "generic");
#if defined(MLAS_TARGET_RISCV64) && defined(MLAS_USE_RVV)
    // MlasGeluErfKernelRvv still computes 1 + erf with the Abramowitz-Stegun approximation
    // and is not changed here: check the public entry point only when it does not select it.
    if (GetMlasPlatform().GeluErfKernelRoutine != MlasGeluErfKernelRvv)
#endif
    {
      Check(MlasComputeGeluErf, "public");
    }
#if defined(MLAS_TARGET_AMD64)
    if (GetMlasPlatform().GeluErfKernelRoutine == MlasGeluErfKernelAvx512F) {
      Check(MlasGeluErfKernelAvx512F, "avx512");
    }
#endif
  }
};

}  // namespace

static UNUSED_VARIABLE bool added_to_main = AddTestRegister([](bool is_short_execute) {
  return is_short_execute ? MlasDirectShortExecuteTests<MlasGeluErfTailTest>::RegisterShortExecute() : 0;
});
