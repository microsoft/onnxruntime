// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cmath>
#include <limits>
#include "test_util.h"
#include "core/mlas/lib/mlasi.h"
#include "core/mlas/lib/softmax.h"

class MlasComputeTanhTest : public MlasTestBase {
 private:
  MatrixGuardBuffer<float> BufferInputFp32;
  MatrixGuardBuffer<float> BufferOutputFp32;
#if defined(MLAS_F16VEC_INTRINSICS_SUPPORTED) && defined(MLAS_TARGET_ARM64)
  MatrixGuardBuffer<MLAS_FP16> BufferInputFp16;
  MatrixGuardBuffer<MLAS_FP16> BufferOutputFp16;
#endif  // defined(MLAS_F16VEC_INTRINSICS_SUPPORTED) && defined(MLAS_TARGET_ARM64)

  void TestFp32CodomainAndSpecials(size_t N) {
    float* Input = BufferInputFp32.GetBuffer(N);
    float* Output = BufferOutputFp32.GetBuffer(N);

    // Include witnesses that previously overshot [-1, 1] to +-1.00000024f (+2 ULP)
    // in non-FMA (0x4107158e) and FMA (0x41079bd0) paths, plus NaN and +-inf.
    static constexpr float kSpecials[] = {
        8.4427623748779297f,   // 0x4107158e
        -8.4427623748779297f,  // 0xc107158e
        8.4755401611328125f,   // 0x41079bd0
        -8.4755401611328125f,  // 0xc1079bd0
        9.0f,
        -9.0f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
        -std::numeric_limits<float>::quiet_NaN(),
        0.0f,
        -0.0f,
        1.0f,
        -1.0f,
    };
    constexpr size_t kNumSpecials = sizeof(kSpecials) / sizeof(kSpecials[0]);

    for (size_t n = 0; n < N; n++) {
      Input[n] = kSpecials[n % kNumSpecials];
    }

    MlasComputeTanh(Input, Output, N);

    for (size_t n = 0; n < N; n++) {
      if (std::isnan(Input[n])) {
        ASSERT_TRUE(std::isnan(Output[n])) << "Expected NaN at index " << n << " (N=" << N << ")";
      } else {
        ASSERT_GE(Output[n], -1.0f) << "Underflow below -1.0f at x=" << Input[n];
        ASSERT_LE(Output[n], 1.0f) << "Overshoot above 1.0f at x=" << Input[n];
      }
    }
  }

#if defined(MLAS_F16VEC_INTRINSICS_SUPPORTED) && defined(MLAS_TARGET_ARM64)
  void TestFp16(size_t N, float MinimumValue, float MaximumValue) {
    MLAS_FP16* Input = BufferInputFp16.GetBuffer(N);
    MLAS_FP16* Output = BufferOutputFp16.GetBuffer(N);

    std::default_random_engine generator(static_cast<unsigned>(N));
    std::uniform_real_distribution<float> distribution(MinimumValue, MaximumValue);

    for (size_t n = 0; n < N; n++) {
      Input[n] = MLAS_FP16(distribution(generator));
    }

    MlasComputeTanh(Input, Output, N);

    constexpr float AbsoluteTolerance = 5e-3f;
    constexpr float RelativeTolerance = 5e-3f;

    for (size_t n = 0; n < N; n++) {
      float in = Input[n].ToFloat();
      float ref = std::tanh(in);
      float out = Output[n].ToFloat();
      float diff = std::fabs(out - ref);
      ASSERT_TRUE(diff <= AbsoluteTolerance || diff <= std::fabs(ref) * RelativeTolerance)
          << " @ " << in << ", got: " << out << ", expecting: " << ref
          << ", diff: " << diff << ", r-diff: " << diff / std::fabs(ref);
    }
  }
#endif  // defined(MLAS_F16VEC_INTRINSICS_SUPPORTED) && defined(MLAS_TARGET_ARM64)

 public:
  static const char* GetTestSuiteName() {
    static const std::string suite_name("Tanh");
    return suite_name.c_str();
  }

  void ExecuteShort(void) override {
    for (size_t n = 1; n <= 32; n++) {
      TestFp32CodomainAndSpecials(n);
    }
    TestFp32CodomainAndSpecials(64);
    TestFp32CodomainAndSpecials(65);
#if defined(MLAS_F16VEC_INTRINSICS_SUPPORTED) && defined(MLAS_TARGET_ARM64)
    if (MlasFp16AccelerationSupported()) {
      for (size_t n = 1; n < 128; n++) {
        TestFp16(n, -3.51562f, 3.51562f);
      }
    }
#endif  // defined(MLAS_F16VEC_INTRINSICS_SUPPORTED) && defined(MLAS_TARGET_ARM64)
  }
};

class MlasComputeSoftcapTest : public MlasTestBase {
 private:
  MatrixGuardBuffer<MLAS_FP16> BufferInputFp16;
  MatrixGuardBuffer<MLAS_FP16> BufferOutputFp16;

#if defined(MLAS_F16VEC_INTRINSICS_SUPPORTED) && defined(MLAS_TARGET_ARM64)
  void TestFp16(size_t N, float MinimumValue, float MaximumValue, float cap) {
    MLAS_FP16* Input = BufferInputFp16.GetBuffer(N);
    MLAS_FP16* Output = BufferOutputFp16.GetBuffer(N);

    std::default_random_engine generator(static_cast<unsigned>(N));
    std::uniform_real_distribution<float> distribution(MinimumValue, MaximumValue);

    for (size_t n = 0; n < N; n++) {
      Input[n] = MLAS_FP16(distribution(generator));
    }

    MlasComputeSoftcap(Input, Output, N, MLAS_FP16(cap));

    constexpr float AbsoluteTolerance = 5e-3f;
    constexpr float RelativeTolerance = 5e-3f;

    for (size_t n = 0; n < N; n++) {
      float in = Input[n].ToFloat();
      float ref = std::tanh(in / cap) * cap;
      float out = Output[n].ToFloat();
      float diff = std::fabs(out - ref);
      ASSERT_TRUE(diff <= AbsoluteTolerance || diff <= std::fabs(ref) * RelativeTolerance)
          << " @ " << in << ", got: " << out << ", expecting: " << ref << ", r-diff " << diff / std::fabs(ref);
    }
  }
#endif  // defined(MLAS_F16VEC_INTRINSICS_SUPPORTED) && defined(MLAS_TARGET_ARM64)

 public:
  static const char* GetTestSuiteName() {
    static const std::string suite_name("Softcap");
    return suite_name.c_str();
  }

  void ExecuteShort(void) override {
    for (size_t n = 1; n < 128; n++) {
#if defined(MLAS_F16VEC_INTRINSICS_SUPPORTED) && defined(MLAS_TARGET_ARM64)
      TestFp16(n, -10.f, 10.f, 3.2f);
#endif  // defined(MLAS_F16VEC_INTRINSICS_SUPPORTED) && defined(MLAS_TARGET_ARM64)
    }
  }
};

static UNUSED_VARIABLE bool added_to_main = AddTestRegister([](bool is_short_execute) {
  size_t count = 0;
  if (is_short_execute) {
    count += MlasDirectShortExecuteTests<MlasComputeTanhTest>::RegisterShortExecute();
#if defined(MLAS_F16VEC_INTRINSICS_SUPPORTED) && defined(MLAS_TARGET_ARM64)
    // Softcap only has FP16 test paths, so register it only when FP16
    // arithmetic is available; otherwise it would pass without running any check.
    if (MlasFp16AccelerationSupported()) {
      count += MlasDirectShortExecuteTests<MlasComputeSoftcapTest>::RegisterShortExecute();
    }
#endif  // defined(MLAS_F16VEC_INTRINSICS_SUPPORTED) && defined(MLAS_TARGET_ARM64)
  }
  return count;
});
