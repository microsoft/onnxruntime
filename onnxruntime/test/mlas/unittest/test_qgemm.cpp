#include "test_qgemm.h"
#include "test_qgemm_fixture.h"
#if defined(MLAS_TARGET_WASM_SIMD)
#include "core/mlas/lib/mlasi.h"
#endif

#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

TEST(QGemmPackB, SizeDoesNotIncludeDynamicQGemmPacking) {
  MLAS_BACKEND_KERNEL_SELECTOR_CONFIG selector_config{};
  selector_config.use_kleidiai = false;
  const size_t standard_packed_size = MlasGemmPackBSize(
      1024, 1024, true /* AIsSigned */, true /* BIsSigned */, &selector_config);

  selector_config.use_kleidiai = true;
  const size_t packed_size_with_kleidiai_enabled = MlasGemmPackBSize(
      1024, 1024, true /* AIsSigned */, true /* BIsSigned */, &selector_config);

  ASSERT_EQ(packed_size_with_kleidiai_enabled, standard_packed_size);
}

TEST(QGemmPackB, SizeThatDoesNotFitReturnsZero) {
  const size_t max = std::numeric_limits<size_t>::max();
  // The last three wrap around when they are rounded up.
  const std::pair<size_t, size_t> sizes[] = {{max / 3, max / 3}, {16, max}, {max, 16}, {max, max}};
  for (const auto& [N, K] : sizes) {
    EXPECT_EQ(MlasGemmPackBSize(N, K, false /* AIsSigned */, true /* BIsSigned */, nullptr), size_t{0})
        << "N=" << N << ", K=" << K;
  }
}

#if defined(MLAS_TARGET_WASM_SIMD) && !defined(MLAS_TARGET_WASM_RELAXED_SIMD) && !defined(FORCE_GENERIC_ALGORITHMS)

// The largest products, and varying values with a zero point for each column, for the kernels of x86 and other hosts.
// Only the second one packs matrix B ahead.
template <typename BType, bool Packed>
static void TestWasmSimdKernel() {
  MlasQgemmTest<uint8_t, BType, int32_t, Packed, false> tester;
  const uint8_t b_values[] = {uint8_t(std::numeric_limits<BType>::min()), uint8_t(std::numeric_limits<BType>::max())};

  for (size_t M : {1, 3, 7, 14}) {
    for (size_t N : {1, 8, 15, 23, 33}) {
      for (size_t K : {1, 2, 301}) {
        tester.Test(M, N, K, 1, 21);

        const std::vector<uint8_t> A(M * K, 255);
        std::vector<int32_t> C(M * N);
        std::vector<int32_t> CReference(M * N);

        for (uint8_t b : b_values) {
          const std::vector<uint8_t> B(K * N, b);

          for (uint8_t offa : {0, 255}) {
            for (uint8_t offb : b_values) {
              tester.Test(M, N, K, 1, A.data(), K, offa, B.data(), N, offb, C.data(), CReference.data(), N);
            }
          }
        }
      }
    }
  }
}

TEST(QGemmWasmSimd, KernelsOfEveryHost) {
  auto& platform = GetMlasPlatform();
  const bool host_is_x86 = platform.WasmHostIsX86;

  for (bool is_x86 : {false, true}) {
    SCOPED_TRACE(is_x86 ? "x86" : "not x86");
    platform.WasmHostIsX86 = is_x86;
    TestWasmSimdKernel<uint8_t, false>();
    TestWasmSimdKernel<int8_t, false>();
    if (!is_x86) {
      ASSERT_GT(MlasGemmPackBSize(16, 16, false /* AIsSigned */, true /* BIsSigned */, nullptr), size_t{0});
      TestWasmSimdKernel<uint8_t, true>();
      TestWasmSimdKernel<int8_t, true>();
    }
  }

  platform.WasmHostIsX86 = host_is_x86;
}

#endif

static size_t QGemmRegistLongExecute() {
  size_t count = 0;

  count += MlasLongExecuteTests<MlasQgemmTest<uint8_t, int8_t, int32_t, false, false>>::RegisterLongExecute();
  count += MlasLongExecuteTests<MlasQgemmTest<uint8_t, int8_t, int32_t, true, false>>::RegisterLongExecute();
  count += MlasLongExecuteTests<MlasQgemmTest<uint8_t, uint8_t, int32_t, false, false>>::RegisterLongExecute();
  count += MlasLongExecuteTests<MlasQgemmTest<uint8_t, uint8_t, int32_t, true, false>>::RegisterLongExecute();
  count += MlasLongExecuteTests<MlasQgemmTest<int8_t, int8_t, int32_t, false, false>>::RegisterLongExecute();
  count += MlasLongExecuteTests<MlasQgemmTest<int8_t, int8_t, int32_t, true, false>>::RegisterLongExecute();
  count += MlasLongExecuteTests<MlasQgemmTest<int8_t, uint8_t, int32_t, false, false>>::RegisterLongExecute();
  count += MlasLongExecuteTests<MlasQgemmTest<int8_t, uint8_t, int32_t, true, false>>::RegisterLongExecute();

  if (GetMlasThreadPool() != nullptr) {
    count += MlasLongExecuteTests<MlasQgemmTest<uint8_t, int8_t, int32_t, false, true>>::RegisterLongExecute();
    count += MlasLongExecuteTests<MlasQgemmTest<uint8_t, int8_t, int32_t, true, true>>::RegisterLongExecute();
    count += MlasLongExecuteTests<MlasQgemmTest<uint8_t, uint8_t, int32_t, false, true>>::RegisterLongExecute();
    count += MlasLongExecuteTests<MlasQgemmTest<uint8_t, uint8_t, int32_t, true, true>>::RegisterLongExecute();
    count += MlasLongExecuteTests<MlasQgemmTest<int8_t, int8_t, int32_t, false, true>>::RegisterLongExecute();
    count += MlasLongExecuteTests<MlasQgemmTest<int8_t, int8_t, int32_t, true, true>>::RegisterLongExecute();
    count += MlasLongExecuteTests<MlasQgemmTest<int8_t, uint8_t, int32_t, false, true>>::RegisterLongExecute();
    count += MlasLongExecuteTests<MlasQgemmTest<int8_t, uint8_t, int32_t, true, true>>::RegisterLongExecute();
  }

  return count;
}

static size_t QGemmRegistShortExecute() {
  size_t count = 0;

  count += QgemmShortExecuteTest<uint8_t, int8_t, float, false, false>::RegisterShortExecuteTests();
  count += QgemmShortExecuteTest<uint8_t, uint8_t, float, false, false>::RegisterShortExecuteTests();
  count += QgemmShortExecuteTest<uint8_t, int8_t, int32_t, false, false>::RegisterShortExecuteTests();
  count += QgemmShortExecuteTest<uint8_t, uint8_t, int32_t, false, false>::RegisterShortExecuteTests();
  count += QgemmShortExecuteTest<int8_t, int8_t, float, false, false>::RegisterShortExecuteTests();
  count += QgemmShortExecuteTest<int8_t, int8_t, int32_t, false, false>::RegisterShortExecuteTests();
  count += QgemmShortExecuteTest<int8_t, uint8_t, float, false, false>::RegisterShortExecuteTests();
  count += QgemmShortExecuteTest<int8_t, uint8_t, int32_t, false, false>::RegisterShortExecuteTests();
  count += QgemmS8U8SignedInputTest<false>::RegisterShortExecuteTests();
  if (MlasGemmPackBSize(128, 128, false /*AIsSigned*/, false /*BIsSigned*/, nullptr) > 0) {
    // QGEMM U8U8=float packed tests
    count += QgemmShortExecuteTest<uint8_t, uint8_t, float, true, false>::RegisterShortExecuteTests();
    // QGEMM U8U8=int32_t packed tests
    count += QgemmShortExecuteTest<uint8_t, uint8_t, int32_t, true, false>::RegisterShortExecuteTests();
  }
  if (MlasGemmPackBSize(128, 128, false /*AIsSigned*/, true /*BIsSigned*/, nullptr) > 0) {
    // QGEMM U8S8=float packed tests
    count += QgemmShortExecuteTest<uint8_t, int8_t, float, true, false>::RegisterShortExecuteTests();
    // QGEMM U8S8=int32_t packed tests
    count += QgemmShortExecuteTest<uint8_t, int8_t, int32_t, true, false>::RegisterShortExecuteTests();
  }
  if (MlasGemmPackBSize(128, 128, true /*AIsSigned*/, true /*BIsSigned*/, nullptr) > 0) {
    // QGEMM S8S8=float packed tests
    count += QgemmShortExecuteTest<int8_t, int8_t, float, true, false>::RegisterShortExecuteTests();
    // QGEMM S8S8=int32_t packed tests
    count += QgemmShortExecuteTest<int8_t, int8_t, int32_t, true, false>::RegisterShortExecuteTests();
  }
  if (MlasGemmPackBSize(128, 128, true /*AIsSigned*/, false /*BIsSigned*/, nullptr) > 0) {
    // QGEMM S8U8=float packed tests
    count += QgemmShortExecuteTest<int8_t, uint8_t, float, true, false>::RegisterShortExecuteTests();
    // QGEMM S8U8=int32_t packed tests
    count += QgemmShortExecuteTest<int8_t, uint8_t, int32_t, true, false>::RegisterShortExecuteTests();
  }

  if (GetMlasThreadPool() != nullptr) {
    count += QgemmShortExecuteTest<uint8_t, int8_t, float, false, true>::RegisterShortExecuteTests();
    count += QgemmShortExecuteTest<uint8_t, uint8_t, float, false, true>::RegisterShortExecuteTests();
    count += QgemmShortExecuteTest<uint8_t, int8_t, int32_t, false, true>::RegisterShortExecuteTests();
    count += QgemmShortExecuteTest<uint8_t, uint8_t, int32_t, false, true>::RegisterShortExecuteTests();
    count += QgemmShortExecuteTest<int8_t, int8_t, float, false, true>::RegisterShortExecuteTests();
    count += QgemmShortExecuteTest<int8_t, int8_t, int32_t, false, true>::RegisterShortExecuteTests();
    count += QgemmShortExecuteTest<int8_t, uint8_t, float, false, true>::RegisterShortExecuteTests();
    count += QgemmShortExecuteTest<int8_t, uint8_t, int32_t, false, true>::RegisterShortExecuteTests();
    count += QgemmS8U8SignedInputTest<true>::RegisterShortExecuteTests();
    if (MlasGemmPackBSize(128, 128, false /*AIsSigned*/, false /*BIsSigned*/, nullptr) > 0) {
      count += QgemmShortExecuteTest<uint8_t, uint8_t, float, true, true>::RegisterShortExecuteTests();
      count += QgemmShortExecuteTest<uint8_t, uint8_t, int32_t, true, true>::RegisterShortExecuteTests();
    }
    if (MlasGemmPackBSize(128, 128, false /*AIsSigned*/, true /*BIsSigned*/, nullptr) > 0) {
      count += QgemmShortExecuteTest<uint8_t, int8_t, float, true, true>::RegisterShortExecuteTests();
      count += QgemmShortExecuteTest<uint8_t, int8_t, int32_t, true, true>::RegisterShortExecuteTests();
    }
    if (MlasGemmPackBSize(128, 128, true /*AIsSigned*/, true /*BIsSigned*/, nullptr) > 0) {
      count += QgemmShortExecuteTest<int8_t, int8_t, float, true, true>::RegisterShortExecuteTests();
      count += QgemmShortExecuteTest<int8_t, int8_t, int32_t, true, true>::RegisterShortExecuteTests();
    }
    if (MlasGemmPackBSize(128, 128, true /*AIsSigned*/, false /*BIsSigned*/, nullptr) > 0) {
      count += QgemmShortExecuteTest<int8_t, uint8_t, float, true, true>::RegisterShortExecuteTests();
      count += QgemmShortExecuteTest<int8_t, uint8_t, int32_t, true, true>::RegisterShortExecuteTests();
    }
  }

  return count;
}

static UNUSED_VARIABLE bool added_to_main = AddTestRegister([](bool is_short_execute) {
  return is_short_execute ? QGemmRegistShortExecute() : QGemmRegistLongExecute();
});