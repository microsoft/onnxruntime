#include "test_qgemm.h"
#include "test_qgemm_fixture.h"

#if defined(__ANDROID__) && defined(MLAS_TARGET_ARM64)
#include "core/mlas/lib/mlasi.h"

extern "C" {
size_t MLASCALL MlasGemmU8X8KernelUmmlaZero(const uint8_t*, const uint8_t*, int32_t*, size_t, size_t, size_t,
                                            size_t, const int32_t*, const int32_t*, const int32_t*);
size_t MLASCALL MlasGemmU8X8KernelUmmlaAdd(const uint8_t*, const uint8_t*, int32_t*, size_t, size_t, size_t,
                                           size_t, const int32_t*, const int32_t*, const int32_t*);
size_t MLASCALL MlasGemmS8S8KernelSmmlaZero(const uint8_t*, const uint8_t*, int32_t*, size_t, size_t, size_t,
                                            size_t, const int32_t*, const int32_t*, const int32_t*);
size_t MLASCALL MlasGemmS8S8KernelSmmlaAdd(const uint8_t*, const uint8_t*, int32_t*, size_t, size_t, size_t,
                                           size_t, const int32_t*, const int32_t*, const int32_t*);
}

// Guard against I8MM QGEMM kernels clobbering Android's shadow call stack register x18.
TEST(QGemmI8MM, DirectUmmlaSmmlaZeroAddPreserveX18) {
  if (!MLAS_CPUIDINFO::GetCPUIDInfo().HasArmNeon_I8MM()) {
    GTEST_SKIP() << "Arm64 I8MM is unavailable";
  }

  alignas(16) const uint8_t a[64] = {};
  alignas(16) const uint8_t b[64] = {};
  alignas(16) const int32_t row_sums[8] = {};
  alignas(16) const int32_t column_sums[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  alignas(16) int32_t c[64];

  struct KernelCase {
    const char* name;
    decltype(&MlasGemmU8X8KernelUmmlaZero) kernel;
    bool add;
  };
  const KernelCase cases[] = {
      {"UMMLA Zero", MlasGemmU8X8KernelUmmlaZero, false},
      {"UMMLA Add", MlasGemmU8X8KernelUmmlaAdd, true},
      {"SMMLA Zero", MlasGemmS8S8KernelSmmlaZero, false},
      {"SMMLA Add", MlasGemmS8S8KernelSmmlaAdd, true},
  };

  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case.name);
    for (auto& value : c) {
      value = 100;
    }

    // Android's shadow call stack owns x18.
    uint64_t x18_before, x18_after;
    asm volatile("mov %0, x18" : "=r"(x18_before) : : "memory");
    const size_t rows_handled = test_case.kernel(a, b, c, 1, 8, 8, 8, row_sums, column_sums, nullptr);
    asm volatile("mov %0, x18" : "=r"(x18_after) : : "memory");
    // Restore the register value before the assertion just in case.
    asm volatile("mov x18, %0" : : "r"(x18_before) : "memory");

    ASSERT_EQ(rows_handled, 8u);
    ASSERT_EQ(x18_after, x18_before);
    for (size_t i = 0; i < 64; ++i) {
      EXPECT_EQ(c[i], column_sums[i % 8] + (test_case.add ? 100 : 0)) << "index=" << i;
    }
  }
}
#endif  // defined(__ANDROID__) && defined(MLAS_TARGET_ARM64)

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
