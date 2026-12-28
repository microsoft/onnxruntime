/*++

Copyright (c) Microsoft Corporation. All rights reserved.

Licensed under the MIT License.

Module Name:

    test_sq8bitgemm_neon.cpp

Abstract:

    Tests for MatMul8Bits kernels on x86 CPU with input A type T1 fp32.

--*/

#include <vector>
#include <random>

#include "test_util.h"
#include "core/mlas/lib/mlasi.h"
#include "core/mlas/inc/mlas_q4.h"
#include "core/mlas/lib/qnbitgemm.h"
#include "mlas_qnbit.h"

#if defined(MLAS_TARGET_RISCV64)
#include <array>
#include <cfenv>
#include "core/mlas/lib/sqnbitgemm_q8_block.h"
#endif

class MlasSQ8BitPrepackTest : public MlasTestBase {
 private:
  unsigned int seed_;
  std::mt19937 gen_;  // mersenne_twister_engine seeded with rd()
  std::uniform_int_distribution<int> distrib_u8_;
  std::uniform_real_distribution<float> distrib_f32_;
  MatrixGuardBuffer<uint8_t> inputB_, inputZp_, refB_, packedBuffer_;
  MatrixGuardBuffer<float> inputScale_, refScale_;
  MatrixGuardBuffer<float> inputBlkSum_, refBlkSum_, refBlkUnsignedQuantAZeroPointCorrection_;

#ifdef MLAS_TARGET_ARM64
  template <size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void PrepackB(const uint8_t* src, uint8_t* dst, float* refBlkUnsignedQuantAZeroPointCorrection) {
    constexpr size_t ldb = (K + BlkLen - 1) & (~(BlkLen - 1));
    constexpr size_t BlkCount = (K + BlkLen - 1) / BlkLen;
    size_t n = 0;
    for (; n - n % 8 + 8 <= N; ++n) {
      for (size_t k = 0; k < K; ++k) {
        size_t src_idx = n * ldb + k;
        size_t dst_idx = n / 8 * 8 * ldb + k / 4 * 4 * 8 + (n % 8) * 4 + k % 4;
        size_t blkSum_idx = n / 16 * 16 * BlkCount + k / BlkLen * 16 + n % 16;
        dst[dst_idx] = src[src_idx];
        if (refBlkUnsignedQuantAZeroPointCorrection) {
          refBlkUnsignedQuantAZeroPointCorrection[blkSum_idx] += src[src_idx];
        }
      }
    }
    for (; n - n % 4 + 4 <= N; ++n) {
      for (size_t k = 0; k < K; ++k) {
        size_t src_idx = n * ldb + k;
        size_t dst_idx = n / 4 * 4 * ldb + k / 4 * 4 * 4 + (n % 4) * 4 + k % 4;
        size_t blkSum_idx = n / 16 * 16 * BlkCount + k / BlkLen * 16 + n % 16;
        dst[dst_idx] = src[src_idx];
        if (refBlkUnsignedQuantAZeroPointCorrection) {
          refBlkUnsignedQuantAZeroPointCorrection[blkSum_idx] += src[src_idx];
        }
      }
    }
    for (; n < N; ++n) {
      for (size_t k = 0; k < K; ++k) {
        size_t src_idx = n * ldb + k;
        size_t dst_idx = n * ldb + k;
        size_t blkSum_idx = n / 16 * 16 * BlkCount + k / BlkLen * 16 + n % 16;
        dst[dst_idx] = src[src_idx];
        if (refBlkUnsignedQuantAZeroPointCorrection) {
          refBlkUnsignedQuantAZeroPointCorrection[blkSum_idx] += src[src_idx];
        }
      }
    }
  }

  template <size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void PrepackBlkSumAndScale(const float* scale, const uint8_t* zp, float* packedScale, float* blkSum, float* refBlkUnsignedQuantAZeroPointCorrection) {
    constexpr size_t BlkCount = (K + BlkLen - 1) / BlkLen;
    size_t n = 0;
    for (; n - n % 8 + 8 <= N; ++n) {
      for (size_t k = 0; k < BlkCount; ++k) {
        size_t src_idx = n * BlkCount + k;
        size_t scale_dst_idx = n / 8 * 8 * BlkCount + k * 8 + n % 8;
        size_t sum_dst_idx = n / 16 * 16 * BlkCount + k * 16 + n % 16;
        float zp_val = (zp ? static_cast<float>(zp[src_idx]) : 128.f);
        float vSum = -scale[src_idx] * zp_val;
        packedScale[scale_dst_idx] = scale[src_idx];
        blkSum[sum_dst_idx] = vSum;
        if (refBlkUnsignedQuantAZeroPointCorrection) {
          float vSum2 = -refBlkUnsignedQuantAZeroPointCorrection[sum_dst_idx] + zp_val * std::min(BlkLen, K - k * BlkLen);
          refBlkUnsignedQuantAZeroPointCorrection[sum_dst_idx] = vSum2 * scale[src_idx];
        }
      }
    }
    for (; n - n % 4 + 4 <= N; ++n) {
      for (size_t k = 0; k < BlkCount; ++k) {
        size_t src_idx = n * BlkCount + k;
        size_t scale_dst_idx = n / 4 * 4 * BlkCount + k * 4 + n % 4;
        size_t sum_dst_idx = n / 16 * 16 * BlkCount + k * 16 + n % 16;
        float zp_val = (zp ? static_cast<float>(zp[src_idx]) : 128.f);
        float vSum = -scale[src_idx] * zp_val;
        packedScale[scale_dst_idx] = scale[src_idx];
        blkSum[sum_dst_idx] = vSum;
        if (refBlkUnsignedQuantAZeroPointCorrection) {
          float vSum2 = -refBlkUnsignedQuantAZeroPointCorrection[sum_dst_idx] + zp_val * std::min(BlkLen, K - k * BlkLen);
          refBlkUnsignedQuantAZeroPointCorrection[sum_dst_idx] = vSum2 * scale[src_idx];
        }
      }
    }
    for (; n < N; ++n) {
      for (size_t k = 0; k < BlkCount; ++k) {
        size_t src_idx = n * BlkCount + k;
        size_t scale_dst_idx = n * BlkCount + k;
        size_t sum_dst_idx = n / 16 * 16 * BlkCount + k * 16 + n % 16;
        float zp_val = (zp ? static_cast<float>(zp[src_idx]) : 128.f);
        float vSum = -scale[src_idx] * zp_val;
        packedScale[scale_dst_idx] = scale[src_idx];
        blkSum[sum_dst_idx] = vSum;
        if (refBlkUnsignedQuantAZeroPointCorrection) {
          float vSum2 = -refBlkUnsignedQuantAZeroPointCorrection[sum_dst_idx] + zp_val * std::min(BlkLen, K - k * BlkLen);
          refBlkUnsignedQuantAZeroPointCorrection[sum_dst_idx] = vSum2 * scale[src_idx];
        }
      }
    }
  }

  template <size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void CheckB(const uint8_t* packedB, const uint8_t* refB) {
    constexpr size_t ldb = (K + BlkLen - 1) & (~(BlkLen - 1));
    size_t n = 0;
    for (; n - n % 8 + 8 <= N; ++n) {
      for (size_t k = 0; k < K; ++k) {
        size_t idx = n / 8 * 8 * ldb + k / 4 * 4 * 8 + (n % 8) * 4 + k % 4;
        ASSERT_EQ(packedB[idx], refB[idx]) << " at n=" << n << " k=" << k;
      }
    }

    for (; n - n % 4 + 4 <= N; ++n) {
      for (size_t k = 0; k < K; ++k) {
        size_t idx = n / 4 * 4 * ldb + k / 4 * 4 * 4 + (n % 4) * 4 + k % 4;
        ASSERT_EQ(packedB[idx], refB[idx]) << " at n=" << n << " k=" << k;
      }
    }

    for (; n < N; ++n) {
      for (size_t k = 0; k < K; ++k) {
        size_t idx = n * ldb + k;
        ASSERT_EQ(packedB[idx], refB[idx]) << " at n=" << n << " k=" << k;
      }
    }
  }

  template <size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void CheckScale(const float* packedScale, const float* refScale) {
    constexpr size_t BlkCount = (K + BlkLen - 1) / BlkLen;
    size_t n = 0;
    for (; n - n % 8 + 8 <= N; ++n) {
      for (size_t k = 0; k < BlkCount; ++k) {
        size_t idx = n / 8 * 8 * BlkCount + k * 8 + n % 8;
        ASSERT_EQ(packedScale[idx], refScale[idx]) << " at n=" << n << " k=" << k;
      }
    }

    for (; n - n % 4 + 4 <= N; ++n) {
      for (size_t k = 0; k < BlkCount; ++k) {
        size_t idx = n / 4 * 4 * BlkCount + k * 4 + n % 4;
        ASSERT_EQ(packedScale[idx], refScale[idx]) << " at n=" << n << " k=" << k;
      }
    }

    for (; n < N; ++n) {
      for (size_t k = 0; k < BlkCount; ++k) {
        size_t idx = n * BlkCount + k;
        ASSERT_EQ(packedScale[idx], refScale[idx]) << " at n=" << n << " k=" << k;
      }
    }
  }
#elif defined(MLAS_TARGET_RISCV64)
  // The RVV dispatch uses a plain layout private to itself: weights [N][ldb],
  // scales [N][BlockCountK], block-sums [N][BlockCountK] with block-sum =
  // scale * zeroPoint (zeroPoint defaults to 128). These references mirror that
  // layout so the prepack self-consistency check matches what the RVV kernels
  // consume. End-to-end correctness is covered separately by SQ8BitGemmKernel.
  template <size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void PrepackB(const uint8_t* src, uint8_t* dst, float* /*blkUnsignedQuantAZeroPointCorrection*/) {
    constexpr size_t ldb = (K + BlkLen - 1) & (~(BlkLen - 1));
    for (size_t n = 0; n < N; ++n) {
      for (size_t k = 0; k < K; ++k) {
        dst[n * ldb + k] = src[n * ldb + k];
      }
    }
  }

  template <size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void PrepackBlkSumAndScale(const float* scale, const uint8_t* zp, float* packedScale, float* blkSum, float* /*corr*/) {
    constexpr size_t BlkCount = (K + BlkLen - 1) / BlkLen;
    for (size_t n = 0; n < N; ++n) {
      for (size_t k = 0; k < BlkCount; ++k) {
        const size_t idx = n * BlkCount + k;
        const float zpv = zp ? static_cast<float>(zp[idx]) : 128.f;
        packedScale[idx] = scale[idx];
        blkSum[idx] = scale[idx] * zpv;
      }
    }
  }

  template <size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void CheckB(const uint8_t* packedB, const uint8_t* refB) {
    constexpr size_t ldb = (K + BlkLen - 1) & (~(BlkLen - 1));
    for (size_t n = 0; n < N; ++n) {
      for (size_t k = 0; k < K; ++k) {
        ASSERT_EQ(packedB[n * ldb + k], refB[n * ldb + k]) << " at n=" << n << " k=" << k;
      }
    }
  }

  template <size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void CheckScale(const float* packedScale, const float* refScale) {
    constexpr size_t BlkCount = (K + BlkLen - 1) / BlkLen;
    for (size_t n = 0; n < N; ++n) {
      for (size_t k = 0; k < BlkCount; ++k) {
        ASSERT_EQ(packedScale[n * BlkCount + k], refScale[n * BlkCount + k]) << " at n=" << n << " k=" << k;
      }
    }
  }
#else  // not MLAS_TARGET_ARM64 and not MLAS_TARGET_RISCV64 (e.g. x86)
  template <size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void PrepackB(const uint8_t* src, uint8_t* dst, float* blkUnsignedQuantAZeroPointCorrection) {
    MLAS_UNREFERENCED_PARAMETER(blkUnsignedQuantAZeroPointCorrection);

    constexpr size_t ldb = (K + BlkLen - 1) & (~(BlkLen - 1));
    size_t n = 0;
    for (; n + 4 <= N; n += 4) {
      size_t k = 0;
      for (; k + SubBlkLen <= ldb; k += SubBlkLen) {
        for (size_t i = 0; i < 4; ++i) {
          std::copy(src + (n + i) * ldb + k, src + (n + i) * ldb + k + SubBlkLen, dst + n * ldb + 4 * k + i * SubBlkLen);
        }
      }

      for (size_t kk = 0; kk + k + BlkLen <= ldb; kk += BlkLen) {
        for (size_t i = 0; i < 4; ++i) {
          std::copy(src + (n + i) * ldb + k + kk, src + (n + i) * ldb + k + kk + BlkLen, dst + n * ldb + 4 * k + 4 * kk + i * BlkLen);
        }
      }
    }

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Waggressive-loop-optimizations"
#endif
    for (; n < N; ++n) {
      std::copy(src + n * ldb, src + n * ldb + ldb, dst + n * ldb);
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
  }

  template <size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void PrepackBlkSumAndScale(const float* scale, const uint8_t* zp, float* packedScale, float* blkSum, float* blkUnsignedQuantAZeroPointCorrection) {
    MLAS_UNREFERENCED_PARAMETER(blkUnsignedQuantAZeroPointCorrection);

    constexpr size_t BlkCount = (K + BlkLen - 1) / BlkLen;
    constexpr size_t BlkPerSubBlk = SubBlkLen > BlkLen ? SubBlkLen / BlkLen : 1;

    size_t n = 0;
    for (; n + 4 <= N; n += 4) {
      size_t k = 0;
      for (; k + BlkPerSubBlk <= BlkCount; k += BlkPerSubBlk) {
        for (size_t i = 0; i < 4; ++i) {
          for (size_t j = 0; j < BlkPerSubBlk; ++j) {
            auto srcOffset = (n + i) * BlkCount + k + j;
            auto scaleDstOffset = n * BlkCount + 4 * k + i * BlkPerSubBlk + j;
            auto sumDstOffset = (((n + i) / 16) * BlkCount + k + j) * 16 + (n + i) % 16;

            auto vSum = -scale[srcOffset] * (zp ? static_cast<float>(zp[srcOffset]) : 128.f);

            packedScale[scaleDstOffset] = scale[srcOffset];
            blkSum[sumDstOffset] = vSum;
          }
        }
      }
      for (size_t kk = 0; k + kk < BlkCount; ++kk) {
        for (size_t i = 0; i < 4; ++i) {
          auto srcOffset = (n + i) * BlkCount + k + kk;
          auto scaleDstOffset = n * BlkCount + 4 * k + 4 * kk + i;
          auto sumDstOffset = (((n + i) / 16) * BlkCount + k + kk) * 16 + (n + i) % 16;

          auto vSum = -scale[srcOffset] * (zp ? static_cast<float>(zp[srcOffset]) : 128.f);

          packedScale[scaleDstOffset] = scale[srcOffset];
          blkSum[sumDstOffset] = vSum;
        }
      }
    }

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Waggressive-loop-optimizations"
#endif
    for (; n < N; ++n) {
      for (size_t k = 0; k < BlkCount; ++k) {
        auto srcOffset = n * BlkCount + k;
        auto scaleDstOffset = n * BlkCount + k;
        auto sumDstOffset = (((n) / 16) * BlkCount + k) * 16 + (n) % 16;

        auto vSum = -scale[srcOffset] * (zp ? static_cast<float>(zp[srcOffset]) : 128.f);

        packedScale[scaleDstOffset] = scale[srcOffset];
        blkSum[sumDstOffset] = vSum;
      }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
  }

  template <size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void CheckB(const uint8_t* packedB, const uint8_t* refB) {
    size_t ldb = (K + BlkLen - 1) & (~(BlkLen - 1));
    size_t n = 0, N4 = N & (~3), ldbSub = ldb & (~(SubBlkLen - 1));
    for (; n < N4; ++n) {
      size_t k = 0;
      for (; k < ldbSub && k < K; ++k) {
        size_t idx = (n & (~3)) * ldb + (k & (~(SubBlkLen - 1))) * 4 + (n & 3) * SubBlkLen + (k & (SubBlkLen - 1));
        ASSERT_EQ(packedB[idx], refB[idx])
            << " n " << n << " k " << k;
      }
      for (; k < K; ++k) {
        size_t idx = (n & (~3)) * ldb + (k & (~(BlkLen - 1))) * 4 + (n & 3) * BlkLen + (k & (BlkLen - 1));
        ASSERT_EQ(packedB[idx], refB[idx])
            << " n " << n << " k " << k;
      }
    }

    for (; n < N; ++n) {
      for (size_t k = 0; k < K; ++k) {
        ASSERT_EQ(packedB[n * ldb + k], refB[n * ldb + k])
            << " n " << n << " k " << k;
      }
    }
  }

  template <size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void CheckScale(const float* packedScale, const float* refScale) {
    size_t BlkCount = (K + BlkLen - 1) / BlkLen;
    size_t BlkPerSubBlk = SubBlkLen > BlkLen ? SubBlkLen / BlkLen : 1;
    size_t n = 0, N4 = N & (~3), BlkCountSub = BlkCount & (~(BlkPerSubBlk - 1));

    for (; n < N4; ++n) {
      size_t k = 0;
      for (; k < BlkCountSub; ++k) {
        size_t idx = (n & (~3)) * BlkCount + (k & (~(BlkPerSubBlk - 1))) * 4 + (n & 3) * BlkPerSubBlk + (k & (BlkPerSubBlk - 1));
        ASSERT_EQ(packedScale[idx], refScale[idx])
            << " n " << n << " k " << k;
      }
      for (; k < BlkCount; ++k) {
        size_t idx = (n & (~3)) * BlkCount + k * 4 + (n & 3);
        ASSERT_EQ(packedScale[idx], refScale[idx])
            << " n " << n << " k " << k;
      }
    }

    for (; n < N; ++n) {
      for (size_t k = 0; k < BlkCount; ++k) {
        ASSERT_EQ(packedScale[n * BlkCount + k], refScale[n * BlkCount + k])
            << " n " << n << " k " << k;
      }
    }
  }
#endif  // MLAS_TARGET_ARM64

  template <size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void CheckBlkSum(const float* packedBlkSum, const float* refBlkSum) {
    if (refBlkSum == nullptr) {
      return;
    }

    constexpr size_t BlkCount = (K + BlkLen - 1) / BlkLen;

    for (size_t n = 0; n < N; ++n) {
      for (size_t k = 0; k < BlkCount; ++k) {
#if defined(MLAS_TARGET_RISCV64)
        size_t idx = n * BlkCount + k;  // RVV dispatch stores block-sums in a plain [N][BlockCountK] layout
#else
        size_t idx = (((n) / 16) * BlkCount + k) * 16 + (n) % 16;
#endif
        ASSERT_EQ(packedBlkSum[idx], refBlkSum[idx])
            << " n " << n << " k " << k;
      }
    }
  }

  template <bool hasZp, size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void TestPrepack() {
    if (!MlasIsQNBitGemmAvailable(8, BlkLen, SQNBIT_CompInt8)) return;

    constexpr size_t Bits = 8;
    constexpr size_t BlkCount = (K + BlkLen - 1) / BlkLen;
    constexpr size_t Ldb = (((K + BlkLen - 1) & (~(BlkLen - 1))) * Bits + 7) / 8;
    constexpr size_t PackBCount = N * Ldb;
    constexpr size_t ScaleCount = BlkCount * N;
    const size_t BufferSize = MlasQNBitGemmPackQuantBDataSize(N, K, Bits, BlkLen, hasZp, SQNBIT_CompInt8, nullptr);
    const bool isQuantAUnsigned = GetMlasPlatform().ArmNeonIsQuantActivationsUnsigned;

    const auto* inputB = inputB_.GetFilledBuffer(PackBCount, [this](uint8_t* p, size_t t) {
      for (size_t i = 0; i < t; i++) {
        p[i] = static_cast<uint8_t>(this->distrib_u8_(this->gen_));
      }
    });

    const auto* inputScale = inputScale_.GetFilledBuffer(ScaleCount, [this](float* p, size_t t) {
      for (size_t i = 0; i < t; i++) {
        p[i] = this->distrib_f32_(this->gen_);
      }
    });

    const auto* inputZp = hasZp ? inputZp_.GetFilledBuffer(ScaleCount, [this](uint8_t* p, size_t t) {
      for (size_t i = 0; i < t; i++) {
        p[i] = static_cast<uint8_t>(this->distrib_u8_(this->gen_));
      }
    })
                                : nullptr;

    auto* packedBuffer = packedBuffer_.GetBuffer(BufferSize, true);
    auto* refB = refB_.GetBuffer(PackBCount, true);
    auto* refScale = refScale_.GetBuffer(ScaleCount, true);
    auto* refBlkSum = refBlkSum_.GetBuffer(((N + 15) & (~15)) * BlkCount, true);
    auto* refBlkUnsignedQuantAZeroPointCorrection = isQuantAUnsigned ? refBlkUnsignedQuantAZeroPointCorrection_.GetBuffer(((N + 15) & (~15)) * BlkCount, true) : nullptr;

    PackedQuantBDataStruct<float, 8> packedQuantB(packedBuffer, N, BlkCount, BlkLen, isQuantAUnsigned);

    // Models the packing calls from MatmulNBits operator - we will have 3 separate calls
    // for 3 different inputs in the Prepack() function
    // The first call prepacks the quantized weights (and accumulates necessary metadata for BlkUnsignedQuantAZeroPointCorrection).
    // The second call prepacks the scales.
    // The third call prepacks the zero points.

    // The inputScale and zero points will be ignored while prepacking the weights (if they are provided).
    MlasQNBitGemmPackQuantBData(
        N, K, Bits, BlkLen, MLAS_QNBIT_GEMM_COMPUTE_TYPE::SQNBIT_CompInt8, inputB, packedBuffer,
        inputScale, hasZp, inputZp, nullptr, nullptr);

    MlasQNBitGemmPackQuantBData(
        N, K, Bits, BlkLen, MLAS_QNBIT_GEMM_COMPUTE_TYPE::SQNBIT_CompInt8, nullptr, packedBuffer,
        inputScale, hasZp, nullptr, nullptr, nullptr);
    MlasQNBitGemmPackQuantBData(
        N, K, Bits, BlkLen, MLAS_QNBIT_GEMM_COMPUTE_TYPE::SQNBIT_CompInt8, nullptr, packedBuffer,
        nullptr, hasZp, inputZp, nullptr, nullptr);

    PrepackB<K, N, BlkLen, SubBlkLen>(inputB, refB, refBlkUnsignedQuantAZeroPointCorrection);
    PrepackBlkSumAndScale<K, N, BlkLen, SubBlkLen>(inputScale, inputZp, refScale, refBlkSum, refBlkUnsignedQuantAZeroPointCorrection);

    CheckB<K, N, BlkLen, SubBlkLen>(reinterpret_cast<const uint8_t*>(packedQuantB.PackedQuantBData), refB);
    CheckScale<K, N, BlkLen, SubBlkLen>(packedQuantB.PackedQuantBScale, refScale);
    CheckBlkSum<K, N, BlkLen, SubBlkLen>(packedQuantB.QuantBBlkSum, refBlkSum);
    CheckBlkSum<K, N, BlkLen, SubBlkLen>(packedQuantB.BlkUnsignedQuantAZeroPointCorrection, refBlkUnsignedQuantAZeroPointCorrection);
  }

 public:
  MlasSQ8BitPrepackTest()
      : seed_(19287), gen_(seed_), distrib_u8_(0, 255), distrib_f32_(-10.f, 10.f) {
  }

  static const char* GetTestSuiteName() {
    return "SQ8BitPrepack";
  }

  template <size_t K, size_t N, size_t BlkLen, size_t SubBlkLen>
  void Execute(void) {
    TestPrepack<false, K, N, BlkLen, SubBlkLen>();
    TestPrepack<true, K, N, BlkLen, SubBlkLen>();
  }

  void ExecuteShort(void) override {
    auto& platform = GetMlasPlatform();

    if (platform.Avx512Supported_) {
      Execute<1, 1, 16, 128>();
      Execute<1, 1, 32, 128>();
      Execute<1, 1, 64, 128>();
      Execute<1, 1, 128, 128>();
      Execute<1, 1, 256, 128>();

      Execute<16, 4, 16, 128>();
      Execute<32, 4, 16, 128>();
      Execute<64, 4, 16, 128>();
      Execute<128, 4, 16, 128>();

      Execute<15, 5, 16, 128>();
      Execute<15, 5, 32, 128>();
      Execute<15, 5, 64, 128>();
      Execute<15, 5, 128, 128>();
      Execute<15, 5, 256, 128>();

      Execute<17, 8, 16, 128>();
      Execute<17, 8, 32, 128>();
      Execute<17, 8, 64, 128>();
      Execute<17, 8, 128, 128>();
      Execute<17, 8, 256, 128>();

      Execute<256, 16, 16, 128>();
      Execute<257, 17, 32, 128>();
      Execute<255, 15, 64, 128>();
      Execute<256, 17, 128, 128>();
      Execute<257, 16, 256, 128>();
    } else {
      Execute<1, 1, 16, 64>();
      Execute<1, 1, 32, 64>();
      Execute<1, 1, 64, 64>();
      Execute<1, 1, 128, 64>();
      Execute<1, 1, 256, 64>();

      Execute<16, 4, 16, 64>();
      Execute<32, 8, 16, 64>();
      Execute<64, 12, 32, 64>();
      Execute<128, 16, 64, 64>();

      Execute<15, 3, 16, 64>();
      Execute<15, 4, 32, 64>();
      Execute<15, 5, 64, 64>();
      Execute<15, 6, 128, 64>();
      Execute<15, 7, 256, 64>();
      Execute<15, 8, 16, 64>();
      Execute<15, 9, 16, 64>();

      Execute<17, 3, 16, 64>();
      Execute<17, 4, 32, 64>();
      Execute<17, 5, 64, 64>();
      Execute<17, 6, 128, 64>();
      Execute<17, 7, 256, 64>();
      Execute<17, 8, 16, 64>();
      Execute<17, 9, 16, 64>();

      Execute<159, 16, 16, 64>();
      Execute<160, 17, 32, 64>();
      Execute<161, 15, 64, 64>();
      Execute<160, 17, 128, 64>();
      Execute<159, 16, 256, 64>();
      Execute<3072, 128, 16, 64>();
    }
  }
};

class MlasSQ8BitQuantAKernelTest : public MlasTestBase {
 private:
  unsigned int seed_;
  std::mt19937 gen_;  // mersenne_twister_engine seeded with rd()
  std::uniform_int_distribution<int> distrib_u8_;
  std::uniform_real_distribution<float> distrib_f32_;
  MatrixGuardBuffer<uint8_t> workspace_, refQuantA_;
  MatrixGuardBuffer<float> inputA_, refScale_, refBlkSum_;

  template <size_t M, size_t K, size_t BlkLen>
  void QuantA(const float* inputA, uint8_t* quantA, float* scalePtr, float* blkSum, bool quantAUnsigned) {
    constexpr size_t BlkCount = (K + BlkLen - 1) / BlkLen;
    constexpr size_t input_lda = K;

    constexpr size_t Bits = 8;
    constexpr size_t output_lda = (((K + BlkLen - 1) & (~(BlkLen - 1))) * Bits + 7) / 8;

    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < BlkCount; ++j) {
        float vAbsMax = 0.f;
        for (size_t k = 0; k < std::min(BlkLen, K - j * BlkLen); ++k) {
          size_t input_idx = i * input_lda + j * BlkLen + k;
          vAbsMax = std::max(vAbsMax, fabsf(inputA[input_idx]));
        }

        float scale = vAbsMax / 127.f;
        float invScale = vAbsMax == 0.f ? 0.f : 127.f / vAbsMax;
        scalePtr[i * BlkCount + j] = scale;

        float vSum = 0.f;
        for (size_t k = 0; k < BlkLen; ++k) {
          size_t input_idx = i * input_lda + j * BlkLen + k;
          size_t output_idx = i * output_lda + j * BlkLen + k;
          if (k < std::min(BlkLen, K - j * BlkLen)) {
            const auto input_val = inputA[input_idx];
            // Round to nearest, ties away from zero
            // float v = std::clamp(std::roundf(input_val * invScale), -128.f, 127.f);

            // Round to nearest, ties to even
            float v = std::clamp(std::nearbyint(input_val * invScale), -128.f, 127.f);

            if (quantAUnsigned) {
              quantA[output_idx] = static_cast<uint8_t>(v + 128.f);
              vSum += v + 128.f;
            } else {
              reinterpret_cast<int8_t*>(quantA)[output_idx] = static_cast<int8_t>(v);
              vSum += v;
            }
          } else {
            quantA[output_idx] = 0;
          }
        }
        blkSum[i * BlkCount + j] = vSum * scale;
      }
    }
  }

  template <size_t M, size_t K, size_t BlkLen>
  void CheckQuantA(const uint8_t* quantA, const uint8_t* refQuantA) {
    constexpr size_t lda = (K + BlkLen - 1) & (~(BlkLen - 1));
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < lda; ++j) {
        size_t idx = i * lda + j;
        ASSERT_EQ(quantA[idx], refQuantA[idx]) << " at i=" << i << " j=" << j;
      }
    }
  }

  template <size_t M, size_t K, size_t BlkLen>
  void CheckScale(const float* scale, const float* refScale) {
    constexpr size_t BlkCount = (K + BlkLen - 1) / BlkLen;
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < BlkCount; ++j) {
        size_t idx = i * BlkCount + j;
        ASSERT_EQ(scale[idx], refScale[idx]) << " at i=" << i << " j=" << j;
      }
    }
  }

  template <size_t M, size_t K, size_t BlkLen>
  void TestQuantA() {
    if (!MlasIsQNBitGemmAvailable(8, BlkLen, SQNBIT_CompInt8)) return;

    const auto* dispatch = GetMlasPlatform().QNBitGemmDispatch;
    constexpr size_t Bits = 8;
    constexpr size_t BlkCount = (K + BlkLen - 1) / BlkLen;
    constexpr size_t Lda = (((K + BlkLen - 1) & (~(BlkLen - 1))) * Bits + 7) / 8;
    constexpr size_t PackACount = M * Lda;
    constexpr size_t ScaleCount = M * BlkCount;
    const size_t BufferSize = MlasQNBitGemmBatchWorkspaceSize(M, 1, K, 1, Bits, BlkLen, true, SQNBIT_CompInt8, nullptr);
    const bool isQuantAUnsigned = GetMlasPlatform().ArmNeonIsQuantActivationsUnsigned;

    const auto* inputA = inputA_.GetFilledBuffer(M * K, [this](float* p, size_t t) {
      for (size_t i = 0; i < t; i++) {
        p[i] = this->distrib_f32_(this->gen_);
      }
    });

    auto* workspace = workspace_.GetBuffer(BufferSize, true);
    auto* refQuantA = refQuantA_.GetBuffer(PackACount, true);
    auto* refScale = refScale_.GetBuffer(ScaleCount, true);
    auto* refBlkSum = refBlkSum_.GetBuffer(ScaleCount, true);

    const size_t Alignment = dispatch->QNBitGemmPerGemmWorkspaceAlignment(BlkLen, SQNBIT_CompInt8);
    const uintptr_t WorkspaceAddress = reinterpret_cast<uintptr_t>(workspace);
    auto* quantAPtr = reinterpret_cast<std::byte*>((WorkspaceAddress + Alignment - 1) & (~(Alignment - 1)));
    auto* scaleAPtr = reinterpret_cast<float*>(quantAPtr + PackACount);
    auto* blkSumAPtr = scaleAPtr + ScaleCount;

    for (size_t i = 0; i < M; ++i) {
      dispatch->QuantizeARowComputeBlkSum_CompInt8(BlkLen, inputA + i * K, K, quantAPtr + i * Lda, scaleAPtr + i * BlkCount, blkSumAPtr + i * BlkCount);
    }

    QuantA<M, K, BlkLen>(inputA, refQuantA, refScale, refBlkSum, isQuantAUnsigned);
    CheckQuantA<M, K, BlkLen>(reinterpret_cast<uint8_t*>(quantAPtr), refQuantA);
    CheckScale<M, K, BlkLen>(scaleAPtr, refScale);
    CheckScale<M, K, BlkLen>(blkSumAPtr, refBlkSum);
  }

 public:
  MlasSQ8BitQuantAKernelTest()
      : seed_(19287), gen_(seed_), distrib_u8_(0, 255), distrib_f32_(-10.f, 10.f) {
  }

  static const char* GetTestSuiteName() {
    return "SQ8BitQuantA";
  }

  void ExecuteShort(void) override {
    TestQuantA<1, 16, 16>();
    TestQuantA<1, 1, 32>();
    TestQuantA<1, 1, 64>();
    TestQuantA<1, 1, 128>();
    TestQuantA<1, 1, 256>();

    TestQuantA<4, 16, 16>();
    TestQuantA<8, 32, 16>();
    TestQuantA<12, 64, 32>();
    TestQuantA<16, 128, 64>();

    TestQuantA<3, 15, 16>();
    TestQuantA<4, 15, 32>();
    TestQuantA<5, 15, 64>();
    TestQuantA<6, 15, 128>();
    TestQuantA<7, 15, 256>();
    TestQuantA<8, 15, 16>();
    TestQuantA<9, 15, 16>();

    TestQuantA<3, 17, 16>();
    TestQuantA<4, 17, 32>();
    TestQuantA<5, 17, 64>();
    TestQuantA<6, 17, 128>();
    TestQuantA<7, 17, 256>();
    TestQuantA<8, 17, 16>();
    TestQuantA<9, 17, 16>();

    TestQuantA<2, 159, 16>();
    TestQuantA<3, 159, 16>();
    TestQuantA<17, 160, 32>();
    TestQuantA<15, 161, 64>();
    TestQuantA<17, 160, 128>();
    TestQuantA<16, 159, 256>();

    TestQuantA<1, 3072, 16>();
#if defined(MLAS_TARGET_RISCV64)
    TestQuantARoundingModes();
#endif
  }

#if defined(MLAS_TARGET_RISCV64)
 private:
  void TestQuantARoundingModes() {
    const auto* dispatch = GetMlasPlatform().QNBitGemmDispatch;
    if (dispatch == nullptr ||
        (dispatch->QuantizeARow_CompInt8 == nullptr &&
         dispatch->QuantizeARowComputeBlkSum_CompInt8 == nullptr)) {
      return;
    }

    constexpr size_t BlkLen = 32;
    constexpr size_t CountK = 48;  // 1 full block + 1 partial tail block
    constexpr size_t BlkCount = (CountK + BlkLen - 1) / BlkLen;

    // Both blocks have amax = 127.0f (scale = 1.0f, inv_scale = 1.0f) and include
    // positive/negative half-integer ties plus non-tie fractions to expose any
    // dependence on the caller's dynamic floating-point rounding mode (frm).
    const std::array<float, CountK> inputA = {
        127.0f,  0.6f,  -0.6f,  1.4f,  -1.4f,  2.7f,  -2.7f,  0.5f,
        -0.5f,   1.5f,  -1.5f,  2.5f,  -2.5f,  3.5f,  -3.5f,  4.2f,
        -4.2f,   5.8f,  -5.8f,  6.1f,  -6.1f,  7.9f,  -7.9f,  0.25f,
        -0.25f,  10.5f, -10.5f, 11.5f, -11.5f, 12.3f, -12.3f, -127.0f,
        // partial tail block (16 elements, amax = 127.0f)
        127.0f,  0.5f,  -0.5f,  1.5f,  -1.5f,  2.5f,  -2.5f,  0.6f,
        -0.6f,   1.4f,  -1.4f,  2.7f,  -2.7f,  3.3f,  -3.3f,  -0.9f,
    };

    struct RoundingModeGuard {
      int saved_mode;
      RoundingModeGuard() : saved_mode(std::fegetround()) {}
      ~RoundingModeGuard() { std::fesetround(saved_mode); }
    } rounding_guard;

    ASSERT_EQ(0, std::fesetround(FE_TONEAREST));
    std::vector<uint8_t> refQuantA(BlkCount * BlkLen, 0);
    std::vector<float> refScale(BlkCount, 0.0f);
    std::vector<float> refBlkSum(BlkCount, 0.0f);
    QuantA<1, CountK, BlkLen>(inputA.data(), refQuantA.data(), refScale.data(), refBlkSum.data(), false);

    const std::array<int, 4> modes = {FE_TONEAREST, FE_TOWARDZERO, FE_DOWNWARD, FE_UPWARD};
    for (int mode : modes) {
      ASSERT_EQ(0, std::fesetround(mode)) << "mode=" << mode;

      if (dispatch->QuantizeARow_CompInt8 != nullptr) {
        std::vector<std::byte> quantARow(BlkCount * Q8BlkSize(BlkLen), std::byte{0x5A});
        dispatch->QuantizeARow_CompInt8(BlkLen, inputA.data(), CountK, quantARow.data());
        ASSERT_EQ(mode, std::fegetround()) << "QuantizeARow_CompInt8 modified frm";

        for (size_t b = 0; b < BlkCount; ++b) {
          const std::byte* blk = quantARow.data() + b * Q8BlkSize(BlkLen);
          ASSERT_EQ(Q8BlkScale(blk), refScale[b]) << "mode=" << mode << " blk=" << b;
          const int8_t* qd = Q8BlkData(blk);
          for (size_t i = 0; i < BlkLen; ++i) {
            ASSERT_EQ(qd[i], reinterpret_cast<const int8_t*>(refQuantA.data())[b * BlkLen + i])
                << "mode=" << mode << " blk=" << b << " i=" << i;
          }
        }
      }

      if (dispatch->QuantizeARowComputeBlkSum_CompInt8 != nullptr) {
        std::vector<std::byte> quantABlkSum(BlkCount * BlkLen, std::byte{0x5A});
        std::vector<float> scaleA(BlkCount, 0.0f);
        std::vector<float> blkSumA(BlkCount, 0.0f);
        dispatch->QuantizeARowComputeBlkSum_CompInt8(
            BlkLen, inputA.data(), CountK, quantABlkSum.data(), scaleA.data(), blkSumA.data());
        ASSERT_EQ(mode, std::fegetround()) << "QuantizeARowComputeBlkSum_CompInt8 modified frm";

        CheckQuantA<1, CountK, BlkLen>(reinterpret_cast<const uint8_t*>(quantABlkSum.data()), refQuantA.data());
        CheckScale<1, CountK, BlkLen>(scaleA.data(), refScale.data());
        CheckScale<1, CountK, BlkLen>(blkSumA.data(), refBlkSum.data());
      }
    }
  }
#endif
};

class MlasSQ8BitGemmKernelTest : public MlasTestBase {
 private:
  unsigned int seed_;
  std::mt19937 gen_;  // mersenne_twister_engine seeded with rd()
  std::uniform_real_distribution<float> distrib_f32_;
  MatrixGuardBuffer<uint8_t> packedBuffer_, workspace_, packedB_, Zp_;
  MatrixGuardBuffer<float> A_, B_, C_, ref_, bias_, scale_;

  bool FloatEqual(float v0, float v1, float rtol, float atol) {
    return std::abs(v0 - v1) <= std::abs(v1 * rtol) + atol;
  }

  void MatMul(const float* A, size_t lda, const float* B, const float* bias, float* C, size_t ldc,
              size_t m_size, size_t k_size, size_t n_size) {
    for (size_t m = 0; m < m_size; ++m) {
      for (size_t n = 0; n < n_size; ++n) {
        float accu = bias ? bias[n] : 0.0f;
        for (size_t k = 0; k < k_size; ++k) {
          float a = A[m * lda + k];
          float b = B[n * k_size + k];
          accu += a * b;
        }
        C[m * ldc + n] = accu;
      }
    }
  }

  void Check(const float* target, const float* ref, size_t ldc, float rtol, float atol,
             size_t m_size, size_t k_size, size_t n_size, size_t block_len) {
    for (size_t m = 0; m < m_size; ++m) {
      for (size_t n = 0; n < n_size; ++n) {
        size_t i = m * ldc + n;
        ASSERT_TRUE(FloatEqual(target[i], ref[i], rtol, atol))
            << " M " << m_size << " K " << k_size << " N " << n_size << " BlkLen " << block_len
            << " v0 " << target[i] << " v1 " << ref[i]
            << " m " << m << " n " << n;
      }
    }
  }

  void TestSQ8BitGemmKernel(bool has_bias, bool has_zp, size_t m_size, size_t k_size, size_t n_size,
                            size_t block_len, bool with_threadpool = false,
                            float rtol = 0.01f, float atol = 0.02f) {
    if (!MlasIsQNBitGemmAvailable(8, block_len, SQNBIT_CompInt8)) return;

    MLAS_THREADPOOL* threadpool = with_threadpool ? GetMlasThreadPool() : nullptr;

    const size_t BlkCount = (k_size + block_len - 1) / block_len;
    const size_t ldb = BlkCount * block_len;
    const size_t lda = ldb;
    const size_t ldc = (n_size + 15) & (~15);
    const auto* A = A_.GetFilledBuffer(m_size * lda, [this](float* p, size_t t) {
      for (size_t i = 0; i < t; i++) {
        p[i] = this->distrib_f32_(this->gen_);
      }
    });

    auto* B = B_.GetFilledBuffer(k_size * n_size, [this](float* p, size_t t) {
      for (size_t i = 0; i < t; i++) {
        p[i] = this->distrib_f32_(this->gen_);
      }
    });

    size_t q_data_size_in_bytes, q_scale_size, q_zp_size_in_bytes;
    const int block_size = static_cast<int>(block_len);
    const int rows = static_cast<int>(k_size);
    const int columns = static_cast<int>(n_size);
    MlasBlockwiseQuantizedBufferSizes<8>(block_size, true, rows, columns,
                                         q_data_size_in_bytes, q_scale_size, &q_zp_size_in_bytes);

    auto* inputB = packedB_.GetBuffer(q_data_size_in_bytes, true);
    auto* inputScale = scale_.GetBuffer(q_scale_size, true);
    auto* inputZp = has_zp ? Zp_.GetBuffer(q_zp_size_in_bytes, true) : nullptr;

    MlasQuantizeBlockwise<float, 8>(
        inputB,
        inputScale,
        inputZp,
        B,
        block_size,
        true,
        rows,
        columns,
        columns,
        nullptr);

    MlasDequantizeBlockwise<float, 8>(
        B,
        inputB,
        inputScale,
        inputZp,
        block_size,
        true,
        rows,
        columns,
        nullptr);

    size_t bufferSize =
        MlasQNBitGemmPackQuantBDataSize(n_size, k_size, 8, block_len, has_zp, SQNBIT_CompInt8, nullptr);
    auto* packedBuffer = packedBuffer_.GetBuffer(bufferSize, true);

    // Models the packing calls from MatmulNBits operator - we will have 3 separate calls
    // for 3 different inputs in the Prepack() function
    // The first call prepacks the quantized weights (and accumulates necessary metadata for BlkUnsignedQuantAZeroPointCorrection).
    // The second call prepacks the scales.
    // The third call prepacks the zero points.

    // The inputScale and zero points will be ignored while prepacking the weights (if they are provided).
    MlasQNBitGemmPackQuantBData(
        n_size, k_size, 8, block_len, MLAS_QNBIT_GEMM_COMPUTE_TYPE::SQNBIT_CompInt8, inputB, packedBuffer,
        inputScale, has_zp, inputZp, threadpool, nullptr);

    MlasQNBitGemmPackQuantBData(
        n_size, k_size, 8, block_len, MLAS_QNBIT_GEMM_COMPUTE_TYPE::SQNBIT_CompInt8, nullptr, packedBuffer,
        inputScale, has_zp, nullptr, threadpool, nullptr);
    MlasQNBitGemmPackQuantBData(
        n_size, k_size, 8, block_len, MLAS_QNBIT_GEMM_COMPUTE_TYPE::SQNBIT_CompInt8, nullptr, packedBuffer,
        nullptr, has_zp, inputZp, threadpool, nullptr);

    const bool isQuantAUnsigned = GetMlasPlatform().ArmNeonIsQuantActivationsUnsigned;
    PackedQuantBDataStruct<float, 8> packedQuantB(
        packedBuffer, n_size, BlkCount, block_len, isQuantAUnsigned);

    auto* C = C_.GetBuffer(m_size * ldc, true);
    auto* ref = ref_.GetBuffer(m_size * ldc, true);

    auto* bias = has_bias ? bias_.GetFilledBuffer(n_size, [](float* p, size_t t) {
      for (size_t i = 0; i < t; i++) {
        p[i] = (float)(5 + i);
      }
    })
                          : nullptr;

    const size_t workspace_size = MlasQNBitGemmBatchWorkspaceSize(
        m_size, n_size, k_size, 1, 8, block_len, has_zp, SQNBIT_CompInt8, nullptr);
    auto* workspace = workspace_.GetBuffer(workspace_size, true);

    MLAS_QNBIT_GEMM_DATA_PARAMS<float> data;
    data.A = A;
    data.lda = lda;
    data.QuantBDataWorkspace = packedBuffer;
    data.PackedQuantBData = packedQuantB.PackedQuantBData;
    data.QuantBScale = inputScale;
    data.QuantBZeroPoint = inputZp;
    data.Bias = bias;
    data.C = C;
    data.ldc = ldc;

    MlasQNBitGemmBatch(
        m_size, n_size, k_size, 1, 8, block_len, SQNBIT_CompInt8, &data, workspace, threadpool, nullptr);

    MatMul(A, lda, B, bias, ref, ldc, m_size, k_size, n_size);
    Check(C, ref, ldc, rtol, atol, m_size, k_size, n_size, block_len);
  }

 public:
  MlasSQ8BitGemmKernelTest()
      : seed_(1234), gen_(seed_), distrib_f32_(-0.25f, 0.25f) {
  }

  static const char* GetTestSuiteName() {
    return "SQ8BitGemmKernel";
  }

  template <size_t M, size_t K, size_t N, size_t BlkLen>
  void Execute(void) {
    TestSQ8BitGemmKernel(false, true, M, K, N, BlkLen);
    TestSQ8BitGemmKernel(true, true, M, K, N, BlkLen);

    TestSQ8BitGemmKernel(false, false, M, K, N, BlkLen);
    TestSQ8BitGemmKernel(true, false, M, K, N, BlkLen);
  }

  // B-packing chunk-boundary coverage: MLAS_PACK_BLKS_PER_CHUNK is 64, so the
  // subblock-count-based chunking in Q8PackQuantB (and the matching
  // Q8ComputePackBlkSum scale reordering) switches from a single chunk to
  // multiple chunks around 64 subblocks. K is chosen as an exact multiple of
  // BlkLen so BlockCountK lands exactly on SubBlkCountKTarget, exercising
  // values just below, at, and just above the boundary (and its second
  // occurrence), regardless of which SubBlkLen the active ISA path selects.
  // These K values (up to ~33K) are much larger than the pre-existing cases
  // in this suite (K <= 3072), so int8 per-block quantization noise on A
  // accumulates more; use a slightly wider (but still tight) tolerance than
  // the default so that this expected noise doesn't cause flaky failures.
  void ExecuteBoundarySetForBlkLen(size_t block_len) {
    constexpr float rtol = 0.015f;
    constexpr float atol = 0.03f;
    for (const size_t subblock_count_k : {63, 64, 65, 127, 128, 129}) {
      const size_t k_size = subblock_count_k * block_len;
      for (const bool with_threadpool : {false, true}) {
        for (const size_t n_size : {1, 3, 4, 5}) {
          TestSQ8BitGemmKernel(false, true, 1, k_size, n_size, block_len, with_threadpool, rtol, atol);
          TestSQ8BitGemmKernel(true, true, 1, k_size, n_size, block_len, with_threadpool, rtol, atol);
          TestSQ8BitGemmKernel(false, false, 1, k_size, n_size, block_len, with_threadpool, rtol, atol);
          TestSQ8BitGemmKernel(true, false, 1, k_size, n_size, block_len, with_threadpool, rtol, atol);
        }
      }
    }
  }

  void ExecuteShort(void) override {
    Execute<1, 16, 1, 16>();
    Execute<1, 1, 1, 16>();
    Execute<7, 2, 4, 16>();
    Execute<7, 128, 4, 16>();
    Execute<8, 497, 5, 16>();
    Execute<1, 3072, 128, 16>();
    Execute<2, 3072, 128, 16>();

    Execute<1, 1, 1, 32>();
    Execute<8, 33, 5, 32>();
    Execute<8, 513, 9, 32>();
    Execute<1, 3072, 128, 32>();
    Execute<2, 3072, 128, 32>();

    Execute<1, 1, 1, 64>();
    Execute<8, 497, 9, 64>();
    Execute<1, 3072, 128, 64>();
    Execute<2, 3072, 128, 64>();

    Execute<1, 1, 1, 128>();
    Execute<6, 255, 7, 128>();
    Execute<5, 257, 9, 128>();
    Execute<1, 3072, 128, 128>();
    Execute<2, 3072, 128, 128>();

    Execute<1, 1, 1, 256>();
    Execute<7, 255, 7, 256>();
    Execute<6, 257, 7, 256>();
    Execute<1, 3072, 128, 256>();
    Execute<2, 3072, 128, 256>();

    ExecuteBoundarySetForBlkLen(16);
    ExecuteBoundarySetForBlkLen(32);
    ExecuteBoundarySetForBlkLen(64);
    ExecuteBoundarySetForBlkLen(128);
    ExecuteBoundarySetForBlkLen(256);
  }
};

static UNUSED_VARIABLE bool added_to_main = AddTestRegister([](bool is_short_execute) {
  size_t count = 0;
  if (is_short_execute) {
    count += MlasDirectShortExecuteTests<MlasSQ8BitPrepackTest>::RegisterShortExecute();
    count += MlasDirectShortExecuteTests<MlasSQ8BitQuantAKernelTest>::RegisterShortExecute();
    count += MlasDirectShortExecuteTests<MlasSQ8BitGemmKernelTest>::RegisterShortExecute();
  }
  return count;
});
