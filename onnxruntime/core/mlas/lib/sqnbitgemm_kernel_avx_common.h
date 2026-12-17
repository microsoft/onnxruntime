#pragma once
#include "core/common/safeint.h"
#include "qnbitgemm.h"
#include "sqnbitgemm_q8_block.h"

//
// Quantized B data packing function implementation.
//

// Chunk size for coarser-grained parallelization in packing functions
// Reduces scheduling overhead from millions of tiny iterations
constexpr size_t MLAS_PACK_BLKS_PER_CHUNK = 64;

// Minimum chunk size (in blocks/subblocks) below which we won't further split
// work, so we don't reintroduce the "millions of tiny iterations" scheduling
// overhead that MLAS_PACK_BLKS_PER_CHUNK was introduced to avoid.
constexpr size_t MLAS_PACK_MIN_BLKS_PER_CHUNK = 32;

// Below this N, rebalancing was measured to backfire: with so few independent
// "n" columns, forcing ChunkCount up to approach MaxThreads creates many tiny
// tasks whose thread-pool dispatch overhead dominates the (small) amount of
// real work, making packing *slower* than the fixed MLAS_PACK_BLKS_PER_CHUNK
// chunking. Benchmarks with 96 threads measured an approximately 9x slowdown
// for N=1. We therefore only rebalance for N at or above this threshold,
// preserving parallelism for narrow projection matrices while leaving smaller
// N and the already-tuned large-N path untouched.
constexpr size_t MLAS_PACK_REBALANCE_MIN_N = 32;

// Picks a chunk size (in units of blocks or subblocks, depending on caller) for
// the packing/scale-reorder parallelization in this file.
//
// MLAS_PACK_BLKS_PER_CHUNK works well when N is large enough to saturate the
// thread pool on its own (Iterations = N * ChunkCount), which is the case this
// chunking was tuned for. But for narrow N, a fixed 64-wide chunk can leave
// Iterations well below the number of available threads, idling most cores
// regardless of how large TotalUnits is.
//
// To avoid touching the (already tuned/benchmarked) large-N behavior, we only
// rebalance the chunk size when the fixed-size chunking would clearly
// underutilize the thread pool, i.e. when N * ChunkCount < MaxThreads, and
// only for N >= MLAS_PACK_REBALANCE_MIN_N (see comment above). In that case we
// shrink the chunk so that N * ChunkCount approaches MaxThreads, down to a
// floor of MLAS_PACK_MIN_BLKS_PER_CHUNK units per chunk.
inline size_t
MlasQNBitPackChunkSize(size_t TotalUnits, size_t N, MLAS_THREADPOOL* ThreadPool)
{
    size_t ChunkUnits = std::min(MLAS_PACK_BLKS_PER_CHUNK, TotalUnits);
    if (ChunkUnits == 0) {
        return ChunkUnits;
    }

    const size_t ChunkCount = MlasDivRoundup(TotalUnits, ChunkUnits);
    const ptrdiff_t MaxThreads = MlasGetMaximumThreadCount(ThreadPool);

    if (MaxThreads > 1 && N >= MLAS_PACK_REBALANCE_MIN_N &&
        N * ChunkCount < static_cast<size_t>(MaxThreads)) {
        const size_t DesiredChunks = std::max<size_t>(1, MlasDivRoundup(static_cast<size_t>(MaxThreads), N));
        ChunkUnits = std::max(MLAS_PACK_MIN_BLKS_PER_CHUNK, MlasDivRoundup(TotalUnits, DesiredChunks));
    }

    return ChunkUnits;
}

template <int BlkBitWidth>
static size_t
QNBitGemmPackQuantBDataSize(
    size_t N,
    size_t K,
    size_t BlkLen,
    bool /* HasZeroPoint */,
    MLAS_QNBIT_GEMM_COMPUTE_TYPE ComputeType,
    const MLAS_BACKEND_KERNEL_SELECTOR_CONFIG* /* BackendKernelSelectorConfig */
)
{
    const size_t BlockCountK = MlasDivRoundup(K, BlkLen);
    const size_t BlkDataSize = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen);
    const SafeInt<size_t> BlockCount = SafeInt<size_t>(N) * BlockCountK;
    if (ComputeType == SQNBIT_CompInt8) {
        SafeInt<size_t> PackedQuantBDataSize = BlockCount * BlkDataSize;
        const SafeInt<size_t> ScaleSize = BlockCount * sizeof(float);
        SafeInt<size_t> BlkSumSize = SafeInt<size_t>(MlasDivRoundup(N, 16)) * BlockCountK * 16 * sizeof(float);

        // avx512 requires alignment on a 64-byte boundary
        constexpr size_t PackedQuantBDataAlignment = 64;
        PackedQuantBDataSize += SafeInt<size_t>(PackedQuantBDataAlignment) - 1;
        constexpr size_t BlkSumAlignment = MlasQNBitQuantBBlkSumAlignment();
        BlkSumSize += SafeInt<size_t>(BlkSumAlignment) - 1;

        // Trailing 1-byte symmetric flag for 4-bit CompInt8 (see PackedQuantBDataStruct).
        const SafeInt<size_t> MetaSize = (BlkBitWidth == 4) ? sizeof(uint8_t) : 0;

        return static_cast<size_t>(PackedQuantBDataSize + ScaleSize + BlkSumSize + MetaSize);
    } else {
        return static_cast<size_t>(BlockCount * BlkDataSize);
    }
}

static inline void
PackQ4SubBlk(
    const std::byte* QuantBData,
    std::byte* PackedQuantBData,
    size_t pack_byte_pair_count,
    size_t pack_data_size)
{
    const size_t half_data_size = pack_data_size / 2;
    size_t byte_pair_idx = 0;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i mask_hi = _mm_set1_epi8(static_cast<char>(0xF0));
    for (; byte_pair_idx + 16 <= pack_byte_pair_count; byte_pair_idx += 16) {
        const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(QuantBData + byte_pair_idx));
        const __m128i s1 = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(QuantBData + byte_pair_idx + half_data_size));
        const __m128i d0 = _mm_or_si128(
            _mm_and_si128(s0, mask_lo),
            _mm_and_si128(_mm_slli_epi16(s1, 4), mask_hi));
        const __m128i d1 = _mm_or_si128(
            _mm_and_si128(_mm_srli_epi16(s0, 4), mask_lo),
            _mm_and_si128(s1, mask_hi));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(PackedQuantBData + 2 * byte_pair_idx),
            _mm_unpacklo_epi8(d0, d1));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(PackedQuantBData + 2 * byte_pair_idx + 16),
            _mm_unpackhi_epi8(d0, d1));
    }
    if (byte_pair_idx + 8 <= pack_byte_pair_count) {
        const __m128i s0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(QuantBData + byte_pair_idx));
        const __m128i s1 = _mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(QuantBData + byte_pair_idx + half_data_size));
        const __m128i d0 = _mm_or_si128(
            _mm_and_si128(s0, mask_lo),
            _mm_and_si128(_mm_slli_epi16(s1, 4), mask_hi));
        const __m128i d1 = _mm_or_si128(
            _mm_and_si128(_mm_srli_epi16(s0, 4), mask_lo),
            _mm_and_si128(s1, mask_hi));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(PackedQuantBData + 2 * byte_pair_idx),
            _mm_unpacklo_epi8(d0, d1));
        byte_pair_idx += 8;
    }
    for (; byte_pair_idx < pack_byte_pair_count; ++byte_pair_idx) {
        const std::byte src0 = QuantBData[byte_pair_idx];
        const std::byte src1 = QuantBData[byte_pair_idx + half_data_size];

        std::byte& dst0 = PackedQuantBData[2 * byte_pair_idx];
        std::byte& dst1 = PackedQuantBData[2 * byte_pair_idx + 1];

        dst0 = (src0 & std::byte{0x0F}) | ((src1 & std::byte{0x0F}) << 4);
        dst1 = (src0 >> 4) | ((src1 >> 4) << 4);
    }
}

static void
SQ4BitGemmPackQuantBData(
    size_t N,
    size_t K,
    size_t BlkLen,
    MLAS_QNBIT_GEMM_COMPUTE_TYPE /* ComputeType*/,
    const std::byte* QuantBDataBegin,
    std::byte* PackedQuantBDataBegin,
    MLAS_THREADPOOL* ThreadPool,
    const MLAS_BACKEND_KERNEL_SELECTOR_CONFIG* /*BackendKernelSelectorConfig*/
)
{
    constexpr size_t BlkBitWidth = 4;

    assert(BlkLen >= 16 && BlkLen % 16 == 0);

    const size_t BlockCountK = MlasDivRoundup(K, BlkLen);
    const size_t BlkDataSize = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen);
    if (N == 0 || BlockCountK == 0) {
        return;
    }

    size_t SubBlkLen = (BlkLen == 16) ? 16 : (BlkLen == 32 ? 32 : 64);

    const size_t SubBlkDataSize = SubBlkLen / 2;
    const size_t SubBlkBytePairCount = SubBlkLen / 4;

    const size_t NPanels = MlasDivRoundup(N, 16);
    MLAS_THREADPOOL* PackThreadPool = (NPanels >= 4 && N * BlockCountK * BlkDataSize >= 262144) ? ThreadPool : nullptr;

    MlasTrySimpleParallel(
        PackThreadPool, NPanels,
        [&](ptrdiff_t panel_idx) {
            const size_t n_start = static_cast<size_t>(panel_idx) * 16;
            const size_t n_end = std::min(n_start + 16, N);
            for (size_t n = n_start; n < n_end; ++n) {
                for (size_t k_blk = 0; k_blk < BlockCountK; ++k_blk) {
                    const size_t data_offset = n * BlockCountK * BlkDataSize + k_blk * BlkDataSize;
                    const std::byte* QuantBData = QuantBDataBegin + data_offset;
                    std::byte* PackedQuantBData = PackedQuantBDataBegin + data_offset;

                    for (size_t kk = 0; kk < BlkLen; kk += SubBlkLen) {
                        PackQ4SubBlk(QuantBData, PackedQuantBData, SubBlkBytePairCount, SubBlkDataSize);
                        QuantBData += SubBlkDataSize;
                        PackedQuantBData += SubBlkDataSize;
                    }
                }
            }
        }
    );
}

static size_t
GetContinueLayoutOffsetSubBlk(size_t N, const size_t n, const size_t SubOrBlkCountK, const size_t k_sub_or_blk)
{
    size_t T = n / 4, t = n % 4;
    bool te = T == N / 4;
    size_t scale_dst_offset = T * 4 * SubOrBlkCountK;
    if (te) {
        scale_dst_offset += t * SubOrBlkCountK + k_sub_or_blk;
    } else {
        scale_dst_offset += k_sub_or_blk * 4 + t;
    }
    return scale_dst_offset;
}

static size_t
GetContinueLayoutOffsetBlkInSubBlk(size_t N, const size_t n, const size_t BlockCountK, const size_t k_blk, const int blks_per_sub)
{
    size_t T = n / 4, t = n % 4, k_subblk = k_blk / blks_per_sub, b = k_blk % blks_per_sub;
    bool te = T == N / 4, be = k_subblk == BlockCountK / blks_per_sub;
    size_t scale_dst_offset = T * 4 * BlockCountK;
    if (te) {
        scale_dst_offset += t * BlockCountK + k_blk;
    } else {
        scale_dst_offset += k_subblk * blks_per_sub * 4;
        if (be) {
            scale_dst_offset += b * 4 + t;
        } else {
            scale_dst_offset += t * blks_per_sub + b;
        }
    }
    return scale_dst_offset;
}

static void
PackQuantB(
  const std::byte* QuantBDataBegin,
  std::byte* PackedQuantBDataBegin,
  MLAS_THREADPOOL* ThreadPool,
  const size_t N,
  const size_t BlockCountK,
  const size_t BlkLen,
  const size_t SubBlkLen)
{
    constexpr size_t BlkBitWidth = 4;
    const size_t BlkBytePairCount = BlkLen / 4;
    const size_t BlkDataSize = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen);

    const size_t SubBlkDataSize = SubBlkLen / 2;
    const size_t SubBlkBytePairCount = SubBlkLen / 4;
    const size_t SubBlkCountK = MlasDivRoundup(BlockCountK * BlkLen, SubBlkLen);
    if (N == 0 || SubBlkCountK == 0) {
        return;
    }
    
    // Parallelize over 16-column panels so threads write to strictly disjoint cache lines
    // (GetContinueLayoutOffset* groups 4 columns per tile, so 16-column panels never share lines).
    const size_t NPanels = MlasDivRoundup(N, 16);
    MLAS_THREADPOOL* PackThreadPool = (NPanels >= 4 && N * SubBlkCountK * SubBlkDataSize >= 262144) ? ThreadPool : nullptr;

    // for avx2
    // dst: | v0 v32 | v1 v33 | ... | v30 v62 | v31 v63 |
    // for the remaining blk, it shall be:
    // dst blklen32: | v0 v16 | v1 v17 | ... | v14 v30 | v15 v31 |
    // dst blklen16: | v0 v8 | v1 v9 | v2 v11 | v3 v12 | v4 v13 | v5 v14 | v6 v15 | v7 v16 |

    // for avx512
    // dst: | v0 v64 | v1 v65 | ... | v62 v126 | v63 v127 |
    // for the remaining blk, it shall be:
    // dst blklen64: | v0 v32 | v1 v33 | ... | v30 v62 | v31 v63 |
    // dst blklen32: | v0 v16 | v1 v17 | ... | v14 v30 | v15 v31 |
    // dst blklen16: | v0 v8 | v1 v9 | v2 v11 | v3 v12 | v4 v13 | v5 v14 | v6 v15 | v7 v16 |
    MlasTrySimpleParallel(
        PackThreadPool, NPanels,
        [&](ptrdiff_t panel_idx) {
            const size_t n_start = static_cast<size_t>(panel_idx) * 16;
            const size_t n_end = std::min(n_start + 16, N);
            for (size_t n = n_start; n < n_end; ++n) {
            for (size_t k_subblk = 0; k_subblk < SubBlkCountK; ++k_subblk) {
                const size_t src_data_offset = n * BlockCountK * BlkDataSize + k_subblk * SubBlkDataSize;
                const std::byte* QuantBData = QuantBDataBegin + src_data_offset;

                size_t PackBytePairCount = SubBlkBytePairCount;
                size_t PackDataSize = SubBlkDataSize;

                auto pack_subblk = PackQ4SubBlk;

                if (SubBlkLen > BlkLen && k_subblk == SubBlkCountK - 1 &&
                    SubBlkLen * SubBlkCountK > BlkLen * BlockCountK) {
                    // this is the last subblk of the column. check if it extends out of the
                    // BlockCountK. If it does, we shall pack per blocks so that can compute
                    // on each block instead of each subblk.
                    PackBytePairCount = BlkBytePairCount;
                    PackDataSize = BlkDataSize;
                    const size_t k_blks_remaining = BlockCountK - (SubBlkCountK - 1) * SubBlkLen / BlkLen;
                    for (size_t k = 0; k < k_blks_remaining; k++) {
                        const size_t k_blk = k_subblk * SubBlkLen / BlkLen + k;
                        if (BlkLen == 16) {
                          // not to do the compute order layout yet
                            std::byte* PackedQuantBData = PackedQuantBDataBegin + src_data_offset;
                            pack_subblk(QuantBData + k * BlkLen / 2, PackedQuantBData + k * BlkLen / 2, PackBytePairCount, PackDataSize);
                        } else if (BlkLen >= SubBlkLen) {
                            // shall not reach here with avx2
                            assert(SubBlkLen == 128);
                        } else {
                            int blks_per_sub = (int)(SubBlkLen / BlkLen);
                            const size_t dst_data_offset = GetContinueLayoutOffsetBlkInSubBlk(N, n, BlockCountK, k_blk, blks_per_sub);
                            std::byte* PackedQuantBData = PackedQuantBDataBegin + dst_data_offset * BlkLen / 2;
                            pack_subblk(QuantBData + k * BlkLen / 2, PackedQuantBData, PackBytePairCount, PackDataSize);
                        }
                    }
                } else {
                    if (BlkLen == 16) {
                        // not to do the compute order layout yet
                        std::byte* PackedQuantBData = PackedQuantBDataBegin + src_data_offset;
                        pack_subblk(QuantBData, PackedQuantBData, PackBytePairCount, PackDataSize);
                    } else if (BlkLen >= SubBlkLen) {
                        const size_t dst_data_offset = GetContinueLayoutOffsetSubBlk(N, n, SubBlkCountK, k_subblk);
                        std::byte* PackedQuantBData = PackedQuantBDataBegin + dst_data_offset * SubBlkDataSize;
                        pack_subblk(QuantBData, PackedQuantBData, PackBytePairCount, PackDataSize);
                    } else {
                        int blks_per_sub = (int)(SubBlkLen / BlkLen);
                        const size_t k_blk = k_subblk * blks_per_sub;
                        const size_t dst_data_offset = GetContinueLayoutOffsetBlkInSubBlk(N, n, BlockCountK, k_blk, blks_per_sub);
                        std::byte* PackedQuantBData = PackedQuantBDataBegin + dst_data_offset * BlkLen / 2;
                        pack_subblk(QuantBData, PackedQuantBData, PackBytePairCount, PackDataSize);
                    }
                }
            }
            }
        }
    );
}

static void
Q8PackQuantB(
  const std::byte* QuantBDataBegin,
  std::byte* PackedQuantBDataBegin,
  MLAS_THREADPOOL* ThreadPool,
  const size_t N,
  const size_t BlockCountK,
  const size_t BlkLen,
  const size_t SubBlkLen)
{
    constexpr size_t BlkBitWidth = 8;
    const size_t StrideN = BlockCountK * BlkLen;
    const size_t BlkSize = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, BlkLen);
    const size_t SubBlkSize = MlasQNBitBlkDataSizeInBytes(BlkBitWidth, SubBlkLen);
    const size_t SubBlkCountK = MlasDivRoundup(StrideN, SubBlkLen);
    const size_t RemainderBlockCountK = BlockCountK % (SubBlkLen > BlkLen ? SubBlkLen / BlkLen : 1);
    if (N == 0 || SubBlkCountK == 0) {
        return;
    }
    
    // OPTIMIZATION: Coarser-grained parallelization for Q8PackQuantB too
    const size_t ChunkSubBlks = MlasQNBitPackChunkSize(SubBlkCountK, N, ThreadPool);
    const size_t ChunkCount = MlasDivRoundup(SubBlkCountK, ChunkSubBlks);
    const size_t Iterations = N * ChunkCount;  // Reduced from N * SubBlkCountK

    // SubBlkLen rows x 4 columns pack together, then remainder BlkLen x 4 columns if SubBlkLen > BlkLen.
    // remainder columns keep the original order.
    // SubBlkLen >= 16 and is multiple of 16

    MlasTrySimpleParallel(
        ThreadPool, Iterations,
        [&](ptrdiff_t tid) {
            const size_t c = tid / ChunkCount;
            const size_t chunk_idx = tid % ChunkCount;
            const size_t c_4 = c & (~3), c_res = c & 3;
            const size_t r_subblk_start = chunk_idx * ChunkSubBlks;
            const size_t r_subblk_end = std::min(r_subblk_start + ChunkSubBlks, SubBlkCountK);
            
            // Process multiple subblocks in this chunk
            for (size_t r_subblk = r_subblk_start; r_subblk < r_subblk_end; ++r_subblk) {
                const std::byte* src = QuantBDataBegin + c * StrideN + r_subblk * SubBlkLen;

                if (c_4 + 4 <= N) { // full 4 cols
                    if (RemainderBlockCountK && r_subblk == SubBlkCountK - 1) { // remainder blocks
                        std::byte* dest =
                            PackedQuantBDataBegin + c_4 * StrideN + r_subblk * SubBlkSize * 4 + c_res * BlkSize;
                        for (size_t i = 0; i < RemainderBlockCountK; i++) {
                            std::copy(src, src + BlkSize, dest);
                            src += BlkSize;
                            dest += BlkSize * 4;
                        }
                    } else { // full subblock
                        std::byte* dest =
                            PackedQuantBDataBegin + c_4 * StrideN + r_subblk * SubBlkSize * 4 + c_res * SubBlkSize;
                        std::copy(src, src + SubBlkSize, dest);
                    }
                } else { // remainder cols
                    std::byte* dest =
                        PackedQuantBDataBegin + c * StrideN + r_subblk * SubBlkSize;
                    std::copy(src, src + std::min(SubBlkSize, StrideN - r_subblk * SubBlkSize), dest);
                }
            }
        }
    );
}

//#include <iostream>

static void
ComputePackBlkSum(
  size_t BlkLen,
  size_t SubBlkLen,
  size_t N,
  const float* SrcQuantBScaleBegin,
  float* DstQuantBScaleBegin,
  const std::byte* QuantBZPBegin,
  float* BlockSumBegin,
  MLAS_THREADPOOL* ThreadPool,
  const size_t BlockCountK)
{
    if (N == 0 || BlockCountK == 0) {
        return;
    }

    // Read directly from SrcQuantBScaleBegin on the single-shot path; preallocate one scratch
    // copy on the caller thread only for the staged null-scales (or in-place) path so worker
    // threads never allocate.
    std::vector<float> ScaleScratch;
    const float* ScaleReadPtr = SrcQuantBScaleBegin;
    if (ScaleReadPtr == nullptr || ScaleReadPtr == DstQuantBScaleBegin) {
        ScaleScratch.assign(DstQuantBScaleBegin, DstQuantBScaleBegin + N * BlockCountK);
        ScaleReadPtr = ScaleScratch.data();
    }

    const size_t ZPCountK = QuantBZPBegin ? MlasDivRoundup(BlockCountK, 2) : 0;
    const int blks_per_sub = (BlkLen < SubBlkLen) ? (int)(SubBlkLen / BlkLen) : 0;

    // Parallelize over 16-column panels so each thread owns disjoint 64-byte BlockSum cache lines
    // and disjoint QuantBScale tiles (no false sharing, no allocations inside worker threads).
    const size_t NPanels = MlasDivRoundup(N, 16);
    MLAS_THREADPOOL* PackThreadPool = (NPanels >= 4 && N * BlockCountK >= 16384) ? ThreadPool : nullptr;

    MlasTrySimpleParallel(PackThreadPool, NPanels, [&](ptrdiff_t panel_idx) {
        const size_t n_start = static_cast<size_t>(panel_idx) * 16;
        const size_t n_end = std::min(n_start + 16, N);
        const size_t panel_cols = n_end - n_start;
        const size_t blocksum_row_offset = static_cast<size_t>(panel_idx) * BlockCountK * 16;

        for (size_t local_col = 0; local_col < panel_cols; ++local_col) {
            const size_t n = n_start + local_col;
            const size_t blocksum_col_offset = local_col;
            const float* col_scales = ScaleReadPtr + n * BlockCountK;

            for (size_t k_blk = 0; k_blk < BlockCountK; ++k_blk) {
                const float QuantBScale = col_scales[k_blk];

                uint8_t zp = 8;
                if (QuantBZPBegin) {
                    size_t src_zp_offset = ZPCountK * n + k_blk / 2;
                    bool low_zp = k_blk % 2 == 0;
                    const std::byte* QuantBZP = QuantBZPBegin + src_zp_offset;
                    const std::byte low_mask{0X0F};
                    zp = (uint8_t)(low_zp ? ((*QuantBZP) & low_mask) : ((*QuantBZP) >> 4));
                }

                const size_t dst_offset = blocksum_row_offset + k_blk * 16 + blocksum_col_offset;
                *(BlockSumBegin + dst_offset) = -QuantBScale * zp;

                if (BlkLen == 16) {
                    *(DstQuantBScaleBegin + n * BlockCountK + k_blk) = QuantBScale;
                } else if (BlkLen >= SubBlkLen) {
                    const size_t scale_dst_offset = GetContinueLayoutOffsetSubBlk(N, n, BlockCountK, k_blk);
                    *(DstQuantBScaleBegin + scale_dst_offset) = QuantBScale;
                } else {
                    size_t scale_dst_offset = GetContinueLayoutOffsetBlkInSubBlk(N, n, BlockCountK, k_blk, blks_per_sub);
                    *(DstQuantBScaleBegin + scale_dst_offset) = QuantBScale;
                }
            }
        }
    });
}

static void
Q8ComputePackBlkSum(
  size_t BlkLen,
  size_t SubBlkLen,
  size_t N,
  float* QuantBScaleBegin,
  const std::byte* QuantBZPBegin,
  float* BlockSumBegin,
  MLAS_THREADPOOL* ThreadPool,
  const size_t BlockCountK)
{
    if (N == 0 || BlockCountK == 0) {
        return;
    }

    std::vector<float> QuantBScaleBeginCopy(N * BlockCountK);
    std::copy(QuantBScaleBegin, QuantBScaleBegin + N * BlockCountK, QuantBScaleBeginCopy.begin());

    const int blks_per_sub = (BlkLen < SubBlkLen) ? (int)(SubBlkLen / BlkLen) : 0;
    const size_t sub_blk_count_k = (blks_per_sub > 0) ? MlasDivRoundup(BlockCountK, blks_per_sub) : 0;
    const size_t remainder_blk = (blks_per_sub > 0) ? (BlockCountK % blks_per_sub) : 0;

    // Coarser-grained parallelization: process chunks of K blocks together
    const size_t ChunkBlks = MlasQNBitPackChunkSize(BlockCountK, N, ThreadPool);
    const size_t ChunkCount = MlasDivRoundup(BlockCountK, ChunkBlks);
    const size_t TotalIterations = N * ChunkCount;
    
    MlasTrySimpleParallel(ThreadPool, TotalIterations, [&](ptrdiff_t tid) {
        const size_t n = tid / ChunkCount;
        const size_t chunk_idx = tid % ChunkCount;
        const size_t k_blk_start = chunk_idx * ChunkBlks;
        const size_t k_blk_end = std::min(k_blk_start + ChunkBlks, BlockCountK);
        
        // Pre-compute n-dependent values
        const size_t n_4 = n & (~3);
        const size_t n_res = n & 3;
        const size_t blocksum_row_offset = (n / 16) * BlockCountK * 16;
        const size_t blocksum_col_offset = n % 16;
        
        // Process all K blocks in this chunk
        for (size_t k_blk = k_blk_start; k_blk < k_blk_end; ++k_blk) {
            const float QuantBScale = QuantBScaleBeginCopy[n * BlockCountK + k_blk];
            uint8_t zp = 128;
            if (QuantBZPBegin) {
                const std::byte* QuantBZP = QuantBZPBegin + n * BlockCountK + k_blk;
                zp = (uint8_t)(*QuantBZP);
            }

            // BlockSum write using pre-computed offsets
            const size_t dst_offset = blocksum_row_offset + k_blk * 16 + blocksum_col_offset;
            *(BlockSumBegin + dst_offset) = -QuantBScale * zp;

            // re-arrange scale to the same order as packed data
            if (n_4 + 4 > N) {
                *(QuantBScaleBegin + n * BlockCountK + k_blk) = QuantBScale;
            } else if (BlkLen >= SubBlkLen) {
                *(QuantBScaleBegin + n_4 * BlockCountK + k_blk * 4 + n_res) = QuantBScale;
            } else {
                size_t k_subblk = k_blk / blks_per_sub;
                size_t k_blk_res = k_blk % blks_per_sub;
                size_t dest_offset;

                if (remainder_blk && k_subblk == sub_blk_count_k - 1) { // remainder blocks
                    dest_offset = n_4 * BlockCountK + k_blk * 4 + n_res;
                } else { // full subblock
                    dest_offset = n_4 * BlockCountK + k_subblk * blks_per_sub * 4 + n_res * blks_per_sub + k_blk_res;
                }

                *(QuantBScaleBegin + dest_offset) = QuantBScale;
            }
        }
    });
}

inline void
PackQuantBDataAndBlkSum(
    size_t N,
    size_t BlockCountK,
    size_t BlkLen,
    size_t SubBlkLen,
    const std::byte* QuantBDataBegin,
    const float* QuantBScaleBegin,
    bool HasZeroPoint,
    const std::byte* QuantBZPBegin,
    PackedQuantBDataStruct<float, 4>& PackedQuantB,
    MLAS_THREADPOOL* ThreadPool
)
{
    if (QuantBDataBegin) {
        if (PackedQuantB.PackedQuantBSymmetricFlag != nullptr) {
            *PackedQuantB.PackedQuantBSymmetricFlag = 0;
        }
        PackQuantB(QuantBDataBegin, PackedQuantB.PackedQuantBData, ThreadPool, N, BlockCountK, BlkLen, SubBlkLen);
    }

    if ((QuantBScaleBegin && !HasZeroPoint) || QuantBZPBegin) {
        if (PackedQuantB.PackedQuantBSymmetricFlag != nullptr) {
            *PackedQuantB.PackedQuantBSymmetricFlag = (QuantBZPBegin == nullptr && !HasZeroPoint) ? 1 : 0;
        }
        ComputePackBlkSum(BlkLen, SubBlkLen, N, QuantBScaleBegin, PackedQuantB.PackedQuantBScale, QuantBZPBegin, PackedQuantB.QuantBBlkSum, ThreadPool, BlockCountK);
    } else if (QuantBScaleBegin) {
        if (PackedQuantB.PackedQuantBSymmetricFlag != nullptr && HasZeroPoint) {
            *PackedQuantB.PackedQuantBSymmetricFlag = 0;
        }
        std::copy(QuantBScaleBegin, QuantBScaleBegin + N * BlockCountK, PackedQuantB.PackedQuantBScale);
    }
}

inline void
Q8PackQuantBDataAndBlkSum(
    size_t N,
    size_t BlockCountK,
    size_t BlkLen,
    size_t SubBlkLen,
    const std::byte* QuantBDataBegin,
    const float* QuantBScaleBegin,
    bool HasZeroPoint,
    const std::byte* QuantBZPBegin,
    PackedQuantBDataStruct<float, 8>& PackedQuantB,
    MLAS_THREADPOOL* ThreadPool
)
{
    if (QuantBDataBegin) {
        Q8PackQuantB(QuantBDataBegin, PackedQuantB.PackedQuantBData, ThreadPool, N, BlockCountK, BlkLen, SubBlkLen);
    }

    if (QuantBScaleBegin) {
        std::copy(QuantBScaleBegin, QuantBScaleBegin + N * BlockCountK, PackedQuantB.PackedQuantBScale);
    }

    if ((QuantBScaleBegin && !HasZeroPoint) || QuantBZPBegin) {
        Q8ComputePackBlkSum(BlkLen, SubBlkLen, N, PackedQuantB.PackedQuantBScale, QuantBZPBegin, PackedQuantB.QuantBBlkSum, ThreadPool, BlockCountK);
    }
}

//
// Workspace size calculation function implementation.
//

static size_t
QNBitGemmPerGemmWorkspaceSize(
    size_t M,
    size_t N,
    size_t K,
    size_t BlkLen,
    bool /* HasZeroPoint */,
    MLAS_QNBIT_GEMM_COMPUTE_TYPE ComputeType,
    size_t /* BlkBitWidth */,
    const MLAS_BACKEND_KERNEL_SELECTOR_CONFIG* /* BackendKernelSelectorConfig */
)
{
    MLAS_UNREFERENCED_PARAMETER(N);

    switch(ComputeType) {
        case SQNBIT_CompInt8: {
            // workspace buffer is used for block quantization of A to int8
            const size_t BlockCountK = MlasDivRoundup(K, BlkLen);
            // QuantData + Scale + BlkSum
            const size_t PerGemmWorkspaceSize = M * BlockCountK * (Q8BlkSize(BlkLen) + sizeof(float));
            return PerGemmWorkspaceSize;
        }
        default: {
            return 0;
        }
    }
}

static size_t
QNBitGemmPerGemmWorkspaceAlignment(
    size_t BlkLen,
    MLAS_QNBIT_GEMM_COMPUTE_TYPE ComputeType
)
{
    MLAS_UNREFERENCED_PARAMETER(BlkLen);

    switch (ComputeType) {
        case SQNBIT_CompInt8: {
            return Q8BlkAlignment();
        }
        default: {
            return 1;
        }
    }
}

void
Q4BitBlkDequantBForSgemm_CompFp32_avx2(
    const size_t BlkLen,
    float* FpData,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    const size_t CountN,
    const size_t CountK,
    const size_t BlockStrideQuantB
);

size_t
SQ4BitGemmKernel_CompInt8_avx2(
    size_t BlkLen,
    const std::byte* QuantA,
    const std::byte* QuantBData,
    const float* QuantBScale,
    const std::byte* QuantBZeroPoint,
    float* C,
    size_t CountM,
    size_t CountN,
    size_t CountK,
    size_t BlockCountK,
    size_t ldc,
    const float* Bias
);

//
// General helpers.
//

namespace
{

template <typename IterationFn, size_t... Indices>
MLAS_FORCEINLINE void
UnrolledLoopIterations(IterationFn&& f, std::index_sequence<Indices...> /* indices */)
{
    (f(Indices), ...);
}

template <size_t N, typename IterationFn>
MLAS_FORCEINLINE void
UnrolledLoop(IterationFn&& f)
{
    UnrolledLoopIterations(std::forward<IterationFn>(f), std::make_index_sequence<N>());
}

// this function is used to dot product 2 pairs of 32 epi8s. it is used with Int8 precision
// and blklen >= 64. In this case, 64 of 4b weights are filled with one load.
static MLAS_FORCEINLINE __m256
dot_quad_avx512vnni(
    const __m256i bv0_32_epi8, const __m256i bv1_32_epi8, const __m256i av0_32_epi8, const __m256i av1_32_epi8
)
{
    const __m256i zero = _mm256_setzero_si256();
    __m256i sum_8_epi32 = _mm256_dpbusd_epi32(zero, _mm256_sign_epi8(bv0_32_epi8, bv0_32_epi8), _mm256_sign_epi8(av0_32_epi8, bv0_32_epi8));
    sum_8_epi32 = _mm256_dpbusd_epi32(sum_8_epi32, _mm256_sign_epi8(bv1_32_epi8, bv1_32_epi8), _mm256_sign_epi8(av1_32_epi8, bv1_32_epi8));
    return _mm256_cvtepi32_ps(sum_8_epi32);
}

static MLAS_FORCEINLINE __m256
dot_quad_avx2(
    const __m256i b0, const __m256i b1, const __m256i a0, const __m256i a1
)
{
    // Perform multiplication and create 16-bit values
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i sum_epi16 = _mm256_maddubs_epi16(_mm256_sign_epi8(b0, b0), _mm256_sign_epi8(a0, b0));
    __m256i summed_pair_epi32 = _mm256_madd_epi16(ones, sum_epi16);

    sum_epi16 = _mm256_maddubs_epi16(_mm256_sign_epi8(b1, b1), _mm256_sign_epi8(a1, b1));
    summed_pair_epi32 = _mm256_add_epi32(_mm256_madd_epi16(ones, sum_epi16), summed_pair_epi32);
    return _mm256_cvtepi32_ps(summed_pair_epi32);
}

// TODO: refactor load_and_mul_sum_s8_quads_with_zp_avx512vnni, load_and_mul_sum_s8_quads_with_zp_avx2
// and accumulate_mul_sum_avx512vnni, accumulate_mul_sum_avx2
static MLAS_FORCEINLINE void
load_and_mul_sum_s8_quads_with_zp_avx512vnni(
    const __m256i av_0_epi8, const __m128i* QuantBDataPtr, const __m128i low_mask, const __m256i zero, const int8_t zp, const __m256 scale0, __m256& acc0
)
{
    // load B
    // | v0  v16 | v1  v17 | ... | v14 v30 | v15 v31 |
    // | v32 v48 | v33 v49 | ... | v46 v62 | v47 v63 |
    const __m128i bv_packed0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(QuantBDataPtr));

    // supprisingly this code that works with __m128i is 2-3% faster than the blobk below with __m256i
    // to unpack bv_packed0. Also passing in low_mask is faster than creating it here by 2%.
    // const __m128i low_mask = _mm_set1_epi8(15);
    const __m128i bv_lo0 = _mm_and_si128(bv_packed0, low_mask);                     // 0, 1, 2, 3,...
    const __m128i bv_hi0 = _mm_and_si128(_mm_srli_epi16(bv_packed0, 4), low_mask);  // 16, 17, 18, 19,...
    __m256i bv_0_epi8 = _mm256_set_m128i(bv_hi0, bv_lo0);

    //__m256i bv_0_epi8 = _mm256_set_m128i(_mm_srli_epi16(bv_packed0, 4), bv_packed0);
    // const __m256i low_mask = _mm256_set1_epi8(15);
    // bv_0_epi8 = _mm256_and_si256(low_mask, bv_0_epi8);

    const __m256i bzp0 = _mm256_set1_epi8(zp);
    bv_0_epi8 = _mm256_sub_epi8(bv_0_epi8, bzp0);
    // quantized dot product
    __m256i dot_0_epi32 = _mm256_dpbusd_epi32(
        zero, _mm256_sign_epi8(bv_0_epi8, bv_0_epi8), _mm256_sign_epi8(av_0_epi8, bv_0_epi8)
    );
    const __m256 sum_ps = _mm256_cvtepi32_ps(dot_0_epi32);
    acc0 = _mm256_fmadd_ps(sum_ps, scale0, acc0);
}

static MLAS_FORCEINLINE void
load_and_mul_sum_s8_quads_with_zp_avx2(
    const __m256i av_0_epi8, const __m128i* QuantBDataPtr, const __m128i low_mask, const __m256i, const int8_t zp, const __m256 scale0, __m256& acc0
)
{
    // load B
    // | v0  v16 | v1  v17 | ... | v14 v30 | v15 v31 |
    // | v32 v48 | v33 v49 | ... | v46 v62 | v47 v63 |
    const __m128i bv_packed0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(QuantBDataPtr));

    // supprisingly this code that works with __m128i is 2-3% faster than the blobk below with __m256i
    // to unpack bv_packed0. Also passing in low_mask is faster than creating it here by 2%.
    // const __m128i low_mask = _mm_set1_epi8(15);
    const __m128i bv_lo0 = _mm_and_si128(bv_packed0, low_mask);                     // 0, 1, 2, 3,...
    const __m128i bv_hi0 = _mm_and_si128(_mm_srli_epi16(bv_packed0, 4), low_mask);  // 16, 17, 18, 19,...
    __m256i bv_0_epi8 = _mm256_set_m128i(bv_hi0, bv_lo0);

    //__m256i bv_0_epi8 = _mm256_set_m128i(_mm_srli_epi16(bv_packed0, 4), bv_packed0);
    // const __m256i low_mask = _mm256_set1_epi8(15);
    // bv_0_epi8 = _mm256_and_si256(low_mask, bv_0_epi8);

    const __m256i bzp0 = _mm256_set1_epi8(zp);
    bv_0_epi8 = _mm256_sub_epi8(bv_0_epi8, bzp0);
    // quantized dot product
    __m256i dot_16_epi16 = _mm256_maddubs_epi16(
        _mm256_sign_epi8(bv_0_epi8, bv_0_epi8), _mm256_sign_epi8(av_0_epi8, bv_0_epi8)
    );
    __m256i sum_8_epi32 = _mm256_madd_epi16(_mm256_set1_epi16(1), dot_16_epi16);
    const __m256 sum_ps = _mm256_cvtepi32_ps(sum_8_epi32);
    acc0 = _mm256_fmadd_ps(sum_ps, scale0, acc0);
}

template <bool HasZeroPoint>
void MLAS_FORCEINLINE
get_2_zps(const std::byte* QuantBZeroPointPtr, int8_t& zp0, int8_t& zp1)
{
    if constexpr (HasZeroPoint) {
        zp0 = std::to_integer<int8_t>((*QuantBZeroPointPtr) & std::byte{0x0F});
        zp1 = std::to_integer<int8_t>((*QuantBZeroPointPtr) >> 4);
    } else {
        zp0 = 8;
        zp1 = 8;
        (void)QuantBZeroPointPtr;
    }
}

template <bool HasZeroPoint>
int8_t MLAS_FORCEINLINE
get_zp(bool is_lower_half_byte_zp, const std::byte* QuantBZeroPointPtr)
{
    if constexpr (!HasZeroPoint) {
        // Suppress unused variable warnings
        (void)QuantBZeroPointPtr;
    }

    if constexpr (HasZeroPoint) {
        return is_lower_half_byte_zp ? std::to_integer<int8_t>((*QuantBZeroPointPtr) & std::byte{0x0F}) : std::to_integer<int8_t>((*QuantBZeroPointPtr) >> 4);
    } else {
        return 8;
    }
}

// this function load and unpack 32 4b weights (packed for BlkLen32) and dot product it with 32
// epi8 input. dot products are accumulated into acc0.
// This function is called for Int8 precision with BlkLen = 32.
template <bool HasZeroPoint>
using AccumulateFunctionType = void (*)(
    const __m256i, const __m128i*, const __m128i, const __m256i, const std::byte*, bool, const float, __m256&
);

template <bool HasZeroPoint>
static MLAS_FORCEINLINE void
accumulate_mul_sum_avx512vnni(
    const __m256i av_0_epi8, const __m128i* QuantBDataPtr, const __m128i low_mask, const __m256i zero, const std::byte* QuantBZeroPointPtr, bool is_lower_half_byte_zp, const float combined_scale, __m256& acc0
)
{
    const __m256 scale0 = _mm256_set1_ps(combined_scale);
    const int8_t zp = get_zp<HasZeroPoint>(is_lower_half_byte_zp, QuantBZeroPointPtr);
    load_and_mul_sum_s8_quads_with_zp_avx512vnni(
        av_0_epi8, reinterpret_cast<const __m128i*>(QuantBDataPtr),
        low_mask, zero,
        zp, scale0, acc0
    );
}

template <bool HasZeroPoint>
static MLAS_FORCEINLINE void
accumulate_mul_sum_avx2(
    const __m256i av_0_epi8, const __m128i* QuantBDataPtr, const __m128i low_mask, const __m256i zero, const std::byte* QuantBZeroPointPtr, bool is_lower_half_byte_zp, const float combined_scale, __m256& acc0
)
{
    const __m256 scale0 = _mm256_set1_ps(combined_scale);
    const int8_t zp = get_zp<HasZeroPoint>(is_lower_half_byte_zp, QuantBZeroPointPtr);
    load_and_mul_sum_s8_quads_with_zp_avx2(
        av_0_epi8, reinterpret_cast<const __m128i*>(QuantBDataPtr),
        low_mask, zero,
        zp, scale0, acc0
    );
}

/**
 * @brief Horizontally sum 4 vectors and store
 *        the results in the returned vector
 */
static MLAS_FORCEINLINE __m128
FoldAccumulators(const __m256& acc0, const __m256& acc1, const __m256& acc2, const __m256& acc3)
{
    __m256 acc_lo01 = _mm256_unpacklo_ps(acc0, acc1);
    __m256 acc_hi01 = _mm256_unpackhi_ps(acc0, acc1);
    __m256 acc_lo23 = _mm256_unpacklo_ps(acc2, acc3);
    __m256 acc_hi23 = _mm256_unpackhi_ps(acc2, acc3);

    __m256 acc_lo0123 = _mm256_castpd_ps(
        _mm256_unpacklo_pd(_mm256_castps_pd(acc_lo01), _mm256_castps_pd(acc_lo23))
    );
    __m256 acc_hi0123 = _mm256_castpd_ps(
        _mm256_unpackhi_pd(_mm256_castps_pd(acc_lo01), _mm256_castps_pd(acc_lo23))
    );
    acc_lo0123 = _mm256_add_ps(acc_lo0123, acc_hi0123);
    acc_hi0123 = _mm256_castpd_ps(
        _mm256_unpacklo_pd(_mm256_castps_pd(acc_hi01), _mm256_castps_pd(acc_hi23))
    );
    acc_lo0123 = _mm256_add_ps(acc_lo0123, acc_hi0123);
    acc_hi0123 = _mm256_castpd_ps(
        _mm256_unpackhi_pd(_mm256_castps_pd(acc_hi01), _mm256_castps_pd(acc_hi23))
    );
    acc_lo0123 = _mm256_add_ps(acc_lo0123, acc_hi0123);

    __m128 acc_y =
        _mm_add_ps(_mm256_extractf128_ps(acc_lo0123, 0), _mm256_extractf128_ps(acc_lo0123, 1));
    return acc_y;
}

static MLAS_FORCEINLINE float
hsum_float_8(const __m256 x)
{
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

/**
 * @brief Horizontally sum 4 vectors and store
 *        the results in the returned vector
 */
static MLAS_FORCEINLINE __m128
FoldAccumulators(const __m512& acc0, const __m512& acc1, const __m512& acc2, const __m512& acc3)
{
    __m512 acc_lo01 = _mm512_unpacklo_ps(acc0, acc1);
    __m512 acc_hi01 = _mm512_unpackhi_ps(acc0, acc1);
    __m512 acc_lo23 = _mm512_unpacklo_ps(acc2, acc3);
    __m512 acc_hi23 = _mm512_unpackhi_ps(acc2, acc3);

    __m512 acc_lo0123 = _mm512_castpd_ps(
        _mm512_unpacklo_pd(_mm512_castps_pd(acc_lo01), _mm512_castps_pd(acc_lo23))
    );
    __m512 acc_hi0123 = _mm512_castpd_ps(
        _mm512_unpackhi_pd(_mm512_castps_pd(acc_lo01), _mm512_castps_pd(acc_lo23))
    );
    acc_lo0123 = _mm512_add_ps(acc_lo0123, acc_hi0123);
    acc_hi0123 = _mm512_castpd_ps(
        _mm512_unpacklo_pd(_mm512_castps_pd(acc_hi01), _mm512_castps_pd(acc_hi23))
    );
    acc_lo0123 = _mm512_add_ps(acc_lo0123, acc_hi0123);
    acc_hi0123 = _mm512_castpd_ps(
        _mm512_unpackhi_pd(_mm512_castps_pd(acc_hi01), _mm512_castps_pd(acc_hi23))
    );
    acc_lo0123 = _mm512_add_ps(acc_lo0123, acc_hi0123);

    __m256 acc_y =
        _mm256_add_ps(_mm512_extractf32x8_ps(acc_lo0123, 0), _mm512_extractf32x8_ps(acc_lo0123, 1));
    return _mm_add_ps(_mm256_extractf32x4_ps(acc_y, 0), _mm256_extractf32x4_ps(acc_y, 1));
}

static MLAS_FORCEINLINE __m128i
convert_2_ps_to_epi8(__m256 v0, __m256 v1)
{
    __m256i v0_8_epi32 = _mm256_cvtps_epi32(v0);
    __m256i v1_8_epi32 = _mm256_cvtps_epi32(v1);

    __m128i v0_8_epi16 = _mm_packs_epi32(_mm256_extractf128_si256(v0_8_epi32, 0), _mm256_extractf128_si256(v0_8_epi32, 1));
    __m128i v1_8_epi16 = _mm_packs_epi32(_mm256_extractf128_si256(v1_8_epi32, 0), _mm256_extractf128_si256(v1_8_epi32, 1));

    return _mm_packs_epi16(v0_8_epi16, v1_8_epi16);
}

// horizontally add 8 int32_t
static MLAS_FORCEINLINE int
hsum_8_epi32(const __m256i a_8_epi32)
{
    const __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(a_8_epi32), _mm256_extractf128_si256(a_8_epi32, 1));
    const __m128i hi64 = _mm_unpackhi_epi64(sum128, sum128);
    const __m128i sum64 = _mm_add_epi32(hi64, sum128);
    const __m128i hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(2, 3, 0, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}
}  // namespace
