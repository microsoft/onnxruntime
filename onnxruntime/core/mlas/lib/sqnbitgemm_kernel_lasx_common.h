#pragma once
#include "core/common/safeint.h"
#include "qnbitgemm.h"
#include "sqnbitgemm_q8_block.h"

#include <lsxintrin.h>
#include <lasxintrin.h>


namespace {

#define LSX_SHUFFLE(z, y, x, w) (((z) << 6) | ((y) << 4) | ((x) << 2) | (w))


static MLAS_FORCEINLINE __m256
lasx_set1_s(const float a)
{
    __m256 r = __m256{a, a, a, a, a, a, a, a};
    return r;
}


#if defined(__loongarch_asx) && !defined(__loongarch_asx_sx_conv)

static MLAS_FORCEINLINE __m128i
__lasx_extract_128_lo(__m256i a)
{
    __m128i r;
    __asm__("" : "=f"(r) : "0"(a));
    return r;
}

static MLAS_FORCEINLINE __m128
__lasx_extract_128_lo_s(__m256 a)
{
    __m128 r;
    __asm__("" : "=f"(r) : "0"(a));
    return r;
}

static MLAS_FORCEINLINE __m256i
__lasx_insert_128_lo(__m256i a, __m128i b)
{
    __m256i bb;
    __asm__("" : "=f"(bb) : "0"(b));
    return __lasx_xvpermi_q(bb, a, 0x12);
}

static MLAS_FORCEINLINE __m256i
__lasx_cast_128(__m128i a)
{
    __m256i r;
    __asm__("" : "=f"(r) : "0"(a));
    return r;
}

static MLAS_FORCEINLINE __m256i
__lasx_concat_128(__m128i lo, __m128i hi)
{
    __m256i l;
    __m256i h;
    __asm__("" : "=f"(l) : "0"(lo));
    __asm__("" : "=f"(h) : "0"(hi));
    return __lasx_xvpermi_q(l, h, 0x02);
}

#endif


#define lasx_xvldrepl_q(addr, offset) (__extension__({  \
    __m128i v = __lsx_vld((addr), (offset));            \
    __lasx_concat_128(v, v);                            \
}))


static MLAS_FORCEINLINE __m256i
lasx_xvhadd_h(__m256i a, __m256i b)
{
    return __lasx_xvadd_h(__lasx_xvpickev_h(b, a), __lasx_xvpickod_h(b, a));
}


static MLAS_FORCEINLINE __m256i
lasx_xvhadd_w(__m256i a, __m256i b)
{
    return __lasx_xvadd_w(__lasx_xvpickev_w(b, a), __lasx_xvpickod_w(b, a));
}


} // namespace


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

        return static_cast<size_t>(PackedQuantBDataSize + ScaleSize + BlkSumSize);
    } else {
        return static_cast<size_t>(BlockCount * BlkDataSize);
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
    const size_t Iterations = N * BlockCountK;  // one iteration per block

    size_t SubBlkLen = (BlkLen == 16) ? 16 : (BlkLen == 32 ? 32 : 64);

    const size_t SubBlkDataSize = SubBlkLen / 2;
    const size_t SubBlkBytePairCount = SubBlkLen / 4;

    //
    // For SubBlkLen == 16, pack 16 4-bit values (8 bytes) at a time like this:
    //
    // src: | v0 v1 | v2 v3 | v4 v5 | v6 v7 | v8 v9 | vA vB | vC vD | vE vF |
    //   =>
    // dst: | v0 v8 | v1 v9 | v2 vA | v3 vB | v4 vC | v5 vD | v6 vE | v7 vF |
    //

    //
    // For SubBlkLen == 32, pack 32 4-bit values (16 bytes) at a time like this:
    //
    // src: | v0  v1  | v2  v3  | ... | v28 v29 | v30 v31 |
    //   =>
    // dst: | v0  v16 | v1  v17 | ... | v14 v30 | v15 v31 |
    //

    //
    // For SubBlkLen == 64, pack 32 4-bit values (16 bytes) at a time like this:
    //
    // src: | v0  v1  | v2  v3  | ... | v28 v29 | v30 v31 | v32 v33 | v34 v33 |
    //   =>
    // dst: | v0  v32 | v1  v33 | ... | v30 v62 | v31 v63 |
    //

    MlasTrySimpleParallel(
        ThreadPool, Iterations,
        [&](ptrdiff_t tid) {
            const size_t n = tid / BlockCountK;
            const size_t k_blk = tid % BlockCountK;

            const size_t data_offset = n * BlockCountK * BlkDataSize + k_blk * BlkDataSize;
            const std::byte* QuantBData = QuantBDataBegin + data_offset;
            std::byte* PackedQuantBData = PackedQuantBDataBegin + data_offset;

            for (size_t kk = 0; kk < BlkLen; kk += SubBlkLen) {
                for (size_t byte_pair_idx = 0; byte_pair_idx < SubBlkBytePairCount; ++byte_pair_idx) {
                    const std::byte src0 = QuantBData[byte_pair_idx];
                    const std::byte src1 = QuantBData[byte_pair_idx + SubBlkDataSize / 2];

                    std::byte& dst0 = PackedQuantBData[2 * byte_pair_idx];
                    std::byte& dst1 = PackedQuantBData[2 * byte_pair_idx + 1];

                    dst0 = (src0 & std::byte{0x0F}) | ((src1 & std::byte{0x0F}) << 4);
                    dst1 = (src0 >> 4) | ((src1 >> 4) << 4);
                }

                QuantBData += SubBlkDataSize;
                PackedQuantBData += SubBlkDataSize;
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
    
    // OPTIMIZATION: Coarser-grained parallelization for PackQuantB too
    const size_t ChunkSubBlks = MlasQNBitPackChunkSize(SubBlkCountK, N, ThreadPool);
    const size_t ChunkCount = MlasDivRoundup(SubBlkCountK, ChunkSubBlks);
    const size_t Iterations = N * ChunkCount;  // Reduced from N * SubBlkCountK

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
        ThreadPool, Iterations,
        [&](ptrdiff_t tid) {
            const size_t n = tid / ChunkCount;
            const size_t chunk_idx = tid % ChunkCount;
            const size_t k_subblk_start = chunk_idx * ChunkSubBlks;
            const size_t k_subblk_end = std::min(k_subblk_start + ChunkSubBlks, SubBlkCountK);
            
            // Process multiple subblocks in this chunk
            for (size_t k_subblk = k_subblk_start; k_subblk < k_subblk_end; ++k_subblk) {
                const size_t src_data_offset = n * BlockCountK * BlkDataSize + k_subblk * SubBlkDataSize;
                const std::byte* QuantBData = QuantBDataBegin + src_data_offset;

                size_t PackBytePairCount = SubBlkBytePairCount;
                size_t PackDataSize = SubBlkDataSize;

                auto pack_subblk = [](
                  const std::byte* QuantBData, std::byte* PackedQuantBData,
                  size_t pack_byte_pair_count, size_t pack_data_size) {
                for (size_t byte_pair_idx = 0; byte_pair_idx < pack_byte_pair_count; ++byte_pair_idx) {
                    const std::byte src0 = QuantBData[byte_pair_idx];
                    const std::byte src1 = QuantBData[byte_pair_idx + pack_data_size / 2];

                    std::byte& dst0 = PackedQuantBData[2 * byte_pair_idx];
                    std::byte& dst1 = PackedQuantBData[2 * byte_pair_idx + 1];

                    dst0 = (src0 & std::byte{0x0F}) | ((src1 & std::byte{0x0F}) << 4);
                    dst1 = (src0 >> 4) | ((src1 >> 4) << 4);
                } };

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

static void
ComputePackBlkSum(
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

    const size_t ZPCountK = QuantBZPBegin ? MlasDivRoundup(BlockCountK, 2) : 0;
    const int blks_per_sub = (BlkLen < SubBlkLen) ? (int)(SubBlkLen / BlkLen) : 0;
    
    // Coarser-grained parallelization: process chunks of K blocks together
    const size_t ChunkBlks = MlasQNBitPackChunkSize(BlockCountK, N, ThreadPool);
    const size_t ChunkCount = MlasDivRoundup(BlockCountK, ChunkBlks);
    const size_t TotalIterations = N * ChunkCount;
    
    MlasTrySimpleParallel(ThreadPool, TotalIterations, [&](ptrdiff_t tid) {
        const size_t n = tid / ChunkCount;
        const size_t chunk_idx = tid % ChunkCount;
        const size_t k_blk_start = chunk_idx * ChunkBlks;
        const size_t k_blk_end = std::min(k_blk_start + ChunkBlks, BlockCountK);
        
        // Pre-compute row-major index for BlockSum (width 16 matrix)
        const size_t blocksum_row_offset = (n / 16) * BlockCountK * 16;
        const size_t blocksum_col_offset = n % 16;
        
        // Process all K blocks in this chunk
        for (size_t k_blk = k_blk_start; k_blk < k_blk_end; ++k_blk) {
            const float QuantBScale = QuantBScaleBeginCopy[n * BlockCountK + k_blk];
            
            uint8_t zp = 8;
            if (QuantBZPBegin) {
                size_t src_zp_offset = ZPCountK * n + k_blk / 2;
                bool low_zp = k_blk % 2 == 0;
                const std::byte* QuantBZP = QuantBZPBegin + src_zp_offset;
                const std::byte low_mask{0X0F};
                zp = (uint8_t)(low_zp ? ((*QuantBZP) & low_mask) : ((*QuantBZP) >> 4));
            }

            // BlockSum write using pre-computed offsets
            const size_t dst_offset = blocksum_row_offset + k_blk * 16 + blocksum_col_offset;
            *(BlockSumBegin + dst_offset) = -QuantBScale * zp;
            
            if (BlkLen == 16) {  // TODO

            } else if (BlkLen >= SubBlkLen) {
                const size_t scale_dst_offset = GetContinueLayoutOffsetSubBlk(N, n, BlockCountK, k_blk);
                *(QuantBScaleBegin + scale_dst_offset) = QuantBScale;
            } else {
                size_t scale_dst_offset = GetContinueLayoutOffsetBlkInSubBlk(N, n, BlockCountK, k_blk, blks_per_sub);
                *(QuantBScaleBegin + scale_dst_offset) = QuantBScale;
            }
        }
    }
    );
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
        PackQuantB(QuantBDataBegin, PackedQuantB.PackedQuantBData, ThreadPool, N, BlockCountK, BlkLen, SubBlkLen);
    }

    if (QuantBScaleBegin) {
        std::copy(QuantBScaleBegin, QuantBScaleBegin + N * BlockCountK, PackedQuantB.PackedQuantBScale);
    }

    if ((QuantBScaleBegin && !HasZeroPoint) || QuantBZPBegin) {
        ComputePackBlkSum(BlkLen, SubBlkLen, N, PackedQuantB.PackedQuantBScale, QuantBZPBegin, PackedQuantB.QuantBBlkSum, ThreadPool, BlockCountK);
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
Q4BitBlkDequantBForSgemm_CompFp32_lasx(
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
SQ4BitGemmKernel_CompInt8_lasx(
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

/**
 * @brief Horizontally sum 4 vectors and store
 *        the results in the returned vector
 */
static MLAS_FORCEINLINE __m128
FoldAccumulators(const __m256& acc0, const __m256& acc1, const __m256& acc2, const __m256& acc3)
{
    __m256 acc_lo01 = (__m256)__lasx_xvilvl_w((__m256i)acc1, (__m256i)acc0);
    __m256 acc_hi01 = (__m256)__lasx_xvilvh_w((__m256i)acc1, (__m256i)acc0);
    __m256 acc_lo23 = (__m256)__lasx_xvilvl_w((__m256i)acc3, (__m256i)acc2);
    __m256 acc_hi23 = (__m256)__lasx_xvilvh_w((__m256i)acc3, (__m256i)acc2);

    __m256 acc_lo0123 = (__m256)__lasx_xvilvl_d((__m256i)acc_lo23, (__m256i)acc_lo01);
    __m256 acc_hi0123 = (__m256)__lasx_xvilvh_d((__m256i)acc_lo23, (__m256i)acc_lo01);
    acc_lo0123 = __lasx_xvfadd_s(acc_lo0123, acc_hi0123);
    acc_hi0123 = (__m256)__lasx_xvilvl_d((__m256i)acc_hi23, (__m256i)acc_hi01);
    acc_lo0123 = __lasx_xvfadd_s(acc_lo0123, acc_hi0123);
    acc_hi0123 = (__m256)__lasx_xvilvh_d((__m256i)acc_hi23, (__m256i)acc_hi01);
    acc_lo0123 = __lasx_xvfadd_s(acc_lo0123, acc_hi0123);

    __m128 acc_y = __lasx_extract_128_lo_s(
        __lasx_xvfadd_s(acc_lo0123, (__m256)__lasx_xvpermi_d((__m256i)acc_lo0123, 0x0e))
    );
    return acc_y;
}

static MLAS_FORCEINLINE float
hsum_float_8(const __m256 x)
{
    __m256 t128 = __lasx_xvfadd_s(x   , (__m256)__lasx_xvpermi_d((__m256i)x, 0x0E));
    __m256 t64  = __lasx_xvfadd_s(t128, (__m256)__lasx_xvilvh_d((__m256i)t128, (__m256i)t128));
    __m256 t32  = __lasx_xvfadd_s(t64 , (__m256)__lasx_xvshuf4i_w((__m256i)t64, 0xB1));
    return t32[0];
}

static MLAS_FORCEINLINE float
hmax_float_8(const __m256 x)
{
    __m256 t128 = __lasx_xvfmax_s(x   , (__m256)__lasx_xvpermi_d((__m256i)x, 0x0E));
    __m256 t64  = __lasx_xvfmax_s(t128, (__m256)__lasx_xvilvh_d((__m256i)t128, (__m256i)t128));
    __m256 t32  = __lasx_xvfmax_s(t64 , (__m256)__lasx_xvshuf4i_w((__m256i)t64, 0xB1));
    return t32[0];
}


static MLAS_FORCEINLINE __m128i
convert_2_ps_to_epi8(__m256 v0, __m256 v1)
{
    __m256i v0_8_epi32 = __lasx_xvftintrne_w_s(v0);
    __m256i v1_8_epi32 = __lasx_xvftintrne_w_s(v1);

    __m256i v0_16_epi16 = __lasx_xvssrarni_h_w(v1_8_epi32, v0_8_epi32, 0);
    v0_16_epi16 = __lasx_xvpermi_d(v0_16_epi16, 0xD8);
    __m256i v0_16_epi8 = __lasx_xvssrarni_b_h(__lasx_xvpermi_d(v0_16_epi16, 0x0E), v0_16_epi16, 0);
    return __lasx_extract_128_lo(v0_16_epi8);
}

// horizontally add 8 int32_t
static MLAS_FORCEINLINE int
hsum_8_epi32(const __m256i a_8_epi32)
{
    __m256i t128 = __lasx_xvadd_w(a_8_epi32, __lasx_xvpermi_d(a_8_epi32, 0x0E));
    __m256i t64 = __lasx_xvadd_w(t128, __lasx_xvilvh_d(t128, t128));
    __m256i t32 = __lasx_xvadd_w(t64, __lasx_xvshuf4i_w(t64, 0xB1));
    return __lasx_xvpickve2gr_w(t32, 0);
}

}  // namespace
