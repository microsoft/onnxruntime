#include <numeric>
#include <vector>

#include "mlasi.h"

namespace {

// Classification of one [q_block, kv_block] tile of the additive mask.
enum MaskTileKind : uint8_t { MaskTileZero = 0, MaskTileMasked = 1, MaskTileMixed = 2 };

// Same predicate as the unfused CPU Attention kernel: only -inf and its lowest() sentinel remove a
// key, so skipping such keys is exact (their exp is 0) and finite biases are always applied.
inline bool
IsMaskedKey(float value)
{
    return value == -std::numeric_limits<float>::infinity() || value == std::numeric_limits<float>::lowest();
}

void
FlashAttentionWorker(
    const MlasFlashAttentionThreadedArgs* args,
    const uint8_t* mask_tile_kind,
    const uint8_t* row_fully_masked,
    std::ptrdiff_t thread_id
)
{
    ptrdiff_t q_block_size = static_cast<ptrdiff_t>(args->q_block_size);
    ptrdiff_t kv_block_size = static_cast<ptrdiff_t>(args->kv_block_size);
    ptrdiff_t batch_size = static_cast<ptrdiff_t>(args->batch_size);
    ptrdiff_t num_heads = static_cast<ptrdiff_t>(args->num_heads);
    ptrdiff_t q_sequence_length = static_cast<ptrdiff_t>(args->q_sequence_length);
    ptrdiff_t kv_sequence_length = static_cast<ptrdiff_t>(args->kv_sequence_length);
    ptrdiff_t qk_head_size = static_cast<ptrdiff_t>(args->qk_head_size);
    ptrdiff_t v_head_size = static_cast<ptrdiff_t>(args->v_head_size);
    float* buffer = args->buffer;
    ptrdiff_t buffer_size_per_thread = static_cast<ptrdiff_t>(args->buffer_size_per_thread);
    ptrdiff_t thread_count = static_cast<ptrdiff_t>(args->thread_count);
    const float* query = args->query;
    const float* key = args->key;
    const float* value = args->value;
    float* output = args->output;

#if defined(MLAS_TARGET_AMD64) || defined(MLAS_TARGET_LARCH64)
    auto&& mlas_platform = GetMlasPlatform();
#endif

    ptrdiff_t q_chunk_count = (q_sequence_length + (q_block_size - 1)) / q_block_size;
    ptrdiff_t kv_chunk_count = (kv_sequence_length + (kv_block_size - 1)) / kv_block_size;

    const bool packed = args->qkv_packed_bsnh;
    const size_t ldq = static_cast<size_t>(packed ? num_heads * qk_head_size : qk_head_size);
    const size_t ldk = ldq;
    const size_t ldv = static_cast<size_t>(packed ? num_heads * v_head_size : v_head_size);
    const float* mask = args->mask;

    ptrdiff_t task_start = 0;
    ptrdiff_t task_end = 0;
    ptrdiff_t total_task_count = batch_size * num_heads * q_chunk_count;
    ptrdiff_t quotient = total_task_count / thread_count;
    ptrdiff_t remainder = total_task_count % thread_count;
    if (thread_id < remainder) {
        task_start = (quotient + 1) * thread_id;
        task_end = task_start + quotient + 1;
    } else {
        task_start = quotient * thread_id + remainder;
        task_end = task_start + quotient;
    }

    for (ptrdiff_t task_index = task_start; task_index < task_end; ++task_index) {
        ptrdiff_t batch_idx = task_index;
        ptrdiff_t q_idx = (batch_idx % q_chunk_count) * q_block_size;
        batch_idx /= q_chunk_count;
        ptrdiff_t head_idx = batch_idx % num_heads;
        batch_idx /= num_heads;

        char* buffer_current_thread = reinterpret_cast<char*>(buffer) + thread_id * buffer_size_per_thread;
        float* l = reinterpret_cast<float*>(buffer_current_thread);
        float* m = l + q_block_size;
        for (ptrdiff_t t = 0; t < q_block_size; ++t) {
            m[t] = std::numeric_limits<float>::lowest();
        }
        float* intermediate = m + q_block_size;
        float* temp_output = intermediate + q_block_size * kv_block_size;
        float negmax = 0;
        bool first_tile = true;

        for (ptrdiff_t ir = 0; ir < kv_sequence_length; ir += kv_block_size) {
            const uint8_t tile_kind = (mask == nullptr) ? MaskTileZero
                                      : (mask_tile_kind == nullptr)
                                          ? MaskTileMixed
                                          : mask_tile_kind[(q_idx / q_block_size) * kv_chunk_count + ir / kv_block_size];
            if (tile_kind == MaskTileMasked) {
                continue;
            }
            /*
                S = Q[batch_idx, head_idx, q_idx:q_idx+q_block_size, :] * (K[batch_idx, head_idx, ir:ir+kv_block_size, :]).T
                old_m = m
                m = max(m, rowmax(S))
                diff = old_m - m
                S = exp(S - m)
                l = exp(diff) * l + rowsum(S)
                O = diag(exp(diff)) * O + S * V[batch_idx, head_idx, ir:ir+kv_block_size, :]
            */
            ptrdiff_t h = batch_idx * num_heads + head_idx;
            const float* inputQ = packed ? query + ((batch_idx * q_sequence_length + q_idx) * num_heads + head_idx) * qk_head_size
                                         : query + (h * q_sequence_length + q_idx) * qk_head_size;
            const float* inputK = packed ? key + ((batch_idx * kv_sequence_length + ir) * num_heads + head_idx) * qk_head_size
                                         : key + (h * kv_sequence_length + ir) * qk_head_size;
            const float* inputV = packed ? value + ((batch_idx * kv_sequence_length + ir) * num_heads + head_idx) * v_head_size
                                         : value + (h * kv_sequence_length + ir) * v_head_size;

            size_t row_size_q_capped = static_cast<size_t>(std::min(q_block_size, q_sequence_length - q_idx));
            size_t row_size_kv_capped = static_cast<size_t>(std::min(kv_block_size, kv_sequence_length - ir));

            MlasSgemmOperation(CBLAS_TRANSPOSE::CblasNoTrans,
                     CBLAS_TRANSPOSE::CblasTrans,
                     row_size_q_capped,
                     row_size_kv_capped,
                     static_cast<size_t>(qk_head_size),
                     args->scale,
                     inputQ,
                     ldq,
                     inputK,
                     ldk,
                     0.0f,
                     intermediate,
                     row_size_kv_capped);

            if (tile_kind == MaskTileMixed) {
                for (size_t irow = 0; irow < row_size_q_capped; ++irow) {
                    const float* mask_row = mask + (q_idx + irow) * kv_sequence_length + ir;
                    float* p = intermediate + irow * row_size_kv_capped;
                    for (size_t icol = 0; icol < row_size_kv_capped; ++icol) {
                        p[icol] += mask_row[icol];
                    }
                }
            }

            for (ptrdiff_t irow = 0; irow < static_cast<ptrdiff_t>(row_size_q_capped); ++irow) {
                float* p = intermediate + irow * row_size_kv_capped;

#if defined(MLAS_TARGET_AMD64) || defined(MLAS_TARGET_LARCH64)
                float rowmax = mlas_platform.ReduceMaximumF32Kernel(p, row_size_kv_capped);
#else
                float rowmax = MlasReduceMaximumF32Kernel(p, row_size_kv_capped);
#endif
                float m_diff = m[irow];
                m[irow] = std::max(m[irow], rowmax);  // new m
                negmax = -m[irow];
                m_diff -= m[irow];  // old - new (less than 0)

#if defined(MLAS_TARGET_AMD64)
                float rowsum = mlas_platform.ComputeSumExpF32Kernel(p, p, row_size_kv_capped, &negmax);
#else
                float rowsum = MlasComputeSumExpF32Kernel(p, p, row_size_kv_capped, &negmax);
#endif

                // Note: for the first tile, there is actually no need to calculate exp_diff
                if (!first_tile) {
                    float exp_diff = std::exp(m_diff);
                    l[irow] = exp_diff * l[irow] + rowsum;

                    for (ptrdiff_t icol = 0; icol < v_head_size; ++icol) {
                        temp_output[irow * v_head_size + icol] = exp_diff * temp_output[irow * v_head_size + icol];
                    }
                } else {
                    l[irow] = rowsum;
                    // When ir == 0, there is no need to scale the old result because it is zero.
                }
            }
            MlasSgemmOperation(CBLAS_TRANSPOSE::CblasNoTrans,
                     CBLAS_TRANSPOSE::CblasNoTrans,
                     row_size_q_capped,
                     static_cast<size_t>(v_head_size),
                     row_size_kv_capped,
                     1.0f,
                     intermediate,
                     row_size_kv_capped,
                     inputV,
                     ldv,
                     first_tile ? 0.0f : 1.0f,
                     temp_output,
                     static_cast<size_t>(v_head_size));
            first_tile = false;
        }

        float* output_row = output + ((batch_idx * q_sequence_length + q_idx) * num_heads + head_idx) * v_head_size;
        ptrdiff_t row_size_q_valid = std::min(q_block_size, q_sequence_length - q_idx);
        // TODO: leverage advanced instruction sets
        for (ptrdiff_t irow = 0; irow < row_size_q_valid; ++irow) {
            if (row_fully_masked != nullptr && row_fully_masked[q_idx + irow]) {
                // No key is allowed for this query: zero output, as in the unfused kernel.
                std::fill(output_row, output_row + v_head_size, 0.0f);
            } else {
                for (ptrdiff_t icol = 0; icol < v_head_size; ++icol) {
                    output_row[icol] = temp_output[irow * v_head_size + icol] / l[irow];
                }
            }
            output_row += num_heads * v_head_size;
        }
    }
}

}  // namespace

void
MlasFlashAttentionThreaded(
    void* argptr,
    std::ptrdiff_t thread_id
)
{
    FlashAttentionWorker(reinterpret_cast<MlasFlashAttentionThreadedArgs*>(argptr), nullptr, nullptr, thread_id);
}

void
MLASCALL
MlasFlashAttention(
    MlasFlashAttentionThreadedArgs* args,
    MLAS_THREADPOOL* ThreadPool
)
{
    std::vector<uint8_t> tile_kind;
    std::vector<uint8_t> row_fully_masked;
    if (args->mask != nullptr) {
        const size_t q_blocks = (static_cast<size_t>(args->q_sequence_length) + args->q_block_size - 1) / args->q_block_size;
        const size_t kv_blocks = (static_cast<size_t>(args->kv_sequence_length) + args->kv_block_size - 1) / args->kv_block_size;
        tile_kind.resize(q_blocks * kv_blocks);
        row_fully_masked.assign(static_cast<size_t>(args->q_sequence_length), 1);
        MlasTrySimpleParallel(ThreadPool, static_cast<std::ptrdiff_t>(q_blocks), [&](std::ptrdiff_t qb) {
            const size_t q0 = static_cast<size_t>(qb) * args->q_block_size;
            const size_t q1 = std::min(q0 + args->q_block_size, static_cast<size_t>(args->q_sequence_length));
            for (size_t kb = 0; kb < kv_blocks; ++kb) {
                const size_t k0 = kb * args->kv_block_size;
                const size_t k1 = std::min(k0 + args->kv_block_size, static_cast<size_t>(args->kv_sequence_length));
                bool all_zero = true;
                bool all_masked = true;
                for (size_t q = q0; q < q1; ++q) {
                    const float* row = args->mask + q * args->kv_sequence_length;
                    bool row_masked = true;
                    for (size_t k = k0; k < k1; ++k) {
                        all_zero = all_zero && row[k] == 0.0f;
                        row_masked = row_masked && IsMaskedKey(row[k]);
                    }
                    all_masked = all_masked && row_masked;
                    if (!row_masked) {
                        row_fully_masked[q] = 0;
                    }
                }
                tile_kind[qb * kv_blocks + kb] = all_zero ? MaskTileZero : all_masked ? MaskTileMasked : MaskTileMixed;
            }
        });
    }
    const uint8_t* kinds = tile_kind.empty() ? nullptr : tile_kind.data();
    const uint8_t* fully_masked = row_fully_masked.empty() ? nullptr : row_fully_masked.data();
    MlasTrySimpleParallel(ThreadPool, static_cast<std::ptrdiff_t>(args->thread_count), [&](std::ptrdiff_t tid) {
        FlashAttentionWorker(args, kinds, fully_masked, tid);
    });
}
