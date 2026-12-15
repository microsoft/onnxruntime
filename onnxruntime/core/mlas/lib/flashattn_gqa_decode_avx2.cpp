/*++

Copyright (c) Microsoft Corporation. All rights reserved.

Licensed under the MIT License.

Module Name:

    flashattn_gqa_decode_avx2.cpp

Abstract:

    AVX2/FMA3 single-token (decode) kernel for the FP32 GroupQueryAttention flash
    path.

    The baseline decode kernel runs one task per query head, so every key/value
    head is streamed from memory once per query head of its group (3x for 24/8
    heads, 4x for 8/2). At long contexts the KV cache does not fit in cache and
    decode becomes bandwidth bound on those repeated reads. This kernel runs one
    task per (batch, kv head, KV chunk) and computes every query head of the
    group in it, so each K and V row is read once per step. Chunks split the KV
    sequence when there are fewer (batch, kv head) pairs than threads; their
    partial results are merged with the usual online-softmax rescaling.

    The same kernel also reads an FP16 KV cache (F16C conversion on load), which
    halves the KV bytes streamed per step; queries, scores and outputs stay FP32.

--*/

#include "mlasi.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

constexpr ptrdiff_t kMinChunkTokens = 256;
constexpr ptrdiff_t kTileTokens = 32;  // V rows reused from L1 across the head_size blocks

MLAS_FORCEINLINE float
ReduceAddAvx2(__m256 v)
{
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

MLAS_FORCEINLINE __m256
LoadKv8(const float* p)
{
    return _mm256_loadu_ps(p);
}

MLAS_FORCEINLINE __m256
LoadKv8(const MLAS_FP16* p)
{
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

//
// One (batch, kv head, KV chunk) task: scores, chunk-local softmax statistics and the
// unnormalized output for the G query heads of the group.
//   m[g]    = max score over the chunk
//   l[g]    = sum exp(score - m[g])
//   out[g]  = sum exp(score - m[g]) * V[t]          (head_size floats)
//
template <int G, typename KvT>
void
DecodeGroupChunk(
    const float* const* q,  // G query rows
    const KvT* k,           // K rows of this chunk
    const KvT* v,           // V rows of this chunk
    ptrdiff_t n,            // rows in the chunk
    ptrdiff_t head_size,
    float scale,
    float* scores,          // G * n scratch
    float* m,
    float* l,
    float* out              // G * head_size
)
{
    for (ptrdiff_t t = 0; t < n; ++t) {
        const KvT* krow = k + t * head_size;
        __m256 acc[G];
        for (int g = 0; g < G; ++g) {
            acc[g] = _mm256_setzero_ps();
        }
        for (ptrdiff_t h = 0; h < head_size; h += 8) {
            const __m256 kv = LoadKv8(krow + h);
            for (int g = 0; g < G; ++g) {
                acc[g] = _mm256_fmadd_ps(_mm256_loadu_ps(q[g] + h), kv, acc[g]);
            }
        }
        for (int g = 0; g < G; ++g) {
            scores[g * n + t] = ReduceAddAvx2(acc[g]) * scale;
        }
    }

    auto&& platform = GetMlasPlatform();
    for (int g = 0; g < G; ++g) {
        float* row = scores + g * n;
        m[g] = platform.ReduceMaximumF32Kernel(row, static_cast<size_t>(n));
        float negmax = -m[g];
        l[g] = platform.ComputeSumExpF32Kernel(row, row, static_cast<size_t>(n), &negmax);
        std::fill(out + g * head_size, out + (g + 1) * head_size, 0.0f);
    }

    for (ptrdiff_t t0 = 0; t0 < n; t0 += kTileTokens) {
        const ptrdiff_t t1 = std::min(n, t0 + kTileTokens);
        for (ptrdiff_t h = 0; h < head_size; h += 8) {
            __m256 acc[G];
            for (int g = 0; g < G; ++g) {
                acc[g] = _mm256_loadu_ps(out + g * head_size + h);
            }
            for (ptrdiff_t t = t0; t < t1; ++t) {
                const __m256 vv = LoadKv8(v + t * head_size + h);
                for (int g = 0; g < G; ++g) {
                    acc[g] = _mm256_fmadd_ps(_mm256_broadcast_ss(scores + g * n + t), vv, acc[g]);
                }
            }
            for (int g = 0; g < G; ++g) {
                _mm256_storeu_ps(out + g * head_size + h, acc[g]);
            }
        }
    }
}

template <typename KvT>
using DecodeGroupChunkFn = void (*)(const float* const*, const KvT*, const KvT*, ptrdiff_t, ptrdiff_t, float,
                                    float*, float*, float*, float*);

template <typename KvT>
DecodeGroupChunkFn<KvT>
SelectDecodeGroupChunk(int group)
{
    switch (group) {
        case 1: return DecodeGroupChunk<1, KvT>;
        case 2: return DecodeGroupChunk<2, KvT>;
        case 3: return DecodeGroupChunk<3, KvT>;
        case 4: return DecodeGroupChunk<4, KvT>;
        case 5: return DecodeGroupChunk<5, KvT>;
        case 6: return DecodeGroupChunk<6, KvT>;
        case 7: return DecodeGroupChunk<7, KvT>;
        case 8: return DecodeGroupChunk<8, KvT>;
        default: return nullptr;
    }
}

template <typename KvT>
bool
DecodeGrouped(
    const MlasFlashAttentionGQAArgs* args,
    const KvT* k_cache,
    const KvT* v_cache,
    MLAS_THREADPOOL* ThreadPool
)
{
    const ptrdiff_t batch_size = args->batch_size;
    const ptrdiff_t num_heads = args->num_heads;
    const ptrdiff_t kv_num_heads = args->kv_num_heads;
    const ptrdiff_t head_size = args->head_size;
    const ptrdiff_t total_seqlen = args->total_seqlen;
    const int group = static_cast<int>(num_heads / kv_num_heads);
    const DecodeGroupChunkFn<KvT> kernel = SelectDecodeGroupChunk<KvT>(group);
    if (kernel == nullptr || args->attention_bias != nullptr || head_size % 8 != 0 || total_seqlen <= 0) {
        return false;
    }

    const ptrdiff_t window_start =
        (args->local_window_size >= 0 && total_seqlen > args->local_window_size)
            ? total_seqlen - args->local_window_size
            : 0;
    const ptrdiff_t visible = total_seqlen - window_start;

    const ptrdiff_t pairs = batch_size * kv_num_heads;
    const ptrdiff_t threads = std::max<ptrdiff_t>(args->thread_count, 1);
    // At least two tasks per thread so uneven memory bandwidth across cores evens out.
    ptrdiff_t chunks = std::max<ptrdiff_t>(1, (2 * threads + pairs - 1) / pairs);
    chunks = std::max<ptrdiff_t>(1, std::min(chunks, visible / kMinChunkTokens));
    const ptrdiff_t chunk_len = (visible + chunks - 1) / chunks;

    // Per task: m[G], l[G], out[G * head_size].
    const ptrdiff_t partial_stride = group * (2 + head_size);
    std::vector<float> partials(static_cast<size_t>(pairs * chunks * partial_stride));
    const size_t kv_head_stride = static_cast<size_t>(args->seqlen_present_kv) * static_cast<size_t>(head_size);

    MlasTrySimpleParallel(ThreadPool, pairs * chunks, [&](ptrdiff_t task) {
        const ptrdiff_t chunk = task % chunks;
        const ptrdiff_t pair = task / chunks;
        const ptrdiff_t batch_idx = pair / kv_num_heads;
        const ptrdiff_t kv_head = pair % kv_num_heads;
        const ptrdiff_t t0 = window_start + chunk * chunk_len;
        const ptrdiff_t t1 = std::min(total_seqlen, t0 + chunk_len);
        float* partial = partials.data() + task * partial_stride;
        float* m = partial;
        float* l = m + group;
        float* out = l + group;
        if (t1 <= t0) {
            std::fill(m, m + group, -std::numeric_limits<float>::infinity());
            std::fill(l, l + group + group * head_size, 0.0f);
            return;
        }

        const float* q[8];
        for (int g = 0; g < group; ++g) {
            q[g] = args->query + static_cast<size_t>(batch_idx) * args->q_batch_stride +
                   static_cast<size_t>(kv_head * group + g) * static_cast<size_t>(head_size);
        }
        const size_t kv_offset = (static_cast<size_t>(batch_idx) * static_cast<size_t>(kv_num_heads) +
                                  static_cast<size_t>(kv_head)) * kv_head_stride +
                                 static_cast<size_t>(t0) * static_cast<size_t>(head_size);

        thread_local std::vector<float> scores;
        scores.resize(static_cast<size_t>(group * (t1 - t0)));
        kernel(q, k_cache + kv_offset, v_cache + kv_offset, t1 - t0, head_size, args->scale,
               scores.data(), m, l, out);
    });

    // Merge the chunks of every query head and write [batch, 1, num_heads, head_size].
    MlasTrySimpleParallel(ThreadPool, pairs, [&](ptrdiff_t pair) {
        const ptrdiff_t batch_idx = pair / kv_num_heads;
        const ptrdiff_t kv_head = pair % kv_num_heads;
        for (int g = 0; g < group; ++g) {
            float global_max = -std::numeric_limits<float>::infinity();
            for (ptrdiff_t c = 0; c < chunks; ++c) {
                global_max = std::max(global_max, partials[(pair * chunks + c) * partial_stride + g]);
            }
            float* dst = args->output +
                         (static_cast<size_t>(batch_idx) * static_cast<size_t>(num_heads) +
                          static_cast<size_t>(kv_head * group + g)) * static_cast<size_t>(head_size);
            std::fill(dst, dst + head_size, 0.0f);
            float denom = 0.0f;
            for (ptrdiff_t c = 0; c < chunks; ++c) {
                const float* partial = partials.data() + (pair * chunks + c) * partial_stride;
                const float chunk_max = partial[g];
                if (chunk_max == -std::numeric_limits<float>::infinity()) {
                    continue;
                }
                const float w = std::exp(chunk_max - global_max);
                denom += w * partial[group + g];
                const float* out = partial + 2 * group + g * head_size;
                for (ptrdiff_t h = 0; h < head_size; ++h) {
                    dst[h] += w * out[h];
                }
            }
            const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
            for (ptrdiff_t h = 0; h < head_size; ++h) {
                dst[h] *= inv;
            }
        }
    });
    return true;
}

}  // namespace

bool
MlasGQADecodeGroupedAvx2(
    const MlasFlashAttentionGQAArgs* args,
    MLAS_THREADPOOL* ThreadPool
)
{
    return DecodeGrouped<float>(args, args->k_cache, args->v_cache, ThreadPool);
}

bool
MlasGQADecodeGroupedAvx2Fp16Kv(
    const MlasFlashAttentionGQAArgs* args,
    const MLAS_FP16* k_cache,
    const MLAS_FP16* v_cache,
    MLAS_THREADPOOL* ThreadPool
)
{
    return DecodeGrouped<MLAS_FP16>(args, k_cache, v_cache, ThreadPool);
}
