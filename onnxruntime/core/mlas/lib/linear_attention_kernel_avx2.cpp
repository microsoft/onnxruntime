/*++

Copyright (c) Microsoft Corporation. All rights reserved.

Licensed under the MIT License.

Module Name:

    linear_attention_kernel_avx2.cpp

Abstract:

    This module implements the AVX2/FMA3 linear (recurrent) attention kernel.

    It is the 256-bit port of linear_attention_kernel_avx512f.cpp and uses the
    same two-pass fusion of decay, retrieval, rank-1 update and readout. With
    dec[i] = exp(g_t[i]) (or 1 when the rule has no decay), k'[i] = dec[i]*k[i]
    and q'_g[i] = dec[i]*q_g[i]:

        retrieved[j] = sum_i (k'[i] * S_old[i,j])
        upd[j]       = beta * (v[j] - retrieved[j])     (= v[j] with no beta)
        S_new[i,j]   = dec[i] * S_old[i,j] + k[i] * upd[j]
        o_g[j]       = scale * ( sum_i (q'_g[i] * S_old[i,j]) + (q_g . k) * upd[j] )

    Pass 1 reads one column panel of S_old and accumulates `retrieved` and
    every head's readout; pass 2 rewrites the panel in place while it is still
    in L1. Without this kernel, AVX2-only processors run the portable kernel,
    which walks S four to six times per token and issues SGEMM calls for the
    M=1 / K=1 products.

    AVX2 has no embedded broadcast, so the per-row weights take a register.
    With 16 YMM registers the panel width is NLANE * 8 floats, sized so the
    NLANE * (1 + NOUT) accumulators, NLANE loads and the broadcast fit.

    This reassociates the floating-point sums relative to the portable kernel,
    so results agree to tolerance rather than bit-exactly.

--*/

#include "linear_attention.h"

#include <immintrin.h>
#include <cmath>

//
// With decay, the kernels hold the pre-weighted vectors on the stack, which is
// what bounds KHeadSize. NOUT <= 8 puts the worst case at 9 * 256 * 4 = 9 KB.
//
constexpr size_t MlasLinearAttentionAvx2MaxKHeadSize = 256;

namespace {

MLAS_FORCEINLINE
float
ReduceAddAvx2(
    __m256 v
)
{
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

//
// NOUT query heads share this state (NOUT == 1 for MHA and inverse GQA).
// Templated on NOUT and NLANE so the accumulators have compile-time indices
// and stay in registers.
//
// Requires d_k % 8 == 0, d_k <= 256, d_v % (NLANE * 8) == 0.
//
template <int NOUT, int NLANE, bool HAS_DECAY>
MLAS_FORCEINLINE
void
FusedTokenAvx2(
    float* __restrict S,
    size_t d_k,
    size_t d_v,
    const float* __restrict decvec,
    const float* __restrict kt,
    const float* __restrict vt,
    const float* __restrict q_base,
    float* __restrict o_base,
    float scale,
    float beta_val,
    bool needs_beta,
    bool needs_retrieval
)
{
    constexpr size_t MaxK = MlasLinearAttentionAvx2MaxKHeadSize;
    constexpr size_t PW = NLANE * 8;  // panel width in floats

    //
    // Staging for the decay-weighted vectors, sized away without decay: the
    // kernel then reads the query rows and kt directly and copies nothing.
    //
    float wkv_buf[HAS_DECAY ? MaxK : 1];
    float wqv_buf[HAS_DECAY ? NOUT * MaxK : 1];

    const float* wqv[NOUT];
    const float* __restrict wkv = kt;

    for (int g = 0; g < NOUT; ++g) {
        const float* __restrict qg = q_base + static_cast<size_t>(g) * d_k;
        if constexpr (HAS_DECAY) {
            float* __restrict wq = wqv_buf + static_cast<size_t>(g) * MaxK;
            for (size_t i = 0; i < d_k; ++i) {
                wq[i] = decvec[i] * qg[i];
            }
            wqv[g] = wq;
        } else {
            wqv[g] = qg;
        }
    }

    if constexpr (HAS_DECAY) {
        if (needs_retrieval) {
            for (size_t i = 0; i < d_k; ++i) {
                wkv_buf[i] = decvec[i] * kt[i];
            }
            wkv = wkv_buf;
        }
    }

    float qk[NOUT];
    for (int g = 0; g < NOUT; ++g) {
        const float* __restrict qg = q_base + static_cast<size_t>(g) * d_k;
        __m256 acc = _mm256_setzero_ps();
        for (size_t i = 0; i < d_k; i += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(qg + i), _mm256_loadu_ps(kt + i), acc);
        }
        qk[g] = ReduceAddAvx2(acc);
    }

    const __m256 sc = _mm256_set1_ps(scale);
    const __m256 bb = _mm256_set1_ps(beta_val);

    for (size_t j0 = 0; j0 < d_v; j0 += PW) {
        __m256 r[NLANE];
        __m256 a[NOUT][NLANE];
        for (int l = 0; l < NLANE; ++l) {
            r[l] = _mm256_setzero_ps();
        }
        for (int g = 0; g < NOUT; ++g) {
            for (int l = 0; l < NLANE; ++l) {
                a[g][l] = _mm256_setzero_ps();
            }
        }

        for (size_t i = 0; i < d_k; ++i) {
            const float* __restrict Si = S + i * d_v + j0;
            __m256 s[NLANE];
            for (int l = 0; l < NLANE; ++l) {
                s[l] = _mm256_loadu_ps(Si + l * 8);
            }
            if (needs_retrieval) {
                const __m256 wk = _mm256_broadcast_ss(wkv + i);
                for (int l = 0; l < NLANE; ++l) {
                    r[l] = _mm256_fmadd_ps(wk, s[l], r[l]);
                }
            }
            for (int g = 0; g < NOUT; ++g) {
                const __m256 wq = _mm256_broadcast_ss(wqv[g] + i);
                for (int l = 0; l < NLANE; ++l) {
                    a[g][l] = _mm256_fmadd_ps(wq, s[l], a[g][l]);
                }
            }
        }

        __m256 u[NLANE];
        for (int l = 0; l < NLANE; ++l) {
            const __m256 vv = _mm256_loadu_ps(vt + j0 + l * 8);
            u[l] = needs_beta ? _mm256_mul_ps(bb, _mm256_sub_ps(vv, r[l])) : vv;
        }

        for (int g = 0; g < NOUT; ++g) {
            const __m256 qkg = _mm256_set1_ps(qk[g]);
            float* __restrict og = o_base + static_cast<size_t>(g) * d_v + j0;
            for (int l = 0; l < NLANE; ++l) {
                _mm256_storeu_ps(og + l * 8,
                                 _mm256_mul_ps(sc, _mm256_fmadd_ps(qkg, u[l], a[g][l])));
            }
        }

        for (size_t i = 0; i < d_k; ++i) {
            const __m256 kk = _mm256_broadcast_ss(kt + i);
            float* __restrict Si = S + i * d_v + j0;
            if constexpr (HAS_DECAY) {
                const __m256 dc = _mm256_broadcast_ss(decvec + i);
                for (int l = 0; l < NLANE; ++l) {
                    _mm256_storeu_ps(Si + l * 8,
                                     _mm256_fmadd_ps(dc, _mm256_loadu_ps(Si + l * 8),
                                                     _mm256_mul_ps(kk, u[l])));
                }
            } else {
                for (int l = 0; l < NLANE; ++l) {
                    _mm256_storeu_ps(Si + l * 8,
                                     _mm256_fmadd_ps(kk, u[l], _mm256_loadu_ps(Si + l * 8)));
                }
            }
        }
    }
}

template <bool HAS_DECAY>
MLAS_FORCEINLINE
void
FusedTokenDispatchAvx2(
    size_t n_out,
    float* __restrict S,
    size_t d_k,
    size_t d_v,
    const float* __restrict decvec,
    const float* __restrict kt,
    const float* __restrict vt,
    const float* __restrict q_base,
    float* __restrict o_base,
    float scale,
    float beta_val,
    bool needs_beta,
    bool needs_retrieval
)
{
    switch (n_out) {
        case 1:
            FusedTokenAvx2<1, 4, HAS_DECAY>(S, d_k, d_v, decvec, kt, vt, q_base, o_base,
                                            scale, beta_val, needs_beta, needs_retrieval);
            break;
        case 2:
            FusedTokenAvx2<2, 2, HAS_DECAY>(S, d_k, d_v, decvec, kt, vt, q_base, o_base,
                                            scale, beta_val, needs_beta, needs_retrieval);
            break;
        case 4:
            FusedTokenAvx2<4, 2, HAS_DECAY>(S, d_k, d_v, decvec, kt, vt, q_base, o_base,
                                            scale, beta_val, needs_beta, needs_retrieval);
            break;
        default:  // 8
            FusedTokenAvx2<8, 1, HAS_DECAY>(S, d_k, d_v, decvec, kt, vt, q_base, o_base,
                                            scale, beta_val, needs_beta, needs_retrieval);
            break;
    }
}

}  // namespace

void
MlasLinearAttentionProcessHeadAvx2(
    const MLAS_LINEAR_ATTENTION_WORK* Work
)
{
    const size_t d_k = Work->KHeadSize;
    const size_t d_v = Work->VHeadSize;
    const size_t n_out = Work->HeadsPerGroup;

    //
    // The panel loops are unmasked, and the pre-weight buffers are fixed-size.
    // Anything outside that envelope goes to the portable kernel, which has no
    // shape restrictions. The supported head counts match the AVX-512 kernel.
    //
    const bool shape_ok = (d_k % 8 == 0) &&
                          (d_k <= MlasLinearAttentionAvx2MaxKHeadSize) &&
                          (d_v % 32 == 0);
    const bool n_out_ok = (n_out == 1 || n_out == 2 || n_out == 4 || n_out == 8);

    if (!shape_ok || !n_out_ok) {
        MlasLinearAttentionProcessHead(Work);
        return;
    }

    const bool needs_decay = (Work->Rule == MlasLinearAttentionRuleGated ||
                              Work->Rule == MlasLinearAttentionRuleGatedDelta);
    const bool needs_beta = (Work->Rule == MlasLinearAttentionRuleDelta ||
                             Work->Rule == MlasLinearAttentionRuleGatedDelta);
    const bool needs_retrieval = needs_beta;
    const bool decay_per_key_dim = (Work->DecayLayout == MlasLinearAttentionDecayPerKeyDim);

    float* __restrict S = Work->State;
    float* __restrict decvec = Work->Scratch;  // d_k floats

    for (size_t t = 0; t < Work->SequenceLength; ++t) {
        const float* __restrict kt = Work->Key + t * Work->KeyTokenStride;
        const float* __restrict vt = Work->Value + t * Work->ValueTokenStride;

        const float beta_val = needs_beta ? Work->Beta[t * Work->BetaTokenStride] : 0.0f;

        const float* __restrict q_base = Work->Query + t * Work->QueryTokenStride;
        float* __restrict o_base = Work->Output + t * Work->OutputTokenStride;

        if (needs_decay) {
            if (decay_per_key_dim) {
                const float* gt = Work->Decay + t * Work->DecayTokenStride;
                for (size_t i = 0; i < d_k; ++i) {
                    decvec[i] = std::exp(gt[i]);
                }
            } else {
                const float exp_g = std::exp(Work->Decay[t * Work->DecayTokenStride]);
                for (size_t i = 0; i < d_k; ++i) {
                    decvec[i] = exp_g;
                }
            }

            FusedTokenDispatchAvx2<true>(n_out, S, d_k, d_v, decvec, kt, vt, q_base, o_base,
                                         Work->Scale, beta_val, needs_beta, needs_retrieval);
        } else {
            FusedTokenDispatchAvx2<false>(n_out, S, d_k, d_v, nullptr, kt, vt, q_base, o_base,
                                          Work->Scale, beta_val, needs_beta, needs_retrieval);
        }
    }
}

const MLAS_LINEAR_ATTENTION_DISPATCH MlasLinearAttentionDispatchAvx2 = {
    MlasLinearAttentionProcessHeadAvx2
};
