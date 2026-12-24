// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Two-pass block selection of a Qwen prompt chunk, included by packed_sparse_attention_indexer_impl.cu only.
//
// The first pass scores every block with an FP16 tensor-core product (QsaRaggedPrefillScoreTcKernel<TState, true>). Its
// distance to the FP32 score s of QsaRaggedPrefillScoreKernel is at most W: rounding q and k to FP16 changes each of
// the four head products by at most 2^-10 * |q_h| * |k| (Cauchy-Schwarz), ReLU does not increase a difference, and the
// constants below also cover the FP16 subnormals and the FP32 accumulation of both passes. The scores are stored as
// FP16, which adds at most 2^-11 of their bound |s| <= scale * sum_h |q_h| * |k|.
//
// Let L be the block_topk-th largest approximate score. At least block_topk blocks have s >= L - W and fewer than
// block_topk have s > L + W, so the smallest selected s lies in [L - W, L + W]. A block above L + 2W is therefore
// selected and one below L - 2W is not. Only the blocks in between are scored again in FP32, and the best of them fill
// the selection: it is the selection of the FP32 scorer.

// Rounds the keys to FP16 and finds their largest Euclidean norm, a float at `result`.
template <typename TState>
__global__ void QsaPrepareKeysKernel(const TState* keys, const int32_t* present_state_lengths, __half* half_keys,
                                     float* result) {
  const int count = present_state_lengths[psai::kKeyStateLength];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int warps = static_cast<int>(blockDim.x) >> 5;
  uint32_t largest = 0;  // nonnegative floats, infinity and NaN order like their bits
  for (int key = static_cast<int>(blockIdx.x) * warps + warp; key < count; key += static_cast<int>(gridDim.x) * warps) {
    const float4 v = LoadQsaVector4(keys + static_cast<int64_t>(key) * kQwenHeadSize + lane * 4);
    const half2 rounded[2] = {__floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w)};
    *reinterpret_cast<uint2*>(half_keys + static_cast<int64_t>(key) * kQwenHeadSize + lane * 4) =
        *reinterpret_cast<const uint2*>(rounded);
    float square = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) square += __shfl_xor_sync(0xffffffffu, square, offset);
    largest = max(largest, __float_as_uint(square) & 0x7fffffffu);
  }
  // A NaN stays the largest one and disables the first pass.
  if (lane == 0) {
    atomicMax(reinterpret_cast<uint32_t*>(result), __float_as_uint(sqrtf(__uint_as_float(largest))) & 0x7fffffffu);
  }
}

constexpr int kTwoPassThreads = 256;      // one per histogram bucket
constexpr int kTwoPassMaxBlocks = 65536;  // visible blocks of a row: they have a bitmap and 16-bit indices
constexpr int kTwoPassCandidates = 2560;
constexpr int kTwoPassUncertain = 1024;

// Selects the blocks of every row from the approximate scores and emits them like QsaSelectKernel, in ascending block
// order. Rows that the bound cannot serve are scored again in full and flagged in exact_rows for the exact kernels.
template <typename TState>
__global__ void __launch_bounds__(kTwoPassThreads)
    QsaTwoPassTopKKernel(const TState* keys, const float* query_rotated, const float* max_key_norm,
                         const int32_t* cumulative_sequence_lengths, const int32_t* past_sequence_lengths,
                         const int64_t* position_ids, const int32_t* present_state_lengths,
                         const int32_t* overflow_flags, float* block_scores, int32_t* exact_rows,
                         int32_t* selected_indices, int32_t* selected_counts,
                         PackedSparseAttentionIndexerParams params) {
  constexpr int kWarps = kTwoPassThreads / kWarpSize;
  constexpr int kVectors = 4;  // float4 loads a lane has in flight; one load at a time is bound by its latency
  constexpr int kWarpScores = kWarpSize * 4 * kVectors;
  constexpr int kSampleLoads = 2;  // of 4 neighboring scores, per thread
  constexpr int kSampleRuns = kTwoPassThreads * kSampleLoads;
  constexpr int kSample = kSampleRuns * 4;
  __shared__ uint32_t histogram[256];
  __shared__ uint32_t bitmap[kTwoPassMaxBlocks / 32];
  __shared__ __align__(16) float candidate_score[kTwoPassCandidates];
  __shared__ float uncertain_score[kTwoPassUncertain];
  __shared__ uint16_t candidate_block[kTwoPassCandidates];
  __shared__ uint16_t uncertain_block[kTwoPassUncertain];
  __shared__ float head_squares[kWarps];
  __shared__ int warp_totals[kWarps];
  __shared__ uint32_t prefix;
  __shared__ int remaining;
  __shared__ int sharing;
  __shared__ int count;
  __shared__ int above_floor;
  __shared__ int uncertain_count;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const auto sort_key = [](float score) { return static_cast<uint32_t>(topk::PackStableSortKey(score, 0) >> 32); };
  const auto key_score = [](uint32_t key) { return topk::UnpackStableSortScore(static_cast<uint64_t>(key) << 32); };
  const auto add_to_histogram = [&](uint32_t bucket) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned int peers = __match_any_sync(__activemask(), bucket);
    if (lane == __ffs(peers) - 1) atomicAdd(&histogram[bucket], static_cast<uint32_t>(__popc(peers)));
#else
    atomicAdd(&histogram[bucket], 1u);
#endif
  };
  // The sum of v over the threads up to this one. The caller must not depend on warp_totals.
  const auto inclusive_scan = [&](int v) {
#pragma unroll
    for (int offset = 1; offset < kWarpSize; offset <<= 1) {
      const int previous = __shfl_up_sync(0xffffffffu, v, offset);
      if (lane >= offset) v += previous;
    }
    if (lane == kWarpSize - 1) warp_totals[warp] = v;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < kWarps - 1; ++w) {
      if (w < warp) v += warp_totals[w];
    }
    return v;
  };
  // The leading `bytes` bytes of the rank-th largest sort key among n scores. Its rank among the keys that share them
  // is left in `remaining`, and their number in `sharing`.
  const auto select_key = [&](const float* scores, int n, int rank, int bytes) {
    if (tid == 0) {
      prefix = 0;
      remaining = rank;
    }
    for (int shift = 24; shift > 24 - 8 * bytes; shift -= 8) {
      histogram[tid] = 0;
      __syncthreads();
      const uint32_t current = prefix;
      const int wanted = remaining;
      for (int i = tid; i < n; i += kTwoPassThreads) {
        const uint32_t key = sort_key(scores[i]);
        if (shift == 24 || (key >> (shift + 8)) == (current >> (shift + 8))) add_to_histogram((key >> shift) & 0xffu);
      }
      __syncthreads();
      const int bucket = 255 - tid;
      const int entries = static_cast<int>(histogram[bucket]);
      const int through = inclusive_scan(entries);
      if (through >= wanted && through - entries < wanted) {
        prefix = current | (static_cast<uint32_t>(bucket) << shift);
        remaining = wanted - (through - entries);
        sharing = entries;
      }
      __syncthreads();
    }
    return prefix;
  };

  for (int token = params.first_row + static_cast<int>(blockIdx.x); token < params.end_row;
       token += static_cast<int>(gridDim.x)) {
    if (tid == 0) exact_rows[token] = 0;
    const QsaEmitMeta meta = QsaLoadEmitMeta(token, cumulative_sequence_lengths, past_sequence_lengths, position_ids,
                                             present_state_lengths, overflow_flags, params);
    const int block_count = meta.block_count;
    const int selected = min(params.block_topk, block_count);
    const int batch = PackedBatchOfToken(cumulative_sequence_lengths, params.batch_size, token);
    // The row holds the approximate scores in FP16. The exact ones replace them if the bound cannot serve the row.
    float* exact_row = block_scores + static_cast<int64_t>(token) * params.state_capacity;
    const __half* scores = reinterpret_cast<const __half*>(exact_row);
    const TState* key_row = keys + static_cast<int64_t>(batch) * params.state_capacity * kQwenHeadSize;
    for (int word = tid; word * 32 < min(block_count, kTwoPassMaxBlocks); word += kTwoPassThreads) bitmap[word] = 0;

    if (selected == block_count) {
      __syncthreads();
      for (int word = tid; word * 32 < block_count; word += kTwoPassThreads) {
        const int bits = block_count - word * 32;
        bitmap[word] = bits >= 32 ? 0xffffffffu : (1u << bits) - 1u;
      }
      __syncthreads();
    } else {
      // The query of this row: four dimensions of every head per lane, in all warps.
      float4 query[kQwenNumHeads];
#pragma unroll
      for (int head = 0; head < kQwenNumHeads; ++head) {
        query[head] = LoadQsaVector4(query_rotated +
                                     (static_cast<int64_t>(token) * kQwenNumHeads + head) * kQwenHeadSize + lane * 4);
      }
      // The scores of QsaRaggedPrefillScoreKernel for kBatch blocks, with its order of additions; called by a whole
      // warp.
      constexpr int kBatch = 4;
      const auto exact_scores = [&](const int (&blocks)[kBatch], float (&result)[kBatch]) {
        float s[kBatch][kQwenNumHeads];
#pragma unroll
        for (int i = 0; i < kBatch; ++i) {
          const float4 k = LoadQsaVector4(key_row + static_cast<int64_t>(blocks[i]) * kQwenHeadSize + lane * 4);
#pragma unroll
          for (int head = 0; head < kQwenNumHeads; ++head) {
            const float4 q = query[head];
            s[i][head] = q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w;
          }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
          for (int i = 0; i < kBatch; ++i) {
#pragma unroll
            for (int head = 0; head < kQwenNumHeads; ++head) {
              s[i][head] += __shfl_xor_sync(0xffffffffu, s[i][head], offset);
            }
          }
        }
#pragma unroll
        for (int i = 0; i < kBatch; ++i) {
          float total = 0.0f;
#pragma unroll
          for (int head = 0; head < kQwenNumHeads; ++head) total += fmaxf(s[i][head], 0.0f);
          const float score = total * params.scale;
          result[i] = score == 0.0f ? 0.0f : score;
        }
      };

      if (warp < kQwenNumHeads) {
        const float4 q = query[warp];
        float square = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) square += __shfl_xor_sync(0xffffffffu, square, offset);
        if (lane == 0) head_squares[warp] = square;
      }
      if (tid == 0) uncertain_count = 0;
      __syncthreads();
      float query_norm = 0.0f;
#pragma unroll
      for (int head = 0; head < kQwenNumHeads; ++head) query_norm += sqrtf(head_squares[head]);
      const float key_norm = *max_key_norm;
      const float bound = fabsf(params.scale) * query_norm * key_norm;
      // An FP16 subnormal is off by up to 2^-25: sqrt(128) * 2^-25 < 4e-7 in the norm of a head of q, and in that of k.
      const float width = 1.6f / 1024.0f * bound +
                          4e-7f * fabsf(params.scale) * (query_norm + kQwenNumHeads * key_norm) + 1e-7f;
      // Below 65504 no value overflows FP16. The negated form also catches NaN.
      bool usable =
          block_count <= kTwoPassMaxBlocks && query_norm < 65504.0f && key_norm < 65504.0f && bound < 65000.0f;

      // The candidates: every block, or those with a score of at least floor_score - 2 * width, where floor_score is an
      // estimate from a sample that is below the block_topk-th largest score. The pass that collects them confirms it.
      // Neighboring blocks have similar scores, so the sample consists of many short runs, and a floor that turns out
      // too high or too low is corrected.
      const bool sampled = block_count > kTwoPassCandidates;
      const float expected = static_cast<float>(selected) * kSample / static_cast<float>(block_count);
      int sample_rank = static_cast<int>(expected + 5.0f * sqrtf(expected)) + 8;
      float floor_score = -INFINITY;
      bool overflow = false;
      for (int attempt = 0; usable; ++attempt) {
        if (overflow) {
          // The floor was too low. The next one has block_topk of the collected scores above it, so it is not too high.
          floor_score = key_score(select_key(candidate_score, kTwoPassCandidates, selected, 4));
        } else if (sampled) {
#pragma unroll
          for (int load = 0; load < kSampleLoads; ++load) {
            const int run = tid * kSampleLoads + load;
            const half2* source =
                reinterpret_cast<const half2*>(scores + ((run * (block_count - 4) / (kSampleRuns - 1)) & ~1));
            const half2 low = source[0];
            const half2 high = source[1];
            *reinterpret_cast<float4*>(candidate_score + run * 4) =
                make_float4(__half2float(low.x), __half2float(low.y), __half2float(high.x), __half2float(high.y));
          }
          __syncthreads();
          floor_score = key_score(select_key(candidate_score, kSample, min(sample_rank, kSample), 2));
          sample_rank *= 2;
        }
        if (tid == 0) {
          count = 0;
          above_floor = 0;
        }
        __syncthreads();

        const float lowest = floor_score - 2.0f * width;
        int local_above = 0;
        for (int base = warp * kWarpScores; base < block_count; base += kWarps * kWarpScores) {
          float loaded[kVectors][4];
#pragma unroll
          for (int v = 0; v < kVectors; ++v) {
            // A row is only 4-byte aligned. It is longer than its FP16 scores, so the pairs past the last block are
            // readable.
            const int first = base + v * kWarpSize * 4 + lane * 4;
            half2 pairs[2] = {};
            if (first < block_count) {
              pairs[0] = *reinterpret_cast<const half2*>(scores + first);
              pairs[1] = *reinterpret_cast<const half2*>(scores + first + 2);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              loaded[v][e] =
                  first + e < block_count ? __half2float(e & 1 ? pairs[e >> 1].y : pairs[e >> 1].x) : -INFINITY;
            }
          }
#pragma unroll
          for (int v = 0; v < kVectors; ++v) {
            int take[4];
            int own = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float score = loaded[v][e];
              take[e] = score >= lowest && score > -INFINITY;
              local_above += take[e] && score >= floor_score;
              own += take[e];
            }
            int through = own;
#pragma unroll
            for (int offset = 1; offset < kWarpSize; offset <<= 1) {
              const int previous = __shfl_up_sync(0xffffffffu, through, offset);
              if (lane >= offset) through += previous;
            }
            int slot = lane == kWarpSize - 1 && through > 0 ? atomicAdd(&count, through) : 0;
            slot = __shfl_sync(0xffffffffu, slot, kWarpSize - 1) + through - own;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              if (!take[e]) continue;
              if (slot < kTwoPassCandidates) {
                candidate_score[slot] = loaded[v][e];
                candidate_block[slot] = static_cast<uint16_t>(base + v * kWarpSize * 4 + lane * 4 + e);
              }
              ++slot;
            }
          }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
          local_above += __shfl_xor_sync(0xffffffffu, local_above, offset);
        if (lane == 0) atomicAdd(&above_floor, local_above);
        __syncthreads();
        overflow = count > kTwoPassCandidates;
        if (above_floor >= selected && !overflow) break;
        usable = sampled && attempt < 2;
      }

      if (usable) {
        // The block_topk-th largest approximate score lies in [low, high]: its key has these three leading bytes.
        const int candidates = count;
        const uint32_t leading = select_key(candidate_score, candidates, selected, 3);
        const float upper = key_score(leading | 0xffu) + 2.0f * width;
        const float lower = key_score(leading) - 2.0f * width;
        if (tid == 0) count = 0;
        __syncthreads();
        for (int i = tid; i < candidates; i += kTwoPassThreads) {
          const float score = candidate_score[i];
          const int block = candidate_block[i];
          if (score > upper) {
            atomicOr(&bitmap[block >> 5], 1u << (block & 31));
            atomicAdd(&count, 1);
          } else if (score >= lower) {
            const int slot = atomicAdd(&uncertain_count, 1);
            if (slot < kTwoPassUncertain) uncertain_block[slot] = static_cast<uint16_t>(block);
          }
        }
        __syncthreads();
        usable = uncertain_count <= kTwoPassUncertain;
      }

      if (!usable) {
        for (int block = warp * kBatch; block < block_count; block += kWarps * kBatch) {
          int blocks[kBatch];
          float result[kBatch];
#pragma unroll
          for (int i = 0; i < kBatch; ++i) blocks[i] = min(block + i, block_count - 1);
          exact_scores(blocks, result);
          if (lane < kBatch && block + lane < block_count) exact_row[block + lane] = result[lane];
        }
        if (tid == 0) exact_rows[token] = 1;
        __syncthreads();
        continue;
      }

      // The best `selected - count` uncertain blocks, the lower block of equal scores first.
      const int uncertain = uncertain_count;
      const int missing = selected - count;
      for (int first = warp * kBatch; first < uncertain; first += kWarps * kBatch) {
        int blocks[kBatch];
        float result[kBatch];
#pragma unroll
        for (int i = 0; i < kBatch; ++i) blocks[i] = uncertain_block[min(first + i, uncertain - 1)];
        exact_scores(blocks, result);
        if (lane < kBatch && first + lane < uncertain) uncertain_score[first + lane] = result[lane];
      }
      __syncthreads();
      if (missing > 0) {
        const uint32_t last_key = select_key(uncertain_score, uncertain, missing, 4);
        const int ties = remaining;
        const bool all_ties = ties == sharing;
        for (int i = tid; i < uncertain; i += kTwoPassThreads) {
          const uint32_t key = sort_key(uncertain_score[i]);
          const int block = uncertain_block[i];
          if (key > last_key || (key == last_key && all_ties)) atomicOr(&bitmap[block >> 5], 1u << (block & 31));
          // For the selection below: the lower a tied block, the higher its score.
          uncertain_score[i] = key == last_key ? -static_cast<float>(block) : -INFINITY;
        }
        if (!all_ties) {
          __syncthreads();
          const uint32_t last_tie = select_key(uncertain_score, uncertain, ties, 4);
          for (int i = tid; i < uncertain; i += kTwoPassThreads) {
            const int block = uncertain_block[i];
            if (sort_key(uncertain_score[i]) >= last_tie) atomicOr(&bitmap[block >> 5], 1u << (block & 31));
          }
        }
      }
      __syncthreads();
    }

    // Every thread emits the selected blocks of a range of bitmap words.
    const int words = (block_count + 31) / 32;
    const int range = (words + kTwoPassThreads - 1) / kTwoPassThreads;
    int own = 0;
    for (int word = tid * range; word < min((tid + 1) * range, words); ++word) own += __popc(bitmap[word]);
    int rank = inclusive_scan(own) - own;
    int32_t* output = selected_indices + static_cast<int64_t>(token) * params.output_capacity;
    for (int word = tid * range; word < min((tid + 1) * range, words); ++word) {
      for (uint32_t bits = bitmap[word]; bits != 0; bits &= bits - 1) {
        const int block = word * 32 + __ffs(bits) - 1;
        for (int t = 0; t < params.compress_ratio; ++t) {
          output[rank * params.compress_ratio + t] = block * params.compress_ratio + t;
        }
        ++rank;
      }
    }
    QsaEmitTailAndCount(output, token, meta, selected, selected_counts, params);
    __syncthreads();
  }
}
