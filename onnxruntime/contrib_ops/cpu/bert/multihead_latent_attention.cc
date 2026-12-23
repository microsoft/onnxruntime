// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cpu/bert/multihead_latent_attention.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "contrib_ops/cpu/bert/multihead_latent_attention_helper.h"
#include "core/common/inlined_containers.h"
#include "core/common/safeint.h"
#include "core/platform/threadpool.h"
#include "core/providers/cpu/mlas_backend_kernel_selector_config_utils.h"

using onnxruntime::concurrency::ThreadPool;

namespace onnxruntime {
namespace contrib {

#define REGISTER_KERNEL_TYPED(T)                                        \
  ONNX_OPERATOR_TYPED_KERNEL_EX(                                        \
      MultiHeadLatentAttention,                                         \
      kMSDomain,                                                        \
      1,                                                                \
      T,                                                                \
      kCpuExecutionProvider,                                            \
      KernelDefBuilder()                                                \
          .TypeConstraint("T", DataTypeImpl::GetTensorType<T>())        \
          .TypeConstraint("M", DataTypeImpl::GetTensorType<int32_t>()), \
      MultiHeadLatentAttention<T>);

REGISTER_KERNEL_TYPED(float)
REGISTER_KERNEL_TYPED(MLFloat16)

namespace {

// The query rows of a batch entry, (token, head) pairs in BSNH order, form one (S * num_heads) x head_size matrix.
// With a single KV head every row attends over the same cache, so each tile of cached rows is read (and converted to
// fp32) once and multiplied against a whole block of query rows. V is the column window
// [v_offset, v_offset + v_head_size) of the same tile, used in place. The softmax is computed online in fp32 tile by
// tile, so no score matrix over the whole cache is materialized. Tiles past a row block's causal limit are skipped.
// When there are fewer row blocks than threads (decode), the cache is also split into chunks that run in parallel,
// and their partial softmax states are merged with a log-sum-exp reduction.
constexpr int kKvTile = 128;       // cached rows per tile
constexpr int kMaxRowBlock = 128;  // query rows per task
constexpr int kMinKvChunk = 512;   // cached rows per split of the cache, at least
constexpr int kMergeRows = 8;      // query rows per merge task
constexpr int kCopyRows = 4096;    // past rows per copy task
constexpr float kLowest = std::numeric_limits<float>::lowest();
constexpr float kFloatMax = std::numeric_limits<float>::max();
constexpr double kFloatMin = static_cast<double>(std::numeric_limits<float>::min());

// Choose a power-of-two bound for a split of `row_count` cached rows and its natural log.
// Single-row splits keep bound = 1 so singleton rows stay exact; larger splits add 2x headroom so
// FP32 rounding in exp / PV GEMM cannot overflow near FLT_MAX.
float SplitRowBound(std::ptrdiff_t row_count, float& log_bound) {
  if (row_count <= 1) {
    log_bound = 0.0f;
    return 1.0f;
  }
  const uint64_t ceil_rows = std::bit_ceil(static_cast<uint64_t>(row_count));
  const int exp2 = std::countr_zero(ceil_rows) + 1;  // 2 * ceil_rows <= 2^32 for int32 row counts
  constexpr double kLn2 = 0.693147180559945309417232121458;
  log_bound = static_cast<float>(static_cast<double>(exp2) * kLn2);
  return std::bit_cast<float>(static_cast<uint32_t>(exp2 + 127) << 23);
}

// Round a positive double upper bound up to a power-of-two float for an exact reciprocal.
float RoundUpPowerOfTwo(double minimum) {
  if (!(minimum > 1.0)) {
    return std::isnan(minimum) ? std::numeric_limits<float>::quiet_NaN() : 1.0f;
  }
  if (!std::isfinite(minimum)) {
    return static_cast<float>(minimum);
  }
  const uint64_t bits = (std::bit_cast<uint64_t>(minimum) + 0x000fffffffffffffull) & 0x7ff0000000000000ull;
  return static_cast<float>(std::bit_cast<double>(bits));
}

template <typename T>
struct LatentAttentionArgs {
  const T* query;  // (B, S, num_heads, head_size)
  const T* cache;  // rows of batch entry b start at cache + b * cache_batch_stride
  size_t cache_batch_stride;
  T* output;              // (B, S, num_heads, v_head_size)
  const int* past_rows;   // per batch entry: rows cached before this step
  const int* total_rows;  // per batch entry: valid rows after this step
  int batch_size;
  int sequence_length;
  int num_heads;
  int head_size;
  int v_head_size;
  int v_offset;
  float scale;
  const MLAS_BACKEND_KERNEL_SELECTOR_CONFIG* mlas_config;
};

// Row counts and positions are int32 at the op's interface, but the work plan rounds them up and adds them, which can
// pass INT32_MAX. All of that arithmetic is done in std::ptrdiff_t.
struct WorkPlan {
  std::ptrdiff_t rows_per_batch;  // sequence_length * num_heads
  std::ptrdiff_t row_block;       // query rows per task
  std::ptrdiff_t row_blocks;      // row blocks per batch entry
  std::ptrdiff_t kv_chunk;        // cached rows per split, a multiple of kKvTile
  std::ptrdiff_t kv_splits;       // splits of the cache per row block
  std::ptrdiff_t task_count;
};

inline std::ptrdiff_t CeilDiv(std::ptrdiff_t a, std::ptrdiff_t b) { return (a + b - 1) / b; }

// Number of cached rows that query row `row` (token row / num_heads) of a batch entry attends to.
inline std::ptrdiff_t CausalLimit(std::ptrdiff_t row, int num_heads, int past_rows, int total_rows) {
  return std::min<std::ptrdiff_t>(past_rows + row / num_heads + 1, total_rows);
}

WorkPlan MakeWorkPlan(int batch_size, int sequence_length, int num_heads, int max_total_rows, int thread_count) {
  WorkPlan plan{};
  plan.rows_per_batch = static_cast<std::ptrdiff_t>(sequence_length) * num_heads;
  // Whole tokens per block when they fit, so a block's causal limits span as few tiles as possible.
  std::ptrdiff_t block = kMaxRowBlock;
  if (num_heads <= kMaxRowBlock) {
    const std::ptrdiff_t max_tokens = kMaxRowBlock / num_heads;
    block = max_tokens * num_heads;
    // When the row tasks alone keep the threads busy (or the cache is too short to split below), take the largest
    // block, down to half of it, whose tasks best fill the threads' last round: 24 heads over 128 tokens give 26
    // tasks of 5 tokens, which leave 8 threads 19% idle, or 32 tasks of 4 tokens. Otherwise the cache is split and
    // a smaller block would only read it again.
    const std::ptrdiff_t tasks_at_max = batch_size * CeilDiv(plan.rows_per_batch, block);
    if (thread_count > 1 && (tasks_at_max >= 2 * static_cast<std::ptrdiff_t>(thread_count) ||
                             max_total_rows <= kMinKvChunk)) {
      int64_t best_tasks = 0;
      int64_t best_slots = 1;
      for (std::ptrdiff_t tokens = max_tokens; tokens >= std::max<std::ptrdiff_t>(1, max_tokens / 2); --tokens) {
        const int64_t tasks = batch_size * CeilDiv(plan.rows_per_batch, tokens * num_heads);
        const int64_t slots = (tasks + thread_count - 1) / thread_count * thread_count;
        if (tasks * best_slots > best_tasks * slots) {
          best_tasks = tasks;
          best_slots = slots;
          block = tokens * num_heads;
        }
      }
    }
  }
  plan.row_block = std::min(plan.rows_per_batch, block);
  plan.row_blocks = CeilDiv(plan.rows_per_batch, plan.row_block);

  // Split the cache when there are fewer than two row tasks per thread, aiming at about four tasks per thread.
  const std::ptrdiff_t total = max_total_rows;
  const std::ptrdiff_t row_tasks = static_cast<std::ptrdiff_t>(batch_size) * plan.row_blocks;
  std::ptrdiff_t kv_splits = 1;
  if (thread_count > 1 && row_tasks < 2 * static_cast<std::ptrdiff_t>(thread_count) && total > kMinKvChunk) {
    const std::ptrdiff_t wanted = CeilDiv(4 * static_cast<std::ptrdiff_t>(thread_count), row_tasks);
    kv_splits = std::min(wanted, CeilDiv(total, kMinKvChunk));
  }
  plan.kv_chunk = std::max<std::ptrdiff_t>(kKvTile, CeilDiv(CeilDiv(total, kv_splits), kKvTile) * kKvTile);
  plan.kv_splits = std::max<std::ptrdiff_t>(1, CeilDiv(total, plan.kv_chunk));
  plan.task_count = row_tasks * plan.kv_splits;
  return plan;
}

// Runs the online softmax for query rows [row_begin, row_begin + row_count) of batch entry b over cached rows
// [kv_begin, kv_end). l and acc share an upper-bound scale folded into the exp offset.
// Using the split's row count as the bound avoids rescaling unless the maximum changes.
// m holds the running max; empty rows have l = acc = 0.
template <typename T>
void AttendRowBlock(const LatentAttentionArgs<T>& args, const WorkPlan& plan, int b, std::ptrdiff_t row_begin,
                    int row_count, std::ptrdiff_t kv_begin, std::ptrdiff_t kv_end, [[maybe_unused]] float* q_buffer,
                    [[maybe_unused]] float* k_buffer, float* scores, [[maybe_unused]] float* bound_buffer, float* m,
                    float* l, float* acc) {
  constexpr bool kBound = std::is_same_v<T, float>;
  const size_t head_size = static_cast<size_t>(args.head_size);
  const size_t v_head_size = static_cast<size_t>(args.v_head_size);
  const int past_rows = args.past_rows[b];
  const int total_rows = args.total_rows[b];

  std::fill_n(m, row_count, kLowest);
  std::fill_n(l, row_count, 0.0f);
  if constexpr (kBound) {
    std::fill_n(bound_buffer, row_count, 1.0f);
  }
  std::fill_n(acc, static_cast<size_t>(row_count) * v_head_size, 0.0f);

  // The first row of the block sees the fewest cached rows and the last row the most.
  const std::ptrdiff_t first_limit = CausalLimit(row_begin, args.num_heads, past_rows, total_rows);
  kv_end = std::min(kv_end, CausalLimit(row_begin + row_count - 1, args.num_heads, past_rows, total_rows));
  if (kv_begin >= kv_end) {
    return;
  }
  float log_bound = 0.0f;
  float split_bound = 1.0f;
  double inverse_bound64 = 1.0;
  if constexpr (kBound) {
    split_bound = SplitRowBound(kv_end - kv_begin, log_bound);
    inverse_bound64 = 1.0 / static_cast<double>(split_bound);
  }

  const size_t q_offset = (static_cast<size_t>(b) * plan.rows_per_batch + row_begin) * head_size;
  const float* q = nullptr;
  if constexpr (std::is_same_v<T, float>) {
    q = args.query + q_offset;
  } else {
    MlasConvertHalfToFloatBuffer(reinterpret_cast<const MLAS_FP16*>(args.query + q_offset), q_buffer,
                                 static_cast<size_t>(row_count) * head_size);
    q = q_buffer;
  }
  const T* cache = args.cache + static_cast<size_t>(b) * args.cache_batch_stride;

  for (std::ptrdiff_t tile_begin = kv_begin; tile_begin < kv_end; tile_begin += kKvTile) {
    const int n = static_cast<int>(std::min<std::ptrdiff_t>(kKvTile, kv_end - tile_begin));
    const float* k = nullptr;
    if constexpr (std::is_same_v<T, float>) {
      k = cache + static_cast<size_t>(tile_begin) * head_size;
    } else {
      MlasConvertHalfToFloatBuffer(reinterpret_cast<const MLAS_FP16*>(cache + static_cast<size_t>(tile_begin) *
                                                                                  head_size),
                                   k_buffer, static_cast<size_t>(n) * head_size);
      k = k_buffer;
    }

    MlasGemm(CblasNoTrans, CblasTrans, static_cast<size_t>(row_count), static_cast<size_t>(n), head_size, args.scale,
             q, head_size, k, head_size, 0.0f, scores, static_cast<size_t>(n), nullptr, args.mlas_config);

    const bool masked = tile_begin + n > first_limit;
    int used = 0;  // tile rows that at least one query row attends to
    for (int i = 0; i < row_count; ++i) {
      float* s = scores + static_cast<size_t>(i) * n;
      int valid = n;
      if (masked) {
        const std::ptrdiff_t limit = CausalLimit(row_begin + i, args.num_heads, past_rows, total_rows);
        valid = static_cast<int>(std::clamp<std::ptrdiff_t>(limit - tile_begin, 0, n));
      }
      if (valid == 0) {
        std::fill_n(s, n, 0.0f);
        continue;
      }
      if constexpr (kBound) {
        float minimum, maximum;
        MlasFindMinMaxElement(s, &minimum, &maximum, static_cast<size_t>(valid));
        const float m_new = std::max(m[i], maximum);
        const double alpha64 =
            m_new > m[i] ? (l[i] != 0.0f ? std::exp(static_cast<double>(m[i]) - static_cast<double>(m_new)) : 0.0)
                         : 1.0;
        const double previous_scale64 = static_cast<double>(bound_buffer[i]) * alpha64;
        float bound = split_bound;
        double inv64 = inverse_bound64;
        const float offset = m_new + log_bound;
        // Large logits can swallow log_bound in a float addition; exp may also flush subnormal probabilities.
        // Retain exp-then-scale for those rows. -87 leaves rounding margin above log(FLT_MIN).
        const bool fuse = std::abs((offset - m_new) - log_bound) <= 1e-5f &&
                          minimum - m_new - log_bound >= -87.0f;
        const float sum = MlasComputeSumExp(s, s, static_cast<size_t>(valid), -(fuse ? offset : m_new));
        double sum64 = static_cast<double>(sum);
        if (!fuse) {
          const double raw_bound = static_cast<double>(l[i]) * previous_scale64 + sum64;
          bound = (valid == 1 && l[i] == 0.0f) ? 1.0f : RoundUpPowerOfTwo(std::max(raw_bound, 1.0) * 2.0);
          inv64 = 1.0 / static_cast<double>(bound);
        }
        const double keep64 = previous_scale64 * inv64;
        if (keep64 != 1.0 && l[i] != 0.0f) {
          float* a = acc + static_cast<size_t>(i) * v_head_size;
          if (keep64 >= kFloatMin || keep64 == 0.0) {
            const float keep = static_cast<float>(keep64);
            for (size_t c = 0; c < v_head_size; ++c) {
              a[c] *= keep;
            }
          } else {
            for (size_t c = 0; c < v_head_size; ++c) {
              a[c] = static_cast<float>(static_cast<double>(a[c]) * keep64);
            }
          }
        }
        if (!fuse && bound != 1.0f) {
          const float inv = static_cast<float>(inv64);
          int tiny_idx[kKvTile];
          double tiny_w[kKvTile];
          int tiny_count = 0;
          for (int j = 0; j < valid; ++j) {
            if (s[j] > 0.0f) {
              const double scaled = static_cast<double>(s[j]) * inv64;
              if (scaled < kFloatMin) {
                tiny_idx[tiny_count] = j;
                tiny_w[tiny_count] = scaled;
                ++tiny_count;
                s[j] = 0.0f;
                continue;
              }
            }
            s[j] *= inv;
          }
          sum64 *= inv64;
          if (tiny_count > 0) {
            float* a = acc + static_cast<size_t>(i) * v_head_size;
            for (size_t c = 0; c < v_head_size; ++c) {
              double delta = static_cast<double>(a[c]);
              for (int t = 0; t < tiny_count; ++t) {
                delta += tiny_w[t] *
                         static_cast<double>(k[static_cast<size_t>(tiny_idx[t]) * head_size + args.v_offset + c]);
              }
              a[c] = static_cast<float>(delta);
            }
          }
        }
        std::fill(s + valid, s + n, 0.0f);
        m[i] = m_new;
        l[i] = static_cast<float>(keep64 * static_cast<double>(l[i]) + sum64);
        bound_buffer[i] = bound;
      } else {
        // Finite fp16 values are at most 65504, so an unnormalized fp32 sum over <= INT32_MAX rows cannot overflow.
        const float m_new = std::max(m[i], MlasReduceMaximum(s, static_cast<size_t>(valid)));
        const float sum = MlasComputeSumExp(s, s, static_cast<size_t>(valid), -m_new);
        std::fill(s + valid, s + n, 0.0f);
        if (m_new > m[i]) {
          if (l[i] > 0.0f) {
            const float alpha = std::exp(m[i] - m_new);
            l[i] *= alpha;
            float* a = acc + static_cast<size_t>(i) * v_head_size;
            for (size_t c = 0; c < v_head_size; ++c) {
              a[c] *= alpha;
            }
          }
          m[i] = m_new;
        }
        l[i] += sum;
      }
      used = std::max(used, valid);
    }

    MlasGemm(CblasNoTrans, CblasNoTrans, static_cast<size_t>(row_count), v_head_size, static_cast<size_t>(used), 1.0f,
             scores, static_cast<size_t>(n), k + args.v_offset, head_size, 1.0f, acc, v_head_size, nullptr,
             args.mlas_config);
  }
}

// The split merge already normalizes its output; unsplit rows divide by their scaled denominator here.
template <typename T>
void WriteOutputRows(float* acc, const float* l, int row_count, size_t v_head_size, T* out) {
  if (l != nullptr) {
    for (int i = 0; i < row_count; ++i) {
      const float denom = l[i];
      const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
      float* a = acc + static_cast<size_t>(i) * v_head_size;
      if constexpr (std::is_same_v<T, float>) {
        const bool finite_denom = denom > 0.0f && std::isfinite(denom);
        for (size_t c = 0; c < v_head_size; ++c) {
          const float orig = a[c];
          float scaled = orig * inv;
          if (!std::isfinite(scaled) && std::isfinite(orig) && finite_denom) {
            const double exact = static_cast<double>(orig) / static_cast<double>(denom);
            scaled = static_cast<float>(
                std::clamp(exact, static_cast<double>(kLowest), static_cast<double>(kFloatMax)));
          }
          a[c] = scaled;
        }
      } else {
        for (size_t c = 0; c < v_head_size; ++c) {
          a[c] *= inv;
        }
      }
    }
  }
  const size_t count = static_cast<size_t>(row_count) * v_head_size;
  if constexpr (std::is_same_v<T, float>) {
    std::memcpy(out, acc, count * sizeof(float));
  } else {
    MlasConvertFloatToHalfBuffer(acc, reinterpret_cast<MLAS_FP16*>(out), count);
  }
}

template <typename T>
Status RunLatentAttention(const LatentAttentionArgs<T>& args, AllocatorPtr allocator, ThreadPool* tp) {
  int max_total_rows = 0;
  for (int b = 0; b < args.batch_size; ++b) {
    max_total_rows = std::max(max_total_rows, args.total_rows[b]);
  }
  const int thread_count = std::max(1, ThreadPool::DegreeOfParallelism(tp));
  const WorkPlan plan = MakeWorkPlan(args.batch_size, args.sequence_length, args.num_heads, max_total_rows,
                                     thread_count);
  const size_t head_size = static_cast<size_t>(args.head_size);
  const size_t v_head_size = static_cast<size_t>(args.v_head_size);
  const size_t row_block = static_cast<size_t>(plan.row_block);
  const bool split = plan.kv_splits > 1;

  // Per worker: fp32 copies of the query block and of one cache tile (fp16 only), the score tile, and the softmax
  // state of a row block unless it goes to the split buffer. The sizes are SafeInt products since kKvTile * head_size
  // can wrap a 32-bit size_t; offsets into the buffers stay below the checked sizes.
  constexpr bool kConvert = !std::is_same_v<T, float>;
  constexpr bool kBound = std::is_same_v<T, float>;
  constexpr size_t kScalarArrays = kBound ? 3 : 2;
  const size_t q_size = SafeInt<size_t>(kConvert ? row_block : 0) * head_size;
  const size_t k_size = SafeInt<size_t>(kConvert ? kKvTile : 0) * head_size;
  const size_t score_size = SafeInt<size_t>(row_block) * kKvTile;
  const size_t state_rows = (row_block + 15) / 16 * 16;
  const size_t state_size = (SafeInt<size_t>(row_block) * v_head_size + kScalarArrays * state_rows + 15) / 16 * 16;
  const size_t worker_size = SafeInt<size_t>(q_size) + k_size + score_size + (split ? 0 : state_size);
  const std::ptrdiff_t worker_count = std::min<std::ptrdiff_t>(thread_count, plan.task_count);

  auto scratch = IAllocator::MakeUniquePtr<float>(allocator, SafeInt<size_t>(worker_size) * worker_count);
  IAllocatorUniquePtr<float> partial;
  if (split) {
    partial = IAllocator::MakeUniquePtr<float>(allocator, SafeInt<size_t>(state_size) * plan.task_count);
  }
  // Pad the scalar arrays so the accumulator keeps cache-line alignment after adding the bound.
  // State over one split: m[state_rows], l[state_rows], bound[state_rows], acc[row_block][Dv].
  auto split_state = [&](int b, std::ptrdiff_t block, std::ptrdiff_t split_index) {
    const size_t index = (static_cast<size_t>(b) * plan.row_blocks + block) * plan.kv_splits + split_index;
    return partial.get() + index * state_size;
  };

  // Tasks are handed out heaviest first: causally later row blocks attend to more cached rows.
  std::atomic<std::ptrdiff_t> next_task{0};
  ThreadPool::TrySimpleParallelFor(tp, worker_count, [&](std::ptrdiff_t worker) {
    float* q_buffer = scratch.get() + static_cast<size_t>(worker) * worker_size;
    float* k_buffer = q_buffer + q_size;
    float* scores = k_buffer + k_size;
    for (std::ptrdiff_t task = next_task++; task < plan.task_count; task = next_task++) {
      const std::ptrdiff_t split_index = task % plan.kv_splits;
      const std::ptrdiff_t row_task = task / plan.kv_splits;
      const std::ptrdiff_t block = plan.row_blocks - 1 - row_task % plan.row_blocks;
      const int b = static_cast<int>(row_task / plan.row_blocks);
      const std::ptrdiff_t row_begin = block * plan.row_block;
      const int row_count = static_cast<int>(std::min(plan.row_block, plan.rows_per_batch - row_begin));
      const std::ptrdiff_t kv_begin = split_index * plan.kv_chunk;
      const std::ptrdiff_t kv_end = kv_begin + plan.kv_chunk;

      float* m = split ? split_state(b, block, split_index) : scores + score_size;
      float* l = m + state_rows;
      float* bound_buffer = kBound ? l + state_rows : nullptr;
      float* acc = m + kScalarArrays * state_rows;
      AttendRowBlock(args, plan, b, row_begin, row_count, kv_begin, kv_end, q_buffer, k_buffer, scores, bound_buffer,
                     m, l, acc);
      if (!split) {
        WriteOutputRows(acc, l, row_count, v_head_size,
                        args.output + (static_cast<size_t>(b) * plan.rows_per_batch + row_begin) * v_head_size);
      }
    }
  });

  if (!split) {
    return Status::OK();
  }

  // Include each split's scale and normalize the weights before multiplying its bounded output.
  const std::ptrdiff_t merge_groups = CeilDiv(plan.rows_per_batch, kMergeRows);
  const std::ptrdiff_t merge_tasks = static_cast<std::ptrdiff_t>(args.batch_size) * merge_groups;
  auto merged = IAllocator::MakeUniquePtr<float>(allocator, SafeInt<size_t>(merge_tasks) * kMergeRows * v_head_size);
  ThreadPool::TrySimpleParallelFor(tp, merge_tasks, [&](std::ptrdiff_t task) {
    const int b = static_cast<int>(task / merge_groups);
    const std::ptrdiff_t row_begin = task % merge_groups * kMergeRows;
    const int row_count = static_cast<int>(std::min<std::ptrdiff_t>(kMergeRows, plan.rows_per_batch - row_begin));
    float* out = merged.get() + static_cast<size_t>(task) * kMergeRows * v_head_size;
    InlinedVector<double, 64> weights(static_cast<size_t>(plan.kv_splits));
    InlinedVector<double, 128> row_acc(v_head_size);
    for (int i = 0; i < row_count; ++i) {
      const std::ptrdiff_t row = row_begin + i;
      const std::ptrdiff_t block = row / plan.row_block;
      const size_t r = static_cast<size_t>(row % plan.row_block);
      float max_m = kLowest;
      for (std::ptrdiff_t c = 0; c < plan.kv_splits; ++c) {
        const float* state = split_state(b, block, c);
        if (state[state_rows + r] > 0.0f) {
          max_m = std::max(max_m, state[r]);
        }
      }
      double sum = 0.0;
      for (std::ptrdiff_t c = 0; c < plan.kv_splits; ++c) {
        const float* state = split_state(b, block, c);
        const float l = state[state_rows + r];
        if (l > 0.0f) {
          const double bound_scale = kBound ? static_cast<double>(state[2 * state_rows + r]) : 1.0;
          const double w = std::exp(static_cast<double>(state[r]) - static_cast<double>(max_m)) * bound_scale;
          weights[static_cast<size_t>(c)] = w;
          sum += w * static_cast<double>(l);
        } else {
          weights[static_cast<size_t>(c)] = 0.0;
        }
      }
      const double inv = sum > 0.0 ? 1.0 / sum : 0.0;
      std::fill_n(row_acc.data(), v_head_size, 0.0);
      for (std::ptrdiff_t c = 0; c < plan.kv_splits; ++c) {
        const float* state = split_state(b, block, c);
        const float l = state[state_rows + r];
        if (!(l > 0.0f)) {
          continue;  // this split saw no cached row of this query row
        }
        const double w = weights[static_cast<size_t>(c)] * inv;
        const float* a = state + kScalarArrays * state_rows + r * v_head_size;
        for (size_t d = 0; d < v_head_size; ++d) {
          row_acc[d] += w * static_cast<double>(a[d]);
        }
      }
      float* o = out + static_cast<size_t>(i) * v_head_size;
      constexpr double kMaxFloat = static_cast<double>(kFloatMax);
      constexpr double kMinFloat = static_cast<double>(kLowest);
      for (size_t d = 0; d < v_head_size; ++d) {
        const double val = row_acc[d];
        o[d] = std::isfinite(val) ? static_cast<float>(std::clamp(val, kMinFloat, kMaxFloat))
                                  : static_cast<float>(val);
      }
    }
    WriteOutputRows(out, nullptr, row_count, v_head_size,
                    args.output + (static_cast<size_t>(b) * plan.rows_per_batch + row_begin) * v_head_size);
  });
  return Status::OK();
}

// Copies the first past_rows[b] rows of each batch entry from past to cache unless they share a buffer, then writes
// the sequence_length new rows of `key` at rows [past_rows[b], past_rows[b] + sequence_length).
template <typename T>
void UpdateCache(const T* past, size_t past_batch_stride, const T* key, T* cache, size_t cache_batch_stride,
                 gsl::span<const int> past_rows, int sequence_length, size_t head_size, ThreadPool* tp) {
  const bool copy_past = past != nullptr && past != cache;
  int max_past_rows = 0;
  if (copy_past) {
    for (int rows : past_rows) {
      max_past_rows = std::max(max_past_rows, rows);
    }
  }
  const std::ptrdiff_t chunks = 1 + CeilDiv(max_past_rows, kCopyRows);
  const std::ptrdiff_t batch_size = static_cast<std::ptrdiff_t>(past_rows.size());
  const size_t new_rows_size = static_cast<size_t>(sequence_length) * head_size;
  ThreadPool::TrySimpleParallelFor(tp, batch_size * chunks, [&](std::ptrdiff_t unit) {
    const size_t b = static_cast<size_t>(unit / chunks);
    const std::ptrdiff_t chunk = unit % chunks;
    T* dst = cache + b * cache_batch_stride;
    if (chunk == 0) {
      std::memcpy(dst + static_cast<size_t>(past_rows[b]) * head_size, key + b * new_rows_size,
                  new_rows_size * sizeof(T));
      return;
    }
    const std::ptrdiff_t row_begin = (chunk - 1) * kCopyRows;
    const std::ptrdiff_t row_end = std::min<std::ptrdiff_t>(row_begin + kCopyRows, past_rows[b]);
    if (row_begin < row_end) {
      const size_t offset = static_cast<size_t>(row_begin) * head_size;
      std::memcpy(dst + offset, past + b * past_batch_stride + offset,
                  static_cast<size_t>(row_end - row_begin) * head_size * sizeof(T));
    }
  });
}

}  // namespace

template <typename T>
MultiHeadLatentAttention<T>::MultiHeadLatentAttention(const OpKernelInfo& info) : OpKernel(info) {
  int64_t num_heads = 0;
  ORT_ENFORCE(info.GetAttr("num_heads", &num_heads).IsOK() && num_heads > 0, "num_heads must be positive.");
  int64_t v_head_size = 0;
  ORT_ENFORCE(info.GetAttr("v_head_size", &v_head_size).IsOK() && v_head_size > 0, "v_head_size must be positive.");
  const int64_t v_offset = info.GetAttrOrDefault<int64_t>("v_offset", 0);
  ORT_ENFORCE(v_offset >= 0, "v_offset must be non-negative.");
  ORT_ENFORCE(info.GetAttr("scale", &scale_).IsOK() && scale_ > 0.0f, "scale must be positive.");
  ORT_ENFORCE(num_heads <= std::numeric_limits<int>::max() && v_head_size <= std::numeric_limits<int>::max() &&
                  v_offset <= std::numeric_limits<int>::max(),
              "num_heads, v_head_size and v_offset must fit in int32.");
  num_heads_ = static_cast<int>(num_heads);
  v_head_size_ = static_cast<int>(v_head_size);
  v_offset_ = static_cast<int>(v_offset);
  SetupMlasBackendKernelSelectorFromConfigOptions(mlas_backend_kernel_selector_config_, info.GetConfigOptions());
}

template <typename T>
Status MultiHeadLatentAttention<T>::Compute(OpKernelContext* context) const {
  const Tensor* query = context->Input<Tensor>(0);
  const Tensor* key = context->Input<Tensor>(1);
  const Tensor* past_kv = context->Input<Tensor>(2);
  const Tensor* seqlens_k = context->Input<Tensor>(3);
  const Tensor* total_seqlen = context->Input<Tensor>(4);

  MultiHeadLatentAttentionParameters parameters;
  ORT_RETURN_IF_ERROR(multihead_latent_attention_helper::CheckInputs(query, key, past_kv, seqlens_k, total_seqlen,
                                                                     num_heads_, v_head_size_, v_offset_, scale_,
                                                                     parameters));
  const int batch_size = parameters.batch_size;
  const int sequence_length = parameters.sequence_length;
  const size_t head_size = static_cast<size_t>(parameters.head_size);

  InlinedVector<int> past_rows(batch_size);
  InlinedVector<int> total_rows(batch_size);
  const int32_t* seqlens_k_data = seqlens_k->Data<int32_t>();
  for (int b = 0; b < batch_size; ++b) {
    ORT_RETURN_IF_ERROR(multihead_latent_attention_helper::GetBatchRows(seqlens_k_data[b], b, parameters,
                                                                        past_rows[b], total_rows[b]));
  }

  Tensor* output = context->Output(0, {static_cast<int64_t>(batch_size), static_cast<int64_t>(sequence_length),
                                       static_cast<int64_t>(parameters.v_hidden_size)});
  Tensor* present_kv = context->Output(1, {static_cast<int64_t>(batch_size), int64_t{1},
                                           static_cast<int64_t>(parameters.present_sequence_length),
                                           static_cast<int64_t>(head_size)});
  if (batch_size == 0) {
    return Status::OK();
  }

  AllocatorPtr allocator;
  ORT_RETURN_IF_ERROR(context->GetTempSpaceAllocator(&allocator));
  ThreadPool* tp = context->GetOperatorThreadPool();

  const T* past_data = past_kv != nullptr ? past_kv->Data<T>() : nullptr;
  const size_t past_batch_stride = static_cast<size_t>(parameters.past_sequence_length) * head_size;
  const T* key_data = key->Data<T>();

  // The cache the attention reads: present_kv when it is an output, the new rows alone when there is no cache at
  // all (always a first prompt), and otherwise a scratch copy of the rows the step needs.
  const T* cache = nullptr;
  size_t cache_batch_stride = 0;
  IAllocatorUniquePtr<T> staged_cache;
  if (present_kv != nullptr) {
    T* present_data = present_kv->MutableData<T>();
    cache_batch_stride = static_cast<size_t>(parameters.present_sequence_length) * head_size;
    UpdateCache(past_data, past_batch_stride, key_data, present_data, cache_batch_stride,
                gsl::span<const int>(past_rows.data(), past_rows.size()), sequence_length, head_size, tp);
    cache = present_data;
  } else if (past_kv == nullptr) {
    cache = key_data;
    cache_batch_stride = static_cast<size_t>(sequence_length) * head_size;
  } else {
    int rows = 0;
    for (int b = 0; b < batch_size; ++b) {
      rows = std::max(rows, past_rows[b] + sequence_length);
    }
    cache_batch_stride = SafeInt<size_t>(rows) * head_size;
    staged_cache = IAllocator::MakeUniquePtr<T>(allocator, SafeInt<size_t>(cache_batch_stride) * batch_size);
    UpdateCache(past_data, past_batch_stride, key_data, staged_cache.get(), cache_batch_stride,
                gsl::span<const int>(past_rows.data(), past_rows.size()), sequence_length, head_size, tp);
    cache = staged_cache.get();
  }

  LatentAttentionArgs<T> args{};
  args.query = query->Data<T>();
  args.cache = cache;
  args.cache_batch_stride = cache_batch_stride;
  args.output = output->MutableData<T>();
  args.past_rows = past_rows.data();
  args.total_rows = total_rows.data();
  args.batch_size = batch_size;
  args.sequence_length = sequence_length;
  args.num_heads = num_heads_;
  args.head_size = parameters.head_size;
  args.v_head_size = v_head_size_;
  args.v_offset = v_offset_;
  args.scale = scale_;
  args.mlas_config = &mlas_backend_kernel_selector_config_;
  return RunLatentAttention(args, allocator, tp);
}

}  // namespace contrib
}  // namespace onnxruntime
