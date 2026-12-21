// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Tests of the runtime KV cache formats of PagedAttention and DynamicSparseAttention: the operator schemas, and the
// CUDA kernels end to end. The models get their formats from SetKvCacheFormat, as exported models carry them.

#if !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(USE_CUDA)
#include <cuda_runtime.h>
#endif

#include "core/framework/kernel_type_str_resolver.h"
#include "core/framework/kv_cache_format.h"
#include "core/framework/tensor.h"
#include "core/session/IOBinding.h"
#include "core/session/inference_session.h"
#include "test/unittest_util/kv_cache_test_models.h"
#include "test/util/include/asserts.h"
#include "test/util/include/default_providers.h"
#include "test/util/include/inference_session_wrapper.h"
#include "test/util/include/test_environment.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

using namespace kv_cache;

// DynamicSparseAttention infers its present caches' physical width from the format: a packed 4-bit side stores two
// values per byte.
TEST(KvCacheFormatSchemaTest, PackedWithoutPastShapeInfersPhysicalPresentWidth) {
  auto model = BuildDynamicSparseAttentionTestModel();
  auto& graph = model->MainGraph();
  ASSERT_STATUS_OK(SetKvCacheFormat(graph, "k8v4"));
  for (const char* name : {"past_key_values.0.key", "past_key_values.0.value", "present.0.key", "present.0.value"}) {
    graph.GetNodeArg(name)->ClearShape();
  }
  graph.SetGraphResolveNeeded();
  ASSERT_STATUS_OK(graph.Resolve());
  const auto* key = graph.GetNodeArg("present.0.key")->Shape();
  const auto* value = graph.GetNodeArg("present.0.value")->Shape();
  ASSERT_NE(key, nullptr);
  ASSERT_NE(value, nullptr);
  EXPECT_EQ(key->dim(3).dim_value(), 256);
  EXPECT_EQ(value->dim(3).dim_value(), 128);
}

// The legacy T_CACHE constraint names one type for both caches, so it resolves only while K and V share one.
TEST(KvCacheFormatSchemaTest, LegacyConstraintRejectsAsymmetricPagedAttention) {
  auto model = BuildPagedAttentionTestModel(kDataTypeBFloat16, 8, 2, 128);
  auto& graph = model->MainGraph();
  ASSERT_EQ(graph.NumberOfNodes(), 1);
  const auto* node = &*graph.Nodes().begin();
  ASSERT_NE(node->Op(), nullptr);
  KernelTypeStrResolver resolver;
  ASSERT_STATUS_OK(resolver.RegisterOpSchema(*node->Op()));
  gsl::span<const ArgTypeAndIndex> args;
  ASSERT_STATUS_OK(resolver.ResolveKernelTypeStr(*node, "T_CACHE", args));

  ASSERT_STATUS_OK(SetKvCacheFormat(graph, "k=bf16|v=fp16"));
  EXPECT_FALSE(resolver.ResolveKernelTypeStr(*node, "T_CACHE", args).IsOK());
  EXPECT_STATUS_OK(resolver.ResolveKernelTypeStr(*node, "T_CACHE_K", args));
  EXPECT_STATUS_OK(resolver.ResolveKernelTypeStr(*node, "T_CACHE_V", args));
}

// The negative cases below fail through fail_shape_inference / ORT_ENFORCE, which abort in ORT_NO_EXCEPTIONS builds.
#if !defined(ORT_NO_EXCEPTIONS)
TEST(KvCacheFormatSchemaTest, PagedSideOutputRequiresScaleInput) {
  for (const bool key : {false, true}) {
    auto model = BuildPagedAttentionTestModel(kDataTypeBFloat16, 8, 2, 128);
    auto& graph = model->MainGraph();
    auto& attention = *graph.Nodes().begin();
    auto& empty = graph.GetOrCreateNodeArg("", nullptr);
    const auto type = MakeKvTestType(kDataTypeFloat16, {1, 16, 2, 1});
    auto& side_output = graph.GetOrCreateNodeArg("unmatched_side", &type);
    auto& node_outputs = attention.MutableOutputDefs();
    const size_t index = key ? 3 : 4;
    node_outputs.resize(index + 1, &empty);
    node_outputs[index] = &side_output;
    std::vector<const NodeArg*> outputs(graph.GetOutputs().begin(), graph.GetOutputs().end());
    outputs.push_back(&side_output);
    graph.SetOutputs(outputs);
    graph.SetGraphResolveNeeded();
    const auto status = graph.Resolve();
    ASSERT_FALSE(status.IsOK());
    EXPECT_NE(status.ErrorMessage().find(key ? "k_scale is required" : "v_scale is required"), std::string::npos);
  }
}
#endif  // !defined(ORT_NO_EXCEPTIONS)

#if defined(USE_CUDA)

namespace {

// FP8 and packed 4-bit KV caches are optional CUDA build features (onnxruntime_USE_FP8_KV_CACHE /
// onnxruntime_USE_INT4_KV_CACHE); end-to-end cases for formats this build lacks are skipped.
bool CudaBuildSupportsKvFormat(const char* spec) {
  KvCacheFormatPair pair;
  std::string err;
  ORT_ENFORCE(ParseKvFormatPair(spec, pair, err), err);
  for (const KvFormat* side : {&pair.k, &pair.v}) {
    [[maybe_unused]] const KvSideCodecKind kind = ClassifyKvSideCodec(*side, kDataTypeBFloat16).kind;
#if !defined(USE_FP8_KV_CACHE) || defined(DISABLE_FLOAT8_TYPES)
    if (kind == KvSideCodecKind::kFp8StaticFp32 || kind == KvSideCodecKind::kFp8PerTokenHeadFp16) return false;
#endif
#if !defined(USE_INT4_KV_CACHE)
    if (KvSideCodecStorageType(kind) == kDataTypeUint8) return false;
#endif
  }
  return true;
}

// Serializes a PagedAttention test model that carries the KV cache format `spec`.
// With `host_tier`, the model also takes host-tier caches (PagedAttention inputs 24-27).
std::string PagedAttentionModelWithFormat(const char* spec, int64_t num_heads, int64_t kv_heads, int64_t head_dim,
                                          int64_t block_size, bool with_metadata = false, bool host_tier = false) {
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, num_heads, kv_heads,
                                            head_dim, block_size, /*sparse_paged=*/false, with_metadata);
  ORT_THROW_IF_ERROR(SetKvCacheFormat(model->MainGraph(), spec));
  if (host_tier) ORT_THROW_IF_ERROR(AddKvCacheHostTier(model->MainGraph()));
  std::string model_bytes;
  ORT_ENFORCE(model->ToProto().SerializeToString(&model_bytes));
  return model_bytes;
}

std::vector<float> CpuCausalSdpaRef(const std::vector<float>& q, const std::vector<float>& k,
                                    const std::vector<float>& v, int seq_len, int num_heads,
                                    int kv_heads, int head_dim) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const int group = num_heads / kv_heads;
  std::vector<float> out(static_cast<size_t>(seq_len) * num_heads * head_dim, 0.0f);
  for (int t = 0; t < seq_len; ++t) {
    for (int h = 0; h < num_heads; ++h) {
      const int kvh = h / group;
      std::vector<float> logits(t + 1);
      float m = -1e30f;
      for (int s = 0; s <= t; ++s) {
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
          dot += q[(t * num_heads + h) * head_dim + d] * k[(s * kv_heads + kvh) * head_dim + d];
        }
        logits[s] = dot * scale;
        m = std::max(m, logits[s]);
      }
      float sum = 0.0f;
      for (int s = 0; s <= t; ++s) {
        logits[s] = std::exp(logits[s] - m);
        sum += logits[s];
      }
      for (int d = 0; d < head_dim; ++d) {
        float acc = 0.0f;
        for (int s = 0; s <= t; ++s) {
          acc += (logits[s] / sum) * v[(s * kv_heads + kvh) * head_dim + d];
        }
        out[(t * num_heads + h) * head_dim + d] = acc;
      }
    }
  }
  return out;
}

// NaN-aware running max of |actual - expected| (std::max would drop a NaN).
float MaxAbsErr(float running, float actual, float expected) {
  const float err = std::fabs(actual - expected);
  return std::isnan(err) ? std::numeric_limits<float>::infinity() : std::max(running, err);
}

OrtValue MakeCpuOrtValue(const std::vector<int64_t>& shape, MLDataType dt, void* host_ptr) {
  OrtMemoryInfo mem_info(CPU, OrtDeviceAllocator);
  OrtValue ov;
  Tensor::InitOrtValue(dt, TensorShape(shape), host_ptr, mem_info, ov);
  return ov;
}

template <typename T>
void* UploadToDevice(const std::vector<T>& v) {
  void* d = nullptr;
  ORT_ENFORCE(cudaMalloc(&d, std::max<size_t>(v.size(), 1) * sizeof(T)) == cudaSuccess);
  if (!v.empty()) ORT_ENFORCE(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
  return d;
}

template <typename T>
std::vector<T> DownloadFromDevice(const void* d, size_t count) {
  std::vector<T> v(count);
  ORT_ENFORCE(cudaMemcpy(v.data(), d, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
  return v;
}

std::vector<BFloat16> ToBf16(const std::vector<float>& src, size_t offset, size_t count) {
  std::vector<BFloat16> out(count);
  for (size_t i = 0; i < count; ++i) out[i] = BFloat16(src[offset + i]);
  return out;
}

OrtValue MakeGpuOrtValue(const std::vector<int64_t>& shape, MLDataType dt, void* dev_ptr) {
  OrtMemoryInfo mem_info(CUDA, OrtDeviceAllocator,
                         OrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT, OrtDevice::VendorIds::NVIDIA, 0));
  OrtValue ov;
  Tensor::InitOrtValue(dt, TensorShape(shape), dev_ptr, mem_info, ov);
  return ov;
}

}  // namespace

TEST(PagedAttentionKvFormatCudaTest, FivePresetsNoReExportMatchReference) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (cuda_ep == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }

  constexpr int64_t kNumHeads = 4;
  constexpr int64_t kKvHeads = 2;
  constexpr int64_t kHeadDim = 256;
  constexpr int64_t kBlockSize = 16;
  constexpr int64_t kNumBlocks = 4;
  constexpr int kSeqLen = 20;  // spans 2 blocks (prefill 19 + decode 1)

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<float> q_f32(kSeqLen * kNumHeads * kHeadDim);
  std::vector<float> k_f32(kSeqLen * kKvHeads * kHeadDim);
  std::vector<float> v_f32(kSeqLen * kKvHeads * kHeadDim);
  for (auto& x : q_f32) x = BFloat16(dist(rng)).ToFloat();
  for (auto& x : k_f32) x = BFloat16(dist(rng)).ToFloat();
  for (auto& x : v_f32) x = BFloat16(dist(rng)).ToFloat();

  const auto ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kSeqLen, static_cast<int>(kNumHeads),
                                    static_cast<int>(kKvHeads), static_cast<int>(kHeadDim));

  struct PresetCase {
    const char* name;
    float max_abs_tol;
  };
  // The reference uses unquantized BF16 Q/K/V. Allow for the observed prefill quantization error:
  // 0.0625 for both FP8 formats and approximately 0.1685 for K8V4.
  const PresetCase cases[] = {
      {"k=bf16|v=fp16", 0.02f},
      {"int8_g64", 0.04f},
      {"fp8_token_head", 0.07f},
      {"nvfp4_g16", 0.18f},
      {"k8v4", 0.18f},
      // Shorthand / non-preset combinations that must agree between caps and kernels.
      {"int8", 0.04f},                                               // per-(token, head) fp32 (experimental path)
      {"int4", 0.25f},                                               // per-(token, head) fp32 (experimental path)
      {"fp8", 0.07f},                                                // PER_TENSOR fp32 scale 1.0 (production path)
      {"k=linear;elem=int8;scale=g64;st=f16;rot=hd|v=int8", 0.04f},  // asymmetric granularity, same storage
  };

  auto ml_dt = [](int32_t dt) -> MLDataType {
    switch (dt) {
      case kDataTypeBFloat16:
        return DataTypeImpl::GetType<BFloat16>();
      case kDataTypeFloat16:
        return DataTypeImpl::GetType<MLFloat16>();
      case kDataTypeInt8:
        return DataTypeImpl::GetType<int8_t>();
      case kDataTypeUint8:
        return DataTypeImpl::GetType<uint8_t>();
#if !defined(DISABLE_FLOAT8_TYPES)
      case kDataTypeFloat8E4M3FN:
        return DataTypeImpl::GetType<Float8E4M3FN>();
#endif
      default:
        return DataTypeImpl::GetType<float>();
    }
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    if (!CudaBuildSupportsKvFormat(c.name)) {
      GTEST_LOG_(INFO) << "Skipping KV format '" << c.name << "': not enabled in this CUDA build.";
      continue;
    }
    const std::string model_bytes = PagedAttentionModelWithFormat(c.name, kNumHeads, kKvHeads, kHeadDim, kBlockSize);
    SessionOptions so;
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(sess.Initialize());

    KvCacheFormatPair pair;
    std::string perr;
    ASSERT_TRUE(ParseKvFormatPair(c.name, pair, perr)) << perr;
    const auto kl = pair.k.Layout(kHeadDim, kDataTypeBFloat16);
    const auto vl = pair.v.Layout(kHeadDim, kDataTypeBFloat16);

    const size_t k_bytes = static_cast<size_t>(kNumBlocks * kBlockSize * kKvHeads * kl.data_extent) *
                           KvTensorDataTypeSize(kl.data_type);
    const size_t v_bytes = static_cast<size_t>(kNumBlocks * kBlockSize * kKvHeads * vl.data_extent) *
                           KvTensorDataTypeSize(vl.data_type);
    const size_t ks_bytes = kl.HasSidePlane()
                                ? static_cast<size_t>(kNumBlocks * kBlockSize * kKvHeads * kl.side_extent) *
                                      KvTensorDataTypeSize(kl.side_type)
                                : 0;
    const size_t vs_bytes = vl.HasSidePlane()
                                ? static_cast<size_t>(kNumBlocks * kBlockSize * kKvHeads * vl.side_extent) *
                                      KvTensorDataTypeSize(vl.side_type)
                                : 0;

    void *k_dev = nullptr, *v_dev = nullptr, *ks_dev = nullptr, *vs_dev = nullptr;
    ASSERT_EQ(cudaMalloc(&k_dev, k_bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&v_dev, v_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(k_dev, 0, k_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(v_dev, 0, v_bytes), cudaSuccess);
    if (ks_bytes > 0) {
      ASSERT_EQ(cudaMalloc(&ks_dev, ks_bytes), cudaSuccess);
      ASSERT_EQ(cudaMemset(ks_dev, 0, ks_bytes), cudaSuccess);
    }
    if (vs_bytes > 0) {
      ASSERT_EQ(cudaMalloc(&vs_dev, vs_bytes), cudaSuccess);
      ASSERT_EQ(cudaMemset(vs_dev, 0, vs_bytes), cudaSuccess);
    }

    auto run_step = [&](int start_tok, int num_tok, std::vector<float>& step_out) {
      std::vector<BFloat16> q_bf(static_cast<size_t>(num_tok) * kNumHeads * kHeadDim);
      std::vector<BFloat16> k_bf(static_cast<size_t>(num_tok) * kKvHeads * kHeadDim);
      std::vector<BFloat16> v_bf(static_cast<size_t>(num_tok) * kKvHeads * kHeadDim);
      for (size_t i = 0; i < q_bf.size(); ++i) q_bf[i] = BFloat16(q_f32[static_cast<size_t>(start_tok) * kNumHeads * kHeadDim + i]);
      for (size_t i = 0; i < k_bf.size(); ++i) k_bf[i] = BFloat16(k_f32[static_cast<size_t>(start_tok) * kKvHeads * kHeadDim + i]);
      for (size_t i = 0; i < v_bf.size(); ++i) v_bf[i] = BFloat16(v_f32[static_cast<size_t>(start_tok) * kKvHeads * kHeadDim + i]);

      std::vector<int32_t> cu_q_h = {0, num_tok};
      std::vector<int32_t> past_h = {start_tok};
      std::vector<int32_t> bt_h = {0, 1, 2, 3};

      void *q_d = nullptr, *k_d = nullptr, *v_d = nullptr, *cu_d = nullptr, *past_d = nullptr, *bt_d = nullptr, *out_d = nullptr;
      ASSERT_EQ(cudaMalloc(&q_d, q_bf.size() * 2), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&k_d, k_bf.size() * 2), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&v_d, v_bf.size() * 2), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&cu_d, 8), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&past_d, 4), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&bt_d, 16), cudaSuccess);
      ASSERT_EQ(cudaMalloc(&out_d, q_bf.size() * 2), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(q_d, q_bf.data(), q_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(k_d, k_bf.data(), k_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(v_d, v_bf.data(), v_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(cu_d, cu_q_h.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(past_d, past_h.data(), 4, cudaMemcpyHostToDevice), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(bt_d, bt_h.data(), 16, cudaMemcpyHostToDevice), cudaSuccess);

      std::unique_ptr<IOBinding> io;
      ASSERT_STATUS_OK(sess.NewIOBinding(&io));
      ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({num_tok, kNumHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), q_d)));
      ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({num_tok, kKvHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), k_d)));
      ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({num_tok, kKvHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), v_d)));
      auto kc_ov = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kl.data_extent}, ml_dt(kl.data_type), k_dev);
      auto vc_ov = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, vl.data_extent}, ml_dt(vl.data_type), v_dev);
      ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key", kc_ov));
      ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value", vc_ov));
      ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, DataTypeImpl::GetType<int32_t>(), cu_d)));
      ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, DataTypeImpl::GetType<int32_t>(), past_d)));
      ASSERT_STATUS_OK(io->BindInput("block_table", MakeGpuOrtValue({1, kNumBlocks}, DataTypeImpl::GetType<int32_t>(), bt_d)));
      ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({num_tok, kNumHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), out_d)));
      ASSERT_STATUS_OK(io->BindOutput("present.0.key", kc_ov));
      ASSERT_STATUS_OK(io->BindOutput("present.0.value", vc_ov));
      if (ks_dev != nullptr) {
        auto ks_ov = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kl.side_extent}, ml_dt(kl.side_type), ks_dev);
        ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key_side", ks_ov));
        ASSERT_STATUS_OK(io->BindOutput("present.0.key_side", ks_ov));
      }
      if (vs_dev != nullptr) {
        auto vs_ov = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, vl.side_extent}, ml_dt(vl.side_type), vs_dev);
        ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value_side", vs_ov));
        ASSERT_STATUS_OK(io->BindOutput("present.0.value_side", vs_ov));
      }

      ASSERT_STATUS_OK(sess.Run(*io));
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      std::vector<BFloat16> out_bf(q_bf.size());
      ASSERT_EQ(cudaMemcpy(out_bf.data(), out_d, out_bf.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      step_out.resize(out_bf.size());
      for (size_t i = 0; i < out_bf.size(); ++i) step_out[i] = out_bf[i].ToFloat();

      cudaFree(q_d);
      cudaFree(k_d);
      cudaFree(v_d);
      cudaFree(cu_d);
      cudaFree(past_d);
      cudaFree(bt_d);
      cudaFree(out_d);
    };

    std::vector<float> prefill_out, decode_out;
    run_step(0, 19, prefill_out);
    run_step(19, 1, decode_out);

    // The 19-token prefill runs the multi-token append and attention kernels; check it against the same reference.
    float prefill_err = 0.0f;
    for (size_t i = 0; i < prefill_out.size(); ++i) {
      prefill_err = MaxAbsErr(prefill_err, prefill_out[i], ref[i]);
    }
    EXPECT_LE(prefill_err, c.max_abs_tol) << "Preset " << c.name << " prefill max_abs_err=" << prefill_err;

    float max_err = 0.0f;
    for (size_t i = 0; i < decode_out.size(); ++i) {
      const float expected = ref[static_cast<size_t>(19) * kNumHeads * kHeadDim + i];
      max_err = MaxAbsErr(max_err, decode_out[i], expected);
    }
    EXPECT_LE(max_err, c.max_abs_tol) << "Preset " << c.name << " max_abs_err=" << max_err;

    cudaFree(k_dev);
    cudaFree(v_dev);
    if (ks_dev) cudaFree(ks_dev);
    if (vs_dev) cudaFree(vs_dev);
  }
}

TEST(PagedAttentionKvFormatCudaTest, TieredDenseStreamingStagedAndZeroCopyMatchAllDevice) {
  auto cuda_ep = DefaultCudaExecutionProvider();
  if (cuda_ep == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }

  constexpr int64_t kNumHeads = 4;
  constexpr int64_t kKvHeads = 2;
  constexpr int64_t kHeadDim = 256;
  constexpr int64_t kBlockSize = 16;
  constexpr int64_t kDevBlocks = 2;
  constexpr int64_t kHostBlocks = 2;
  constexpr int kSeqLen = 33;  // 2 host blocks (tokens 0..31) + 1 token in device block 0

  const std::string model_bytes = PagedAttentionModelWithFormat("k=bf16|v=fp16", kNumHeads, kKvHeads, kHeadDim,
                                                                kBlockSize, /*with_metadata=*/false,
                                                                /*host_tier=*/true);

  std::mt19937 rng(7);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<float> q_f32(kSeqLen * kNumHeads * kHeadDim);
  std::vector<float> k_f32(kSeqLen * kKvHeads * kHeadDim);
  std::vector<float> v_f32(kSeqLen * kKvHeads * kHeadDim);
  for (auto& x : q_f32) x = BFloat16(dist(rng)).ToFloat();
  for (auto& x : k_f32) x = BFloat16(dist(rng)).ToFloat();
  for (auto& x : v_f32) x = BFloat16(dist(rng)).ToFloat();

  const auto ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kSeqLen, static_cast<int>(kNumHeads),
                                    static_cast<int>(kKvHeads), static_cast<int>(kHeadDim));

  for (const char* dense_mode : {"staged", "zero_copy"}) {
    SCOPED_TRACE(dense_mode);
    SessionOptions so;
    ASSERT_STATUS_OK(so.config_options.AddConfigEntry("ep.cuda.kv_stream_dense_mode", dense_mode));
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(sess.Initialize());

    const size_t blk_elems = static_cast<size_t>(kBlockSize * kKvHeads * kHeadDim);
    const size_t dev_bytes = kDevBlocks * blk_elems * 2;
    const size_t host_bytes = kHostBlocks * blk_elems * 2;

    void *k_dev = nullptr, *v_dev = nullptr;
    void *k_host_h = nullptr, *k_host_d = nullptr, *v_host_h = nullptr, *v_host_d = nullptr;
    ASSERT_EQ(cudaMalloc(&k_dev, dev_bytes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&v_dev, dev_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(k_dev, 0, dev_bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(v_dev, 0, dev_bytes), cudaSuccess);
    ASSERT_EQ(cudaHostAlloc(&k_host_h, host_bytes, cudaHostAllocMapped | cudaHostAllocPortable), cudaSuccess);
    ASSERT_EQ(cudaHostAlloc(&v_host_h, host_bytes, cudaHostAllocMapped | cudaHostAllocPortable), cudaSuccess);
    ASSERT_EQ(cudaHostGetDevicePointer(&k_host_d, k_host_h, 0), cudaSuccess);
    ASSERT_EQ(cudaHostGetDevicePointer(&v_host_d, v_host_h, 0), cudaSuccess);

    auto* kh_bf = static_cast<BFloat16*>(k_host_h);
    auto* vh_fp = static_cast<MLFloat16*>(v_host_h);
    for (int t = 0; t < 32; ++t) {
      for (int h = 0; h < kKvHeads; ++h) {
        for (int d = 0; d < kHeadDim; ++d) {
          const size_t idx = (static_cast<size_t>(t) * kKvHeads + h) * kHeadDim + d;
          kh_bf[idx] = BFloat16(k_f32[idx]);
          vh_fp[idx] = MLFloat16(v_f32[idx]);
        }
      }
    }

    std::vector<BFloat16> q_bf(kNumHeads * kHeadDim), k_bf(kKvHeads * kHeadDim), v_bf(kKvHeads * kHeadDim);
    for (size_t i = 0; i < q_bf.size(); ++i) q_bf[i] = BFloat16(q_f32[32 * kNumHeads * kHeadDim + i]);
    for (size_t i = 0; i < k_bf.size(); ++i) k_bf[i] = BFloat16(k_f32[32 * kKvHeads * kHeadDim + i]);
    for (size_t i = 0; i < v_bf.size(); ++i) v_bf[i] = BFloat16(v_f32[32 * kKvHeads * kHeadDim + i]);
    std::vector<int32_t> cu_q_h = {0, 1};
    std::vector<int32_t> past_h = {32};
    std::vector<int32_t> bt_h = {static_cast<int32_t>(kDevBlocks + 0), static_cast<int32_t>(kDevBlocks + 1), 0, -1};

    void *q_d = nullptr, *k_d = nullptr, *v_d = nullptr, *cu_d = nullptr, *past_d = nullptr, *bt_d = nullptr, *out_d = nullptr;
    ASSERT_EQ(cudaMalloc(&q_d, q_bf.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&k_d, k_bf.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&v_d, v_bf.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&cu_d, 8), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&past_d, 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&bt_d, 16), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&out_d, q_bf.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(q_d, q_bf.data(), q_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(k_d, k_bf.data(), k_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(v_d, v_bf.data(), v_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(cu_d, cu_q_h.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(past_d, past_h.data(), 4, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(bt_d, bt_h.data(), 16, cudaMemcpyHostToDevice), cudaSuccess);

    std::unique_ptr<IOBinding> io;
    ASSERT_STATUS_OK(sess.NewIOBinding(&io));
    ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({1, kNumHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), q_d)));
    ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({1, kKvHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), k_d)));
    ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({1, kKvHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), v_d)));
    auto kc_ov = MakeGpuOrtValue({kDevBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<BFloat16>(), k_dev);
    auto vc_ov = MakeGpuOrtValue({kDevBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<MLFloat16>(), v_dev);
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key", kc_ov));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value", vc_ov));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key_host", MakeGpuOrtValue({kHostBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<BFloat16>(), k_host_d)));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value_host", MakeGpuOrtValue({kHostBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<MLFloat16>(), v_host_d)));
    ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, DataTypeImpl::GetType<int32_t>(), cu_d)));
    ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, DataTypeImpl::GetType<int32_t>(), past_d)));
    ASSERT_STATUS_OK(io->BindInput("block_table", MakeGpuOrtValue({1, 4}, DataTypeImpl::GetType<int32_t>(), bt_d)));
    ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({1, kNumHeads * kHeadDim}, DataTypeImpl::GetType<BFloat16>(), out_d)));
    ASSERT_STATUS_OK(io->BindOutput("present.0.key", kc_ov));
    ASSERT_STATUS_OK(io->BindOutput("present.0.value", vc_ov));

    ASSERT_STATUS_OK(sess.Run(*io));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<BFloat16> out_bf(q_bf.size());
    ASSERT_EQ(cudaMemcpy(out_bf.data(), out_d, out_bf.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    float max_err = 0.0f;
    for (size_t i = 0; i < out_bf.size(); ++i) {
      max_err = MaxAbsErr(max_err, out_bf[i].ToFloat(), ref[32 * kNumHeads * kHeadDim + i]);
    }
    EXPECT_LE(max_err, 0.02f) << "Tiered dense_mode=" << dense_mode << " max_abs_err=" << max_err;

    cudaFree(q_d);
    cudaFree(k_d);
    cudaFree(v_d);
    cudaFree(cu_d);
    cudaFree(past_d);
    cudaFree(bt_d);
    cudaFree(out_d);
    cudaFree(k_dev);
    cudaFree(v_dev);
    cudaFreeHost(k_host_h);
    cudaFreeHost(v_host_h);
  }
}

// Quantized formats with side planes + host tiering (the side planes must be tiered too). The staged result must not
// depend on the stage budget: pages beyond it are read from the host directly, and sequences that share a prefix
// share its stage slots, so a stage sized to the distinct pages suffices.
TEST(PagedAttentionKvFormatCudaTest, TieredQuantizedStreamingStageBudgetAndSharedPrefix) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kNumHeads = 4;
  constexpr int64_t kKvHeads = 2;
  constexpr int64_t kHeadDim = 256;
  constexpr int64_t kBlockSize = 16;
  constexpr int64_t kHostBlocks = 2;
  constexpr int kSeqLen = 33;  // tokens 0..31 in two host blocks, token 32 appended to device block 0

  std::mt19937 rng(11);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<float> q_f32(kSeqLen * kNumHeads * kHeadDim), k_f32(kSeqLen * kKvHeads * kHeadDim),
      v_f32(kSeqLen * kKvHeads * kHeadDim);
  for (auto& x : q_f32) x = BFloat16(dist(rng)).ToFloat();
  for (auto& x : k_f32) x = BFloat16(dist(rng)).ToFloat();
  for (auto& x : v_f32) x = BFloat16(dist(rng)).ToFloat();
  const auto ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kSeqLen, static_cast<int>(kNumHeads),
                                    static_cast<int>(kKvHeads), static_cast<int>(kHeadDim));

  auto ml_dt = [](int32_t dt) -> MLDataType {
    switch (dt) {
      case kDataTypeInt8:
        return DataTypeImpl::GetType<int8_t>();
      case kDataTypeUint8:
        return DataTypeImpl::GetType<uint8_t>();
#if !defined(DISABLE_FLOAT8_TYPES)
      case kDataTypeFloat8E4M3FN:
        return DataTypeImpl::GetType<Float8E4M3FN>();
#endif
      case kDataTypeFloat16:
        return DataTypeImpl::GetType<MLFloat16>();
      default:
        return DataTypeImpl::GetType<BFloat16>();
    }
  };
  auto upload = [](const std::vector<float>& src, size_t offset, size_t count) {
    std::vector<BFloat16> tmp(count);
    for (size_t i = 0; i < count; ++i) tmp[i] = BFloat16(src[offset + i]);
    void* d = nullptr;
    ORT_ENFORCE(cudaMalloc(&d, count * 2) == cudaSuccess);
    ORT_ENFORCE(cudaMemcpy(d, tmp.data(), count * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    return d;
  };
  auto upload_i32 = [](const std::vector<int32_t>& v) {
    void* d = nullptr;
    ORT_ENFORCE(cudaMalloc(&d, v.size() * 4) == cudaSuccess);
    ORT_ENFORCE(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess);
    return d;
  };

  for (const char* preset : {"int8_g64", "k8v4"}) {
    SCOPED_TRACE(preset);
    if (!CudaBuildSupportsKvFormat(preset)) {
      GTEST_LOG_(INFO) << "Skipping KV format '" << preset << "': not enabled in this CUDA build.";
      continue;
    }
    KvCacheFormatPair pair;
    ASSERT_TRUE(ResolveKvPreset(preset, pair));
    // Per-tensor layout: K data, V data, K side, V side.
    const KvRowLayout rows[4] = {pair.k.Layout(kHeadDim, kDataTypeBFloat16), pair.v.Layout(kHeadDim, kDataTypeBFloat16),
                                 pair.k.Layout(kHeadDim, kDataTypeBFloat16), pair.v.Layout(kHeadDim, kDataTypeBFloat16)};
    auto extent = [&](int t) { return t < 2 ? rows[t].data_extent : rows[t].side_extent; };
    auto dtype = [&](int t) { return t < 2 ? rows[t].data_type : rows[t].side_type; };
    auto block_bytes = [&](int t) {
      return static_cast<size_t>(kBlockSize * kKvHeads * extent(t)) * KvTensorDataTypeSize(dtype(t));
    };
    const char* in_names[4] = {"past_key_values.0.key", "past_key_values.0.value", "past_key_values.0.key_side",
                               "past_key_values.0.value_side"};
    const char* out_names[4] = {"present.0.key", "present.0.value", "present.0.key_side", "present.0.value_side"};

    const std::string device_model = PagedAttentionModelWithFormat(preset, kNumHeads, kKvHeads, kHeadDim, kBlockSize);
    const std::string tiered_model = PagedAttentionModelWithFormat(preset, kNumHeads, kKvHeads, kHeadDim, kBlockSize,
                                                                   /*with_metadata=*/false, /*host_tier=*/true);

    // 1) Encode the 32-token prefix with a device-only session, then move blocks 0/1 to mapped host memory.
    void* host_h[4] = {};
    void* host_d[4] = {};
    {
      SessionOptions so;
      InferenceSessionWrapper sess{so, GetEnvironment()};
      ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
      ASSERT_STATUS_OK(sess.Load(device_model.data(), static_cast<int>(device_model.size())));
      ASSERT_STATUS_OK(sess.Initialize());
      constexpr int64_t kBlocks = 4;
      void* dev[4] = {};
      std::unique_ptr<IOBinding> io;
      ASSERT_STATUS_OK(sess.NewIOBinding(&io));
      for (int t = 0; t < 4; ++t) {
        ASSERT_EQ(cudaMalloc(&dev[t], kBlocks * block_bytes(t)), cudaSuccess);
        ASSERT_EQ(cudaMemset(dev[t], 0, kBlocks * block_bytes(t)), cudaSuccess);
        auto ov = MakeGpuOrtValue({kBlocks, kBlockSize, kKvHeads, extent(t)}, ml_dt(dtype(t)), dev[t]);
        ASSERT_STATUS_OK(io->BindInput(in_names[t], ov));
        ASSERT_STATUS_OK(io->BindOutput(out_names[t], ov));
      }
      void* q_d = upload(q_f32, 0, 32 * kNumHeads * kHeadDim);
      void* k_d = upload(k_f32, 0, 32 * kKvHeads * kHeadDim);
      void* v_d = upload(v_f32, 0, 32 * kKvHeads * kHeadDim);
      void* cu_d = upload_i32({0, 32});
      void* past_d = upload_i32({0});
      void* bt_d = upload_i32({0, 1, 2, 3});
      void* out_d = nullptr;
      ASSERT_EQ(cudaMalloc(&out_d, 32 * kNumHeads * kHeadDim * 2), cudaSuccess);
      ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({32, kNumHeads * kHeadDim}, ml_dt(0), q_d)));
      ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({32, kKvHeads * kHeadDim}, ml_dt(0), k_d)));
      ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({32, kKvHeads * kHeadDim}, ml_dt(0), v_d)));
      ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, DataTypeImpl::GetType<int32_t>(), cu_d)));
      ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, DataTypeImpl::GetType<int32_t>(), past_d)));
      ASSERT_STATUS_OK(io->BindInput("block_table", MakeGpuOrtValue({1, 4}, DataTypeImpl::GetType<int32_t>(), bt_d)));
      ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({32, kNumHeads * kHeadDim}, ml_dt(0), out_d)));
      ASSERT_STATUS_OK(sess.Run(*io));
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      for (int t = 0; t < 4; ++t) {
        const size_t bytes = kHostBlocks * block_bytes(t);
        ASSERT_EQ(cudaHostAlloc(&host_h[t], bytes, cudaHostAllocMapped | cudaHostAllocPortable), cudaSuccess);
        ASSERT_EQ(cudaHostGetDevicePointer(&host_d[t], host_h[t], 0), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(host_h[t], dev[t], bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        cudaFree(dev[t]);
      }
      for (void* p : {q_d, k_d, v_d, cu_d, past_d, bt_d, out_d}) cudaFree(p);
    }

    // 2) Decode token 32 with the prefix on the host tier. "partial_stage" stages one of the two host pages and reads
    // the other from the host; "shared_prefix" decodes two sequences that share both host pages with a stage that
    // holds exactly the two distinct pages.
    const size_t one_block = block_bytes(0) + block_bytes(1) + block_bytes(2) + block_bytes(3);
    for (const char* mode : {"staged", "zero_copy", "partial_stage", "shared_prefix"}) {
      SCOPED_TRACE(mode);
      const std::string_view m = mode;
      const int batch_rows = m == "shared_prefix" ? 2 : 1;
      SessionOptions so;
      ASSERT_STATUS_OK(so.config_options.AddConfigEntry("ep.cuda.kv_stream_dense_mode",
                                                        m == "zero_copy" ? "zero_copy" : "staged"));
      if (m == "partial_stage" || m == "shared_prefix") {
        const size_t stage_bytes = (m == "partial_stage" ? 1 : 2) * one_block;
        ASSERT_STATUS_OK(so.config_options.AddConfigEntry("ep.cuda.kv_stream_stage_bytes",
                                                          std::to_string(stage_bytes).c_str()));
      }
      InferenceSessionWrapper sess{so, GetEnvironment()};
      ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
      ASSERT_STATUS_OK(sess.Load(tiered_model.data(), static_cast<int>(tiered_model.size())));
      ASSERT_STATUS_OK(sess.Initialize());

      constexpr int64_t kDevBlocks = 2;
      void* dev[4] = {};
      std::unique_ptr<IOBinding> io;
      ASSERT_STATUS_OK(sess.NewIOBinding(&io));
      for (int t = 0; t < 4; ++t) {
        ASSERT_EQ(cudaMalloc(&dev[t], kDevBlocks * block_bytes(t)), cudaSuccess);
        ASSERT_EQ(cudaMemset(dev[t], 0, kDevBlocks * block_bytes(t)), cudaSuccess);
        auto ov = MakeGpuOrtValue({kDevBlocks, kBlockSize, kKvHeads, extent(t)}, ml_dt(dtype(t)), dev[t]);
        ASSERT_STATUS_OK(io->BindInput(in_names[t], ov));
        ASSERT_STATUS_OK(io->BindOutput(out_names[t], ov));
        ASSERT_STATUS_OK(io->BindInput(std::string(in_names[t]) + "_host",
                                       MakeGpuOrtValue({kHostBlocks, kBlockSize, kKvHeads, extent(t)},
                                                       ml_dt(dtype(t)), host_d[t])));
      }
      // Every row appends the same token 32 into its own device block after the shared host prefix.
      std::vector<float> q_rows, k_rows, v_rows;
      std::vector<int32_t> cu = {0}, past, bt;
      for (int r = 0; r < batch_rows; ++r) {
        q_rows.insert(q_rows.end(), q_f32.begin() + 32 * kNumHeads * kHeadDim, q_f32.begin() + 33 * kNumHeads * kHeadDim);
        k_rows.insert(k_rows.end(), k_f32.begin() + 32 * kKvHeads * kHeadDim, k_f32.begin() + 33 * kKvHeads * kHeadDim);
        v_rows.insert(v_rows.end(), v_f32.begin() + 32 * kKvHeads * kHeadDim, v_f32.begin() + 33 * kKvHeads * kHeadDim);
        cu.push_back(r + 1);
        past.push_back(32);
        bt.insert(bt.end(), {static_cast<int32_t>(kDevBlocks), static_cast<int32_t>(kDevBlocks + 1), r, -1});
      }
      void* q_d = upload(q_rows, 0, q_rows.size());
      void* k_d = upload(k_rows, 0, k_rows.size());
      void* v_d = upload(v_rows, 0, v_rows.size());
      void* cu_d = upload_i32(cu);
      void* past_d = upload_i32(past);
      void* bt_d = upload_i32(bt);
      void* out_d = nullptr;
      ASSERT_EQ(cudaMalloc(&out_d, batch_rows * kNumHeads * kHeadDim * 2), cudaSuccess);
      ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({batch_rows, kNumHeads * kHeadDim}, ml_dt(0), q_d)));
      ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({batch_rows, kKvHeads * kHeadDim}, ml_dt(0), k_d)));
      ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({batch_rows, kKvHeads * kHeadDim}, ml_dt(0), v_d)));
      ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({batch_rows + 1}, DataTypeImpl::GetType<int32_t>(), cu_d)));
      ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({batch_rows}, DataTypeImpl::GetType<int32_t>(), past_d)));
      ASSERT_STATUS_OK(io->BindInput("block_table", MakeGpuOrtValue({batch_rows, 4}, DataTypeImpl::GetType<int32_t>(), bt_d)));
      ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({batch_rows, kNumHeads * kHeadDim}, ml_dt(0), out_d)));

      // Run twice: a second step must not report an error left behind by the first.
      for (int step = 0; step < 2; ++step) {
        ASSERT_STATUS_OK(sess.Run(*io));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<BFloat16> out_bf(batch_rows * kNumHeads * kHeadDim);
        ASSERT_EQ(cudaMemcpy(out_bf.data(), out_d, out_bf.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
        float max_err = 0.0f;
        for (size_t i = 0; i < out_bf.size(); ++i) {
          const float expected = ref[32 * kNumHeads * kHeadDim + i % (kNumHeads * kHeadDim)];
          max_err = MaxAbsErr(max_err, out_bf[i].ToFloat(), expected);
        }
        EXPECT_LE(max_err, std::string_view(preset) == "k8v4" ? 0.16f : 0.04f) << "max_abs_err=" << max_err;
      }
      for (void* p : {q_d, k_d, v_d, cu_d, past_d, bt_d, out_d}) cudaFree(p);
      for (void* p : dev) cudaFree(p);
    }
    for (void* p : host_h) cudaFreeHost(p);
  }
}

// attention_metadata[2] == -2 (append-only) on the runtime-format path appends the new tokens and returns zeros,
// with both device-only and host-tiered caches; the next step then attends over the appended tokens.
TEST(PagedAttentionKvFormatCudaTest, AppendOnlyMetadataAppendsAndReturnsZeros) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kNumHeads = 4, kKvHeads = 2, kHeadDim = 256, kBlockSize = 16;
  constexpr int kSeqLen = 34;
  const int64_t q_width = kNumHeads * kHeadDim;
  const int64_t kv_width = kKvHeads * kHeadDim;

  std::mt19937 rng(5);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<float> q_f32(kSeqLen * q_width), k_f32(kSeqLen * kv_width), v_f32(kSeqLen * kv_width);
  for (auto* vec : {&q_f32, &k_f32, &v_f32}) {
    for (auto& x : *vec) x = BFloat16(dist(rng)).ToFloat();
  }
  const auto ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kSeqLen, static_cast<int>(kNumHeads),
                                    static_cast<int>(kKvHeads), static_cast<int>(kHeadDim));
  const size_t blk_elems = static_cast<size_t>(kBlockSize * kv_width);

  for (const bool host_tier : {false, true}) {
    SCOPED_TRACE(host_tier ? "host-tiered" : "device");
    const std::string model_bytes = PagedAttentionModelWithFormat("k=bf16|v=fp16", kNumHeads, kKvHeads, kHeadDim,
                                                                  kBlockSize, /*with_metadata=*/true, host_tier);
    SessionOptions so;
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(sess.Initialize());

    // Device-only: 4 device blocks, append-only prefill of tokens 0..19, then decode token 20.
    // Host-tiered: tokens 0..31 in 2 host blocks, append-only token 32 into device block 0, then decode token 33.
    const int64_t dev_blocks = host_tier ? 2 : 4;
    const int64_t host_blocks = 2;
    const int prefix = host_tier ? 32 : 0;
    const int append_len = host_tier ? 1 : 20;
    const int decode_pos = prefix + append_len;
    const std::vector<int32_t> bt = host_tier ? std::vector<int32_t>{2, 3, 0, -1} : std::vector<int32_t>{0, 1, 2, 3};

    void* k_dev = UploadToDevice(std::vector<BFloat16>(dev_blocks * blk_elems, BFloat16(0.0f)));
    void* v_dev = UploadToDevice(std::vector<MLFloat16>(dev_blocks * blk_elems, MLFloat16(0.0f)));
    void *k_host_h = nullptr, *v_host_h = nullptr, *k_host_d = nullptr, *v_host_d = nullptr;
    if (host_tier) {
      ASSERT_EQ(cudaHostAlloc(&k_host_h, host_blocks * blk_elems * 2, cudaHostAllocMapped | cudaHostAllocPortable),
                cudaSuccess);
      ASSERT_EQ(cudaHostAlloc(&v_host_h, host_blocks * blk_elems * 2, cudaHostAllocMapped | cudaHostAllocPortable),
                cudaSuccess);
      ASSERT_EQ(cudaHostGetDevicePointer(&k_host_d, k_host_h, 0), cudaSuccess);
      ASSERT_EQ(cudaHostGetDevicePointer(&v_host_d, v_host_h, 0), cudaSuccess);
      for (size_t i = 0; i < static_cast<size_t>(prefix) * kv_width; ++i) {
        static_cast<BFloat16*>(k_host_h)[i] = BFloat16(k_f32[i]);
        static_cast<MLFloat16*>(v_host_h)[i] = MLFloat16(v_f32[i]);
      }
    }

    auto run_step = [&](int start, int count, bool append_only, std::vector<float>& out) {
      void* q_d = UploadToDevice(ToBf16(q_f32, start * q_width, count * q_width));
      void* k_d = UploadToDevice(ToBf16(k_f32, start * kv_width, count * kv_width));
      void* v_d = UploadToDevice(ToBf16(v_f32, start * kv_width, count * kv_width));
      void* cu_d = UploadToDevice(std::vector<int32_t>{0, count});
      void* past_d = UploadToDevice(std::vector<int32_t>{start});
      void* bt_d = UploadToDevice(bt);
      void* out_d = UploadToDevice(std::vector<BFloat16>(count * q_width, BFloat16(1.0f)));
      std::vector<int32_t> metadata = {count, start + count, append_only ? -2 : 0};
      std::unique_ptr<IOBinding> io;
      ASSERT_STATUS_OK(sess.NewIOBinding(&io));
      ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({count, q_width}, DataTypeImpl::GetType<BFloat16>(), q_d)));
      ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({count, kv_width}, DataTypeImpl::GetType<BFloat16>(), k_d)));
      ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({count, kv_width}, DataTypeImpl::GetType<BFloat16>(), v_d)));
      auto kc = MakeGpuOrtValue({dev_blocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<BFloat16>(), k_dev);
      auto vc = MakeGpuOrtValue({dev_blocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<MLFloat16>(), v_dev);
      ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key", kc));
      ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value", vc));
      ASSERT_STATUS_OK(io->BindOutput("present.0.key", kc));
      ASSERT_STATUS_OK(io->BindOutput("present.0.value", vc));
      if (host_tier) {
        ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key_host",
                                       MakeGpuOrtValue({host_blocks, kBlockSize, kKvHeads, kHeadDim},
                                                       DataTypeImpl::GetType<BFloat16>(), k_host_d)));
        ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value_host",
                                       MakeGpuOrtValue({host_blocks, kBlockSize, kKvHeads, kHeadDim},
                                                       DataTypeImpl::GetType<MLFloat16>(), v_host_d)));
      }
      ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, DataTypeImpl::GetType<int32_t>(), cu_d)));
      ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, DataTypeImpl::GetType<int32_t>(), past_d)));
      ASSERT_STATUS_OK(io->BindInput("block_table",
                                     MakeGpuOrtValue({1, 4}, DataTypeImpl::GetType<int32_t>(), bt_d)));
      ASSERT_STATUS_OK(io->BindInput("attention_metadata",
                                     MakeCpuOrtValue({3}, DataTypeImpl::GetType<int32_t>(), metadata.data())));
      ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({count, q_width}, DataTypeImpl::GetType<BFloat16>(), out_d)));
      ASSERT_STATUS_OK(sess.Run(*io));
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto out_bf = DownloadFromDevice<BFloat16>(out_d, static_cast<size_t>(count * q_width));
      out.resize(out_bf.size());
      for (size_t i = 0; i < out_bf.size(); ++i) out[i] = out_bf[i].ToFloat();
      for (void* p : {q_d, k_d, v_d, cu_d, past_d, bt_d, out_d}) cudaFree(p);
    };

    std::vector<float> append_out, decode_out;
    run_step(prefix, append_len, /*append_only=*/true, append_out);
    for (float x : append_out) ASSERT_EQ(x, 0.0f);
    run_step(decode_pos, 1, /*append_only=*/false, decode_out);
    float max_err = 0.0f;
    for (size_t i = 0; i < decode_out.size(); ++i) {
      max_err = MaxAbsErr(max_err, decode_out[i], ref[static_cast<size_t>(decode_pos) * q_width + i]);
    }
    EXPECT_LE(max_err, 0.02f) << "max_abs_err=" << max_err;

    cudaFree(k_dev);
    cudaFree(v_dev);
    if (k_host_h != nullptr) cudaFreeHost(k_host_h);
    if (v_host_h != nullptr) cudaFreeHost(v_host_h);
  }
}

// An all-linear (-2) tree_parent_ids input is plain causal attention on the runtime-format path, as on the standard
// path; real tree rows are rejected.
TEST(PagedAttentionKvFormatCudaTest, AllLinearTreeParentIdsRunOnRuntimeFormatPath) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kNumHeads = 4, kKvHeads = 2, kHeadDim = 256, kBlockSize = 16, kNumBlocks = 2;
  constexpr int kSeqLen = 20;
  const int64_t q_width = kNumHeads * kHeadDim;
  const int64_t kv_width = kKvHeads * kHeadDim;
  auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, kNumHeads, kKvHeads,
                                            kHeadDim, kBlockSize);
  ASSERT_STATUS_OK(SetKvCacheFormat(model->MainGraph(), "k=bf16|v=fp16"));
  AttachNodeInput(model->MainGraph(), "PagedAttention", 23, "tree_parent_ids",
                  MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_INT32, {-1}, {"num_tokens"}));
  std::string model_bytes;
  ASSERT_TRUE(model->ToProto().SerializeToString(&model_bytes));

  std::mt19937 rng(17);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<float> q_f32(kSeqLen * q_width), k_f32(kSeqLen * kv_width), v_f32(kSeqLen * kv_width);
  for (auto* vec : {&q_f32, &k_f32, &v_f32}) {
    for (auto& x : *vec) x = BFloat16(dist(rng)).ToFloat();
  }
  const auto ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kSeqLen, static_cast<int>(kNumHeads),
                                    static_cast<int>(kKvHeads), static_cast<int>(kHeadDim));

  SessionOptions so;
  InferenceSessionWrapper sess{so, GetEnvironment()};
  ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(sess.Initialize());

  for (const bool linear : {true, false}) {
    SCOPED_TRACE(linear ? "all-linear" : "tree rows");
    const size_t cache_elems = static_cast<size_t>(kNumBlocks * kBlockSize * kv_width);
    void* k_dev = UploadToDevice(std::vector<BFloat16>(cache_elems, BFloat16(0.0f)));
    void* v_dev = UploadToDevice(std::vector<MLFloat16>(cache_elems, MLFloat16(0.0f)));
    void* q_d = UploadToDevice(ToBf16(q_f32, 0, q_f32.size()));
    void* k_d = UploadToDevice(ToBf16(k_f32, 0, k_f32.size()));
    void* v_d = UploadToDevice(ToBf16(v_f32, 0, v_f32.size()));
    void* cu_d = UploadToDevice(std::vector<int32_t>{0, kSeqLen});
    void* past_d = UploadToDevice(std::vector<int32_t>{0});
    void* bt_d = UploadToDevice(std::vector<int32_t>{0, 1});
    std::vector<int32_t> parents(kSeqLen, -2);
    if (!linear) {
      parents[0] = -1;
      for (int t = 1; t < kSeqLen; ++t) parents[t] = t - 1;
    }
    void* tree_d = UploadToDevice(parents);
    void* out_d = UploadToDevice(std::vector<BFloat16>(kSeqLen * q_width, BFloat16(0.0f)));
    std::unique_ptr<IOBinding> io;
    ASSERT_STATUS_OK(sess.NewIOBinding(&io));
    auto bf16 = DataTypeImpl::GetType<BFloat16>();
    auto i32 = DataTypeImpl::GetType<int32_t>();
    ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({kSeqLen, q_width}, bf16, q_d)));
    ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({kSeqLen, kv_width}, bf16, k_d)));
    ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({kSeqLen, kv_width}, bf16, v_d)));
    auto kc = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kHeadDim}, bf16, k_dev);
    auto vc = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<MLFloat16>(), v_dev);
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key", kc));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value", vc));
    ASSERT_STATUS_OK(io->BindOutput("present.0.key", kc));
    ASSERT_STATUS_OK(io->BindOutput("present.0.value", vc));
    ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, i32, cu_d)));
    ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, i32, past_d)));
    ASSERT_STATUS_OK(io->BindInput("block_table", MakeGpuOrtValue({1, kNumBlocks}, i32, bt_d)));
    ASSERT_STATUS_OK(io->BindInput("tree_parent_ids", MakeGpuOrtValue({kSeqLen}, i32, tree_d)));
    ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({kSeqLen, q_width}, bf16, out_d)));
    const auto st = sess.Run(*io);
    if (linear) {
      ASSERT_STATUS_OK(st);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto out_bf = DownloadFromDevice<BFloat16>(out_d, static_cast<size_t>(kSeqLen * q_width));
      float max_err = 0.0f;
      for (size_t i = 0; i < out_bf.size(); ++i) max_err = MaxAbsErr(max_err, out_bf[i].ToFloat(), ref[i]);
      EXPECT_LE(max_err, 0.02f) << "max_abs_err=" << max_err;
    } else {
      ASSERT_FALSE(st.IsOK());
      EXPECT_NE(st.ErrorMessage().find("tree_parent_ids"), std::string::npos) << st.ErrorMessage();
    }
    for (void* p : {k_dev, v_dev, q_d, k_d, v_d, cu_d, past_d, bt_d, tree_d, out_d}) cudaFree(p);
  }
}

// Concurrent Run() calls on one session (each on its own stream) with different host-tier prefixes: the dense
// staging buffer belongs to the call, so neither run can read the other's staged pages.
TEST(PagedAttentionKvFormatCudaTest, TieredStagingIsPerRunUnderConcurrentRuns) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kNumHeads = 4, kKvHeads = 2, kHeadDim = 256, kBlockSize = 16, kDevBlocks = 2, kHostBlocks = 2;
  constexpr int kSeqLen = 33;
  constexpr int kThreads = 2;
  constexpr int kIterations = 16;
  const int64_t q_width = kNumHeads * kHeadDim;
  const int64_t kv_width = kKvHeads * kHeadDim;
  const size_t blk_elems = static_cast<size_t>(kBlockSize * kv_width);

  const std::string model_bytes = PagedAttentionModelWithFormat("k=bf16|v=fp16", kNumHeads, kKvHeads, kHeadDim,
                                                                kBlockSize, /*with_metadata=*/false,
                                                                /*host_tier=*/true);
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry("ep.cuda.kv_stream_dense_mode", "staged"));
  InferenceSessionWrapper sess{so, GetEnvironment()};
  ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ASSERT_STATUS_OK(sess.Initialize());

  struct Worker {
    std::vector<float> ref;
    std::unique_ptr<IOBinding> io;
    std::vector<void*> device_buffers;
    void* k_host_h = nullptr;
    void* v_host_h = nullptr;
    void* out_d = nullptr;
    float max_err = 0.0f;
    Status status;
  };
  Worker workers[kThreads];
  for (int w = 0; w < kThreads; ++w) {
    Worker& wk = workers[w];
    std::mt19937 rng(100 + w);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> q_f32(kSeqLen * q_width), k_f32(kSeqLen * kv_width), v_f32(kSeqLen * kv_width);
    for (auto* vec : {&q_f32, &k_f32, &v_f32}) {
      for (auto& x : *vec) x = BFloat16(dist(rng)).ToFloat();
    }
    wk.ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kSeqLen, static_cast<int>(kNumHeads), static_cast<int>(kKvHeads),
                              static_cast<int>(kHeadDim));
    void *k_host_d = nullptr, *v_host_d = nullptr;
    ASSERT_EQ(cudaHostAlloc(&wk.k_host_h, kHostBlocks * blk_elems * 2, cudaHostAllocMapped | cudaHostAllocPortable),
              cudaSuccess);
    ASSERT_EQ(cudaHostAlloc(&wk.v_host_h, kHostBlocks * blk_elems * 2, cudaHostAllocMapped | cudaHostAllocPortable),
              cudaSuccess);
    ASSERT_EQ(cudaHostGetDevicePointer(&k_host_d, wk.k_host_h, 0), cudaSuccess);
    ASSERT_EQ(cudaHostGetDevicePointer(&v_host_d, wk.v_host_h, 0), cudaSuccess);
    for (size_t i = 0; i < 32 * static_cast<size_t>(kv_width); ++i) {
      static_cast<BFloat16*>(wk.k_host_h)[i] = BFloat16(k_f32[i]);
      static_cast<MLFloat16*>(wk.v_host_h)[i] = MLFloat16(v_f32[i]);
    }
    void* k_dev = UploadToDevice(std::vector<BFloat16>(kDevBlocks * blk_elems, BFloat16(0.0f)));
    void* v_dev = UploadToDevice(std::vector<MLFloat16>(kDevBlocks * blk_elems, MLFloat16(0.0f)));
    void* q_d = UploadToDevice(ToBf16(q_f32, 32 * q_width, q_width));
    void* k_d = UploadToDevice(ToBf16(k_f32, 32 * kv_width, kv_width));
    void* v_d = UploadToDevice(ToBf16(v_f32, 32 * kv_width, kv_width));
    void* cu_d = UploadToDevice(std::vector<int32_t>{0, 1});
    void* past_d = UploadToDevice(std::vector<int32_t>{32});
    void* bt_d = UploadToDevice(std::vector<int32_t>{static_cast<int32_t>(kDevBlocks), static_cast<int32_t>(kDevBlocks + 1), 0, -1});
    wk.out_d = UploadToDevice(std::vector<BFloat16>(q_width, BFloat16(0.0f)));
    wk.device_buffers = {k_dev, v_dev, q_d, k_d, v_d, cu_d, past_d, bt_d, wk.out_d};

    ASSERT_STATUS_OK(sess.NewIOBinding(&wk.io));
    IOBinding& io = *wk.io;
    ASSERT_STATUS_OK(io.BindInput("q", MakeGpuOrtValue({1, q_width}, DataTypeImpl::GetType<BFloat16>(), q_d)));
    ASSERT_STATUS_OK(io.BindInput("k", MakeGpuOrtValue({1, kv_width}, DataTypeImpl::GetType<BFloat16>(), k_d)));
    ASSERT_STATUS_OK(io.BindInput("v", MakeGpuOrtValue({1, kv_width}, DataTypeImpl::GetType<BFloat16>(), v_d)));
    auto kc = MakeGpuOrtValue({kDevBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<BFloat16>(), k_dev);
    auto vc = MakeGpuOrtValue({kDevBlocks, kBlockSize, kKvHeads, kHeadDim}, DataTypeImpl::GetType<MLFloat16>(), v_dev);
    ASSERT_STATUS_OK(io.BindInput("past_key_values.0.key", kc));
    ASSERT_STATUS_OK(io.BindInput("past_key_values.0.value", vc));
    ASSERT_STATUS_OK(io.BindOutput("present.0.key", kc));
    ASSERT_STATUS_OK(io.BindOutput("present.0.value", vc));
    ASSERT_STATUS_OK(io.BindInput("past_key_values.0.key_host",
                                  MakeGpuOrtValue({kHostBlocks, kBlockSize, kKvHeads, kHeadDim},
                                                  DataTypeImpl::GetType<BFloat16>(), k_host_d)));
    ASSERT_STATUS_OK(io.BindInput("past_key_values.0.value_host",
                                  MakeGpuOrtValue({kHostBlocks, kBlockSize, kKvHeads, kHeadDim},
                                                  DataTypeImpl::GetType<MLFloat16>(), v_host_d)));
    ASSERT_STATUS_OK(io.BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, DataTypeImpl::GetType<int32_t>(), cu_d)));
    ASSERT_STATUS_OK(io.BindInput("past_seqlens", MakeGpuOrtValue({1}, DataTypeImpl::GetType<int32_t>(), past_d)));
    ASSERT_STATUS_OK(io.BindInput("block_table", MakeGpuOrtValue({1, 4}, DataTypeImpl::GetType<int32_t>(), bt_d)));
    ASSERT_STATUS_OK(io.BindOutput("out", MakeGpuOrtValue({1, q_width}, DataTypeImpl::GetType<BFloat16>(), wk.out_d)));
  }

  std::vector<std::thread> threads;
  for (int w = 0; w < kThreads; ++w) {
    threads.emplace_back([&, w]() {
      Worker& wk = workers[w];
      for (int it = 0; it < kIterations && wk.status.IsOK(); ++it) {
        wk.status = sess.Run(*wk.io);
        if (!wk.status.IsOK()) break;
        if (cudaDeviceSynchronize() != cudaSuccess) {
          wk.status = ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "cudaDeviceSynchronize failed");
          break;
        }
        const auto out_bf = DownloadFromDevice<BFloat16>(wk.out_d, static_cast<size_t>(q_width));
        for (size_t i = 0; i < out_bf.size(); ++i) {
          wk.max_err = MaxAbsErr(wk.max_err, out_bf[i].ToFloat(), wk.ref[32 * static_cast<size_t>(q_width) + i]);
        }
      }
    });
  }
  for (auto& t : threads) t.join();
  for (int w = 0; w < kThreads; ++w) {
    SCOPED_TRACE(w);
    ASSERT_STATUS_OK(workers[w].status);
    EXPECT_LE(workers[w].max_err, 0.02f) << "max_abs_err=" << workers[w].max_err;
    for (void* p : workers[w].device_buffers) cudaFree(p);
    cudaFreeHost(workers[w].k_host_h);
    cudaFreeHost(workers[w].v_host_h);
  }
}

#if !defined(ORT_NO_EXCEPTIONS)
// A static INT8 cache has no per-row scales to update, so the CUDA kernel rejects present_key_side /
// present_value_side outputs instead of copying the calibration vectors into them.
TEST(DynamicSparseAttentionKvFormatCudaTest, StaticInt8CacheRejectsSideOutputs) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  auto model = BuildDynamicSparseAttentionTestModel(/*heads=*/4, /*kv_heads=*/2, /*head_dim=*/128);
  Graph& g = model->MainGraph();
  Node* dsa = nullptr;
  for (auto& n : g.Nodes()) {
    if (n.OpType() == "DynamicSparseAttention") dsa = &n;
  }
  ASSERT_NE(dsa, nullptr);
  for (NodeArg* arg : {dsa->MutableInputDefs()[3], dsa->MutableInputDefs()[4], dsa->MutableOutputDefs()[1],
                       dsa->MutableOutputDefs()[2]}) {
    ONNX_NAMESPACE::TypeProto tp = *arg->TypeAsProto();
    tp.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_INT8);
    ASSERT_STATUS_OK(arg->UpdateTypeAndShape(tp, false, true, logging::LoggingManager::DefaultLogger()));
  }
  const auto scale_tp = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {256});
  auto& k_scale = g.GetOrCreateNodeArg("k_scale", &scale_tp);
  auto& v_scale = g.GetOrCreateNodeArg("v_scale", &scale_tp);
  auto& k_side_out = g.GetOrCreateNodeArg("present.0.key_side", &scale_tp);
  auto& v_side_out = g.GetOrCreateNodeArg("present.0.value_side", &scale_tp);
  auto& empty = g.GetOrCreateNodeArg("", nullptr);
  while (dsa->MutableInputDefs().size() < 20) {
    dsa->MutableInputDefs().push_back(&empty);
    dsa->MutableInputArgsCount().push_back(1);
  }
  dsa->MutableInputDefs()[18] = &k_scale;
  dsa->MutableInputDefs()[19] = &v_scale;
  while (dsa->MutableOutputDefs().size() < 6) dsa->MutableOutputDefs().push_back(&empty);
  dsa->MutableOutputDefs()[4] = &k_side_out;
  dsa->MutableOutputDefs()[5] = &v_side_out;
  std::vector<const NodeArg*> graph_inputs(g.GetInputs().begin(), g.GetInputs().end());
  graph_inputs.push_back(&k_scale);
  graph_inputs.push_back(&v_scale);
  g.SetInputs(graph_inputs);
  std::vector<const NodeArg*> graph_outputs(g.GetOutputs().begin(), g.GetOutputs().end());
  graph_outputs.push_back(&k_side_out);
  graph_outputs.push_back(&v_side_out);
  g.SetOutputs(graph_outputs);
  g.SetGraphResolveNeeded();
  ASSERT_STATUS_OK(g.Resolve());
  std::string model_bytes;
  ASSERT_TRUE(model->ToProto().SerializeToString(&model_bytes));

  SessionOptions so;
  InferenceSessionWrapper sess{so, GetEnvironment()};
  ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  const Status st = sess.Initialize();
  ASSERT_FALSE(st.IsOK());
  EXPECT_NE(st.ErrorMessage().find("present_key_side / present_value_side are produced only by the dynamic KV"),
            std::string::npos)
      << st.ErrorMessage();
}
#endif  // !defined(ORT_NO_EXCEPTIONS)

// Without its scale output, a dynamic side plane is updated in place, so it cannot be a constant initializer that
// every run would share.
TEST(PagedAttentionKvFormatCudaTest, ConstantDynamicSidePlaneNeedsItsOutput) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  for (const bool keep_output : {false, true}) {
    SCOPED_TRACE(keep_output);
#if defined(ORT_NO_EXCEPTIONS)
    // The rejection is an ORT_ENFORCE in the kernel constructor, which aborts without exceptions.
    if (!keep_output) continue;
#endif
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, 4, 2, 128);
    Graph& g = model->MainGraph();
    ASSERT_STATUS_OK(SetKvCacheFormat(g, "int8"));
    Node* pa = nullptr;
    for (auto& n : g.Nodes()) {
      if (n.OpType() == "PagedAttention") pa = &n;
    }
    ASSERT_NE(pa, nullptr);
    const NodeArg* side = pa->InputDefs()[14];
    ASSERT_EQ(side->Name(), "past_key_values.0.key_side");

    // Replace the key side-plane graph input with a constant initializer of the same type.
    ONNX_NAMESPACE::TypeProto constant_tp = *side->TypeAsProto();
    ONNX_NAMESPACE::TensorProto constant;
    constant.set_name("constant_key_side");
    constant.set_data_type(constant_tp.tensor_type().elem_type());
    size_t count = 1;
    for (auto& dim : *constant_tp.mutable_tensor_type()->mutable_shape()->mutable_dim()) {
      if (!dim.has_dim_value()) dim.set_dim_value(4);
      constant.add_dims(dim.dim_value());
      count *= static_cast<size_t>(dim.dim_value());
    }
    constant.set_raw_data(std::string(count * KvTensorDataTypeSize(constant.data_type()), '\0'));
    g.AddInitializedTensor(constant);
    pa->MutableInputDefs()[14] = &g.GetOrCreateNodeArg("constant_key_side", &constant_tp);
    std::vector<const NodeArg*> inputs;
    for (const NodeArg* input : g.GetInputs()) {
      if (input->Name() != "past_key_values.0.key_side") inputs.push_back(input);
    }
    g.SetInputs(inputs);
    if (!keep_output) {
      pa->MutableOutputDefs()[3] = &g.GetOrCreateNodeArg("", nullptr);
      std::vector<const NodeArg*> outputs;
      for (const NodeArg* output : g.GetOutputs()) {
        if (output->Name() != "present.0.key_side") outputs.push_back(output);
      }
      g.SetOutputs(outputs);
    }
    g.SetGraphResolveNeeded();
    ASSERT_STATUS_OK(g.Resolve());
    std::string model_bytes;
    ASSERT_TRUE(model->ToProto().SerializeToString(&model_bytes));

    SessionOptions so;
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    const Status st = sess.Initialize();
    if (keep_output) {
      ASSERT_STATUS_OK(st);
    } else {
      ASSERT_FALSE(st.IsOK());
      EXPECT_NE(st.ErrorMessage().find("k_scale is a dynamic scale side plane"), std::string::npos)
          << st.ErrorMessage();
    }
  }
}

#if !defined(ORT_NO_EXCEPTIONS)
// An explicitly empty DSA hot-cache setting is malformed, so it must not fall back to ORT_DSA_KV_HOT_CACHE_TOKENS.
TEST(DynamicSparseAttentionKvFormatCudaTest, EmptyHotCacheTokensSettingFails) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  auto model = BuildDynamicSparseAttentionTestModel(/*heads=*/4, /*kv_heads=*/2, /*head_dim=*/128);
  std::string model_bytes;
  ASSERT_TRUE(model->ToProto().SerializeToString(&model_bytes));
  SessionOptions so;
  ASSERT_STATUS_OK(so.config_options.AddConfigEntry("ep.cuda.dsa_kv_hot_cache_tokens", ""));
  InferenceSessionWrapper sess{so, GetEnvironment()};
  ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
  ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  const Status st = sess.Initialize();
  ASSERT_FALSE(st.IsOK());
  EXPECT_NE(st.ErrorMessage().find("ep.cuda.dsa_kv_hot_cache_tokens must not be empty"), std::string::npos)
      << st.ErrorMessage();
}
#endif  // !defined(ORT_NO_EXCEPTIONS)

// A row whose largest value is the smallest normal BF16 (2^-126) gets a finite FP32 scale whose reciprocal overflows.
// Its zero channels must still encode to zero rather than to the largest code.
TEST(PagedAttentionKvFormatCudaTest, TinyRowsEncodeZeroChannelsAsZero) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kNumHeads = 4, kKvHeads = 2, kHeadDim = 128, kBlockSize = 16;
  const int64_t q_width = kNumHeads * kHeadDim;
  const int64_t kv_width = kKvHeads * kHeadDim;
  std::vector<float> row(static_cast<size_t>(kv_width), 0.0f);
  for (int64_t h = 0; h < kKvHeads; ++h) row[static_cast<size_t>(h * kHeadDim)] = 0x1p-126f;

  for (const char* preset : {"int8", "int4"}) {
    SCOPED_TRACE(preset);
    if (!CudaBuildSupportsKvFormat(preset)) {
      continue;
    }
    const std::string model_bytes = PagedAttentionModelWithFormat(preset, kNumHeads, kKvHeads, kHeadDim, kBlockSize);
    SessionOptions so;
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(sess.Initialize());

    KvCacheFormatPair pair;
    std::string err;
    ASSERT_TRUE(ParseKvFormatPair(preset, pair, err)) << err;
    const auto layout = pair.k.Layout(kHeadDim, kDataTypeBFloat16);
    const bool int4 = std::string_view(preset) == "int4";
    auto cache_type = int4 ? DataTypeImpl::GetType<uint8_t>() : DataTypeImpl::GetType<int8_t>();
    const size_t slots = static_cast<size_t>(kBlockSize * kKvHeads);
    const size_t cache_bytes = slots * static_cast<size_t>(layout.data_extent);
    void* kc_d = UploadToDevice(std::vector<uint8_t>(cache_bytes, 0xAB));
    void* vc_d = UploadToDevice(std::vector<uint8_t>(cache_bytes, 0xAB));
    void* ks_d = UploadToDevice(std::vector<float>(slots * static_cast<size_t>(layout.side_extent), 0.0f));
    void* vs_d = UploadToDevice(std::vector<float>(slots * static_cast<size_t>(layout.side_extent), 0.0f));
    void* q_d = UploadToDevice(std::vector<BFloat16>(static_cast<size_t>(q_width), BFloat16(0.0f)));
    void* k_d = UploadToDevice(ToBf16(row, 0, row.size()));
    void* v_d = UploadToDevice(ToBf16(row, 0, row.size()));
    void* cu_d = UploadToDevice(std::vector<int32_t>{0, 1});
    void* past_d = UploadToDevice(std::vector<int32_t>{0});
    void* bt_d = UploadToDevice(std::vector<int32_t>{0});
    void* out_d = UploadToDevice(std::vector<BFloat16>(static_cast<size_t>(q_width), BFloat16(0.0f)));
    auto bf16 = DataTypeImpl::GetType<BFloat16>();
    auto i32 = DataTypeImpl::GetType<int32_t>();
    auto f32 = DataTypeImpl::GetType<float>();
    std::unique_ptr<IOBinding> io;
    ASSERT_STATUS_OK(sess.NewIOBinding(&io));
    ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({1, q_width}, bf16, q_d)));
    ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({1, kv_width}, bf16, k_d)));
    ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({1, kv_width}, bf16, v_d)));
    auto kc = MakeGpuOrtValue({1, kBlockSize, kKvHeads, layout.data_extent}, cache_type, kc_d);
    auto vc = MakeGpuOrtValue({1, kBlockSize, kKvHeads, layout.data_extent}, cache_type, vc_d);
    auto ks = MakeGpuOrtValue({1, kBlockSize, kKvHeads, layout.side_extent}, f32, ks_d);
    auto vs = MakeGpuOrtValue({1, kBlockSize, kKvHeads, layout.side_extent}, f32, vs_d);
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key", kc));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value", vc));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key_side", ks));
    ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value_side", vs));
    ASSERT_STATUS_OK(io->BindOutput("present.0.key", kc));
    ASSERT_STATUS_OK(io->BindOutput("present.0.value", vc));
    ASSERT_STATUS_OK(io->BindOutput("present.0.key_side", ks));
    ASSERT_STATUS_OK(io->BindOutput("present.0.value_side", vs));
    ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, i32, cu_d)));
    ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, i32, past_d)));
    ASSERT_STATUS_OK(io->BindInput("block_table", MakeGpuOrtValue({1, 1}, i32, bt_d)));
    ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({1, q_width}, bf16, out_d)));
    ASSERT_STATUS_OK(sess.Run(*io));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Token 0 of both heads: channel 0 takes the largest code, every other channel encodes zero. INT4 packs two
    // channels per byte with a bias of 8.
    const uint8_t first = int4 ? 0x8F : 0x7F;
    const uint8_t zero = int4 ? 0x88 : 0x00;
    for (void* cache : {kc_d, vc_d}) {
      const auto bytes = DownloadFromDevice<uint8_t>(cache, static_cast<size_t>(kKvHeads * layout.data_extent));
      for (int64_t h = 0; h < kKvHeads; ++h) {
        for (int64_t b = 0; b < layout.data_extent; ++b) {
          ASSERT_EQ(bytes[static_cast<size_t>(h * layout.data_extent + b)], b == 0 ? first : zero)
              << "head " << h << " byte " << b;
        }
      }
    }
    for (void* p : {kc_d, vc_d, ks_d, vs_d, q_d, k_d, v_d, cu_d, past_d, bt_d, out_d}) cudaFree(p);
  }
}

#if defined(USE_INT4_KV_CACHE)
// An explicit static INT4 format names the logical type of its packed uint8 caches, so a node may omit
// k_cache_dtype / v_cache_dtype and still run exactly as with them.
TEST(PagedAttentionKvFormatCudaTest, StaticInt4FormatImpliesCacheDtype) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int64_t kNumHeads = 4, kKvHeads = 2, kHeadDim = 128, kBlockSize = 16, kNumBlocks = 2;
  constexpr int kSeqLen = 20;  // prefill 19 tokens, then decode 1
  const int64_t q_width = kNumHeads * kHeadDim;
  const int64_t kv_width = kKvHeads * kHeadDim;
  auto build = [&](bool with_dtype, std::string& model_bytes) {
    auto model = BuildPagedAttentionTestModel(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16, kNumHeads, kKvHeads,
                                              kHeadDim, kBlockSize);
    Graph& g = model->MainGraph();
    const auto scale_tp = MakeKvTestType(ONNX_NAMESPACE::TensorProto_DataType_FLOAT, {kKvHeads, 1, kHeadDim});
    AttachNodeInput(g, "PagedAttention", 14, "k_scale", scale_tp);
    AttachNodeInput(g, "PagedAttention", 15, "v_scale", scale_tp);
    Node* node = nullptr;
    for (auto& n : g.Nodes()) {
      if (n.OpType() == "PagedAttention") node = &n;
    }
    ASSERT_NE(node, nullptr);
    for (NodeArg* arg : {node->MutableInputDefs()[3], node->MutableInputDefs()[4], node->MutableOutputDefs()[1],
                         node->MutableOutputDefs()[2]}) {
      ONNX_NAMESPACE::TypeProto tp = *arg->TypeAsProto();
      tp.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_UINT8);
      tp.mutable_tensor_type()->mutable_shape()->mutable_dim(3)->set_dim_value(kHeadDim / 2);
      arg->SetShape(tp.tensor_type().shape());
      ASSERT_STATUS_OK(arg->UpdateTypeAndShape(tp, false, true, logging::LoggingManager::DefaultLogger()));
    }
    for (const char* side : {"k", "v"}) {
      node->AddAttribute(std::string(side) + "_cache_format", std::string("linear;elem=int4;scale=channel;st=f32"));
      node->AddAttribute(std::string(side) + "_quant_type", std::string("PER_CHANNEL"));
      if (with_dtype) node->AddAttribute(std::string(side) + "_cache_dtype", std::string("int4"));
    }
    g.SetGraphResolveNeeded();
    ASSERT_STATUS_OK(g.Resolve());
    ASSERT_TRUE(model->ToProto().SerializeToString(&model_bytes));
  };

  std::mt19937 rng(7);
  std::normal_distribution<float> dist(0.0f, 0.5f);
  std::vector<float> q_f32(kSeqLen * q_width), k_f32(kSeqLen * kv_width), v_f32(kSeqLen * kv_width);
  for (auto* vec : {&q_f32, &k_f32, &v_f32}) {
    for (auto& x : *vec) x = BFloat16(dist(rng)).ToFloat();
  }
  const auto ref = CpuCausalSdpaRef(q_f32, k_f32, v_f32, kSeqLen, static_cast<int>(kNumHeads),
                                    static_cast<int>(kKvHeads), static_cast<int>(kHeadDim));
  const std::vector<float> scales(static_cast<size_t>(kv_width), 0.25f);

  // Runs prefill then decode and returns the decode output and the final caches.
  auto run = [&](bool with_dtype, std::vector<float>& decode_out, std::vector<uint8_t>& caches) {
    std::string model_bytes;
    build(with_dtype, model_bytes);
    ASSERT_FALSE(model_bytes.empty());
    SessionOptions so;
    InferenceSessionWrapper sess{so, GetEnvironment()};
    ASSERT_STATUS_OK(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
    ASSERT_STATUS_OK(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
    ASSERT_STATUS_OK(sess.Initialize());
    const size_t cache_bytes = static_cast<size_t>(kNumBlocks * kBlockSize * kv_width / 2);
    void* k_dev = UploadToDevice(std::vector<uint8_t>(cache_bytes, 0));
    void* v_dev = UploadToDevice(std::vector<uint8_t>(cache_bytes, 0));
    void* ks_d = UploadToDevice(scales);
    void* vs_d = UploadToDevice(scales);
    auto bf16 = DataTypeImpl::GetType<BFloat16>();
    auto i32 = DataTypeImpl::GetType<int32_t>();
    auto f32 = DataTypeImpl::GetType<float>();
    for (const auto& [start, count] : {std::pair<int, int>{0, kSeqLen - 1}, {kSeqLen - 1, 1}}) {
      void* q_d = UploadToDevice(ToBf16(q_f32, start * q_width, count * q_width));
      void* k_d = UploadToDevice(ToBf16(k_f32, start * kv_width, count * kv_width));
      void* v_d = UploadToDevice(ToBf16(v_f32, start * kv_width, count * kv_width));
      void* cu_d = UploadToDevice(std::vector<int32_t>{0, count});
      void* past_d = UploadToDevice(std::vector<int32_t>{start});
      void* bt_d = UploadToDevice(std::vector<int32_t>{0, 1});
      void* out_d = UploadToDevice(std::vector<BFloat16>(count * q_width, BFloat16(0.0f)));
      std::unique_ptr<IOBinding> io;
      ASSERT_STATUS_OK(sess.NewIOBinding(&io));
      ASSERT_STATUS_OK(io->BindInput("q", MakeGpuOrtValue({count, q_width}, bf16, q_d)));
      ASSERT_STATUS_OK(io->BindInput("k", MakeGpuOrtValue({count, kv_width}, bf16, k_d)));
      ASSERT_STATUS_OK(io->BindInput("v", MakeGpuOrtValue({count, kv_width}, bf16, v_d)));
      auto kc = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kHeadDim / 2}, DataTypeImpl::GetType<uint8_t>(),
                                k_dev);
      auto vc = MakeGpuOrtValue({kNumBlocks, kBlockSize, kKvHeads, kHeadDim / 2}, DataTypeImpl::GetType<uint8_t>(),
                                v_dev);
      ASSERT_STATUS_OK(io->BindInput("past_key_values.0.key", kc));
      ASSERT_STATUS_OK(io->BindInput("past_key_values.0.value", vc));
      ASSERT_STATUS_OK(io->BindOutput("present.0.key", kc));
      ASSERT_STATUS_OK(io->BindOutput("present.0.value", vc));
      ASSERT_STATUS_OK(io->BindInput("k_scale", MakeGpuOrtValue({kKvHeads, 1, kHeadDim}, f32, ks_d)));
      ASSERT_STATUS_OK(io->BindInput("v_scale", MakeGpuOrtValue({kKvHeads, 1, kHeadDim}, f32, vs_d)));
      ASSERT_STATUS_OK(io->BindInput("cumulative_seqlens_q", MakeGpuOrtValue({2}, i32, cu_d)));
      ASSERT_STATUS_OK(io->BindInput("past_seqlens", MakeGpuOrtValue({1}, i32, past_d)));
      ASSERT_STATUS_OK(io->BindInput("block_table", MakeGpuOrtValue({1, kNumBlocks}, i32, bt_d)));
      ASSERT_STATUS_OK(io->BindOutput("out", MakeGpuOrtValue({count, q_width}, bf16, out_d)));
      ASSERT_STATUS_OK(sess.Run(*io));
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto out_bf = DownloadFromDevice<BFloat16>(out_d, static_cast<size_t>(count * q_width));
      decode_out.resize(out_bf.size());
      for (size_t i = 0; i < out_bf.size(); ++i) decode_out[i] = out_bf[i].ToFloat();
      for (void* p : {q_d, k_d, v_d, cu_d, past_d, bt_d, out_d}) cudaFree(p);
    }
    caches = DownloadFromDevice<uint8_t>(k_dev, cache_bytes);
    const auto v_cache = DownloadFromDevice<uint8_t>(v_dev, cache_bytes);
    caches.insert(caches.end(), v_cache.begin(), v_cache.end());
    for (void* p : {k_dev, v_dev, ks_d, vs_d}) cudaFree(p);
  };

  std::vector<float> explicit_out, inferred_out;
  std::vector<uint8_t> explicit_caches, inferred_caches;
  ASSERT_NO_FATAL_FAILURE(run(/*with_dtype=*/true, explicit_out, explicit_caches));
  ASSERT_NO_FATAL_FAILURE(run(/*with_dtype=*/false, inferred_out, inferred_caches));
  EXPECT_EQ(inferred_caches, explicit_caches);
  ASSERT_EQ(inferred_out, explicit_out);
  float max_err = 0.0f;
  for (size_t i = 0; i < inferred_out.size(); ++i) {
    max_err = MaxAbsErr(max_err, inferred_out[i], ref[static_cast<size_t>(kSeqLen - 1) * q_width + i]);
  }
  EXPECT_LE(max_err, 0.25f) << "max_abs_err=" << max_err;
}
#endif  // defined(USE_INT4_KV_CACHE)

#if defined(USE_INT4_KV_CACHE)
namespace {

// Final state of a dynamic-KV DynamicSparseAttention run (B=1, H=2, Hkv=1, D=256, capacity 16).
struct DsaDynamicKvRun {
  std::vector<BFloat16> output;  // concatenated attention outputs in step order
  std::vector<uint8_t> key_side_after;
  std::vector<uint8_t> value_side_after;
  std::vector<uint8_t> past_key_after;
  bool past_inputs_unchanged = true;  // with separate present outputs: no step wrote its past inputs
};

// One call: `seq` new tokens appended after `past` cached tokens.
struct DsaDynamicKvStep {
  int past = 0;
  int seq = 0;
  std::vector<float> q, k, v;
};

// Runs the steps in order in one session, starting from zero payloads and recognizable side planes. Present outputs
// are aliased with the past inputs, or with `separate_present` bound to a second set of caches and side planes that
// the next step reads as its past. With `head_sink`, every head's sink logit is `sink_value`. Only k8v4 and nvfp4_g16
// are supported.
Status RunDsaDynamicKv(const std::string& preset, bool present_outputs, bool head_sink,
                       const std::vector<DsaDynamicKvStep>& steps, DsaDynamicKvRun& run,
                       int64_t capacity = 16, int64_t max_selected = 4, bool separate_present = false,
                       float sink_value = -1e30f) {
  constexpr int64_t kHeads = 2, kKvHeads = 1, kHeadDim = 256;
  const int64_t kCapacity = capacity, kMaxSelected = max_selected;
  const bool k8v4 = preset == "k8v4";
  ORT_RETURN_IF_NOT(k8v4 || preset == "nvfp4_g16", "unsupported preset ", preset);
  ORT_RETURN_IF(separate_present && !present_outputs, "separate present outputs need present outputs");
  auto model = BuildDynamicSparseAttentionTestModel(kHeads, kKvHeads, kHeadDim, kCapacity, kMaxSelected,
                                                    present_outputs, head_sink);
  ORT_RETURN_IF_ERROR(SetKvCacheFormat(model->MainGraph(), preset));
  std::string model_bytes;
  ORT_RETURN_IF_NOT(model->ToProto().SerializeToString(&model_bytes), "serialize failed");
  SessionOptions so;
  InferenceSessionWrapper sess{so, GetEnvironment()};
  ORT_RETURN_IF_ERROR(sess.RegisterExecutionProvider(DefaultCudaExecutionProvider()));
  ORT_RETURN_IF_ERROR(sess.Load(model_bytes.data(), static_cast<int>(model_bytes.size())));
  ORT_RETURN_IF_ERROR(sess.Initialize());

  // k8v4: FP8 key + FP16 per-token-head key scale. nvfp4_g16: packed FP4 key + one FP8 scale per 16 values. The value
  // side is packed FP4 + FP8 G16 scales in both.
  const size_t slots = kKvHeads * kCapacity;
  const int64_t key_width = k8v4 ? kHeadDim : kHeadDim / 2;
  const int64_t key_side_width = k8v4 ? 1 : kHeadDim / 16;
  const size_t key_side_bytes = slots * key_side_width * (k8v4 ? sizeof(MLFloat16) : 1);
  const size_t value_side_bytes = slots * (kHeadDim / 16);
  const std::array<size_t, 4> plane_bytes = {slots * key_width, slots * kHeadDim / 2, key_side_bytes,
                                             value_side_bytes};
  // Key, value, key side, value side. Recognizable past scales (1.0): the caller's planes must keep them unless they
  // are aliased with present outputs.
  auto make_planes = [&]() {
    return std::array<void*, 4>{UploadToDevice(std::vector<uint8_t>(plane_bytes[0], 0)),
                                UploadToDevice(std::vector<uint8_t>(plane_bytes[1], 0)),
                                k8v4 ? UploadToDevice(std::vector<MLFloat16>(slots, MLFloat16(1.0f)))
                                     : UploadToDevice(std::vector<uint8_t>(key_side_bytes, 0x38)),
                                UploadToDevice(std::vector<uint8_t>(value_side_bytes, 0x38))};
  };
  std::array<void*, 4> past_planes = make_planes();
  std::array<void*, 4> present_planes = separate_present ? make_planes() : past_planes;
  void* sink_d = UploadToDevice(std::vector<BFloat16>(kHeads, BFloat16(sink_value)));
  auto bf16 = DataTypeImpl::GetType<BFloat16>();
  auto i32 = DataTypeImpl::GetType<int32_t>();
  auto u8 = DataTypeImpl::GetType<uint8_t>();
#if !defined(DISABLE_FLOAT8_TYPES)
  auto key_type = k8v4 ? DataTypeImpl::GetType<Float8E4M3FN>() : u8;
#else
  ORT_RETURN_IF(k8v4, "k8v4 needs FLOAT8 types");
  auto key_type = u8;
#endif
  auto plane_values = [&](const std::array<void*, 4>& planes) {
    return std::array<OrtValue, 4>{
        MakeGpuOrtValue({1, kKvHeads, kCapacity, key_width}, key_type, planes[0]),
        MakeGpuOrtValue({1, kKvHeads, kCapacity, kHeadDim / 2}, u8, planes[1]),
        MakeGpuOrtValue({1, kKvHeads, kCapacity, key_side_width}, k8v4 ? DataTypeImpl::GetType<MLFloat16>() : u8,
                        planes[2]),
        MakeGpuOrtValue({1, kKvHeads, kCapacity, kHeadDim / 16}, u8, planes[3])};
  };
  auto download_planes = [&](const std::array<void*, 4>& planes) {
    std::array<std::vector<uint8_t>, 4> bytes;
    for (size_t i = 0; i < planes.size(); ++i) bytes[i] = DownloadFromDevice<uint8_t>(planes[i], plane_bytes[i]);
    return bytes;
  };

  Status status;
  for (const auto& step : steps) {
    const int seq = step.seq;
    const int total_len = step.past + seq;
    void* q_d = UploadToDevice(ToBf16(step.q, 0, step.q.size()));
    void* k_d = UploadToDevice(ToBf16(step.k, 0, step.k.size()));
    void* v_d = UploadToDevice(ToBf16(step.v, 0, step.v.size()));
    std::vector<int32_t> selected;
    std::vector<int32_t> counts;
    for (int s = 0; s < seq; ++s) {
      for (int j = 0; j < kMaxSelected; ++j) selected.push_back(j < total_len ? j : -1);
      counts.push_back(static_cast<int32_t>(kMaxSelected));
    }
    void* sel_d = UploadToDevice(selected);
    void* cnt_d = UploadToDevice(counts);
    void* seqlens_d = UploadToDevice(std::vector<int32_t>{total_len - 1});
    std::vector<int32_t> total = {total_len};
    void* out_d = UploadToDevice(std::vector<BFloat16>(static_cast<size_t>(seq) * kHeads * kHeadDim, BFloat16(0.0f)));
    status = [&]() -> Status {
      const auto past_values = plane_values(past_planes);
      const auto present_values = plane_values(present_planes);
      std::unique_ptr<IOBinding> io;
      ORT_RETURN_IF_ERROR(sess.NewIOBinding(&io));
      ORT_RETURN_IF_ERROR(io->BindInput("q", MakeGpuOrtValue({1, seq, kHeads * kHeadDim}, bf16, q_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("k", MakeGpuOrtValue({1, seq, kKvHeads * kHeadDim}, bf16, k_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("v", MakeGpuOrtValue({1, seq, kKvHeads * kHeadDim}, bf16, v_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key", past_values[0]));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value", past_values[1]));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.key_side", past_values[2]));
      ORT_RETURN_IF_ERROR(io->BindInput("past_key_values.0.value_side", past_values[3]));
      ORT_RETURN_IF_ERROR(io->BindInput("selected_indices", MakeGpuOrtValue({seq, kMaxSelected}, i32, sel_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("selected_counts", MakeGpuOrtValue({seq}, i32, cnt_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("seqlens_k", MakeGpuOrtValue({1}, i32, seqlens_d)));
      ORT_RETURN_IF_ERROR(io->BindInput("total_sequence_length", MakeCpuOrtValue({1}, i32, total.data())));
      if (head_sink) ORT_RETURN_IF_ERROR(io->BindInput("head_sink", MakeGpuOrtValue({kHeads}, bf16, sink_d)));
      if (present_outputs) {
        ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key", present_values[0]));
        ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value", present_values[1]));
        ORT_RETURN_IF_ERROR(io->BindOutput("present.0.key_side", present_values[2]));
        ORT_RETURN_IF_ERROR(io->BindOutput("present.0.value_side", present_values[3]));
      }
      ORT_RETURN_IF_ERROR(io->BindOutput("out", MakeGpuOrtValue({1, seq, kHeads * kHeadDim}, bf16, out_d)));
      const auto past_before = separate_present ? download_planes(past_planes) : std::array<std::vector<uint8_t>, 4>{};
      ORT_RETURN_IF_ERROR(sess.Run(*io));
      ORT_RETURN_IF_NOT(cudaDeviceSynchronize() == cudaSuccess, "cudaDeviceSynchronize failed");
      const auto chunk = DownloadFromDevice<BFloat16>(out_d, static_cast<size_t>(seq) * kHeads * kHeadDim);
      run.output.insert(run.output.end(), chunk.begin(), chunk.end());
      if (separate_present) {
        run.past_inputs_unchanged = run.past_inputs_unchanged && download_planes(past_planes) == past_before;
        std::swap(past_planes, present_planes);
      }
      return Status::OK();
    }();
    for (void* p : {q_d, k_d, v_d, sel_d, cnt_d, seqlens_d, out_d}) cudaFree(p);
    if (!status.IsOK()) break;
  }
  if (status.IsOK()) {
    // The latest present planes (after the swap, `past_planes` with separate outputs).
    const auto latest = download_planes(past_planes);
    run.past_key_after = latest[0];
    run.key_side_after = latest[2];
    run.value_side_after = latest[3];
  }
  for (void* p : past_planes) cudaFree(p);
  if (separate_present) {
    for (void* p : present_planes) cudaFree(p);
  }
  cudaFree(sink_d);
  return status;
}

std::vector<float> RandomBf16Values(size_t count, float stddev, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, stddev);
  std::vector<float> out(count);
  for (auto& x : out) x = BFloat16(dist(rng)).ToFloat();
  return out;
}

DsaDynamicKvStep RandomDsaStep(int past, int seq, float q_stddev, uint32_t seed) {
  return DsaDynamicKvStep{past, seq, RandomBf16Values(static_cast<size_t>(seq) * 2 * 256, q_stddev, seed),
                          RandomBf16Values(static_cast<size_t>(seq) * 256, 0.5f, seed + 1),
                          RandomBf16Values(static_cast<size_t>(seq) * 256, 0.5f, seed + 2)};
}

}  // namespace

#if !defined(DISABLE_FLOAT8_TYPES) && defined(USE_FP8_KV_CACHE)
// Without present outputs, the new tokens' payload and scales both go to scratch: the caller's past planes, which no
// output aliases, must keep their contents.
TEST(DynamicSparseAttentionKvFormatCudaTest, K8v4OmittedPresentOutputsLeaveCallerScalesIntact) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  const std::vector<DsaDynamicKvStep> steps = {RandomDsaStep(/*past=*/0, /*seq=*/2, 0.5f, 1)};
  DsaDynamicKvRun omitted;
  ASSERT_STATUS_OK(RunDsaDynamicKv("k8v4", /*present_outputs=*/false, /*head_sink=*/false, steps, omitted));
  const auto fp16_one = MLFloat16(1.0f).val;
  for (size_t i = 0; i + 1 < omitted.key_side_after.size(); i += 2) {
    ASSERT_EQ(static_cast<uint16_t>(omitted.key_side_after[i] | (omitted.key_side_after[i + 1] << 8)), fp16_one);
  }
  for (uint8_t s : omitted.value_side_after) ASSERT_EQ(s, 0x38);
  for (uint8_t b : omitted.past_key_after) ASSERT_EQ(b, 0);

  // With the present outputs aliased in place, both the payload and the scales of the new tokens are updated, and
  // the attention output matches the scratch run.
  DsaDynamicKvRun aliased;
  ASSERT_STATUS_OK(RunDsaDynamicKv("k8v4", /*present_outputs=*/true, /*head_sink=*/false, steps, aliased));
  EXPECT_NE(static_cast<uint16_t>(aliased.key_side_after[0] | (aliased.key_side_after[1] << 8)), fp16_one);
  ASSERT_EQ(aliased.output.size(), omitted.output.size());
  for (size_t i = 0; i < aliased.output.size(); ++i) {
    ASSERT_EQ(aliased.output[i].val, omitted.output[i].val) << i;
  }
}

// BF16 queries can be finite but beyond FP16 range after the Hadamard rotation. The tensor-core path (no head_sink)
// must match the FP32 reference path (taken when head_sink is present; a -1e30 sink adds nothing).
TEST(DynamicSparseAttentionKvFormatCudaTest, K8v4WideRangeBf16QueryMatchesReferencePath) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  for (bool requires_shrinking_scale : {false, true}) {
    SCOPED_TRACE(requires_shrinking_scale);
    auto step = RandomDsaStep(/*past=*/0, /*seq=*/4, 1.0e5f, 11);
    if (requires_shrinking_scale) {
      // Two active Hadamard lanes keep the per-lane reference products finite, but their unscaled
      // tensor-core sum overflows when restored to the original query magnitude.
      for (size_t i = 0; i < step.q.size(); ++i) {
        step.q[i] = i % 2 == 0 ? 0x1p116f : 0.0f;
      }
      for (size_t i = 0; i < step.k.size(); ++i) {
        step.k[i] = i % 2 == 0 ? 0.0625f : 0.0f;
      }
    }
    DsaDynamicKvRun tensor_core, reference;
    ASSERT_STATUS_OK(RunDsaDynamicKv("k8v4", true, /*head_sink=*/false, {step}, tensor_core));
    ASSERT_STATUS_OK(RunDsaDynamicKv("k8v4", true, /*head_sink=*/true, {step}, reference));
    float max_err = 0.0f;
    ASSERT_EQ(reference.output.size(), tensor_core.output.size());
    for (size_t i = 0; i < reference.output.size(); ++i) {
      ASSERT_TRUE(std::isfinite(reference.output[i].ToFloat())) << i;
      ASSERT_TRUE(std::isfinite(tensor_core.output[i].ToFloat())) << i;
      max_err = MaxAbsErr(max_err, tensor_core.output[i].ToFloat(), reference.output[i].ToFloat());
    }
    EXPECT_LE(max_err, 0.05f) << "max_abs_err=" << max_err;
  }
}

// A small BF16 query must not flush to zero in FP16: one channel at 2^-22 rotates to +-2^-26 per lane, below the FP16
// subnormal range, yet opposing keys at +-2^28 give reference logits of +-4 that the tensor-core path must reproduce.
TEST(DynamicSparseAttentionKvFormatCudaTest, K8v4SmallBf16QueryMatchesReferencePath) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int kSeq = 4, kHeadDim = 256;
  auto step = RandomDsaStep(/*past=*/0, kSeq, 1.0f, 13);
  std::fill(step.q.begin(), step.q.end(), 0.0f);
  std::fill(step.k.begin(), step.k.end(), 0.0f);
  for (size_t h = 0; h < step.q.size() / kHeadDim; ++h) step.q[h * kHeadDim] = 0x1p-22f;
  for (int s = 0; s < kSeq; ++s) step.k[static_cast<size_t>(s) * kHeadDim] = s % 2 == 0 ? 0x1p28f : -0x1p28f;
  DsaDynamicKvRun tensor_core, reference;
  ASSERT_STATUS_OK(RunDsaDynamicKv("k8v4", true, /*head_sink=*/false, {step}, tensor_core));
  ASSERT_STATUS_OK(RunDsaDynamicKv("k8v4", true, /*head_sink=*/true, {step}, reference));
  float max_err = 0.0f;
  ASSERT_EQ(reference.output.size(), tensor_core.output.size());
  for (size_t i = 0; i < reference.output.size(); ++i) {
    max_err = MaxAbsErr(max_err, tensor_core.output[i].ToFloat(), reference.output[i].ToFloat());
  }
  EXPECT_LE(max_err, 0.05f) << "max_abs_err=" << max_err;
}
#endif  // !defined(DISABLE_FLOAT8_TYPES) && defined(USE_FP8_KV_CACHE)

// nvfp4_g16 packs the rotated key into FP4 with FP8 G16 scales (unlike k8v4's FP8 key and FP16 scale). A prefill
// writes those planes, and the next decode call must read them back: the tensor-core decode path must match the FP32
// reference path over the caches and side planes the prefill returned.
TEST(DynamicSparseAttentionKvFormatCudaTest, Nvfp4G16PrefillThenDecodeMatchesReferencePath) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int kPrefillTokens = 12;
  const std::vector<DsaDynamicKvStep> steps = {RandomDsaStep(/*past=*/0, kPrefillTokens, 0.5f, 21),
                                               RandomDsaStep(kPrefillTokens, /*seq=*/1, 0.5f, 31)};
  DsaDynamicKvRun tensor_core, reference;
  ASSERT_STATUS_OK(RunDsaDynamicKv("nvfp4_g16", true, /*head_sink=*/false, steps, tensor_core));
  ASSERT_STATUS_OK(RunDsaDynamicKv("nvfp4_g16", true, /*head_sink=*/true, steps, reference));
  // The appended tokens replaced the recognizable 1.0 scales and the zero key payload.
  constexpr size_t kSideWidth = 256 / 16;
  for (size_t t = 0; t < kPrefillTokens + 1; ++t) {
    SCOPED_TRACE(t);
    bool key_side_written = false;
    bool value_side_written = false;
    for (size_t i = 0; i < kSideWidth; ++i) {
      key_side_written = key_side_written || tensor_core.key_side_after[t * kSideWidth + i] != 0x38;
      value_side_written = value_side_written || tensor_core.value_side_after[t * kSideWidth + i] != 0x38;
    }
    EXPECT_TRUE(key_side_written);
    EXPECT_TRUE(value_side_written);
  }
  EXPECT_EQ(tensor_core.key_side_after, reference.key_side_after);
  EXPECT_EQ(tensor_core.past_key_after, reference.past_key_after);
  ASSERT_EQ(tensor_core.output.size(), size_t{(kPrefillTokens + 1) * 2 * 256});
  ASSERT_EQ(tensor_core.output.size(), reference.output.size());
  size_t offset = 0;
  for (const auto& step : steps) {
    SCOPED_TRACE(step.past);
    float max_err = 0.0f;
    float max_abs = 0.0f;
    const size_t end = offset + static_cast<size_t>(step.seq) * 2 * 256;
    for (; offset < end; ++offset) {
      ASSERT_TRUE(std::isfinite(reference.output[offset].ToFloat())) << offset;
      max_abs = std::max(max_abs, std::abs(reference.output[offset].ToFloat()));
      max_err = MaxAbsErr(max_err, tensor_core.output[offset].ToFloat(), reference.output[offset].ToFloat());
    }
    EXPECT_GT(max_abs, 0.01f);
    EXPECT_LE(max_err, 0.05f) << "max_abs_err=" << max_err;
  }
}

// A decode row that selects more than one 32-candidate tile is split across CTAs. The split partials and their merge,
// followed by the inverse V rotation, must match the FP32 reference path.
TEST(DynamicSparseAttentionKvFormatCudaTest, Nvfp4G16MultiSplitDecodeMatchesReferencePath) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int kPrefillTokens = 96;
  constexpr int64_t kCapacity = 128;
  constexpr int64_t kMaxSelected = 96;  // three 32-candidate tiles
  const std::vector<DsaDynamicKvStep> steps = {RandomDsaStep(/*past=*/0, kPrefillTokens, 0.5f, 41),
                                               RandomDsaStep(kPrefillTokens, /*seq=*/1, 0.5f, 51)};
  DsaDynamicKvRun tensor_core, reference;
  ASSERT_STATUS_OK(RunDsaDynamicKv("nvfp4_g16", true, /*head_sink=*/false, steps, tensor_core, kCapacity,
                                   kMaxSelected));
  ASSERT_STATUS_OK(RunDsaDynamicKv("nvfp4_g16", true, /*head_sink=*/true, steps, reference, kCapacity,
                                   kMaxSelected));
  ASSERT_EQ(tensor_core.output.size(), size_t{(kPrefillTokens + 1) * 2 * 256});
  ASSERT_EQ(tensor_core.output.size(), reference.output.size());
  float max_err = 0.0f;
  float max_abs = 0.0f;
  for (size_t i = static_cast<size_t>(kPrefillTokens) * 2 * 256; i < reference.output.size(); ++i) {
    ASSERT_TRUE(std::isfinite(reference.output[i].ToFloat())) << i;
    max_abs = std::max(max_abs, std::abs(reference.output[i].ToFloat()));
    max_err = MaxAbsErr(max_err, tensor_core.output[i].ToFloat(), reference.output[i].ToFloat());
  }
  EXPECT_GT(max_abs, 0.01f);
  EXPECT_LE(max_err, 0.05f) << "max_abs_err=" << max_err;
}

// Present caches and side planes bound to buffers separate from the past inputs: each call copies the past payload
// and scales forward, appends the new tokens there, and leaves the past inputs untouched. A decode that reads the
// returned buffers must match the same steps run in place.
TEST(DynamicSparseAttentionKvFormatCudaTest, SeparatePresentBuffersCarryPastForward) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  constexpr int kPrefillTokens = 12;
  const std::vector<DsaDynamicKvStep> steps = {RandomDsaStep(/*past=*/0, kPrefillTokens, 0.5f, 61),
                                               RandomDsaStep(kPrefillTokens, /*seq=*/1, 0.5f, 71)};
  std::vector<std::string> presets = {"nvfp4_g16"};
#if !defined(DISABLE_FLOAT8_TYPES) && defined(USE_FP8_KV_CACHE)
  presets.push_back("k8v4");
#endif
  for (const auto& preset : presets) {
    SCOPED_TRACE(preset);
    DsaDynamicKvRun aliased_run, separate_run;
    ASSERT_STATUS_OK(RunDsaDynamicKv(preset, /*present_outputs=*/true, /*head_sink=*/false, steps, aliased_run));
    ASSERT_STATUS_OK(RunDsaDynamicKv(preset, /*present_outputs=*/true, /*head_sink=*/false, steps, separate_run,
                                     /*capacity=*/16, /*max_selected=*/4, /*separate_present=*/true));
    EXPECT_TRUE(separate_run.past_inputs_unchanged);
    EXPECT_EQ(separate_run.past_key_after, aliased_run.past_key_after);
    EXPECT_EQ(separate_run.key_side_after, aliased_run.key_side_after);
    EXPECT_EQ(separate_run.value_side_after, aliased_run.value_side_after);
    ASSERT_EQ(separate_run.output.size(), size_t{(kPrefillTokens + 1) * 2 * 256});
    ASSERT_EQ(separate_run.output.size(), aliased_run.output.size());
    for (size_t i = 0; i < separate_run.output.size(); ++i) {
      ASSERT_EQ(separate_run.output[i].val, aliased_run.output[i].val) << i;
    }
  }
}

// The attention sink takes part in the softmax for the dynamic KV formats: a sink logit far above the scores absorbs
// nearly all of the probability mass, so the output is close to zero. (The tensor-core kernel has no sink, so a node
// with one runs on the reference kernel.)
TEST(DynamicSparseAttentionKvFormatCudaTest, HeadSinkTakesPartInTheSoftmax) {
  if (DefaultCudaExecutionProvider() == nullptr) {
    GTEST_SKIP() << "CUDA EP unavailable";
  }
  const std::vector<DsaDynamicKvStep> steps = {RandomDsaStep(/*past=*/0, /*seq=*/4, 0.5f, 81)};
  std::vector<std::string> presets = {"nvfp4_g16"};
#if !defined(DISABLE_FLOAT8_TYPES) && defined(USE_FP8_KV_CACHE)
  presets.push_back("k8v4");
#endif
  auto max_abs = [](const std::vector<BFloat16>& values) {
    float m = 0.0f;
    for (const auto& x : values) m = std::max(m, std::abs(x.ToFloat()));
    return m;
  };
  for (const auto& preset : presets) {
    SCOPED_TRACE(preset);
    DsaDynamicKvRun no_sink, large_sink;
    ASSERT_STATUS_OK(RunDsaDynamicKv(preset, /*present_outputs=*/true, /*head_sink=*/false, steps, no_sink));
    ASSERT_STATUS_OK(RunDsaDynamicKv(preset, /*present_outputs=*/true, /*head_sink=*/true, steps, large_sink,
                                     /*capacity=*/16, /*max_selected=*/4, /*separate_present=*/false,
                                     /*sink_value=*/30.0f));
    EXPECT_GT(max_abs(no_sink.output), 0.01f);
    EXPECT_LT(max_abs(large_sink.output), 1e-4f);
  }
}
#endif  // defined(USE_INT4_KV_CACHE)

#endif  // defined(USE_CUDA)

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && !defined(DISABLE_CONTRIB_OPS)
