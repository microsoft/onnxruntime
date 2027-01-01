// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Unit tests for the fpA_intB / MatMulNBits GEMM tactic cache utilities.
// GemmTacticCacheTest uses synthetic signatures and needs no GPU.
// GemmTacticCacheCudaTest additionally exercises the profiler's CUDA events.
//
// Built into onnxruntime_providers_cuda_ut (onnxruntime_ENABLE_CUDA_EP_INTERNAL_TESTS=ON); run like:
//  ./onnxruntime_provider_test --gtest_filter=CUDA_EP_Unittest.All
// Plugin builds register these directly: --gtest_filter=GemmTacticCache*.*
#if USE_FPA_INTB_GEMM
#include <gtest/gtest.h>

#include <cstdio>
#include <barrier>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <thread>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#endif

#include "contrib_ops/cuda/llm/gemm_tactic_cache.h"
#include "contrib_ops/cuda/llm/gemm_profiler.h"
#if !defined(ORT_UNIT_TEST_HAS_CUDA_PLUGIN_EP)
#include "contrib_ops/cuda/llm/fpA_intB_gemm_profiler.h"
#include "contrib_ops/cuda/quantization/matmul_nbits_tactic_cache.h"
#include "core/providers/cuda/cuda_execution_provider.h"
#include "core/providers/cuda/cuda_execution_provider_info.h"
#endif
#include "test/util/include/scoped_env_vars.h"

namespace onnxruntime {
namespace test {

namespace gc = onnxruntime::llm::gemm_cache;
using onnxruntime::llm::cutlass_extensions::ClusterShape;
using onnxruntime::llm::cutlass_extensions::CutlassGemmConfig;
using onnxruntime::llm::cutlass_extensions::CutlassTileConfig;
using onnxruntime::llm::cutlass_extensions::CutlassTileConfigSM90;
using onnxruntime::llm::cutlass_extensions::MainloopScheduleType;
using onnxruntime::llm::cutlass_extensions::SplitKStyle;

namespace {

#if !defined(ORT_UNIT_TEST_HAS_CUDA_PLUGIN_EP)
class CacheTestProfiler : public onnxruntime::llm::kernels::weight_only::WeightOnlyGroupwiseQuantGemmPluginProfiler {
 public:
  size_t launches = 0;

 protected:
  bool hasRunnerContext() const override { return true; }
  void runTactic(int, int, int, const CutlassGemmConfig&, char*, const cudaStream_t&) override { ++launches; }
  size_t computeTmpSize(size_t, size_t, size_t) override { return 0; }
  std::vector<CutlassGemmConfig> getTactics(int, int, int) const override { return {CutlassGemmConfig{}}; }
  bool checkTactic(int, int, int, const CutlassGemmConfig&) const override { return true; }
  float getSelectionTime(int, int, int, const CutlassGemmConfig&, float time) const override { return time; }
};
#endif  // !defined(ORT_UNIT_TEST_HAS_CUDA_PLUGIN_EP)

gc::HardwareSignature MakeSignature(const std::string& device_name = "TEST GPU 4090", int sm = 80) {
  gc::HardwareSignature sig;
  sig.device_name = device_name;
  sig.sm = sm;
  sig.multiprocessor_count = 108;
  sig.cuda_runtime = 13000;
  sig.cuda_driver = 13000;
  sig.ort_version = "1.28.0";
  sig.ort_git_commit = "deadbeef";
  sig.ort_build_config = "Release";
  return sig;
}

gc::MatMulNBitsKey MakeKey(int n_16b = 3072, int k = 4096) {
  gc::MatMulNBitsKey key;
  key.n_16b = n_16b;
  key.k = k;
  key.activation_dtype = "half";
  key.weight_type = "uint4b_t";
  key.bits = 4;
  key.block_size = 64;
  key.has_zero_points = true;
  key.zero_point_dtype = "uint4b_t";
  key.gemv_enabled = true;
  key.packing_sm = 80;
  return key;
}

CutlassGemmConfig MakeSm80Config() {
  CutlassGemmConfig c;
  c.sm_version = 80;
  c.tile_config_sm80 = CutlassTileConfig::CtaShape64x128x64_WarpShape32x64x64;
  c.split_k_style = SplitKStyle::SPLIT_K_SERIAL;
  c.split_k_factor = 4;
  c.stages = 3;
  c.is_tma_warp_specialized = false;
  c.enableCudaKernel = false;
  return c;
}

CutlassGemmConfig MakeSm90Config() {
  CutlassGemmConfig c;
  c.sm_version = 90;
  c.tile_config_sm90 = CutlassTileConfigSM90::CtaShape128x128x128B;
  c.mainloop_schedule = MainloopScheduleType::COOPERATIVE;
  c.cluster_shape = ClusterShape::ClusterShape_2x1x1;
  c.is_tma_warp_specialized = true;
  c.enableCudaKernel = false;
  return c;
}

void ExpectConfigEqual(const CutlassGemmConfig& a, const CutlassGemmConfig& b) {
  EXPECT_EQ(a.sm_version, b.sm_version);
  EXPECT_EQ(static_cast<int>(a.tile_config_sm80), static_cast<int>(b.tile_config_sm80));
  EXPECT_EQ(static_cast<int>(a.tile_config_sm90), static_cast<int>(b.tile_config_sm90));
  EXPECT_EQ(static_cast<int>(a.tile_config_sm100), static_cast<int>(b.tile_config_sm100));
  EXPECT_EQ(static_cast<int>(a.tile_config_sm120), static_cast<int>(b.tile_config_sm120));
  EXPECT_EQ(static_cast<int>(a.split_k_style), static_cast<int>(b.split_k_style));
  EXPECT_EQ(a.split_k_factor, b.split_k_factor);
  EXPECT_EQ(a.stages, b.stages);
  EXPECT_EQ(static_cast<int>(a.cluster_shape), static_cast<int>(b.cluster_shape));
  EXPECT_EQ(static_cast<int>(a.mainloop_schedule), static_cast<int>(b.mainloop_schedule));
  EXPECT_EQ(static_cast<int>(a.epilogue_schedule), static_cast<int>(b.epilogue_schedule));
  EXPECT_EQ(a.is_tma_warp_specialized, b.is_tma_warp_specialized);
  EXPECT_EQ(a.enableCudaKernel, b.enableCudaKernel);
  EXPECT_EQ(a.cudaKernelVariant, b.cudaKernelVariant);
}

// Returns a unique temp file prefix and removes any leftover files from a prior run.
std::string UniqueTempPrefix(const std::string& tag) {
  auto dir = std::filesystem::temp_directory_path();
  std::string prefix = (dir / ("ort_gemm_tactic_cache_test_" + tag)).string();
  std::string file = prefix + ".matmulnbits_fpa_intb.tsv";
  std::error_code ec;
  std::filesystem::remove(file, ec);
  std::filesystem::remove(file + ".lock", ec);
  std::filesystem::remove(file + ".tmp", ec);
  return prefix;
}

void CleanUp(const std::string& file) {
  std::error_code ec;
  std::filesystem::remove(file, ec);
  std::filesystem::remove(file + ".lock", ec);
  std::filesystem::remove(file + ".tmp", ec);
}

}  // namespace

TEST(GemmTacticCacheTest, TsvEncodeDecodeRoundTrip) {
  const std::vector<std::string> samples = {
      "NVIDIA A100-SXM4-80GB",
      "has\ttab",
      "has\nnewline",
      "has%percent",
      "mix\t%\n\rall",
      "",
  };
  for (const auto& s : samples) {
    std::string encoded = gc::TsvEncode(s);
    EXPECT_EQ(encoded.find('\t'), std::string::npos) << "encoded still has tab: " << s;
    EXPECT_EQ(encoded.find('\n'), std::string::npos) << "encoded still has newline: " << s;
    EXPECT_EQ(gc::TsvDecode(encoded), s) << "round-trip failed for: " << s;
  }
}

TEST(GemmTacticCacheTest, TsvDecodeKeepsMalformedEscapes) {
  EXPECT_EQ(gc::TsvDecode("%-1"), "%-1");
  EXPECT_EQ(gc::TsvDecode("% 9"), "% 9");
  EXPECT_EQ(gc::TsvDecode("%4"), "%4");
  EXPECT_EQ(gc::TsvDecode("a%41b"), "aAb");
}

TEST(GemmTacticCacheTest, ResolveFilePathSessionConfig) {
  ScopedEnvironmentVariables scoped_env_vars{
      {{gc::kEnvCachePrefix, "/tmp/env_model"}, {gc::kEnvCacheDir, "/tmp/env_dir"}}};
  const auto sig = MakeSignature("NVIDIA H200", 90);
  const std::string suffix = ".matmulnbits_fpa_intb.tsv";
  EXPECT_EQ(gc::MatMulNBitsTacticCache::ResolveFilePath("/tmp/dir", "", sig),
            "/tmp/dir/NVIDIA_H200_sm90" + suffix);
  EXPECT_EQ(gc::MatMulNBitsTacticCache::ResolveFilePath("", "/tmp/model", sig), "/tmp/model" + suffix);
  // A prefix wins over a directory.
  EXPECT_EQ(gc::MatMulNBitsTacticCache::ResolveFilePath("/tmp/dir", "/tmp/model", sig), "/tmp/model" + suffix);
}

TEST(GemmTacticCacheTest, ResolveFilePathEnvironmentDisabled) {
  const auto sig = MakeSignature();
  ScopedEnvironmentVariables scoped_env_vars{
      {{gc::kEnvCachePrefix, std::nullopt}, {gc::kEnvCacheDir, std::nullopt}}};
  EXPECT_TRUE(gc::MatMulNBitsTacticCache::ResolveFilePath("", "", sig).empty());

  ScopedEnvironmentVariables empty_env_vars{
      {{gc::kEnvCachePrefix, ""}, {gc::kEnvCacheDir, ""}}};
  EXPECT_TRUE(gc::MatMulNBitsTacticCache::ResolveFilePath("", "", sig).empty());
}

TEST(GemmTacticCacheTest, ResolveFilePathEnvironmentFallback) {
  const auto sig = MakeSignature("NVIDIA H200", 90);
  const std::string suffix = ".matmulnbits_fpa_intb.tsv";
  const std::string dir = "/tmp/cache \xE4\xB8\xAD";
  const std::string prefix = "/tmp/model \xE4\xB8\xAD";
  ScopedEnvironmentVariables scoped_env_vars{
      {{gc::kEnvCachePrefix, std::nullopt}, {gc::kEnvCacheDir, dir}}};
  EXPECT_EQ(gc::MatMulNBitsTacticCache::ResolveFilePath("", "", sig),
            dir + "/NVIDIA_H200_sm90" + suffix);

  {
    ScopedEnvironmentVariables prefix_env_var{{{gc::kEnvCachePrefix, prefix}}};
    EXPECT_EQ(gc::MatMulNBitsTacticCache::ResolveFilePath("", "", sig), prefix + suffix);
  }

  {
    ScopedEnvironmentVariables prefix_only_env_vars{
        {{gc::kEnvCachePrefix, prefix}, {gc::kEnvCacheDir, std::nullopt}}};
    EXPECT_EQ(gc::MatMulNBitsTacticCache::ResolveFilePath("", "", sig), prefix + suffix);
  }
}

TEST(GemmTacticCacheTest, ConfigColumnsRoundTripSm80) {
  const CutlassGemmConfig original = MakeSm80Config();
  std::vector<std::string> row;
  gc::AppendConfigColumns(row, original);
  ASSERT_EQ(row.size(), static_cast<size_t>(gc::kNumConfigColumns));

  auto parsed = gc::ParseConfigColumns(row, 0);
  ASSERT_TRUE(parsed.has_value());
  ASSERT_TRUE(parsed->has_value());
  ExpectConfigEqual(original, **parsed);
}

TEST(GemmTacticCacheTest, ConfigColumnsRoundTripSm90) {
  const CutlassGemmConfig original = MakeSm90Config();
  std::vector<std::string> row;
  gc::AppendConfigColumns(row, original);
  auto parsed = gc::ParseConfigColumns(row, 0);
  ASSERT_TRUE(parsed.has_value());
  ASSERT_TRUE(parsed->has_value());
  ExpectConfigEqual(original, **parsed);
}

TEST(GemmTacticCacheTest, ConfigColumnsNullTacticRoundTrip) {
  std::vector<std::string> row;
  gc::AppendConfigColumns(row, std::nullopt);  // profiled bucket with no valid tactic
  auto parsed = gc::ParseConfigColumns(row, 0);
  ASSERT_TRUE(parsed.has_value());    // outer: the columns parsed
  EXPECT_FALSE(parsed->has_value());  // inner: no valid tactic
}

TEST(GemmTacticCacheTest, ConfigColumnsRoundTripPairedGemv) {
  CutlassGemmConfig original;
  original.enableCudaKernel = true;
  original.cudaKernelVariant = 1;
  std::vector<std::string> row;
  gc::AppendConfigColumns(row, original);
  auto parsed = gc::ParseConfigColumns(row, 0);
  ASSERT_TRUE(parsed.has_value() && parsed->has_value());
  ExpectConfigEqual(original, **parsed);

  row.back() = "8";
  EXPECT_FALSE(gc::ParseConfigColumns(row, 0).has_value());
  row.back() = "-1";
  EXPECT_FALSE(gc::ParseConfigColumns(row, 0).has_value());
}

TEST(GemmTacticCacheTest, ConfigColumnsRoundTripDecodeVariants) {
  for (int variant = 2; variant <= 7; ++variant) {
    auto config = MakeSm80Config();
    config.enableCudaKernel = true;
    config.cudaKernelVariant = variant;
    std::vector<std::string> row;
    gc::AppendConfigColumns(row, config);
    const auto parsed = gc::ParseConfigColumns(row, 0);
    ASSERT_TRUE(parsed.has_value() && parsed->has_value());
    ExpectConfigEqual(config, **parsed);
    row[row.size() - 2] = "0";
    EXPECT_FALSE(gc::ParseConfigColumns(row, 0).has_value());
  }
}

TEST(GemmTacticCacheTest, DecodeUpgradeRejectsOldSelectionVersion) {
  const auto file = UniqueTempPrefix("decode_version") + ".matmulnbits_fpa_intb.tsv";
  gc::MatMulNBitsTacticCache writer(file, MakeSignature());
  writer.Put(MakeKey(), 1, MakeSm80Config());
  ASSERT_TRUE(writer.Flush().IsOK());
  std::ifstream input(file);
  std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  const std::string version_line = std::string("# tactic_selection_version\t") + gc::kTacticSelectionVersion;
  const auto position = contents.find(version_line);
  ASSERT_NE(position, std::string::npos);
  contents.replace(position, version_line.size(), "# tactic_selection_version\t3");
  std::istringstream old(contents);
  gc::MatMulNBitsTacticCache reader(file, MakeSignature());
  ASSERT_TRUE(reader.Load(old).IsOK());
  EXPECT_TRUE(reader.GetAll(MakeKey()).empty());
  CleanUp(file);
}

// Readers find their columns by name and ignore others. A version 7 reader does not know overlapped_gemv, so it would
// merge the tactics of plain and overlapping launches. It accepts only files that state version 7.
TEST(GemmTacticCacheTest, Version7ReaderRejectsLaunchModes) {
  const auto file = UniqueTempPrefix("launch_mode_version") + ".matmulnbits_fpa_intb.tsv";
  const auto plain = MakeKey();
  auto overlapped = plain;
  overlapped.overlapped_gemv = true;
  gc::MatMulNBitsTacticCache writer(file, MakeSignature());
  writer.Put(plain, 8, MakeSm80Config());
  writer.Put(overlapped, 8, MakeSm90Config());
  ASSERT_TRUE(writer.Flush().IsOK());
  std::string contents;
  {
    std::ifstream in(file);
    contents.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  EXPECT_NE(contents.find("\toverlapped_gemv\t"), std::string::npos);
  EXPECT_EQ(contents.find("# tactic_selection_version\t7\n"), std::string::npos);

  // This reader does not accept a version 7 file either.
  const std::string version_line = std::string("# tactic_selection_version\t") + gc::kTacticSelectionVersion;
  const auto position = contents.find(version_line);
  ASSERT_NE(position, std::string::npos);
  contents.replace(position, version_line.size(), "# tactic_selection_version\t7");
  std::istringstream old(contents);
  gc::MatMulNBitsTacticCache reader(file, MakeSignature());
  ASSERT_TRUE(reader.Load(old).IsOK());
  EXPECT_TRUE(reader.GetAll(plain).empty());
  EXPECT_TRUE(reader.GetAll(overlapped).empty());
  CleanUp(file);
}

TEST(GemmTacticCacheTest, TensorCoreSettingsHaveSeparateProfiles) {
  using onnxruntime::llm::kernels::weight_only::GemmIdCore;
  const GemmIdCore scalar(1024, 4096, onnxruntime::llm::nvinfer::DataType::kBF16);
  auto tc = scalar;
  tc.tensor_core = true;
  EXPECT_FALSE(scalar == tc);
  auto swiglu = tc;
  swiglu.swiglu = true;
  EXPECT_FALSE(tc == swiglu);
  auto short_scales = tc;
  short_scales.short_scales = true;
  EXPECT_FALSE(tc == short_scales);
  auto overlapped = tc;
  overlapped.overlapped = true;
  EXPECT_FALSE(tc == overlapped);

  const std::string file = UniqueTempPrefix("tensor_core") + ".matmulnbits_fpa_intb.tsv";
  auto scalar_key = MakeKey();
  auto tc_key = scalar_key;
  tc_key.tensor_core_gemv = true;
  {
    gc::MatMulNBitsTacticCache cache(file, MakeSignature());
    cache.Put(scalar_key, 8, MakeSm80Config());
    EXPECT_FALSE(cache.Get(tc_key, 8).has_value());
    cache.Put(tc_key, 8, MakeSm90Config());
    ASSERT_TRUE(cache.Flush().IsOK());
  }
  gc::MatMulNBitsTacticCache cache(file, MakeSignature());
  ASSERT_TRUE(cache.Load().IsOK());
  auto scalar_config = cache.Get(scalar_key, 8);
  auto tc_config = cache.Get(tc_key, 8);
  ASSERT_TRUE(scalar_config.has_value() && scalar_config->has_value());
  ASSERT_TRUE(tc_config.has_value() && tc_config->has_value());
  ExpectConfigEqual(MakeSm80Config(), **scalar_config);
  ExpectConfigEqual(MakeSm90Config(), **tc_config);
  CleanUp(file);
}

TEST(GemmTacticCacheTest, StoreLoadRoundTrip) {
  const std::string prefix = UniqueTempPrefix("roundtrip");
  const std::string file = prefix + ".matmulnbits_fpa_intb.tsv";
  const gc::HardwareSignature sig = MakeSignature();
  const gc::MatMulNBitsKey key = MakeKey();

  {
    gc::MatMulNBitsTacticCache cache(file, sig);
    cache.Put(key, 1, MakeSm80Config());
    cache.Put(key, 64, MakeSm90Config());
    cache.Put(key, 128, std::nullopt);  // negative result
    ASSERT_TRUE(cache.Flush().IsOK());
  }

  gc::MatMulNBitsTacticCache reloaded(file, sig);
  ASSERT_TRUE(reloaded.Load().IsOK());

  auto c1 = reloaded.Get(key, 1);
  ASSERT_TRUE(c1.has_value());
  ASSERT_TRUE(c1->has_value());
  ExpectConfigEqual(MakeSm80Config(), **c1);

  auto c64 = reloaded.Get(key, 64);
  ASSERT_TRUE(c64.has_value());
  ASSERT_TRUE(c64->has_value());
  ExpectConfigEqual(MakeSm90Config(), **c64);

  auto c128 = reloaded.Get(key, 128);
  EXPECT_FALSE(c128.has_value());  // Temporary profiling failures are never persisted.

  EXPECT_FALSE(reloaded.Get(key, 999).has_value());  // never profiled

  CleanUp(file);
}

TEST(GemmTacticCacheTest, SignatureMismatchRejected) {
  const std::string prefix = UniqueTempPrefix("sigmismatch");
  const std::string file = prefix + ".matmulnbits_fpa_intb.tsv";
  const gc::MatMulNBitsKey key = MakeKey();

  {
    gc::MatMulNBitsTacticCache cache(file, MakeSignature("NVIDIA RTX 4090", 89));
    cache.Put(key, 1, MakeSm80Config());
    ASSERT_TRUE(cache.Flush().IsOK());
  }

  // Different device name -> file must be rejected on load.
  gc::MatMulNBitsTacticCache other(file, MakeSignature("NVIDIA RTX 4060", 89));
  ASSERT_TRUE(other.Load().IsOK());
  EXPECT_FALSE(other.Get(key, 1).has_value());

  // Same signature -> accepted.
  gc::MatMulNBitsTacticCache same(file, MakeSignature("NVIDIA RTX 4090", 89));
  ASSERT_TRUE(same.Load().IsOK());
  EXPECT_TRUE(same.Get(key, 1).has_value());

  CleanUp(file);
}

TEST(GemmTacticCacheTest, GitCommitAndBuildConfigNotStrict) {
  const std::string prefix = UniqueTempPrefix("nonstrict");
  const std::string file = prefix + ".matmulnbits_fpa_intb.tsv";
  const gc::MatMulNBitsKey key = MakeKey();

  // Write with one git commit / build config.
  gc::HardwareSignature writer = MakeSignature();
  writer.ort_git_commit = "commit_aaaa";
  writer.ort_build_config = "Release";
  {
    gc::MatMulNBitsTacticCache cache(file, writer);
    cache.Put(key, 1, MakeSm80Config());
    ASSERT_TRUE(cache.Flush().IsOK());
  }

  // A reader with a DIFFERENT git commit and build config, but the same device/sm/cuda_runtime/
  // ort_version, must still accept the cache: those two fields are diagnostic-only.
  gc::HardwareSignature reader = MakeSignature();
  reader.ort_git_commit = "commit_bbbb";
  reader.ort_build_config = "Debug";
  gc::MatMulNBitsTacticCache reloaded(file, reader);
  ASSERT_TRUE(reloaded.Load().IsOK());
  EXPECT_TRUE(reloaded.Get(key, 1).has_value());

  // A different ort_version is still rejected (it remains part of the strict guard).
  gc::HardwareSignature other_version = MakeSignature();
  other_version.ort_version = "9.9.9";
  gc::MatMulNBitsTacticCache rejected(file, other_version);
  ASSERT_TRUE(rejected.Load().IsOK());
  EXPECT_FALSE(rejected.Get(key, 1).has_value());

  CleanUp(file);
}

TEST(GemmTacticCacheTest, AppendedColumnTolerated) {
  const std::string prefix = UniqueTempPrefix("appendcol");
  const std::string file = prefix + ".matmulnbits_fpa_intb.tsv";
  const gc::HardwareSignature sig = MakeSignature();
  const gc::MatMulNBitsKey key = MakeKey();

  {
    gc::MatMulNBitsTacticCache cache(file, sig);
    cache.Put(key, 8, MakeSm80Config());
    ASSERT_TRUE(cache.Flush().IsOK());
  }

  // Simulate a future writer that appended an extra trailing column to the header and rows.
  std::vector<std::string> lines;
  {
    std::ifstream in(file);
    std::string line;
    bool header_seen = false;
    while (std::getline(in, line)) {
      if (!line.empty() && line[0] != '#') {
        line += (header_seen ? "\t999" : "\tfuture_col");
        header_seen = true;
      }
      lines.push_back(line);
    }
  }
  {
    std::ofstream out(file, std::ios::trunc);
    for (const auto& l : lines) {
      out << l << '\n';
    }
  }

  // Reader must map by column name and ignore the unknown appended column.
  gc::MatMulNBitsTacticCache reloaded(file, sig);
  ASSERT_TRUE(reloaded.Load().IsOK());
  auto c8 = reloaded.Get(key, 8);
  ASSERT_TRUE(c8.has_value());
  ASSERT_TRUE(c8->has_value());
  ExpectConfigEqual(MakeSm80Config(), **c8);

  CleanUp(file);
}

TEST(GemmTacticCacheTest, FlushMergesSequentialRows) {
  const std::string prefix = UniqueTempPrefix("merge");
  const std::string file = prefix + ".matmulnbits_fpa_intb.tsv";
  const gc::HardwareSignature sig = MakeSignature();
  const gc::MatMulNBitsKey key = MakeKey();

  // First writer persists bucket 1.
  {
    gc::MatMulNBitsTacticCache a(file, sig);
    a.Put(key, 1, MakeSm80Config());
    ASSERT_TRUE(a.Flush().IsOK());
  }

  // Second writer (independent instance) persists bucket 64; Flush must merge, not clobber.
  {
    gc::MatMulNBitsTacticCache b(file, sig);
    b.Put(key, 64, MakeSm90Config());
    ASSERT_TRUE(b.Flush().IsOK());
  }

  gc::MatMulNBitsTacticCache reloaded(file, sig);
  ASSERT_TRUE(reloaded.Load().IsOK());
  EXPECT_TRUE(reloaded.Get(key, 1).has_value());
  EXPECT_TRUE(reloaded.Get(key, 64).has_value());

  CleanUp(file);
}

TEST(GemmTacticCacheTest, SelectionVersionMismatchRejected) {
  const std::string prefix = UniqueTempPrefix("selversion");
  const std::string file = prefix + ".matmulnbits_fpa_intb.tsv";
  const gc::HardwareSignature sig = MakeSignature();
  const gc::MatMulNBitsKey key = MakeKey();
  {
    gc::MatMulNBitsTacticCache cache(file, sig);
    cache.Put(key, 1, MakeSm80Config());
    ASSERT_TRUE(cache.Flush().IsOK());
  }

  std::vector<std::string> lines;
  {
    std::ifstream in(file);
    std::string line;
    while (std::getline(in, line)) {
      if (line.rfind("# tactic_selection_version\t", 0) == 0) {
        line = "# tactic_selection_version\tstale";
      }
      lines.push_back(line);
    }
  }
  {
    std::ofstream out(file, std::ios::trunc);
    for (const auto& l : lines) {
      out << l << '\n';
    }
  }

  gc::MatMulNBitsTacticCache reloaded(file, sig);
  ASSERT_TRUE(reloaded.Load().IsOK());
  EXPECT_FALSE(reloaded.Get(key, 1).has_value());

  // Saving new tactics replaces the rejected file and keeps none of its rows.
  reloaded.Put(key, 64, MakeSm90Config());
  ASSERT_TRUE(reloaded.Flush().IsOK());
  gc::MatMulNBitsTacticCache replaced(file, sig);
  ASSERT_TRUE(replaced.Load().IsOK());
  EXPECT_TRUE(replaced.Get(key, 64).has_value());
  EXPECT_FALSE(replaced.Get(key, 1).has_value());

  CleanUp(file);
}

TEST(GemmTacticCacheTest, FlushCreatesMissingDirectory) {
  const auto dir = std::filesystem::temp_directory_path() / "ort_gemm_tactic_cache_test_newdir";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  const std::string file = (dir / "nested" / "cache.matmulnbits_fpa_intb.tsv").string();
  const gc::HardwareSignature sig = MakeSignature();
  const gc::MatMulNBitsKey key = MakeKey();
  {
    gc::MatMulNBitsTacticCache cache(file, sig);
    cache.Put(key, 1, MakeSm80Config());
    ASSERT_TRUE(cache.Flush().IsOK());
  }

  gc::MatMulNBitsTacticCache reloaded(file, sig);
  ASSERT_TRUE(reloaded.Load().IsOK());
  EXPECT_TRUE(reloaded.Get(key, 1).has_value());

  // Only the cache and its lock file remain; per-writer temp files are renamed away.
  size_t entries = 0;
  for (const auto& entry : std::filesystem::directory_iterator(dir / "nested")) {
    static_cast<void>(entry);
    ++entries;
  }
  EXPECT_EQ(entries, 2u);
  std::filesystem::remove_all(dir, ec);
}

// The process-global profile map must not share tactics across variants that the persistent key separates.
TEST(GemmTacticCacheTest, GemmIdCoreSeparatesQuantVariants) {
  using onnxruntime::llm::kernels::weight_only::GemmIdCore;
  using onnxruntime::llm::kernels::weight_only::GemmIdCoreHash;
  const auto dtype = onnxruntime::llm::nvinfer::DataType::kHALF;
  const GemmIdCore base(1024, 4096, dtype, 80, 4, 64, false, true);

  EXPECT_EQ(base, GemmIdCore(1024, 4096, dtype, 80, 4, 64, false, true));
  EXPECT_EQ(GemmIdCoreHash{}(base), GemmIdCoreHash{}(GemmIdCore(1024, 4096, dtype, 80, 4, 64, false, true)));
  EXPECT_FALSE(base == GemmIdCore(1024, 4096, dtype, 80, 8, 64, false, true));
  EXPECT_FALSE(base == GemmIdCore(1024, 4096, dtype, 80, 4, 128, false, true));
  EXPECT_FALSE(base == GemmIdCore(1024, 4096, dtype, 80, 4, 64, true, true));
  EXPECT_FALSE(base == GemmIdCore(1024, 4096, dtype, 80, 4, 64, false, false));
  EXPECT_FALSE(base == GemmIdCore(1024, 4096, dtype, 80, 4, 64, false, true, true));
  EXPECT_FALSE(base == GemmIdCore(1024, 4096, dtype, 80, 4, 64, false, true, false, "NVIDIA RTX 4090"));

  // Same packing SM, different GPU: the process-global map must not mix their tactics.
  const GemmIdCore rtx4090(1024, 4096, dtype, 80, 4, 64, false, true, false, "NVIDIA RTX 4090");
  const GemmIdCore rtx4060(1024, 4096, dtype, 80, 4, 64, false, true, false, "NVIDIA RTX 4060");
  EXPECT_FALSE(rtx4090 == rtx4060);
  EXPECT_EQ(rtx4090, GemmIdCore(1024, 4096, dtype, 80, 4, 64, false, true, false, "NVIDIA RTX 4090"));
  EXPECT_FALSE(base == GemmIdCore(1024, 4096, dtype, 80, 4, 64, false, true, false, "", true, 0));
  EXPECT_FALSE(base == GemmIdCore(1024, 4096, dtype, 80, 4, 64, false, true, false, "", false, 1));
  EXPECT_FALSE(base == GemmIdCore(1024, 4096, dtype, 80, 4, 64, false, true, false, "", false, 2));
}

TEST(GemmTacticCacheTest, GemvOptionsArePartOfPersistentKey) {
  const std::string file = UniqueTempPrefix("gemv_options") + ".matmulnbits_fpa_intb.tsv";
  const auto sig = MakeSignature();
  const auto base = MakeKey();
  auto paired = base;
  paired.paired_gemv_mode = 1;
  auto forced = base;
  forced.paired_gemv_mode = 2;
  auto wave_aware = base;
  wave_aware.wave_aware_gemv = true;
  auto swiglu = base;
  swiglu.swiglu = true;
  auto short_scales = base;
  short_scales.short_scales = true;
  auto overlapped = base;
  overlapped.overlapped_gemv = true;
  CutlassGemmConfig paired_config;
  paired_config.enableCudaKernel = true;
  paired_config.cudaKernelVariant = 1;
  {
    gc::MatMulNBitsTacticCache cache(file, sig);
    cache.Put(base, 8, MakeSm80Config());
    cache.Put(paired, 8, paired_config);
    cache.Put(forced, 8, paired_config);
    cache.Put(wave_aware, 8, MakeSm90Config());
    EXPECT_FALSE(cache.Get(swiglu, 8).has_value());
    cache.Put(swiglu, 8, MakeSm90Config());
    cache.Put(short_scales, 8, MakeSm90Config());
    EXPECT_FALSE(cache.Get(overlapped, 8).has_value());
    cache.Put(overlapped, 8, MakeSm90Config());
    ASSERT_TRUE(cache.Flush().IsOK());
  }
  gc::MatMulNBitsTacticCache reloaded(file, sig);
  ASSERT_TRUE(reloaded.Load().IsOK());
  for (const auto& key : {base, paired, forced, wave_aware, swiglu, short_scales, overlapped}) {
    auto config = reloaded.Get(key, 8);
    ASSERT_TRUE(config.has_value() && config->has_value());
    const bool sm90_config = key.wave_aware_gemv || key.swiglu || key.short_scales || key.overlapped_gemv;
    ExpectConfigEqual(key.paired_gemv_mode != 0 ? paired_config
                      : sm90_config             ? MakeSm90Config()
                                                : MakeSm80Config(),
                      **config);
  }

  // Rows from before the last key column do not say how their GEMV was launched.
  std::string contents;
  {
    std::ifstream in(file);
    contents.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  const std::string column = "\toverlapped_gemv\t";
  ASSERT_NE(contents.find(column), std::string::npos);
  contents.replace(contents.find(column), column.size(), "\tanother_column\t");
  std::istringstream old(contents);
  gc::MatMulNBitsTacticCache reader(file, sig);
  ASSERT_TRUE(reader.Load(old).IsOK());
  EXPECT_TRUE(reader.GetAll(base).empty());
  EXPECT_TRUE(reader.GetAll(overlapped).empty());
  CleanUp(file);
}

#if !defined(ORT_UNIT_TEST_HAS_CUDA_PLUGIN_EP)
TEST(GemmTacticCacheTest, CachedGemvRespectsPairedMode) {
  using namespace onnxruntime::llm::kernels::weight_only;
  class Profiler : public WeightOnlyGroupwiseQuantGemmPluginProfiler {
   public:
    using WeightOnlyGroupwiseQuantGemmPluginProfiler::checkTactic;
  } profiler;
  CutlassGemmConfig paired;
  paired.enableCudaKernel = true;
  paired.cudaKernelVariant = 1;
  CutlassGemmConfig sequential = paired;
  sequential.cudaKernelVariant = 0;
  for (int mode : {0, 1, 2}) {
    profiler.setPairedGemvMode(mode);
    EXPECT_EQ(profiler.checkTactic(8, 16, 128, paired), mode != 0);
    EXPECT_EQ(profiler.checkTactic(8, 16, 128, sequential), mode != 2);
    EXPECT_EQ(profiler.checkTactic(8, 16, 128, MakeSm80Config()), mode != 2);
    EXPECT_FALSE(profiler.checkTactic(4, 16, 128, paired));
    EXPECT_TRUE(profiler.checkTactic(4, 16, 128, sequential));
    EXPECT_FALSE(profiler.checkTactic(16, 16, 128, paired));
    EXPECT_FALSE(profiler.checkTactic(16, 16, 128, sequential));
  }

  // The paired-K kernel has no SwiGLU epilogue: such nodes keep the other tactics in every mode.
  profiler.setSwiGlu(true);
  for (int mode : {0, 1, 2}) {
    profiler.setPairedGemvMode(mode);
    EXPECT_FALSE(profiler.checkTactic(8, 16, 128, paired));
    EXPECT_TRUE(profiler.checkTactic(8, 16, 128, sequential));
    EXPECT_TRUE(profiler.checkTactic(8, 16, 128, MakeSm80Config()));
  }
}

TEST(GemmTacticCacheTest, CachedDecodeVariantRequiresMatchingGeometry) {
  using namespace onnxruntime::llm::kernels::weight_only;
  class Profiler : public WeightOnlyGroupwiseQuantGemmPluginProfiler {
   public:
    using WeightOnlyGroupwiseQuantGemmPluginProfiler::checkTactic;
  } profiler;
  profiler.setQuant(4, false, false);
  profiler.setGroupSize(32);
  profiler.setDecodeInterleave(4);
  profiler.setCudaKernelType(KernelType::FP16Int4Groupwise, 80);
  CutlassGemmConfig config;
  config.enableCudaKernel = true;
  for (int variant = 2; variant <= 7; ++variant) {
    config.cudaKernelVariant = variant;
    EXPECT_TRUE(profiler.checkTactic(1, 384, 1536, config));
    EXPECT_FALSE(profiler.checkTactic(8, 384, 1536, config));
    EXPECT_FALSE(profiler.checkTactic(1, 384, 1500, config));
  }
  profiler.setDecodeInterleave(1);
  EXPECT_FALSE(profiler.checkTactic(1, 384, 1536, config));
  profiler.setDecodeInterleave(4);
  profiler.setQuant(4, true, false);
  EXPECT_FALSE(profiler.checkTactic(1, 384, 1536, config));
}
#endif

TEST(GemmTacticCacheTest, BiasIsPartOfPersistentKey) {
  const std::string prefix = UniqueTempPrefix("bias");
  const std::string file = prefix + ".matmulnbits_fpa_intb.tsv";
  const gc::HardwareSignature sig = MakeSignature();
  gc::MatMulNBitsKey no_bias = MakeKey();
  gc::MatMulNBitsKey with_bias = MakeKey();
  with_bias.has_bias = true;

  {
    gc::MatMulNBitsTacticCache cache(file, sig);
    cache.Put(no_bias, 1, MakeSm80Config());
    cache.Put(with_bias, 1, MakeSm90Config());
    ASSERT_TRUE(cache.Flush().IsOK());
  }

  gc::MatMulNBitsTacticCache reloaded(file, sig);
  ASSERT_TRUE(reloaded.Load().IsOK());
  auto biasless = reloaded.Get(no_bias, 1);
  auto biasful = reloaded.Get(with_bias, 1);
  ASSERT_TRUE(biasless.has_value() && biasless->has_value());
  ASSERT_TRUE(biasful.has_value() && biasful->has_value());
  ExpectConfigEqual(MakeSm80Config(), **biasless);
  ExpectConfigEqual(MakeSm90Config(), **biasful);

  CleanUp(file);
}

TEST(GemmTacticCacheTest, FlushFailsWhenFileLockUnavailable) {
  const std::string prefix = UniqueTempPrefix("lockfail");
  const std::string file = prefix + ".matmulnbits_fpa_intb.tsv";
  const gc::HardwareSignature sig = MakeSignature();

  // A directory at the lock path makes lock acquisition fail on every platform.
  std::error_code ec;
  ASSERT_TRUE(std::filesystem::create_directory(file + ".lock", ec)) << ec.message();

  gc::MatMulNBitsTacticCache cache(file, sig);
  cache.Put(MakeKey(), 1, MakeSm80Config());
  EXPECT_FALSE(cache.Flush().IsOK());
  EXPECT_FALSE(std::filesystem::exists(file));

  CleanUp(file);
}

TEST(GemmTacticCacheTest, StaleReaderDoesNotOverwriteRetunedBucket) {
  const auto file = UniqueTempPrefix("stale") + ".matmulnbits_fpa_intb.tsv";
  const auto key = MakeKey();
  gc::MatMulNBitsTacticCache first(file, MakeSignature());
  first.Put(key, 1, MakeSm80Config());
  ASSERT_TRUE(first.Flush().IsOK());
  gc::MatMulNBitsTacticCache stale(file, MakeSignature());
  ASSERT_TRUE(stale.Load().IsOK());
  first.Put(key, 1, MakeSm90Config());
  ASSERT_TRUE(first.Flush().IsOK());
  stale.Put(key, 64, MakeSm80Config());
  ASSERT_TRUE(stale.Flush().IsOK());
  ASSERT_TRUE(stale.Get(key, 1).has_value() && stale.Get(key, 1)->has_value());
  ExpectConfigEqual(**stale.Get(key, 1), MakeSm90Config());
  ASSERT_TRUE(stale.ReloadIfChanged().IsOK());
  ExpectConfigEqual(**stale.Get(key, 1), MakeSm90Config());
  gc::MatMulNBitsTacticCache result(file, MakeSignature());
  ASSERT_TRUE(result.Load().IsOK());
  ASSERT_TRUE(result.Get(key, 1).has_value());
  ExpectConfigEqual(**result.Get(key, 1), MakeSm90Config());
  EXPECT_TRUE(result.Get(key, 64).has_value());
  CleanUp(file);
}

TEST(GemmTacticCacheTest, ConcurrentWritersPreserveAllBuckets) {
  const auto file = UniqueTempPrefix("concurrent") + ".matmulnbits_fpa_intb.tsv";
  constexpr int writers = 8;
  std::barrier start(writers);
  std::vector<std::thread> threads;
  for (int i = 1; i <= writers; ++i) {
    threads.emplace_back([&, i] {
      gc::MatMulNBitsTacticCache cache(file, MakeSignature());
      cache.Put(MakeKey(), i, MakeSm80Config());
      start.arrive_and_wait();
      EXPECT_TRUE(cache.Flush().IsOK());
    });
  }
  for (auto& thread : threads) thread.join();
  gc::MatMulNBitsTacticCache result(file, MakeSignature());
  ASSERT_TRUE(result.Load().IsOK());
  EXPECT_EQ(result.GetAll(MakeKey()).size(), writers);
  CleanUp(file);
}

TEST(GemmTacticCacheTest, ProfilingFailureIsRetriedAfterReload) {
  const auto file = UniqueTempPrefix("retry") + ".matmulnbits_fpa_intb.tsv";
  gc::MatMulNBitsTacticCache failed(file, MakeSignature());
  failed.Put(MakeKey(), 1, std::nullopt);
  ASSERT_TRUE(failed.Flush().IsOK());
  gc::MatMulNBitsTacticCache healthy(file, MakeSignature());
  ASSERT_TRUE(healthy.Load().IsOK());
  ASSERT_FALSE(healthy.Get(MakeKey(), 1).has_value());
  healthy.Put(MakeKey(), 1, MakeSm80Config());
  ASSERT_TRUE(healthy.Flush().IsOK());
  gc::MatMulNBitsTacticCache result(file, MakeSignature());
  ASSERT_TRUE(result.Load().IsOK());
  ASSERT_TRUE(result.Get(MakeKey(), 1).has_value());
  CleanUp(file);
}

TEST(GemmTacticCacheTest, PartialReadDoesNotAcceptRows) {
  const auto file = UniqueTempPrefix("partial") + ".matmulnbits_fpa_intb.tsv";
  gc::MatMulNBitsTacticCache writer(file, MakeSignature());
  writer.Put(MakeKey(), 1, MakeSm80Config());
  ASSERT_TRUE(writer.Flush().IsOK());
  std::ifstream input(file);
  std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  input.close();
  class FailingBuffer : public std::streambuf {
   public:
    explicit FailingBuffer(std::string& data) { setg(data.data(), data.data(), data.data() + data.size()); }
    int_type underflow() override { throw std::runtime_error("injected read error after a complete row"); }
  } buffer(contents);
  std::istream broken(&buffer);
  gc::MatMulNBitsTacticCache reader(file, MakeSignature());
  EXPECT_FALSE(reader.Load(broken).IsOK());
  EXPECT_TRUE(reader.GetAll(MakeKey()).empty());
  CleanUp(file);
}

TEST(GemmTacticCacheTest, LegacyNegativeRowsAreIgnored) {
  const auto file = UniqueTempPrefix("legacy_negative") + ".matmulnbits_fpa_intb.tsv";
  gc::MatMulNBitsTacticCache writer(file, MakeSignature());
  writer.Put(MakeKey(), 1, MakeSm80Config());
  ASSERT_TRUE(writer.Flush().IsOK());
  std::ifstream input(file);
  std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  input.close();
  auto columns_text = [](const std::optional<CutlassGemmConfig>& config) {
    std::vector<std::string> columns;
    gc::AppendConfigColumns(columns, config);
    std::string text;
    for (const auto& column : columns) text += "\t" + column;
    return text;
  };
  const auto successful = columns_text(MakeSm80Config());
  const auto position = contents.find(successful);
  ASSERT_NE(position, std::string::npos);
  contents.replace(position, successful.size(), columns_text(std::nullopt));
  std::istringstream legacy(contents);
  gc::MatMulNBitsTacticCache reader(file, MakeSignature());
  ASSERT_TRUE(reader.Load(legacy).IsOK());
  EXPECT_FALSE(reader.Get(MakeKey(), 1).has_value());
  CleanUp(file);
}

#ifdef _WIN32
TEST(GemmTacticCacheTest, UnreadableSnapshotIsNotReplaced) {
  const auto file = UniqueTempPrefix("unreadable") + ".matmulnbits_fpa_intb.tsv";
  gc::MatMulNBitsTacticCache cache(file, MakeSignature());
  cache.Put(MakeKey(), 1, MakeSm80Config());
  ASSERT_TRUE(cache.Flush().IsOK());
  // Deny reads while still permitting replacement. Flush must fail at the read, not the rename.
  HANDLE handle = CreateFileA(file.c_str(), GENERIC_WRITE, FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  ASSERT_NE(handle, INVALID_HANDLE_VALUE);
  cache.Put(MakeKey(), 64, MakeSm90Config());
  EXPECT_FALSE(cache.Load().IsOK());
  EXPECT_FALSE(cache.Flush().IsOK());
  CloseHandle(handle);
  gc::MatMulNBitsTacticCache reader(file, MakeSignature());
  ASSERT_TRUE(reader.Load().IsOK());
  EXPECT_TRUE(reader.Get(MakeKey(), 1).has_value());
  EXPECT_FALSE(reader.Get(MakeKey(), 64).has_value());
  EXPECT_TRUE(cache.Flush().IsOK());  // Failed writes retain their dirty rows.
  CleanUp(file);
}

TEST(GemmTacticCacheTest, FailedReplacementRemovesTemporaryFile) {
  const auto file = UniqueTempPrefix("replacefail") + ".matmulnbits_fpa_intb.tsv";
  gc::MatMulNBitsTacticCache cache(file, MakeSignature());
  cache.Put(MakeKey(), 1, MakeSm80Config());
  ASSERT_TRUE(cache.Flush().IsOK());
  HANDLE handle = CreateFileA(file.c_str(), GENERIC_READ, FILE_SHARE_READ,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  ASSERT_NE(handle, INVALID_HANDLE_VALUE);
  cache.Put(MakeKey(), 64, MakeSm90Config());
  EXPECT_FALSE(cache.Flush().IsOK());
  CloseHandle(handle);
  const auto path = std::filesystem::path(file);
  for (const auto& entry : std::filesystem::directory_iterator(path.parent_path())) {
    EXPECT_NE(entry.path().filename().string().find(path.filename().string() + ".tmp."), 0u);
  }
  gc::MatMulNBitsTacticCache reader(file, MakeSignature());
  ASSERT_TRUE(reader.Load().IsOK());
  EXPECT_FALSE(reader.Get(MakeKey(), 64).has_value());
  EXPECT_TRUE(cache.Flush().IsOK());
  CleanUp(file);
}
#endif

TEST(GemmTacticCacheTest, SharedExactAndRoundedHitsReachSeparatePrefixes) {
  using namespace onnxruntime::llm::kernels::weight_only;
  class Profiler : public GemmPluginProfiler<CutlassGemmConfig, std::shared_ptr<int>, GemmIdCore, GemmIdCoreHash> {
   public:
    std::shared_ptr<gc::MatMulNBitsTacticCache> cache;
    int stages = 0;

   protected:
    void runTactic(int, int, int, const CutlassGemmConfig&, char*, const cudaStream_t&) override {}
    size_t computeTmpSize(size_t, size_t, size_t) override { return 0; }
    std::vector<CutlassGemmConfig> getTactics(int, int, int) const override { return {}; }
    void stagePersistentCache(const GemmIdCore&, const MProfileMap& map, bool) override {
      ++stages;
      if (cache) {
        for (const auto& [m, config] : map) cache->Put(MakeKey(), m, config);
      }
    }
  };
  const auto file_a = UniqueTempPrefix("shared_a") + ".matmulnbits_fpa_intb.tsv";
  const auto file_b = UniqueTempPrefix("shared_b") + ".matmulnbits_fpa_intb.tsv";
  for (bool persist_a : {false, true}) {
    auto shared = std::make_shared<Profiler::MNKProfileMap>();
    GemmIdCore id(3072, 4096, onnxruntime::llm::nvinfer::DataType::kHALF);
    shared->createMProfileMap(id);
    Profiler a, b;
    a.setSelectionTactics(shared);
    b.setSelectionTactics(shared);
    if (persist_a) a.cache = std::make_shared<gc::MatMulNBitsTacticCache>(file_a, MakeSignature());
    b.cache = std::make_shared<gc::MatMulNBitsTacticCache>(file_b, MakeSignature());
    (*shared->getMProfileMap(id))[64] = MakeSm80Config();
    ASSERT_TRUE(a.getBestConfigOrProfile(64, id).has_value());
    ASSERT_TRUE(b.getBestConfigOrProfile(64, id).has_value());
    (*shared->getMProfileMap(id))[128] = MakeSm90Config();
    ASSERT_TRUE(a.getBestConfigOrProfile(128, id).has_value());
    ASSERT_TRUE(b.getBestConfig(65, id).has_value());  // Capture-time rounded hit.
    ASSERT_TRUE(b.getBestConfigOrProfile(65, id).has_value());
    EXPECT_EQ(b.stages, 2);  // Repeated inference performs no staging work.
    ASSERT_TRUE(b.cache->Flush().IsOK());
    gc::MatMulNBitsTacticCache result(file_b, MakeSignature());
    ASSERT_TRUE(result.Load().IsOK());
    EXPECT_EQ(result.GetAll(MakeKey()).size(), 2u);
    CleanUp(file_a);
    CleanUp(file_b);
  }
}

#if !defined(ORT_UNIT_TEST_HAS_CUDA_PLUGIN_EP)
TEST(GemmTacticCacheTest, CachedValidationRespectsSessionLaunchLimit) {
  using namespace onnxruntime::llm::kernels::weight_only;
  class Profiler : public WeightOnlyGroupwiseQuantGemmPluginProfiler {
   public:
    std::vector<int> validated;

    void load(const GemmIdCore& id, MProfileMap& map) {
      loadPersistentCache(id, map, true);
    }

   protected:
    std::vector<Config> getTactics(int, int, int) const override { return {MakeSm80Config()}; }
    bool validatePersistentTactic(int m, int, int, const Config&) override {
      validated.push_back(m);
      return true;
    }
  };
  const auto file = UniqueTempPrefix("launch_limit") + ".matmulnbits_fpa_intb.tsv";
  auto cache = std::make_shared<gc::MatMulNBitsTacticCache>(file, MakeSignature());
  const auto key = MakeKey();
  cache->Put(key, 64, MakeSm80Config());
  cache->Put(key, 8192, MakeSm80Config());
  ASSERT_TRUE(cache->Flush().IsOK());

  Profiler profiler;
  profiler.setQuant(4, false, true);
  profiler.setGroupSize(64);
  profiler.setCudaKernelType(KernelType::FP16Int4Groupwise, 80);
  profiler.setMaxProfileM(64);
  profiler.setPersistentCache(cache);
  Profiler::MProfileMap map;
  profiler.load(GemmIdCore(key.n_16b, key.k, onnxruntime::llm::nvinfer::DataType::kHALF), map);
  EXPECT_EQ(profiler.validated, std::vector<int>({64}));
  EXPECT_EQ(map.size(), 1u);
  EXPECT_EQ(profiler.getMaxProfileM(), 64);
  EXPECT_TRUE(cache->Get(key, 8192).has_value());
  CleanUp(file);
}
#endif

TEST(GemmTacticCacheCudaTest, TemporaryRunnerFailureDoesNotPoisonNextProfiler) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "CUDA device required for profiler events";
  }
  using namespace onnxruntime::llm::kernels::weight_only;
  class Profiler : public GemmPluginProfiler<CutlassGemmConfig, std::shared_ptr<int>, GemmIdCore, GemmIdCoreHash> {
   public:
    std::shared_ptr<gc::MatMulNBitsTacticCache> cache;
    bool fail = false;
    int launches = 0;

   protected:
    void runTactic(int, int, int, const CutlassGemmConfig&, char*, const cudaStream_t&) override {
      ++launches;
      if (fail) throw std::runtime_error("temporary runner failure");
    }
    size_t computeTmpSize(size_t, size_t, size_t) override { return 1; }
    std::vector<CutlassGemmConfig> getTactics(int, int, int) const override { return {MakeSm80Config()}; }
    void loadPersistentCache(const GemmIdCore&, MProfileMap& map, bool) override {
      for (const auto& entry : cache->GetAll(MakeKey())) map.insert(entry);
    }
    void stagePersistentCache(const GemmIdCore&, const MProfileMap& map, bool) override {
      for (const auto& [m, config] : map) cache->Put(MakeKey(), m, config);
    }
  };
  const auto file = UniqueTempPrefix("runner_failure") + ".matmulnbits_fpa_intb.tsv";
  const auto dtype = onnxruntime::llm::nvinfer::DataType::kHALF;
  const GemmIdCore id(3072, 4096, dtype);
  for (bool fail : {true, false}) {
    Profiler profiler;
    profiler.fail = fail;
    profiler.cache = std::make_shared<gc::MatMulNBitsTacticCache>(file, MakeSignature());
    ASSERT_TRUE(profiler.cache->Load().IsOK());
    profiler.setAllocator(std::make_shared<CPUAllocator>());  // Fake runner never dereferences workspace.
    profiler.profileTactics(std::make_shared<int>(0), dtype, GemmDims(1, 1, id.n, id.k), id);
    EXPECT_GT(profiler.launches, 0);
    EXPECT_EQ(profiler.getBestConfig(1, id).has_value(), !fail);
    ASSERT_TRUE(profiler.cache->Flush().IsOK());
  }
  gc::MatMulNBitsTacticCache result(file, MakeSignature());
  ASSERT_TRUE(result.Load().IsOK());
  EXPECT_TRUE(result.Get(MakeKey(), 1).has_value());
  CleanUp(file);
}

TEST(GemmTacticCacheTest, ParseCacheAccessAndFlag) {
  auto both = gc::ParseCacheAccess("");
  ASSERT_TRUE(both.has_value());
  EXPECT_TRUE(both->load && both->save);
  auto load_save = gc::ParseCacheAccess("LOAD_SAVE");
  ASSERT_TRUE(load_save.has_value());
  EXPECT_TRUE(load_save->load && load_save->save);
  auto load = gc::ParseCacheAccess("load");
  ASSERT_TRUE(load.has_value());
  EXPECT_TRUE(load->load && !load->save);
  auto save = gc::ParseCacheAccess("save");
  ASSERT_TRUE(save.has_value());
  EXPECT_TRUE(!save->load && save->save);
  EXPECT_FALSE(gc::ParseCacheAccess("readonly").has_value());

  EXPECT_EQ(gc::ParseCacheFlag(""), std::optional<bool>(false));
  EXPECT_EQ(gc::ParseCacheFlag("0"), std::optional<bool>(false));
  EXPECT_EQ(gc::ParseCacheFlag("On"), std::optional<bool>(true));
  EXPECT_EQ(gc::ParseCacheFlag("1"), std::optional<bool>(true));
  EXPECT_FALSE(gc::ParseCacheFlag("2").has_value());
}

TEST(GemmTacticCacheTest, ResolveFilePathSidecar) {
  const auto sig = MakeSignature("NVIDIA H200", 90);
  const std::string suffix = ".matmulnbits_fpa_intb.tsv";
  const std::filesystem::path abs_model_path =
      std::filesystem::temp_directory_path() / "models" / "m.onnx";
  ASSERT_TRUE(abs_model_path.is_absolute());
  const auto abs_model_u8 = abs_model_path.u8string();
  const std::string abs_model(abs_model_u8.begin(), abs_model_u8.end());
  EXPECT_EQ(gc::MatMulNBitsTacticCache::ResolveFilePath("", "", sig, abs_model), abs_model + suffix);
  const auto rel_resolved = gc::MatMulNBitsTacticCache::ResolveFilePath("", "", sig, "models/m.onnx");
  EXPECT_TRUE(std::filesystem::path(rel_resolved).is_absolute());
  // Explicit session locations win over the sidecar.
  EXPECT_EQ(gc::MatMulNBitsTacticCache::ResolveFilePath("", "/tmp/p", sig, abs_model), "/tmp/p" + suffix);
  EXPECT_EQ(gc::MatMulNBitsTacticCache::ResolveFilePath("/tmp/dir", "", sig, abs_model),
            "/tmp/dir/NVIDIA_H200_sm90" + suffix);
}

TEST(GemmTacticCacheTest, ReloadIfChangedPicksUpOtherWriters) {
  const std::string prefix = UniqueTempPrefix("reload");
  const std::string file = prefix + ".matmulnbits_fpa_intb.tsv";
  const gc::HardwareSignature sig = MakeSignature();
  const gc::MatMulNBitsKey key = MakeKey();

  gc::MatMulNBitsTacticCache reader(file, sig);
  ASSERT_TRUE(reader.Load().IsOK());  // file does not exist yet

  {
    gc::MatMulNBitsTacticCache writer(file, sig);
    writer.Put(key, 1, MakeSm80Config());
    ASSERT_TRUE(writer.Flush().IsOK());
  }
  ASSERT_TRUE(reader.ReloadIfChanged().IsOK());
  ASSERT_TRUE(reader.Get(key, 1).has_value() && reader.Get(key, 1)->has_value());
  ExpectConfigEqual(**reader.Get(key, 1), MakeSm80Config());

  {
    gc::MatMulNBitsTacticCache writer(file, sig);
    writer.Put(key, 64, MakeSm90Config());
    ASSERT_TRUE(writer.Flush().IsOK());
  }
  ASSERT_TRUE(reader.ReloadIfChanged().IsOK());
  EXPECT_TRUE(reader.Get(key, 64).has_value());

  // When another writer replaces an existing clean bucket on disk, ReloadIfChanged() must refresh
  // the clean entry while preserving any locally dirty bucket in memory.
  reader.Put(key, 64, MakeSm80Config());
  {
    gc::MatMulNBitsTacticCache writer(file, sig);
    writer.Put(key, 1, MakeSm90Config());
    ASSERT_TRUE(writer.Flush().IsOK());
  }
  ASSERT_TRUE(reader.ReloadIfChanged().IsOK());
  ASSERT_TRUE(reader.Get(key, 1).has_value() && reader.Get(key, 1)->has_value());
  ExpectConfigEqual(**reader.Get(key, 1), MakeSm90Config());
  ASSERT_TRUE(reader.Get(key, 64).has_value() && reader.Get(key, 64)->has_value());
  ExpectConfigEqual(**reader.Get(key, 64), MakeSm80Config());

  CleanUp(file);
}

TEST(GemmTacticCacheTest, FlushAdoptsRowsFromOtherWriters) {
  const std::string prefix = UniqueTempPrefix("adopt");
  const std::string file = prefix + ".matmulnbits_fpa_intb.tsv";
  const gc::HardwareSignature sig = MakeSignature();
  const gc::MatMulNBitsKey key = MakeKey();

  gc::MatMulNBitsTacticCache self(file, sig);
  ASSERT_TRUE(self.Load().IsOK());
  {
    gc::MatMulNBitsTacticCache other(file, sig);
    other.Put(key, 1, MakeSm80Config());
    ASSERT_TRUE(other.Flush().IsOK());
  }
  self.Put(key, 64, MakeSm90Config());
  ASSERT_TRUE(self.Flush().IsOK());

  // The other writer's row is now known in memory, and no reload is needed to see it.
  EXPECT_TRUE(self.Get(key, 1).has_value());
  ASSERT_TRUE(self.ReloadIfChanged().IsOK());
  EXPECT_TRUE(self.Get(key, 64).has_value());

  CleanUp(file);
}

#if !defined(ORT_UNIT_TEST_HAS_CUDA_PLUGIN_EP)
TEST(GemmTacticCacheTest, SessionProfileMapsDeduplicateOnlyWithinOneLiveSession) {
  using onnxruntime::llm::kernels::weight_only::GemmPluginProfilerManager;
  GemmPluginProfilerManager<CacheTestProfiler> manager;
  const int first_session = 1;
  const int second_session = 2;
  auto first_map = manager.getSessionProfileMap(&first_session);
  EXPECT_EQ(first_map, manager.getSessionProfileMap(&first_session));
  EXPECT_NE(first_map, manager.getSessionProfileMap(&second_session));
  using onnxruntime::llm::kernels::weight_only::GemmIdCore;
  const GemmIdCore key(1024, 4096, onnxruntime::llm::nvinfer::DataType::kHALF);
  first_map->createMProfileMap(key);
  first_map->getMProfileMap(key)->emplace(1, MakeSm80Config());
  auto second_map = manager.getSessionProfileMap(&second_session);
  EXPECT_FALSE(second_map->existsMProfileMap(key));
  first_map.reset();
  EXPECT_FALSE(manager.getSessionProfileMap(&first_session)->existsMProfileMap(key));
}

TEST(GemmTacticCacheTest, RetuneProfilesAgainAcrossConcurrentAndSequentialSessions) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "CUDA events are required for the profiling-loop smoke test.";
  }
  using onnxruntime::llm::kernels::weight_only::GemmDims;
  using onnxruntime::llm::kernels::weight_only::GemmIdCore;
  using onnxruntime::llm::kernels::weight_only::GemmPluginProfilerManager;
  GemmPluginProfilerManager<CacheTestProfiler> manager;
  const int first_session = 1;
  const int retune_session = 2;
  const auto dtype = onnxruntime::llm::nvinfer::DataType::kHALF;
  const GemmIdCore key(1024, 4096, dtype);
  const GemmDims dims(1, 1, 1024, 4096);
  const auto allocator = std::make_shared<CPUAllocator>();
  const auto access = gc::ParseCacheAccess("save");
  ASSERT_TRUE(access.has_value());
  auto first = manager.createGemmPluginProfiler(false);
  first->setPersistentCache(nullptr, *access, manager.getSessionProfileMap(&first_session));
  first->setAllocator(allocator);
  first->profileTactics(nullptr, dtype, dims, key);
  EXPECT_GT(first->launches, 0u);

  auto same_session = manager.createGemmPluginProfiler(false);
  same_session->setPersistentCache(nullptr, *access, manager.getSessionProfileMap(&first_session));
  same_session->setAllocator(allocator);
  same_session->profileTactics(nullptr, dtype, dims, key);
  EXPECT_EQ(same_session->launches, 0u);

  auto retune = manager.createGemmPluginProfiler(false);
  retune->setPersistentCache(nullptr, *access, manager.getSessionProfileMap(&retune_session));
  retune->setAllocator(allocator);
  retune->profileTactics(nullptr, dtype, dims, key);
  EXPECT_GT(retune->launches, 0u);
  EXPECT_TRUE(first->getBestConfig(1, key).has_value());

  first.reset();
  same_session.reset();
  auto sequential = manager.createGemmPluginProfiler(false);
  sequential->setPersistentCache(nullptr, *access, manager.getSessionProfileMap(&first_session));
  sequential->setAllocator(allocator);
  sequential->profileTactics(nullptr, dtype, dims, key);
  EXPECT_GT(sequential->launches, 0u);
  EXPECT_TRUE(retune->getBestConfig(1, key).has_value());
}

TEST(GemmTacticCacheTest, NormalRetuneNormalKeepsRetunedTacticWithoutChangingLiveSession) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "CUDA events are required for the profiling-loop test.";
  }
  using namespace onnxruntime::llm::kernels::weight_only;
  class ConfigurableProfiler : public CacheTestProfiler {
   public:
    int preferred_sm = 80;

   protected:
    std::vector<CutlassGemmConfig> getTactics(int, int, int) const override {
      return {MakeSm80Config(), MakeSm90Config()};
    }
    float getSelectionTime(int, int, int, const CutlassGemmConfig& tactic, float) const override {
      return tactic.sm_version == preferred_sm ? 0.1f : 10.0f;
    }
    bool validatePersistentTactic(int, int, int, const CutlassGemmConfig&) override { return true; }
  };

  const std::string file = UniqueTempPrefix("normal_retune_normal") + ".matmulnbits_fpa_intb.tsv";
  const auto sig = MakeSignature();
  auto cache = std::make_shared<gc::MatMulNBitsTacticCache>(file, sig);
  ASSERT_TRUE(cache->Load().IsOK());

  GemmPluginProfilerManager<ConfigurableProfiler> manager;
  const int session_1 = 1;
  const int session_2_retune = 2;
  const int session_3 = 3;
  const auto dtype = onnxruntime::llm::nvinfer::DataType::kHALF;
  const GemmIdCore id(3072, 4096, dtype);
  const GemmDims dims(1, 1, id.n, id.k);
  const auto allocator = std::make_shared<CPUAllocator>();

  const auto load_save_access = gc::ParseCacheAccess("load_save");
  const auto save_access = gc::ParseCacheAccess("save");
  ASSERT_TRUE(load_save_access.has_value() && save_access.has_value());

  auto configure_profiler = [&](ConfigurableProfiler& p, int preferred_sm,
                                const gc::CacheAccess& access, const void* session_key) {
    p.preferred_sm = preferred_sm;
    p.setQuant(4, false, true);
    p.setGroupSize(64);
    p.setCudaKernelType(KernelType::FP16Int4Groupwise, 80);
    p.setProfileMOverride({1});
    p.setPersistentCache(cache, access, manager.getSessionProfileMap(session_key));
    p.setAllocator(allocator);
  };

  // 1. First normal session selects tactic A (MakeSm80Config) and deduplicates within the session.
  auto first_normal = manager.createGemmPluginProfiler(false);
  configure_profiler(*first_normal, 80, *load_save_access, &session_1);
  first_normal->profileTactics(nullptr, dtype, dims, id, true);
  EXPECT_GT(first_normal->launches, 0u);
  ASSERT_TRUE(first_normal->getBestConfig(1, id).has_value());
  ExpectConfigEqual(*first_normal->getBestConfig(1, id), MakeSm80Config());

  auto first_normal_dup = manager.createGemmPluginProfiler(false);
  configure_profiler(*first_normal_dup, 80, *load_save_access, &session_1);
  first_normal_dup->profileTactics(nullptr, dtype, dims, id, true);
  EXPECT_EQ(first_normal_dup->launches, 0u);
  ASSERT_TRUE(cache->Flush().IsOK());

  // 2. A save-mode session retunes the same shape to tactic B (MakeSm90Config) and saves B.
  auto retune = manager.createGemmPluginProfiler(false);
  configure_profiler(*retune, 90, *save_access, &session_2_retune);
  retune->profileTactics(nullptr, dtype, dims, id, true);
  EXPECT_GT(retune->launches, 0u);
  ASSERT_TRUE(retune->getBestConfig(1, id).has_value());
  ExpectConfigEqual(*retune->getBestConfig(1, id), MakeSm90Config());
  ASSERT_TRUE(cache->Flush().IsOK());

  // The still-running first normal session must keep its original choice (A).
  ASSERT_TRUE(first_normal->getBestConfig(1, id).has_value());
  ExpectConfigEqual(*first_normal->getBestConfig(1, id), MakeSm80Config());

  // Lazily growing the first session's map with a new M bucket must publish only the newly
  // selected bucket (64 -> A), preserving within-session sharing while keeping the retuned
  // tactic (1 -> B) persisted.
  const size_t launches_before_lazy = first_normal->launches;
  const auto lazy_config = first_normal->getBestConfigOrProfile(64, id);
  ASSERT_TRUE(lazy_config.has_value());
  ExpectConfigEqual(*lazy_config, MakeSm80Config());
  EXPECT_GT(first_normal->launches, launches_before_lazy);

  const auto shared_lazy_config = first_normal_dup->getBestConfigOrProfile(64, id);
  ASSERT_TRUE(shared_lazy_config.has_value());
  ExpectConfigEqual(*shared_lazy_config, MakeSm80Config());
  EXPECT_EQ(first_normal_dup->launches, 0u);
  ASSERT_TRUE(cache->Flush().IsOK());
  ASSERT_TRUE(cache->Get(MakeKey(), 1).has_value() && cache->Get(MakeKey(), 1)->has_value());
  ExpectConfigEqual(**cache->Get(MakeKey(), 1), MakeSm90Config());
  ASSERT_TRUE(cache->Get(MakeKey(), 64).has_value() && cache->Get(MakeKey(), 64)->has_value());
  ExpectConfigEqual(**cache->Get(MakeKey(), 64), MakeSm80Config());

  // 3. The next normal session must load tactic B from the cache without re-profiling or overwriting B with A.
  auto second_normal = manager.createGemmPluginProfiler(false);
  configure_profiler(*second_normal, 80, *load_save_access, &session_3);
  second_normal->profileTactics(nullptr, dtype, dims, id, true);
  EXPECT_EQ(second_normal->launches, 0u);
  ASSERT_TRUE(second_normal->getBestConfig(1, id).has_value());
  ExpectConfigEqual(*second_normal->getBestConfig(1, id), MakeSm90Config());
  ASSERT_TRUE(cache->Flush().IsOK());

  gc::MatMulNBitsTacticCache verify(file, sig);
  ASSERT_TRUE(verify.Load().IsOK());
  ASSERT_TRUE(verify.Get(MakeKey(), 1).has_value() && verify.Get(MakeKey(), 1)->has_value());
  ExpectConfigEqual(**verify.Get(MakeKey(), 1), MakeSm90Config());
  ASSERT_TRUE(verify.Get(MakeKey(), 64).has_value() && verify.Get(MakeKey(), 64)->has_value());
  ExpectConfigEqual(**verify.Get(MakeKey(), 64), MakeSm80Config());

  CleanUp(file);
}

TEST(GemmTacticCacheTest, LargeMReuseSkipsLazyProfilingAboveThreshold) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "CUDA events are required for the profiling-loop test.";
  }
  using namespace onnxruntime::llm::kernels::weight_only;
  const auto dtype = onnxruntime::llm::nvinfer::DataType::kHALF;
  const GemmIdCore id(3072, 4096, dtype);
  // The initial profile range must reach M=64, otherwise GetInitialProfileMBuckets clamps the {64} override down.
  const GemmDims dims(1, 64, id.n, id.k);
  const auto allocator = std::make_shared<CPUAllocator>();

  // Returns the number of launches spent resolving M=4096 after the initial {1, 64} profile.
  auto launches_for_large_m = [&](int reuse_min_m) {
    GemmPluginProfilerManager<CacheTestProfiler> manager;
    auto profiler = manager.createGemmPluginProfiler(false);
    profiler->setQuant(4, false, true);
    profiler->setGroupSize(64);
    profiler->setCudaKernelType(KernelType::FP16Int4Groupwise, 80);
    profiler->setProfileMOverride({64});
    profiler->setAllocator(allocator);
    profiler->setLargeMReuseMinM(reuse_min_m);
    profiler->profileTactics(nullptr, dtype, dims, id, true);
    EXPECT_TRUE(profiler->getBestConfig(64, id).has_value());
    const size_t launches_before = profiler->launches;
    EXPECT_TRUE(profiler->getBestConfigOrProfile(4096, id).has_value());
    const size_t launches = profiler->launches - launches_before;
    // CUDA graph capture uses getBestConfig after a warmup resolved M=4096, so the warmup's tactic must be found.
    const auto warmup_config = profiler->getBestConfigOrProfile(4096, id);
    const auto capture_config = profiler->getBestConfig(4096, id);
    EXPECT_TRUE(capture_config.has_value());
    if (warmup_config.has_value() && capture_config.has_value()) {
      ExpectConfigEqual(*capture_config, *warmup_config);
    }
    return launches;
  };

  EXPECT_GT(launches_for_large_m(0), 0u);    // Default: lazy profiling of the new bucket.
  EXPECT_EQ(launches_for_large_m(64), 0u);   // Largest profiled bucket (64) meets the threshold.
  EXPECT_GT(launches_for_large_m(128), 0u);  // Largest profiled bucket is below the threshold.
}

TEST(GemmTacticCacheTest, ShutdownFlushAvoidsLockedMutexesAndSavesBeforeStop) {
  const std::string file = UniqueTempPrefix("shutdown_flush") + ".matmulnbits_fpa_intb.tsv";
  const auto sig = MakeSignature();
  const auto key = MakeKey();

  auto cache = onnxruntime::contrib::cuda::GetGlobalMatMulNBitsTacticCacheForTesting(file, sig, /*load*/ false);
  ASSERT_NE(cache, nullptr);
  cache->Put(key, 1, MakeSm80Config());

  // Simulate a worker thread stopped while holding the cache mutex: shutdown flush must not block.
  {
    std::barrier locked(2);
    std::barrier release(2);
    std::thread stopped_worker([&]() {
      auto lock = cache->LockMutexForTesting();
      locked.arrive_and_wait();
      release.arrive_and_wait();
    });
    locked.arrive_and_wait();
    EXPECT_FALSE(cache->TryFlush().IsOK());
    onnxruntime::contrib::cuda::FlushMatMulNBitsTacticCachesForShutdown();
    EXPECT_FALSE(std::filesystem::exists(file));
    release.arrive_and_wait();
    stopped_worker.join();
  }

  // Simulate a worker thread stopped while holding the global registry mutex: shutdown flush must not block.
  {
    std::barrier locked(2);
    std::barrier release(2);
    std::thread stopped_worker([&]() {
      auto lock = onnxruntime::contrib::cuda::LockMatMulNBitsTacticCacheRegistryForTesting();
      locked.arrive_and_wait();
      release.arrive_and_wait();
    });
    locked.arrive_and_wait();
    onnxruntime::contrib::cuda::FlushMatMulNBitsTacticCachesForShutdown();
    EXPECT_FALSE(std::filesystem::exists(file));
    release.arrive_and_wait();
    stopped_worker.join();
  }

  // Saving before worker threads are stopped persists the staged tactics.
  onnxruntime::contrib::cuda::FlushMatMulNBitsTacticCaches();
  gc::MatMulNBitsTacticCache verify(file, sig);
  ASSERT_TRUE(verify.Load().IsOK());
  ASSERT_TRUE(verify.Get(key, 1).has_value() && verify.Get(key, 1)->has_value());
  ExpectConfigEqual(**verify.Get(key, 1), MakeSm80Config());

  CleanUp(file);
}

TEST(GemmTacticCacheTest, RelativeModelPathSavedNextToModelAfterDirectoryChange) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "CUDA device required for CUDAExecutionProvider construction.";
  }

  const auto base_dir = std::filesystem::temp_directory_path() / "ort_gemm_tactic_cache_rel_model_test";
  const auto models_dir = base_dir / "models";
  const auto other_dir = base_dir / "other_cwd";
  std::error_code ec;
  std::filesystem::remove_all(base_dir, ec);
  ASSERT_TRUE(std::filesystem::create_directories(models_dir, ec)) << ec.message();
  ASSERT_TRUE(std::filesystem::create_directories(other_dir, ec)) << ec.message();

  const auto original_cwd = std::filesystem::current_path(ec);
  ASSERT_FALSE(ec) << ec.message();
  struct CwdGuard {
    std::filesystem::path saved;
    std::filesystem::path cleanup_dir;
    ~CwdGuard() {
      std::error_code ignore;
      std::filesystem::current_path(saved, ignore);
      std::filesystem::remove_all(cleanup_dir, ignore);
    }
  } cwd_guard{original_cwd, base_dir};

  std::filesystem::current_path(base_dir, ec);
  ASSERT_FALSE(ec) << ec.message();

  const auto sig = MakeSignature();
  const auto key = MakeKey();
  {
    CUDAExecutionProvider ep(CUDAExecutionProviderInfo{});
    // Record a relative model path ("models/model.onnx") as GetCapability does at session creation.
    ep.SetSessionModelPath(std::filesystem::path("models") / "model.onnx");
    EXPECT_TRUE(ep.GetSessionModelPath().is_absolute());

    const auto model_u8 = ep.GetSessionModelPath().u8string();
    const std::string sidecar_prefix(model_u8.begin(), model_u8.end());
    const std::string cache_file = gc::MatMulNBitsTacticCache::ResolveFilePath("", "", sig, sidecar_prefix);
    auto cache = onnxruntime::contrib::cuda::GetGlobalMatMulNBitsTacticCacheForTesting(cache_file, sig, /*load*/ false);
    ASSERT_NE(cache, nullptr);
    cache->Put(key, 1, MakeSm80Config());

    // Change working directory before closing the session (~CUDAExecutionProvider flushes the cache).
    std::filesystem::current_path(other_dir, ec);
    ASSERT_FALSE(ec) << ec.message();
  }

  const auto expected_cache = models_dir / "model.onnx.matmulnbits_fpa_intb.tsv";
  const auto wrong_cache = other_dir / "models" / "model.onnx.matmulnbits_fpa_intb.tsv";
  EXPECT_TRUE(std::filesystem::exists(expected_cache));
  EXPECT_FALSE(std::filesystem::exists(wrong_cache));
}
#endif  // !defined(ORT_UNIT_TEST_HAS_CUDA_PLUGIN_EP)

}  // namespace test
}  // namespace onnxruntime

#endif  // USE_FPA_INTB_GEMM
