// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <string>
#include <tuple>

#include "core/framework/kv_cache_format.h"
#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

using namespace kv_cache;

TEST(KvCacheFormatTest, PresetsRoundTripAndExactLayoutD256) {
  struct Expected {
    const char* name;
    int32_t k_dtype;
    int64_t k_extent;
    int32_t k_side_dtype;
    int64_t k_side_extent;
    int32_t v_dtype;
    int64_t v_extent;
    int32_t v_side_dtype;
    int64_t v_side_extent;
    size_t total_bytes;
  };
  const Expected cases[] = {
      {"k=bf16|v=fp16", kDataTypeBFloat16, 256, kDataTypeUndefined, 0,
       kDataTypeFloat16, 256, kDataTypeUndefined, 0, 1024},
      {"int8_g64", kDataTypeInt8, 256, kDataTypeFloat16, 4,
       kDataTypeInt8, 256, kDataTypeFloat16, 4, 528},
      {"fp8_token_head", kDataTypeFloat8E4M3FN, 256, kDataTypeFloat16, 1,
       kDataTypeFloat8E4M3FN, 256, kDataTypeFloat16, 1, 516},
      {"nvfp4_g16", kDataTypeUint8, 128, kDataTypeUint8, 16,
       kDataTypeUint8, 128, kDataTypeUint8, 16, 288},
      {"k8v4", kDataTypeFloat8E4M3FN, 256, kDataTypeFloat16, 1,
       kDataTypeUint8, 128, kDataTypeUint8, 16, 402},
      {"fp8_tensor", kDataTypeFloat8E4M3FN, 256, kDataTypeUndefined, 0,
       kDataTypeFloat8E4M3FN, 256, kDataTypeUndefined, 0, 512},
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    KvCacheFormatPair pair;
    std::string err;
    ASSERT_TRUE(ParseKvFormatPair(c.name, pair, err)) << err;
    const std::string serialized = KvFormatPairToString(pair);
    KvCacheFormatPair parsed;
    ASSERT_TRUE(ParseKvFormatPair(serialized, parsed, err)) << err << " spec=" << serialized;
    EXPECT_EQ(parsed, pair);

    const auto kl = parsed.k.Layout(256, kDataTypeBFloat16);
    const auto vl = parsed.v.Layout(256, kDataTypeBFloat16);
    EXPECT_EQ(kl.data_type, c.k_dtype);
    EXPECT_EQ(kl.data_extent, c.k_extent);
    EXPECT_EQ(kl.side_type, c.k_side_dtype);
    EXPECT_EQ(kl.side_extent, c.k_side_extent);
    EXPECT_EQ(vl.data_type, c.v_dtype);
    EXPECT_EQ(vl.data_extent, c.v_extent);
    EXPECT_EQ(vl.side_type, c.v_side_dtype);
    EXPECT_EQ(vl.side_extent, c.v_side_extent);
    EXPECT_EQ(kl.PhysicalBytes() + vl.PhysicalBytes(), c.total_bytes);
  }
}

TEST(KvCacheFormatTest, ExplicitBitsMustMatchElementWidth) {
  for (const char* spec : {"linear;elem=int8;bits=4;scale=token_head",
                           "linear;bits=8;elem=int4;scale=token_head",
                           "native;elem=bf16;bits=4"}) {
    KvFormat format;
    std::string err;
    EXPECT_FALSE(ParseKvFormat(spec, format, err)) << spec;
    EXPECT_NE(err.find("bits must match"), std::string::npos) << err;
  }
  KvFormat format;
  std::string err;
  EXPECT_TRUE(ParseKvFormat("linear;bits=8;elem=int8;scale=token_head", format, err)) << err;
}

TEST(KvCacheFormatTest, ShorthandWordsMeanTheSameEverywhere) {
  // "int8" is never the int8_g64 preset: the preset table, the side parser, and the pair parser agree.
  KvCacheFormatPair as_pair;
  std::string err;
  ASSERT_TRUE(ParseKvFormatPair("int8", as_pair, err)) << err;
  KvFormat as_side;
  ASSERT_TRUE(ParseKvFormat("int8", as_side, err)) << err;
  EXPECT_EQ(as_pair.k, as_side);
  EXPECT_EQ(as_pair.v, as_side);
  EXPECT_EQ(as_side.scale.granularity, KvQuantGranularity::kPerTokenHead);
  KvCacheFormatPair unused;
  EXPECT_FALSE(ResolveKvPreset("int8", unused));
  EXPECT_FALSE(ResolveKvPreset("fp8", unused));
  EXPECT_FALSE(ResolveKvPreset("nvfp4", unused));

  // A canonical spec that omits st= selects the scale dtype of the implemented codec.
  KvFormat f;
  ASSERT_TRUE(ParseKvFormat("linear;elem=fp8;scale=token_head", f, err)) << err;
  EXPECT_EQ(ClassifyKvSideCodec(f, kDataTypeBFloat16).kind, KvSideCodecKind::kFp8PerTokenHeadFp16);
  ASSERT_TRUE(ParseKvFormat("linear;elem=int8;scale=g64", f, err)) << err;
  EXPECT_EQ(ClassifyKvSideCodec(f, kDataTypeBFloat16).kind, KvSideCodecKind::kInt8G64Fp16);

  // The same spec selects the same codec as one side of a pair.
  for (const auto& [spec, kind] :
       {std::tuple{"k=linear;elem=fp8;scale=token_head|v=fp8", KvSideCodecKind::kFp8PerTokenHeadFp16},
        std::tuple{"k=linear;elem=int8;scale=g64|v=int8", KvSideCodecKind::kInt8G64Fp16},
        std::tuple{"k=linear;elem=int8;scale=token_head|v=int8", KvSideCodecKind::kInt8PerTokenHeadFp32}}) {
    SCOPED_TRACE(spec);
    KvCacheFormatPair pair;
    ASSERT_TRUE(ParseKvFormatPair(spec, pair, err)) << err;
    EXPECT_EQ(ClassifyKvSideCodec(pair.k, kDataTypeBFloat16).kind, kind);
  }
}

TEST(KvCacheFormatTest, GlobalScaleFlagAcceptsOnlyExplicitOff) {
  std::string err;
  for (const char* value : {"0", "false", "FALSE"}) {
    SCOPED_TRACE(value);
    KvFormat f;
    ASSERT_TRUE(ParseKvFormat(std::string("linear;elem=nvfp4;scale=g16;st=fp8e4m3;gs=") + value, f, err)) << err;
    EXPECT_FALSE(f.scale.global_scale);
  }
  // No codec implements two-level scales, so enabling one is rejected rather than parsed into a canonical spec.
  for (const char* value : {"1", "true", "TRUE", "2", "treu", "", "yes"}) {
    SCOPED_TRACE(value);
    KvFormat f;
    EXPECT_FALSE(ParseKvFormat(std::string("linear;elem=nvfp4;scale=g16;st=fp8e4m3;gs=") + value, f, err));
  }
}

TEST(KvCacheFormatTest, CacheDtypeAttributeMustMatchFormat) {
  std::string err;
  int32_t storage = -1;
  ASSERT_TRUE(ResolveKvCacheStorageType("", "", storage, err)) << err;
  EXPECT_EQ(storage, kDataTypeUndefined);
  for (const auto& [dtype, format, expected] :
       {std::tuple{"int8", "", kDataTypeInt8}, std::tuple{"BFloat16", "", kDataTypeBFloat16},
        std::tuple{"int4", "", kDataTypeUint8}, std::tuple{"", "int8", kDataTypeInt8},
        std::tuple{"float8e4m3fn", "linear;elem=fp8e4m3;scale=tensor;st=f32", kDataTypeFloat8E4M3FN},
        std::tuple{"float16", "native;elem=fp16", kDataTypeFloat16}}) {
    SCOPED_TRACE(std::string(dtype) + " / " + format);
    ASSERT_TRUE(ResolveKvCacheStorageType(dtype, format, storage, err)) << err;
    EXPECT_EQ(storage, expected);
  }
  for (const auto& [dtype, format] :
       {std::pair{"int8", "native;elem=fp16"}, std::pair{"float16", "int8"}, std::pair{"uint8", ""},
        std::pair{"int4", "linear;elem=nvfp4;scale=g16"}, std::pair{"", "linear;elem=bogus"}}) {
    SCOPED_TRACE(std::string(dtype) + " / " + format);
    EXPECT_FALSE(ResolveKvCacheStorageType(dtype, format, storage, err));
  }
}

TEST(KvCacheFormatTest, Fp4Group16DefaultsToFp8Scales) {
  std::string err;
  KvFormat f;
  ASSERT_TRUE(ParseKvFormat("linear;elem=nvfp4;scale=g16", f, err)) << err;
  EXPECT_EQ(f.scale.type, kDataTypeFloat8E4M3FN);
  EXPECT_EQ(ClassifyKvSideCodec(f, kDataTypeBFloat16).kind, KvSideCodecKind::kNvfp4G16Fp8);
}

TEST(KvCacheFormatTest, PresetAliases) {
  const char* aliases[][2] = {{"fp8k_nvfp4v", "k8v4"}};
  for (const auto& names : aliases) {
    SCOPED_TRACE(names[0]);
    KvCacheFormatPair alias, canonical;
    ASSERT_TRUE(ResolveKvPreset(names[0], alias));
    ASSERT_TRUE(ResolveKvPreset(names[1], canonical));
    EXPECT_EQ(alias, canonical);
  }
  // Verify k2v2_cptc symmetric 2-bit canonical round-trip and block-structured side-plane layout at head_dim=256.
  {
    KvCacheFormatPair cptc22;
    ASSERT_TRUE(ResolveKvPreset("k2v2_cptc", cptc22));
    ASSERT_TRUE(cptc22.window.has_value());
    const std::string pair_s = KvFormatPairToString(cptc22);
    KvCacheFormatPair parsed_pair;
    std::string err;
    ASSERT_TRUE(ParseKvFormatPair(pair_s, parsed_pair, err)) << err;
    EXPECT_EQ(parsed_pair, cptc22);
    const auto k_lay = cptc22.k.Layout(256, kDataTypeBFloat16);
    const auto v_lay = cptc22.v.Layout(256, kDataTypeBFloat16);
    EXPECT_EQ(k_lay.data_type, kDataTypeUint8);
    EXPECT_EQ(k_lay.data_extent, 64);
    EXPECT_EQ(k_lay.side_type, kDataTypeUint8);
    EXPECT_EQ(k_lay.side_extent, 12);
    EXPECT_EQ(k_lay.PhysicalBytes(), 76U);
    EXPECT_EQ(v_lay.data_type, kDataTypeUint8);
    EXPECT_EQ(v_lay.data_extent, 64);
    EXPECT_EQ(v_lay.side_type, kDataTypeUint8);
    EXPECT_EQ(v_lay.side_extent, 12);
    EXPECT_EQ(v_lay.PhysicalBytes(), 76U);
  }
  // Verify k4v2_cptc asymmetric canonical round-trip and block-structured side-plane layout at head_dim=256.
  {
    KvCacheFormatPair cptc2;
    ASSERT_TRUE(ResolveKvPreset("k4v2_cptc", cptc2));
    ASSERT_TRUE(cptc2.window.has_value());
    const std::string pair_s = KvFormatPairToString(cptc2);
    KvCacheFormatPair parsed_pair;
    std::string err;
    ASSERT_TRUE(ParseKvFormatPair(pair_s, parsed_pair, err)) << err;
    EXPECT_EQ(parsed_pair, cptc2);
    const auto k_lay = cptc2.k.Layout(256, kDataTypeBFloat16);
    const auto v_lay = cptc2.v.Layout(256, kDataTypeBFloat16);
    EXPECT_EQ(k_lay.data_extent, 128);
    EXPECT_EQ(k_lay.side_extent, 12);
    EXPECT_EQ(v_lay.data_type, kDataTypeUint8);
    EXPECT_EQ(v_lay.data_extent, 64);
    EXPECT_EQ(v_lay.side_type, kDataTypeUint8);
    EXPECT_EQ(v_lay.side_extent, 12);
    EXPECT_EQ(v_lay.PhysicalBytes(), 76U);
  }
  // Verify k4v4_cptc canonical round-trip and block-structured side-plane layout at head_dim=256.
  {
    KvCacheFormatPair cptc;
    ASSERT_TRUE(ResolveKvPreset("k4v4_cptc", cptc));
    ASSERT_TRUE(cptc.window.has_value());
    EXPECT_EQ(cptc.window->sink_tokens, 128);
    EXPECT_EQ(cptc.window->ring_tokens, 256);
    EXPECT_EQ(cptc.window->read_distance, 224);
    const std::string pair_s = KvFormatPairToString(cptc);
    KvCacheFormatPair parsed_pair;
    std::string err;
    ASSERT_TRUE(ParseKvFormatPair(pair_s, parsed_pair, err)) << err;
    EXPECT_EQ(parsed_pair, cptc);
    const auto lay256 = cptc.k.Layout(256, kDataTypeBFloat16);
    EXPECT_EQ(lay256.data_type, kDataTypeUint8);
    EXPECT_EQ(lay256.data_extent, 128);
    EXPECT_EQ(lay256.side_type, kDataTypeUint8);
    EXPECT_EQ(lay256.side_extent, 12);
    EXPECT_EQ(lay256.PhysicalBytes(), 140u);
  }
  for (const char* removed : {"bf16_bf16", "fp8keynvfp4value", "q4keyvq2value", "vq2", "k4v2",
                              "q4k_vq2v", "bf16p", "bf16packed", "fp8_row", "fp8e4m3row256",
                              "int8group64", "nvfp4group16", "fp8_token", "int8_token",
                              "int4_token", "bf16k_fp16v", "int8_token_head", "int4_token_head", "sealkv_k4v4",
                              "sealkv_k4v2", "sealkv_k2v2"}) {
    SCOPED_TRACE(removed);
    KvCacheFormatPair unused;
    EXPECT_FALSE(ResolveKvPreset(removed, unused));
  }
}

TEST(KvCacheFormatTest, RemovedEncodingsAreRejected) {
  std::string err;
  for (const char* spec : {"scalar_cb;cb=q4_lloyd_max_gauss16_v1", "vector;cb=vq2_d8_p512_sgn7_v1",
                           "codec;elem=bf16;bits=12;side=8",
                           "linear;elem=int8;scale=g64;st=f16;rule=absmax_div_qmax_fp16rne",
                           "linear;elem=fp8e4m3;scale=row;st=f16",
                           // Grammar v1 accepts only what a kernel implements.
                           "fp8e5m2", "linear;elem=fp8e5m2;scale=tensor;st=f32",
                           "linear;elem=int8;scale=g64;st=f16;rot=hb64", "linear;elem=int8;scale=g64;st=f16;rot=mat",
                           "linear;elem=int8;scale=token_head;rot=rh42", "native;elem=int8", "native;elem=fp8e4m3",
                           "native;elem=fp16;gs=true", "linear;elem=int8;gs=1"}) {
    SCOPED_TRACE(spec);
    KvFormat f;
    EXPECT_FALSE(ParseKvFormat(spec, f, err));
  }
  KvFormat f;
  EXPECT_FALSE(ParseKvFormat("linear;elem=int8;scale=per_token", f, err));  // renamed to per_token_head
}

TEST(KvCacheFormatTest, ParseKvWindowValidation) {
  KvRecentWindow w;
  std::string err;

  // Empty spec and malformed fields must fail and populate err.
  EXPECT_FALSE(ParseKvWindow("", w, err));
  EXPECT_FALSE(err.empty());
  err.clear();
  EXPECT_FALSE(ParseKvWindow("128,256,224,kv,", w, err));
  EXPECT_FALSE(err.empty());
  err.clear();
  EXPECT_FALSE(ParseKvWindow("128,256,512,kv,bf16", w, err));  // read_distance > ring_tokens
  EXPECT_FALSE(err.empty());
  err.clear();
  EXPECT_FALSE(ParseKvWindow("128,256,224,junk,bf16", w, err));  // invalid sides token
  EXPECT_FALSE(err.empty());

  // Valid k / v / kv / vk specs round-trip cleanly.
  for (const char* side : {"k", "v", "kv", "vk"}) {
    SCOPED_TRACE(side);
    const std::string spec = std::string("128,256,224,") + side + ",bf16";
    ASSERT_TRUE(ParseKvWindow(spec, w, err)) << err;
    KvRecentWindow w2;
    ASSERT_TRUE(ParseKvWindow(KvWindowToString(w), w2, err)) << err;
    EXPECT_EQ(w2, w);
  }

  // A recent-token window is part of the pair grammar; the kernels decide which formats implement one.
  KvCacheFormatPair pair;
  ASSERT_TRUE(ParseKvFormatPair("k=fp16|v=fp16|window=64,1024,768,kv,int8", pair, err)) << err;
  ASSERT_TRUE(pair.window.has_value());
}

// A pair names each side exactly once and nonempty, so a typo fails instead of leaving a side on auto.
TEST(KvCacheFormatTest, PairNamesEachSideExactlyOnce) {
  std::string err;
  KvCacheFormatPair pair;
  for (const char* spec : {"k=fp16|k=bf16", "k=fp16|v=fp16|v=bf16", "k=fp16|", "|", "k=fp16||v=bf16", "k=|v=fp16",
                           "k=fp16", "fp16/", "/fp16"}) {
    SCOPED_TRACE(spec);
    EXPECT_FALSE(ParseKvFormatPair(spec, pair, err));
  }
  ASSERT_TRUE(ParseKvFormatPair(" v=bf16 | k=auto ", pair, err)) << err;
  EXPECT_TRUE(pair.k.IsAuto());
  EXPECT_EQ(pair.v.element, KvLogicalType::kBFloat16);
  ASSERT_TRUE(ParseKvFormatPair("fp16/bf16", pair, err)) << err;
  EXPECT_EQ(pair.k.element, KvLogicalType::kFloat16);
  EXPECT_EQ(pair.v.element, KvLogicalType::kBFloat16);
}

}  // namespace test
}  // namespace onnxruntime
