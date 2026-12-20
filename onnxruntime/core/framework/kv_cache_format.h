// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
//
// Core KV cache format descriptor shared by the operator kernels (built-in and plugin CUDA EP) and by the tools and
// runtimes that write or allocate KV caches, such as onnxruntime-genai, which vendors this header. Deliberately
// header-only and free of protobuf dependencies so every consumer shares the exact same layout and spec parsing
// contract.

#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace onnxruntime {
namespace kv_cache {

// Mirrors ONNX_NAMESPACE::TensorProto_DataType integer values to avoid protobuf dependency here.
enum KvTensorDataType : int32_t {
  kDataTypeUndefined = 0,
  kDataTypeFloat = 1,
  kDataTypeUint8 = 2,
  kDataTypeInt8 = 3,
  kDataTypeFloat16 = 10,
  kDataTypeBFloat16 = 16,
  kDataTypeFloat8E4M3FN = 17,
  kDataTypeFloat8E5M2 = 19,
  kDataTypeInt4 = 22,
  kDataTypeFloat4E2M1 = 23,
};

inline size_t KvTensorDataTypeSize(int32_t dt) noexcept {
  switch (dt) {
    case kDataTypeFloat:
      return 4;
    case kDataTypeFloat16:
    case kDataTypeBFloat16:
      return 2;
    case kDataTypeUint8:
    case kDataTypeInt8:
    case kDataTypeFloat8E4M3FN:
    case kDataTypeFloat8E5M2:
      return 1;
    default:
      return 0;
  }
}

enum class KvEncoding : uint8_t {
  kNative = 0,        // stored as-is: fp16 / bf16 / fp32
  kScalarLinear = 1,  // code * scale on uniform / floating grid: int8, int4, fp8 e4m3/e5m2, fp4 e2m1
};

enum class KvRotation : uint8_t {
  kNone = 0,
  kHadamardHeadDim = 1,     // normalized Sylvester Hadamard over full head_dim
  kRandomizedHadamard = 3,  // diag(+-1 from seed) then Hadamard
};

// Matches contrib::KVQuantizationType values.
enum class KvQuantGranularity : int {
  kNone = 0,
  kPerTensor = 1,
  kPerChannel = 2,
  kPerTokenHead = 3,  // one scale per (token, kv_head) pair over its head_dim values (contrib attribute "PER_TOKEN_HEAD")
  kPerGroup = 4,      // one scale per group_size channels of a (token, kv_head) pair
};

// Matches contrib::KVCacheDataType values.
enum class KvLogicalType : int {
  kDefault = 0,  // "auto": follow model activation I/O dtype
  kFloat16 = 1,
  kBFloat16 = 2,
  kInt8 = 3,
  kFloat8E4M3FN = 4,
  kInt4 = 5,
  kFloat4E2M1 = 6,
  kFloat8E5M2 = 7,
};

struct KvScaleSpec {
  KvQuantGranularity granularity = KvQuantGranularity::kNone;
  int32_t group_size = 0;         // kPerGroup only (e.g. 64 for int8_g64, 16 for nvfp4_g16)
  int32_t type = kDataTypeFloat;  // kDataTypeFloat | kDataTypeFloat16 | kDataTypeFloat8E4M3FN
  bool global_scale = false;      // optional second-level per-tensor fp32 scale

  bool operator==(const KvScaleSpec& o) const noexcept {
    return granularity == o.granularity && group_size == o.group_size &&
           type == o.type && global_scale == o.global_scale;
  }
  bool operator!=(const KvScaleSpec& o) const noexcept { return !(*this == o); }
};

// Physical layout of one (token, kv_head) row: one data plane + one optional side plane.
struct KvRowLayout {
  int32_t data_type = kDataTypeUndefined;
  int64_t data_extent = 0;
  int32_t side_type = kDataTypeUndefined;
  int64_t side_extent = 0;  // 0 means no per-row side plane

  bool HasSidePlane() const noexcept { return side_extent > 0; }
  size_t PhysicalBytes() const noexcept {
    return static_cast<size_t>(data_extent) * KvTensorDataTypeSize(data_type) +
           static_cast<size_t>(side_extent) * KvTensorDataTypeSize(side_type);
  }
  bool operator==(const KvRowLayout& o) const noexcept {
    return data_type == o.data_type && data_extent == o.data_extent &&
           side_type == o.side_type && side_extent == o.side_extent;
  }
  bool operator!=(const KvRowLayout& o) const noexcept { return !(*this == o); }
};

// Format of ONE side (K or V). K and V are always described independently.
struct KvFormat {
  KvEncoding encoding = KvEncoding::kNative;
  KvLogicalType element = KvLogicalType::kDefault;  // kDefault == "auto" (model activation I/O dtype)
  int32_t bits_per_value = 16;                      // 16, 8, 4
  KvRotation rotation = KvRotation::kNone;
  uint64_t rotation_seed = 0;  // kRandomizedHadamard
  KvScaleSpec scale;

  bool IsAuto() const noexcept {
    return encoding == KvEncoding::kNative && element == KvLogicalType::kDefault &&
           rotation == KvRotation::kNone && scale.granularity == KvQuantGranularity::kNone;
  }

  bool IsNative() const noexcept { return encoding == KvEncoding::kNative; }

  bool NeedsSidePlane() const noexcept {
    return scale.granularity == KvQuantGranularity::kPerTokenHead ||
           scale.granularity == KvQuantGranularity::kPerGroup;
  }

  bool NeedsStaticScale() const noexcept {
    return scale.granularity == KvQuantGranularity::kPerTensor ||
           scale.granularity == KvQuantGranularity::kPerChannel;
  }

  int32_t StorageDataType(int32_t io_type) const noexcept {
    switch (element) {
      case KvLogicalType::kFloat16:
        return kDataTypeFloat16;
      case KvLogicalType::kBFloat16:
        return kDataTypeBFloat16;
      default:
        break;
    }
    if (encoding == KvEncoding::kNative) {
      return io_type;
    }
    switch (element) {
      case KvLogicalType::kInt8:
        return kDataTypeInt8;
      case KvLogicalType::kFloat8E4M3FN:
        return kDataTypeFloat8E4M3FN;
      case KvLogicalType::kFloat8E5M2:
        return kDataTypeFloat8E5M2;
      case KvLogicalType::kInt4:
      case KvLogicalType::kFloat4E2M1:
        return kDataTypeUint8;
      default:
        return io_type;
    }
  }

  // Physical side-plane storage dtype: FP8 group scales are stored in uint8 (raw E4M3FN byte)
  // for NVFP4 group-16 scales, or fp16/fp32 directly.
  int32_t SideStorageDataType() const noexcept {
    if (scale.type == kDataTypeFloat8E4M3FN) {
      return kDataTypeUint8;
    }
    return scale.type;
  }

  KvRowLayout Layout(int64_t head_dim, int32_t io_type = kDataTypeBFloat16) const noexcept {
    KvRowLayout out;
    out.data_type = StorageDataType(io_type);
    const bool packed4 = encoding == KvEncoding::kScalarLinear &&
                         (element == KvLogicalType::kInt4 || element == KvLogicalType::kFloat4E2M1);
    out.data_extent = packed4 ? (head_dim + 1) / 2 : head_dim;

    if (scale.granularity == KvQuantGranularity::kPerTokenHead) {
      out.side_type = SideStorageDataType();
      out.side_extent = 1;
    } else if (scale.granularity == KvQuantGranularity::kPerGroup && scale.group_size > 0) {
      out.side_type = SideStorageDataType();
      out.side_extent = (head_dim + scale.group_size - 1) / scale.group_size;
    }
    return out;
  }

  bool operator==(const KvFormat& o) const noexcept {
    return encoding == o.encoding && element == o.element && bits_per_value == o.bits_per_value &&
           rotation == o.rotation && rotation_seed == o.rotation_seed && scale == o.scale;
  }
  bool operator!=(const KvFormat& o) const noexcept { return !(*this == o); }
};

struct KvCacheFormatPair {
  KvFormat k;
  KvFormat v;

  bool IsAuto() const noexcept { return k.IsAuto() && v.IsAuto(); }
  bool Symmetric() const noexcept { return k == v; }

  bool operator==(const KvCacheFormatPair& o) const noexcept { return k == o.k && v == o.v; }
  bool operator!=(const KvCacheFormatPair& o) const noexcept { return !(*this == o); }
};

// ---- helpers ----------------------------------------------------------------

namespace detail {

inline std::string ToLowerCopy(std::string_view s) {
  std::string r(s);
  std::transform(r.begin(), r.end(), r.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return r;
}

inline std::string_view TrimSv(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  return s;
}

inline std::vector<std::string_view> SplitSv(std::string_view s, char delim) {
  std::vector<std::string_view> out;
  size_t pos = 0;
  while (pos <= s.size()) {
    size_t next = s.find(delim, pos);
    if (next == std::string_view::npos) {
      out.push_back(s.substr(pos));
      break;
    }
    out.push_back(s.substr(pos, next - pos));
    pos = next + 1;
  }
  return out;
}

inline bool ParseInt32(std::string_view s, int32_t& out) {
  s = TrimSv(s);
  if (s.empty()) return false;
  int64_t val = 0;
  bool neg = false;
  size_t i = 0;
  if (s[0] == '-') {
    neg = true;
    i = 1;
  }
  if (i >= s.size()) return false;
  for (; i < s.size(); ++i) {
    if (s[i] < '0' || s[i] > '9') return false;
    val = val * 10 + (s[i] - '0');
    if (val > 2147483648LL) return false;
  }
  val = neg ? -val : val;
  if (val < -2147483648LL || val > 2147483647LL) return false;
  out = static_cast<int32_t>(val);
  return true;
}

inline bool ParseUint64(std::string_view s, uint64_t& out) {
  s = TrimSv(s);
  if (s.empty()) return false;
  uint64_t val = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    val = val * 10 + static_cast<uint64_t>(c - '0');
  }
  out = val;
  return true;
}

inline const char* EncodingName(KvEncoding e) noexcept {
  switch (e) {
    case KvEncoding::kNative:
      return "native";
    case KvEncoding::kScalarLinear:
      return "linear";
  }
  return "native";
}

inline const char* LogicalTypeName(KvLogicalType t) noexcept {
  switch (t) {
    case KvLogicalType::kDefault:
      return "auto";
    case KvLogicalType::kFloat16:
      return "fp16";
    case KvLogicalType::kBFloat16:
      return "bf16";
    case KvLogicalType::kInt8:
      return "int8";
    case KvLogicalType::kFloat8E4M3FN:
      return "fp8e4m3";
    case KvLogicalType::kFloat8E5M2:
      return "fp8e5m2";
    case KvLogicalType::kInt4:
      return "int4";
    case KvLogicalType::kFloat4E2M1:
      return "fp4e2m1";
  }
  return "auto";
}

inline const char* ScaleDataTypeName(int32_t dt) noexcept {
  switch (dt) {
    case kDataTypeFloat:
      return "f32";
    case kDataTypeFloat16:
      return "f16";
    case kDataTypeFloat8E4M3FN:
      return "fp8e4m3";
    case kDataTypeUint8:
      return "u8";
    default:
      return "f32";
  }
}

inline bool ParseScaleDataType(std::string_view s, int32_t& out) {
  const std::string l = ToLowerCopy(TrimSv(s));
  if (l == "f32" || l == "fp32" || l == "float" || l == "float32") {
    out = kDataTypeFloat;
    return true;
  }
  if (l == "f16" || l == "fp16" || l == "float16") {
    out = kDataTypeFloat16;
    return true;
  }
  if (l == "fp8" || l == "fp8e4m3" || l == "fp8_e4m3" || l == "float8e4m3fn" || l == "e4m3") {
    out = kDataTypeFloat8E4M3FN;
    return true;
  }
  if (l == "u8" || l == "uint8") {
    out = kDataTypeUint8;
    return true;
  }
  return false;
}

inline bool ParseLogicalType(std::string_view s, KvLogicalType& out) {
  const std::string l = ToLowerCopy(TrimSv(s));
  if (l.empty() || l == "auto" || l == "default") {
    out = KvLogicalType::kDefault;
    return true;
  }
  if (l == "fp16" || l == "float16" || l == "f16") {
    out = KvLogicalType::kFloat16;
    return true;
  }
  if (l == "bf16" || l == "bfloat16") {
    out = KvLogicalType::kBFloat16;
    return true;
  }
  if (l == "int8" || l == "i8") {
    out = KvLogicalType::kInt8;
    return true;
  }
  if (l == "fp8" || l == "fp8e4m3" || l == "fp8_e4m3" || l == "float8e4m3fn" || l == "f8e4m3") {
    out = KvLogicalType::kFloat8E4M3FN;
    return true;
  }
  // fp8e5m2 has no KV cache codec, so the spec grammar does not accept it.
  if (l == "int4" || l == "i4") {
    out = KvLogicalType::kInt4;
    return true;
  }
  if (l == "fp4" || l == "fp4e2m1" || l == "float4e2m1" || l == "nvfp4") {
    out = KvLogicalType::kFloat4E2M1;
    return true;
  }
  return false;
}

// Scale dtype of the implemented codec for a quantized element type and granularity: fp8 per-(token, head) and
// int8 per-group use fp16 scales (fp8_token_head, int8_g64), fp4 per-16 groups use fp8 e4m3 scales (nvfp4_g16);
// other non-group int8/int4/fp8 granularities use fp32.
inline void UseImplementedScaleType(KvFormat& f) {
  const KvLogicalType lt = f.element;
  if ((lt == KvLogicalType::kFloat8E4M3FN && f.scale.granularity == KvQuantGranularity::kPerTokenHead) ||
      (lt == KvLogicalType::kInt8 && f.scale.granularity == KvQuantGranularity::kPerGroup)) {
    f.scale.type = kDataTypeFloat16;
  } else if (lt == KvLogicalType::kFloat4E2M1 && f.scale.granularity == KvQuantGranularity::kPerGroup &&
             f.scale.group_size == 16) {
    f.scale.type = kDataTypeFloat8E4M3FN;
  } else if ((lt == KvLogicalType::kInt8 || lt == KvLogicalType::kInt4 || lt == KvLogicalType::kFloat8E4M3FN ||
              lt == KvLogicalType::kFloat8E5M2) &&
             f.scale.granularity != KvQuantGranularity::kPerGroup) {
    f.scale.type = kDataTypeFloat;
  }
}

}  // namespace detail

// Canonical serialization of one side: <encoding>[;key=value]*
inline std::string KvFormatToString(const KvFormat& f) {
  std::ostringstream os;
  os << detail::EncodingName(f.encoding);
  os << ";elem=" << detail::LogicalTypeName(f.element);
  if (f.encoding != KvEncoding::kNative) {
    os << ";bits=" << f.bits_per_value;
  }
  switch (f.scale.granularity) {
    case KvQuantGranularity::kNone:
      break;
    case KvQuantGranularity::kPerTensor:
      os << ";scale=tensor";
      break;
    case KvQuantGranularity::kPerChannel:
      os << ";scale=channel";
      break;
    case KvQuantGranularity::kPerTokenHead:
      os << ";scale=token_head";
      break;
    case KvQuantGranularity::kPerGroup:
      os << ";scale=g" << f.scale.group_size;
      break;
  }
  if (f.scale.granularity != KvQuantGranularity::kNone) {
    os << ";st=" << detail::ScaleDataTypeName(f.scale.type);
    if (f.scale.global_scale) os << ";gs=1";
  }
  switch (f.rotation) {
    case KvRotation::kNone:
      break;
    case KvRotation::kHadamardHeadDim:
      os << ";rot=hd";
      break;
    case KvRotation::kRandomizedHadamard:
      os << ";rot=rh" << f.rotation_seed;
      break;
  }
  return os.str();
}

// Parse one-side canonical spec OR shorthand dtype ("auto", "fp16", "bf16", "fp8_e4m3", "int8", "int4", "nvfp4").
inline bool ParseKvFormat(std::string_view spec, KvFormat& out, std::string& err) {
  out = KvFormat{};
  spec = detail::TrimSv(spec);
  if (spec.empty()) {
    return true;  // default = auto
  }

  auto apply_granularity = [&](std::string_view g, KvFormat& f) -> bool {
    const std::string gl = detail::ToLowerCopy(detail::TrimSv(g));
    if (gl.empty() || gl == "auto") return true;
    if (gl == "none") {
      f.scale.granularity = KvQuantGranularity::kNone;
      f.scale.group_size = 0;
      return true;
    }
    if (gl == "tensor" || gl == "per_tensor") {
      f.scale.granularity = KvQuantGranularity::kPerTensor;
      f.scale.group_size = 0;
      return true;
    }
    if (gl == "channel" || gl == "per_channel") {
      f.scale.granularity = KvQuantGranularity::kPerChannel;
      f.scale.group_size = 0;
      return true;
    }
    if (gl == "token_head" || gl == "per_token_head") {
      f.scale.granularity = KvQuantGranularity::kPerTokenHead;
      f.scale.group_size = 0;
      return true;
    }
    if (gl.size() > 1 && gl[0] == 'g' && std::isdigit(static_cast<unsigned char>(gl[1]))) {
      int32_t gs = 0;
      if (!detail::ParseInt32(std::string_view(gl).substr(1), gs) || gs <= 0) {
        err = "Invalid group size in scale granularity: '" + std::string(g) + "'";
        return false;
      }
      f.scale.granularity = KvQuantGranularity::kPerGroup;
      f.scale.group_size = gs;
      return true;
    }
    if (gl.rfind("per_group:", 0) == 0) {
      int32_t gs = 0;
      if (!detail::ParseInt32(std::string_view(gl).substr(10), gs) || gs <= 0) {
        err = "Invalid group size in scale granularity: '" + std::string(g) + "'";
        return false;
      }
      f.scale.granularity = KvQuantGranularity::kPerGroup;
      f.scale.group_size = gs;
      return true;
    }
    err = "Unknown KV scale granularity: '" + std::string(g) + "'";
    return false;
  };

  // Shorthand form (no ';'): e.g. "auto", "bf16", "fp16", "int8", "int4", "fp8_e4m3", "nvfp4"
  if (spec.find(';') == std::string_view::npos) {
    KvLogicalType lt = KvLogicalType::kDefault;
    if (detail::ParseLogicalType(spec, lt)) {
      out.element = lt;
      if (lt == KvLogicalType::kDefault || lt == KvLogicalType::kFloat16 || lt == KvLogicalType::kBFloat16) {
        out.encoding = KvEncoding::kNative;
        out.bits_per_value = 16;
      } else {
        out.encoding = KvEncoding::kScalarLinear;
        if (lt == KvLogicalType::kInt8) {
          out.bits_per_value = 8;
          out.scale.granularity = KvQuantGranularity::kPerTokenHead;
          out.scale.type = kDataTypeFloat;
        } else if (lt == KvLogicalType::kFloat8E4M3FN || lt == KvLogicalType::kFloat8E5M2) {
          out.bits_per_value = 8;
          out.scale.granularity = KvQuantGranularity::kPerTensor;
          out.scale.type = kDataTypeFloat;
        } else if (lt == KvLogicalType::kInt4) {
          out.bits_per_value = 4;
          out.scale.granularity = KvQuantGranularity::kPerTokenHead;
          out.scale.type = kDataTypeFloat;
        } else if (lt == KvLogicalType::kFloat4E2M1) {
          out.bits_per_value = 4;
          out.scale.granularity = KvQuantGranularity::kPerGroup;
          out.scale.group_size = 16;
          out.scale.type = kDataTypeFloat8E4M3FN;
        }
      }
      detail::UseImplementedScaleType(out);
      return true;
    }
  }

  // Canonical spec: <encoding>[;key=value]*
  const auto parts = detail::SplitSv(spec, ';');
  const std::string enc = detail::ToLowerCopy(detail::TrimSv(parts[0]));
  if (enc == "native") {
    out.encoding = KvEncoding::kNative;
    out.bits_per_value = 16;
  } else if (enc == "linear") {
    out.encoding = KvEncoding::kScalarLinear;
  } else {
    err = "Unknown KV format or encoding: '" + std::string(spec) + "'";
    return false;
  }

  bool explicit_bits = false;
  bool explicit_scale_type = false;
  for (size_t i = 1; i < parts.size(); ++i) {
    const auto kv = detail::TrimSv(parts[i]);
    if (kv.empty()) continue;
    const size_t eq = kv.find('=');
    if (eq == std::string_view::npos) {
      err = "Malformed KV format token (expected key=value): '" + std::string(kv) + "'";
      return false;
    }
    const std::string key = detail::ToLowerCopy(detail::TrimSv(kv.substr(0, eq)));
    const std::string_view val = detail::TrimSv(kv.substr(eq + 1));

    if (key == "elem") {
      if (!detail::ParseLogicalType(val, out.element)) {
        err = "Unknown KV element type: '" + std::string(val) + "'";
        return false;
      }
    } else if (key == "bits") {
      if (!detail::ParseInt32(val, out.bits_per_value) || out.bits_per_value <= 0) {
        err = "Invalid bits value: '" + std::string(val) + "'";
        return false;
      }
      explicit_bits = true;
    } else if (key == "scale") {
      if (!apply_granularity(val, out)) return false;
    } else if (key == "st") {
      if (!detail::ParseScaleDataType(val, out.scale.type)) {
        err = "Unknown KV scale dtype: '" + std::string(val) + "'";
        return false;
      }
      explicit_scale_type = true;
    } else if (key == "gs") {
      // Two-level (global) scales are not implemented by any codec, so only an explicit "off" is accepted.
      const std::string gl = detail::ToLowerCopy(val);
      if (gl == "1" || gl == "true") {
        err = "Two-level (global) KV scales are not implemented by any KV cache codec: 'gs=" + std::string(val) + "'";
        return false;
      } else if (gl == "0" || gl == "false") {
        out.scale.global_scale = false;
      } else {
        err = "Invalid global scale flag (expected 0 or false): '" + std::string(val) + "'";
        return false;
      }
    } else if (key == "rot") {
      const std::string rl = detail::ToLowerCopy(val);
      if (rl == "none") {
        out.rotation = KvRotation::kNone;
      } else if (rl == "hd") {
        out.rotation = KvRotation::kHadamardHeadDim;
      } else if (rl.rfind("rh", 0) == 0) {
        err = "Randomized Hadamard rotation is not implemented by any KV cache codec: 'rot=" + std::string(val) + "'";
        return false;
      } else {
        err = "Unknown KV rotation: '" + std::string(val) + "'";
        return false;
      }
    } else {
      err = "Unknown KV format key: '" + key + "'";
      return false;
    }
  }

  if (out.encoding == KvEncoding::kNative && out.element != KvLogicalType::kDefault &&
      out.element != KvLogicalType::kFloat16 && out.element != KvLogicalType::kBFloat16) {
    err = "A native KV format stores auto, fp16, or bf16: '" + std::string(spec) + "'";
    return false;
  }

  const int32_t element_bits =
      out.element == KvLogicalType::kInt4 || out.element == KvLogicalType::kFloat4E2M1 ? 4
      : out.element == KvLogicalType::kInt8 || out.element == KvLogicalType::kFloat8E4M3FN ||
              out.element == KvLogicalType::kFloat8E5M2
          ? 8
          : 16;
  if (explicit_bits && out.bits_per_value != element_bits) {
    err = "KV format bits must match its logical element width.";
    return false;
  }
  out.bits_per_value = element_bits;
  if (!explicit_scale_type && out.scale.granularity != KvQuantGranularity::kNone) {
    detail::UseImplementedScaleType(out);
  }
  return true;
}

// ---- Implemented per-side storage codecs ---------------------------------------
//
// Single source of truth for "which KvFormat a kernel can actually execute". The core capability
// table and the CUDA kernels both classify through this function, so the two cannot drift.

enum class KvSideCodecKind : uint8_t {
  kUnsupported = 0,
  kFp16,                  // native fp16
  kBf16,                  // native bf16
  kInt8StaticFp32,        // int8, PER_TENSOR / PER_CHANNEL fp32 static scale
  kFp8StaticFp32,         // fp8 e4m3, PER_TENSOR / PER_CHANNEL fp32 static scale
  kInt4StaticFp32,        // packed int4, PER_TENSOR / PER_CHANNEL fp32 static scale
  kInt8PerTokenHeadFp32,  // int8, one fp32 scale per (token, kv_head)
  kInt4PerTokenHeadFp32,  // packed int4, one fp32 scale per (token, kv_head)
  kInt8G64Fp16,           // int8_g64: int8, fp16 scale per 64 channels
  kFp8PerTokenHeadFp16,   // fp8_token_head: fp8 e4m3, one fp16 scale per (token, kv_head)
  kNvfp4G16Fp8,           // nvfp4_g16: packed e2m1, e4m3 scale per 16 channels, no global scale
};

struct KvSideCodecInfo {
  KvSideCodecKind kind = KvSideCodecKind::kUnsupported;
  bool static_per_channel = false;  // static codecs: PER_CHANNEL (else PER_TENSOR)
  bool rotate_hadamard = false;     // normalized Hadamard over head_dim
  std::string reason;               // set when kind == kUnsupported
};

// True for codecs served by the standard PagedAttention / SparsePagedAttention
// backends: native fp16/bf16 and static-scale int8/fp8/int4 without rotation.
inline bool IsStandardPagedKvSideCodec(const KvSideCodecInfo& c) noexcept {
  if (c.rotate_hadamard) return false;
  switch (c.kind) {
    case KvSideCodecKind::kFp16:
    case KvSideCodecKind::kBf16:
    case KvSideCodecKind::kInt8StaticFp32:
    case KvSideCodecKind::kFp8StaticFp32:
    case KvSideCodecKind::kInt4StaticFp32:
      return true;
    default:
      return false;
  }
}

inline int32_t KvSideCodecStorageType(KvSideCodecKind k) noexcept {
  switch (k) {
    case KvSideCodecKind::kFp16:
      return kDataTypeFloat16;
    case KvSideCodecKind::kBf16:
      return kDataTypeBFloat16;
    case KvSideCodecKind::kInt8StaticFp32:
    case KvSideCodecKind::kInt8PerTokenHeadFp32:
    case KvSideCodecKind::kInt8G64Fp16:
      return kDataTypeInt8;
    case KvSideCodecKind::kFp8StaticFp32:
    case KvSideCodecKind::kFp8PerTokenHeadFp16:
      return kDataTypeFloat8E4M3FN;
    case KvSideCodecKind::kInt4StaticFp32:
    case KvSideCodecKind::kInt4PerTokenHeadFp32:
    case KvSideCodecKind::kNvfp4G16Fp8:
      return kDataTypeUint8;
    default:
      return kDataTypeUndefined;
  }
}

// Classifies one side. io_type is the activation dtype that an "auto" native element resolves to.
inline KvSideCodecInfo ClassifyKvSideCodec(const KvFormat& f, int32_t io_type) {
  KvSideCodecInfo out;
  auto fail = [&out](std::string why) {
    out.kind = KvSideCodecKind::kUnsupported;
    out.reason = std::move(why);
    return out;
  };

  if (f.rotation != KvRotation::kNone && f.rotation != KvRotation::kHadamardHeadDim) {
    return fail("only rot=hd (normalized Hadamard over head_dim) is implemented");
  }
  out.rotate_hadamard = f.rotation == KvRotation::kHadamardHeadDim;

  if (f.encoding == KvEncoding::kNative) {
    if (out.rotate_hadamard) return fail("native KV caches cannot be rotated");
    if (f.scale.granularity != KvQuantGranularity::kNone) return fail("native KV caches cannot carry scales");
    const int32_t t = f.element == KvLogicalType::kFloat16    ? kDataTypeFloat16
                      : f.element == KvLogicalType::kBFloat16 ? kDataTypeBFloat16
                      : f.element == KvLogicalType::kDefault  ? io_type
                                                              : kDataTypeUndefined;
    if (t == kDataTypeFloat16) {
      out.kind = KvSideCodecKind::kFp16;
      return out;
    }
    if (t == kDataTypeBFloat16) {
      out.kind = KvSideCodecKind::kBf16;
      return out;
    }
    return fail("native KV caches must be fp16 or bf16");
  }

  const auto g = f.scale.granularity;
  const bool is_static = g == KvQuantGranularity::kPerTensor || g == KvQuantGranularity::kPerChannel;
  const bool is_dynamic = g == KvQuantGranularity::kPerTokenHead || g == KvQuantGranularity::kPerGroup;
  if (f.scale.global_scale) return fail("two-level (global) scales are not implemented");
  if (is_static) {
    if (out.rotate_hadamard) return fail("rotation requires a dynamic (per-row / per-group) scale");
    if (f.scale.type != kDataTypeFloat) return fail("PER_TENSOR / PER_CHANNEL scales must be fp32");
    out.static_per_channel = g == KvQuantGranularity::kPerChannel;
  } else if (!is_dynamic) {
    return fail("quantized KV caches require a scale granularity");
  }

  switch (f.element) {
    case KvLogicalType::kInt8:
      if (is_static) {
        out.kind = KvSideCodecKind::kInt8StaticFp32;
      } else if (g == KvQuantGranularity::kPerTokenHead && f.scale.type == kDataTypeFloat) {
        out.kind = KvSideCodecKind::kInt8PerTokenHeadFp32;
      } else if (g == KvQuantGranularity::kPerGroup && f.scale.group_size == 64 && f.scale.type == kDataTypeFloat16) {
        out.kind = KvSideCodecKind::kInt8G64Fp16;
      } else {
        return fail("int8 supports PER_TENSOR/PER_CHANNEL (fp32), PER_TOKEN_HEAD (fp32), or PER_GROUP(64, fp16)");
      }
      return out;
    case KvLogicalType::kFloat8E4M3FN:
      if (is_static) {
        out.kind = KvSideCodecKind::kFp8StaticFp32;
      } else if (g == KvQuantGranularity::kPerTokenHead && f.scale.type == kDataTypeFloat16) {
        out.kind = KvSideCodecKind::kFp8PerTokenHeadFp16;
      } else {
        return fail("fp8 e4m3 supports PER_TENSOR/PER_CHANNEL (fp32) or PER_TOKEN_HEAD (fp16)");
      }
      return out;
    case KvLogicalType::kInt4:
      if (is_static) {
        out.kind = KvSideCodecKind::kInt4StaticFp32;
      } else if (g == KvQuantGranularity::kPerTokenHead && f.scale.type == kDataTypeFloat) {
        out.kind = KvSideCodecKind::kInt4PerTokenHeadFp32;
      } else {
        return fail("int4 supports PER_TENSOR/PER_CHANNEL (fp32) or PER_TOKEN_HEAD (fp32)");
      }
      return out;
    case KvLogicalType::kFloat4E2M1:
      if (g == KvQuantGranularity::kPerGroup && f.scale.group_size == 16 &&
          f.scale.type == kDataTypeFloat8E4M3FN) {
        out.kind = KvSideCodecKind::kNvfp4G16Fp8;
        return out;
      }
      return fail("fp4 e2m1 supports only PER_GROUP(16, fp8e4m3) (nvfp4_g16)");
    default:
      return fail(std::string("element '") + detail::LogicalTypeName(f.element) + "' is not implemented");
  }
}

// Geometry predicates for a classified codec. Layouts that depend on the logical head width (grouped scales, packed
// 4-bit data, Hadamard rotation) require a known head_dim; head_dim <= 0 (unknown/symbolic) passes otherwise.
inline bool CheckKvSideCodecGeometry(const KvSideCodecInfo& c, int64_t head_dim, std::string& reason) {
  if (head_dim <= 0) {
    if (c.rotate_hadamard || c.kind == KvSideCodecKind::kInt8G64Fp16 || c.kind == KvSideCodecKind::kNvfp4G16Fp8 ||
        KvSideCodecStorageType(c.kind) == kDataTypeUint8) {
      reason =
          "this format's cache or scale layout depends on the head width, which could not be derived from the "
          "node's attributes and query/key shapes";
      return false;
    }
    return true;
  }
  if (c.rotate_hadamard && (head_dim < 32 || head_dim > 256 || (head_dim & (head_dim - 1)) != 0)) {
    reason = "Hadamard rotation requires a power-of-2 head_dim in [32, 256], got " + std::to_string(head_dim);
    return false;
  }
  if (c.kind == KvSideCodecKind::kInt8G64Fp16 && head_dim % 64 != 0) {
    reason = "int8_g64 requires head_dim divisible by 64, got " + std::to_string(head_dim);
    return false;
  }
  if (c.kind == KvSideCodecKind::kNvfp4G16Fp8 && head_dim % 16 != 0) {
    reason = "nvfp4_g16 requires head_dim divisible by 16, got " + std::to_string(head_dim);
    return false;
  }
  return true;
}

// True when a k_cache_format / v_cache_format attribute value is empty or describes a native (unquantized,
// unrotated) cache. EPs that implement only native caches use it to reject runtime formats explicitly.
inline bool IsNativeKvFormatSpec(std::string_view spec, std::string& reason) {
  if (detail::TrimSv(spec).empty()) return true;
  KvFormat f;
  if (!ParseKvFormat(spec, f, reason)) return false;
  if (f.IsAuto()) return true;
  if (f.encoding == KvEncoding::kNative && f.rotation == KvRotation::kNone &&
      f.scale.granularity == KvQuantGranularity::kNone) {
    return true;
  }
  reason = "only native fp16/bf16 KV caches are implemented";
  return false;
}

// Resolves the cache storage element type that one side's k_cache_dtype / v_cache_dtype and k_cache_format /
// v_cache_format attributes require (kDataTypeUndefined when both are empty or auto). Kernels compare it with the
// bound cache tensor, so a dtype attribute that disagrees with the format or the cache fails instead of being
// ignored. dtype uses the contrib KVCacheDataType spelling (float16, bfloat16, int8, float8e4m3fn, int4,
// float4e2m1); a nonempty dtype must name the format's element type.
inline bool ResolveKvCacheStorageType(std::string_view dtype, std::string_view format_spec, int32_t& storage_type,
                                      std::string& err) {
  storage_type = kDataTypeUndefined;
  KvFormat fmt;
  if (!detail::TrimSv(format_spec).empty() && !ParseKvFormat(format_spec, fmt, err)) return false;
  if (!fmt.IsAuto()) storage_type = fmt.StorageDataType(kDataTypeUndefined);

  const std::string d = detail::ToLowerCopy(detail::TrimSv(dtype));
  if (d.empty()) return true;
  static constexpr std::pair<std::string_view, KvLogicalType> kNames[] = {
      {"float16", KvLogicalType::kFloat16}, {"bfloat16", KvLogicalType::kBFloat16}, {"int8", KvLogicalType::kInt8}, {"float8e4m3fn", KvLogicalType::kFloat8E4M3FN}, {"int4", KvLogicalType::kInt4}, {"float4e2m1", KvLogicalType::kFloat4E2M1}};
  KvLogicalType logical = KvLogicalType::kDefault;
  for (const auto& [name, type] : kNames) {
    if (d == name) logical = type;
  }
  if (logical == KvLogicalType::kDefault) {
    err = "unknown cache dtype '" + d + "'";
    return false;
  }
  if (!fmt.IsAuto()) {
    if (fmt.element != logical) {
      err = "cache dtype '" + d + "' does not match cache format '" + KvFormatToString(fmt) + "'";
      return false;
    }
    return true;
  }
  KvFormat implied;
  implied.encoding = (logical == KvLogicalType::kFloat16 || logical == KvLogicalType::kBFloat16)
                         ? KvEncoding::kNative
                         : KvEncoding::kScalarLinear;
  implied.element = logical;
  storage_type = implied.StorageDataType(kDataTypeUndefined);
  return true;
}

// ---- Named presets ------------------------------------------------------------
//
// Preset names never collide with shorthand dtype words, so "int8" / "fp8" / "nvfp4" always mean the
// same shorthand format whether used as a preset, a per-side format, or a per-layer override.
// "bf16" and "fp16" are symmetric (identical to the shorthand).

inline bool ResolveKvPreset(std::string_view preset_name, KvCacheFormatPair& out) {
  const std::string p = detail::ToLowerCopy(detail::TrimSv(preset_name));
  out = KvCacheFormatPair{};

  if (p.empty() || p == "auto") {
    return true;
  }
  if (p == "bf16" || p == "bfloat16") {
    out.k.encoding = KvEncoding::kNative;
    out.k.element = KvLogicalType::kBFloat16;
    out.k.bits_per_value = 16;
    out.v = out.k;
    return true;
  }
  if (p == "fp16" || p == "float16") {
    out.k.encoding = KvEncoding::kNative;
    out.k.element = KvLogicalType::kFloat16;
    out.k.bits_per_value = 16;
    out.v = out.k;
    return true;
  }
  if (p == "int8_g64") {
    // int8_g64: rotated K, non-rotated V, int8 codes, fp16 group-64 scales.
    out.k.encoding = KvEncoding::kScalarLinear;
    out.k.element = KvLogicalType::kInt8;
    out.k.bits_per_value = 8;
    out.k.rotation = KvRotation::kHadamardHeadDim;
    out.k.scale.granularity = KvQuantGranularity::kPerGroup;
    out.k.scale.group_size = 64;
    out.k.scale.type = kDataTypeFloat16;
    out.v = out.k;
    out.v.rotation = KvRotation::kNone;
    return true;
  }
  if (p == "fp8_token_head") {
    // fp8_token_head: rotated K, non-rotated V, fp8e4m3fn codes, one fp16 scale per (token, kv_head).
    out.k.encoding = KvEncoding::kScalarLinear;
    out.k.element = KvLogicalType::kFloat8E4M3FN;
    out.k.bits_per_value = 8;
    out.k.rotation = KvRotation::kHadamardHeadDim;
    out.k.scale.granularity = KvQuantGranularity::kPerTokenHead;
    out.k.scale.type = kDataTypeFloat16;
    out.v = out.k;
    out.v.rotation = KvRotation::kNone;
    return true;
  }
  if (p == "nvfp4_g16") {
    // nvfp4_g16: rotated K and V, fp4e2m1 codes, fp8e4m3 group-16 scales (no global scale).
    out.k.encoding = KvEncoding::kScalarLinear;
    out.k.element = KvLogicalType::kFloat4E2M1;
    out.k.bits_per_value = 4;
    out.k.rotation = KvRotation::kHadamardHeadDim;
    out.k.scale.granularity = KvQuantGranularity::kPerGroup;
    out.k.scale.group_size = 16;
    out.k.scale.type = kDataTypeFloat8E4M3FN;
    out.k.scale.global_scale = false;
    out.v = out.k;
    return true;
  }
  if (p == "k8v4" || p == "fp8k_nvfp4v") {
    // k8v4: rotated FP8 K (fp16 scale per token-head) + rotated NVFP4 V (g16 fp8 scale).
    KvCacheFormatPair fp8_p, nvfp4_p;
    ResolveKvPreset("fp8_token_head", fp8_p);
    ResolveKvPreset("nvfp4_g16", nvfp4_p);
    out.k = fp8_p.k;
    out.v = nvfp4_p.v;
    return true;
  }
  if (p == "fp8_tensor") {
    out.k.encoding = KvEncoding::kScalarLinear;
    out.k.element = KvLogicalType::kFloat8E4M3FN;
    out.k.bits_per_value = 8;
    out.k.scale.granularity = KvQuantGranularity::kPerTensor;
    out.k.scale.type = kDataTypeFloat;
    out.v = out.k;
    return true;
  }
  return false;
}

inline std::string KvFormatPairToString(const KvCacheFormatPair& pair) {
  std::ostringstream os;
  os << "k=" << KvFormatToString(pair.k) << "|v=" << KvFormatToString(pair.v);
  return os.str();
}

// Parses a named preset, "k=<spec>|v=<spec>", "<k_spec>/<v_spec>", or one spec applied to both sides. A pair names
// each side exactly once and nonempty ("auto" keeps a side), so a typo such as "k=fp16|k=bf16" or "fp16/" fails
// instead of leaving a side on auto.
inline bool ParseKvFormatPair(std::string_view spec, KvCacheFormatPair& out, std::string& err) {
  out = KvCacheFormatPair{};
  spec = detail::TrimSv(spec);
  if (spec.empty()) return true;

  const auto parse_side = [&](std::string_view side_spec, const char* side, KvFormat& dst) {
    side_spec = detail::TrimSv(side_spec);
    if (side_spec.empty()) {
      err = std::string("Empty ") + side + " format in KV pair '" + std::string(spec) + "'; use 'auto' to keep it";
      return false;
    }
    return ParseKvFormat(side_spec, dst, err);
  };

  if (spec.find('|') != std::string_view::npos) {
    // At least two segments, each a distinct side: exactly one k= and one v=.
    bool has_k = false;
    bool has_v = false;
    for (const auto raw : detail::SplitSv(spec, '|')) {
      const auto p = detail::TrimSv(raw);
      const bool is_k = p.rfind("k=", 0) == 0;
      if (!is_k && p.rfind("v=", 0) != 0) {
        err = "Unknown KV pair segment: '" + std::string(p) + "'";
        return false;
      }
      bool& seen = is_k ? has_k : has_v;
      if (seen) {
        err = std::string("Duplicate '") + (is_k ? "k" : "v") + "=' in KV pair '" + std::string(spec) + "'";
        return false;
      }
      seen = true;
      if (!parse_side(p.substr(2), is_k ? "key" : "value", is_k ? out.k : out.v)) return false;
    }
    return true;
  }

  if (const size_t slash = spec.find('/'); slash != std::string_view::npos) {
    return parse_side(spec.substr(0, slash), "key", out.k) && parse_side(spec.substr(slash + 1), "value", out.v);
  }

  if (ResolveKvPreset(spec, out)) {
    return true;
  }

  // Fallback: single side spec applied symmetrically to both K and V.
  if (!ParseKvFormat(spec, out.k, err)) return false;
  out.v = out.k;
  return true;
}

}  // namespace kv_cache
}  // namespace onnxruntime
