// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <charconv>
#include <cmath>
#include <optional>
#include <string>
#include <system_error>
#include "core/providers/cuda/cuda_kernel.h"
#include "core/platform/env_var_utils.h"
#include "core/session/onnxruntime_session_options_config_keys.h"

namespace onnxruntime::contrib::cuda {

// An explicit configured value takes precedence over the environment.
inline std::string ResolveCudaSessionOptionText(const std::optional<std::string>& configured, const char* env,
                                                const std::string& default_text) {
  return configured.has_value() ? *configured : ParseEnvironmentVariableWithDefault<std::string>(env, default_text);
}

// Integer threshold: throws unless the result is an integer in [min_value, max_value].
inline int ResolveCudaSessionOption(const std::optional<std::string>& configured, const char* key, const char* env,
                                    int default_value, int min_value, int max_value) {
  const std::string value = ResolveCudaSessionOptionText(configured, env, std::to_string(default_value));
  int parsed = 0;
  const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
  ORT_ENFORCE(result.ec == std::errc{} && result.ptr == value.data() + value.size() &&
                  parsed >= min_value && parsed <= max_value,
              key, " (", env, ") must be an integer in [", min_value, ", ", max_value, "], got '", value, "'.");
  return parsed;
}

inline float ResolveCudaSessionOption(const std::optional<std::string>& configured, const char* key, const char* env,
                                      float default_value, float min_value, float max_value) {
  const auto value = configured.has_value() ? configured : ParseEnvironmentVariable<std::string>(env);
  if (!value.has_value()) {
    return default_value;
  }
  float parsed = 0.0f;
  const auto result = std::from_chars(value->data(), value->data() + value->size(), parsed);
  ORT_ENFORCE(result.ec == std::errc{} && result.ptr == value->data() + value->size() &&
                  std::isfinite(parsed) && parsed >= min_value && parsed <= max_value,
              key, " (", env, ") must be a finite number in [", min_value, ", ", max_value, "], got '", *value, "'.");
  return parsed;
}

// 0/1 switch: throws unless the result is exactly "0" or "1" (an integer parse would also take "00", "01" or "-0").
inline bool ResolveCudaSessionSwitch(const std::optional<std::string>& configured, const char* key, const char* env,
                                     bool default_value) {
  const std::string value = ResolveCudaSessionOptionText(configured, env, default_value ? "1" : "0");
  ORT_ENFORCE(value == "0" || value == "1", key, " (", env, ") must be exactly \"0\" or \"1\", got '", value, "'.");
  return value == "1";
}

// Call only from kernel construction. Explicit session configuration takes precedence over the environment.
inline int ReadCudaSessionOption(const OpKernelInfo& info, const char* key, const char* env,
                                 int default_value, int min_value, int max_value) {
  return ResolveCudaSessionOption(info.GetConfigOptions().GetConfigEntry(key), key, env, default_value, min_value,
                                  max_value);
}

inline float ReadCudaSessionOption(const OpKernelInfo& info, const char* key, const char* env,
                                   float default_value, float min_value, float max_value) {
  return ResolveCudaSessionOption(info.GetConfigOptions().GetConfigEntry(key), key, env, default_value, min_value,
                                  max_value);
}

inline bool ReadCudaSessionSwitch(const OpKernelInfo& info, const char* key, const char* env, bool default_value) {
  return ResolveCudaSessionSwitch(info.GetConfigOptions().GetConfigEntry(key), key, env, default_value);
}

inline int ConfigureKvBlockStore(const OpKernelInfo& info, onnxruntime::cuda::KvBlockStore* store) {
  // An explicitly empty setting is malformed rather than unset, so it must not fall back to the environment.
  const auto hot_cache_tokens = info.GetConfigOptions().GetConfigEntry(onnxruntime::cuda::kKvStreamHotCacheTokensKey);
  ORT_ENFORCE(!hot_cache_tokens.has_value() || !hot_cache_tokens->empty(),
              onnxruntime::cuda::kKvStreamHotCacheTokensKey, " must not be empty.");
  if (store != nullptr && store->IsConfigured()) {
    return static_cast<int>(store->Config().hot_cache_tokens);
  }
  onnxruntime::cuda::KvBlockStoreConfig config;
  std::string error;
  // The log switch is debug-only, so any value other than "1" leaves it off rather than failing session creation.
  const bool env_log =
      ParseEnvironmentVariable<std::string>(onnxruntime::cuda::kKvStoreLogEnv).value_or(std::string{}) == "1";
  ORT_ENFORCE(onnxruntime::cuda::ParseKvBlockStoreConfig(
                  [&](const char* key) { return info.GetConfigOptions().GetConfigOrDefault(key, ""); },
                  config, error, env_log,
                  ParseEnvironmentVariableWithDefault<std::string>(onnxruntime::cuda::kKvStreamHotCacheTokensEnv,
                                                                   "")),
              error);
  if (store != nullptr) {
    store->Configure(config);
  }
  return static_cast<int>(config.hot_cache_tokens);
}

// For QMoE, which needs only the declared pinned host KV bytes. DynamicSparseAttention reads and validates the DSA
// hot-cache setting, so a model without it never depends on that setting.
inline void ConfigureKvBlockStoreHostPinnedBytes(const OpKernelInfo& info, onnxruntime::cuda::KvBlockStore* store) {
  uint64_t bytes = 0;
  std::string error;
  ORT_ENFORCE(onnxruntime::cuda::ParseKvStreamHostPinnedBytes(
                  [&](const char* key) { return info.GetConfigOptions().GetConfigOrDefault(key, ""); }, bytes, error),
              error);
  if (store != nullptr) {
    store->ConfigureHostPinnedBytes(bytes);
  }
}

}  // namespace onnxruntime::contrib::cuda
