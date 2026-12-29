// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <mutex>
#include <utility>
#include "core/common/path_string.h"
#include "core/session/onnxruntime_c_api.h"

namespace onnxruntime {
struct Provider;

enum class ProviderLibraryPathType {
  Default,
  Absolute,
};

struct ProviderLibrary {
  ProviderLibrary(const ORTCHAR_T* filename, bool unload = true, ProviderLibraryPathType pathType = ProviderLibraryPathType::Default);
  ~ProviderLibrary();

  // Load(true) retains a library without GetProvider even on failure. The caller must unload
  // or transfer the handle in that case; the destructor does not unload the library.
  Status Load(bool retain_library_on_missing_get_provider = false);
  void* GetHandle() const { return handle_; }
  // Transfer ownership only for a plugin without GetProvider; bridges still need their handle for Shutdown().
  void* ReleaseHandle() { return std::exchange(handle_, nullptr); }
  Provider& Get();
  void Unload();

 private:
  std::mutex mutex_;
  // Keep a copy of the path so Load() can use it after the input string is destroyed,
  // including when reloading after Unload().
  const PathString filename_;
  bool unload_;
  const bool absolute_;
  bool initialized_{};
  Provider* provider_{};
  void* handle_{};

  ORT_DISALLOW_COPY_AND_ASSIGNMENT(ProviderLibrary);
};
}  // namespace onnxruntime
