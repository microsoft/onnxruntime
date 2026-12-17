// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <filesystem>
#include <mutex>

#include "core/session/plugin_ep/ep_library.h"
#include "core/session/plugin_ep/ep_library_plugin_utils.h"

namespace onnxruntime {
/// <summary>
/// EpLibraryPlugin supports a dynamically loaded execution provider library that provides OrtEpFactory instances.
///
/// It handles load/unload of the library, and calls CreateEpFactories and ReleaseEpFactory in the library.
/// </summary>
class EpLibraryPlugin : public EpLibrary {
 public:
  // A borrowed handle must remain valid until Unload() completes.
  EpLibraryPlugin(const std::string& registration_name, std::filesystem::path library_path,
                  void* handle = nullptr, bool owns_handle = true)
      : registration_name_{registration_name},
        library_path_{std::move(library_path)},
        handle_{handle},
        owns_handle_{owns_handle} {
  }

  const char* RegistrationName() const override {
    return registration_name_.c_str();
  }

  const std::filesystem::path* LibraryPath() const override {
    return &library_path_;
  }

  Status Load() override;

  Status Unload() override;

  ORT_DISALLOW_COPY_AND_ASSIGNMENT(EpLibraryPlugin);

 private:
  size_t GetFactoryCount() const override {
    return factories_.size();
  }

  OrtEpFactory* GetFactory(size_t index) const override {
    return factories_[index].get();
  }

  std::mutex mutex_;
  const std::string registration_name_;
  const std::filesystem::path library_path_;
  void* handle_{};
  bool owns_handle_;
  std::vector<ep_library_plugin_utils::OrtEpFactoryUniquePtr> factories_{};
  CreateEpApiFactoriesFn create_fn_{nullptr};
  ReleaseEpApiFactoryFn release_fn_{nullptr};
};
}  // namespace onnxruntime
