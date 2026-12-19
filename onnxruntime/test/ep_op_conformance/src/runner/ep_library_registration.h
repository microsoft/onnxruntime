// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <string>
#include <utility>

#include <onnxruntime_cxx_api.h>

namespace ort_ep_op_conformance {

// Registers an EP library with an Ort::Env in the constructor and unregisters it in the destructor, or earlier with
// Unregister(). The instance must not outlive the Ort::Env.
class EpLibraryRegistration {
 public:
  EpLibraryRegistration(Ort::Env& env, std::string registration_name, const ORTCHAR_T* path)
      : env_(env), registration_name_(std::move(registration_name)) {
    // Last, and the only operation that can throw: if it fails, nothing is registered, and if it succeeds, the
    // destructor or Unregister() unregisters the library.
    env_.RegisterExecutionProviderLibrary(registration_name_.c_str(), path);
  }

  EpLibraryRegistration(const EpLibraryRegistration&) = delete;
  EpLibraryRegistration& operator=(const EpLibraryRegistration&) = delete;
  EpLibraryRegistration(EpLibraryRegistration&&) = delete;
  EpLibraryRegistration& operator=(EpLibraryRegistration&&) = delete;

  ~EpLibraryRegistration() {
    if (registered_) {
      // A destructor can't report the error.
      Ort::Status ignored{Ort::GetApi().UnregisterExecutionProviderLibrary(env_, registration_name_.c_str())};
    }
  }

  // Unregisters the library, if it is registered. Throws Ort::Exception on error.
  void Unregister() {
    if (registered_) {
      registered_ = false;
      env_.UnregisterExecutionProviderLibrary(registration_name_.c_str());
    }
  }

 private:
  Ort::Env& env_;
  std::string registration_name_;
  bool registered_{true};
};

}  // namespace ort_ep_op_conformance
