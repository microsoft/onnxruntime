// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Public header of the EP op conformance library: error handling.
//
// The library reports errors as values rather than exceptions, so it also builds and runs with C++ exceptions
// disabled. Functions that can fail return Status, or Result<T> when they also produce a value.

#pragma once

#include <concepts>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

namespace ort_ep_op_conformance {

// TODO: Consider replacing Status and Result with C++23's std::expected once ORT requires C++23.

// Success, or an error with a message.
class Status {
 public:
  Status() = default;

  static Status Error(std::string message) {
    Status status;
    status.ok_ = false;
    status.message_ = std::move(message);
    return status;
  }

  bool IsOK() const { return ok_; }
  const std::string& Message() const { return message_; }

 private:
  bool ok_ = true;
  std::string message_;
};

// A value, or the error that prevented producing it.
template <typename T>
class Result {
 public:
  // From anything T can be constructed from, so that, for example, a function returning Result<std::unique_ptr<Base>>
  // can return a std::unique_ptr<Derived>.
  template <typename U>
    requires(std::constructible_from<T, U &&> && !std::same_as<std::remove_cvref_t<U>, Status> &&
             !std::same_as<std::remove_cvref_t<U>, Result>)
  Result(U&& value) : value_(std::in_place, std::forward<U>(value)) {}  // NOLINT(google-explicit-constructor)

  Result(Status status)  // NOLINT(google-explicit-constructor)
      : status_(status.IsOK() ? Status::Error("Result created from an OK status without a value") : std::move(status)) {}

  bool IsOK() const { return value_.has_value(); }
  const Status& GetStatus() const { return status_; }

  // Aborts if there is no value, which is a programming error.
  T& Value() {
    CheckHasValue();
    return *value_;
  }
  const T& Value() const {
    CheckHasValue();
    return *value_;
  }

 private:
  void CheckHasValue() const {
    if (!value_) {
      std::fprintf(stderr, "Result::Value() called on an error: %s\n", status_.Message().c_str());
      std::abort();
    }
  }

  Status status_;
  std::optional<T> value_;
};

// Returns the Status produced by expression from the enclosing function if it is an error.
#define EP_OP_CONFORMANCE_RETURN_IF_ERROR(expression) \
  do {                                                \
    auto _status = (expression);                      \
    if (!_status.IsOK()) {                            \
      return _status;                                 \
    }                                                 \
  } while (0)

}  // namespace ort_ep_op_conformance
