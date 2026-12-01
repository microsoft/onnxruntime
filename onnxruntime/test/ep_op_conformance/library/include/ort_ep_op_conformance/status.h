// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Public header of the EP op conformance library: error handling.
//
// The library reports errors as values rather than exceptions, so it also builds and runs with C++ exceptions
// disabled. Functions that can fail return Status, or Result<T> when they also produce a value.

#pragma once

#include <optional>
#include <string>
#include <utility>

namespace ort_ep_op_conformance {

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

  bool ok() const { return ok_; }
  const std::string& message() const { return message_; }

 private:
  bool ok_ = true;
  std::string message_;
};

// A value, or the error that prevented producing it.
template <typename T>
class Result {
 public:
  Result(T value) : value_(std::move(value)) {}  // NOLINT(google-explicit-constructor)

  Result(Status status)  // NOLINT(google-explicit-constructor)
      : status_(status.ok() ? Status::Error("Result created from an OK status without a value") : std::move(status)) {}

  bool ok() const { return value_.has_value(); }
  const Status& status() const { return status_; }
  T& value() { return *value_; }
  const T& value() const { return *value_; }

 private:
  Status status_;
  std::optional<T> value_;
};

// Returns the Status produced by expression from the enclosing function if it is an error.
#define EP_OP_CONFORMANCE_RETURN_IF_ERROR(expression) \
  do {                                                \
    auto _status = (expression);                      \
    if (!_status.ok()) {                              \
      return _status;                                 \
    }                                                 \
  } while (0)

}  // namespace ort_ep_op_conformance
