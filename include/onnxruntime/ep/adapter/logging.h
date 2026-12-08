// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#if !defined(ORT_EP_API_ADAPTER_HEADER_INCLUDED)
#error "This header should not be included directly. Include ep/adapters.h instead."
#endif

#include <atomic>

#include "core/common/logging/logging.h"
#include "core/common/path_string.h"

namespace onnxruntime {
namespace ep {
namespace adapter {

struct Logger {
  // A null `logger` creates a logger that discards all messages.
  Logger(const OrtLogger* logger)
      : logger_{logger != nullptr ? Ort::Logger{logger} : Ort::Logger{nullptr}}, enabled_{logger != nullptr} {}

  bool OutputIsEnabled(logging::Severity severity, logging::DataType /* data_type */) const noexcept {
    return enabled_ && ((OrtLoggingLevel)severity >= logger_.GetLoggingSeverityLevel());
  }

  void Log(logging::Severity severity,
           const char* file_path,
           int line_number,
           const char* func_name,
           const char* message) const noexcept {
    if (!enabled_) {
      return;
    }

    auto path_string = onnxruntime::ToPathString(file_path);
    logger_.LogMessage((OrtLoggingLevel)severity,
                       path_string.c_str(),
                       line_number,
                       func_name,
                       message);
  }

 private:
  Ort::Logger logger_;
  bool enabled_;
};

class LoggingManager final {
 public:
  static bool HasDefaultLogger() { return nullptr != instance_.load(std::memory_order_acquire); }
  static const Logger& DefaultLogger() { return *instance_.load(std::memory_order_acquire); }

  // Sets the default logger. A previous default logger is not destroyed, because other threads may still be using it.
  static void CreateDefaultLogger(const OrtLogger* logger) {
    instance_.store(new Logger(logger), std::memory_order_release);
  }

  // Sets the default logger to `logger`, which the caller owns and must keep alive while other threads may use it.
  static void SetDefaultLogger(const Logger* logger) noexcept {
    instance_.store(logger, std::memory_order_release);
  }

  // Destroys the default logger. The caller must ensure that no other thread is using it.
  static void DestroyDefaultLogger() {
    delete instance_.exchange(nullptr, std::memory_order_acq_rel);
  }

 private:
  inline static std::atomic<const Logger*> instance_{nullptr};
};

namespace detail {
struct LoggerCapture {
  LoggerCapture(const Logger& logger,
                logging::Severity severity,
                const char* category,
                logging::DataType dataType,
                const CodeLocation& location) : logger_{logger},
                                                severity_{severity},
                                                category_{category},
                                                data_type_{dataType},
                                                location_{location} {}

  ~LoggerCapture() {
    logger_.Log(severity_, location_.file_and_path.c_str(), location_.line_num,
                location_.function.c_str(), stream_.str().c_str());
  }

  std::ostream& Stream() noexcept {
    return stream_;
  }

  const Logger& logger_;
  logging::Severity severity_;
  const char* category_;
  logging::DataType data_type_;
  const CodeLocation& location_;
  std::ostringstream stream_;
};

// Helper functions to dispatch to the correct Capture type based on logger type
inline ::onnxruntime::logging::Capture CreateMessageCapture(
    const ::onnxruntime::logging::Logger& logger,
    ::onnxruntime::logging::Severity severity,
    const char* category,
    ::onnxruntime::logging::DataType datatype,
    const CodeLocation& location) {
  return ::onnxruntime::logging::Capture(logger, severity, category, datatype, location);
}

inline detail::LoggerCapture CreateMessageCapture(
    const Logger& logger,
    ::onnxruntime::logging::Severity severity,
    const char* category,
    ::onnxruntime::logging::DataType datatype,
    const CodeLocation& location) {
  return detail::LoggerCapture(logger, severity, category, datatype, location);
}

}  // namespace detail
}  // namespace adapter
}  // namespace ep
}  // namespace onnxruntime

// Undefine and redefine logging macros
#undef LOGS_DEFAULT_CATEGORY
#define LOGS_DEFAULT_CATEGORY(severity, category) \
  LOGS_CATEGORY(::onnxruntime::ep::adapter::LoggingManager::DefaultLogger(), severity, category)

#undef CREATE_MESSAGE
#define CREATE_MESSAGE(logger, severity, category, datatype) \
  ::onnxruntime::ep::adapter::detail::CreateMessageCapture(logger, ::onnxruntime::logging::Severity::k##severity, category, datatype, ORT_WHERE)
