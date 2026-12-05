// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

// Identifies what a generic host process (python, node, java, dotnet) is running so that telemetry
// can distinguish workloads that otherwise all report the interpreter as their application name.
//
// Privacy rules enforced here:
//  - Only the entry point is considered (script/jar/assembly basename, module or main-class name).
//    Script arguments, inline code (-c/-e payloads) and option values are never reported.
//  - A candidate is reported only if it has the shape expected for its kind and consists of a
//    conservative character set. Anything else is reported as kind "unknown" with no name, so an
//    unrecognized option followed by a separate value cannot leak that value.
//  - GUIDs and long hexadecimal identifiers are masked as "<id>".

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace onnxruntime {
namespace telemetry_detail {

inline constexpr size_t kMaxHostEntryPointNameBytes = 128;
inline constexpr size_t kMaxHostCommandLineTokenBytes = 4096;
// Bounds the number of argv tokens examined so pathological command lines stay cheap.
inline constexpr size_t kMaxHostCommandLineTokens = 256;

struct HostEntryPoint {
  std::string kind;  // empty when the host is not a recognized interpreter/VM
  std::string name;  // empty unless kind identifies a named entry point
};

enum class HostFamily { kNone,
                        kPython,
                        kNode,
                        kJava,
                        kDotnet };

namespace entry_point_internal {

inline char AsciiLower(char c) {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool IsAsciiDigit(char c) { return c >= '0' && c <= '9'; }

inline bool IsAsciiAlpha(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

inline bool IsHexDigit(char c) {
  return IsAsciiDigit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline std::string ToLowerAscii(std::string_view value) {
  std::string result(value);
  for (char& c : result) {
    c = AsciiLower(c);
  }
  return result;
}

inline bool EndsWithIgnoreCase(std::string_view value, std::string_view suffix) {
  if (value.size() < suffix.size()) {
    return false;
  }
  const std::string_view tail = value.substr(value.size() - suffix.size());
  for (size_t i = 0; i < suffix.size(); ++i) {
    if (AsciiLower(tail[i]) != AsciiLower(suffix[i])) {
      return false;
    }
  }
  return true;
}

inline std::string_view BaseName(std::string_view path) {
  const size_t separator = path.find_last_of("/\\");
  return separator == std::string_view::npos ? path : path.substr(separator + 1);
}

inline bool HasPathSeparator(std::string_view value) {
  return value.find_first_of("/\\") != std::string_view::npos;
}

inline std::string_view StripSuffixIgnoreCase(std::string_view value, std::string_view suffix) {
  return EndsWithIgnoreCase(value, suffix) ? value.substr(0, value.size() - suffix.size()) : value;
}

// identifier(.identifier)* where identifier = [A-Za-z_$][A-Za-z0-9_$]*.
inline bool IsDottedIdentifier(std::string_view value, bool allow_dollar) {
  if (value.empty()) {
    return false;
  }
  bool at_start = true;
  for (char c : value) {
    if (c == '.') {
      if (at_start) {
        return false;
      }
      at_start = true;
      continue;
    }
    const bool identifier_start = IsAsciiAlpha(c) || c == '_' || (allow_dollar && c == '$');
    if (!(identifier_start || (!at_start && IsAsciiDigit(c)))) {
      return false;
    }
    at_start = false;
  }
  return !at_start;
}

inline bool IsAllowedNameCharacter(char c) {
  return IsAsciiAlpha(c) || IsAsciiDigit(c) || c == '.' || c == '_' || c == '-' || c == '+' || c == '@' ||
         c == '$';
}

inline bool IsGuidAt(std::string_view value, size_t offset) {
  static constexpr std::array<size_t, 5> kGroups{8, 4, 4, 4, 12};
  size_t position = offset;
  for (size_t group = 0; group < kGroups.size(); ++group) {
    for (size_t i = 0; i < kGroups[group]; ++i, ++position) {
      if (position >= value.size() || !IsHexDigit(value[position])) {
        return false;
      }
    }
    if (group + 1 < kGroups.size()) {
      if (position >= value.size() || value[position] != '-') {
        return false;
      }
      ++position;
    }
  }
  return true;
}

// Masks GUIDs and runs of 8+ hexadecimal characters that contain at least one digit, which are
// typically generated identifiers (hashes, temp names, run IDs) rather than application names.
inline std::string MaskGeneratedIdentifiers(std::string_view value) {
  static constexpr size_t kGuidLength = 36;
  static constexpr size_t kMinHexRun = 8;
  std::string result;
  result.reserve(value.size());
  size_t i = 0;
  while (i < value.size()) {
    if (IsGuidAt(value, i)) {
      result += "<id>";
      i += kGuidLength;
      continue;
    }
    if (IsAsciiAlpha(value[i]) || IsAsciiDigit(value[i])) {
      size_t end = i;
      while (end < value.size() && (IsAsciiAlpha(value[end]) || IsAsciiDigit(value[end]))) {
        ++end;
      }
      const std::string_view run = value.substr(i, end - i);
      bool all_hex = true;
      bool has_digit = false;
      for (char c : run) {
        all_hex = all_hex && IsHexDigit(c);
        has_digit = has_digit || IsAsciiDigit(c);
      }
      if (run.size() >= kMinHexRun && all_hex && has_digit) {
        result += "<id>";
      } else {
        result.append(run);
      }
      i = end;
      continue;
    }
    result.push_back(value[i]);
    ++i;
  }
  return result;
}

// Returns the reportable form of a candidate name, or nullopt when it must not be reported.
inline std::optional<std::string> SanitizeName(std::string_view value) {
  if (value.empty() || value.size() > kMaxHostEntryPointNameBytes) {
    return std::nullopt;
  }
  for (char c : value) {
    if (!IsAllowedNameCharacter(c)) {
      return std::nullopt;
    }
  }
  return MaskGeneratedIdentifiers(value);
}

inline bool MatchesPythonExecutable(std::string_view name) {
  // python, python3, python3.12, python3.13t, python3.7m, python3.12.real, python_d, pythonw
  constexpr std::string_view kPrefix = "python";
  if (name.substr(0, kPrefix.size()) != kPrefix) {
    return false;
  }
  std::string_view rest = name.substr(kPrefix.size());
  size_t i = 0;
  while (i < rest.size() && (IsAsciiDigit(rest[i]) || rest[i] == '.') &&
         rest.substr(i, 5) != ".real") {
    ++i;
  }
  rest.remove_prefix(i);
  for (std::string_view optional_suffix : {std::string_view("t"), std::string_view("m"), std::string_view("_d"),
                                           std::string_view(".real"), std::string_view("w")}) {
    if (rest.substr(0, optional_suffix.size()) == optional_suffix) {
      rest.remove_prefix(optional_suffix.size());
    }
  }
  return rest.empty();
}

}  // namespace entry_point_internal

inline HostFamily ClassifyHostFamily(std::string_view process_name) {
  using namespace entry_point_internal;
  std::string name = ToLowerAscii(BaseName(process_name));
  if (EndsWithIgnoreCase(name, ".exe")) {
    name.resize(name.size() - 4);
  }
  if (MatchesPythonExecutable(name)) {
    return HostFamily::kPython;
  }
  if (name == "node" || name == "nodejs") {
    return HostFamily::kNode;
  }
  if (name == "java" || name == "javaw") {
    return HostFamily::kJava;
  }
  if (name == "dotnet") {
    return HostFamily::kDotnet;
  }
  return HostFamily::kNone;
}

// Incrementally consumes argv[1..] of a recognized host. Feed tokens until Done() is true, then
// call Finish(). Tokens longer than kMaxHostCommandLineTokenBytes must be passed as oversized.
class HostEntryPointParser {
 public:
  explicit HostEntryPointParser(HostFamily family) : family_(family) {}

  bool Done() const { return done_; }

  void Consume(std::string_view token, bool oversized = false) {
    if (done_ || family_ == HostFamily::kNone) {
      done_ = true;
      return;
    }
    if (++tokens_seen_ > kMaxHostCommandLineTokens) {
      if (awaiting_inline_marker_) {
        SetResult("inline");
      } else {
        SetUnknown();
      }
      return;
    }
    if (oversized) {
      // An oversized option value can be skipped safely; an oversized entry point cannot be reported.
      if (skip_next_) {
        skip_next_ = false;
        return;
      }
      if (awaiting_inline_marker_) {
        return;
      }
      SetUnknown();
      return;
    }
    switch (family_) {
      case HostFamily::kPython:
        ConsumePython(token);
        break;
      case HostFamily::kNode:
        ConsumeNode(token);
        break;
      case HostFamily::kJava:
        ConsumeJava(token);
        break;
      case HostFamily::kDotnet:
        ConsumeDotnet(token);
        break;
      case HostFamily::kNone:
        break;
    }
  }

  HostEntryPoint Finish() {
    if (family_ == HostFamily::kNone) {
      return {};
    }
    if (!done_) {
      if (awaiting_inline_marker_) {
        result_ = {"inline", {}};
      } else if (skip_next_ || pending_value_kind_ != PendingValue::kNone || unrecognized_positionals_ > 0) {
        result_ = {"unknown", {}};
      } else if (family_ == HostFamily::kPython || family_ == HostFamily::kNode) {
        result_ = {"interactive", {}};
      } else {
        result_ = {"unknown", {}};
      }
      done_ = true;
    }
    return result_;
  }

 private:
  enum class PendingValue { kNone,
                            kPythonModule,
                            kJavaJar,
                            kJavaModule };

  void SetResult(std::string kind, std::string name = {}) {
    result_ = {std::move(kind), std::move(name)};
    done_ = true;
  }

  void SetUnknown() { SetResult("unknown"); }

  void SetNamed(std::string_view kind, std::string_view candidate) {
    if (auto name = entry_point_internal::SanitizeName(candidate)) {
      SetResult(std::string(kind), std::move(*name));
    } else {
      SetUnknown();
    }
  }

  void ConsumePython(std::string_view token) {
    using namespace entry_point_internal;
    if (awaiting_inline_marker_) {
      // multiprocessing spawn children run `python -c "<bootstrap>" --multiprocessing-fork ...`.
      if (token == "--multiprocessing-fork") {
        SetResult("multiprocessing");
      }
      return;
    }
    if (skip_next_) {
      skip_next_ = false;
      return;
    }
    if (pending_value_kind_ == PendingValue::kPythonModule) {
      pending_value_kind_ = PendingValue::kNone;
      SetPythonModule(token);
      return;
    }
    if (options_ended_ || token.empty() || token[0] != '-') {
      SetPythonScript(token);
      return;
    }
    if (token == "-") {
      SetResult("stdin");
      return;
    }
    if (token == "--") {
      options_ended_ = true;
      return;
    }
    if (token.substr(0, 2) == "--") {
      if (token == "--check-hash-based-pycs") {
        skip_next_ = true;
      }
      return;
    }
    // Short options may be combined (-uBm module); c, m, W and X take a value.
    for (size_t i = 1; i < token.size(); ++i) {
      const char option = token[i];
      if (option == 'c' || option == 'm' || option == 'W' || option == 'X') {
        const std::string_view joined_value = token.substr(i + 1);
        if (option == 'c') {
          awaiting_inline_marker_ = true;
          if (joined_value.find("multiprocessing") != std::string_view::npos) {
            SetResult("multiprocessing");
          }
          return;
        }
        if (option == 'm') {
          if (joined_value.empty()) {
            pending_value_kind_ = PendingValue::kPythonModule;
          } else {
            SetPythonModule(joined_value);
          }
          return;
        }
        skip_next_ = joined_value.empty();
        return;
      }
    }
  }

  void SetPythonModule(std::string_view module) {
    if (entry_point_internal::IsDottedIdentifier(module, false)) {
      SetNamed("module", module);
    } else {
      SetUnknown();
    }
  }

  void SetPythonScript(std::string_view token) {
    using namespace entry_point_internal;
    if (token.empty() || token.find('=') != std::string_view::npos) {
      SetUnknown();
      return;
    }
    std::string_view name = BaseName(token);
    // Windows console-script launchers: uvicorn.exe (distlib) or uvicorn-script.py (setuptools).
    name = StripSuffixIgnoreCase(name, ".exe");
    if (EndsWithIgnoreCase(name, "-script.py")) {
      name = name.substr(0, name.size() - 10);
    } else if (EndsWithIgnoreCase(name, "-script.pyw")) {
      name = name.substr(0, name.size() - 11);
    }
    SetNamed("script", name);
  }

  void ConsumeNode(std::string_view token) {
    using namespace entry_point_internal;
    if (skip_next_) {
      skip_next_ = false;
      return;
    }
    if (options_ended_ || token.empty() || token[0] != '-') {
      if (!options_ended_ && token == "inspect" && !inspect_seen_) {
        inspect_seen_ = true;
        return;
      }
      const std::string_view name = BaseName(token);
      const bool script_shaped =
          HasPathSeparator(token) || EndsWithIgnoreCase(name, ".js") || EndsWithIgnoreCase(name, ".mjs") ||
          EndsWithIgnoreCase(name, ".cjs") || EndsWithIgnoreCase(name, ".ts") ||
          EndsWithIgnoreCase(name, ".mts") || EndsWithIgnoreCase(name, ".cts");
      if (script_shaped) {
        SetNamed("script", name);
        return;
      }
      // Possibly the separate value of an option we do not know; never report it.
      if (++unrecognized_positionals_ > 4) {
        SetUnknown();
      }
      return;
    }
    if (token == "-") {
      SetResult("stdin");
      return;
    }
    if (token == "--") {
      options_ended_ = true;
      return;
    }
    if (token == "--test") {
      SetResult("command", "test");
      return;
    }
    static constexpr std::array<std::string_view, 4> kInlineOptions{"-e", "--eval", "-p", "--print"};
    for (std::string_view option : kInlineOptions) {
      if (token == option || (token.substr(0, option.size()) == option && token.size() > option.size() &&
                              token[option.size()] == '=')) {
        SetResult("inline");
        return;
      }
    }
    if (token.find('=') != std::string_view::npos) {
      return;
    }
    static constexpr std::array<std::string_view, 15> kOptionsWithValue{
        "-r", "--require", "--import", "--loader", "--experimental-loader", "-C", "--conditions",
        "--input-type", "--inspect-port", "--debug-port", "--title", "--env-file", "--openssl-config",
        "--max-old-space-size", "--stack-size"};
    for (std::string_view option : kOptionsWithValue) {
      if (token == option) {
        skip_next_ = true;
        return;
      }
    }
  }

  void ConsumeJava(std::string_view token) {
    using namespace entry_point_internal;
    if (skip_next_) {
      skip_next_ = false;
      return;
    }
    if (pending_value_kind_ == PendingValue::kJavaJar) {
      pending_value_kind_ = PendingValue::kNone;
      const std::string_view name = BaseName(token);
      if (EndsWithIgnoreCase(name, ".jar") || EndsWithIgnoreCase(name, ".war")) {
        SetNamed("jar", name);
      } else {
        SetUnknown();
      }
      return;
    }
    if (pending_value_kind_ == PendingValue::kJavaModule) {
      pending_value_kind_ = PendingValue::kNone;
      SetJavaModule(token);
      return;
    }
    if (token.empty()) {
      SetUnknown();
      return;
    }
    if (token[0] == '@') {
      SetUnknown();  // @argfile: the entry point is not on the command line.
      return;
    }
    if (token[0] != '-') {
      if (IsDottedIdentifier(token, true)) {
        SetNamed("class", token);
      } else {
        SetUnknown();
      }
      return;
    }
    if (token == "-jar") {
      pending_value_kind_ = PendingValue::kJavaJar;
      return;
    }
    if (token == "-m" || token == "--module") {
      pending_value_kind_ = PendingValue::kJavaModule;
      return;
    }
    if (token.substr(0, 9) == "--module=") {
      SetJavaModule(token.substr(9));
      return;
    }
    // Options the java launcher accepts with a separate value (java.c IsWhiteSpaceOption).
    static constexpr std::array<std::string_view, 15> kOptionsWithValue{
        "-cp", "-classpath", "--class-path", "-p", "--module-path", "--upgrade-module-path",
        "--add-modules", "--enable-native-access", "--limit-modules", "--add-exports", "--add-opens",
        "--add-reads", "--patch-module", "--source", "--describe-module"};
    for (std::string_view option : kOptionsWithValue) {
      if (token == option) {
        skip_next_ = true;
        return;
      }
    }
    if (token == "-d") {
      skip_next_ = true;
    }
  }

  void SetJavaModule(std::string_view value) {
    const size_t slash = value.find('/');
    const std::string_view module = slash == std::string_view::npos ? value : value.substr(0, slash);
    const std::string_view main_class = slash == std::string_view::npos ? std::string_view{} : value.substr(slash + 1);
    const std::string_view name = main_class.empty() ? module : main_class;
    if (entry_point_internal::IsDottedIdentifier(module, false) &&
        entry_point_internal::IsDottedIdentifier(name, true)) {
      SetNamed("module", name);
    } else {
      SetUnknown();
    }
  }

  void ConsumeDotnet(std::string_view token) {
    using namespace entry_point_internal;
    if (skip_next_) {
      skip_next_ = false;
      return;
    }
    if (token.empty()) {
      SetUnknown();
      return;
    }
    if (token[0] == '-') {
      static constexpr std::array<std::string_view, 7> kHostOptionsWithValue{
          "--additionalprobingpath", "--additional-deps", "--depsfile", "--runtimeconfig",
          "--fx-version", "--roll-forward", "--roll-forward-on-no-candidate-fx"};
      for (std::string_view option : kHostOptionsWithValue) {
        if (token == option) {
          skip_next_ = true;
          return;
        }
      }
      return;
    }
    if (!dotnet_exec_seen_ && token == "exec") {
      dotnet_exec_seen_ = true;
      return;
    }
    const std::string_view name = BaseName(token);
    if (EndsWithIgnoreCase(name, ".dll") || EndsWithIgnoreCase(name, ".exe")) {
      SetNamed("assembly", name.substr(0, name.size() - 4));
      return;
    }
    static constexpr std::array<std::string_view, 5> kSdkCommands{"run", "test", "watch", "fsi", "vstest"};
    for (std::string_view command : kSdkCommands) {
      if (!dotnet_exec_seen_ && token == command) {
        SetResult("command", std::string(command));
        return;
      }
    }
    SetUnknown();
  }

  HostFamily family_;
  HostEntryPoint result_;
  PendingValue pending_value_kind_ = PendingValue::kNone;
  size_t tokens_seen_ = 0;
  size_t unrecognized_positionals_ = 0;
  bool done_ = false;
  bool skip_next_ = false;
  bool options_ended_ = false;
  bool awaiting_inline_marker_ = false;
  bool inspect_seen_ = false;
  bool dotnet_exec_seen_ = false;
};

// Splits NUL-separated data (such as /proc/self/cmdline) delivered in arbitrary chunks without
// buffering more than one bounded token. The callback receives (token, oversized) and returns false
// to stop. Oversized tokens are delivered empty with oversized == true.
class NulSeparatedTokenizer {
 public:
  template <typename Callback>
  bool Feed(std::string_view chunk, Callback&& callback) {
    for (char c : chunk) {
      if (stopped_) {
        return false;
      }
      if (c == '\0') {
        Emit(callback);
        continue;
      }
      if (token_.size() < kMaxHostCommandLineTokenBytes) {
        token_.push_back(c);
      } else {
        oversized_ = true;
      }
    }
    return !stopped_;
  }

  template <typename Callback>
  void Finish(Callback&& callback) {
    if (!stopped_ && (!token_.empty() || oversized_)) {
      Emit(callback);
    }
  }

 private:
  template <typename Callback>
  void Emit(Callback& callback) {
    if (oversized_) {
      token_.clear();
    }
    stopped_ = !callback(std::string_view(token_), oversized_);
    token_.clear();
    oversized_ = false;
  }

  std::string token_;
  bool oversized_ = false;
  bool stopped_ = false;
};

// Splits a Windows command line using the CommandLineToArgvW/MSVC CRT rules: the program name ends
// at the first unquoted whitespace and has no escapes; later arguments honor 2n backslashes + quote
// and doubled quotes inside quoted text. The callback receives each argument after the program name
// and returns false to stop. Char is wchar_t on Windows and char in tests.
template <typename Char, typename Callback>
void SplitWindowsCommandLine(std::basic_string_view<Char> command_line, Callback&& callback) {
  const auto is_space = [](Char c) { return c == Char(' ') || c == Char('\t'); };
  size_t i = 0;
  bool in_quotes = false;
  while (i < command_line.size()) {
    const Char c = command_line[i];
    if (c == Char('"')) {
      in_quotes = !in_quotes;
    } else if (!in_quotes && is_space(c)) {
      break;
    }
    ++i;
  }
  std::basic_string<Char> argument;
  bool argument_oversized = false;
  const auto append = [&](Char c, size_t count = 1) {
    if (argument.size() + count > kMaxHostCommandLineTokenBytes) {
      argument_oversized = true;
      return;
    }
    argument.append(count, c);
  };
  for (;;) {
    while (i < command_line.size() && is_space(command_line[i])) {
      ++i;
    }
    if (i >= command_line.size()) {
      return;
    }
    argument.clear();
    argument_oversized = false;
    in_quotes = false;
    while (i < command_line.size()) {
      const Char c = command_line[i];
      if (c == Char('\\')) {
        size_t backslashes = 0;
        while (i < command_line.size() && command_line[i] == Char('\\')) {
          ++backslashes;
          ++i;
        }
        if (i < command_line.size() && command_line[i] == Char('"')) {
          append(Char('\\'), backslashes / 2);
          if (backslashes % 2 == 1) {
            append(Char('"'));
            ++i;
          }
        } else {
          append(Char('\\'), backslashes);
        }
        continue;
      }
      if (c == Char('"')) {
        if (in_quotes && i + 1 < command_line.size() && command_line[i + 1] == Char('"')) {
          append(Char('"'));
          i += 2;
          continue;
        }
        in_quotes = !in_quotes;
        ++i;
        continue;
      }
      if (!in_quotes && is_space(c)) {
        break;
      }
      append(c);
      ++i;
    }
    if (argument_oversized) {
      argument.clear();
    }
    if (!callback(std::basic_string_view<Char>(argument), argument_oversized)) {
      return;
    }
  }
}

// Extracts the systemd service that owns this process from /proc/self/cgroup contents. Returns an
// empty string for user sessions, containers and processes outside a .service unit. Templated
// units keep only their template name ("worker@" for "worker@42.service") to avoid reporting
// instance values such as user IDs.
inline std::string ParseSystemdServiceName(std::string_view cgroup) {
  using namespace entry_point_internal;
  std::string_view unified_path;
  std::string_view systemd_path;
  while (!cgroup.empty()) {
    const size_t newline = cgroup.find('\n');
    const std::string_view line = cgroup.substr(0, newline);
    cgroup = newline == std::string_view::npos ? std::string_view{} : cgroup.substr(newline + 1);
    const size_t first = line.find(':');
    const size_t second = first == std::string_view::npos ? first : line.find(':', first + 1);
    if (second == std::string_view::npos) {
      continue;
    }
    const std::string_view hierarchy = line.substr(0, first);
    const std::string_view controllers = line.substr(first + 1, second - first - 1);
    const std::string_view path = line.substr(second + 1);
    if (hierarchy == "0" && controllers.empty()) {
      unified_path = path;
    } else if (controllers == "name=systemd") {
      systemd_path = path;
    }
  }
  std::string_view path = systemd_path.empty() ? unified_path : systemd_path;
  std::string_view service;
  while (!path.empty()) {
    const size_t slash = path.find('/');
    const std::string_view component = path.substr(0, slash);
    path = slash == std::string_view::npos ? std::string_view{} : path.substr(slash + 1);
    if (component == "user.slice") {
      return {};
    }
    if (EndsWithIgnoreCase(component, ".service")) {
      service = component.substr(0, component.size() - 8);
    }
  }
  if (service.empty()) {
    return {};
  }
  // systemd escapes unit-name bytes as \xNN.
  std::string unescaped;
  for (size_t i = 0; i < service.size(); ++i) {
    if (service[i] == '\\' && i + 3 < service.size() && service[i + 1] == 'x' && IsHexDigit(service[i + 2]) &&
        IsHexDigit(service[i + 3])) {
      const auto hex = [](char c) {
        return IsAsciiDigit(c) ? c - '0' : (AsciiLower(c) - 'a' + 10);
      };
      unescaped.push_back(static_cast<char>(hex(service[i + 2]) * 16 + hex(service[i + 3])));
      i += 3;
    } else {
      unescaped.push_back(service[i]);
    }
  }
  if (const size_t at = unescaped.find('@'); at != std::string::npos) {
    unescaped.resize(at + 1);
  }
  auto name = SanitizeName(unescaped);
  return name ? *name : std::string{};
}

}  // namespace telemetry_detail
}  // namespace onnxruntime
