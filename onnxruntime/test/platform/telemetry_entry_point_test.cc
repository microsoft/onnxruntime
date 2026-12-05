// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/platform/telemetry_entry_point.h"

#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

namespace onnxruntime::test {
namespace {

using telemetry_detail::HostEntryPoint;
using telemetry_detail::HostFamily;

HostEntryPoint Parse(std::string_view process, std::initializer_list<std::string_view> arguments) {
  telemetry_detail::HostEntryPointParser parser(telemetry_detail::ClassifyHostFamily(process));
  for (std::string_view argument : arguments) {
    if (parser.Done()) {
      break;
    }
    parser.Consume(argument);
  }
  return parser.Finish();
}

void ExpectEntryPoint(std::string_view process, std::initializer_list<std::string_view> arguments,
                      std::string_view kind, std::string_view name = {}) {
  const HostEntryPoint result = Parse(process, arguments);
  EXPECT_EQ(result.kind, kind);
  EXPECT_EQ(result.name, name);
}

TEST(TelemetryEntryPointTest, ClassifiesOnlyExactHostExecutables) {
  for (std::string_view name : {"python", "python3", "Python", "python3.12", "python3.13t", "python3.7m",
                                "python3.12.real", "python_d", "pythonw.exe", "PYTHON.EXE", "/usr/bin/python3"}) {
    SCOPED_TRACE(name);
    EXPECT_EQ(telemetry_detail::ClassifyHostFamily(name), HostFamily::kPython);
  }
  EXPECT_EQ(telemetry_detail::ClassifyHostFamily("node.exe"), HostFamily::kNode);
  EXPECT_EQ(telemetry_detail::ClassifyHostFamily("javaw"), HostFamily::kJava);
  EXPECT_EQ(telemetry_detail::ClassifyHostFamily("dotnet.exe"), HostFamily::kDotnet);
  // setproctitle-style rewrites and lookalikes are not hosts.
  for (std::string_view name : {"", "python3-config", "pythonista", "python3 app.py --token=x", "py",
                                "gunicorn: worker [app]", "nodemon", "MyApp"}) {
    SCOPED_TRACE(name);
    EXPECT_EQ(telemetry_detail::ClassifyHostFamily(name), HostFamily::kNone);
  }
  ExpectEntryPoint("MyApp", {"serve.py"}, "");
}

TEST(TelemetryEntryPointTest, PythonEntryPoints) {
  ExpectEntryPoint("python3", {"/home/alice/project/serve.py", "--token", "secret"}, "script", "serve.py");
  ExpectEntryPoint("python3", {"-u", "-X", "dev", "-W", "ignore", "--", "app.py"}, "script", "app.py");
  ExpectEntryPoint("python3", {"-Xdev", "-Wignore", "app.py"}, "script", "app.py");
  ExpectEntryPoint("python3", {"/venv/bin/uvicorn", "main:app"}, "script", "uvicorn");
  ExpectEntryPoint("python.exe", {"C:\\venv\\Scripts\\uvicorn.exe", "main:app"}, "script", "uvicorn");
  ExpectEntryPoint("python.exe", {"C:\\venv\\Scripts\\uvicorn-script.py"}, "script", "uvicorn");
  ExpectEntryPoint("python3", {"-m", "ipykernel_launcher", "-f", "/tmp/kernel.json"}, "module", "ipykernel_launcher");
  ExpectEntryPoint("python3", {"-uBm", "torch.distributed.run"}, "module", "torch.distributed.run");
  ExpectEntryPoint("python3", {"-mpytest", "-k", "x"}, "module", "pytest");
  ExpectEntryPoint("python3", {"--check-hash-based-pycs", "never", "app.py"}, "script", "app.py");
  ExpectEntryPoint("python3", {}, "interactive");
  ExpectEntryPoint("python3", {"-i", "-q"}, "interactive");
  ExpectEntryPoint("python3", {"-"}, "stdin");
  ExpectEntryPoint("python3", {"-m"}, "unknown");
  ExpectEntryPoint("python3", {"-m", "not a module"}, "unknown");
  ExpectEntryPoint("python3", {"key=value"}, "unknown");
}

TEST(TelemetryEntryPointTest, PythonNeverReportsInlineCode) {
  ExpectEntryPoint("python3", {"-c", "import secret_module; run('token')"}, "inline");
  ExpectEntryPoint("python3", {"-cimport os", "arg"}, "inline");
  ExpectEntryPoint("python3", {"-uBc", "print(1)"}, "inline");
  ExpectEntryPoint("python3", {"-c", "from multiprocessing.spawn import spawn_main; spawn_main(tracker_fd=5)", "--multiprocessing-fork"},
                   "multiprocessing");
  ExpectEntryPoint("python3", {"-c", "bootstrap()", "--multiprocessing-fork"}, "multiprocessing");

  telemetry_detail::HostEntryPointParser parser(HostFamily::kPython);
  parser.Consume("-c");
  for (size_t i = 0; i <= telemetry_detail::kMaxHostCommandLineTokens; ++i) {
    parser.Consume("arg");
  }
  EXPECT_EQ(parser.Finish().kind, "inline");
}

TEST(TelemetryEntryPointTest, NodeRequiresScriptShapedEntryPoint) {
  ExpectEntryPoint("node", {"--max-old-space-size=4096", "dist/server.js"}, "script", "server.js");
  ExpectEntryPoint("node", {"-r", "dotenv/config", "app.mjs"}, "script", "app.mjs");
  ExpectEntryPoint("node", {"inspect", "index.js"}, "script", "index.js");
  // A separate value of an option we do not know must never be reported.
  ExpectEntryPoint("node", {"--some-new-option", "s3cr3t-token", "server.js"}, "script", "server.js");
  ExpectEntryPoint("node", {"--some-new-option", "s3cr3t-token"}, "unknown");
  ExpectEntryPoint("node", {"server"}, "unknown");
  ExpectEntryPoint("node", {"-e", "console.log(process.env.TOKEN)"}, "inline");
  ExpectEntryPoint("node", {"--eval=1"}, "inline");
  ExpectEntryPoint("node", {"--test"}, "command", "test");
  ExpectEntryPoint("node", {}, "interactive");
}

TEST(TelemetryEntryPointTest, JavaEntryPoints) {
  ExpectEntryPoint("java", {"-Xmx4g", "-cp", "/opt/app/lib/*:/opt/app/conf", "com.contoso.ScoringService"},
                   "class", "com.contoso.ScoringService");
  ExpectEntryPoint("java", {"-Dkey=value", "-jar", "/opt/app/scoring-1.4.2.jar", "--port", "80"}, "jar",
                   "scoring-1.4.2.jar");
  ExpectEntryPoint("java", {"--module-path", "mods", "-m", "app.module/com.contoso.Main"}, "module",
                   "com.contoso.Main");
  ExpectEntryPoint("java", {"--module=app.module"}, "module", "app.module");
  ExpectEntryPoint("java", {"Main$Inner"}, "class", "Main$Inner");
  ExpectEntryPoint("java", {"@argfile"}, "unknown");
  ExpectEntryPoint("java", {"-jar", "notajar"}, "unknown");
  ExpectEntryPoint("java", {"not-a-class"}, "unknown");
  ExpectEntryPoint("java", {"-version"}, "unknown");
}

TEST(TelemetryEntryPointTest, DotnetEntryPoints) {
  ExpectEntryPoint("dotnet", {"bin/Release/net9.0/Contoso.Api.dll", "--urls", "http://*:80"}, "assembly",
                   "Contoso.Api");
  ExpectEntryPoint("dotnet", {"exec", "--runtimeconfig", "app.runtimeconfig.json", "app.dll"}, "assembly", "app");
  ExpectEntryPoint("dotnet", {"test", "--filter", "x"}, "command", "test");
  ExpectEntryPoint("dotnet", {"exec", "test"}, "unknown");
  ExpectEntryPoint("dotnet", {"secret-tool"}, "unknown");
  ExpectEntryPoint("dotnet", {"--info"}, "unknown");
}

TEST(TelemetryEntryPointTest, SanitizesNamesAndRejectsOversizedTokens) {
  ExpectEntryPoint("python3", {"run_3f2a9c1e7b.py"}, "script", "run_<id>.py");
  ExpectEntryPoint("python3", {"job-0123abcd-4567-89ab-cdef-0123456789ab.py"}, "script", "job-<id>.py");
  ExpectEntryPoint("python3", {"embedded_decade.py"}, "script", "embedded_decade.py");
  ExpectEntryPoint("python3", {"my script.py"}, "unknown");
  ExpectEntryPoint("python3", {std::string(telemetry_detail::kMaxHostEntryPointNameBytes + 1, 'a')}, "unknown");

  telemetry_detail::HostEntryPointParser oversized_entry(HostFamily::kPython);
  oversized_entry.Consume({}, true);
  EXPECT_EQ(oversized_entry.Finish().kind, "unknown");

  telemetry_detail::HostEntryPointParser oversized_value(HostFamily::kJava);
  oversized_value.Consume("-cp");
  oversized_value.Consume({}, true);
  oversized_value.Consume("com.contoso.Main");
  const HostEntryPoint result = oversized_value.Finish();
  EXPECT_EQ(result.kind, "class");
  EXPECT_EQ(result.name, "com.contoso.Main");
}

TEST(TelemetryEntryPointTest, NulTokenizerHandlesChunkBoundariesAndOversizedTokens) {
  const std::string long_token(telemetry_detail::kMaxHostCommandLineTokenBytes + 10, 'x');
  const std::string data = std::string("python3\0-m\0", 11) + long_token + std::string("\0app.py\0", 8);
  for (size_t chunk_size : {size_t{1}, size_t{3}, size_t{4096}, data.size()}) {
    SCOPED_TRACE(chunk_size);
    std::vector<std::pair<std::string, bool>> tokens;
    telemetry_detail::NulSeparatedTokenizer tokenizer;
    const auto collect = [&](std::string_view token, bool oversized) {
      tokens.emplace_back(std::string(token), oversized);
      return true;
    };
    for (size_t offset = 0; offset < data.size(); offset += chunk_size) {
      tokenizer.Feed(std::string_view(data).substr(offset, chunk_size), collect);
    }
    tokenizer.Finish(collect);
    const std::vector<std::pair<std::string, bool>> expected{
        {"python3", false}, {"-m", false}, {"", true}, {"app.py", false}};
    EXPECT_EQ(tokens, expected);
  }

  std::vector<std::string> tokens;
  telemetry_detail::NulSeparatedTokenizer tokenizer;
  tokenizer.Feed(std::string_view("a\0b\0c\0", 6), [&](std::string_view token, bool) {
    tokens.emplace_back(token);
    return tokens.size() < 2;
  });
  EXPECT_EQ(tokens, (std::vector<std::string>{"a", "b"}));
}

TEST(TelemetryEntryPointTest, SplitsWindowsCommandLines) {
  const auto split = [](std::string_view command_line) {
    std::vector<std::string> arguments;
    telemetry_detail::SplitWindowsCommandLine<char>(command_line, [&](std::string_view argument, bool) {
      arguments.emplace_back(argument);
      return true;
    });
    return arguments;
  };
  EXPECT_EQ(split(R"("C:\Program Files\Python312\python.exe" -m "my pkg" a\\b)"),
            (std::vector<std::string>{"-m", "my pkg", R"(a\\b)"}));
  EXPECT_EQ(split(R"(python.exe a\"b "c\\" "d""e" "")"),
            (std::vector<std::string>{R"(a"b)", R"(c\)", R"(d"e)", ""}));
  EXPECT_EQ(split("python.exe"), std::vector<std::string>{});
  EXPECT_EQ(split("C:\\Python\\python.exe\t \tapp.py"), std::vector<std::string>{"app.py"});

  bool oversized = false;
  telemetry_detail::SplitWindowsCommandLine<char>(
      "python.exe " + std::string(telemetry_detail::kMaxHostCommandLineTokenBytes + 1, 'a'),
      [&](std::string_view argument, bool is_oversized) {
        oversized = is_oversized && argument.empty();
        return true;
      });
  EXPECT_TRUE(oversized);
}

TEST(TelemetryEntryPointTest, ParsesSystemdServiceNames) {
  EXPECT_EQ(telemetry_detail::ParseSystemdServiceName("0::/system.slice/scoring.service\n"), "scoring");
  EXPECT_EQ(telemetry_detail::ParseSystemdServiceName("0::/system.slice/scoring.service/init.scope\n"), "scoring");
  EXPECT_EQ(telemetry_detail::ParseSystemdServiceName("0::/system.slice/system-worker.slice/worker@1000.service\n"),
            "worker@");
  EXPECT_EQ(telemetry_detail::ParseSystemdServiceName("0::/myapp.slice/infer\\x2dapi.service\n"), "infer-api");
  EXPECT_EQ(telemetry_detail::ParseSystemdServiceName(
                "12:pids:/system.slice/other.service\n1:name=systemd:/system.slice/legacy.service\n"),
            "legacy");
  EXPECT_EQ(telemetry_detail::ParseSystemdServiceName(
                "0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-term.scope\n"),
            "");
  EXPECT_EQ(telemetry_detail::ParseSystemdServiceName("0::/\n"), "");
  EXPECT_EQ(telemetry_detail::ParseSystemdServiceName("0::/system.slice/docker-0123456789ab.scope\n"), "");
  EXPECT_EQ(telemetry_detail::ParseSystemdServiceName("0::/system.slice/bad name.service\n"), "");
  EXPECT_EQ(telemetry_detail::ParseSystemdServiceName(""), "");
}

}  // namespace
}  // namespace onnxruntime::test
