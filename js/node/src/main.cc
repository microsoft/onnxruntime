// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <napi.h>

#include "ep_context_data_read_helper.h"
#include "inference_session_wrap.h"

#ifdef ORT_NODEJS_TEST_EP_CONTEXT
#include <exception>
#include <filesystem>

#include "ort_singleton_data.h"

namespace {
Napi::Value RegisterTestEpContextPlugin(const Napi::CallbackInfo& info) {
  auto env = info.Env();
  if (info.Length() != 1 || !info[0].IsString()) {
    throw Napi::TypeError::New(env, "Expected plugin path.");
  }
  auto* objects = OrtSingletonData::GetOrtObjects();
  if (!objects) {
    throw Napi::Error::New(env, "ONNX Runtime must be initialized before registering the test EP.");
  }
  try {
    const std::filesystem::path library(info[0].As<Napi::String>().Utf16Value());
    objects->env.RegisterExecutionProviderLibrary("example_ep", library.c_str());
  } catch (const std::exception& error) {
    throw Napi::Error::New(env, error.what());
  }
  return env.Undefined();
}
}  // namespace
#endif

Napi::Object InitAll(Napi::Env env, Napi::Object exports) {
  InferenceSessionWrap::Init(env, exports);
  exports.Set("__testEpContextDataReadCallback",
              Napi::Function::New(env, TestEpContextDataReadCallback));
#ifdef ORT_NODEJS_TEST_EP_CONTEXT
  exports.Set("__testRegisterEpContextPlugin", Napi::Function::New(env, RegisterTestEpContextPlugin));
#endif
  return exports;
}

NODE_API_MODULE(onnxruntime, InitAll)
