// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "onnxruntime_cxx_api.h"
#include <napi.h>

#include <cmath>
#include <unordered_map>
#include <filesystem>

#include "common.h"
#include "session_options_helper.h"
#include "tensor_helper.h"
#ifdef ORT_NODEJS_TEST_EP_CONTEXT
#include <algorithm>
#include <string_view>

#include "ort_singleton_data.h"
#endif
#ifdef USE_CUDA
#include "core/providers/cuda/cuda_provider_options.h"
#endif
#ifdef USE_DML
#include "core/providers/dml/dml_provider_factory.h"
#endif
#ifdef USE_WEBGPU
#include "core/providers/webgpu/webgpu_provider_factory.h"
#endif
#ifdef USE_TENSORRT
#include "core/providers/tensorrt/tensorrt_provider_options.h"
#endif
#ifdef USE_COREML
#include "core/providers/coreml/coreml_provider_factory.h"
#endif

const std::unordered_map<std::string, GraphOptimizationLevel> GRAPH_OPT_LEVEL_NAME_TO_ID_MAP = {
    {"disabled", ORT_DISABLE_ALL},
    {"basic", ORT_ENABLE_BASIC},
    {"extended", ORT_ENABLE_EXTENDED},
    {"layout", ORT_ENABLE_LAYOUT},
    {"all", ORT_ENABLE_ALL}};

const std::unordered_map<std::string, ExecutionMode> EXECUTION_MODE_NAME_TO_ID_MAP = {{"sequential", ORT_SEQUENTIAL},
                                                                                      {"parallel", ORT_PARALLEL}};

void ParseExecutionProviders(const Napi::Array epList, Ort::SessionOptions& sessionOptions) {
  // Storage for string options to ensure they persist during the session options setup
  std::vector<std::string> stringStorage;
  
  // Helper lambda to get integer option
  auto getIntOption = [](const Napi::Object& obj, const char* key, int& target) {
    if (obj.Has(key)) {
      auto val = obj.Get(key);
      if (val.IsNumber()) {
        target = val.As<Napi::Number>().Int32Value();
      }
    }
  };
  
  // Helper lambda to get boolean option (converts to int)
  auto getBoolOption = [](const Napi::Object& obj, const char* key, int& target) {
    if (obj.Has(key)) {
      auto val = obj.Get(key);
      if (val.IsBoolean()) {
        target = val.As<Napi::Boolean>().Value() ? 1 : 0;
      }
    }
  };
  
  // Helper lambda to get string option
  auto getStringOption = [&stringStorage](const Napi::Object& obj, const char* key, const char*& target) {
    if (obj.Has(key)) {
      auto val = obj.Get(key);
      if (val.IsString()) {
        stringStorage.push_back(val.As<Napi::String>().Utf8Value());
        target = stringStorage.back().c_str();
      }
    }
  };
  
  // Helper lambda to get size_t option
  auto getSizeTOption = [](const Napi::Object& obj, const char* key, size_t& target) {
    if (obj.Has(key)) {
      auto val = obj.Get(key);
      if (val.IsNumber()) {
        target = static_cast<size_t>(val.As<Napi::Number>().Int64Value());
      }
    }
  };
  
  for (uint32_t i = 0; i < epList.Length(); i++) {
    Napi::Value epValue = epList[i];
    std::string name;
    int deviceId = 0;
#ifdef USE_COREML
    int coreMlFlags = 0;
#endif
#ifdef USE_WEBGPU
    std::unordered_map<std::string, std::string> webgpu_options;
#endif
#ifdef USE_QNN
    std::unordered_map<std::string, std::string> qnn_options;
#endif
    if (epValue.IsString()) {
      name = epValue.As<Napi::String>().Utf8Value();
    } else if (!epValue.IsObject() || epValue.IsNull() || !epValue.As<Napi::Object>().Has("name") ||
               !epValue.As<Napi::Object>().Get("name").IsString()) {
      ORT_NAPI_THROW_TYPEERROR(epList.Env(), "Invalid argument: sessionOptions.executionProviders[", i,
                               "] must be either a string or an object with property 'name'.");
    } else {
      auto obj = epValue.As<Napi::Object>();
      name = obj.Get("name").As<Napi::String>().Utf8Value();
      if (obj.Has("deviceId")) {
        deviceId = obj.Get("deviceId").As<Napi::Number>();
      }
#ifdef USE_COREML
      if (name == "coreml" && obj.Has("coreMlFlags")) {
        coreMlFlags = obj.Get("coreMlFlags").As<Napi::Number>();
      }
#endif
#ifdef USE_WEBGPU
      if (name == "webgpu") {
        for (const auto& nameIter : obj.GetPropertyNames()) {
          Napi::Value nameVar = nameIter.second;
          std::string name = nameVar.As<Napi::String>().Utf8Value();
          Napi::Value valueVar = obj.Get(nameVar);
          std::string value;
          if (name == "preferredLayout" ||
              name == "validationMode" ||
              name == "weightLoadAcceleration" ||
              name == "storageBufferCacheMode" ||
              name == "uniformBufferCacheMode" ||
              name == "queryResolveBufferCacheMode" ||
              name == "defaultBufferCacheMode") {
            ORT_NAPI_THROW_TYPEERROR_IF(!valueVar.IsString(), epList.Env(),
                                        "Invalid argument: \"", name, "\" must be a string.");
            value = valueVar.As<Napi::String>().Utf8Value();
          } else if (name == "enableRobustness") {
            ORT_NAPI_THROW_TYPEERROR_IF(!valueVar.IsBoolean(), epList.Env(),
                                        "Invalid argument: \"enableRobustness\" must be a boolean.");
            value = valueVar.As<Napi::Boolean>().Value() ? "1" : "0";
          } else if (name == "enableMatmulFp32Accumulation") {
            ORT_NAPI_THROW_TYPEERROR_IF(!valueVar.IsBoolean(), epList.Env(),
                                        "Invalid argument: \"enableMatmulFp32Accumulation\" must be a boolean.");
            value = valueVar.As<Napi::Boolean>().Value() ? "1" : "0";
          } else if (name == "kvCacheQuantizationBits") {
            if (valueVar.IsUndefined()) {
              continue;
            }
            ORT_NAPI_THROW_TYPEERROR_IF(!valueVar.IsNumber(), epList.Env(),
                                        "Invalid argument: \"kvCacheQuantizationBits\" must be a number.");
            double bits = valueVar.As<Napi::Number>().DoubleValue();
            ORT_NAPI_THROW_TYPEERROR_IF(bits != 0 && bits != 4 && bits != 8, epList.Env(),
                                        "Invalid argument: \"kvCacheQuantizationBits\" must be 0, 4, or 8.");
            value = std::to_string(static_cast<int>(bits));
          } else if (name == "forceCpuNodeNames") {
            ORT_NAPI_THROW_TYPEERROR_IF(!valueVar.IsArray(), epList.Env(),
                                        "Invalid argument: \"forceCpuNodeNames\" must be a string array.");
            auto arr = valueVar.As<Napi::Array>();
            for (uint32_t i = 0; i < arr.Length(); i++) {
              Napi::Value v = arr[i];
              ORT_NAPI_THROW_TYPEERROR_IF(!v.IsString(), epList.Env(),
                                          "Invalid argument: elements of \"forceCpuNodeNames\" must be strings.");
              if (i > 0) {
                value += '\n';
              }
              value += v.As<Napi::String>().Utf8Value();
            }
          } else if (name == "enableFeatures" || name == "disableFeatures") {
            ORT_NAPI_THROW_TYPEERROR_IF(!valueVar.IsArray(), epList.Env(),
                                        "Invalid argument: \"", name, "\" must be a string array.");
            auto arr = valueVar.As<Napi::Array>();
            for (uint32_t i = 0; i < arr.Length(); i++) {
              Napi::Value v = arr[i];
              ORT_NAPI_THROW_TYPEERROR_IF(!v.IsString(), epList.Env(),
                                          "Invalid argument: elements of \"", name, "\" must be strings.");
              const auto feature = v.As<Napi::String>().Utf8Value();
              ORT_NAPI_THROW_TYPEERROR_IF(feature.empty() || feature.find_first_of(",\0", 0, 2) != std::string::npos,
                                          epList.Env(),
                                          "Invalid argument: \"", name, "\" has an invalid feature name.");
              if (i > 0) {
                value += ',';
              }
              value += feature;
            }
          } else {
            // unrecognized option
            ORT_NAPI_THROW_TYPEERROR_IF(name != "name", epList.Env(),
                                        "Invalid argument: WebGPU EP has an unrecognized option: '", name, "'.");
            continue;
          }
          webgpu_options[name] = value;
        }
      }
#endif
#ifdef USE_QNN
      if (name == "qnn") {
        Napi::Value backend_type = obj.Get("backendType");
        if (!backend_type.IsUndefined()) {
          if (backend_type.IsString()) {
            qnn_options["backend_type"] = backend_type.As<Napi::String>().Utf8Value();
          } else {
            ORT_NAPI_THROW_TYPEERROR(epList.Env(), "Invalid argument: backendType must be a string.");
          }
        }
        Napi::Value backend_path = obj.Get("backendPath");
        if (!backend_path.IsUndefined()) {
          if (backend_path.IsString()) {
            qnn_options["backend_path"] = backend_path.As<Napi::String>().Utf8Value();
          } else {
            ORT_NAPI_THROW_TYPEERROR(epList.Env(), "Invalid argument: backendPath must be a string.");
          }
        }
        Napi::Value enable_htp_fp16_precision = obj.Get("enableFp16Precision");
        if (!enable_htp_fp16_precision.IsUndefined()) {
          if (enable_htp_fp16_precision.IsBoolean()) {
            qnn_options["enable_htp_fp16_precision"] = enable_htp_fp16_precision.As<Napi::Boolean>().Value() ? "1" : "0";
          } else {
            ORT_NAPI_THROW_TYPEERROR(epList.Env(), "Invalid argument: enableFp16Precision must be a boolean.");
          }
        }
      }
#endif
    }

    // CPU execution provider
    if (name == "cpu") {
      // TODO: handling CPU EP options
#ifdef ORT_NODEJS_TEST_EP_CONTEXT
    } else if (name == "example_ep") {
      auto& env = OrtSingletonData::GetOrtObjects()->env;
      auto devices = env.GetEpDevices();
      auto device = std::find_if(devices.begin(), devices.end(), [](const auto& candidate) {
        return std::string_view(candidate.EpName()) == "example_ep";
      });
      ORT_NAPI_THROW_ERROR_IF(device == devices.end(), epList.Env(), "Test EP device was not found.");
      sessionOptions.AppendExecutionProvider_V2(env, {*device}, std::unordered_map<std::string, std::string>{});
#endif
#ifdef USE_CUDA
    } else if (name == "cuda") {
      OrtCUDAProviderOptionsV2* options;
      Ort::ThrowOnError(Ort::GetApi().CreateCUDAProviderOptions(&options));
      options->device_id = deviceId;
      
      // Parse additional CUDA options if provided
      if (epValue.IsObject()) {
        auto obj = epValue.As<Napi::Object>();
        
        getSizeTOption(obj, "gpuMemLimit", options->gpu_mem_limit);
        getBoolOption(obj, "doCopyInDefaultStream", options->do_copy_in_default_stream);
        getBoolOption(obj, "cudnnConvUseMaxWorkspace", options->cudnn_conv_use_max_workspace);
        getBoolOption(obj, "enableCudaGraph", options->enable_cuda_graph);
        getBoolOption(obj, "tunableOpEnable", options->tunable_op_enable);
        getBoolOption(obj, "tunableOpTuningEnable", options->tunable_op_tuning_enable);
        getIntOption(obj, "tunableOpMaxTuningDurationMs", options->tunable_op_max_tuning_duration_ms);
        getBoolOption(obj, "enableSkipLayerNormStrictMode", options->enable_skip_layer_norm_strict_mode);
        getBoolOption(obj, "preferNhwc", options->prefer_nhwc);
        getBoolOption(obj, "useEpLevelUnifiedStream", options->use_ep_level_unified_stream);
        getBoolOption(obj, "useTf32", options->use_tf32);
        
        // Handle arenaExtendStrategy enum
        if (obj.Has("arenaExtendStrategy")) {
          auto val = obj.Get("arenaExtendStrategy");
          if (val.IsString()) {
            auto strategy = val.As<Napi::String>().Utf8Value();
            if (strategy == "kNextPowerOfTwo") {
              options->arena_extend_strategy = onnxruntime::ArenaExtendStrategy::kNextPowerOfTwo;
            } else if (strategy == "kSameAsRequested") {
              options->arena_extend_strategy = onnxruntime::ArenaExtendStrategy::kSameAsRequested;
            }
          }
        }
        
        // Handle cudnnConvAlgoSearch enum
        if (obj.Has("cudnnConvAlgoSearch")) {
          auto val = obj.Get("cudnnConvAlgoSearch");
          if (val.IsString()) {
            auto search = val.As<Napi::String>().Utf8Value();
            if (search == "EXHAUSTIVE") {
              options->cudnn_conv_algo_search = OrtCudnnConvAlgoSearchExhaustive;
            } else if (search == "HEURISTIC") {
              options->cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
            } else if (search == "DEFAULT") {
              options->cudnn_conv_algo_search = OrtCudnnConvAlgoSearchDefault;
            }
          }
        }
      }
      
      sessionOptions.AppendExecutionProvider_CUDA_V2(*options);
      Ort::GetApi().ReleaseCUDAProviderOptions(options);
#endif
#ifdef USE_TENSORRT
    } else if (name == "tensorrt") {
      OrtTensorRTProviderOptionsV2* options;
      Ort::ThrowOnError(Ort::GetApi().CreateTensorRTProviderOptions(&options));
      options->device_id = deviceId;
      
      // Parse additional TensorRT options if provided
      if (epValue.IsObject()) {
        auto obj = epValue.As<Napi::Object>();
        
        getIntOption(obj, "trtMaxPartitionIterations", options->trt_max_partition_iterations);
        getIntOption(obj, "trtMinSubgraphSize", options->trt_min_subgraph_size);
        getSizeTOption(obj, "trtMaxWorkspaceSize", options->trt_max_workspace_size);
        getBoolOption(obj, "trtFp16Enable", options->trt_fp16_enable);
        getBoolOption(obj, "trtBf16Enable", options->trt_bf16_enable);
        getBoolOption(obj, "trtInt8Enable", options->trt_int8_enable);
        getStringOption(obj, "trtInt8CalibrationTableName", options->trt_int8_calibration_table_name);
        getBoolOption(obj, "trtInt8UseNativeCalibrationTable", options->trt_int8_use_native_calibration_table);
        getBoolOption(obj, "trtDlaEnable", options->trt_dla_enable);
        getIntOption(obj, "trtDlaCore", options->trt_dla_core);
        getBoolOption(obj, "trtDumpSubgraphs", options->trt_dump_subgraphs);
        getBoolOption(obj, "trtEngineCacheEnable", options->trt_engine_cache_enable);
        getStringOption(obj, "trtEngineCachePath", options->trt_engine_cache_path);
        getBoolOption(obj, "trtEngineDecryptionEnable", options->trt_engine_decryption_enable);
        getStringOption(obj, "trtEngineDecryptionLibPath", options->trt_engine_decryption_lib_path);
        getBoolOption(obj, "trtForceSequentialEngineBuild", options->trt_force_sequential_engine_build);
        getBoolOption(obj, "trtContextMemorySharingEnable", options->trt_context_memory_sharing_enable);
        getBoolOption(obj, "trtLayerNormFp32Fallback", options->trt_layer_norm_fp32_fallback);
        getBoolOption(obj, "trtTimingCacheEnable", options->trt_timing_cache_enable);
        getStringOption(obj, "trtTimingCachePath", options->trt_timing_cache_path);
        getBoolOption(obj, "trtForceTimingCache", options->trt_force_timing_cache);
        getBoolOption(obj, "trtDetailedBuildLog", options->trt_detailed_build_log);
        getBoolOption(obj, "trtBuildHeuristicsEnable", options->trt_build_heuristics_enable);
        getBoolOption(obj, "trtSparsityEnable", options->trt_sparsity_enable);
        getIntOption(obj, "trtBuilderOptimizationLevel", options->trt_builder_optimization_level);
        getIntOption(obj, "trtAuxiliaryStreams", options->trt_auxiliary_streams);
        getStringOption(obj, "trtTacticSources", options->trt_tactic_sources);
        getStringOption(obj, "trtExtraPluginLibPaths", options->trt_extra_plugin_lib_paths);
        getStringOption(obj, "trtProfileMinShapes", options->trt_profile_min_shapes);
        getStringOption(obj, "trtProfileMaxShapes", options->trt_profile_max_shapes);
        getStringOption(obj, "trtProfileOptShapes", options->trt_profile_opt_shapes);
        getBoolOption(obj, "trtCudaGraphEnable", options->trt_cuda_graph_enable);
        getStringOption(obj, "trtPreviewFeatures", options->trt_preview_features);
        getBoolOption(obj, "trtDumpEpContextModel", options->trt_dump_ep_context_model);
        getStringOption(obj, "trtEpContextFilePath", options->trt_ep_context_file_path);
        getIntOption(obj, "trtEpContextEmbedMode", options->trt_ep_context_embed_mode);
        getBoolOption(obj, "trtWeightStrippedEngineEnable", options->trt_weight_stripped_engine_enable);
        getStringOption(obj, "trtOnnxModelFolderPath", options->trt_onnx_model_folder_path);
        getStringOption(obj, "trtEngineCachePrefix", options->trt_engine_cache_prefix);
        getBoolOption(obj, "trtEngineHwCompatible", options->trt_engine_hw_compatible);
        getStringOption(obj, "trtOpTypesToExclude", options->trt_op_types_to_exclude);
        getBoolOption(obj, "trtLoadUserInitializer", options->trt_load_user_initializer);
      }
      
      sessionOptions.AppendExecutionProvider_TensorRT_V2(*options);
      Ort::GetApi().ReleaseTensorRTProviderOptions(options);
#endif
#ifdef USE_DML
    } else if (name == "dml") {
      Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_DML(sessionOptions, deviceId));
#endif
#ifdef USE_WEBGPU
    } else if (name == "webgpu") {
      sessionOptions.AppendExecutionProvider("WebGPU", webgpu_options);
#endif
#ifdef USE_COREML
    } else if (name == "coreml") {
      Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_CoreML(sessionOptions, coreMlFlags));
#endif
#ifdef USE_QNN
    } else if (name == "qnn") {
      sessionOptions.AppendExecutionProvider("QNN", qnn_options);
#endif
    } else {
      ORT_NAPI_THROW_ERROR(epList.Env(), "Invalid argument: sessionOptions.executionProviders[", i,
                           "] is unsupported: '", name, "'.");
    }
  }
}

void IterateExtraOptions(const std::string& prefix, const Napi::Object& obj, Ort::SessionOptions& sessionOptions) {
  for (const auto& kvp : obj) {
    auto key = kvp.first.As<Napi::String>().Utf8Value();
    Napi::Value value = kvp.second;
    if (value.IsObject()) {
      IterateExtraOptions(prefix + key + ".", value.As<Napi::Object>(), sessionOptions);
    } else {
      ORT_NAPI_THROW_TYPEERROR_IF(!value.IsString(), obj.Env(),
                                  "Invalid argument: sessionOptions.extra value must be a string in Node.js binding.");
      std::string entry = prefix + key;
      auto val = value.As<Napi::String>().Utf8Value();
      sessionOptions.AddConfigEntry(entry.c_str(), val.c_str());
    }
  }
}

void ParseSessionOptions(const Napi::Object options, Ort::SessionOptions& sessionOptions,
                         std::vector<std::vector<char>>* externalDataBuffers) {
  // Execution provider
  if (options.Has("executionProviders")) {
    auto epsValue = options.Get("executionProviders");
    ORT_NAPI_THROW_TYPEERROR_IF(!epsValue.IsArray(), options.Env(),
                                "Invalid argument: sessionOptions.executionProviders must be an array.");
    ParseExecutionProviders(epsValue.As<Napi::Array>(), sessionOptions);
  }

  // Intra threads number
  if (options.Has("intraOpNumThreads")) {
    auto numValue = options.Get("intraOpNumThreads");
    ORT_NAPI_THROW_TYPEERROR_IF(!numValue.IsNumber(), options.Env(),
                                "Invalid argument: sessionOptions.intraOpNumThreads must be a number.");
    double num = numValue.As<Napi::Number>().DoubleValue();
    ORT_NAPI_THROW_RANGEERROR_IF(std::floor(num) != num || num < 0 || num > 4294967295, options.Env(),
                                 "'intraOpNumThreads' is invalid: ", num);
    sessionOptions.SetIntraOpNumThreads(static_cast<int>(num));
  }

  // Inter threads number
  if (options.Has("interOpNumThreads")) {
    auto numValue = options.Get("interOpNumThreads");
    ORT_NAPI_THROW_TYPEERROR_IF(!numValue.IsNumber(), options.Env(),
                                "Invalid argument: sessionOptions.interOpNumThreads must be a number.");
    double num = numValue.As<Napi::Number>().DoubleValue();
    ORT_NAPI_THROW_RANGEERROR_IF(std::floor(num) != num || num < 0 || num > 4294967295, options.Env(),
                                 "'interOpNumThreads' is invalid: ", num);
    sessionOptions.SetInterOpNumThreads(static_cast<int>(num));
  }

  // Optimization level
  if (options.Has("graphOptimizationLevel")) {
    auto optLevelValue = options.Get("graphOptimizationLevel");
    ORT_NAPI_THROW_TYPEERROR_IF(!optLevelValue.IsString(), options.Env(),
                                "Invalid argument: sessionOptions.graphOptimizationLevel must be a string.");
    auto optLevelString = optLevelValue.As<Napi::String>().Utf8Value();
    auto v = GRAPH_OPT_LEVEL_NAME_TO_ID_MAP.find(optLevelString);
    ORT_NAPI_THROW_TYPEERROR_IF(v == GRAPH_OPT_LEVEL_NAME_TO_ID_MAP.end(), options.Env(),
                                "'graphOptimizationLevel' is not supported: ", optLevelString);
    sessionOptions.SetGraphOptimizationLevel(v->second);
  }

  // CPU memory arena
  if (options.Has("enableCpuMemArena")) {
    auto enableCpuMemArenaValue = options.Get("enableCpuMemArena");
    ORT_NAPI_THROW_TYPEERROR_IF(!enableCpuMemArenaValue.IsBoolean(), options.Env(),
                                "Invalid argument: sessionOptions.enableCpuMemArena must be a boolean value.");
    if (enableCpuMemArenaValue.As<Napi::Boolean>().Value()) {
      sessionOptions.EnableCpuMemArena();
    } else {
      sessionOptions.DisableCpuMemArena();
    }
  }

  // memory pattern
  if (options.Has("enableMemPattern")) {
    auto enableMemPatternValue = options.Get("enableMemPattern");
    ORT_NAPI_THROW_TYPEERROR_IF(!enableMemPatternValue.IsBoolean(), options.Env(),
                                "Invalid argument: sessionOptions.enableMemPattern must be a boolean value.");
    if (enableMemPatternValue.As<Napi::Boolean>().Value()) {
      sessionOptions.EnableMemPattern();
    } else {
      sessionOptions.DisableMemPattern();
    }
  }

  // optimizedModelFilePath
  if (options.Has("optimizedModelFilePath")) {
    auto optimizedModelFilePathValue = options.Get("optimizedModelFilePath");
    ORT_NAPI_THROW_TYPEERROR_IF(!optimizedModelFilePathValue.IsString(), options.Env(),
                                "Invalid argument: sessionOptions.optimizedModelFilePath must be a string.");
#ifdef _WIN32
    auto str = optimizedModelFilePathValue.As<Napi::String>().Utf16Value();
    std::filesystem::path optimizedModelFilePath{std::wstring{str.begin(), str.end()}};
#else
    std::filesystem::path optimizedModelFilePath{optimizedModelFilePathValue.As<Napi::String>().Utf8Value()};
#endif
    sessionOptions.SetOptimizedModelFilePath(optimizedModelFilePath.c_str());
  }

  // extra
  if (options.Has("extra")) {
    auto extraValue = options.Get("extra");
    ORT_NAPI_THROW_TYPEERROR_IF(!extraValue.IsObject(), options.Env(),
                                "Invalid argument: sessionOptions.extra must be an object.");
    IterateExtraOptions("", extraValue.As<Napi::Object>(), sessionOptions);
  }

  // execution mode
  if (options.Has("executionMode")) {
    auto executionModeValue = options.Get("executionMode");
    ORT_NAPI_THROW_TYPEERROR_IF(!executionModeValue.IsString(), options.Env(),
                                "Invalid argument: sessionOptions.executionMode must be a string.");
    auto executionModeString = executionModeValue.As<Napi::String>().Utf8Value();
    auto v = EXECUTION_MODE_NAME_TO_ID_MAP.find(executionModeString);
    ORT_NAPI_THROW_TYPEERROR_IF(v == EXECUTION_MODE_NAME_TO_ID_MAP.end(), options.Env(),
                                "'executionMode' is not supported: ", executionModeString);
    sessionOptions.SetExecutionMode(v->second);
  }

  // log ID
  if (options.Has("logId")) {
    auto logIdValue = options.Get("logId");
    ORT_NAPI_THROW_TYPEERROR_IF(!logIdValue.IsString(), options.Env(),
                                "Invalid argument: sessionOptions.logId must be a string.");
    auto logIdString = logIdValue.As<Napi::String>().Utf8Value();
    sessionOptions.SetLogId(logIdString.c_str());
  }

  // Log severity level
  if (options.Has("logSeverityLevel")) {
    auto logLevelValue = options.Get("logSeverityLevel");
    ORT_NAPI_THROW_TYPEERROR_IF(!logLevelValue.IsNumber(), options.Env(),
                                "Invalid argument: sessionOptions.logSeverityLevel must be a number.");
    double logLevelNumber = logLevelValue.As<Napi::Number>().DoubleValue();
    ORT_NAPI_THROW_RANGEERROR_IF(
        std::floor(logLevelNumber) != logLevelNumber || logLevelNumber < 0 || logLevelNumber > 4, options.Env(),
        "Invalid argument: sessionOptions.logSeverityLevel must be one of the following: 0, 1, 2, 3, 4.");

    sessionOptions.SetLogSeverityLevel(static_cast<int>(logLevelNumber));
  }

  // Profiling
  if (options.Has("enableProfiling")) {
    auto enableProfilingValue = options.Get("enableProfiling");
    ORT_NAPI_THROW_TYPEERROR_IF(!enableProfilingValue.IsBoolean(), options.Env(),
                                "Invalid argument: sessionOptions.enableProfiling must be a boolean value.");

    if (enableProfilingValue.As<Napi::Boolean>().Value()) {
      ORT_NAPI_THROW_TYPEERROR_IF(!options.Has("profileFilePrefix"), options.Env(),
                                  "Invalid argument: sessionOptions.profileFilePrefix is required"
                                  " when sessionOptions.enableProfiling is set to true.");
      auto profileFilePrefixValue = options.Get("profileFilePrefix");
      ORT_NAPI_THROW_TYPEERROR_IF(!profileFilePrefixValue.IsString(), options.Env(),
                                  "Invalid argument: sessionOptions.profileFilePrefix must be a string."
                                  " when sessionOptions.enableProfiling is set to true.");
#ifdef _WIN32
      auto str = profileFilePrefixValue.As<Napi::String>().Utf16Value();
      std::basic_string<ORTCHAR_T> profileFilePrefix = std::wstring{str.begin(), str.end()};
#else
      std::basic_string<ORTCHAR_T> profileFilePrefix = profileFilePrefixValue.As<Napi::String>().Utf8Value();
#endif
      sessionOptions.EnableProfiling(profileFilePrefix.c_str());
    } else {
      sessionOptions.DisableProfiling();
    }
  }

  // external data
  if (options.Has("externalData")) {
    auto externalDataValue = options.Get("externalData");
    if (!externalDataValue.IsNull() && !externalDataValue.IsUndefined()) {
      ORT_NAPI_THROW_TYPEERROR_IF(!externalDataValue.IsArray(), options.Env(),
                                  "Invalid argument: sessionOptions.externalData must be an array.");
      auto externalData = externalDataValue.As<Napi::Array>();
      std::vector<std::basic_string<ORTCHAR_T>> paths;
      std::vector<char*> buffs;
      std::vector<size_t> sizes;

      for (const auto& kvp : externalData) {
        Napi::Value value = kvp.second;
        ORT_NAPI_THROW_TYPEERROR_IF(!value.IsObject(), options.Env(),
                                    "Invalid argument: sessionOptions.externalData value must be an object in Node.js binding.");
        Napi::Object obj = value.As<Napi::Object>();
        ORT_NAPI_THROW_TYPEERROR_IF(!obj.Has("path") || !obj.Get("path").IsString(), options.Env(),
                                    "Invalid argument: sessionOptions.externalData value must have a 'path' property of type string in Node.js binding.");
#ifdef _WIN32
        auto path = obj.Get("path").As<Napi::String>().Utf16Value();
        paths.push_back(std::wstring{path.begin(), path.end()});
#else
        auto path = obj.Get("path").As<Napi::String>().Utf8Value();
        paths.push_back(path);
#endif
        ORT_NAPI_THROW_TYPEERROR_IF(!obj.Has("data") ||
                                        (!obj.Get("data").IsBuffer() &&
                                         !(obj.Get("data").IsTypedArray() &&
                                           obj.Get("data").As<Napi::TypedArray>().TypedArrayType() == napi_uint8_array)),
                                    options.Env(),
                                    "Invalid argument: sessionOptions.externalData value must have an 'data' property of type buffer or typed array in Node.js binding.");

        auto data = obj.Get("data");
        char* source;
        size_t size;
        if (data.IsBuffer()) {
          source = data.As<Napi::Buffer<char>>().Data();
          size = data.As<Napi::Buffer<char>>().Length();
        } else {
          auto typedArray = data.As<Napi::TypedArray>();
          auto* arrayBufferData = reinterpret_cast<char*>(typedArray.ArrayBuffer().Data());
          source = typedArray.ByteOffset() == 0 ? arrayBufferData : arrayBufferData + typedArray.ByteOffset();
          size = typedArray.ByteLength();
        }
        if (externalDataBuffers != nullptr) {
          externalDataBuffers->emplace_back();
          if (size != 0) {
            externalDataBuffers->back().assign(source, source + size);
          } else {
            externalDataBuffers->back().push_back(0);
          }
          buffs.push_back(externalDataBuffers->back().data());
        } else {
          buffs.push_back(source);
        }
        sizes.push_back(size);
      }
      sessionOptions.AddExternalInitializersFromFilesInMemory(paths, buffs, sizes);
    }
  }
}

void ParsePreferredOutputLocations(const Napi::Object options, const std::vector<std::string>& outputNames, std::vector<int>& preferredOutputLocations) {
  if (options.Has("preferredOutputLocation")) {
    auto polValue = options.Get("preferredOutputLocation");
    if (polValue.IsNull() || polValue.IsUndefined()) {
      return;
    }
    if (polValue.IsString()) {
      DataLocation location = ParseDataLocation(polValue.As<Napi::String>().Utf8Value());
      ORT_NAPI_THROW_TYPEERROR_IF(location == DATA_LOCATION_NONE, options.Env(),
                                  "Invalid argument: preferredOutputLocation must be an array or a valid string.");

      if (location == DATA_LOCATION_GPU_BUFFER || location == DATA_LOCATION_ML_TENSOR) {
        preferredOutputLocations.resize(outputNames.size(), location);
      }
    } else if (polValue.IsObject()) {
      preferredOutputLocations.resize(outputNames.size(), DATA_LOCATION_CPU);

      auto pol = polValue.As<Napi::Object>();
      for (const auto& nameIter : pol.GetPropertyNames()) {
        Napi::Value nameVar = nameIter.second;
        std::string name = nameVar.As<Napi::String>().Utf8Value();
        // find the name in outputNames
        auto it = std::find(outputNames.begin(), outputNames.end(), name);
        ORT_NAPI_THROW_TYPEERROR_IF(it == outputNames.end(), options.Env(),
                                    "Invalid argument: \"", name, "\" is not a valid output name.");

        Napi::Value value = pol.Get(nameVar);
        DataLocation location = DATA_LOCATION_NONE;
        ORT_NAPI_THROW_TYPEERROR_IF(!value.IsString() || (location = ParseDataLocation(value.As<Napi::String>().Utf8Value())) == DATA_LOCATION_NONE,
                                    options.Env(),
                                    "Invalid argument: preferredOutputLocation[\"", name, "\"] must be a valid string.");

        size_t index = it - outputNames.begin();
        preferredOutputLocations[index] = location;
      }

      if (std::all_of(preferredOutputLocations.begin(), preferredOutputLocations.end(), [](int loc) { return loc == DATA_LOCATION_CPU; })) {
        preferredOutputLocations.clear();
      }
    } else {
      ORT_NAPI_THROW_TYPEERROR(options.Env(), "Invalid argument: preferredOutputLocation must be an array or a valid string.");
    }
  }
}
