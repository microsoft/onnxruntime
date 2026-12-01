# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# The EP op conformance library, shared by the standalone runner (../runner) and ONNX Runtime's
# onnxruntime_provider_test. The including project must provide the onnx_proto and nlohmann_json::nlohmann_json
# targets, and applies its own compile settings to the target. Public headers are under
# include/ort_ep_op_conformance; everything else in this directory is internal.

add_library(ep_op_conformance_library STATIC
  include/ort_ep_op_conformance/case.h
  include/ort_ep_op_conformance/ep_case_runner.h
  include/ort_ep_op_conformance/profile.h
  include/ort_ep_op_conformance/report.h
  include/ort_ep_op_conformance/status.h
  case.cc
  comparison.cc
  comparison.h
  ep_case_runner.cc
  json_util.cc
  json_util.h
  onnx_proto.h
  profile.cc
  report.cc
  tensor_proto.cc
  tensor_proto.h)
target_compile_features(ep_op_conformance_library PUBLIC cxx_std_20)
target_include_directories(ep_op_conformance_library
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ep_op_conformance_library PUBLIC onnx_proto nlohmann_json::nlohmann_json)
