# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# The EP op conformance library, shared by the standalone runner (../runner) and ONNX Runtime's
# onnxruntime_provider_test.

# Public headers are under include/ort_ep_op_conformance; everything else in this directory is internal.

add_library(ep_op_conformance_library STATIC
  include/ort_ep_op_conformance/case.h
  include/ort_ep_op_conformance/ep_case_runner.h
  include/ort_ep_op_conformance/profile.h
  include/ort_ep_op_conformance/report.h
  include/ort_ep_op_conformance/status.h
  case.cc
  case_id.cc
  case_id.h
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
ep_op_conformance_configure(ep_op_conformance_library)
target_compile_features(ep_op_conformance_library PUBLIC cxx_std_${ep_op_conformance_cxx_standard})
target_include_directories(ep_op_conformance_library PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ep_op_conformance_library PUBLIC onnx_proto nlohmann_json::nlohmann_json)
# The comparison rounds the relative tolerance and the tolerance sum separately, as documented; a fused multiply-add
# would skip the first rounding and could change a verdict at the boundary.
set_source_files_properties(comparison.cc PROPERTIES
  COMPILE_OPTIONS "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-ffp-contract=off>")

if(EP_OP_CONFORMANCE_BUILD_TESTS)
  add_executable(ep_op_conformance_unit_tests
    test/case_test.cc
    test/comparison_test.cc
    test/ep_case_runner_test.cc
    test/profile_test.cc
    test/status_test.cc
    test/tensor_proto_test.cc
    test/test_util.h)
  ep_op_conformance_configure(ep_op_conformance_unit_tests)
  target_link_libraries(ep_op_conformance_unit_tests PRIVATE ep_op_conformance_library GTest::gtest_main)
  add_test(NAME ep_op_conformance_unit_tests COMMAND ep_op_conformance_unit_tests)
endif()
