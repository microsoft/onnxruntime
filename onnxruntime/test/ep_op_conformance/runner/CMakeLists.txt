# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

cmake_minimum_required(VERSION 3.28)
project(ort_ep_op_conformance LANGUAGES CXX)

option(EP_OP_CONFORMANCE_BUILD_TESTS "Build conformance infrastructure self-tests" ON)

set(cxx_standard_version 20)
set(cxx_standard_compile_feature cxx_std_${cxx_standard_version})

# Within an ORT build, ORT's earlier declarations of these names take precedence (fetched or found via vcpkg).
# Keep versions and archives aligned with ORT's cmake/deps.txt so standalone and in-repo builds match.
include(FetchContent)
block(SCOPE_FOR VARIABLES)
  # Abseil requires everything using it to share one explicitly configured C++ >= 17 standard.
  if(NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD ${cxx_standard_version})
  endif()

  set(ABSL_PROPAGATE_CXX_STD ON)
  set(ABSL_BUILD_TESTING OFF)
  FetchContent_Declare(abseil_cpp
    URL https://github.com/abseil/abseil-cpp/archive/refs/tags/20250814.0.zip
    URL_HASH SHA256=b2bdcf6682d8cb53df365bcc5d6c318a22e55821d9978a10fdb61404c026daff
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)

  set(protobuf_BUILD_TESTS OFF)
  set(protobuf_BUILD_SHARED_LIBS OFF)
  set(protobuf_MSVC_STATIC_RUNTIME OFF)
  set(protobuf_WITH_ZLIB OFF)
  set(protobuf_INSTALL OFF)
  FetchContent_Declare(protobuf
    URL https://github.com/protocolbuffers/protobuf/releases/download/v33.6/protobuf-33.6.tar.gz
    URL_HASH SHA256=16498d7dc7967e9b100632138babd4b86b61592beeccdd556f67539d9c231355
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)

  set(ONNX_BUILD_TESTS OFF)
  set(ONNX_BUILD_PYTHON OFF)
  set(ONNX_USE_LITE_PROTO ON)
  set(ONNX_ML ON)
  set(ONNX_GEN_PB_TYPE_STUBS OFF)
  set(ONNX_USE_PROTOBUF_SHARED_LIBS OFF)
  set(ONNX_INSTALL OFF)
  FetchContent_Declare(onnx
    URL https://github.com/onnx/onnx/archive/refs/tags/v1.23.2.zip
    URL_HASH SHA256=8e1d61e61314c15fcb5a0b2ee512e7113428a47b4e7f0e525e22e9300981f938
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)

  FetchContent_Declare(nlohmann_json
    URL https://github.com/nlohmann/json/archive/refs/tags/v3.11.3.zip
    URL_HASH SHA256=04022b05d806eb5ff73023c280b68697d12b93e1b7267a0b22a1a39ec7578069
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)

  FetchContent_MakeAvailable(abseil_cpp protobuf onnx nlohmann_json)

  if(EP_OP_CONFORMANCE_BUILD_TESTS)
    FetchContent_Declare(googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.zip
      URL_HASH SHA256=40d4ec942217dcc84a9ebe2a68584ada7d4a33a8ee958755763278ea1c5e18ff
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(googletest)
  endif()
endblock()

if(TARGET libprotobuf-lite AND TARGET utf8_validity)
  # Protobuf's public headers include utf8_validity.h, but libprotobuf-lite links utf8_validity PRIVATE, so consumers
  # such as onnx_proto don't get its include directory.
  # To work around it, we append the utf8_validity to libprotobuf-lite's link interface.
  # ORT happens to patch protobuf to make this link PUBLIC, which is fine since duplicates in the link interface are
  # allowed.
  target_link_libraries(libprotobuf-lite INTERFACE utf8_validity)
endif()

if(NOT TARGET onnx_proto)
  add_library(onnx_proto ALIAS ONNX::onnx_proto)
endif()

# The shared conformance library is also compiled into ORT's provider tests for built-in EPs. Its public headers are
# under include/ort_ep_op_conformance; everything else in the library directory is internal.
set(ep_op_conformance_library_dir "${CMAKE_CURRENT_SOURCE_DIR}/../library")
set(ep_op_conformance_library_include_dir "${ep_op_conformance_library_dir}/include")
set(ep_op_conformance_library_sources
  "${ep_op_conformance_library_include_dir}/ort_ep_op_conformance/case.h"
  "${ep_op_conformance_library_include_dir}/ort_ep_op_conformance/ep_case_runner.h"
  "${ep_op_conformance_library_include_dir}/ort_ep_op_conformance/profile.h"
  "${ep_op_conformance_library_include_dir}/ort_ep_op_conformance/report.h"
  "${ep_op_conformance_library_include_dir}/ort_ep_op_conformance/status.h"
  "${ep_op_conformance_library_dir}/case.cc"
  "${ep_op_conformance_library_dir}/comparison.cc"
  "${ep_op_conformance_library_dir}/comparison.h"
  "${ep_op_conformance_library_dir}/ep_case_runner.cc"
  "${ep_op_conformance_library_dir}/json_util.cc"
  "${ep_op_conformance_library_dir}/json_util.h"
  "${ep_op_conformance_library_dir}/onnx_proto.h"
  "${ep_op_conformance_library_dir}/profile.cc"
  "${ep_op_conformance_library_dir}/report.cc"
  "${ep_op_conformance_library_dir}/tensor_proto.cc"
  "${ep_op_conformance_library_dir}/tensor_proto.h")

function(ep_op_conformance_configure target)
  target_compile_features(${target} PRIVATE ${cxx_standard_compile_feature})
  target_compile_definitions(${target} PRIVATE ONNX_ML=1 ONNX_API=)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /WX)
  endif()
endfunction()

add_library(ep_op_conformance_library STATIC ${ep_op_conformance_library_sources})
ep_op_conformance_configure(ep_op_conformance_library)
target_include_directories(ep_op_conformance_library
  PUBLIC "${ep_op_conformance_library_include_dir}"
  PRIVATE "${ep_op_conformance_library_dir}")
target_link_libraries(ep_op_conformance_library PUBLIC onnx_proto nlohmann_json::nlohmann_json)

add_executable(ep_op_conformance_test_runner main.cc)
ep_op_conformance_configure(ep_op_conformance_test_runner)
target_compile_definitions(ep_op_conformance_test_runner PRIVATE ORT_API_MANUAL_INIT)
target_include_directories(ep_op_conformance_test_runner SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/ort_1_24_4")
target_link_libraries(ep_op_conformance_test_runner PRIVATE ep_op_conformance_library ${CMAKE_DL_LIBS})

if(EP_OP_CONFORMANCE_BUILD_TESTS)
  enable_testing()
  add_executable(ep_op_conformance_unit_tests
    "${ep_op_conformance_library_dir}/test/case_test.cc"
    "${ep_op_conformance_library_dir}/test/comparison_test.cc"
    "${ep_op_conformance_library_dir}/test/ep_case_runner_test.cc"
    "${ep_op_conformance_library_dir}/test/profile_test.cc")
  ep_op_conformance_configure(ep_op_conformance_unit_tests)
  # The tests also exercise internal headers.
  target_include_directories(ep_op_conformance_unit_tests PRIVATE "${ep_op_conformance_library_dir}")
  target_link_libraries(ep_op_conformance_unit_tests PRIVATE ep_op_conformance_library GTest::gtest_main)
  add_test(NAME ep_op_conformance_unit_tests COMMAND ep_op_conformance_unit_tests)

  # Compile-only check that the library builds with C++ exceptions disabled.
  add_library(ep_op_conformance_library_no_exceptions OBJECT ${ep_op_conformance_library_sources})
  ep_op_conformance_configure(ep_op_conformance_library_no_exceptions)
  target_include_directories(ep_op_conformance_library_no_exceptions PRIVATE
    "${ep_op_conformance_library_include_dir}" "${ep_op_conformance_library_dir}")
  target_link_libraries(ep_op_conformance_library_no_exceptions PRIVATE onnx_proto nlohmann_json::nlohmann_json)
  target_compile_definitions(ep_op_conformance_library_no_exceptions PRIVATE JSON_NOEXCEPTION)
  if(MSVC)
    target_compile_definitions(ep_op_conformance_library_no_exceptions PRIVATE _HAS_EXCEPTIONS=0)
    target_compile_options(ep_op_conformance_library_no_exceptions PRIVATE /EHs-c-)
  else()
    target_compile_options(ep_op_conformance_library_no_exceptions PRIVATE -fno-exceptions)
  endif()
  add_dependencies(ep_op_conformance_unit_tests ep_op_conformance_library_no_exceptions)
endif()
