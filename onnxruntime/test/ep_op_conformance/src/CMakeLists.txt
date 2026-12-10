# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# EP op conformance: runs ONNX Runtime's portable operator test cases on an execution provider (EP), checking that
# every node is assigned to the EP and that the outputs match the expected outputs.
#
# Built on its own, as from an EP op conformance kit, this project fetches its dependencies. Within ONNX Runtime's
# build, ONNX Runtime provides the dependency targets and adds its own compile settings.

cmake_minimum_required(VERSION 3.28)
project(ort_ep_op_conformance LANGUAGES CXX)

option(EP_OP_CONFORMANCE_BUILD_RUNNER "Build the standalone EP op conformance runner" ON)
option(EP_OP_CONFORMANCE_BUILD_TESTS "Build EP op conformance infrastructure self-tests" ON)

# The minimum C++ standard this project's code requires.
set(ep_op_conformance_cxx_standard 20)

# Ensure one C++ standard for the whole build. Abseil requires everything that uses it to share one.
if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD ${ep_op_conformance_cxx_standard})
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

# Abseil itself rejects standards older than C++17. A simple numeric comparison with CMAKE_CXX_STANDARD works for C++17
# and later.
if(CMAKE_CXX_STANDARD LESS ep_op_conformance_cxx_standard)
  message(FATAL_ERROR "EP op conformance requires C++${ep_op_conformance_cxx_standard} or newer; "
                      "CMAKE_CXX_STANDARD is ${CMAKE_CXX_STANDARD}")
endif()

if(PROJECT_IS_TOP_LEVEL)
  # Keep versions and archives aligned with ORT's cmake/deps.txt so standalone and in-repo builds match.
  include(FetchContent)
  block(SCOPE_FOR VARIABLES)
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
endif()

# Configuration for this project's targets.
function(ep_op_conformance_configure target)
  target_compile_features(${target} PRIVATE cxx_std_${ep_op_conformance_cxx_standard})
  # Warnings are errors; a newer compiler's new warnings can be ignored with cmake --compile-no-warning-as-error.
  set_target_properties(${target} PROPERTIES COMPILE_WARNING_AS_ERROR ON)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra)
  endif()
endfunction()

if(EP_OP_CONFORMANCE_BUILD_TESTS)
  enable_testing()
endif()

if(NOT PROJECT_IS_TOP_LEVEL)
  # Don't inherit a parent build's directory-wide include directories, so that this build sees the same headers as a
  # standalone build of an EP op conformance kit. In ONNX Runtime's build they include ORT source directories, which
  # are not ORT's public headers. The library gets its dependencies' include directories from their targets.
  set_property(DIRECTORY PROPERTY INCLUDE_DIRECTORIES "")
endif()

# As in ONNX Runtime, sources include this project's headers by their paths from here, for example
# "library/json_util.h". The library's public headers are included as "ort_ep_op_conformance/<header>" instead,
# through the library's own include directory, which is all that consumers of the library see.
include_directories("${CMAKE_CURRENT_SOURCE_DIR}")

add_subdirectory(library)

if(EP_OP_CONFORMANCE_BUILD_RUNNER)
  add_subdirectory(runner)
endif()
