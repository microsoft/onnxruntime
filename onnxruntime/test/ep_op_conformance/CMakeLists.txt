cmake_minimum_required(VERSION 3.28)
project(ort_ep_op_conformance LANGUAGES CXX)

if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 20)
elseif(CMAKE_CXX_STANDARD STREQUAL "98" OR CMAKE_CXX_STANDARD LESS 20)
  message(FATAL_ERROR "EP op conformance requires at least C++20")
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(EP_OP_CONFORMANCE_BUILD_TESTS "Build conformance infrastructure self-tests" ON)

set(EP_OP_CONFORMANCE_ORT_INCLUDE_DIR "" CACHE PATH "Public headers from the SDK matching the ORT runtime under test")
set(EP_OP_CONFORMANCE_JSON_INCLUDE_DIR "" CACHE PATH "Directory containing nlohmann/json.hpp")
set(EP_OP_CONFORMANCE_ONNX_PROTO_INCLUDE_DIR "" CACHE PATH "Directory containing generated onnx/onnx-ml.pb.h")
set(EP_OP_CONFORMANCE_PROTOBUF_INCLUDE_DIR "" CACHE PATH "Matching protobuf include directory")
set(EP_OP_CONFORMANCE_ONNX_PROTO_LIBRARY "" CACHE FILEPATH "Static ONNX protobuf library")
set(EP_OP_CONFORMANCE_PROTOBUF_LIBRARY "" CACHE FILEPATH "Matching static protobuf library")
set(explicit_dependency_options
  EP_OP_CONFORMANCE_JSON_INCLUDE_DIR
  EP_OP_CONFORMANCE_ONNX_PROTO_INCLUDE_DIR
  EP_OP_CONFORMANCE_PROTOBUF_INCLUDE_DIR
  EP_OP_CONFORMANCE_ONNX_PROTO_LIBRARY
  EP_OP_CONFORMANCE_PROTOBUF_LIBRARY)

if(NOT EP_OP_CONFORMANCE_ORT_INCLUDE_DIR OR
   NOT EXISTS "${EP_OP_CONFORMANCE_ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h")
  message(FATAL_ERROR
    "Set EP_OP_CONFORMANCE_ORT_INCLUDE_DIR to the public headers from the SDK matching the ORT runtime under test")
endif()

set(has_explicit_dependencies OFF)
foreach(dependency IN LISTS explicit_dependency_options)
  if(${dependency})
    set(has_explicit_dependencies ON)
  endif()
endforeach()

if(has_explicit_dependencies)
  foreach(dependency IN LISTS explicit_dependency_options)
    if(NOT ${dependency})
      message(FATAL_ERROR "Set all dependency paths or leave all unset to fetch them; missing ${dependency}")
    endif()
  endforeach()
else()
  include(FetchContent)
  set(protobuf_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(protobuf_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(protobuf_MSVC_STATIC_RUNTIME OFF CACHE BOOL "" FORCE)
  set(protobuf_WITH_ZLIB OFF CACHE BOOL "" FORCE)
  set(protobuf_INSTALL ON CACHE BOOL "" FORCE)
  FetchContent_Declare(protobuf
    URL https://codeload.github.com/protocolbuffers/protobuf/tar.gz/refs/tags/v21.12
    URL_HASH SHA256=22fdaf641b31655d4b2297f9981fa5203b2866f8332d3c6333f6b0107bb320de
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(protobuf)

  set(ONNX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(ONNX_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
  set(ONNX_USE_LITE_PROTO ON CACHE BOOL "" FORCE)
  set(ONNX_ML ON CACHE BOOL "" FORCE)
  set(ONNX_GEN_PB_TYPE_STUBS OFF CACHE BOOL "" FORCE)
  set(ONNX_USE_PROTOBUF_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(onnx
    URL https://codeload.github.com/onnx/onnx/tar.gz/refs/tags/v1.17.0
    URL_HASH SHA256=8d5e983c36037003615e5a02d36b18fc286541bf52de1a78f6cf9f32005a820e
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_Declare(nlohmann_json
    URL https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.11.3
    URL_HASH SHA256=0d8ef5af7f9794e3263480193c491549b2ba6cc74bb018906202ada498a79406
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(onnx nlohmann_json)
  set(EP_OP_CONFORMANCE_JSON_INCLUDE_DIR "$<TARGET_PROPERTY:nlohmann_json::nlohmann_json,INTERFACE_INCLUDE_DIRECTORIES>")
  set(EP_OP_CONFORMANCE_ONNX_PROTO_INCLUDE_DIR "$<TARGET_PROPERTY:onnx_proto,INTERFACE_INCLUDE_DIRECTORIES>")
  set(EP_OP_CONFORMANCE_PROTOBUF_INCLUDE_DIR "$<TARGET_PROPERTY:protobuf::libprotobuf-lite,INTERFACE_INCLUDE_DIRECTORIES>")
  set(EP_OP_CONFORMANCE_ONNX_PROTO_LIBRARY onnx_proto)
  set(EP_OP_CONFORMANCE_PROTOBUF_LIBRARY protobuf::libprotobuf-lite)
endif()

add_executable(ep_op_conformance_test_runner runner/main.cc)
target_compile_definitions(ep_op_conformance_test_runner PRIVATE ORT_API_MANUAL_INIT ONNX_ML=1 ONNX_API=)
target_include_directories(ep_op_conformance_test_runner SYSTEM PRIVATE
  "${EP_OP_CONFORMANCE_ORT_INCLUDE_DIR}"
  "${EP_OP_CONFORMANCE_JSON_INCLUDE_DIR}"
  "${EP_OP_CONFORMANCE_ONNX_PROTO_INCLUDE_DIR}"
  "${EP_OP_CONFORMANCE_PROTOBUF_INCLUDE_DIR}")
target_link_libraries(ep_op_conformance_test_runner PRIVATE
  "${EP_OP_CONFORMANCE_ONNX_PROTO_LIBRARY}" "${EP_OP_CONFORMANCE_PROTOBUF_LIBRARY}" ${CMAKE_DL_LIBS})

if(MSVC)
  target_compile_options(ep_op_conformance_test_runner PRIVATE /W4 /WX)
endif()

if(EP_OP_CONFORMANCE_BUILD_TESTS)
  enable_testing()
  add_executable(ep_op_conformance_comparison_test runner/comparison_test.cc)
  if(MSVC)
    target_compile_options(ep_op_conformance_comparison_test PRIVATE /W4 /WX)
  endif()
  add_test(NAME ep_op_conformance_comparison COMMAND ep_op_conformance_comparison_test)
endif()
