# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# Standalone EP op conformance runner.

# Build against the bundled ORT API headers only. A parent build such as ONNX Runtime adds its own, newer headers as
# directory-wide include directories, which would otherwise be searched first.
set_property(DIRECTORY PROPERTY INCLUDE_DIRECTORIES "")

add_executable(ep_op_conformance_test_runner main.cc)
ep_op_conformance_configure(ep_op_conformance_test_runner)
target_compile_definitions(ep_op_conformance_test_runner PRIVATE ORT_API_MANUAL_INIT)
target_include_directories(ep_op_conformance_test_runner SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/ort_1_24_4")
target_link_libraries(ep_op_conformance_test_runner PRIVATE ep_op_conformance_library ${CMAKE_DL_LIBS})
