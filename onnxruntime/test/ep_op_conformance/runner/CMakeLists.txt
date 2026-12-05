# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# Standalone EP op conformance runner.

# A flat directory of ORT's public C/C++ API headers, as in an ORT release package's include directory. An EP op
# conformance kit contains them in ort_include; ORT's own build supplies its current headers.
if(NOT DEFINED EP_OP_CONFORMANCE_ORT_INCLUDE_DIR)
  set(EP_OP_CONFORMANCE_ORT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ort_include")
endif()
if(NOT EXISTS "${EP_OP_CONFORMANCE_ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h")
  message(FATAL_ERROR "No ORT public headers in EP_OP_CONFORMANCE_ORT_INCLUDE_DIR (${EP_OP_CONFORMANCE_ORT_INCLUDE_DIR}). "
                      "Set it to the include directory of an ORT release package, or of an ORT build.")
endif()

add_executable(ep_op_conformance_test_runner arguments.cc arguments.h main.cc)
ep_op_conformance_configure(ep_op_conformance_test_runner)
target_compile_definitions(ep_op_conformance_test_runner PRIVATE ORT_API_MANUAL_INIT)
target_include_directories(ep_op_conformance_test_runner PRIVATE "${EP_OP_CONFORMANCE_ORT_INCLUDE_DIR}")
target_link_libraries(ep_op_conformance_test_runner
  PRIVATE ep_op_conformance_library ep_op_conformance_common ${CMAKE_DL_LIBS})

if(EP_OP_CONFORMANCE_BUILD_TESTS)
  add_executable(ep_op_conformance_runner_unit_tests arguments.cc arguments.h test/arguments_test.cc)
  ep_op_conformance_configure(ep_op_conformance_runner_unit_tests)
  target_include_directories(ep_op_conformance_runner_unit_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(ep_op_conformance_runner_unit_tests
    PRIVATE ep_op_conformance_library ep_op_conformance_common GTest::gtest_main)
  add_test(NAME ep_op_conformance_runner_unit_tests COMMAND ep_op_conformance_runner_unit_tests)
endif()
