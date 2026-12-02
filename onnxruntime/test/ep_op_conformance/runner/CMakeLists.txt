# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# Standalone EP op conformance runner.

add_executable(ep_op_conformance_test_runner arguments.cc arguments.h main.cc)
ep_op_conformance_configure(ep_op_conformance_test_runner)
target_compile_definitions(ep_op_conformance_test_runner PRIVATE ORT_API_MANUAL_INIT)
target_include_directories(ep_op_conformance_test_runner PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/ort_1_24_4")
target_link_libraries(ep_op_conformance_test_runner PRIVATE ep_op_conformance_library ${CMAKE_DL_LIBS})

if(EP_OP_CONFORMANCE_BUILD_TESTS)
  add_executable(ep_op_conformance_runner_unit_tests arguments.cc arguments.h test/arguments_test.cc)
  ep_op_conformance_configure(ep_op_conformance_runner_unit_tests)
  target_include_directories(ep_op_conformance_runner_unit_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(ep_op_conformance_runner_unit_tests PRIVATE ep_op_conformance_library GTest::gtest_main)
  add_test(NAME ep_op_conformance_runner_unit_tests COMMAND ep_op_conformance_runner_unit_tests)
endif()
