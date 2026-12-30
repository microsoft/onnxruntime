# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# Check that the options are properly set for
# the fuzzing project
if (onnxruntime_FUZZ_ENABLED)
    message(STATUS "Building dependency protobuf-mutator and libfuzzer")

    # set the options used to control the protobuf-mutator build
    set(PROTOBUF_LIBRARIES ${PROTOBUF_LIB})
    set(LIB_PROTO_MUTATOR_TESTING OFF)

    # include the protobuf-mutator CMakeLists.txt rather than the projects CMakeLists.txt to avoid target clashes
    # with google test
    add_subdirectory("external/libprotobuf-mutator/src")

    # add the appropriate include directory and compilation flags
    # needed by the protobuf-mutator target and the libfuzzer
    set(PROTOBUF_MUT_INCLUDE_DIRS "external/libprotobuf-mutator")
    onnxruntime_add_include_to_target(protobuf-mutator ${PROTOBUF_LIB})
    onnxruntime_add_include_to_target(protobuf-mutator-libfuzzer ${PROTOBUF_LIB})
    target_include_directories(protobuf-mutator PRIVATE ${INCLUDE_DIRECTORIES} ${PROTOBUF_MUT_INCLUDE_DIRS})
    target_include_directories(protobuf-mutator-libfuzzer PRIVATE ${INCLUDE_DIRECTORIES} ${PROTOBUF_MUT_INCLUDE_DIRS})

    # clang-cl reports CMAKE_CXX_COMPILER_ID "Clang" but takes MSVC-style options.
    if (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        target_compile_options(protobuf-mutator PRIVATE "/wd4244" "/wd4245" "/wd4267" "/wd4100" "/wd4456")
        target_compile_options(protobuf-mutator-libfuzzer PRIVATE "/wd4146" "/wd4267")
    else()
        target_compile_options(protobuf-mutator PRIVATE
            -Wno-shorten-64-to-32
            -Wno-conversion
            -Wno-sign-compare
            -Wno-unused-parameter
            -Wno-shadow
            -Wno-unused
            -fexceptions
        )
        target_compile_options(protobuf-mutator-libfuzzer PRIVATE
            -Wno-shorten-64-to-32
            -Wno-conversion
            -Wno-unused
            -fexceptions
        )
    endif()

    # add Fuzzing Engine Build Configuration
    message(STATUS "Building Fuzzing engine")

    # set Fuzz root directory
    set(SEC_FUZZ_ROOT ${TEST_SRC_DIR}/fuzzing)

    # Security fuzzing engine src file reference
    set(SEC_FUZ_SRC "${SEC_FUZZ_ROOT}/src/BetaDistribution.cpp"
                    "${SEC_FUZZ_ROOT}/src/OnnxPrediction.cpp"
                    "${SEC_FUZZ_ROOT}/src/testlog.cpp"
                    "${SEC_FUZZ_ROOT}/src/test.cpp")

    # compile the executables
    onnxruntime_add_executable(onnxruntime_security_fuzz ${SEC_FUZ_SRC})

    # compile with at least c++17
    target_compile_features(onnxruntime_security_fuzz PUBLIC cxx_std_17)

    # Security fuzzing engine header file reference
    onnxruntime_add_include_to_target(onnxruntime_security_fuzz onnx onnxruntime)

    # Assign all include to one variable
    set(SEC_FUZ_INC "${SEC_FUZZ_ROOT}/include")
    set(INCLUDE_FILES ${SEC_FUZ_INC} "$<TARGET_PROPERTY:protobuf-mutator,INCLUDE_DIRECTORIES>")

    # add all these include directory to the Fuzzing engine
    target_include_directories(onnxruntime_security_fuzz PRIVATE ${INCLUDE_FILES})

    # add link libraries to the project
    target_link_libraries(onnxruntime_security_fuzz onnx_proto onnxruntime protobuf-mutator ${PROTOBUF_LIB})

    # add the dependencies
    add_dependencies(onnxruntime_security_fuzz onnx_proto onnxruntime protobuf-mutator ${PROTOBUF_LIB})

    # copy the shared libraries (DLLs on Windows, SOs on Linux) to the execution directory
    add_custom_command(TARGET onnxruntime_security_fuzz POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:onnxruntime>  $<TARGET_FILE_DIR:onnxruntime_security_fuzz>
        COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:${PROTOBUF_LIB}>  $<TARGET_FILE_DIR:onnxruntime_security_fuzz>)

    # libFuzzer-based fuzzers.
    #
    # On Windows, the ONNX Runtime libraries that make up onnxruntime.dll, plus ONNX itself, are compiled with
    # sanitizer coverage so that libFuzzer gets feedback from the code under test, and each harness is compiled
    # with coverage too. The AddressSanitizer runtime implements coverage callbacks that the instrumented code calls,
    # so these targets are only built when AddressSanitizer is enabled (build.py --enable_address_sanitizer).
    set(onnxruntime_LIBFUZZER_SUPPORTED OFF)
    set(onnxruntime_LIBFUZZER_COVERAGE_COMPILE_OPTIONS)
    set(onnxruntime_LIBFUZZER_COVERAGE_LINK_LIBRARIES)
    set(onnxruntime_LIBFUZZER_HARNESS_COMPILE_OPTIONS)
    set(onnxruntime_LIBFUZZER_HARNESS_LINK_OPTIONS)
    set(onnxruntime_LIBFUZZER_HARNESS_LINK_LIBRARIES)
    set(onnxruntime_LIBFUZZER_RUNTIME_FILES)

    if (WIN32)
        if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
            if (NOT "${CMAKE_C_FLAGS} ${CMAKE_CXX_FLAGS}" MATCHES "[-/]fsanitize=address")
                message(STATUS "Skipping the libFuzzer-based fuzzers: they require AddressSanitizer.")
            else()
                set(onnxruntime_LIBFUZZER_SUPPORTED ON)
                # /fsanitize-coverage options must be passed individually. The instrumentation adds sections to every
                # object file, so large ones need /bigobj, and together with AddressSanitizer it makes the optimizer
                # report spurious unreachable code (C4702) in Abseil headers.
                set(onnxruntime_LIBFUZZER_COVERAGE_COMPILE_OPTIONS
                    /fsanitize-coverage=inline-8bit-counters
                    /fsanitize-coverage=edge
                    /fsanitize-coverage=trace-cmp
                    /fsanitize-coverage=trace-div
                    /bigobj
                    /wd4702)
                # The sancov runtime registers each module's coverage counters with libFuzzer at run time, which lets
                # libFuzzer in the harness executable see coverage from onnxruntime.dll. Every binary that links
                # instrumented code needs it, so it is added as a usage requirement of the instrumented libraries.
                # /fsanitize=fuzzer adds it to the harnesses by itself.
                if (CMAKE_MSVC_RUNTIME_LIBRARY AND NOT CMAKE_MSVC_RUNTIME_LIBRARY MATCHES "DLL")
                    set(onnxruntime_LIBFUZZER_COVERAGE_LINK_LIBRARIES "libsancov$<$<CONFIG:Debug>:d>.lib")
                else()
                    set(onnxruntime_LIBFUZZER_COVERAGE_LINK_LIBRARIES "sancov$<$<CONFIG:Debug>:d>.lib")
                endif()
                set(onnxruntime_LIBFUZZER_HARNESS_COMPILE_OPTIONS /fsanitize=fuzzer)
                # The AddressSanitizer runtime of this compiler is copied next to the fuzzers, so that they run without
                # a Visual Studio environment. The runtime of another MSVC version fails at startup.
                cmake_path(GET CMAKE_CXX_COMPILER PARENT_PATH msvc_compiler_dir)
                file(GLOB onnxruntime_LIBFUZZER_RUNTIME_FILES
                     "${msvc_compiler_dir}/clang_rt.asan*_dynamic-*.dll" "${msvc_compiler_dir}/clang_rt.asan*_dynamic-*.pdb")
                if (NOT onnxruntime_LIBFUZZER_RUNTIME_FILES)
                    message(FATAL_ERROR "The MSVC AddressSanitizer runtime DLL is missing from '${msvc_compiler_dir}'.")
                endif()
            endif()
        elseif (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
            if (NOT onnxruntime_ENABLE_CLANG_CL_ADDRESS_SANITIZER)
                message(STATUS "Skipping the libFuzzer-based fuzzers: they require AddressSanitizer.")
            else()
                set(onnxruntime_LIBFUZZER_SUPPORTED ON)
                # Only inline counters and the PC table: clang's coverage callbacks (trace-cmp, indirect-calls,
                # trace-pc-guard, all part of -fsanitize=fuzzer) break C++ exception handling on Windows, which ONNX
                # Runtime uses for errors. Catch handlers are emitted empty, so a caught exception ends the process
                # (https://github.com/llvm/llvm-project/issues/212404). The coverage symbols in onnxruntime.dll resolve
                # to the AddressSanitizer runtime DLL.
                set(onnxruntime_LIBFUZZER_COVERAGE_COMPILE_OPTIONS -fsanitize-coverage=inline-8bit-counters,pc-table)
                set(onnxruntime_LIBFUZZER_HARNESS_COMPILE_OPTIONS ${onnxruntime_LIBFUZZER_COVERAGE_COMPILE_OPTIONS})
                # clang-cl objects do not reference the libFuzzer runtime and ONNX Runtime links with link.exe, so the
                # harnesses link it explicitly. LLVM's libFuzzer runtime is built with the static CRT and without the
                # STL's AddressSanitizer annotations, which conflicts with the harnesses' /MD and annotated STL
                # (LNK2038). The /MD build of libFuzzer that the MSVC tools ship has neither conflict and works with
                # clang's AddressSanitizer runtime.
                # libFuzzer detects optional callbacks such as LLVMFuzzerInitialize by comparing function addresses,
                # which incremental linking thunks break.
                # The AddressSanitizer runtime forwards coverage callbacks to libFuzzer only once the harness has
                # initialized, so onnxruntime.dll is delay-loaded to register its coverage counters after that.
                onnxruntime_get_msvc_tools_root(msvc_tools_root)
                set(msvc_libfuzzer_lib "${msvc_tools_root}/lib/x64/clang_rt.fuzzer_MD-x86_64.lib")
                if (NOT EXISTS "${msvc_libfuzzer_lib}")
                    message(FATAL_ERROR "The MSVC libFuzzer runtime '${msvc_libfuzzer_lib}' is missing.")
                endif()
                cmake_path(NATIVE_PATH msvc_libfuzzer_lib native_msvc_libfuzzer_lib)
                set(onnxruntime_LIBFUZZER_HARNESS_LINK_OPTIONS
                    "/WHOLEARCHIVE:${native_msvc_libfuzzer_lib}"
                    /INCREMENTAL:NO
                    "/DELAYLOAD:$<TARGET_FILE_NAME:onnxruntime>")
                set(onnxruntime_LIBFUZZER_HARNESS_LINK_LIBRARIES delayimp.lib)
            endif()
        else()
            message(STATUS "Skipping the libFuzzer-based fuzzers: ${CMAKE_CXX_COMPILER_ID} is not supported on Windows.")
        endif()
    elseif (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        set(onnxruntime_LIBFUZZER_SUPPORTED ON)
        set(onnxruntime_LIBFUZZER_HARNESS_LINK_LIBRARIES -fsanitize=fuzzer,address)
    endif()

    if (onnxruntime_LIBFUZZER_SUPPORTED)
        if (onnxruntime_LIBFUZZER_COVERAGE_COMPILE_OPTIONS)
            foreach(fuzz_coverage_target IN LISTS onnxruntime_INTERNAL_LIBRARIES ITEMS onnx)
                if (NOT TARGET ${fuzz_coverage_target})
                    continue()
                endif()
                get_target_property(fuzz_coverage_target_imported ${fuzz_coverage_target} IMPORTED)
                get_target_property(fuzz_coverage_target_type ${fuzz_coverage_target} TYPE)
                if (fuzz_coverage_target_imported OR
                    NOT fuzz_coverage_target_type MATCHES "^(STATIC|OBJECT)_LIBRARY$")
                    continue()
                endif()
                # Only C and C++ sources; MLAS also contains assembly sources.
                target_compile_options(${fuzz_coverage_target} PRIVATE
                    "$<$<COMPILE_LANGUAGE:C,CXX>:${onnxruntime_LIBFUZZER_COVERAGE_COMPILE_OPTIONS}>")
                if (onnxruntime_LIBFUZZER_COVERAGE_LINK_LIBRARIES)
                    set_property(TARGET ${fuzz_coverage_target} APPEND PROPERTY
                        INTERFACE_LINK_LIBRARIES ${onnxruntime_LIBFUZZER_COVERAGE_LINK_LIBRARIES})
                endif()
            endforeach()
        endif()

        if (onnxruntime_LIBFUZZER_RUNTIME_FILES)
            # The harnesses are built next to onnxruntime.dll. One target copies the files, so that harnesses built in
            # parallel do not write them concurrently.
            add_custom_target(onnxruntime_libfuzzer_runtime
                COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:onnxruntime>
                COMMAND ${CMAKE_COMMAND} -E copy_if_different ${onnxruntime_LIBFUZZER_RUNTIME_FILES}
                        $<TARGET_FILE_DIR:onnxruntime>
                VERBATIM)
            set_target_properties(onnxruntime_libfuzzer_runtime PROPERTIES FOLDER "ONNXRuntimeTest")
        endif()

        function(onnxruntime_add_libfuzzer_executable target_name)
            onnxruntime_add_executable(${target_name} ${ARGN})
            if (TARGET onnxruntime_libfuzzer_runtime)
                add_dependencies(${target_name} onnxruntime_libfuzzer_runtime)
            endif()
            target_include_directories(${target_name} PRIVATE "${SEC_FUZZ_ROOT}/ort_libfuzzer")
            target_compile_options(${target_name} PRIVATE ${onnxruntime_LIBFUZZER_HARNESS_COMPILE_OPTIONS})
            target_link_options(${target_name} PRIVATE ${onnxruntime_LIBFUZZER_HARNESS_LINK_OPTIONS})
            target_link_libraries(${target_name} PRIVATE onnxruntime ${onnxruntime_LIBFUZZER_HARNESS_LINK_LIBRARIES})
            set_target_properties(${target_name} PROPERTIES FOLDER "ONNXRuntimeTest")
            add_custom_command(TARGET ${target_name} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:onnxruntime> $<TARGET_FILE_DIR:${target_name}>)
        endfunction()

        set(LIBFUZZER_COMMON_SRC "${SEC_FUZZ_ROOT}/ort_libfuzzer/fuzz_session.h"
                                 "${SEC_FUZZ_ROOT}/ort_libfuzzer/fuzz_session.cc")

        # ONNX model bytes -> session creation -> one inference run.
        message(STATUS "Building libFuzzer-based ONNX model fuzzer")
        onnxruntime_add_libfuzzer_executable(onnxruntime_libfuzzer_fuzz
            ${LIBFUZZER_COMMON_SRC} "${SEC_FUZZ_ROOT}/ort_libfuzzer/OrtLibfuzzer.cpp")

        # ORT format (flatbuffers) model bytes -> session creation -> one inference run.
        message(STATUS "Building libFuzzer-based ORT format model fuzzer")
        onnxruntime_add_libfuzzer_executable(onnxruntime_ort_format_libfuzzer
            ${LIBFUZZER_COMMON_SRC} "${SEC_FUZZ_ROOT}/ort_libfuzzer/ort_format_libfuzzer.cc")

        # Structure-aware ONNX ModelProto mutation with libprotobuf-mutator.
        message(STATUS "Building libProtoBufFuzzer-based fuzzer")
        onnxruntime_add_libfuzzer_executable(onnxruntime_proto_libfuzzer
            ${LIBFUZZER_COMMON_SRC} "${SEC_FUZZ_ROOT}/ort_libfuzzer/OrtProtoLibfuzzer.cpp")
        onnxruntime_add_include_to_target(onnxruntime_proto_libfuzzer onnx)
        target_include_directories(onnxruntime_proto_libfuzzer PRIVATE ${INCLUDE_FILES})
        target_link_libraries(onnxruntime_proto_libfuzzer PRIVATE
            onnx_proto protobuf-mutator protobuf-mutator-libfuzzer ${PROTOBUF_LIB})

        # Single-operator graphs built with the Model Editor API, as WebNN builds them -> one inference run. Minimal
        # builds do not include the Model Editor API.
        if (NOT onnxruntime_MINIMAL_BUILD)
            message(STATUS "Building libFuzzer-based single operator fuzzer")
            onnxruntime_add_libfuzzer_executable(onnxruntime_single_op_libfuzzer
                ${LIBFUZZER_COMMON_SRC} "${SEC_FUZZ_ROOT}/ort_libfuzzer/single_op_libfuzzer.cc")
        endif()
    endif()
endif()
