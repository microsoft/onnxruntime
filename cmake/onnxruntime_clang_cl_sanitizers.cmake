# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# Returns the directory that holds the clang-cl compiler-rt libraries (clang_rt.<runtime>-x86_64.lib and .dll), such as
# the sanitizer and libFuzzer runtimes, of the clang-cl that the Visual Studio ClangCL toolset selected. That may be
# Visual Studio's bundled LLVM or one that the LLVMInstallDir and LLVMToolsVersion MSBuild properties select.
function(onnxruntime_get_clang_cl_runtime_dir result_var)
  execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-resource-dir
                  OUTPUT_VARIABLE resource_dir ERROR_VARIABLE error_output RESULT_VARIABLE result
                  OUTPUT_STRIP_TRAILING_WHITESPACE)
  if (NOT result EQUAL 0 OR resource_dir STREQUAL "")
    message(FATAL_ERROR "Unable to determine the clang resource directory of '${CMAKE_CXX_COMPILER}':\n"
                        "${error_output}")
  endif()
  # Windows LLVM releases, including the one bundled with Visual Studio, keep the runtimes in lib/windows. Some report
  # a per-target directory from -print-runtime-dir that does not exist, so it is not used.
  cmake_path(SET runtime_dir NORMALIZE "${resource_dir}/lib/windows")
  if (NOT IS_DIRECTORY "${runtime_dir}")
    message(FATAL_ERROR "The clang runtime library directory '${runtime_dir}' of '${CMAKE_CXX_COMPILER}' is missing.")
  endif()
  set(${result_var} "${runtime_dir}" PARENT_SCOPE)
endfunction()

# Instruments C and C++ code with clang-cl AddressSanitizer and links the dynamic ASan runtime. This must run before
# any targets or dependencies are added. The options apply to targets rather than CMAKE_<LANG>_FLAGS so configure-time
# checks stay uninstrumented: clang-cl rejects ASan with the Debug CRT that try-compiles use by default, and MSBuild
# does not link the ASan runtime into them.
function(onnxruntime_configure_clang_cl_address_sanitizer)
  if (NOT (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"))
    message(FATAL_ERROR "onnxruntime_ENABLE_CLANG_CL_ADDRESS_SANITIZER requires the clang-cl compiler.")
  endif()
  # The x64 runtime names below match the clang-cl target check in CMakeLists.txt.
  if (NOT onnxruntime_target_platform STREQUAL "x64")
    message(FATAL_ERROR "clang-cl AddressSanitizer builds support only Windows x64 targets.")
  endif()
  # The static CRT needs a different runtime recipe for each LLVM version (LLVM 20 removed the static ASan runtime that
  # older releases use with it), so only the dynamic CRT is supported. The supported values all end in "DLL".
  if (CMAKE_MSVC_RUNTIME_LIBRARY AND NOT CMAKE_MSVC_RUNTIME_LIBRARY MATCHES "DLL$")
    message(FATAL_ERROR "clang-cl AddressSanitizer builds require the dynamic MSVC runtime "
                        "(CMAKE_MSVC_RUNTIME_LIBRARY is '${CMAKE_MSVC_RUNTIME_LIBRARY}').")
  endif()
  # clang-cl rejects AddressSanitizer with the debug CRT. Multi-config generators still list a Debug configuration,
  # where clang-cl reports the conflict on the first compile.
  get_property(is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
  if (NOT is_multi_config AND CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(FATAL_ERROR "clang-cl AddressSanitizer builds do not support the Debug configuration, which uses the debug "
                        "CRT. Use RelWithDebInfo.")
  endif()
  # vcpkg's AddressSanitizer triplets build the dependencies with MSVC's AddressSanitizer runtime.
  if (onnxruntime_USE_VCPKG)
    message(FATAL_ERROR "clang-cl AddressSanitizer builds do not support onnxruntime_USE_VCPKG.")
  endif()

  onnxruntime_get_clang_cl_runtime_dir(clang_runtime_dir)
  foreach(runtime_file IN ITEMS clang_rt.asan_dynamic-x86_64.lib clang_rt.asan_dynamic_runtime_thunk-x86_64.lib
                                clang_rt.asan_dynamic-x86_64.dll)
    if (NOT EXISTS "${clang_runtime_dir}/${runtime_file}")
      message(FATAL_ERROR "The clang-cl AddressSanitizer runtime file '${clang_runtime_dir}/${runtime_file}' is missing.")
    endif()
  endforeach()
  cmake_path(NATIVE_PATH clang_runtime_dir native_runtime_dir)
  message(STATUS "clang-cl AddressSanitizer runtime directory: ${native_runtime_dir}")

  # Clang's default stack-use-after-return instrumentation breaks MSVC C++ exception handling when a catch block
  # throws: the exception handler reads a null parent frame for the catch funclet and crashes. MSVC's AddressSanitizer
  # leaves this detection off unless /fsanitize-address-use-after-return is given, so turning it off matches it.
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-fsanitize=address>"
                      "$<$<COMPILE_LANGUAGE:C,CXX>:-fsanitize-address-use-after-return=never>")
  # The link.exe arguments that clang-cl itself passes for -fsanitize=address with /MD. MSBuild invokes link.exe
  # directly, so nothing adds them otherwise. Full paths keep the linker from resolving MSVC's ASan libraries, which
  # have the same names. /INFERASANLIBS:NO keeps link.exe from adding MSVC's ASan libraries as well.
  add_link_options("${native_runtime_dir}\\clang_rt.asan_dynamic-x86_64.lib"
                   "/INCLUDE:__asan_seh_interceptor"
                   "/WHOLEARCHIVE:${native_runtime_dir}\\clang_rt.asan_dynamic_runtime_thunk-x86_64.lib"
                   "/INFERASANLIBS:NO"
                   "/INCREMENTAL:NO")

  set_property(GLOBAL PROPERTY onnxruntime_CLANG_CL_ASAN_RUNTIME_DLL
               "${clang_runtime_dir}/clang_rt.asan_dynamic-x86_64.dll")
  cmake_language(DEFER CALL _onnxruntime_copy_clang_cl_asan_runtime_dll)
endfunction()

function(_onnxruntime_get_targets_recursive directory result_var)
  get_property(targets DIRECTORY "${directory}" PROPERTY BUILDSYSTEM_TARGETS)
  get_property(subdirectories DIRECTORY "${directory}" PROPERTY SUBDIRECTORIES)
  foreach(subdirectory IN LISTS subdirectories)
    _onnxruntime_get_targets_recursive("${subdirectory}" subdirectory_targets)
    list(APPEND targets ${subdirectory_targets})
  endforeach()
  set(${result_var} "${targets}" PARENT_SCOPE)
endfunction()

# Instrumented binaries load clang_rt.asan_dynamic-x86_64.dll. Without a copy next to them, the loader takes MSVC's ASan
# runtime DLL of the same name from PATH, which lacks entry points that they import, and shows an error dialog that
# blocks unattended test runs. Some test executables have their own output directories, and dependencies such as
# FlatBuffers build instrumented executables, so copy it next to every executable and DLL once all targets exist. A
# single target does the copies so that concurrently built projects do not write the same file.
function(_onnxruntime_copy_clang_cl_asan_runtime_dll)
  get_property(runtime_dll GLOBAL PROPERTY onnxruntime_CLANG_CL_ASAN_RUNTIME_DLL)
  _onnxruntime_get_targets_recursive("${CMAKE_CURRENT_SOURCE_DIR}" targets)
  set(copy_commands "")
  set(binary_targets "")
  foreach(target IN LISTS targets)
    get_target_property(target_type ${target} TYPE)
    if (target_type MATCHES "^(EXECUTABLE|SHARED_LIBRARY|MODULE_LIBRARY)$")
      list(APPEND copy_commands
           COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:${target}>"
           COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${runtime_dll}" "$<TARGET_FILE_DIR:${target}>")
      list(APPEND binary_targets ${target})
    endif()
  endforeach()
  add_custom_target(onnxruntime_clang_cl_asan_runtime ALL ${copy_commands} VERBATIM)
  # $<TARGET_FILE_DIR> adds no dependencies. Make each binary depend on the copies so that building only some targets
  # still deploys the runtime next to them.
  foreach(binary_target IN LISTS binary_targets)
    add_dependencies(${binary_target} onnxruntime_clang_cl_asan_runtime)
  endforeach()
endfunction()
