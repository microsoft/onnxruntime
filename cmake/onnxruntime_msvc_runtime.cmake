# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

# CMake's default MSVC system libraries include kernel32.lib; OneCore builds replace them with umbrella libraries.
function(onnxruntime_detect_onecore_build standard_libraries result_var)
  if (WIN32 AND NOT standard_libraries MATCHES kernel32.lib)
    set(${result_var} ON PARENT_SCOPE)
  else()
    set(${result_var} OFF PARENT_SCOPE)
  endif()
endfunction()

# Recognizes the switches BinSkim BA2024 treats as Spectre mitigations (/Qspectre, /Qspectre-load,
# /Qspectre-load-cf, with either / or - prefix). The last enabling or disabling switch wins.
function(onnxruntime_msvc_spectre_enabled flags result_var)
  separate_arguments(msvc_flags WINDOWS_COMMAND "${flags}")
  set(spectre_enabled OFF)
  foreach(flag IN LISTS msvc_flags)
    if (flag MATCHES "^[/-]Qspectre(-load(-cf)?)?$")
      set(spectre_enabled ON)
    elseif(flag MATCHES "^[/-]Qspectre(-load(-cf)?)?-$")
      set(spectre_enabled OFF)
    endif()
  endforeach()
  set(${result_var} ${spectre_enabled} PARENT_SCOPE)
endfunction()

# Returns the MSVC tools root (VC/Tools/MSVC/<version>) that provides the MSVC runtime libraries.
function(onnxruntime_get_msvc_tools_root result_var)
  if (NOT (CMAKE_C_COMPILER_ID STREQUAL "Clang" AND CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"))
    # CMAKE_C_COMPILER is <MSVC tools root>/bin/Host<arch>/<arch>/cl.exe.
    cmake_path(SET msvc_tools_root NORMALIZE "${CMAKE_C_COMPILER}/../../../..")
    set(${result_var} "${msvc_tools_root}" PARENT_SCOPE)
    return()
  endif()

  # clang-cl lives under VC/Tools/Llvm, so the runtime cannot be found relative to it. Ask MSBuild for the
  # VCToolsInstallDir it evaluates for this generator's instance, toolset and platform, which also resolves
  # qualified instances and side-by-side toolset version aliases.
  if (NOT CMAKE_GENERATOR MATCHES "^Visual Studio")
    message(FATAL_ERROR "Linking the MSVC runtime with clang-cl requires a Visual Studio generator.")
  endif()
  set(probe_key "${CMAKE_GENERATOR}|${CMAKE_GENERATOR_INSTANCE}|${CMAKE_GENERATOR_TOOLSET}|${CMAKE_GENERATOR_PLATFORM}")
  if (NOT onnxruntime_MSVC_TOOLS_ROOT OR NOT onnxruntime_MSVC_TOOLS_ROOT_KEY STREQUAL probe_key)
    set(probe_dir "${CMAKE_BINARY_DIR}/CMakeFiles/onnxruntime_msvc_tools_probe")
    file(WRITE "${probe_dir}/src/CMakeLists.txt"
         "cmake_minimum_required(VERSION 3.28)\n"
         "project(onnxruntime_msvc_tools_probe NONE)\n"
         "add_custom_target(probe ALL COMMAND echo ORT_VC_TOOLS_INSTALL_DIR=$(VCToolsInstallDir) VERBATIM)\n")
    try_compile(probe_succeeded PROJECT onnxruntime_msvc_tools_probe
                SOURCE_DIR "${probe_dir}/src" BINARY_DIR "${probe_dir}/build" OUTPUT_VARIABLE probe_output)
    if (NOT probe_succeeded OR NOT probe_output MATCHES "ORT_VC_TOOLS_INSTALL_DIR=([^\r\n]+)")
      message(FATAL_ERROR "Unable to determine the MSVC tools directory for the '${CMAKE_GENERATOR_TOOLSET}' toolset:\n"
                          "${probe_output}")
    endif()
    string(STRIP "${CMAKE_MATCH_1}" msvc_tools_root)
    cmake_path(SET msvc_tools_root NORMALIZE "${msvc_tools_root}")
    string(REGEX REPLACE "/$" "" msvc_tools_root "${msvc_tools_root}")
    if (NOT IS_DIRECTORY "${msvc_tools_root}/lib")
      message(FATAL_ERROR "MSBuild selected MSVC tools directory '${msvc_tools_root}', which has no lib directory.")
    endif()
    set(onnxruntime_MSVC_TOOLS_ROOT "${msvc_tools_root}" CACHE INTERNAL "MSVC tools used by the clang-cl toolset")
    set(onnxruntime_MSVC_TOOLS_ROOT_KEY "${probe_key}" CACHE INTERNAL "Generator settings of the MSVC tools probe")
  endif()
  set(${result_var} "${onnxruntime_MSVC_TOOLS_ROOT}" PARENT_SCOPE)
endfunction()

# Fails unless the release runtime libraries exist in a Spectre-mitigated runtime library directory. The debug CRT
# libraries are not required: they are not Spectre-mitigated by design, and BinSkim BA2024 skips modules that link them.
function(onnxruntime_check_msvc_spectre_runtime_dir lib_dir)
  foreach(msvc_runtime_lib libcmt.lib libcpmt.lib libvcruntime.lib)
    if (NOT EXISTS "${lib_dir}/${msvc_runtime_lib}")
      message(FATAL_ERROR
              "Required Spectre-mitigated runtime library is missing: ${lib_dir}/${msvc_runtime_lib}\n"
              "Spectre mitigation is enabled, so the Visual Studio 'MSVC <version> Libs for Spectre' component "
              "for this target architecture must be installed (or the Spectre mitigation flag removed).")
    endif()
  endforeach()
endfunction()

function(onnxruntime_configure_msvc_onecore_runtime)
  # GDK builds are skipped because gdk_toolchain.cmake configures the runtime, WINAPI_FAMILY and related flags.
  # Cross builds on a Windows host (e.g. x64-hosted ARM64/ARM64EC) use the same MSVC toolset layout, which ships the
  # target's OneCore runtime libraries, so only non-Windows hosts are skipped.
  if (onnxruntime_BUILD_FOR_ONECORE AND NOT GDK_PLATFORM AND CMAKE_HOST_WIN32)
    # OneCore builds must link the OneCore flavor of the MSVC runtime. Its lib directory is prepended to the
    # linker search path below so it takes precedence over the desktop runtime libraries found via LIB.
    onnxruntime_get_msvc_tools_root(msvc_tools_root)
    set(msvc_lib_root "${msvc_tools_root}/lib")
    set(msvc_onecore_platform "${onnxruntime_target_platform}")
    if (msvc_onecore_platform STREQUAL "ARM64EC")
      # MSVC ships no ARM64EC runtime directory; ARM64EC uses the ARM64 hybrid CRT libraries.
      set(msvc_onecore_platform "ARM64")
    endif()
    set(msvc_onecore_lib_dir "${msvc_lib_root}/onecore/${msvc_onecore_platform}")

    onnxruntime_msvc_spectre_enabled("${CMAKE_C_FLAGS}" msvc_c_spectre_enabled)
    onnxruntime_msvc_spectre_enabled("${CMAKE_CXX_FLAGS}" msvc_cxx_spectre_enabled)
    # onnxruntime_USE_MSVC_SPECTRE_RUNTIME requests the Spectre-mitigated runtime for compilers such as clang-cl
    # that do not implement /Qspectre.
    if (msvc_c_spectre_enabled OR msvc_cxx_spectre_enabled OR onnxruntime_USE_MSVC_SPECTRE_RUNTIME)
      set(msvc_onecore_lib_dir "${msvc_lib_root}/spectre/onecore/${msvc_onecore_platform}")
      onnxruntime_check_msvc_spectre_runtime_dir("${msvc_onecore_lib_dir}")
    endif()

    if (NOT IS_DIRECTORY "${msvc_onecore_lib_dir}")
      message(FATAL_ERROR "OneCore MSVC runtime library directory is missing: ${msvc_onecore_lib_dir}")
    endif()
    message(STATUS "MSVC OneCore runtime library directory: ${msvc_onecore_lib_dir}")
    link_directories(BEFORE "${msvc_onecore_lib_dir}")
    # The MSVC runtime libraries contain a DEFAULTLIB entry for onecore.lib, but it does not conflict with
    # onecoreuap.lib.
  endif()
endfunction()

# clang-cl does not implement /Qspectre, so build.py requests the Spectre-mitigated MSVC runtime with
# onnxruntime_USE_MSVC_SPECTRE_RUNTIME. OneCore builds select it above; desktop builds link it from the MSVC tools
# that the generated projects use.
function(onnxruntime_configure_msvc_desktop_spectre_runtime)
  if (onnxruntime_USE_MSVC_SPECTRE_RUNTIME AND WIN32 AND NOT onnxruntime_BUILD_FOR_ONECORE AND NOT GDK_PLATFORM AND
      NOT CMAKE_CROSSCOMPILING)
    onnxruntime_get_msvc_tools_root(msvc_tools_root)
    string(TOLOWER "${onnxruntime_target_platform}" msvc_spectre_platform)
    set(msvc_spectre_lib_dir "${msvc_tools_root}/lib/spectre/${msvc_spectre_platform}")
    onnxruntime_check_msvc_spectre_runtime_dir("${msvc_spectre_lib_dir}")
    message(STATUS "MSVC Spectre-mitigated runtime library directory: ${msvc_spectre_lib_dir}")
    link_directories(BEFORE "${msvc_spectre_lib_dir}")
  endif()
endfunction()
