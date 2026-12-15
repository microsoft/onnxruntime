# Building the EP Operator Conformance Runner

The runner and the EP op conformance library it uses build with CMake from `src/CMakeLists.txt`, in an EP op
conformance kit or in `onnxruntime/test/ep_op_conformance` in an ORT checkout. They need no ORT build, private
headers, or private libraries: the runner uses only ORT's public C/C++ API and loads the ORT runtime at run time.

## Build

You need CMake, a C++ compiler, and a Python interpreter, without extra packages, which ONNX's build runs to generate
its protobuf schema. From the kit root:

```shell
cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DEP_OP_CONFORMANCE_BUILD_TESTS=OFF
cmake --build build --config Release --target ep_op_conformance_test_runner --parallel
```

These commands work in any shell. CMake uses the platform's default generator, for example the newest Visual Studio on
Windows; choose another with `-G`, for example `-G Ninja`. `CMAKE_BUILD_TYPE` selects the configuration for
single-configuration generators such as Ninja and Makefiles, and `--config` for multi-configuration generators such as
Visual Studio and Xcode, so the commands work with either. `Release` is an example configuration, not a requirement.

The runner is built at:

| Generator | Runner |
| --- | --- |
| Multi-configuration, such as Visual Studio or Xcode | `build/runner/Release/ep_op_conformance_test_runner` |
| Single-configuration, such as Ninja or Makefiles | `build/runner/ep_op_conformance_test_runner` |

On Windows, the file name ends in `.exe`.

The project treats compiler warnings as errors. If a compiler newer than those ORT tests with reports new warnings,
add `--compile-no-warning-as-error` to the configure command to build anyway.

The example builds only the runner and its dependencies. To include the runner and library unit tests, configure with
`-DEP_OP_CONFORMANCE_BUILD_TESTS=ON`, build all targets, and run
`ctest --test-dir build -C Release --output-on-failure`. These tests check the harness, not your provider.

## ORT headers

The runner builds against a flat directory of ORT's public C/C++ API headers, as in an ORT release package's `include`
directory, given by `EP_OP_CONFORMANCE_ORT_INCLUDE_DIR`. It defaults to `src/runner/ort_include`, which a kit contains:
the headers of the ORT build the kit was packaged from. The runner requires a runtime that supports the ORT API version
of these headers. To build against another ORT release's headers, set `EP_OP_CONFORMANCE_ORT_INCLUDE_DIR` to that
release package's `include` directory.

An ORT checkout has no `src/runner/ort_include`. Build the runner as part of ORT's build, as described under "Building
with ORT" in `onnxruntime/test/ep_op_conformance/README.md` in the ORT repository, which supplies ORT's own headers,
or set `EP_OP_CONFORMANCE_ORT_INCLUDE_DIR` to an ORT release package's `include` directory.

## Dependencies

CMake downloads the hash-pinned public dependencies declared in `src/CMakeLists.txt`.

To build from local dependency sources, for example offline, set `FETCHCONTENT_SOURCE_DIR_<NAME>` for each dependency
declared in `src/CMakeLists.txt` to a source directory of the pinned version, and
`FETCHCONTENT_FULLY_DISCONNECTED=ON` to prevent downloads. `<NAME>` is the upper-cased `FetchContent_Declare` name,
for example `FETCHCONTENT_SOURCE_DIR_PROTOBUF`. Test-only dependencies are not needed when unit tests are disabled.
