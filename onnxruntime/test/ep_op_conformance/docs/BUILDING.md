# Building the EP Operator Conformance Runner

The runner and the EP op conformance library it uses build with CMake from the root `CMakeLists.txt`, in an EP op
conformance kit or in `onnxruntime/test/ep_op_conformance` in an ORT checkout. They need no ORT build, private
headers, or private libraries: the runner uses only ORT's public C/C++ API and loads the ORT runtime at run time.

## Build

On Windows x64 with Visual Studio 2022, CMake 3.28+, and Python 3.10+, from the kit root:

```powershell
$Build = 'C:/ep-conformance-work/native'
cmake -S . -B "$Build" -G 'Visual Studio 17 2022' -A x64 -DEP_OP_CONFORMANCE_BUILD_TESTS=OFF
cmake --build "$Build" --config Release --target ep_op_conformance_test_runner --parallel 4
$Runner = Join-Path $Build 'runner/Release/ep_op_conformance_test_runner.exe'
```

Keep build outputs outside the sources. The example builds only the runner and its dependencies. To include the runner
and library unit tests, configure with `-DEP_OP_CONFORMANCE_BUILD_TESTS=ON`, build all targets, and run
`ctest --test-dir "$Build" -C Release --output-on-failure`. These tests check the harness, not your provider.
For other native platforms, adapt the generator and executable/shared-library names. `Release` is an example build
configuration, not a requirement; single-configuration generators select it with `-DCMAKE_BUILD_TYPE=Release`.

## ORT headers

The runner builds against a flat directory of ORT's public C/C++ API headers, as in an ORT release package's `include`
directory, given by `EP_OP_CONFORMANCE_ORT_INCLUDE_DIR`. It defaults to `runner/ort_include`, which a kit contains:
the headers of the ORT build the kit was packaged from. The runner requires a runtime that supports the ORT API version
of these headers. To build against another ORT release's headers, set `EP_OP_CONFORMANCE_ORT_INCLUDE_DIR` to that
release package's `include` directory.

An ORT checkout has no `runner/ort_include`. Build the runner as part of ORT's build, as described under "Building
with ORT" in `docs/ORT_DEVELOPER_GUIDE.md` in the ORT repository, which supplies ORT's own headers, or set
`EP_OP_CONFORMANCE_ORT_INCLUDE_DIR` to an ORT release package's `include` directory.

## Dependencies

CMake downloads the hash-pinned public dependencies declared in the root `CMakeLists.txt`. Python may be used by
dependency generation during the build.

To build from local dependency sources, for example offline, set `FETCHCONTENT_SOURCE_DIR_<NAME>` for each dependency
declared in the root `CMakeLists.txt` to a source directory of the pinned version, and
`FETCHCONTENT_FULLY_DISCONNECTED=ON` to prevent downloads. `<NAME>` is the upper-cased `FetchContent_Declare` name,
for example `FETCHCONTENT_SOURCE_DIR_PROTOBUF`. Test-only dependencies are not needed when unit tests are disabled.
