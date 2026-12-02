# EP Operator Conformance Source Kit

Use this source kit to build the standalone native EP operator conformance runner. It contains the runner and the
EP op conformance library sources (under `runner/` and `library/`), public ORT headers, build files (a root `CMakeLists.txt` that builds both), build
instructions, and notices.

Generated cases, target profiles, an ORT runtime compatible with your plugin, and plugin libraries are supplied
separately. The kit does not contain case definitions, Python tooling or tests, or CI scripts.

## Build

On Windows x64 with Visual Studio 2022, CMake 3.28+, and Python 3.10+:

```powershell
$Build = 'C:/ep-conformance-work/native'
cmake -S . -B "$Build" -G 'Visual Studio 17 2022' -A x64 -DEP_OP_CONFORMANCE_BUILD_TESTS=OFF
cmake --build "$Build" --config Release --target ep_op_conformance_test_runner --parallel 4
$Runner = Join-Path $Build 'runner/Release/ep_op_conformance_test_runner.exe'
```

Run these commands from the kit root and keep build outputs outside it. The example builds only the runner and its
dependencies. To include the runner and library unit tests, configure with `-DEP_OP_CONFORMANCE_BUILD_TESTS=ON`, build all targets,
and run `ctest --test-dir "$Build" -C Release --output-on-failure`. These tests check the harness, not your provider.
For other native platforms, adapt the generator and executable/shared-library names. `Release` is an example build
configuration, not a requirement; single-configuration generators select it with `-DCMAKE_BUILD_TYPE=Release`.

The kit contains ORT's public C/C++ API headers under `runner/ort_include`, copied from the ORT build it was packaged
from, as in an ORT release package. The runner requires a runtime that supports their ORT API version. To build
against another ORT release's headers instead, set `EP_OP_CONFORMANCE_ORT_INCLUDE_DIR` to that release package's
`include` directory.
CMake downloads the hash-pinned public dependencies declared in the root `CMakeLists.txt`. No ORT checkout, source build,
private headers, or private libraries are needed.
Python may be used by dependency generation during the build. The license, third-party notices, and version file
accompany these sources.

To build from local dependency sources, for example offline, set `FETCHCONTENT_SOURCE_DIR_<NAME>` for each dependency
declared in the root `CMakeLists.txt` to a source directory of the pinned version, and
`FETCHCONTENT_FULLY_DISCONNECTED=ON` to prevent downloads. `<NAME>` is the upper-cased `FetchContent_Declare` name,
for example `FETCHCONTENT_SOURCE_DIR_PROTOBUF`. Test-only dependencies are not needed when unit tests are disabled.
