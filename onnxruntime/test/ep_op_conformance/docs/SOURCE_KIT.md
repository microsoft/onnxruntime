# EP Operator Conformance Source Kit

Use this source kit to build the standalone native EP operator conformance runner. It contains runner sources, public
ORT headers, build files, build instructions, and notices. The package manifest identifies the source commit and lists
the packaged file paths.

Case archives, target profiles, an ORT runtime compatible with your plugin, and plugin libraries are supplied
separately. The kit does not contain case definitions, Python tooling or tests, or CI scripts.

## Build

On Windows x64 with Visual Studio 2022, CMake 3.28+, and Python 3.10+:

```powershell
$Build = 'C:/ep-conformance-work/native'
cmake -S runner -B "$Build" -G 'Visual Studio 17 2022' -A x64 -DEP_OP_CONFORMANCE_BUILD_TESTS=OFF
cmake --build "$Build" --config Release --target ep_op_conformance_test_runner --parallel 4
$Runner = Join-Path $Build 'Release/ep_op_conformance_test_runner.exe'
```

Run these commands from the kit root and keep build outputs outside it. The example builds only the runner and its
dependencies. To include comparator self-tests, configure with `-DEP_OP_CONFORMANCE_BUILD_TESTS=ON`, build all targets,
and run `ctest --test-dir "$Build" -C Release --output-on-failure`. These tests check the harness, not your provider.
For other native platforms, adapt the generator and executable/shared-library names. `Release` is an example build
configuration, not a requirement; single-configuration generators select it with `-DCMAKE_BUILD_TYPE=Release`.

The kit bundles ORT 1.24.4 public headers (API 24) under `runner/ort_1_24_4`, with upstream provenance recorded there.
Both standalone and parent builds use this fixed baseline. No separate ORT SDK input is needed.
CMake downloads hash-pinned public ONNX, protobuf, and JSON dependencies. No ORT checkout, source build, private
headers, or private libraries are needed.
Python may be used by dependency generation during the build. The license, third-party notices, and version file
accompany these sources. Build dependencies and archive hashes are declared in `runner/CMakeLists.txt`.

Alternatively, provide all five explicit dependency paths: `EP_OP_CONFORMANCE_JSON_INCLUDE_DIR`,
`EP_OP_CONFORMANCE_ONNX_PROTO_INCLUDE_DIR`, `EP_OP_CONFORMANCE_PROTOBUF_INCLUDE_DIR`,
`EP_OP_CONFORMANCE_ONNX_PROTO_LIBRARY`, and `EP_OP_CONFORMANCE_PROTOBUF_LIBRARY`.
The include directories provide JSON, generated ONNX protobuf, and matching protobuf headers; the libraries must
be compatible static ONNX protobuf and protobuf libraries. Set all five paths to use existing dependencies, or
leave all five unset to fetch them; partial inputs are rejected. There is no separate fetch toggle.
The same bundled ORT headers are used in either mode.
