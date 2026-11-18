# EP Op Conformance Source Kit

This CI preview builds a public-API-only native operator tester. It is not a published release kit or proof of
WebGPU parity. The accompanying case archive and runtime/plugin fixture have independent hash manifests.

## Build

On Windows x64 with Visual Studio 2022, CMake 3.28+, Python 3.10+, and the ORT SDK matching the runtime under test
(API 24 or newer):

```powershell
$OrtSdk = 'C:/sdk/onnxruntime'
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  "-DEP_OP_CONFORMANCE_ORT_INCLUDE_DIR=$OrtSdk/include"
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
```

Infrastructure self-tests are enabled by default. Configure with `-DEP_OP_CONFORMANCE_BUILD_TESTS=OFF` to build
only the runner and its dependencies, without the comparator executable or CTest checks. Omit the `ctest` command
in that configuration.

The kit does not bundle ORT headers. Supply the matching SDK's public header directory explicitly; CI supplies it
from the separate matching runtime SDK/plugin fixture. CMake downloads hash-pinned public ONNX, protobuf, and JSON
dependencies. No ORT checkout, source build, private headers, or private libraries are needed.
Python may be used by dependency generation during the build. The license, third-party notices, and version file
accompany these sources. Build dependencies and archive hashes are declared in the top-level CMake file.

Alternatively, provide all five explicit dependency paths: `EP_OP_CONFORMANCE_JSON_INCLUDE_DIR`,
`EP_OP_CONFORMANCE_ONNX_PROTO_INCLUDE_DIR`, `EP_OP_CONFORMANCE_PROTOBUF_INCLUDE_DIR`,
`EP_OP_CONFORMANCE_ONNX_PROTO_LIBRARY`, and `EP_OP_CONFORMANCE_PROTOBUF_LIBRARY`.
The include directories provide JSON, generated ONNX protobuf, and matching protobuf headers; the libraries must
be compatible static ONNX protobuf and protobuf libraries. Set all five paths to use existing dependencies, or
leave all five unset to fetch them; partial inputs are rejected. There is no separate fetch toggle.
`EP_OP_CONFORMANCE_ORT_INCLUDE_DIR` remains required in either mode.

## Execute

```powershell
./build/Release/ep_op_conformance_test_runner.exe --runtime C:/runtime/onnxruntime.dll `
  --profile examples/cpu.json --cases C:/cases/positive --report reports/cpu.json
```

Create the report directory before execution. Native execution needs no Python or source kit. Windows, PowerShell
for the scenario driver, and the MSVC x64 redistributable are host prerequisites. Runtime/provider dependencies must
accompany the runtime. API 24 is the runner minimum; the source-built sample plugin must use its matching runtime,
not the separate ORT 1.24.4 CPU smoke. Profile library paths are relative to the profile file. The sample plugin
profile shows the bounded selection; `registration_name` determines the sample plugin's reported name.

The packaged contract document records the case, profile, CLI, comparison, assignment, exit-code, and report
contracts, and distinguishes implemented facilities from future plans. The source manifest identifies the revision
and every packaged file hash; the native fixture manifest records its SDK header API and header hashes.
The companion case artifact contains canonical `cases.zip`, a separate
CI-only `negative-fixtures.zip`, and producer/input digests; binaries are never independently authored goldens.
`tools/ci/package_artifacts.py verify` checks the three CI artifacts before compilation. Native scenario reports
retain the three package manifests and exact generation metadata.

## Package Cases

`tools/create_cases_from_json.py --definitions cases/basic.json --output C:/cases/generated` creates cases from
authored JSON into a fresh directory. For build integration, `--build-output` maintains a single `cases/` directory
and `current.json` provenance/hash record. Unchanged inputs reuse the files; changed inputs regenerate the entire set
and replace the previous output only after success, without retaining historical copies. Existing JSON-generated
or C++-exported cases can be packaged independently using Python 3.10+ with ONNX and NumPy:

```powershell
python tools/package_cases.py create --cases C:/cases/generated --output C:/cases/preview-1.zip `
  --version preview-1 --revision SOURCE_REVISION --license LICENSE --notices ThirdPartyNotices.txt
python tools/package_cases.py verify --archive C:/cases/preview-1.zip --revision SOURCE_REVISION
Expand-Archive C:/cases/preview-1.zip -DestinationPath C:/cases/unpacked
```

Pass `C:/cases/unpacked/cases` to the runner. Packaging preserves case/model/tensor bytes, validates the supported
structure and dependency closure, and records provenance, hashes, case IDs, and model IR/opset requirements. Supply
applicable notices for the inputs; `--provenance` optionally retains a producer JSON object. Packaging does not run
inference or establish correctness or provider compatibility. Its public commands cannot bypass case validation.
Model IR/opset versions are recorded rather than checked against the installed ONNX package's schema ceiling;
packaging does not validate operator semantics or runtime support.
Source-kit/runtime packaging and negative-fixture preparation remain CI-only under `tools/ci/`; publication and
release version policy are not implemented.
