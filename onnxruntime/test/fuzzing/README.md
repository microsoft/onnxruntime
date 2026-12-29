# ONNX Runtime fuzzers

## Targets

| Target | Input | Corpus |
|---|---|---|
| `onnxruntime_libfuzzer_fuzz` | ONNX model bytes. Creates a CPU session, which covers protobuf parsing, graph resolution and shape inference, optimizers and kernel creation, then runs the model once. | `.onnx` files |
| `onnxruntime_ort_format_libfuzzer` | The same for ORT format (flatbuffers) models. | `.ort` files |
| `onnxruntime_proto_libfuzzer` | `onnx.ModelProto` messages mutated by libprotobuf-mutator, which keeps them structurally valid, then the same as `onnxruntime_libfuzzer_fuzz`. | `.onnx` files |
| `onnxruntime_single_op_libfuzzer` | A single-operator graph built with the Model Editor API, the way WebNN builds graphs, then run once. The input selects the operator from a table in `single_op_libfuzzer.cc`, its opset, input types, shapes and data, which inputs are initializers, and its attributes. | none |
| `onnxruntime_security_fuzz` | Older standalone fuzzer that mutates a single seed model without coverage feedback. | — |

The libFuzzer-based targets share `ort_libfuzzer/fuzz_session.cc`. Model inputs are generated deterministically from the
model bytes, so a crashing input always reproduces.

## Building

The fuzzers are built on Windows with `--fuzz_testing`. The libFuzzer-based targets also need AddressSanitizer:

```
python tools\ci_build\build.py --config RelWithDebInfo --build_dir build\fuzz --build_shared_lib --use_full_protobuf ^
    --fuzz_testing --enable_address_sanitizer --cmake_generator "Visual Studio 17 2022" --update --build --parallel ^
    --skip_tests --target onnxruntime_libfuzzer_fuzz --target onnxruntime_ort_format_libfuzzer ^
    --target onnxruntime_proto_libfuzzer --target onnxruntime_single_op_libfuzzer
```

ONNX Runtime and ONNX are compiled with sanitizer coverage, so libFuzzer gets feedback from the code inside
`onnxruntime.dll`. The build copies the compiler's AddressSanitizer runtime DLL next to the fuzzers, so they run without
a Visual Studio environment.

To build with clang-cl instead, add `--use_clang_cl --compile_no_warning_as_error` and use an LLVM release whose
AddressSanitizer runtime works on current Windows, such as the one `.github/actions/setup-clang-cl` installs. Set the
`LLVMInstallDir` and `LLVMToolsVersion` environment variables to it and pass
`--cmake_extra_defines CMAKE_GENERATOR_INSTANCE=<Visual Studio 2022 installation>`. Use a short build directory such as
`C:\b\fuzz`: the ClangCL toolset nests source paths in object file paths, which otherwise exceed the Windows path length
limit. clang-cl builds collect edge coverage only, without comparison tracing, because clang's other coverage
instrumentation breaks C++ exception handling on Windows
([llvm/llvm-project#212404](https://github.com/llvm/llvm-project/issues/212404)), so the MSVC build fuzzes more
effectively.

## Seed corpora

```
python tools\python\materialize_onnx_node_tests.py --out build\onnx_node_tests --expected-onnx-version <ONNX version in cmake\deps.txt>
python onnxruntime\test\fuzzing\prepare_seed_corpus.py --output build\fuzz_seeds --source_dir build\onnx_node_tests
```

This writes `.onnx` seeds to `build\fuzz_seeds\onnx` and `.ort` seeds to `build\fuzz_seeds\ort`, from
`onnxruntime\test\testdata` and the single-operator ONNX node tests.

## Running

```
python onnxruntime\test\fuzzing\run_libfuzzer.py --fuzzer build\fuzz\RelWithDebInfo\RelWithDebInfo\onnxruntime_libfuzzer_fuzz.exe ^
    --corpus build\fuzz_corpus\onnxruntime_libfuzzer_fuzz --seed_corpus build\fuzz_seeds\onnx ^
    --artifacts build\fuzz_findings\run1 --max_total_time 1800 --jobs 4
```

The script fuzzes in libFuzzer fork mode, minimizes the corpus, then reproduces each crash and writes `summary.md`
with the crashes grouped by sanitizer report and stack frame. `--artifacts` must be a new or empty directory, so use a
new one for each run. The first pass over the seed corpus can take about 10 minutes, so give `--max_total_time` well
over that. To reproduce one crash, pass its input file to the fuzzer:

```
onnxruntime_libfuzzer_fuzz.exe crash-<sha1>
```

`onnxruntime_single_op_libfuzzer` decodes its inputs with the operator table in `single_op_libfuzzer.cc`, so a crash
input builds the same graph only with the version of that file that found it. Set the `ORT_FUZZ_PRINT_GRAPH`
environment variable to print the graph that an input builds.

The `win-ci-fuzz-testing.yml` Azure Pipelines pipeline runs each target nightly and keeps the corpora between runs.
