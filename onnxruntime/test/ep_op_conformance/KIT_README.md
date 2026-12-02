# ONNX Runtime EP Operator Conformance Kit

This kit tests a plugin execution provider (EP) with ONNX Runtime's (ORT's) operator conformance cases. A standalone
native runner loads an ORT runtime, registers your plugin EP, runs the cases on it, and reports the results as JSON.

The kit contains:

- `cases/`: the generated conformance cases, one directory per case.
- `runner/` and `library/`: the runner's sources, with ORT's public C/C++ API headers in `runner/ort_include`, and a
  root `CMakeLists.txt` that builds them.
- `docs/`: the [EP developer guide](docs/EP_DEVELOPER_GUIDE.md), how to [build the runner](docs/BUILDING.md), and the
  [test contracts](docs/TEST_CONTRACTS.md).
- `VERSION_NUMBER`: the ORT version the kit was packaged from.
- `LICENSE` and `ThirdPartyNotices.txt`.

Start with the [EP developer guide](docs/EP_DEVELOPER_GUIDE.md).

## Compatibility

A kit supports the ORT version in `VERSION_NUMBER` and later versions. Its runner requires a runtime that supports the
ORT API version of the kit's headers, and its cases may use operator versions that earlier runtimes don't support. To
test with an earlier ORT version, use the kit for that version. The runtime must be a full ORT build: minimal builds
cannot load ONNX models or report which EP each node was assigned to.
