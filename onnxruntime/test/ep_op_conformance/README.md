# EP Operator Conformance

Execution provider (EP) operator conformance tests validate EP operator outputs using portable test cases.

A standalone native runner loads an ONNX Runtime (ORT) library, registers a plugin EP, executes the selected cases, and
reports results as JSON. Built-in EPs run the same cases in ORT's own tests.

Plugin EP developers get the runner sources and the generated cases together in an EP op conformance kit, packaged from
an ORT build. [KIT_README.md](KIT_README.md) is the kit's README.

## Developer guides

- [EP Developer Guide](docs/EP_DEVELOPER_GUIDE.md): build the runner, configure a plugin EP, run the cases, and
  interpret results. Start here to validate a plugin EP.
- [ORT Developer Guide](docs/ORT_DEVELOPER_GUIDE.md): author tests, convert C++ op tests to portable cases, maintain
  built-in EP parity, package kits, and integrate with ORT repository CI.

## References

- [Test contracts](docs/TEST_CONTRACTS.md): case formats, target profiles, execution rules, comparisons, and reports.
- [Case definition format](docs/DEFINITION_FORMAT.md): the JSON format in which cases are authored.
- [Building the runner](docs/BUILDING.md): build requirements, ORT headers, and dependency options.
