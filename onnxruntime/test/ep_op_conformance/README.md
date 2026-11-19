# EP Operator Conformance

Execution provider (EP) operator conformance tests validate EP node assignment and operator outputs using portable test
cases. A standalone native runner loads an ONNX Runtime (ORT) library, registers a plugin EP, executes the selected
cases, and reports results as JSON.

## Developer guides

- [EP Developer Guide](docs/EP_DEVELOPER_GUIDE.md): build or obtain the runner, configure a plugin EP, run prepared
  cases, and interpret results. Start here to validate a plugin EP.
- [ORT Developer Guide](docs/ORT_DEVELOPER_GUIDE.md): author tests, convert C++ op tests to portable cases, maintain
  built-in EP parity, and integrate with ORT repository CI.

## References

- [Test contracts](docs/TEST_CONTRACTS.md): case formats, target profiles, execution rules, comparisons, and reports.
- [Source kit](docs/SOURCE_KIT.md): standalone build requirements and usage without an ORT checkout.
