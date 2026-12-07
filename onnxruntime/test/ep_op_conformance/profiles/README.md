# Built-in EP Profiles

Each file here lists the EP op conformance cases that one built-in execution provider (EP) skips, with a reason for
each. `onnxruntime_provider_test` reads them when it runs the cases on built-in EPs; see
[built-in EP integration](../README.md#built-in-ep-integration).

Name a profile after the EP's label in the adapter's test names, for example `XnnpackExecutionProvider.json`. An EP
without a profile skips no cases. The [built-in profile contract](../docs/TEST_CONTRACTS.md#built-in-profiles) defines
the format.

The build replaces its copy of this directory whenever a profile changes, so removing a skip takes effect in the next
build. Skip a whole operator (`ai.onnx.Transpose.*`) or opset only when the reason applies to all of its cases, such
as an operator the EP does not implement, and individual cases otherwise; see [skips](../docs/TEST_CONTRACTS.md#skips).
Give each skip its reason, and remove it when the EP gains support.
