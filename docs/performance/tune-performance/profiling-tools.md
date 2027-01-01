---
title: Profiling tools 
grand_parent: Performance
parent: Tune performance
nav_order: 1
---

# Profiling Tools

## Contents
{: .no_toc }

* TOC placeholder
{:toc}


## In-code performance profiling

The onnxruntime_perf_test.exe tool (available from the build drop) can be used to test various knobs. Please find the usage instructions using `onnxruntime_perf_test.exe -h`. The [perf_view tool](https://github.com/microsoft/onnxruntime/tree/main/tools/perf_view) can also be used to render the statistics as a summarized view in the browser.

You can enable ONNX Runtime latency profiling in code:

```python
import onnxruntime as rt

sess_options = rt.SessionOptions()
sess_options.enable_profiling = True
```

If you are using the onnxruntime_perf_test.exe tool, you can add `-p [profile_file]` to enable performance profiling.

In both cases, you will get a JSON file which contains the detailed performance data (threading, latency of each operator, etc). This file is a standard performance tracing file, and to view it in a user-friendly way, you can open it by using multiple tools.

* (Windows) Use the WPA GUI to open the trace using the Perfetto OSS plugin - [Microsoft-Performance-Tools-Linux-Android](https://github.com/microsoft/Microsoft-Performance-Tools-Linux-Android)
* [Perfetto UI](https://www.ui.perfetto.dev/) - Successor to Chrome Tracing UI
* chrome://tracing: 
  * Open a Chromium based browser such as Edge or Chrome
  * Type chrome://tracing in the address bar
  * Load the generated JSON file

## Execution Provider (EP) Profiling

Starting with ONNX 1.17 support has been added to profile EPs or Neural Processing Unit (NPU)s, if that EP supports profiling in it's SDK

## Check which execution provider ran a node

The configured providers, graph assignment, and observed node events answer
different questions. This example runs a small model once and compares the
assigned provider with the provider reported by the profiler. The numeric
branch can run on the CUDA EP and the string branch runs on the CPU EP.

Use ONNX Runtime 1.30.0 and install `onnx` and `numpy`. Save the example as
`ep_profile.py`. Run `python ep_profile.py` for CPU. To try the mixed placement,
install the [CUDA EP dependencies](../../execution-providers/CUDA-ExecutionProvider.md)
and run `python ep_profile.py --cuda`.

```python
"""Compare the assigned and observed execution providers for one ONNX run."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

parser = argparse.ArgumentParser()
parser.add_argument("--cuda", action="store_true")
cuda = parser.parse_args().cuda
cpu_ep, cuda_ep = "CPUExecutionProvider", "CUDAExecutionProvider"
providers = [cuda_ep, cpu_ep] if cuda else [cpu_ep]
if cuda and cuda_ep not in ort.get_available_providers():
    parser.error("Install a CUDA-enabled ONNX Runtime build to use --cuda.")

nodes = [
    helper.make_node("Add", ["x", "bias"], ["sum"], name="add"),
    helper.make_node("Relu", ["sum"], ["y"], name="relu"),
    helper.make_node("StringNormalizer", ["text"], ["clean"], name="normalize",
                     locale="C", case_change_action="NONE", is_case_sensitive=1),
]
graph = helper.make_graph(
    nodes, "placement_example",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4]),
     helper.make_tensor_value_info("text", TensorProto.STRING, [2])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4]),
     helper.make_tensor_value_info("clean", TensorProto.STRING, [2])],
    [numpy_helper.from_array(np.ones(4, dtype=np.float32), name="bias")],
)
model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 20)])
onnx.checker.check_model(model)
with TemporaryDirectory() as temp:
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(Path(temp) / "profile")
    # Keep the example node names visible by disabling graph optimization.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    session = ort.InferenceSession(model.SerializeToString(), options, providers=providers)
    session.disable_fallback()
    assigned = {node.name: group.ep_name for group in session.get_provider_graph_assignment_info()
                for node in group.get_nodes()}
    y, clean = session.run(None, {"x": np.array([-2, -1, 1, 3], dtype=np.float32),
                                  "text": np.array(["a", "b"], dtype=object)})
    events = json.loads(Path(session.end_profiling()).read_text(encoding="utf-8"))

np.testing.assert_array_equal(y, np.array([0, 0, 2, 4], dtype=np.float32))
np.testing.assert_array_equal(clean, ["a", "b"])
for node in nodes:
    observed = {
        event["args"]["provider"]
        for event in events
        if event.get("cat") == "Node" and event.get("ph") == "X"
        and event.get("name") == f"{node.name}_kernel_time"
        and event.get("args", {}).get("op_name") == node.op_type
        and event["args"].get("provider")
    }
    expected = cuda_ep if cuda and node.op_type != "StringNormalizer" else cpu_ep
    if not observed or node.name not in assigned:
        verdict = "insufficient evidence"
    elif assigned[node.name] != expected or observed != {expected}:
        verdict = "unexpected placement"
    else:
        verdict = "matches expected placement"
    print(f"{node.name}: assigned={assigned.get(node.name)}, observed={sorted(observed)} ({verdict})")
```

With CPU, all three nodes should report `CPUExecutionProvider`. With CUDA,
`add` and `relu` should report `CUDAExecutionProvider`, and `normalize`
should report `CPUExecutionProvider` in this example. An absent event leaves
the node's execution provider unverified. Optimizations can fuse or rename
nodes, so the name match used here is scoped to this graph with graph
optimization disabled. A node event describes runtime execution at the EP
level. For device kernel records, see [GPU Profiling](#gpu-profiling).

## Qualcomm QNN EP

As mentioned in the [QNN EP Doc](../../execution-providers/QNN-ExecutionProvider.md) profiling is supported

### Cross-Platform CSV Tracing

The Qualcomm AI Engine Direct SDK (QNN SDK) supports profiling. QNN will output to CSV in a text format if a dev were to use the QNN SDK directly outside ONNX. To enable equivalent functionality, ONNX mimics this support and outputs the same CSV formatting.

If profiling_level is provided then ONNX will append log to current working directory a qnn-profiling-data.csv [file](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/providers/qnn/builder/qnn_backend_manager.cc#L911)

### TraceLogging ETW (Windows) Profiling

As covered in [logging](logging_tracing.md) ONNX supports dynamic enablement of tracing ETW providers. Specifically the following settings. If the Tracelogging provider is enabled and profiling_level was provided, then CSV support is automatically disabled

- Provider Name: Microsoft.ML.ONNXRuntime  
- Provider GUID: 3a26b1ff-7484-7484-7484-15261f42614d  
- Keywords: Profiling = 0x100  per [logging.h](https://github.com/ivberg/onnxruntime/blob/9cb97ee507b9b45d4a896f663590083e7e7568ac/include/onnxruntime/core/common/logging/logging.h#L81)  
- Level: 
  - 5 (VERBOSE) = profiling_level=basic (good details without perf loss)
  - greater than 5 = profiling_level=detailed (individual ops are logged with inference perf hit)  
- Event: [QNNProfilingEvent](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/providers/qnn/builder/qnn_backend_manager.cc#L1083)

## GPU Profiling

To profile CUDA kernels, please add the cupti library to your PATH and use the onnxruntime binary built from source with `--enable_cuda_profiling`.
To profile ROCm kernels, please add the roctracer library to your PATH and use the onnxruntime binary built from source with `--enable_rocm_profiling`. 

Performance numbers from the device will then be attached to those from the host. For example:

```json
{"cat":"Node", "name":"Add_1234", "dur":17, ...}
{"cat":"Kernel", "name":"ort_add_cuda_kernel", dur:33, ...}
```

Here, the "Add" operator from the host initiated a CUDA kernel on device named "ort_add_cuda_kernel" which lasted for 33 microseconds.
If an operator called multiple kernels during execution, the performance numbers of those kernels will all be listed following the call sequence:

```json
{"cat":"Node", "name":<name of the node>, ...}
{"cat":"Kernel", "name":<name of the kernel called first>, ...}
{"cat":"Kernel", "name":<name of the kernel called next>, ...}
```
