---
title: I/O Binding
grand_parent: Performance
parent: Tune performance
nav_order: 5
---

# I/O Binding

When working with non-CPU execution providers, it's most efficient to have inputs (and/or outputs) arranged on the target device (abstracted by the execution provider used) prior to executing the graph (calling `Run()`). When the input is not copied to the target device, ORT copies it from the CPU as part of the `Run()` call. Similarly, if the output is not pre-allocated on the device, ORT assumes that the output is requested on the CPU and copies it from the device as the last step of the `Run()` call. This eats into the execution time of the graph, misleading users into thinking ORT is slow when the majority of the time is spent in these copies. 

To address this, we've introduced the notion of IOBinding. The key idea is to arrange for inputs to be copied to the device and for outputs to be pre-allocated on the device prior to calling `Run()`. IOBinding is available in all our language bindings. 

With the CUDA execution provider, `Run()` by default waits for the work on the device to finish before it returns, also when the outputs stay on the device. When you benchmark a model with CUDA, you can therefore time the `Run()` call without copying the outputs to the CPU first. The [`disable_synchronize_execution_providers` run option](../../execution-providers/CUDA-ExecutionProvider.md#performance-tuning) turns this off.

This is not true for every execution provider. For example, DirectML and WebGPU submit the work at the end of `Run()` without waiting for it, so with outputs on the device you may only measure the submission. For other providers, check how they signal that the work is complete, or include the copy of the outputs to the CPU in the measured time.

Following are code snippets in various languages demonstrating the usage of this feature.

* C++
    ```c++
    Ort::Env env;
    Ort::Session session(env, model_path, session_options);
    Ort::IoBinding io_binding{session};
    auto input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_tensor_values.data(), input_tensor_size, input_node_dims.data(), 4);
    io_binding.BindInput("input1", input_tensor);
    Ort::MemoryInfo output_mem_info{"Cuda", OrtDeviceAllocator, 0,
                                    OrtMemTypeDefault};
    // Use this to bind output to a device when the shape is not known in advance. If the shape is known you can use the other overload of this function that takes an Ort::Value as input (IoBinding::BindOutput(const char* name, const Value& value)).
    // This internally calls the BindOutputToDevice C API.

    io_binding.BindOutput("output1", output_mem_info);
    session.Run(run_options, io_binding);
    ```

   Notice that in the above code sample the output tensor is not allocated before binding it, rather an `Ort::MemoryInfo` is bound as output.
This is an effective way to let the session allocate the tensor depending on the needed shapes.
Especially for data dependent shapes or dynamic shapes this can be a great solution to get the right allocation.
However in case the output shape is known and the output tensor should be reused it is beneficial to bind an `Ort::Value` to the output as well. This can be allocated using the session allocator or external memory. Please refer to the [device tensor docs](../device-tensor.md) for more details:

   ```c++
   Ort::Allocator gpu_allocator(session, output_mem_info);
   auto output_value = Ort::Value::CreateTensor(
        gpu_allocator, output_shape.data(), output_shape.size(),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
   io_binding.BindOutput("output1", output_value);
   ```

* Python (see [Python API docs](https://onnxruntime.ai/docs/api/python))

    The model in this example has one input `X` with shape `[N, 3]` and one output `Y`.

    ```python
    import numpy as np
    import onnxruntime as ort

    # Use "cuda" and providers=["CUDAExecutionProvider"] to keep the data on the GPU.
    device = "cpu"
    session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
    binding = session.io_binding()

    # Bind a NumPy array. If the model needs the input on another device,
    # the copy to that device starts here.
    binding.bind_cpu_input("X", np.ones((2, 3), dtype=np.float32))
    # Wait for that copy to finish before calling Run().
    binding.synchronize_inputs()
    # Let ORT allocate the output on the device during Run().
    binding.bind_output("Y", device)

    session.run_with_iobinding(binding)
    y = binding.copy_outputs_to_cpu()[0]  # NumPy array

    # An input that is already on the device is used as is, without a copy.
    x_device = ort.OrtValue.ortvalue_from_numpy(np.ones((4, 3), dtype=np.float32), device, 0)
    binding.bind_ortvalue_input("X", x_device)
    # The batch size changed, so bind the output again (see below).
    binding.bind_output("Y", device)

    session.run_with_iobinding(binding)
    y_device = binding.get_outputs()[0]  # OrtValue that stays on the device
    print(y.shape, y_device.shape(), y_device.device_name())
    ```

    `y_device` can be bound as an input of another session with `bind_ortvalue_input`, so the data does not leave the device between the two models.

* C# (see [OrtIoBindingAllocationTest.cs](https://github.com/microsoft/onnxruntime/blob/main/csharp/test/Microsoft.ML.OnnxRuntime.Tests.Common/OrtIoBindingAllocationTest.cs))

## How the bindings behave

The names below are from the C API. The other language bindings wrap the same functions:

| C API | C++ (`Ort::IoBinding`) | C# (`OrtIoBinding`) | Python (`IOBinding`) |
|---|---|---|---|
| `BindInput` | `BindInput` | `BindInput` | `bind_cpu_input`, `bind_input`, `bind_ortvalue_input` |
| `BindOutput`, `BindOutputToDevice` | `BindOutput` | `BindOutput`, `BindOutputToDevice` | `bind_output`, `bind_ortvalue_output` |
| `SynchronizeBoundInputs` | `SynchronizeInputs` | `SynchronizeBoundInputs` | `synchronize_inputs` |
| `SynchronizeBoundOutputs` | `SynchronizeOutputs` | `SynchronizeBoundOutputs` | `synchronize_outputs` |
| `ClearBoundInputs`, `ClearBoundOutputs` | `ClearBoundInputs`, `ClearBoundOutputs` | `ClearBoundInputs`, `ClearBoundOutputs` | `clear_binding_inputs`, `clear_binding_outputs` |

### Inputs

* `BindInput` checks where the nodes that consume the input run. If the value is on another device, for example on the CPU while the model runs on CUDA, ORT allocates a buffer on that device and starts the copy inside `BindInput`. With CUDA the copy is asynchronous (`cudaMemcpyAsync`), so it may still be running when `BindInput` returns.
* If the value is already on the right device, ORT does not copy it. The binding uses your buffer directly.
* `Run()` does not wait for the copies started by `BindInput`. Call `SynchronizeBoundInputs` after binding the inputs and before `Run()` when an input had to be copied. For CUDA this waits until the device is idle (`cudaDeviceSynchronize`), so it is a blocking call. For the CPU execution provider, and for providers that do not implement it, such as WebGPU, it does nothing, so it is safe to call but does not guarantee that the copy has finished on every provider.
* If the input data is produced on another stream, the order matters:
  * If `BindInput` copies the value, the copy is queued on ORT's own stream when `BindInput` is called, and it does not wait for your stream. Make sure the producer has finished (for example, synchronize your stream) before you call `BindInput`. Calling `SynchronizeBoundInputs` afterwards is too late: it waits for both the producer and the copy, but the copy may already have read incomplete data.
  * If the value is already on the right device and is used without a copy, call `SynchronizeBoundInputs` (or synchronize your stream) after binding and before `Run()`.
* Bindings stay in place between `Run()` calls. You only need to call `BindInput` again when the input changes. Binding the same name again replaces the old value.
* If ORT copied the input at bind time, changes you make later to your original buffer are not seen. Call `BindInput` again with the new data. If ORT uses your buffer directly, the next `Run()` reads whatever is in that buffer at that time.
* `Run()` fails if a required input of the model is not bound.

### Outputs

* Only the outputs you bind are returned. You can bind just the outputs you need.
* Binding an output to a device without a buffer (`BindOutputToDevice` in C and C#, `BindOutput(name, memory_info)` in C++, `bind_output(name, device)` in Python) lets ORT allocate the output during `Run()`. Use this when the output shape is not known in advance.
* After `Run()`, the binding keeps the output that ORT allocated, and the next `Run()` writes into the same buffer. If the shape is the same, this overwrites the values you got from the previous run. If the shape changes, for example because the batch size changed, that `Run()` fails. Bind the output again before the next `Run()` if its shape can change or if you need to keep the previous result.
* With CUDA, `Run()` waits for the compute stream before it returns, so you only need `SynchronizeBoundOutputs` if you turned that off with the [`disable_synchronize_execution_providers` run option](../../execution-providers/CUDA-ExecutionProvider.md#performance-tuning) and want to read the outputs on the CPU or on another stream.
* Other execution providers can behave differently. For example, DirectML and WebGPU submit the work at the end of `Run()` without waiting for it, whatever the run option says. `SynchronizeBoundOutputs` waits for that work with DirectML, but not with WebGPU, which does not implement it. If your outputs stay on the device, check how your execution provider signals that the work is complete.
