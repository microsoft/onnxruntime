// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <functional>
#include <memory>
#include <utility>

#include "core/providers/webgpu/webgpu_external_header.h"
#include "core/framework/data_transfer_manager.h"
#include "core/framework/execution_provider.h"
#include "core/providers/webgpu/webgpu_execution_provider.h"

#include "core/providers/webgpu/program.h"
#include "core/providers/webgpu/webgpu_context.h"
#include "core/framework/op_kernel.h"

namespace onnxruntime {

class Tensor;

namespace webgpu {

class WebGpuContext;
class BufferManager;

//
// Class ComputeContextBase is designed to provide basic context information
// for running a compute shader program.
//
// An instance of ComputeContextBase does not depend on OpKernelContext, which needs an execution frame to be created.
//
class ComputeContextBase {
 public:
  // Nested accessor class to provide controlled access to BufferManager
  class BufferManagerAccessor {
    // access to BufferManager is limited to class WebGpuContext.
    // This ensures no access to BufferManager from other classes, avoiding
    // potential misuse.
    friend class WebGpuContext;

   private:
    static const webgpu::BufferManager& Get(const ComputeContextBase& context);
    static CommandRecordingState& GetRecording(const ComputeContextBase& context);
  };

  ComputeContextBase(WebGpuContext& webgpu_context,
                     const WebGpuExecutionProvider& ep,
                     const OpKernel& op_kernel);

  ~ComputeContextBase() = default;

  //
  // Get the node name.
  //
  inline decltype(auto) NodeName() const {
    return op_kernel_.Node().Name();
  }

  //
  // Get the operator type.
  //
  inline decltype(auto) OpType() const {
    return op_kernel_.Node().OpType();
  }

  template <typename NodeT>
  static bool NodeHasInput(const NodeT& node, size_t index) {
    if constexpr (requires { node.InputExists(index); }) {
      return node.InputExists(index);
    } else {
      const auto& input_defs = node.InputDefs();
      return index < input_defs.size() && input_defs[index] != nullptr && input_defs[index]->Exists();
    }
  }

  inline bool NodeInputExists(size_t index) const {
    return NodeHasInput(op_kernel_.Node(), index);
  }

  //
  // Get various information from the WebGPU context.
  //

  inline const wgpu::AdapterInfo& AdapterInfo() const {
    return webgpu_context_.AdapterInfo();
  }
  inline const wgpu::Limits& DeviceLimits() const {
    return webgpu_context_.DeviceLimits();
  }
  inline bool HasFeature(wgpu::FeatureName feature) const {
    return ep_.DeviceHasFeature(feature);
  }
  inline bool HasWGSLLanguageFeature(wgpu::WGSLLanguageFeatureName feature) const {
    return webgpu_context_.Instance().HasWGSLLanguageFeature(feature);
  }
  inline const wgpu::AdapterPropertiesSubgroupMatrixConfigs& SubgroupMatrixConfigs() const {
    return webgpu_context_.SubgroupMatrixConfigs();
  }

  //
  // Get Split-K configuration.
  //
  inline const SplitKConfig& GetSplitKConfig() const {
    return webgpu_context_.GetSplitKConfig();
  }

  //
  // Get whether graph capture is enabled.
  //
  inline bool IsGraphCaptureEnabled() const {
    return ep_.IsGraphCaptureEnabled();
  }

  //
  // Get the multi rotary cache concatenation offset (0 = disabled).
  //
  inline uint32_t MultiRotaryCacheConcatOffset() const {
    return ep_.MultiRotaryCacheConcatOffset();
  }

  //
  // Get the KV cache quantization bit width (0 = disabled, 4 = TurboQuant, 8 = symmetric block quantization).
  //
  inline uint32_t KvCacheQuantizationBits() const {
    return ep_.KvCacheQuantizationBits();
  }

  //
  // Get whether KV cache quantization is enabled.
  //
  inline bool KvCacheQuantizationEnabled() const {
    return ep_.KvCacheQuantizationEnabled();
  }

  //
  // Get whether MatMulNBits dot products accumulate in f32 rather than in the output element type.
  //
  inline bool EnableMatmulFp32Accumulation() const {
    return ep_.EnableMatmulFp32Accumulation();
  }

  inline std::optional<MatMulAlgorithm> ForcedMatMulAlgorithm() const {
    return ep_.ForcedMatMulAlgorithm();
  }

  //
  // Get the logger.
  //
  inline const auto& Logger() const {
#if defined(ORT_USE_EP_API_ADAPTERS)
    return ep_.GetEpLogger();
#else
    return *ep_.GetLogger();
#endif
  }

  //
  // Create GPU tensor.
  //
  // This method creates a tensor of the given data type and shape, using the WebGPU allocator.
  // The tensor owns the underlying WebGPU storage buffer.
  // In the plugin, the temp-space allocator is the existing Session device allocator,
  // not an Env shared allocator or a new allocator created for each tensor.
  //
  Tensor CreateGPUTensor(MLDataType data_type, const TensorShape& shape);

  //
  // Run a compute shader program.
  //
  inline Status RunProgram(const ProgramBase& program) {
    return webgpu_context_.Run(*this, program);
  }

  inline Status FlushAndWaitChecked() {
    return webgpu_context_.FlushAndWaitChecked(ep_.BufferManager(), ep_.Recording());
  }

  inline Status RunAndWaitChecked(const std::function<Status()>& enqueue) {
    return webgpu_context_.RunAndWaitChecked(ep_.BufferManager(), ep_.Recording(), enqueue);
  }

 protected:
  WebGpuContext& webgpu_context_;
  const WebGpuExecutionProvider& ep_;
  const OpKernel& op_kernel_;
  OpKernelContext* kernel_context_{nullptr};

 private:
  friend class WebGpuContext;
  Status RunWithPackedInputs(const ProgramBase& program, uint64_t bindings);
};

//
// Class ComputeContext provides all information a `ComputeContextBase` provides, and also
// access to `OpKernelContext` for input and output tensors.
//
class ComputeContext final : public ComputeContextBase {
 public:
  ComputeContext(WebGpuContext& webgpu_context,
                 const WebGpuExecutionProvider& ep,
                 const OpKernel& op_kernel,
                 OpKernelContext& kernel_context);

  ~ComputeContext() = default;

  // Check a later dispatch before an earlier one modifies caller-owned state.
  Status ValidateStorageBindings(const ProgramBase& program) const;

  //
  // Get the kernel context.
  //
  inline OpKernelContext& KernelContext() {
    return *kernel_context_;
  }

  //
  // Get input tensor.
  //
  template <typename T = onnxruntime::Tensor>
  inline const T* Input(int index) const {
    return kernel_context_->Input<T>(index);
  }

  //
  // Get input count.
  //
  inline int InputCount() const {
    return kernel_context_->InputCount();
  }

  //
  // Set output tensor.
  //
  template <typename TensorShapeType>
  inline Tensor* Output(int index, TensorShapeType&& shape) {
    return kernel_context_->Output(index, std::forward<TensorShapeType>(shape));
  }

  //
  // Get output count.
  //
  inline int OutputCount() const {
    return kernel_context_->OutputCount();
  }

  //
  // Create CPU tensor.
  //
  // This method creates a tensor of the given data type and shape, using the CPU allocator.
  // The tensor owns the underlying CPU memory buffer.
  //
  template <typename TensorShapeType>
  Tensor CreateCPUTensor(MLDataType data_type, TensorShapeType&& shape) {
    AllocatorPtr allocator;
    ORT_THROW_IF_ERROR(kernel_context_->GetTempSpaceCPUAllocator(&allocator));
    return {data_type, std::forward<TensorShapeType>(shape), allocator};
  }

  //
  // Copy data from a tensor to another tensor.
  //
  // This method assumes that both tensors have the same data size.
  //
  inline Status CopyTensor(const Tensor& src, Tensor& dst) {
    return op_kernel_.Info().GetDataTransferManager().CopyTensor(src, dst);
  }

  //
  // Fill a GPU tensor with zeros.
  //
  inline void FillZero(Tensor& dst) {
    WGPUBuffer buffer = reinterpret_cast<WGPUBuffer>(dst.MutableDataRaw());
    webgpu_context_.ClearBuffer(buffer, dst.SizeInBytes(), ep_.Recording());
  }
};

}  // namespace webgpu
}  // namespace onnxruntime
