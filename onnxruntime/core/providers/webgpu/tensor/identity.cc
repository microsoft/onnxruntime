// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/tensor/identity.h"
#include "core/providers/webgpu/webgpu_execution_provider.h"
#include "core/providers/webgpu/webgpu_supported_types.h"

namespace onnxruntime {
namespace webgpu {

namespace {

// Identity never interprets element values in a shader: it either aliases the input buffer or
// copies the raw bytes through the data transfer manager. That makes 8-bit types safe to add
// without any shader changes.
const std::vector<MLDataType>& IdentityTypeConstraints() {
  static const std::vector<MLDataType> types = []() {
    std::vector<MLDataType> t = WebGpuSupportedNumberTypes();
    t.push_back(DataTypeImpl::GetTensorType<uint8_t>());
    t.push_back(DataTypeImpl::GetTensorType<int8_t>());
    return t;
  }();
  return types;
}

}  // namespace

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    1, 12,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", IdentityTypeConstraints())
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    13, 13,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", IdentityTypeConstraints())
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    14, 15,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("V", IdentityTypeConstraints())
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    16, 18,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("V", IdentityTypeConstraints())
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    19, 20,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("V", IdentityTypeConstraints())
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    21, 22,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("V", IdentityTypeConstraints())
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    23, 23,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("V", IdentityTypeConstraints())
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    24, 24,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("V", IdentityTypeConstraints())
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_KERNEL_EX(
    Identity,
    kOnnxDomain,
    25,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("V", IdentityTypeConstraints())
        .Alias(0, 0),
    Identity);

}  // namespace webgpu
}  // namespace onnxruntime
