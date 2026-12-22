// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/webgpu/tensor/identity.h"
#include "core/framework/int4.h"
#include "core/providers/webgpu/webgpu_execution_provider.h"
#include "core/providers/webgpu/webgpu_supported_types.h"

namespace onnxruntime {
namespace webgpu {

namespace {

// Identity never interprets element values in a shader: it either aliases the input buffer or
// copies the raw bytes through the data transfer manager. So any tensor type with a fixed byte
// layout works without shader changes, including bool and the packed 4-bit types. The schema
// allows int4/uint4 from opset 21.
std::vector<MLDataType> IdentityTypeConstraints(int since_version) {
  std::vector<MLDataType> types = WebGpuSupportedNumberBoolAndUint8Types();
  types.push_back(DataTypeImpl::GetTensorType<int8_t>());
  if (since_version >= 21) {
    types.push_back(DataTypeImpl::GetTensorType<Int4x2>());
    types.push_back(DataTypeImpl::GetTensorType<UInt4x2>());
  }
  return types;
}

}  // namespace

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    1, 12,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", IdentityTypeConstraints(1))
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    13, 13,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("T", IdentityTypeConstraints(13))
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    14, 15,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("V", IdentityTypeConstraints(14))
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    16, 18,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("V", IdentityTypeConstraints(16))
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    19, 20,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("V", IdentityTypeConstraints(19))
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    21, 22,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("V", IdentityTypeConstraints(21))
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    23, 23,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("V", IdentityTypeConstraints(23))
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_VERSIONED_KERNEL_EX(
    Identity,
    kOnnxDomain,
    24, 24,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("V", IdentityTypeConstraints(24))
        .Alias(0, 0),
    Identity);

ONNX_OPERATOR_KERNEL_EX(
    Identity,
    kOnnxDomain,
    25,
    kWebGpuExecutionProvider,
    (*KernelDefBuilder::Create())
        .TypeConstraint("V", IdentityTypeConstraints(25))
        .Alias(0, 0),
    Identity);

}  // namespace webgpu
}  // namespace onnxruntime
