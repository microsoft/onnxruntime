// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#ifdef _MSC_VER
// Protobuf and Abseil headers trigger these at /W4.
#pragma warning(push)
#pragma warning(disable : 4100)  // unreferenced formal parameter
#pragma warning(disable : 4127)  // conditional expression is constant
#pragma warning(disable : 4267)  // conversion from size_t, possible loss of data
#pragma warning(disable : 4458)  // declaration hides class member
#endif
#include <onnx/onnx-ml.pb.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif
