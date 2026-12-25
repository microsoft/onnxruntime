// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Structure-aware fuzzing of ONNX models: libprotobuf-mutator mutates onnx::ModelProto messages, which are then
// loaded and run like in the ONNX model fuzzer. The corpus is binary .onnx files, so it can be shared with that
// fuzzer.

#include <cstdint>
#include <string>

#include "core/graph/onnx_protobuf.h"
#include "fuzz_session.h"
#include "src/libfuzzer/libfuzzer_macro.h"

namespace {

// Default-domain opset imported when a mutation removes it.
constexpr int64_t kFallbackOpsetVersion = 21;

// Repairs the model fields that ONNX Runtime validates before it builds the graph, so that mutations of other fields
// are not all rejected up front.
void FixModelHeader(ONNX_NAMESPACE::ModelProto* model, unsigned int /*seed*/) {
  if (model->ir_version() < ONNX_NAMESPACE::Version::IR_VERSION_2017_11_3 ||
      model->ir_version() > ONNX_NAMESPACE::Version::IR_VERSION) {
    model->set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  }

  for (const auto& opset : model->opset_import()) {
    if (opset.domain().empty() || opset.domain() == "ai.onnx") {
      return;
    }
  }
  auto* opset = model->add_opset_import();
  opset->set_domain("");
  opset->set_version(kFallbackOpsetVersion);
}

protobuf_mutator::libfuzzer::PostProcessorRegistration<ONNX_NAMESPACE::ModelProto> fix_model_header = {FixModelHeader};

}  // namespace

DEFINE_BINARY_PROTO_FUZZER(const ONNX_NAMESPACE::ModelProto& model) {
  std::string bytes;
  if (!model.SerializeToString(&bytes)) {
    return;
  }
  onnxruntime::fuzzing::CreateAndRunSession(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(),
                                            onnxruntime::fuzzing::ModelFormat::kOnnx);
}
