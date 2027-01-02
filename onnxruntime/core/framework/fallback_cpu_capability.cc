// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#if !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD)

#include "core/framework/fallback_cpu_capability.h"
#include "core/common/inlined_containers.h"

#include <queue>

#include "core/framework/op_kernel.h"
#include "core/framework/tensorprotoutils.h"
#include "core/framework/utils.h"

namespace onnxruntime {

namespace {
constexpr int64_t kSmallInitializerThreshold = 100;

constexpr bool IsUnsupportedCpuFallbackElemType(int32_t elem_type) noexcept {
  switch (elem_type) {
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT16:
    case ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16:
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E4M3FN:
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E4M3FNUZ:
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E5M2:
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT8E5M2FNUZ:
    case ONNX_NAMESPACE::TensorProto_DataType_FLOAT4E2M1:
      return true;
    default:
      return false;
  }
}

bool IsUnsupportedCpuFallbackType(const NodeArg& arg) {
  const ONNX_NAMESPACE::TypeProto* type_proto = arg.TypeAsProto();
  return type_proto != nullptr &&
         utils::HasTensorType(*type_proto) &&
         IsUnsupportedCpuFallbackElemType(type_proto->tensor_type().elem_type());
}

static bool IsSmallInitializer(const onnxruntime::GraphViewer& graph, const NodeArg* arg) {
  // 'true' in the function call is to let the searching for the initializer
  // continue in the outer scopes of the current (sub-)graph if applicable
  const ONNX_NAMESPACE::TensorProto* initializer_tensor =
      graph.GetGraph().GetInitializer(arg->Name(), true);

  // Not an initializer at all
  if (initializer_tensor == nullptr) {
    return false;
  }

  // Check if "small" enough
  int64_t size = 1;
  for (auto& dim : initializer_tensor->dims()) {
    size *= dim;
  }

  return size <= kSmallInitializerThreshold;
}
}  // namespace

std::unordered_set<NodeIndex> GetCpuPreferredNodes(const onnxruntime::GraphViewer& graph,
                                                   const IExecutionProvider::IKernelLookup& kernel_lookup,
                                                   gsl::span<const NodeIndex> tentative_nodes,
                                                   const logging::Logger& logger) {
  // automatic conversion from const std::vector&
  const auto& ordered_nodes = graph.GetNodesInTopologicalOrder();
  InlinedVector<size_t> node_id_to_order_map(graph.MaxNodeIndex());
  for (size_t id = 0, limit = ordered_nodes.size(); id < limit; ++id) {
    const NodeIndex& node_id = ordered_nodes[id];
    node_id_to_order_map[node_id] = id;
  }

  // If return false, n1 will be output first; If return true, n2 will be output first
  auto greater_order_comp = [&](const NodeIndex n1, const NodeIndex n2) {
    return node_id_to_order_map[n1] > node_id_to_order_map[n2];
  };

  std::priority_queue<NodeIndex, std::vector<NodeIndex>, decltype(greater_order_comp)> candidates(greater_order_comp);

  InlinedHashSet<const NodeArg*> cpu_output_args;

  InlinedHashSet<NodeIndex> provider_nodes;
  provider_nodes.reserve(tentative_nodes.size());

  InlinedHashMap<NodeIndex, const KernelCreateInfo*> node_to_kernel;
  node_to_kernel.reserve(tentative_nodes.size());

  for (auto& node_id : tentative_nodes) {
    provider_nodes.insert(node_id);
    const Node* node = graph.GetNode(node_id);

    const KernelCreateInfo* kernel_info = kernel_lookup.LookUpKernel(*node);
    // at least one registry has a target provider's kernel for this node
    ORT_ENFORCE(kernel_info != nullptr);
    node_to_kernel.insert({node_id, kernel_info});

    // first, find all the direct consumer of cpu tensors.
    ORT_THROW_IF_ERROR(node->ForEachWithIndex(
        node->OutputDefs(),
        [&](const NodeArg& node_arg, size_t out_index) {
          if (utils::IsOutputOnCpu(*node, kernel_info, out_index)) {
            cpu_output_args.insert(&node_arg);
            auto consumer_nodes = graph.GetConsumerNodes(node_arg.Name());
            for (auto& consumer_node : consumer_nodes) {
              candidates.push(consumer_node->Index());
              LOGS(logger, INFO) << "Candidate for fallback CPU execution: " << consumer_node->Name();
            }
          }
          return Status::OK();
        }));
  }

  // Also seed from already-CPU-fallback or graph-input-only integer/bool ancestor nodes that feed into
  // a provider node's OrtMemTypeCPUInput (e.g. GroupQueryAttention's total_sequence_length), so the entire
  // small scalar chain stays on CPU instead of round-tripping CPU -> GPU -> MemcpyToHost -> CPU.
  auto is_integer_or_bool_arg = [](const NodeArg* arg) -> bool {
    if (arg == nullptr || !arg->Exists()) return false;
    const ONNX_NAMESPACE::TypeProto* type_proto = arg->TypeAsProto();
    if (type_proto == nullptr || !utils::HasTensorType(*type_proto)) return false;
    switch (type_proto->tensor_type().elem_type()) {
      case ONNX_NAMESPACE::TensorProto_DataType_BOOL:
      case ONNX_NAMESPACE::TensorProto_DataType_INT8:
      case ONNX_NAMESPACE::TensorProto_DataType_UINT8:
      case ONNX_NAMESPACE::TensorProto_DataType_INT16:
      case ONNX_NAMESPACE::TensorProto_DataType_UINT16:
      case ONNX_NAMESPACE::TensorProto_DataType_INT32:
      case ONNX_NAMESPACE::TensorProto_DataType_UINT32:
      case ONNX_NAMESPACE::TensorProto_DataType_INT64:
      case ONNX_NAMESPACE::TensorProto_DataType_UINT64:
        return true;
      default:
        return false;
    }
  };
  {
    InlinedHashSet<NodeIndex> cpu_input_ancestors;
    std::queue<NodeIndex> back_q;
    for (NodeIndex node_id : ordered_nodes) {
      const Node* node = graph.GetNode(node_id);
      if (node == nullptr) {
        continue;
      }
      const KernelCreateInfo* kernel_info = nullptr;
      if (auto k_it = node_to_kernel.find(node_id); k_it != node_to_kernel.end()) {
        kernel_info = k_it->second;
      } else if (!node->GetExecutionProviderType().empty() &&
                 node->GetExecutionProviderType() != kCpuExecutionProvider) {
        kernel_info = kernel_lookup.LookUpKernel(*node);
      }
      if (kernel_info == nullptr) {
        continue;
      }
      const auto& input_defs = node->InputDefs();
      for (size_t in_idx = 0; in_idx < input_defs.size(); ++in_idx) {
        if (!input_defs[in_idx]->Exists() ||
            !kernel_info->kernel_def->IsInputOnCpu(in_idx) ||
            !is_integer_or_bool_arg(input_defs[in_idx]) ||
            cpu_output_args.find(input_defs[in_idx]) != cpu_output_args.end()) {
          continue;
        }
        const Node* producer = graph.GetProducerNode(input_defs[in_idx]->Name());
        if (producer != nullptr && cpu_input_ancestors.insert(producer->Index()).second) {
          back_q.push(producer->Index());
        }
      }
    }
    while (!back_q.empty()) {
      NodeIndex cur_id = back_q.front();
      back_q.pop();
      const Node* cur_node = graph.GetNode(cur_id);
      if (cur_node == nullptr) {
        continue;
      }
      if (provider_nodes.find(cur_id) == provider_nodes.end()) {
        if (cur_node->GetExecutionProviderType().empty() ||
            cur_node->GetExecutionProviderType() == kCpuExecutionProvider) {
          candidates.push(cur_id);
        }
        continue;
      }
      bool has_producer = false;
      bool all_inputs_int_or_bool = true;
      for (const NodeArg* input : cur_node->InputDefs()) {
        if (!input->Exists()) continue;
        if (!is_integer_or_bool_arg(input)) {
          all_inputs_int_or_bool = false;
          continue;
        }
        // Stop at existing CPUOutput boundaries (e.g. Shape) already seeded by the forward pass.
        if (cpu_output_args.find(input) != cpu_output_args.end()) {
          has_producer = true;
          continue;
        }
        const Node* producer = graph.GetProducerNode(input->Name());
        if (producer != nullptr) {
          has_producer = true;
          if (cpu_input_ancestors.insert(producer->Index()).second) {
            back_q.push(producer->Index());
          }
        }
      }
      if (!has_producer && all_inputs_int_or_bool) {
        candidates.push(cur_id);
      }
    }
  }

  const auto& graph_inputs = graph.GetInputs();
  InlinedHashSet<NodeIndex> visited;
  visited.reserve(candidates.size());
  std::unordered_set<NodeIndex> cpu_nodes;
  cpu_nodes.reserve(candidates.size());
  // The algo below is trying to identity a subgraph that only depends on cpu tensors.
  // Usually it is a subgraph that doing shape calculation based on a GPU tensor, then reshape it back.
  // The detail:
  // for each candidate, if one of its input is a cpu tensor and the Non-CPU kernel doesn't mark it as cpu input,
  // force the node to CPU to avoid memory cpu and add its output to the small cpu tensors.
  while (!candidates.empty()) {
    NodeIndex cur = candidates.top();
    candidates.pop();

    auto p = visited.insert(cur);
    if (!p.second)
      continue;

    auto* node = graph.GetNode(cur);
    if (provider_nodes.find(cur) == provider_nodes.end()) {
      // Nodes not in provider_nodes are either have EP assigned or no kernel found on target EP.
      // we assume these nodes will fallback to CPU, so add all direct consumers of all outputs to candidates.
      if (node->GetExecutionProviderType().empty() || node->GetExecutionProviderType() == kCpuExecutionProvider) {
        for (auto* output : node->OutputDefs()) {
          cpu_output_args.insert(output);
        }
        for (auto it = node->OutputNodesBegin(); it != node->OutputNodesEnd(); ++it) {
          candidates.push((*it).Index());
        }
      }
      continue;
    }

    bool place_in_cpu = true;
    for (size_t i = 0; i < node->InputDefs().size(); ++i) {
      auto* input = node->InputDefs()[i];

      // Reduced-precision types have little to no CPU kernel coverage, so never force them to CPU.
      if (IsUnsupportedCpuFallbackType(*input)) {
        place_in_cpu = false;
        break;
      }

      // allow placing on CPU if it's a small initializer or graph input
      if (IsSmallInitializer(graph, input) ||
          std::find(graph_inputs.begin(), graph_inputs.end(), input) != graph_inputs.end()) {
        continue;
      }

      // the input is not a CPU tensor
      if (cpu_output_args.find(input) == cpu_output_args.end()) {
        place_in_cpu = false;
        break;
      }

      // input is a CPU tensor, but it's intended to be consumed as CPU input by the target EP
      if (node_to_kernel[cur]->kernel_def->IsInputOnCpu(i)) {
        place_in_cpu = false;
        break;
      }
    }

    if (place_in_cpu) {
      cpu_nodes.insert(cur);
      LOGS(logger, INFO) << "ORT optimization- Force fallback to CPU execution for node: " << node->Name()
                         << " because the CPU execution path is deemed faster than overhead involved with execution "
                            "on other EPs capable of executing this node";
      for (auto* output : node->OutputDefs()) {
        cpu_output_args.insert(output);
      }
      for (auto it = node->OutputNodesBegin(); it != node->OutputNodesEnd(); ++it) {
        candidates.push((*it).Index());
      }
    }
  }

  return cpu_nodes;
}

}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) || defined(ORT_EXTENDED_MINIMAL_BUILD)
