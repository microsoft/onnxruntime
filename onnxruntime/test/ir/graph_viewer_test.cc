// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <iostream>
#include "core/graph/function_impl.h"
#include "core/graph/graph_viewer.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/asserts.h"
#include "gtest/gtest.h"
#include "gmock/gmock.h"

using namespace ONNX_NAMESPACE;
namespace onnxruntime {
namespace test {

TEST(GraphViewer, FilteredGraph) {
  auto model_uri = ORT_TSTR("testdata/scan_1.onnx");

  std::shared_ptr<Model> p_model;
  ASSERT_STATUS_OK(Model::Load(model_uri, p_model, nullptr, DefaultLoggingManager().DefaultLogger()));
  Graph& graph = p_model->MainGraph();

  // create a GraphViewer that filters to the first 2 nodes.
  IndexedSubGraph subgraph;
  std::unique_ptr<IndexedSubGraph::MetaDef> metadef = std::make_unique<IndexedSubGraph::MetaDef>();
  metadef->name = "TestSubgraph";
  metadef->status = ONNX_NAMESPACE::EXPERIMENTAL;
  metadef->since_version = 1;
  std::unordered_set<std::string> outputs;
  std::unordered_set<const NodeArg*> initializers;

  auto add_inputs = [&](ConstPointerContainer<std::vector<NodeArg*>> defs) {
    for (const auto* def : defs) {
      if (def->Exists()) {
        // not the output of a previous node
        if (outputs.count(def->Name()) == 0) {
          metadef->inputs.push_back(def->Name());
        } else {
          // consumed by node so no longer subgraph output
          // NOTE: Ignoring edge case where a node output is an overall graph output AND a node input
          outputs.erase(def->Name());
        }

        if (graph.IsInitializedTensor(def->Name())) {
          initializers.insert(def);
        }
      }
    }
  };

  auto add_node = [&](const Node& node) {
    subgraph.nodes.push_back(node.Index());
    add_inputs(node.InputDefs());
    add_inputs(node.ImplicitInputDefs());

    for (const auto* def : node.OutputDefs()) {
      outputs.insert(def->Name());
    }
  };

  // first node
  auto cur_node = graph.Nodes().cbegin();
  add_node(*cur_node++);

  // second node
  add_node(*cur_node++);

  subgraph.SetMetaDef(std::move(metadef));

  GraphViewer parent_viewer{graph};
  GraphViewer viewer{parent_viewer, subgraph};
  GraphViewer independently_sorted_viewer{graph, subgraph};
  EXPECT_EQ(viewer.GetNodesInTopologicalOrder(), independently_sorted_viewer.GetNodesInTopologicalOrder());
  EXPECT_EQ(viewer.GetNodesInTopologicalOrder(ExecutionOrder::PRIORITY_BASED),
            independently_sorted_viewer.GetNodesInTopologicalOrder(ExecutionOrder::PRIORITY_BASED));

  EXPECT_EQ(viewer.NumberOfNodes(), 2);
  // we added the first two nodes in the topo order so that should still be the case
  EXPECT_THAT(subgraph.nodes, testing::ContainerEq(viewer.GetNodesInTopologicalOrder()));

  cur_node = graph.Nodes().cbegin();
  auto end_nodes = graph.Nodes().cend();
  int cur_idx = 0;
  while (cur_node != end_nodes) {
    if (cur_idx < 2) {
      EXPECT_NE(viewer.GetNode(cur_node->Index()), nullptr);
    } else {
      EXPECT_EQ(viewer.GetNode(cur_node->Index()), nullptr);
    }

    ++cur_idx;
    ++cur_node;
  }

  const auto* final_metadef = subgraph.GetMetaDef();
  EXPECT_EQ(viewer.GetInputs().size(), final_metadef->inputs.size() - initializers.size());
  EXPECT_EQ(viewer.GetInputsIncludingInitializers().size(), final_metadef->inputs.size());
  EXPECT_EQ(viewer.GetOutputs().size(), final_metadef->outputs.size());
  EXPECT_EQ(viewer.IsSubgraph(), false)
      << "GraphViewer is for a filtered set of nodes of a single graph and not a nested subgraph";

  // Verify the viewer's initializers are filtered as well
  const auto& viewer_initializers = viewer.GetAllInitializedTensors();
  EXPECT_EQ(viewer_initializers.size(), initializers.size());
  // We should have less initializers in the viewer than the underlying graph
  EXPECT_LT(viewer_initializers.size(), graph.GetAllInitializedTensors().size());
  // Pick a initializers which is not in the viewer, and check it is not part of the viewer's initializers
  EXPECT_TRUE(viewer_initializers.count("Constant15770PastValue16469") == 0);
}

static IndexedSubGraph MakeFilter(std::vector<NodeIndex> nodes) {
  IndexedSubGraph filter;
  filter.nodes = std::move(nodes);
  auto metadef = std::make_unique<IndexedSubGraph::MetaDef>();
  metadef->name = "filtered";
  filter.SetMetaDef(std::move(metadef));
  return filter;
}

TEST(GraphViewer, ReusedOrdersPreservePriorityAndRefreshAfterMutation) {
  Model model("orders", false, DefaultLoggingManager().DefaultLogger());
  auto& graph = model.MainGraph();
  TypeProto type;
  type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_FLOAT);
  type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(1);
  auto& input = graph.GetOrCreateNodeArg("input", &type);
  auto& a = graph.GetOrCreateNodeArg("a", &type);
  auto& b = graph.GetOrCreateNodeArg("b", &type);
  auto& c = graph.GetOrCreateNodeArg("c", &type);
  auto& shape = graph.GetOrCreateNodeArg("shape", nullptr);
  auto& size = graph.GetOrCreateNodeArg("size", nullptr);
  auto& removed = graph.GetOrCreateNodeArg("removed", &type);
  auto& d = graph.GetOrCreateNodeArg("d", &type);
  auto& first = graph.AddNode("first", "Relu", "", {&input}, {&a});
  first.SetPriority(20);
  auto& second = graph.AddNode("second", "Relu", "", {&input}, {&b});
  auto& join = graph.AddNode("join", "Add", "", {&a, &b}, {&c});
  auto& shape_node = graph.AddNode("shape", "Shape", "", {&input}, {&shape});
  auto& size_node = graph.AddNode("size", "Size", "", {&input}, {&size});
  auto removed_index = graph.AddNode("removed", "Relu", "", {&input}, {&removed}).Index();
  auto& last = graph.AddNode("last", "Relu", "", {&c}, {&d});
  ASSERT_TRUE(graph.RemoveNode(removed_index));
  ASSERT_STATUS_OK(graph.Resolve());

  auto filter = MakeFilter({last.Index(), first.Index(), size_node.Index(), second.Index()});
  auto check_orders = [&]() {
    // The filtered viewer owns its orders, independently of the source viewer's lifetime.
    auto reused = [&]() {
      GraphViewer parent{graph};
      return std::make_unique<GraphViewer>(parent, filter);
    }();
    GraphViewer independently_sorted{graph, filter};
    EXPECT_EQ(reused->GetNodesInTopologicalOrder(), independently_sorted.GetNodesInTopologicalOrder());
    EXPECT_EQ(reused->GetNodesInTopologicalOrder(ExecutionOrder::PRIORITY_BASED),
              independently_sorted.GetNodesInTopologicalOrder(ExecutionOrder::PRIORITY_BASED));
#ifdef ENABLE_TRAINING
    EXPECT_EQ(reused->GetNodesInTopologicalOrder(ExecutionOrder::MEMORY_EFFICIENT),
              independently_sorted.GetNodesInTopologicalOrder(ExecutionOrder::MEMORY_EFFICIENT));
#endif
    EXPECT_EQ(reused->GetNode(join.Index()), nullptr);
    EXPECT_EQ(reused->GetNode(shape_node.Index()), nullptr);
    EXPECT_EQ(reused->GetNode(removed_index), nullptr);
    EXPECT_EQ(reused->GetNode(first.Index()), &first);
    return reused->GetNodesInTopologicalOrder(ExecutionOrder::PRIORITY_BASED);
  };
  EXPECT_THAT(check_orders(), testing::ElementsAre(size_node.Index(), second.Index(), first.Index(), last.Index()));

  // A new batch must observe priority, topology and node-set changes, even when the Graph address is unchanged.
  second.SetPriority(30);
  EXPECT_THAT(check_orders(), testing::ElementsAre(size_node.Index(), first.Index(), second.Index(), last.Index()));
  graph.AddEdge(second.Index(), first.Index(), 0, 0);
  auto& e = graph.GetOrCreateNodeArg("e", &type);
  auto& added = graph.AddNode("added", "Relu", "", {&d}, {&e});
  filter.nodes.insert(filter.nodes.begin(), added.Index());
  ASSERT_STATUS_OK(graph.Resolve());
  EXPECT_THAT(check_orders(),
              testing::ElementsAre(size_node.Index(), second.Index(), first.Index(), last.Index(), added.Index()));

  GraphViewer parent{graph};
  GraphViewer filtered{parent, filter};
  EXPECT_THROW(GraphViewer(filtered, filter), OnnxRuntimeException);
  auto invalid_filter = MakeFilter({removed_index});
  EXPECT_THROW(GraphViewer(parent, invalid_filter), OnnxRuntimeException);
  auto empty_filter = MakeFilter({});
  GraphViewer empty{parent, empty_filter};
  EXPECT_TRUE(empty.GetNodesInTopologicalOrder().empty());
  EXPECT_TRUE(empty.GetNodesInTopologicalOrder(ExecutionOrder::PRIORITY_BASED).empty());
}

TEST(GraphViewer, ReusedOrdersInNestedAndFunctionGraphs) {
  size_t nested_graphs = 0;
  std::function<void(const Graph&)> check_graph = [&](const Graph& graph) {
    std::vector<NodeIndex> indices;
    for (const auto& node : graph.Nodes()) {
      indices.insert(indices.begin(), node.Index());
      for (const auto& entry : node.GetAttributeNameToSubgraphMap()) {
        ++nested_graphs;
        check_graph(*entry.second);
      }
      if (const auto* function = node.GetFunctionBody()) {
        check_graph(function->Body());
      }
    }
    auto filter = MakeFilter(std::move(indices));
    GraphViewer parent{graph};
    GraphViewer reused{parent, filter};
    GraphViewer independently_sorted{graph, filter};
    EXPECT_EQ(reused.GetNodesInTopologicalOrder(), independently_sorted.GetNodesInTopologicalOrder());
    EXPECT_EQ(reused.GetNodesInTopologicalOrder(ExecutionOrder::PRIORITY_BASED),
              independently_sorted.GetNodesInTopologicalOrder(ExecutionOrder::PRIORITY_BASED));
    EXPECT_EQ(reused.IsSubgraph(), graph.IsSubgraph());
    EXPECT_EQ(reused.ParentNode(), graph.ParentNode());
  };
  for (const auto* path : {ORT_TSTR("testdata/scan_1.onnx"),
                           ORT_TSTR("testdata/model_containing_op_with_function_body.onnx")}) {
    std::shared_ptr<Model> model;
    ASSERT_STATUS_OK(Model::Load(path, model, nullptr, DefaultLoggingManager().DefaultLogger()));
    check_graph(model->MainGraph());
  }
  EXPECT_GT(nested_graphs, 0u);

  Model model("function", false, DefaultLoggingManager().DefaultLogger());
  auto& graph = model.MainGraph();
  TypeProto type;
  type.mutable_tensor_type()->set_elem_type(TensorProto_DataType_FLOAT);
  type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(1);
  auto& input = graph.GetOrCreateNodeArg("input", &type);
  auto& middle = graph.GetOrCreateNodeArg("middle", &type);
  auto& output = graph.GetOrCreateNodeArg("output", &type);
  auto& first = graph.AddNode("first", "Relu", "", {&input}, {&middle});
  auto& second = graph.AddNode("second", "Relu", "", {&middle}, {&output});
  ASSERT_STATUS_OK(graph.Resolve());
  auto function_filter = MakeFilter({first.Index(), second.Index()});
  function_filter.GetMutableMetaDef()->inputs = {"input"};
  function_filter.GetMutableMetaDef()->outputs = {"output"};
  FunctionImpl function{graph, function_filter};
  ASSERT_EQ(function.Body().NumberOfNodes(), 2);
  check_graph(function.Body());
}
}  // namespace test
}  // namespace onnxruntime
