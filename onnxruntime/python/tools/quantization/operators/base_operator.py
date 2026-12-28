import onnx


def _outer_scope_inputs(graph):
    """Names that nodes of a subgraph, or of subgraphs nested in it, read from an enclosing graph."""
    defined = {value.name for value in graph.input} | {init.name for init in graph.initializer}
    used = []
    for node in graph.node:
        names = list(node.input)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                names.extend(_outer_scope_inputs(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    names.extend(_outer_scope_inputs(subgraph))
        used.extend(name for name in names if name and name not in defined and name not in used)
        defined.update(node.output)
    return used


class QuantOperatorBase:
    def __init__(self, onnx_quantizer, onnx_node):
        self.quantizer = onnx_quantizer
        self.node = onnx_node

    def should_quantize(self):
        if not self.quantizer.should_quantize_node(self.node):
            return False

        return self.quantizer.is_float_tensor(self.node.input[0])

    def quantize(self):
        """
        Given a node which does not support quantization, this method checks whether the input to
        this node is quantized and adds a DequantizeLinear node to dequantize this input back to FP32
            parameter node: Current node
            parameter new_nodes_list: List of new nodes created before processing current node
            return: List of new nodes created
        """
        # Values read inside a subgraph of this node (e.g. an If branch) also need their float version.
        subgraph_inputs = []
        for attr in self.node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                subgraph_inputs.extend(_outer_scope_inputs(attr.g))
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    subgraph_inputs.extend(_outer_scope_inputs(subgraph))
        for node_input in [*self.node.input, *dict.fromkeys(subgraph_inputs)]:
            dequantize_node = self.quantizer._dequantize_value(node_input)
            if dequantize_node is not None:
                self.quantizer.new_nodes.append(dequantize_node)

        # Append the original node
        self.quantizer.new_nodes.append(self.node)
