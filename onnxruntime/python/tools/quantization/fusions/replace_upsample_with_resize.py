# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
from __future__ import annotations

import onnx

from ..onnx_model import ONNXModel
from .fusion import Fusion


class ReplaceUpsampleWithResize(Fusion):
    """Replace the deprecated Upsample operator of opset 10 with Resize.

    Upsample-9 (kept in opset 10 as deprecated) and Resize-10 take the same inputs, so only the
    operator type changes. The version converter then upgrades Resize to opset 11. Models with
    opset 9 or below must keep Upsample because the version converter handles it directly.
    """

    def __init__(self, model: ONNXModel):
        """Initialize."""
        super().__init__(model, "Resize", "Upsample")

    def fuse(
        self,
        node: onnx.NodeProto,
        input_name_to_nodes: dict[str, list[onnx.NodeProto]],
        output_name_to_node: dict[str, onnx.NodeProto],
    ):
        """Replace Upsample with Resize."""
        resize_node = onnx.helper.make_node("Resize", node.input, node.output, name=node.name)
        resize_node.attribute.extend(node.attribute)

        self.nodes_to_remove.append(node)
        self.nodes_to_add.append(resize_node)

    def apply(self) -> bool:
        """Apply."""
        if super().apply():
            self.model.topological_sort()
            return True
        return False
