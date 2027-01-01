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

    def apply(self) -> bool:
        """Rename the nodes in place, in the main graph and in all nested subgraphs."""
        updated = False
        graphs = [self.model.graph()]
        while graphs:
            for node in graphs.pop().node:
                if node.op_type == self.search_op_type and node.domain in ("", "ai.onnx"):
                    node.op_type = self.fused_op_type
                    updated = True
                for attribute in node.attribute:
                    if attribute.type == onnx.AttributeProto.GRAPH:
                        graphs.append(attribute.g)
                    elif attribute.type == onnx.AttributeProto.GRAPHS:
                        graphs.extend(attribute.graphs)
        return updated
