// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

'use strict';

if (typeof window !== 'undefined') {
  require('./backends/webgpu/test-upload');
  if (!BUILD_DEFS.DISABLE_JSEP) {
    require('./backends/webgpu/test-group-query-attention');
  } else {
    // Native WebGPU EP only: JSEP rejects re-registering different external buffers under graph capture.
    require('./backends/webgpu/test-graph-capture-io-binding');
  }
  require('./backends/webgpu/test-view-op-registrations');
  require('./backends/webnn/test-webnn-session');
  require('./backends/webgl/test-glsl-function-inliner');
  require('./backends/webgl/test-conv-new');
  require('./backends/webgl/test-pack-unpack');
  require('./backends/webgl/test-reshape-packed');
  require('./backends/webgl/test-matmul-packed');
}

require('./backends/wasm/test-model-metadata');
require('./backends/wasm/test-lora-adapter');
require('./backends/wasm/test-operator-type-coverage');

require('./ep-context-data-read');

require('./pool-output-shape');

require('./opset');
