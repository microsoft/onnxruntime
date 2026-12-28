// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

'use strict';

import * as ortWasm from 'onnxruntime-web/wasm';
import * as ortWebgpu from 'onnxruntime-web/webgpu';
import { setupMultipleThreads, default as testInferenceAndValidate } from './shared.js';

if (typeof it !== 'undefined') {
  if (typeof SharedArrayBuffer === 'undefined') {
    it('Browser package consuming test - single-thread - [js][esm]', async function () {
      await testInferenceAndValidate(ortWasm, { executionProviders: ['wasm'] });
      await testInferenceAndValidate(ortWebgpu, { executionProviders: ['webgpu'] });
    });
  } else {
    it('Browser package consuming test - multi-thread - [js][esm]', async function () {
      setupMultipleThreads(ortWasm);
      await testInferenceAndValidate(ortWasm, { executionProviders: ['wasm'] });
      setupMultipleThreads(ortWebgpu);
      await testInferenceAndValidate(ortWebgpu, { executionProviders: ['webgpu'] });
    });
  }
}
