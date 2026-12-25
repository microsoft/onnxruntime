// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

'use strict';

const ortWasm = require('onnxruntime-web/wasm');
const ortWebgpu = require('onnxruntime-web/webgpu');
const { setupMultipleThreads, testInferenceAndValidate } = require('./shared');

if (typeof it !== 'undefined') {
  if (typeof SharedArrayBuffer === 'undefined') {
    it('Browser package consuming test - single-thread - [js][commonjs]', async function () {
      await testInferenceAndValidate(ortWasm, { executionProviders: ['wasm'] });
      await testInferenceAndValidate(ortWebgpu, { executionProviders: ['webgpu'] });
    });
  } else {
    it('Browser package consuming test - multi-thread - [js][commonjs]', async function () {
      setupMultipleThreads(ortWasm);
      await testInferenceAndValidate(ortWasm, { executionProviders: ['wasm'] });
      setupMultipleThreads(ortWebgpu);
      await testInferenceAndValidate(ortWebgpu, { executionProviders: ['webgpu'] });
    });
  }
}
