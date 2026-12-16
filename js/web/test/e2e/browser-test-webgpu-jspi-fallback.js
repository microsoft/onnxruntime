// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

'use strict';

it('Browser E2E testing - WebGPU backend JSPI selection and Asyncify fallback', async function () {
  const mode = typeof __ort_arg_jspi === 'string' ? __ort_arg_jspi : 'auto';
  const originalSuspending = WebAssembly.Suspending;
  let restored = false;
  const restoreSuspending = () => {
    if (!restored && mode === 'simulate_unsupported') {
      WebAssembly.Suspending = originalSuspending;
      restored = true;
    }
  };

  if (mode === 'false') {
    ort.env.wasm.jspi = false;
  } else if (mode === 'true') {
    ort.env.wasm.jspi = true;
  } else if (mode === 'simulate_unsupported') {
    // Simulate a browser without JSPI support to verify automatic Asyncify fallback.
    delete WebAssembly.Suspending;
  }

  const isWasmEhSupported = () => {
    try {
      return WebAssembly.validate(
        new Uint8Array([
          0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 3, 2, 1, 0, 10, 10, 1, 8, 1, 1, 105, 31, 64, 0, 11, 11,
        ]),
      );
    } catch {
      return false;
    }
  };
  const isJspiRuntimeSupported =
    typeof WebAssembly !== 'undefined' &&
    'Suspending' in WebAssembly &&
    typeof WebAssembly.promising === 'function' &&
    isWasmEhSupported();

  const expectJspi = mode === 'true' || (mode === 'auto' && isJspiRuntimeSupported);

  try {
    await testFunction(ort, { executionProviders: ['webgpu'] });

    // When proxy mode is disabled, verify the expected .wasm artifact was loaded in this browsing context via
    // Resource Timing API (in proxy mode the fetch happens inside the proxy worker's own performance timeline).
    if (!ort.env.wasm.proxy) {
      const wasmEntries = performance
        .getEntriesByType('resource')
        .map((entry) => entry.name)
        .filter((name) => name.includes('.wasm'));
      const expectedSuffix = expectJspi ? '.jspi.wasm' : '.asyncify.wasm';
      const unexpectedSuffix = expectJspi ? '.asyncify.wasm' : '.jspi.wasm';
      console.log(`mode=${mode}, expectJspi=${expectJspi}, loaded wasm resources:`, wasmEntries);
      assert(wasmEntries.some((name) => name.includes(expectedSuffix)));
      assert(!wasmEntries.some((name) => name.includes(unexpectedSuffix)));
    }
  } finally {
    restoreSuspending();
  }
});
