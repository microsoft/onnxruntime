// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

'use strict';

// Verify importing a standalone embedded ESM bundle from a `blob:` URL with `env.wasm.wasmBinary` works across
// proxy-only, pthreads-only, and proxy+pthreads startup without failing on relative worker URL resolution.
const documentUrl = document.currentScript.src;

it('Browser E2E testing - Blob-backed embedded bundle (proxy and pthreads)', async function () {
  assert(typeof SharedArrayBuffer !== 'undefined');

  const bundleUrl = new URL('./node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs', documentUrl).href;
  const wasmUrl = new URL('./node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm', documentUrl).href;

  const [bundleRes, wasmRes] = await Promise.all([fetch(bundleUrl), fetch(wasmUrl)]);
  assert(bundleRes.ok);
  assert(wasmRes.ok);

  const [bundleCode, wasmBytes] = await Promise.all([bundleRes.text(), wasmRes.arrayBuffer()]);

  const origNumThreads = globalThis.__ort_arg_num_threads;
  const origProxy = globalThis.__ort_arg_proxy;
  const runCase = async (numThreads, proxy) => {
    // Use a fresh Blob URL per case so each mode exercises independent module/worker initialization.
    // Keep the Blob URL alive during the test page lifetime since active proxy/pthread workers reference it.
    const blobUrl = URL.createObjectURL(new Blob([bundleCode], { type: 'text/javascript' }));
    try {
      const blobOrt = await import(blobUrl);
      blobOrt.env.wasm.wasmBinary = wasmBytes.slice(0);
      globalThis.__ort_arg_num_threads = String(numThreads);
      globalThis.__ort_arg_proxy = proxy ? '1' : '0';
      await testFunction(blobOrt, { executionProviders: ['wasm'] });
      assert(blobOrt.env.wasm.numThreads === numThreads);
      assert(blobOrt.env.wasm.proxy === proxy);
    } finally {
      globalThis.__ort_arg_num_threads = origNumThreads;
      globalThis.__ort_arg_proxy = origProxy;
    }
  };

  // Proxy only (single-threaded)
  await runCase(1, true);
  // Pthreads only (multi-threaded)
  await runCase(2, false);
  // Proxy + pthreads together
  await runCase(2, true);
});
