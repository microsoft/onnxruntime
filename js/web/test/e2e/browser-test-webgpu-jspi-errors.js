// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

'use strict';

it('Browser E2E testing - WebGPU JSPI error handling, overrides, and deprecation warning', async function () {
  const mode = typeof __ort_arg_jspi_case === 'string' ? __ort_arg_jspi_case : 'strict_unsupported';
  const originalSuspending = WebAssembly.Suspending;
  const originalValidate = WebAssembly.validate;
  const originalWarn = console.warn;

  try {
    if (mode === 'strict_unsupported') {
      // With env.wasm.jspi = true, missing JSPI must throw.
      if (typeof __ort_arg_set_jspi_true === 'string' && __ort_arg_set_jspi_true === '1') {
        ort.env.wasm.jspi = true;
      }
      delete WebAssembly.Suspending;

      let threw = false;
      try {
        await testFunction(ort, { executionProviders: ['webgpu'] });
      } catch (e) {
        threw = /WebAssembly JSPI is not supported/i.test(String(e));
        console.log('Caught expected error:', String(e));
      }
      assert(threw);
    } else if (mode === 'eh_unsupported_fallback') {
      // Simulate an environment with WebAssembly.Suspending/promising present, but modern Wasm EH (exnref/try_table)
      // unsupported: ort.webgpu must fall back to Asyncify instead of failing to instantiate .jspi.wasm.
      WebAssembly.validate = (bytes) => {
        const arr = new Uint8Array(bytes.buffer || bytes, bytes.byteOffset || 0, bytes.byteLength || bytes.length);
        if (arr.includes(0x1f)) {
          return false;
        }
        return originalValidate.call(WebAssembly, bytes);
      };

      await testFunction(ort, { executionProviders: ['webgpu'] });

      const wasmEntries = performance
        .getEntriesByType('resource')
        .map((entry) => entry.name)
        .filter((name) => name.includes('.wasm'));
      console.log('eh_unsupported_fallback loaded wasm resources:', wasmEntries);
      assert(wasmEntries.some((name) => name.includes('.asyncify.wasm')));
      assert(!wasmEntries.some((name) => name.includes('.jspi.wasm')));
    } else if (mode === 'invalid_flag_resets_to_auto') {
      // Non-boolean env.wasm.jspi must warn and reset to undefined (auto-detect).
      ort.env.wasm.jspi = 'invalid';
      await testFunction(ort, { executionProviders: ['webgpu'] });
      assert(ort.env.wasm.jspi === undefined);
    } else if (mode === 'wasm_paths_asyncify_object') {
      // Existing consumer passing only wasmPaths.wasm = '...asyncify.wasm' (including bundler content-hashed names or
      // arbitrarily renamed files) without setting env.wasm.jspi = false must succeed on the Asyncify loader.
      const base = `http://localhost:${__ort_arg_port || '9876'}/`;
      const wasmFilename =
        typeof __ort_arg_hashed === 'string' && __ort_arg_hashed === '1'
          ? 'ort-wasm-simd-threaded.asyncify-Ab12Cd34.wasm'
          : typeof __ort_arg_renamed === 'string' && __ort_arg_renamed === '1'
            ? 'custom-renamed.wasm'
            : 'ort-wasm-simd-threaded.asyncify.wasm';
      ort.env.wasm.wasmPaths = {
        wasm: new URL(`./test-wasm-path-override/${wasmFilename}`, base).href,
      };
      await testFunction(ort, { executionProviders: ['webgpu'] });

      const wasmEntries = performance
        .getEntriesByType('resource')
        .map((entry) => entry.name)
        .filter((name) => name.includes('.wasm'));
      assert(wasmEntries.some((name) => name.includes(wasmFilename)));
      assert(!wasmEntries.some((name) => name.includes('.jspi.wasm')));
    } else if (mode === 'wasm_binary_asyncify') {
      // Existing consumer passing Asyncify bytes in env.wasm.wasmBinary without setting env.wasm.jspi = false
      // must auto-detect from the Wasm Import section and pair with the Asyncify loader — even if a Tag section
      // (section id = 13, Wasm EH) is present.
      const base = `http://localhost:${__ort_arg_port || '9876'}/`;
      const wasmUrl = new URL('./test-wasm-path-override/ort-wasm-simd-threaded.asyncify.wasm', base).href;
      const resp = await fetch(wasmUrl);
      assert(resp.ok);
      ort.env.wasm.wasmBinary = await resp.arrayBuffer();
      await testFunction(ort, { executionProviders: ['webgpu'] });
    } else if (mode === 'wasm_binary_jspi_blob_streaming') {
      // Passing genuine JSPI bytes in env.wasm.wasmBinary must auto-detect JSPI from the Wasm Import section,
      // pair with the JSPI loader, and enable on-demand Blob external-data streaming.
      const base = `http://localhost:${__ort_arg_port || '9876'}/`;
      const wasmUrl = new URL('./test-wasm-path-override/ort-wasm-simd-threaded.jspi.wasm', base).href;
      const resp = await fetch(wasmUrl);
      assert(resp.ok);
      ort.env.wasm.wasmBinary = await resp.arrayBuffer();
      const blob = await (await fetch('./model_with_orig_ext_data.bin')).blob();
      let arrayBufferCalled = false;
      let sliceCalled = false;
      const origSlice = blob.slice.bind(blob);
      blob.arrayBuffer = () => {
        arrayBufferCalled = true;
        throw new Error('Blob.arrayBuffer() must not be called when JSPI Blob streaming is active');
      };
      blob.slice = (...args) => {
        sliceCalled = true;
        return origSlice(...args);
      };
      const session = await ort.InferenceSession.create('./model_with_orig_ext_data.onnx', {
        executionProviders: ['webgpu'],
        externalData: [{ data: blob, path: 'model_with_orig_ext_data.bin' }],
      });
      assert(!arrayBufferCalled);
      assert(sliceCalled);
      const fetches = await session.run({ X: new ort.Tensor('float32', [1, 1], [1, 2]) });
      assert(fetches.Y instanceof ort.Tensor);
      assert(fetches.Y.data[0] === 1 && fetches.Y.data[1] === 1 && fetches.Y.data[2] === 0);
    } else if (mode === 'init_timeout_during_import') {
      // A stalled cross-origin preload inside importWasmModule must be bounded by env.wasm.initTimeout and must not
      // start an Asyncify fallback retry after the deadline expires.
      const warnings = [];
      const originalFetch = window.fetch;
      let resolvePendingFetch;
      let fetchCount = 0;
      console.warn = (...args) => {
        warnings.push(args.join(' '));
        originalWarn.apply(console, args);
      };
      window.fetch = (input, init) => {
        const url = typeof input === 'string' ? input : input && input.url ? input.url : '';
        if (url.includes('stalled-host.invalid')) {
          fetchCount++;
          return new Promise((resolve) => {
            resolvePendingFetch = resolve;
          });
        }
        return originalFetch.call(window, input, init);
      };
      try {
        ort.env.wasm.wasmPaths = 'http://stalled-host.invalid/dist/';
        ort.env.wasm.initTimeout = 150;
        const start = Date.now();
        let threwTimeout = false;
        try {
          await testFunction(ort, { executionProviders: ['webgpu'] });
        } catch (e) {
          threwTimeout = /timeout: 150ms/i.test(String(e));
        }
        const elapsed = Date.now() - start;
        assert(threwTimeout);
        assert(elapsed < 2000);
        assert(fetchCount === 1);
        assert(!warnings.some((w) => /Falling back to Asyncify/i.test(w)));
      } finally {
        if (resolvePendingFetch) {
          resolvePendingFetch(new Response('', { status: 404 }));
        }
        window.fetch = originalFetch;
      }
    } else if (mode === 'non_retryable_500_no_fallback') {
      // Non-403/404 HTTP errors (e.g., HTTP 500 server failure) from preloading the JSPI module must not trigger a
      // redundant Asyncify fallback fetch.
      const warnings = [];
      const originalFetch = window.fetch;
      let fetchCount = 0;
      console.warn = (...args) => {
        warnings.push(args.join(' '));
        originalWarn.apply(console, args);
      };
      window.fetch = (input, init) => {
        const url = typeof input === 'string' ? input : input && input.url ? input.url : '';
        if (url.includes('server-error.invalid')) {
          fetchCount++;
          return Promise.resolve(new Response('Internal Server Error', { status: 500 }));
        }
        return originalFetch.call(window, input, init);
      };
      try {
        ort.env.wasm.wasmPaths = 'http://server-error.invalid/dist/';
        let threw500 = false;
        try {
          await testFunction(ort, { executionProviders: ['webgpu'] });
        } catch (e) {
          threw500 = /HTTP 500/.test(String(e));
        }
        assert(threw500);
        assert(fetchCount === 1);
        assert(!warnings.some((w) => /Falling back to Asyncify/i.test(w)));
      } finally {
        window.fetch = originalFetch;
      }
    } else if (mode === 'wasm_paths_prefix_asyncify_only') {
      // Existing consumer self-hosting only .asyncify.{mjs,wasm} under a custom wasmPaths string prefix must warn
      // and transparently fall back to Asyncify when .jspi.{mjs,wasm} is absent (404).
      const base = `http://localhost:${__ort_arg_port || '9876'}/`;
      const warnings = [];
      console.warn = (...args) => {
        warnings.push(args.join(' '));
        originalWarn.apply(console, args);
      };
      ort.env.wasm.wasmPaths = new URL('./test-wasm-path-override-asyncify-only/', base).href;
      await testFunction(ort, { executionProviders: ['webgpu'] });
      assert(warnings.some((w) => /Falling back to Asyncify/i.test(w)));
    } else if (mode === 'deprecated_jspi_warning') {
      // Deprecated ort.jspi.* bundle must continue working and emit a one-time deprecation warning.
      const warnings = [];
      console.warn = (...args) => {
        warnings.push(args.join(' '));
        originalWarn.apply(console, args);
      };
      await testFunction(ort, { executionProviders: ['webgpu'] });
      const depWarnings = warnings.filter((w) => /ort\.jspi\.\* are deprecated/i.test(w));
      assert(depWarnings.length === 1);
    } else if (mode === 'plain_cpu_override_blob_external_data') {
      // Overriding both mjs and wasm with the plain CPU build (which lacks both asyncInit and the JSPI async Blob
      // loader) must NOT set jspiEnabled = true — even if an unrelated JSPI Wasm module is instantiated concurrently
      // while ORT is initializing; Blob external data must be materialized via loadFile() and succeed.
      const base = `http://localhost:${__ort_arg_port || '9876'}/`;
      ort.env.wasm.wasmPaths = {
        mjs: new URL('./test-wasm-path-override/ort-wasm-simd-threaded.mjs', base).href,
        wasm: new URL('./test-wasm-path-override/ort-wasm-simd-threaded.wasm', base).href,
      };
      const blob = await (await fetch('./model_with_orig_ext_data.bin')).blob();
      // Minimal valid Wasm module importing `env.f : () -> ()` and `env.m : memory 1` (instantiated with a
      // WebAssembly.Suspending import and its own WebAssembly.Memory to simulate an unrelated JSPI library running
      // concurrently during ORT's plain-CPU initialization).
      const unrelatedJspiWasm = new Uint8Array([
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x02, 0x12, 0x02, 0x03,
        0x65, 0x6e, 0x76, 0x01, 0x66, 0x00, 0x00, 0x03, 0x65, 0x6e, 0x76, 0x01, 0x6d, 0x02, 0x00, 0x01,
      ]);
      const unrelatedImports = {
        env: {
          f: typeof WebAssembly.Suspending === 'function' ? new WebAssembly.Suspending(async () => {}) : () => {},
          m: new WebAssembly.Memory({ initial: 1 }),
        },
      };
      // Trigger the unrelated JSPI instantiation when ORT fetches its custom `.wasm` binary so it is guaranteed to run
      // while the scoped WebAssembly.instantiate* wrappers are installed.
      const originalFetch = window.fetch;
      let unrelatedPromise;
      window.fetch = (input, init) => {
        const url = typeof input === 'string' ? input : input && input.url ? input.url : '';
        if (!unrelatedPromise && url.includes('ort-wasm-simd-threaded.wasm')) {
          unrelatedPromise = WebAssembly.instantiate(unrelatedJspiWasm, unrelatedImports);
        }
        return originalFetch.call(window, input, init);
      };
      let session;
      try {
        session = await ort.InferenceSession.create('./model_with_orig_ext_data.onnx', {
          executionProviders: ['wasm'],
          externalData: [{ data: blob, path: 'model_with_orig_ext_data.bin' }],
        });
        assert(!!unrelatedPromise);
        await unrelatedPromise;
      } finally {
        window.fetch = originalFetch;
      }
      const fetches = await session.run({ X: new ort.Tensor('float32', [1, 1], [1, 2]) });
      const Y = fetches.Y;
      assert(Y instanceof ort.Tensor);
      assert(Y.dims.length === 2 && Y.dims[0] === 2 && Y.dims[1] === 3);
      assert(Y.data[0] === 1 && Y.data[1] === 1 && Y.data[2] === 0);
    } else if (mode === 'custom_jspi_override_blob_streaming') {
      // Genuine JSPI wasmPaths override must still detect JSPI Blob-streaming capability and stream the Blob on demand
      // (calling Blob.prototype.slice/stream rather than materializing via Blob.prototype.arrayBuffer).
      const base = `http://localhost:${__ort_arg_port || '9876'}/`;
      ort.env.wasm.wasmPaths = {
        mjs: new URL('./test-wasm-path-override/ort-wasm-simd-threaded.jspi.mjs', base).href,
        wasm: new URL('./test-wasm-path-override/ort-wasm-simd-threaded.jspi.wasm', base).href,
      };
      const blob = await (await fetch('./model_with_orig_ext_data.bin')).blob();
      let arrayBufferCalled = false;
      let sliceCalled = false;
      const origSlice = blob.slice.bind(blob);
      blob.arrayBuffer = () => {
        arrayBufferCalled = true;
        throw new Error('Blob.arrayBuffer() must not be called when JSPI Blob streaming is active');
      };
      blob.slice = (...args) => {
        sliceCalled = true;
        return origSlice(...args);
      };
      const session = await ort.InferenceSession.create('./model_with_orig_ext_data.onnx', {
        executionProviders: ['webgpu'],
        externalData: [{ data: blob, path: 'model_with_orig_ext_data.bin' }],
      });
      assert(!arrayBufferCalled);
      assert(sliceCalled);
      const fetches = await session.run({ X: new ort.Tensor('float32', [1, 1], [1, 2]) });
      const Y = fetches.Y;
      assert(Y instanceof ort.Tensor);
      assert(Y.dims.length === 2 && Y.dims[0] === 2 && Y.dims[1] === 3);
      assert(Y.data[0] === 1 && Y.data[1] === 1 && Y.data[2] === 0);
    } else if (mode === 'concurrent_blob_session_create') {
      // Concurrent createSession calls where session A suspends on a Blob read while session B (with no external data)
      // finishes and cleans up must be serialized so B's unmountExternalData() does not delete A's mounted files.
      const blob = await (await fetch('./model_with_orig_ext_data.bin')).blob();
      const [sessionA, sessionB] = await Promise.all([
        ort.InferenceSession.create('./model_with_orig_ext_data.onnx', {
          executionProviders: ['webgpu'],
          externalData: [{ data: blob, path: 'model_with_orig_ext_data.bin' }],
        }),
        ort.InferenceSession.create('./model.onnx', {
          executionProviders: ['webgpu'],
        }),
      ]);
      const fetchesA = await sessionA.run({ X: new ort.Tensor('float32', [1, 1], [1, 2]) });
      assert(fetchesA.Y instanceof ort.Tensor);
      assert(fetchesA.Y.data[0] === 1 && fetchesA.Y.data[1] === 1);
      const dataA = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
      const dataB = Float32Array.from([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);
      const fetchesB = await sessionB.run({
        a: new ort.Tensor('float32', dataA, [3, 4]),
        b: new ort.Tensor('float32', dataB, [4, 3]),
      });
      assert(fetchesB.c instanceof ort.Tensor);
      assert(fetchesB.c.data[0] === 700 && fetchesB.c.data[8] === 3300);
    } else if (mode === 'frozen_globals_degrade_gracefully') {
      // In hardened environments (e.g., SES/LavaMoat) where globalThis.Worker and WebAssembly.instantiate* are
      // non-writable, initialization with multi-threading and custom wasmPaths overrides must still succeed instead of
      // throwing a TypeError on global assignment.
      const base = `http://localhost:${__ort_arg_port || '9876'}/`;
      ort.env.wasm.wasmPaths = {
        mjs: new URL('./test-wasm-path-override/ort-wasm-simd-threaded.jspi.mjs', base).href,
        wasm: new URL('./test-wasm-path-override/ort-wasm-simd-threaded.jspi.wasm', base).href,
      };
      const origWorkerDesc = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
      const origInstDesc = Object.getOwnPropertyDescriptor(WebAssembly, 'instantiate');
      const origInstStreamDesc = Object.getOwnPropertyDescriptor(WebAssembly, 'instantiateStreaming');
      try {
        if (origWorkerDesc && origWorkerDesc.configurable) {
          Object.defineProperty(globalThis, 'Worker', { ...origWorkerDesc, writable: false });
        }
        if (origInstDesc && origInstDesc.configurable) {
          Object.defineProperty(WebAssembly, 'instantiate', { ...origInstDesc, writable: false });
        }
        if (origInstStreamDesc && origInstStreamDesc.configurable) {
          Object.defineProperty(WebAssembly, 'instantiateStreaming', { ...origInstStreamDesc, writable: false });
        }
        await testFunction(ort, { executionProviders: ['webgpu'] });
      } finally {
        if (origWorkerDesc && origWorkerDesc.configurable) {
          Object.defineProperty(globalThis, 'Worker', origWorkerDesc);
        }
        if (origInstDesc && origInstDesc.configurable) {
          Object.defineProperty(WebAssembly, 'instantiate', origInstDesc);
        }
        if (origInstStreamDesc && origInstStreamDesc.configurable) {
          Object.defineProperty(WebAssembly, 'instantiateStreaming', origInstStreamDesc);
        }
      }
    } else {
      throw new Error(`Unknown jspi_case: ${mode}`);
    }
  } finally {
    if (WebAssembly.Suspending !== originalSuspending) {
      WebAssembly.Suspending = originalSuspending;
    }
    WebAssembly.validate = originalValidate;
    console.warn = originalWarn;
  }
});
