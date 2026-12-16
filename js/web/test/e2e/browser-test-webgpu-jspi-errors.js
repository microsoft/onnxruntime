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
      // must auto-detect from the Wasm binary sections and pair with the Asyncify loader.
      const base = `http://localhost:${__ort_arg_port || '9876'}/`;
      const wasmUrl = new URL('./test-wasm-path-override/ort-wasm-simd-threaded.asyncify.wasm', base).href;
      const resp = await fetch(wasmUrl);
      assert(resp.ok);
      ort.env.wasm.wasmBinary = await resp.arrayBuffer();
      await testFunction(ort, { executionProviders: ['webgpu'] });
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
      // loader) must NOT set jspiEnabled = true; Blob external data must be materialized via loadFile() and succeed.
      const base = `http://localhost:${__ort_arg_port || '9876'}/`;
      ort.env.wasm.wasmPaths = {
        mjs: new URL('./test-wasm-path-override/ort-wasm-simd-threaded.mjs', base).href,
        wasm: new URL('./test-wasm-path-override/ort-wasm-simd-threaded.wasm', base).href,
      };
      const blob = await (await fetch('./model_with_orig_ext_data.bin')).blob();
      const session = await ort.InferenceSession.create('./model_with_orig_ext_data.onnx', {
        executionProviders: ['wasm'],
        externalData: [{ data: blob, path: 'model_with_orig_ext_data.bin' }],
      });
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
