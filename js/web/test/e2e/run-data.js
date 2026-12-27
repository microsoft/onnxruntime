// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

'use strict';

const NODEJS_TEST_CASES = [
  './node-test-main-no-threads.js',
  './node-test-main.js',
  './node-test-main.mjs',
  './node-test-wasm-path-override-filename.js',
  './node-test-wasm-path-override-prefix.js',
];

// [test_for_same_origin, test_for_cross_origin, main_js, ort_main_js, [test_args], require_shared_array_buffer?]
const BROWSER_TEST_CASES = [
  // IIFE
  [true, true, './browser-test-webgl.js', 'ort.all.min.js'], // webgl
  [true, true, './browser-test-webgl.js', 'ort.webgl.min.js'], // webgl
  [true, true, './browser-test-wasm.js', 'ort.wasm.min.js'], // wasm, ort.wasm
  [true, true, './browser-test-wasm-multi-session-create.js', 'ort.min.js'], // wasm, multi-session create
  [true, true, './browser-test-wasm.js', 'ort.min.js', ['num_threads=1']], // wasm, 1 thread
  [true, true, './browser-test-wasm.js', 'ort.min.js', ['num_threads=2']], // wasm, 2 threads
  [true, true, './browser-test-wasm.js', 'ort.min.js', ['num_threads=2', 'proxy=1']], // wasm, 2 threads, proxy
  [true, true, './browser-test-wasm.js', 'ort.min.js', ['num_threads=1', 'proxy=1']], // wasm, 1 thread, proxy

  // ort.min.mjs
  [true, true, './browser-test-webgl.js', 'ort.webgl.min.mjs'], // webgl
  [true, true, './browser-test-wasm.js', 'ort.min.mjs', ['num_threads=1']], // wasm, 1 thread
  [true, true, './browser-test-wasm.js', 'ort.min.mjs', ['num_threads=2']], // wasm, 2 threads
  [true, true, './browser-test-wasm.js', 'ort.min.mjs', ['num_threads=2', 'proxy=1']], // wasm, 2 threads, proxy
  [true, true, './browser-test-wasm.js', 'ort.min.mjs', ['num_threads=1', 'proxy=1']], // wasm, 1 thread, proxy

  // ort.bundle.min.mjs
  [true, true, './browser-test-wasm.js', 'ort.bundle.min.mjs', ['num_threads=1']], // 1 thread
  [true, true, './browser-test-wasm.js', 'ort.bundle.min.mjs', ['num_threads=2']], // 2 threads
  [true, true, './browser-test-wasm.js', 'ort.bundle.min.mjs', ['num_threads=2', 'proxy=1']], // 2 threads, proxy
  [true, true, './browser-test-wasm.js', 'ort.bundle.min.mjs', ['num_threads=1', 'proxy=1']], // 1 thread, proxy

  // wasm binary override:
  [true, false, './browser-test-wasm-binary-override.js', 'ort.min.js'],
  // standalone Blob-backed embedded bundle (proxy only, pthreads only, proxy + pthreads):
  [true, false, './browser-test-wasm-blob-bundle.js', 'ort.wasm.min.js', [], true],

  // path override:
  // wasm, path override filenames for both mjs and wasm, same origin
  [true, false, './browser-test-wasm-path-override-filename-jsep.js', 'ort.min.js', ['port=9876', 'files=mjs,wasm']],
  [true, false, './browser-test-wasm-path-override-filename.js', 'ort.wasm.min.js', ['port=9876', 'files=mjs,wasm']],
  // wasm, path override filenames for both mjs and wasm, cross origin
  [false, true, './browser-test-wasm-path-override-filename-jsep.js', 'ort.min.js', ['port=8081', 'files=mjs,wasm']],
  [false, true, './browser-test-wasm-path-override-filename.js', 'ort.wasm.min.js', ['port=8081', 'files=mjs,wasm']],
  // wasm, path override filename for wasm, same origin
  [true, false, './browser-test-wasm-path-override-filename-jsep.js', 'ort.min.js', ['port=9876', 'files=wasm']],
  [true, false, './browser-test-wasm-path-override-filename.js', 'ort.wasm.min.js', ['port=9876', 'files=wasm']],
  // wasm, path override filename for wasm, cross origin
  [false, true, './browser-test-wasm-path-override-filename-jsep.js', 'ort.min.js', ['port=8081', 'files=wasm']],
  [false, true, './browser-test-wasm-path-override-filename.js', 'ort.wasm.min.js', ['port=8081', 'files=wasm']],
  // wasm, path override filename for mjs, same origin
  [true, false, './browser-test-wasm-path-override-filename-jsep.js', 'ort.min.js', ['port=9876', 'files=mjs']],
  [true, false, './browser-test-wasm-path-override-filename.js', 'ort.wasm.min.js', ['port=9876', 'files=mjs']],
  // wasm, path override filename for mjs, cross origin
  [false, true, './browser-test-wasm-path-override-filename-jsep.js', 'ort.min.js', ['port=8081', 'files=mjs']],
  [false, true, './browser-test-wasm-path-override-filename.js', 'ort.wasm.min.js', ['port=8081', 'files=mjs']],
  // wasm, path override prefix, same origin
  [true, false, './browser-test-wasm-path-override-prefix.js', 'ort.min.js', ['port=9876']],
  [true, false, './browser-test-wasm-path-override-prefix.js', 'ort.wasm.min.js', ['port=9876']],
  // wasm, path override prefix, cross origin
  [false, true, './browser-test-wasm-path-override-prefix.js', 'ort.min.js', ['port=8081']],
  [false, true, './browser-test-wasm-path-override-prefix.js', 'ort.wasm.min.js', ['port=8081']],

  [true, true, './browser-test-wasm-image-tensor-image.js', 'ort.min.js', ['port=8081']], // pre-post-process
  [true, true, './browser-test-webgpu-custom-device.js', 'ort.webgpu.min.js'], // user-provided GPUDevice
  [true, true, './browser-test-webgpu-custom-device.js', 'ort.jspi.min.js'], // deprecated CDN compatibility
  // device lost during a run (auto JSPI, then Asyncify). Run each only with SharedArrayBuffer enabled, to save time.
  [true, false, './browser-test-webgpu-device-lost.js', 'ort.webgpu.min.js', [], true],
  [true, false, './browser-test-webgpu-device-lost.js', 'ort.webgpu.min.js', ['jspi=false'], true],
  [true, true, './browser-test-webgpu-external-data.js', 'ort.webgpu.min.js'], // external data
  [true, true, './browser-test-webgpu-external-data-blob.js', 'ort.webgpu.min.js'], // external data as Blob (auto JSPI)
  [true, true, './browser-test-webgpu-external-data-blob.js', 'ort.webgpu.min.js', ['jspi=false']], // external data as Blob (Asyncify fallback)
  [true, true, './browser-test-webgpu-external-data-blob.js', 'ort.jspi.min.js'], // deprecated CDN compatibility
  [true, false, './browser-test-webgpu-external-data-chunked.js', 'ort.webgpu.min.js'], // chunked weight upload (JSPI)
  // Combined JSPI + Asyncify fallback on ort.webgpu (external loader and bundled ESM, single/multi-thread, proxy)
  [true, true, './browser-test-webgpu-jspi-fallback.js', 'ort.webgpu.min.js', ['jspi=auto', 'num_threads=1']],
  [true, true, './browser-test-webgpu-jspi-fallback.js', 'ort.webgpu.min.js', ['jspi=false', 'num_threads=1']],
  [
    true,
    true,
    './browser-test-webgpu-jspi-fallback.js',
    'ort.webgpu.min.js',
    ['jspi=simulate_unsupported', 'num_threads=1'],
  ],
  [true, true, './browser-test-webgpu-jspi-fallback.js', 'ort.webgpu.bundle.min.mjs', ['jspi=auto', 'num_threads=2']],
  [true, true, './browser-test-webgpu-jspi-fallback.js', 'ort.webgpu.bundle.min.mjs', ['jspi=false', 'num_threads=2']],
  [
    true,
    true,
    './browser-test-webgpu-jspi-fallback.js',
    'ort.webgpu.bundle.min.mjs',
    ['jspi=simulate_unsupported', 'num_threads=2'],
  ],
  [
    true,
    true,
    './browser-test-webgpu-jspi-fallback.js',
    'ort.webgpu.bundle.min.mjs',
    ['jspi=auto', 'num_threads=1', 'proxy=1'],
  ],
  [
    true,
    true,
    './browser-test-webgpu-jspi-fallback.js',
    'ort.webgpu.bundle.min.mjs',
    ['jspi=false', 'num_threads=1', 'proxy=1'],
  ],
  [
    true,
    true,
    './browser-test-webgpu-jspi-fallback.js',
    'ort.webgpu.bundle.min.mjs',
    ['jspi=auto', 'num_threads=2', 'proxy=1'],
    true,
  ],
  [
    true,
    true,
    './browser-test-webgpu-jspi-fallback.js',
    'ort.webgpu.bundle.min.mjs',
    ['jspi=false', 'num_threads=2', 'proxy=1'],
    true,
  ],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.min.js',
    ['jspi_case=strict_unsupported', 'set_jspi_true=1'],
  ],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.bundle.min.mjs',
    ['jspi_case=strict_unsupported', 'set_jspi_true=1'],
  ],
  [true, false, './browser-test-webgpu-jspi-errors.js', 'ort.webgpu.min.js', ['jspi_case=eh_unsupported_fallback']],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.bundle.min.mjs',
    ['jspi_case=eh_unsupported_fallback'],
  ],
  [true, false, './browser-test-webgpu-jspi-errors.js', 'ort.webgpu.min.js', ['jspi_case=invalid_flag_resets_to_auto']],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.bundle.min.mjs',
    ['jspi_case=wasm_paths_asyncify_object', 'port=9876'],
  ],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.bundle.min.mjs',
    ['jspi_case=wasm_paths_asyncify_object', 'hashed=1', 'port=9876'],
  ],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.bundle.min.mjs',
    ['jspi_case=wasm_paths_asyncify_object', 'renamed=1', 'num_threads=2', 'port=9876'],
  ],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.bundle.min.mjs',
    ['jspi_case=wasm_binary_asyncify', 'port=9876'],
  ],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.bundle.min.mjs',
    ['jspi_case=wasm_binary_jspi_blob_streaming', 'port=9876'],
  ],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.min.js',
    ['jspi_case=init_timeout_during_import', 'num_threads=2'],
    true,
  ],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.min.js',
    ['jspi_case=non_retryable_500_no_fallback', 'num_threads=2'],
    true,
  ],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.min.js',
    ['jspi_case=wasm_paths_prefix_asyncify_only', 'port=9876'],
  ],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.min.js',
    ['jspi_case=plain_cpu_override_blob_external_data', 'port=9876'],
  ],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.min.js',
    ['jspi_case=custom_jspi_override_blob_streaming', 'port=9876'],
  ],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.min.js',
    ['jspi_case=concurrent_blob_session_create'],
  ],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.webgpu.min.js',
    ['jspi_case=frozen_globals_degrade_gracefully', 'num_threads=2', 'port=9876'],
  ],
  [true, false, './browser-test-webgpu-jspi-errors.js', 'ort.jspi.min.js', ['jspi_case=strict_unsupported']],
  [true, false, './browser-test-webgpu-jspi-errors.js', 'ort.jspi.bundle.min.mjs', ['jspi_case=strict_unsupported']],
  [true, false, './browser-test-webgpu-jspi-errors.js', 'ort.jspi.min.js', ['jspi_case=deprecated_jspi_warning']],
  [
    true,
    false,
    './browser-test-webgpu-jspi-errors.js',
    'ort.jspi.bundle.min.mjs',
    ['jspi_case=deprecated_jspi_warning'],
  ],
];

// [bundle_path, format]
const BUNDLER_TEST_CASES = [
  ['./dist/webpack_esm_js/ort-test-e2e.bundle.mjs', 'esm'],
  ['./dist/webpack_umd_js/ort-test-e2e.bundle.js', 'iife'],
  ['./dist/rollup_esm_js/ort-test-e2e.bundle.mjs', 'esm'],
  ['./dist/rollup_umd_js/ort-test-e2e.bundle.js', 'iife'],
  ['./dist/parcel_esm_js/main.js', 'esm'],
  ['./dist/parcel_umd_js/main.js', 'iife'],
  ['./dist/vite_esm_js/ort-test-e2e.bundle.mjs', 'esm'],
  ['./dist/vite_umd_js/ort-test-e2e.bundle.js', 'iife'],
];

module.exports = {
  NODEJS_TEST_CASES,
  BROWSER_TEST_CASES,
  BUNDLER_TEST_CASES,
};
