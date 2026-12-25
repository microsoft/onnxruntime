// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import { Env } from 'onnxruntime-common';

import type { OrtWasmModule } from './wasm-types';
import {
  constructWorkerWithCrossOriginFallback,
  importWasmModule,
  inferWasmPathPrefixFromScriptSrc,
} from './wasm-utils-import';

let wasm: OrtWasmModule | undefined;
let initialized = false;
let initializing = false;
let aborted = false;
let jspiEnabled = false;

const isMultiThreadSupported = (): boolean => {
  // If 'SharedArrayBuffer' is not available, WebAssembly threads will not work.
  if (typeof SharedArrayBuffer === 'undefined') {
    return false;
  }

  try {
    // Test for transferability of SABs (for browsers. needed for Firefox)
    // https://groups.google.com/forum/#!msg/mozilla.dev.platform/IHkBZlHETpA/dwsMNchWEQAJ
    if (typeof MessageChannel !== 'undefined') {
      new MessageChannel().port1.postMessage(new SharedArrayBuffer(1));
    }

    // Test for WebAssembly threads capability (for both browsers and Node.js)
    // This typed array is a WebAssembly program containing threaded instructions.
    return WebAssembly.validate(
      new Uint8Array([
        0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 3, 2, 1, 0, 5, 4, 1, 3, 1, 1, 10, 11, 1, 9, 0, 65, 0, 254, 16,
        2, 0, 26, 11,
      ]),
    );
  } catch {
    return false;
  }
};

const isSimdSupported = (): boolean => {
  try {
    // Test for WebAssembly SIMD capability (for both browsers and Node.js)
    // This typed array is a WebAssembly program containing SIMD instructions.

    // The binary data is generated from the following code by wat2wasm:
    //
    // (module
    //   (type $t0 (func))
    //   (func $f0 (type $t0)
    //     (drop
    //       (i32x4.dot_i16x8_s
    //         (i8x16.splat
    //           (i32.const 0))
    //         (v128.const i32x4 0x00000000 0x00000000 0x00000000 0x00000000)))))

    return WebAssembly.validate(
      new Uint8Array([
        0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 3, 2, 1, 0, 10, 30, 1, 28, 0, 65, 0, 253, 15, 253, 12, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 253, 186, 1, 26, 11,
      ]),
    );
  } catch {
    return false;
  }
};

const isRelaxedSimdSupported = (): boolean => {
  try {
    // Test for WebAssembly Relaxed SIMD capability (for both browsers and Node.js)
    // This typed array is a WebAssembly program containing Relaxed SIMD instructions.

    // The binary data is generated from the following code by wat2wasm:
    // (module
    //   (func (result v128)
    //      i32.const 1
    //      i8x16.splat
    //      i32.const 2
    //      i8x16.splat
    //      i32.const 3
    //      i8x16.splat
    //      i32x4.relaxed_dot_i8x16_i7x16_add_s
    //   )
    //  )
    return WebAssembly.validate(
      new Uint8Array([
        0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 19, 1, 17, 0, 65, 1, 253, 15, 65, 2, 253,
        15, 65, 3, 253, 15, 253, 147, 2, 11,
      ]),
    );
  } catch {
    return false;
  }
};

const isWasmExceptionHandlingSupported = (): boolean => {
  try {
    // Test for modern WebAssembly Exception Handling (exnref / try_table), required by JSPI builds compiled with
    // `-fwasm-exceptions -s WASM_LEGACY_EXCEPTIONS=0`.
    //
    // (module
    //   (func
    //     (local exnref)
    //     (try_table)))
    return WebAssembly.validate(
      new Uint8Array([
        0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 3, 2, 1, 0, 10, 10, 1, 8, 1, 1, 105, 31, 64, 0, 11, 11,
      ]),
    );
  } catch {
    return false;
  }
};

const isJspiSupported = (): boolean =>
  typeof WebAssembly !== 'undefined' &&
  'Suspending' in WebAssembly &&
  typeof (WebAssembly as unknown as { promising?: unknown }).promising === 'function' &&
  isWasmExceptionHandlingSupported();

export interface InitializeWebAssemblyOptions {
  /**
   * Rebased URLs for the embedded `.wasm` asset(s) supplied by the proxy wrapper when the worker cannot resolve
   * `import.meta.url` directly. Kept separate from `env.wasm.wasmPaths` so automatic JSPI-to-Asyncify fallback can
   * switch loader and binary together.
   */
  readonly rebasedWasmUrls?: {
    readonly jspi?: string;
    readonly fallback: string;
  };
}

const blobLoaderImportName = '__asyncjs__OrtLoadWebAssemblyExternalDataAsync';
const asyncJsImportPrefix = '__asyncjs__';

const readWasmU32 = (bytes: Uint8Array, state: { pos: number }, end: number): number => {
  let result = 0;
  let multiplier = 1;
  let byte = 0;
  let count = 0;
  do {
    if (state.pos >= end || count >= 5) {
      return -1;
    }
    byte = bytes[state.pos++];
    result += (byte % 128) * multiplier;
    multiplier *= 128;
    count++;
  } while (byte >= 128);
  return result;
};

const isJspiWasmBinary = (binary: ArrayBufferLike | Uint8Array): boolean => {
  const bytes = ArrayBuffer.isView(binary)
    ? new Uint8Array(binary.buffer, binary.byteOffset, binary.byteLength)
    : new Uint8Array(binary);
  // Check Wasm magic ("\0asm") and version 1 header.
  if (
    bytes.byteLength < 8 ||
    bytes[0] !== 0x00 ||
    bytes[1] !== 0x61 ||
    bytes[2] !== 0x73 ||
    bytes[3] !== 0x6d ||
    bytes[4] !== 0x01 ||
    bytes[5] !== 0x00 ||
    bytes[6] !== 0x00 ||
    bytes[7] !== 0x00
  ) {
    return false;
  }

  // Inspect the Wasm Import section (id = 2) for JSPI-specific `__asyncjs__*` imports (e.g.,
  // `__asyncjs__OrtLoadWebAssemblyExternalDataAsync`). Emscripten's JSPI runtime matches these names unminified at
  // instantiation time, whereas Asyncify and plain CPU builds never emit `__asyncjs__*` imports even if they later
  // adopt native Wasm EH (Tag section id = 13).
  const state = { pos: 8 };
  while (state.pos < bytes.byteLength) {
    const sectionId = bytes[state.pos++];
    const size = readWasmU32(bytes, state, bytes.byteLength);
    if (size < 0 || state.pos + size > bytes.byteLength) {
      return false;
    }
    const sectionEnd = state.pos + size;
    if (sectionId === 2) {
      const importCount = readWasmU32(bytes, state, sectionEnd);
      if (importCount < 0) {
        return false;
      }
      for (let i = 0; i < importCount; i++) {
        const modLen = readWasmU32(bytes, state, sectionEnd);
        if (modLen < 0 || state.pos + modLen > sectionEnd) {
          return false;
        }
        state.pos += modLen;

        const nameLen = readWasmU32(bytes, state, sectionEnd);
        if (nameLen < 0 || state.pos + nameLen > sectionEnd) {
          return false;
        }
        if (nameLen >= asyncJsImportPrefix.length) {
          let matchesPrefix = true;
          for (let j = 0; j < asyncJsImportPrefix.length; j++) {
            if (bytes[state.pos + j] !== asyncJsImportPrefix.charCodeAt(j)) {
              matchesPrefix = false;
              break;
            }
          }
          if (matchesPrefix) {
            return true;
          }
        }
        state.pos += nameLen;

        if (state.pos >= sectionEnd) {
          return false;
        }
        const kind = bytes[state.pos++];
        if (kind === 0) {
          // func: typeidx
          if (readWasmU32(bytes, state, sectionEnd) < 0) {
            return false;
          }
        } else if (kind === 1 || kind === 2) {
          // table: reftype + limits; memory: limits
          if (kind === 1) {
            if (state.pos >= sectionEnd) {
              return false;
            }
            state.pos++;
          }
          if (state.pos >= sectionEnd) {
            return false;
          }
          const limitsFlags = bytes[state.pos++];
          if (readWasmU32(bytes, state, sectionEnd) < 0) {
            return false;
          }
          if (limitsFlags % 2 === 1 && readWasmU32(bytes, state, sectionEnd) < 0) {
            return false;
          }
        } else if (kind === 3) {
          // global: valtype + mut
          if (state.pos + 2 > sectionEnd) {
            return false;
          }
          state.pos += 2;
        } else if (kind === 4) {
          // tag: attribute (1 byte) + typeidx
          if (state.pos >= sectionEnd) {
            return false;
          }
          state.pos++;
          if (readWasmU32(bytes, state, sectionEnd) < 0) {
            return false;
          }
        } else {
          return false;
        }
      }
      return false;
    }
    state.pos = sectionEnd;
  }
  return false;
};

const inferJspiFromOverrides = (flags?: Env.WebAssemblyFlags): boolean | undefined => {
  if (!flags) {
    return undefined;
  }
  if (flags.wasmBinary) {
    return isJspiWasmBinary(flags.wasmBinary);
  }
  const wasmPaths = flags.wasmPaths;
  if (wasmPaths && typeof wasmPaths === 'object') {
    const paths = [wasmPaths.wasm, wasmPaths.mjs]
      .map((p) => (p as URL)?.href ?? (typeof p === 'string' ? p : undefined))
      .filter((p): p is string => !!p);
    if (paths.some((p) => /\.asyncify(?:[.-][^/?#]+)?\.(?:wasm|mjs)(?:[?#]|$)/i.test(p))) {
      return false;
    }
    if (paths.some((p) => /\.jspi(?:[.-][^/?#]+)?\.(?:wasm|mjs)(?:[?#]|$)/i.test(p))) {
      return true;
    }
  }
  return undefined;
};

/**
 * Determine whether the current build and environment should use the JSPI artifact pair.
 *
 * Returns `true` when JSPI should be loaded and `false` when Asyncify (or non-JSPI) should be loaded.
 * Throws if JSPI is strictly required by the build or by `flags.jspi === true` (or an explicit `.jspi` override)
 * but is unsupported.
 */
const shouldUseJspi = (flags?: Env.WebAssemblyFlags): boolean => {
  if (!BUILD_DEFS.ENABLE_JSPI) {
    return false;
  }
  const supported = isJspiSupported();
  if (!BUILD_DEFS.ENABLE_JSPI_FALLBACK) {
    if (!supported) {
      throw new Error('WebAssembly JSPI is not supported in the current environment.');
    }
    return true;
  }
  if (flags?.jspi === false) {
    return false;
  }
  if (flags?.jspi === true) {
    if (!supported) {
      throw new Error('WebAssembly JSPI is not supported in the current environment.');
    }
    return true;
  }
  const inferred = inferJspiFromOverrides(flags);
  if (inferred !== undefined) {
    if (inferred && !supported) {
      throw new Error('WebAssembly JSPI is not supported in the current environment.');
    }
    return inferred;
  }
  return supported;
};

export const isJspiEnabled = (): boolean => jspiEnabled;

/**
 * Determine whether a JSPI load/instantiation failure should trigger an automatic fallback to Asyncify.
 *
 * Retries missing-asset errors (HTTP 403/404, browser module import TypeErrors which hide HTTP status codes) and
 * Wasm instantiation/link/compile mismatches (e.g., a renamed Asyncify `.wasm` passed via `wasmPaths.wasm`).
 * Avoids redundant retries when the browser is offline, on out-of-memory `RangeError`s, or on non-403/404 HTTP errors.
 */
const isRetryableJspiError = (error: unknown): boolean => {
  if (typeof navigator !== 'undefined' && navigator.onLine === false) {
    return false;
  }
  if (error instanceof RangeError) {
    return false;
  }
  if (
    typeof WebAssembly !== 'undefined' &&
    (error instanceof WebAssembly.CompileError ||
      error instanceof WebAssembly.LinkError ||
      error instanceof WebAssembly.RuntimeError)
  ) {
    return true;
  }
  if (error instanceof TypeError) {
    return true;
  }
  if (error instanceof Error) {
    const httpMatch = /\bHTTP (\d{3})\b/.exec(error.message);
    if (httpMatch) {
      return httpMatch[1] === '404' || httpMatch[1] === '403';
    }
  }
  if (typeof error === 'string') {
    return /fetching of the wasm failed|failed to load/i.test(error);
  }
  return false;
};

export const initializeWebAssembly = async (
  flags: Env.WebAssemblyFlags,
  options?: InitializeWebAssemblyOptions,
): Promise<void> => {
  if (initialized) {
    return Promise.resolve();
  }
  if (initializing) {
    throw new Error("multiple calls to 'initializeWebAssembly()' detected.");
  }
  if (aborted) {
    throw new Error("previous call to 'initializeWebAssembly()' failed.");
  }

  initializing = true;

  try {
    // wasm flags are already initialized
    const timeout = flags.initTimeout!;
    const deadlineMs = timeout > 0 ? Date.now() + timeout : undefined;
    let numThreads = flags.numThreads!;

    // ensure SIMD is supported
    if (flags.simd === false) {
      // skip SIMD feature checking as it is disabled explicitly by user
    } else if (flags.simd === 'relaxed') {
      // check if relaxed SIMD is supported
      if (!isRelaxedSimdSupported()) {
        throw new Error('Relaxed WebAssembly SIMD is not supported in the current environment.');
      }
    } else if (!isSimdSupported()) {
      throw new Error('WebAssembly SIMD is not supported in the current environment.');
    }

    const useJspi = shouldUseJspi(flags);

    // check if multi-threading is supported
    const multiThreadSupported = isMultiThreadSupported();
    if (numThreads > 1 && !multiThreadSupported) {
      if (typeof self !== 'undefined' && !self.crossOriginIsolated) {
        // eslint-disable-next-line no-console
        console.warn(
          'env.wasm.numThreads is set to ' +
            numThreads +
            ', but this will not work unless you enable crossOriginIsolated mode. ' +
            'See https://web.dev/cross-origin-isolation-guide/ for more info.',
        );
      }

      // eslint-disable-next-line no-console
      console.warn(
        'WebAssembly multi-threading is not supported in the current environment. ' +
          'Falling back to single-threading.',
      );

      // set flags.numThreads to 1 so that OrtInit() will not create a global thread pool.
      flags.numThreads = numThreads = 1;
    }

    const wasmPaths = flags.wasmPaths;
    const wasmPrefixOverride = typeof wasmPaths === 'string' ? wasmPaths : undefined;
    const mjsPathOverrideFlag = (wasmPaths as Env.WasmFilePaths)?.mjs;
    const mjsPathOverride = (mjsPathOverrideFlag as URL)?.href ?? mjsPathOverrideFlag;
    const wasmPathOverrideFlag = (wasmPaths as Env.WasmFilePaths)?.wasm;
    const wasmPathOverride = (wasmPathOverrideFlag as URL)?.href ?? wasmPathOverrideFlag;
    const wasmBinaryOverride = flags.wasmBinary;
    const rebasedWasmUrls = options?.rebasedWasmUrls;

    let didTimeout = false;
    let hasNativeBlobStreamingImport = false;

    const getRemainingTimeout = (): number | undefined => {
      if (deadlineMs === undefined) {
        return undefined;
      }
      const remaining = deadlineMs - Date.now();
      if (remaining <= 0) {
        didTimeout = true;
        throw new Error(`WebAssembly backend initializing failed due to timeout: ${timeout}ms`);
      }
      return remaining;
    };

    const loadAndInstantiate = async (activeUseJspi: boolean): Promise<OrtWasmModule> => {
      const importRemainingTimeout = getRemainingTimeout();

      const effectiveWasmPath =
        wasmPathOverride ??
        (rebasedWasmUrls ? (activeUseJspi ? rebasedWasmUrls.jspi : rebasedWasmUrls.fallback) : undefined);

      const importPromise = importWasmModule(
        mjsPathOverride,
        wasmPrefixOverride,
        numThreads > 1,
        !!wasmBinaryOverride || !!effectiveWasmPath,
        activeUseJspi,
      );

      let importTimeoutHandle: ReturnType<typeof setTimeout> | undefined;
      let importTimedOut = false;
      let objectUrl: string | undefined;
      let ortWasmFactory: Awaited<typeof importPromise>[1];
      let embeddedWasmUrl: string | undefined;
      try {
        if (importRemainingTimeout !== undefined) {
          const raceResult = await Promise.race([
            importPromise,
            new Promise<undefined>((resolve) => {
              importTimeoutHandle = setTimeout(() => {
                importTimedOut = true;
                didTimeout = true;
                resolve(undefined);
              }, importRemainingTimeout);
            }),
          ]);
          if (importTimedOut) {
            // Revoke any preloaded Blob URL if the timed-out import eventually resolves, and suppress late rejections.
            void importPromise.then(
              ([lateObjectUrl]) => {
                if (lateObjectUrl) {
                  URL.revokeObjectURL(lateObjectUrl);
                }
              },
              () => undefined,
            );
            throw new Error(`WebAssembly backend initializing failed due to timeout: ${timeout}ms`);
          }
          [objectUrl, ortWasmFactory, embeddedWasmUrl] = raceResult!;
        } else {
          [objectUrl, ortWasmFactory, embeddedWasmUrl] = await importPromise;
        }
      } finally {
        if (importTimeoutHandle !== undefined) {
          clearTimeout(importTimeoutHandle);
        }
      }

      let objectUrlRevoked = false;
      const revokeObjectUrl = () => {
        if (objectUrl && !objectUrlRevoked) {
          objectUrlRevoked = true;
          URL.revokeObjectURL(objectUrl);
        }
      };

      let timeoutHandle: ReturnType<typeof setTimeout> | undefined;
      let restoreWorker: (() => void) | undefined;
      let restoreWebAssembly: (() => void) | undefined;

      try {
        const remainingTimeout = getRemainingTimeout();
        let isTimeout = false;

        const tasks: Array<Promise<OrtWasmModule | undefined>> = [];

        // promise for timeout (shares a single deadline across any fallback attempts)
        if (remainingTimeout !== undefined) {
          tasks.push(
            new Promise((resolve) => {
              timeoutHandle = setTimeout(() => {
                isTimeout = true;
                didTimeout = true;
                resolve(undefined);
              }, remainingTimeout);
            }),
          );
        }

        // Track any pthread Workers spawned by this attempt so we can terminate them cleanly if instantiation fails
        // before retrying with Asyncify (Emscripten allocates the pthread pool before fetching/instantiating the .wasm).
        // For bundled ESM builds, also fall back to a same-origin Blob shim if a bundler serves worker chunks from a
        // cross-origin `publicPath` / `assetPrefix` CDN and `new Worker(...)` throws `SecurityError`.
        const spawnedWorkers: Worker[] = [];
        const originalWorker = typeof Worker !== 'undefined' ? Worker : undefined;
        if (numThreads > 1 && originalWorker && typeof globalThis !== 'undefined') {
          const trackingWorker = new Proxy(originalWorker, {
            construct: (target, argArray, newTarget) => {
              const w =
                BUILD_DEFS.IS_ESM && BUILD_DEFS.ENABLE_BUNDLE_WASM_JS && !BUILD_DEFS.IS_WORKER_BUNDLE
                  ? constructWorkerWithCrossOriginFallback(target, argArray, newTarget)
                  : (Reflect.construct(target, argArray, newTarget) as Worker);
              spawnedWorkers.push(w);
              return w;
            },
          });
          const globalObj = globalThis as unknown as Record<string, unknown>;
          try {
            globalObj.Worker = trackingWorker;
            restoreWorker = () => {
              try {
                if (globalObj.Worker === trackingWorker) {
                  globalObj.Worker = originalWorker;
                }
              } catch {
                // ignore if globals are frozen/locked down
              }
            };
          } catch {
            // Degrade gracefully in hardened environments (e.g., SES/LavaMoat or frozen globals) where
            // globalThis.Worker is non-writable.
          }
        }

        const terminateSpawnedWorkers = () => {
          for (const w of spawnedWorkers) {
            try {
              w.terminate();
            } catch {
              // ignore worker termination errors
            }
          }
          spawnedWorkers.length = 0;
        };

        // When JSPI is selected with custom mjs/wasm/wasmBinary overrides, wrap `WebAssembly.instantiate` /
        // `WebAssembly.instantiateStreaming` during this initialization to detect whether the loaded ORT module
        // includes the JSPI Blob-streaming import (`__asyncjs__OrtLoadWebAssemblyExternalDataAsync`, which Emscripten
        // wraps in a non-callable `WebAssembly.Suspending` object and may place under a minified import namespace)
        // when the explicit `module.hasJspiBlobExternalData` flag is absent on older/custom loaders.
        //
        // Scope each observed `imports` object to the ORT module being initialized by matching its `WebAssembly.Memory`
        // buffer (`module.HEAPU8.buffer`) — using `WebAssembly.Memory` objects directly so even non-shared memory
        // growth (which replaces `.buffer`) still matches the final `module.HEAPU8.buffer` — so concurrent unrelated
        // Wasm instantiations cannot pollute the check.
        const needPositiveBlobCapabilityCheck =
          activeUseJspi && (!!mjsPathOverride || !!wasmPathOverride || !!wasmBinaryOverride);
        const observedBlobStreamingMemories = new Set<WebAssembly.Memory>();
        const hasBlobStreamingImport = (imports?: WebAssembly.Imports): boolean => {
          if (!imports || typeof imports !== 'object') {
            return false;
          }
          const suspendingProp = 'Suspending';
          const suspendingCtor = (WebAssembly as unknown as Record<string, unknown>)[suspendingProp] as
            | (new (...a: unknown[]) => unknown)
            | undefined;
          const isSuspendingOrFunc = (val: unknown): boolean =>
            typeof val === 'function' || (typeof suspendingCtor === 'function' && val instanceof suspendingCtor);
          // Search all import namespaces because optimized Emscripten builds may minify `env` (e.g. to `a`).
          for (const ns of Object.values(imports)) {
            if (!ns || typeof ns !== 'object') {
              continue;
            }
            const nsRecord = ns as Record<string, unknown>;
            if (isSuspendingOrFunc(nsRecord[blobLoaderImportName])) {
              return true;
            }
            // Fallback for heavily minified import names: JSPI builds wrap suspending imports in
            // `WebAssembly.Suspending`, whereas Asyncify and plain CPU builds do not.
            if (
              typeof suspendingCtor === 'function' &&
              Object.values(nsRecord).some((v) => v instanceof suspendingCtor)
            ) {
              return true;
            }
          }
          return false;
        };
        const getImportedMemories = (imports?: WebAssembly.Imports): WebAssembly.Memory[] => {
          const memories: WebAssembly.Memory[] = [];
          if (!imports || typeof imports !== 'object' || typeof WebAssembly === 'undefined') {
            return memories;
          }
          for (const ns of Object.values(imports)) {
            if (!ns || typeof ns !== 'object') {
              continue;
            }
            for (const val of Object.values(ns as Record<string, unknown>)) {
              if (val instanceof WebAssembly.Memory) {
                memories.push(val);
              }
            }
          }
          return memories;
        };
        hasNativeBlobStreamingImport = false;
        if (needPositiveBlobCapabilityCheck && typeof WebAssembly !== 'undefined') {
          const originalInstantiate = WebAssembly.instantiate;
          const originalInstantiateStreaming = WebAssembly.instantiateStreaming;
          const recordInstantiation = (result: unknown, imports?: WebAssembly.Imports) => {
            if (!hasBlobStreamingImport(imports)) {
              return result;
            }
            for (const mem of getImportedMemories(imports)) {
              observedBlobStreamingMemories.add(mem);
            }
            if (result && typeof (result as PromiseLike<unknown>).then === 'function') {
              return (result as Promise<unknown>).then((resolved) => {
                const inst =
                  resolved && typeof resolved === 'object' && 'instance' in resolved
                    ? (resolved as WebAssembly.WebAssemblyInstantiatedSource).instance
                    : resolved;
                if (inst instanceof WebAssembly.Instance) {
                  for (const exp of Object.values(inst.exports)) {
                    if (exp instanceof WebAssembly.Memory) {
                      observedBlobStreamingMemories.add(exp);
                    }
                  }
                }
                return resolved;
              });
            }
            return result;
          };
          const wrappedInstantiate = ((...args: unknown[]) =>
            recordInstantiation(
              (originalInstantiate as (...a: unknown[]) => unknown).apply(WebAssembly, args),
              args[1] as WebAssembly.Imports | undefined,
            )) as typeof WebAssembly.instantiate;
          const wrappedInstantiateStreaming =
            typeof originalInstantiateStreaming === 'function'
              ? (((...args: unknown[]) =>
                  recordInstantiation(
                    (originalInstantiateStreaming as (...a: unknown[]) => unknown).apply(WebAssembly, args),
                    args[1] as WebAssembly.Imports | undefined,
                  )) as typeof WebAssembly.instantiateStreaming)
              : undefined;
          let wrappedAny = false;
          try {
            WebAssembly.instantiate = wrappedInstantiate;
            wrappedAny = true;
          } catch {
            // Degrade gracefully if WebAssembly.instantiate is non-writable (e.g., frozen globals / SES).
          }
          if (wrappedInstantiateStreaming) {
            try {
              WebAssembly.instantiateStreaming = wrappedInstantiateStreaming;
              wrappedAny = true;
            } catch {
              // Degrade gracefully if WebAssembly.instantiateStreaming is non-writable.
            }
          }
          if (wrappedAny) {
            restoreWebAssembly = () => {
              try {
                if (WebAssembly.instantiate === wrappedInstantiate) {
                  WebAssembly.instantiate = originalInstantiate;
                }
              } catch {
                // ignore restoration error on locked-down globals
              }
              try {
                if (wrappedInstantiateStreaming && WebAssembly.instantiateStreaming === wrappedInstantiateStreaming) {
                  WebAssembly.instantiateStreaming = originalInstantiateStreaming;
                }
              } catch {
                // ignore restoration error on locked-down globals
              }
            };
          }
        }

        // promise for module initialization
        tasks.push(
          new Promise<OrtWasmModule>((resolve, reject) => {
            const config: Partial<OrtWasmModule> = {
              /**
               * The number of threads. WebAssembly will create (Module.numThreads - 1) workers. If it is 1, no worker
               * will be created.
               */
              numThreads,
            };

            if (wasmBinaryOverride) {
              // Set a custom buffer which contains the WebAssembly binary. This will skip the wasm file fetching.
              config.wasmBinary = wasmBinaryOverride as ArrayBuffer;

              // Offer an implementation of locateFile() that returns the file name directly. This helps to avoid an
              // error thrown later from the following code when `import.meta.url` is a blob URL:
              // ```
              //   return new URL("ort-wasm-simd-threaded.jsep.wasm", import.meta.url).href;
              // ```
              config.locateFile = (fileName) => fileName;
            } else if (effectiveWasmPath || embeddedWasmUrl || wasmPrefixOverride) {
              // A callback function to locate the WebAssembly file. The function should return the full path of the
              // file.
              //
              // Since Emscripten 3.1.58, this function is only called for the .wasm file.
              config.locateFile = (fileName) => effectiveWasmPath ?? embeddedWasmUrl ?? wasmPrefixOverride + fileName;
            } else if (mjsPathOverride && mjsPathOverride.indexOf('blob:') !== 0) {
              // if mjs path is specified, use it as the base path for the .wasm file.
              config.locateFile = (fileName) => new URL(fileName, mjsPathOverride).href;
            } else if (objectUrl) {
              const inferredWasmPathPrefix = inferWasmPathPrefixFromScriptSrc();
              if (inferredWasmPathPrefix) {
                // if the wasm module is preloaded, use the inferred wasm path as the base path for the .wasm file.
                config.locateFile = (fileName) => inferredWasmPathPrefix + fileName;
              }
            }

            let factoryPromise: Promise<OrtWasmModule>;
            try {
              factoryPromise = ortWasmFactory(config);
            } finally {
              // Emscripten allocates the initial pthread pool synchronously inside ortWasmFactory(), so we can restore
              // globalThis.Worker immediately after invoking the factory.
              restoreWorker?.();
            }

            factoryPromise.then(
              (module) => {
                if (needPositiveBlobCapabilityCheck) {
                  const moduleBuffer = module.HEAPU8?.buffer;
                  hasNativeBlobStreamingImport =
                    !!moduleBuffer &&
                    Array.from(observedBlobStreamingMemories).some((mem) => mem.buffer === moduleBuffer);
                }
                revokeObjectUrl();
                resolve(module);
              },
              (what) => {
                revokeObjectUrl();
                terminateSpawnedWorkers();
                reject(what);
              },
            );
          }),
        );

        const module = await Promise.race(tasks);
        if (isTimeout) {
          terminateSpawnedWorkers();
          throw new Error(`WebAssembly backend initializing failed due to timeout: ${timeout}ms`);
        }
        return module!;
      } finally {
        revokeObjectUrl();
        restoreWorker?.();
        restoreWebAssembly?.();
        if (timeoutHandle !== undefined) {
          clearTimeout(timeoutHandle);
        }
      }
    };

    let activeUseJspi = useJspi;
    let module: OrtWasmModule;

    // When JSPI was auto-selected (no explicit env.wasm.jspi, no .jspi filename hint, and no explicit .mjs/wasmBinary
    // override), fall back to Asyncify if loading/instantiating with the JSPI loader fails (e.g., an existing
    // self-hosted deployment that only hosts .asyncify.* files, or a renamed .asyncify.wasm passed via wasmPaths.wasm).
    const canRetryWithAsyncify =
      BUILD_DEFS.ENABLE_JSPI &&
      BUILD_DEFS.ENABLE_JSPI_FALLBACK &&
      activeUseJspi &&
      flags.jspi === undefined &&
      inferJspiFromOverrides(flags) === undefined &&
      !mjsPathOverride &&
      !wasmBinaryOverride;

    try {
      module = await loadAndInstantiate(activeUseJspi);
    } catch (e) {
      if (
        !canRetryWithAsyncify ||
        didTimeout ||
        (deadlineMs !== undefined && Date.now() >= deadlineMs) ||
        !isRetryableJspiError(e)
      ) {
        throw e;
      }
      // eslint-disable-next-line no-console
      console.warn(
        'Failed to load WebAssembly JSPI artifact. Falling back to Asyncify. ' +
          'Host `ort-wasm-simd-threaded.jspi.{mjs,wasm}` or set `env.wasm.jspi = false` to avoid this fallback.',
      );
      activeUseJspi = false;
      module = await loadAndInstantiate(false);
    }

    initializing = false;
    initialized = true;
    wasm = module;
    // Only enable on-demand Blob external-data streaming when the loaded module genuinely provides the JSPI async
    // external-data loader:
    // - Prefer the explicit minification-stable `module.hasJspiBlobExternalData` flag injected by `pre-jspi.js`.
    // - Otherwise (e.g. older/custom prebuilt loaders without `pre-jspi.js`), for package-managed JSPI artifacts
    //   `activeUseJspi` guarantees the JSPI artifact was loaded; for custom overrides, require the positive
    //   `WebAssembly.Suspending` / `__asyncjs__OrtLoadWebAssemblyExternalDataAsync` import observed at instantiation.
    const usedCustomArtifactOverride = !!mjsPathOverride || !!wasmPathOverride || !!wasmBinaryOverride;
    jspiEnabled =
      module.hasJspiBlobExternalData === true ||
      (activeUseJspi &&
        typeof module.asyncInit !== 'function' &&
        (!usedCustomArtifactOverride || hasNativeBlobStreamingImport));
  } catch (e) {
    initializing = false;
    aborted = true;
    throw e;
  }
};

export const getInstance = (): OrtWasmModule => {
  if (initialized && wasm) {
    return wasm;
  }

  throw new Error('WebAssembly is not initialized yet.');
};

export const dispose = (): void => {
  if (initialized && !initializing && !aborted) {
    // TODO: currently "PThread.terminateAllThreads()" is not exposed in the wasm module.
    //       And this function is not yet called by any code.
    //       If it is needed in the future, we should expose it in the wasm module and uncomment the following line.

    // wasm?.PThread?.terminateAllThreads();
    wasm = undefined;
    jspiEnabled = false;

    initializing = false;
    initialized = false;
    aborted = true;
  }
};
