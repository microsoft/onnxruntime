// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import type { OrtWasmModule } from './wasm-types';
import { isNode } from './wasm-utils-env';

/**
 * The origin of the current location.
 *
 * In Node.js, this is undefined.
 */
const origin = isNode || typeof location === 'undefined' ? undefined : location.origin;

/**
 * Some bundlers (eg. Webpack) will rewrite `import.meta.url` to a file URL at compile time.
 *
 * This function checks if `import.meta.url` starts with `file:`, but using the `>` and `<` operators instead of
 * `startsWith` function so that code minimizers can remove the dead code correctly.
 *
 * For example, if we use terser to minify the following code:
 * ```js
 * if ("file://hard-coded-filename".startsWith("file:")) {
 *   console.log(1)
 * } else {
 *   console.log(2)
 * }
 *
 * if ("file://hard-coded-filename" > "file:" && "file://hard-coded-filename" < "file;") {
 *   console.log(3)
 * } else {
 *   console.log(4)
 * }
 * ```
 *
 * The minified code will be:
 * ```js
 * "file://hard-coded-filename".startsWith("file:")?console.log(1):console.log(2),console.log(3);
 * ```
 *
 * (use Terser 5.39.0 with default options, https://try.terser.org/)
 *
 * @returns true if the import.meta.url is hardcoded as a file URI.
 */
const isEsmImportMetaUrlHardcodedAsFileUri =
  !BUILD_DEFS.IS_WORKER_BUNDLE &&
  BUILD_DEFS.IS_ESM &&
  BUILD_DEFS.ESM_IMPORT_META_URL! > 'file:' &&
  BUILD_DEFS.ESM_IMPORT_META_URL! < 'file;';

const getScriptSrc = (): string | undefined => {
  // if Nodejs, return undefined
  if (isNode) {
    return undefined;
  }
  // In a dedicated worker bundle (`ort-wasm-worker-*.min.mjs`), `self.location.href` is always the exact runtime URL
  // of the worker script across all bundlers (Vite IIFE/ESM, Webpack classic/module, Parcel, Rollup) and Blob workers.
  if (BUILD_DEFS.IS_WORKER_BUNDLE) {
    return typeof self !== 'undefined' ? self.location?.href : undefined;
  }
  // if It's ESM, use import.meta.url
  if (BUILD_DEFS.IS_ESM) {
    // For ESM, if the import.meta.url is a file URL, this usually means the bundler rewrites `import.meta.url` to
    // the file path at compile time. In this case, this file path cannot be used to determine the runtime URL.
    if (isEsmImportMetaUrlHardcodedAsFileUri) {
      // Bundled ESM builds spawn workers via static `new Worker(new URL('./ort-wasm-worker-*.min.mjs', import.meta.url))`
      // and rebase `.wasm` URLs separately, so they do not need to emit a static asset copy of the main bundle just
      // to compute `scriptSrc`. Using `location.href` avoids duplicating the main bundle as a static asset in Webpack.
      if (BUILD_DEFS.ENABLE_BUNDLE_WASM_JS) {
        return typeof location !== 'undefined' ? location.href : undefined;
      }

      // For non-bundled ESM builds, use `const URL2 = URL; new URL2(BUNDLE_FILENAME, import.meta.url)` so Webpack
      // resolves the runtime URL while Vite skips static asset loading.
      const URL2 = URL;
      return new URL(new URL2(BUILD_DEFS.BUNDLE_FILENAME, BUILD_DEFS.ESM_IMPORT_META_URL).href, origin).href;
    }

    return BUILD_DEFS.ESM_IMPORT_META_URL;
  }

  return typeof document !== 'undefined'
    ? (document.currentScript as HTMLScriptElement)?.src
    : // use `self.location.href` if available
      typeof self !== 'undefined'
      ? self.location?.href
      : undefined;
};

/**
 * The classic script source URL. This is not always available in non ESModule environments.
 *
 * In Node.js, this is undefined.
 */
export const scriptSrc = getScriptSrc();

/**
 * Infer the wasm path prefix from the script source URL.
 *
 * @returns The inferred wasm path prefix, or undefined if the script source URL is not available or is a blob URL.
 */
export const inferWasmPathPrefixFromScriptSrc = (): string | undefined => {
  if (scriptSrc && !scriptSrc.startsWith('blob:')) {
    return scriptSrc.substring(0, scriptSrc.lastIndexOf('/') + 1);
  }
  return undefined;
};

/**
 * Check if the given filename with prefix is from the same origin.
 */
const isSameOrigin = (filename: string, prefixOverride?: string) => {
  try {
    const baseUrl = prefixOverride ?? scriptSrc;
    const url = baseUrl ? new URL(filename, baseUrl) : new URL(filename);
    return url.origin === origin;
  } catch {
    return false;
  }
};

/**
 * Normalize the inputs to an absolute URL with the given prefix override. If failed, return undefined.
 */
const normalizeUrl = (filename: string, prefixOverride?: string) => {
  const baseUrl = prefixOverride ?? scriptSrc;
  try {
    const url = baseUrl ? new URL(filename, baseUrl) : new URL(filename);
    return url.href;
  } catch {
    return undefined;
  }
};

/**
 * Create a fallback URL if an absolute URL cannot be created by the normalizeUrl function.
 */
const fallbackUrl = (filename: string, prefixOverride?: string) => `${prefixOverride ?? './'}${filename}`;

/**
 * This helper function is used to preload a module from a URL.
 *
 * If the origin of the worker URL is different from the current origin, the worker cannot be loaded directly.
 * See discussions in https://github.com/webpack-contrib/worker-loader/issues/154
 *
 * In this case, we will fetch the worker URL and create a new Blob URL with the same origin as a workaround.
 *
 * @param absoluteUrl - The absolute URL to preload.
 *
 * @returns - A promise that resolves to a new Blob URL
 */
const preload = async (absoluteUrl: string): Promise<string> => {
  const response = await fetch(absoluteUrl, { credentials: 'same-origin' });
  if (!response.ok) {
    throw new Error(`Failed to fetch WebAssembly module "${absoluteUrl}": HTTP ${response.status}`);
  }
  const blob = await response.blob();
  return URL.createObjectURL(blob);
};

/**
 * This helper function is used to dynamically import a module from a URL.
 *
 * The build script has special handling for this function to ensure that the URL is not bundled into the final output.
 *
 * @param url - The URL to import.
 *
 * @returns - A promise that resolves to the default export of the module.
 */
const dynamicImportDefault = async <T>(url: string): Promise<T> =>
  (await import(/* webpackIgnore: true */ /* @vite-ignore */ url)).default;

/**
 * The proxy worker factory imported from the proxy worker module.
 *
 * This is only available when the WebAssembly proxy is not disabled.
 */
const createProxyWorker: ((urlOverride?: string) => Worker) | undefined =
  // eslint-disable-next-line @typescript-eslint/no-require-imports, @typescript-eslint/no-var-requires
  BUILD_DEFS.DISABLE_WASM_PROXY || BUILD_DEFS.IS_WORKER_BUNDLE ? undefined : require('./proxy-worker/main').default;

const crossOriginWorkerShimUrls = new Map<string, string>();

/**
 * Construct a Worker, falling back to a memoized same-origin Blob shim if the browser throws `SecurityError` for a
 * cross-origin worker chunk URL (e.g., Webpack 5 / Next.js with a cross-origin `output.publicPath` / `assetPrefix`
 * CDN). Memoizing the tiny shim URL avoids premature revocation while workers (or nested pthreads) load it.
 */
export const constructWorkerWithCrossOriginFallback = (
  target: typeof Worker,
  argArray: unknown[],
  newTarget: NewableFunction,
): Worker => {
  try {
    return Reflect.construct(target, argArray, newTarget) as Worker;
  } catch (e) {
    if (
      typeof Blob !== 'undefined' &&
      typeof URL !== 'undefined' &&
      typeof URL.createObjectURL === 'function' &&
      e &&
      typeof e === 'object' &&
      (e as { name?: unknown }).name === 'SecurityError'
    ) {
      const rawUrl = argArray[0];
      const rawStr = rawUrl instanceof URL ? rawUrl.href : typeof rawUrl === 'string' ? rawUrl : undefined;
      let resolvedUrl: string | undefined;
      if (rawStr) {
        try {
          resolvedUrl = typeof location !== 'undefined' ? new URL(rawStr, location.href).href : rawStr;
        } catch {
          resolvedUrl = undefined;
        }
      }
      if (resolvedUrl && /^https?:\/\//i.test(resolvedUrl)) {
        const opts = argArray[1] as WorkerOptions | undefined;
        const workerType = opts?.type === 'module' ? 'module' : 'classic';
        const cacheKey = `${workerType}:${resolvedUrl}`;
        let blobUrl = crossOriginWorkerShimUrls.get(cacheKey);
        if (!blobUrl) {
          const shimCode =
            workerType === 'module'
              ? `import ${JSON.stringify(resolvedUrl)};`
              : `importScripts(${JSON.stringify(resolvedUrl)});`;
          blobUrl = URL.createObjectURL(new Blob([shimCode], { type: 'text/javascript' }));
          crossOriginWorkerShimUrls.set(cacheKey, blobUrl);
        }
        const nextArgs = [...argArray];
        nextArgs[0] = blobUrl;
        return Reflect.construct(target, nextArgs, newTarget) as Worker;
      }
    }
    throw e;
  }
};

const createBundledProxyWorkerWithCrossOriginFallback = (failedPreload?: {
  readonly url: string;
  readonly error: unknown;
}): Worker => {
  if (typeof Worker !== 'undefined' && typeof globalThis !== 'undefined') {
    const originalWorker = Worker;
    const globalObj = globalThis as unknown as Record<string, unknown>;
    const fallbackWorker = new Proxy(originalWorker, {
      construct: (target, argArray, newTarget) => {
        if (failedPreload) {
          const rawUrl = argArray[0];
          const rawStr = rawUrl instanceof URL ? rawUrl.href : typeof rawUrl === 'string' ? rawUrl : undefined;
          let resolvedUrl: string | undefined;
          if (rawStr) {
            try {
              resolvedUrl =
                typeof location !== 'undefined' ? new URL(rawStr, location.href).href : new URL(rawStr).href;
            } catch {
              resolvedUrl = rawStr;
            }
          }
          if (resolvedUrl === failedPreload.url) {
            throw failedPreload.error;
          }
        }
        return constructWorkerWithCrossOriginFallback(target, argArray, newTarget);
      },
    });
    let installed = false;
    try {
      globalObj.Worker = fallbackWorker;
      installed = globalObj.Worker === fallbackWorker;
    } catch {
      // Degrade gracefully when globalThis.Worker is non-writable (e.g., hardened globals / SES).
    }
    if (!installed && failedPreload) {
      throw failedPreload.error;
    }
    try {
      return createProxyWorker!();
    } catch (e) {
      if (failedPreload && e instanceof TypeError) {
        throw failedPreload.error;
      }
      throw e;
    } finally {
      if (installed) {
        try {
          if (globalObj.Worker === fallbackWorker) {
            globalObj.Worker = originalWorker;
          }
        } catch {
          // ignore restoration error on locked-down globals
        }
      }
    }
  }
  if (failedPreload) {
    throw failedPreload.error;
  }
  return createProxyWorker!();
};

/**
 * Import the proxy worker.
 *
 * This function will perform the following steps:
 * 1. If a preload is needed, it will preload the module and return the object URL.
 * 2. Use the proxy worker factory to create the proxy worker.
 *
 * @returns - A promise that resolves to a tuple of 2 elements:
 *            - The object URL of the preloaded module, or undefined if no preload is needed.
 *            - The proxy worker.
 */
export const importProxyWorker = async (): Promise<[undefined | string, Worker]> => {
  if (!scriptSrc) {
    throw new Error('Failed to load proxy worker: cannot determine the script source URL.');
  }

  // If the script source is from the same origin, create the proxy worker directly (using the dedicated worker entry
  // URL for bundled ESM builds, or `scriptSrc` for classic/non-bundled builds). For bundled ESM builds whose bundler
  // emits worker chunks on a cross-origin `publicPath` / `assetPrefix` CDN, transparently fall back to a same-origin
  // Blob shim on `SecurityError`.
  if (isSameOrigin(scriptSrc)) {
    if (BUILD_DEFS.IS_ESM && BUILD_DEFS.ENABLE_BUNDLE_WASM_JS) {
      return [undefined, createBundledProxyWorkerWithCrossOriginFallback()];
    }
    return [undefined, createProxyWorker!()];
  }

  // Otherwise (e.g., cross-origin CDN), fetch the worker script and preload it as a same-origin Blob URL.
  // For bundled ESM apps served from a cross-origin CDN where the bundler content-hashed the worker chunk filename,
  // fall back to `createBundledProxyWorkerWithCrossOriginFallback()` only if the bundler-resolved worker URL differs
  // from `workerScriptSrc`; otherwise rethrow the original preload 404/CORS error.
  if (BUILD_DEFS.IS_ESM && BUILD_DEFS.ENABLE_BUNDLE_WASM_JS) {
    const workerScriptSrc = normalizeUrl(BUILD_DEFS.WORKER_FILENAME!) ?? scriptSrc;
    try {
      const url = await preload(workerScriptSrc);
      return [url, createProxyWorker!(url)];
    } catch (preloadError) {
      return [
        undefined,
        createBundledProxyWorkerWithCrossOriginFallback({ url: workerScriptSrc, error: preloadError }),
      ];
    }
  }

  const url = await preload(scriptSrc);
  return [url, createProxyWorker!(url)];
};

/**
 * The embedded WebAssembly module (or factory pair when JSPI fallback is enabled).
 *
 * This is only available in ESM and when embedding is not disabled.
 */
const embeddedWasmModule: EmscriptenModuleFactory<OrtWasmModule> | undefined =
  BUILD_DEFS.IS_ESM && BUILD_DEFS.ENABLE_BUNDLE_WASM_JS && !(BUILD_DEFS.ENABLE_JSPI && BUILD_DEFS.ENABLE_JSPI_FALLBACK)
    ? // eslint-disable-next-line @typescript-eslint/no-require-imports, @typescript-eslint/no-var-requires
      require(
        !BUILD_DEFS.DISABLE_JSEP
          ? '../../dist/ort-wasm-simd-threaded.jsep.mjs'
          : BUILD_DEFS.ENABLE_JSPI
            ? '../../dist/ort-wasm-simd-threaded.jspi.mjs'
            : !BUILD_DEFS.DISABLE_WEBGPU
              ? BUILD_DEFS.ENABLE_ASYNCIFY_FULL
                ? '../../dist/ort-wasm-simd-threaded-full.asyncify.mjs'
                : '../../dist/ort-wasm-simd-threaded.asyncify.mjs'
              : '../../dist/ort-wasm-simd-threaded.mjs',
      ).default
    : undefined;

const embeddedJspiWasmModule: EmscriptenModuleFactory<OrtWasmModule> | undefined =
  BUILD_DEFS.IS_ESM && BUILD_DEFS.ENABLE_BUNDLE_WASM_JS && BUILD_DEFS.ENABLE_JSPI && BUILD_DEFS.ENABLE_JSPI_FALLBACK
    ? // eslint-disable-next-line @typescript-eslint/no-require-imports, @typescript-eslint/no-var-requires, import/no-internal-modules
      require('../../dist/ort-wasm-simd-threaded.jspi.mjs').default
    : undefined;

const embeddedAsyncifyWasmModule: EmscriptenModuleFactory<OrtWasmModule> | undefined =
  BUILD_DEFS.IS_ESM && BUILD_DEFS.ENABLE_BUNDLE_WASM_JS && BUILD_DEFS.ENABLE_JSPI && BUILD_DEFS.ENABLE_JSPI_FALLBACK
    ? // eslint-disable-next-line @typescript-eslint/no-require-imports, @typescript-eslint/no-var-requires, import/no-internal-modules
      require('../../dist/ort-wasm-simd-threaded.asyncify.mjs').default
    : undefined;

/**
 * Resolve the bundled `.wasm` asset URL(s) from the main bundle's `import.meta.url` so each `.wasm` binary is
 * statically referenced once per bundle (avoiding duplicate asset inlining in bundlers such as Vite library mode)
 * and normalized to an absolute URL (for bundlers like Turbopack whose `relativeURL` returns root-relative paths).
 */
export const getBundledWasmUrls = (): { readonly jspi?: string; readonly fallback: string } | undefined => {
  if (BUILD_DEFS.IS_ESM && BUILD_DEFS.ENABLE_BUNDLE_WASM_JS && !BUILD_DEFS.IS_WORKER_BUNDLE) {
    const resolve = (url: string): string => (typeof location !== 'undefined' ? new URL(url, location.href).href : url);
    try {
      if (!BUILD_DEFS.DISABLE_JSEP) {
        return { fallback: resolve(new URL('ort-wasm-simd-threaded.jsep.wasm', BUILD_DEFS.ESM_IMPORT_META_URL).href) };
      }
      if (BUILD_DEFS.ENABLE_JSPI && BUILD_DEFS.ENABLE_JSPI_FALLBACK) {
        return {
          jspi: resolve(new URL('ort-wasm-simd-threaded.jspi.wasm', BUILD_DEFS.ESM_IMPORT_META_URL).href),
          fallback: resolve(new URL('ort-wasm-simd-threaded.asyncify.wasm', BUILD_DEFS.ESM_IMPORT_META_URL).href),
        };
      }
      if (BUILD_DEFS.ENABLE_JSPI) {
        const jspiUrl = resolve(new URL('ort-wasm-simd-threaded.jspi.wasm', BUILD_DEFS.ESM_IMPORT_META_URL).href);
        return { jspi: jspiUrl, fallback: jspiUrl };
      }
      if (!BUILD_DEFS.DISABLE_WEBGPU) {
        return {
          fallback: resolve(
            BUILD_DEFS.ENABLE_ASYNCIFY_FULL
              ? new URL('ort-wasm-simd-threaded-full.asyncify.wasm', BUILD_DEFS.ESM_IMPORT_META_URL).href
              : new URL('ort-wasm-simd-threaded.asyncify.wasm', BUILD_DEFS.ESM_IMPORT_META_URL).href,
          ),
        };
      }
      return { fallback: resolve(new URL('ort-wasm-simd-threaded.wasm', BUILD_DEFS.ESM_IMPORT_META_URL).href) };
    } catch {
      // `import.meta.url` may be a non-hierarchical URL (e.g. `blob:` or `data:`) or undefined at runtime when
      // unbundled. Return `undefined` so callers gracefully fall back to explicit `wasmPaths`/`wasmBinary` or
      // Emscripten's default resolution instead of throwing synchronously during URL construction.
      return undefined;
    }
  }
  return undefined;
};

/**
 * Import the WebAssembly module.
 *
 * This function will perform the following steps:
 * 1. If the embedded module exists and no custom URL is specified, use the embedded module.
 * 2. If a preload is needed, it will preload the module and return the object URL.
 * 3. Otherwise, it will perform a dynamic import of the module.
 *
 * @returns - A promise that resolves to a tuple of 3 elements:
 *            - The object URL of the preloaded module, or undefined if no preload is needed.
 *            - The default export of the module, which is a factory function to create the WebAssembly module.
 *            - The bundled `.wasm` asset URL when using the embedded module without user overrides, or undefined.
 */
export const importWasmModule = async (
  urlOverride: string | undefined,
  prefixOverride: string | undefined,
  isMultiThreaded: boolean,
  isWasmOverridden: boolean,
  useJspi = false,
): Promise<[undefined | string, EmscriptenModuleFactory<OrtWasmModule>, undefined | string]> => {
  //
  // Check if we should use the embedded module.
  //

  const selectedEmbeddedModule =
    BUILD_DEFS.ENABLE_JSPI && BUILD_DEFS.ENABLE_JSPI_FALLBACK
      ? useJspi
        ? embeddedJspiWasmModule
        : embeddedAsyncifyWasmModule
      : embeddedWasmModule;

  // To use the embedded module, it should be available, and no URL override or prefix override should be specified.
  let useEmbeddedModule = selectedEmbeddedModule && !(urlOverride || prefixOverride);
  if (useEmbeddedModule) {
    if (!scriptSrc) {
      // no URL info available.
      //
      // Note: when the embedded module is available, it means the current script is ESM. Usually, in ESM, the
      // `import.meta.url` is available. But in some cases (eg. Cloudflare Workers), the value of `import.meta.url`
      // can be `null` or `undefined`. In this case, we can only load the embedded module when:
      //
      // 1. The WebAssembly module binary is overridden:
      //    ```js
      //    env.wasm.wasmPaths = undefined;  // or not specified
      //    env.wasm.wasmBinary = /* a Uint8Array containing the WebAssembly binary */;
      //    ```
      //
      // 2. The ".wasm" only is overridden.
      //    ```js
      //    env.wasm.wasmPaths = { wasm: /* URL of the .wasm file */ };
      //    ```
      //
      if (isWasmOverridden && !isMultiThreaded) {
        useEmbeddedModule = true;
      } else {
        throw new Error('cannot determine the script source URL.');
      }
    } else {
      // Dedicated worker bundles (`IS_WORKER_BUNDLE`) always run same-origin with their own `self.location.href`
      // (including `blob:` workers on Safari/WebKit where `new URL('blob:...').origin` can be `'null'`), so always
      // prefer the embedded loader unless the user explicitly specified `urlOverride` or `prefixOverride`.
      useEmbeddedModule =
        BUILD_DEFS.IS_WORKER_BUNDLE || isSameOrigin(scriptSrc) || (isWasmOverridden && !isMultiThreaded);
    }
  }
  if (useEmbeddedModule) {
    let embeddedWasmUrl: string | undefined;
    if (!isWasmOverridden) {
      const bundledUrls = getBundledWasmUrls();
      embeddedWasmUrl = bundledUrls
        ? useJspi
          ? (bundledUrls.jspi ?? bundledUrls.fallback)
          : bundledUrls.fallback
        : undefined;
    }
    return [undefined, selectedEmbeddedModule!, embeddedWasmUrl];
  } else {
    const wasmModuleFilename = !BUILD_DEFS.DISABLE_JSEP
      ? 'ort-wasm-simd-threaded.jsep.mjs'
      : BUILD_DEFS.ENABLE_JSPI && (!BUILD_DEFS.ENABLE_JSPI_FALLBACK || useJspi)
        ? 'ort-wasm-simd-threaded.jspi.mjs'
        : !BUILD_DEFS.DISABLE_WEBGPU
          ? BUILD_DEFS.ENABLE_ASYNCIFY_FULL
            ? 'ort-wasm-simd-threaded-full.asyncify.mjs'
            : 'ort-wasm-simd-threaded.asyncify.mjs'
          : 'ort-wasm-simd-threaded.mjs';
    const wasmModuleUrl = urlOverride ?? normalizeUrl(wasmModuleFilename, prefixOverride);
    // need to preload if all of the following conditions are met:
    // 1. not in Node.js.
    //    - Node.js does not have the same origin policy for creating workers.
    // 2. multi-threaded is enabled.
    //    - If multi-threaded is disabled, no worker will be created. So we don't need to preload the module.
    // 3. the absolute URL is available.
    //    - If the absolute URL is failed to be created, the origin cannot be determined. In this case, we will not
    //    preload the module.
    // 4. the worker URL is not from the same origin.
    //    - If the worker URL is from the same origin, we can create the worker directly.
    const needPreload = !isNode && isMultiThreaded && wasmModuleUrl && !isSameOrigin(wasmModuleUrl, prefixOverride);
    const url = needPreload
      ? await preload(wasmModuleUrl)
      : (wasmModuleUrl ?? fallbackUrl(wasmModuleFilename, prefixOverride));
    try {
      return [
        needPreload ? url : undefined,
        await dynamicImportDefault<EmscriptenModuleFactory<OrtWasmModule>>(url),
        undefined,
      ];
    } catch (e) {
      if (needPreload) {
        URL.revokeObjectURL(url);
      }
      throw e;
    }
  }
};
