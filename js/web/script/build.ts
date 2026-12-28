// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import * as esbuild from 'esbuild';
import minimist from 'minimist';
import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import { SourceMapConsumer, SourceMapGenerator } from 'source-map';

console.time('BUILD');

/**
 * @summary Build script for ort-web using esbuild.
 */

const args = minimist(process.argv.slice(2));

/**
 * --bundle-mode=prod (default)
 *   Build multiple ort-web bundles for production.
 *
 * --bundle-mode=dev
 *   Build a single ort-web bundle for development, and a test bundle.
 *
 * --bundle-mode=perf
 *   Build a single ort-web bundle for performance test, and a test bundle.
 *
 * --bundle-mode=node
 *   Build a single ort-web bundle for nodejs.
 */
const BUNDLE_MODE: 'prod' | 'dev' | 'perf' | 'node' =
  args['bundle-mode'] || process.env.npm_config_bundle_mode || 'prod';

/**
 * --debug
 *   Enable debug mode. In this mode, esbuild metafile feature will be enabled. Simple bundle analysis will be printed.
 *
 * --debug=verbose
 *   Enable debug mode. In this mode, esbuild metafile feature will be enabled. Detailed bundle analysis will be
 * printed.
 *
 * --debug=save
 *  Enable debug mode. In this mode, esbuild metafile feature will be enabled. Full bundle analysis will be saved to a
 * file as JSON.
 */
const DEBUG = args.debug || process.env.npm_config_debug; // boolean|'verbose'|'save'

/**
 * Parse a boolean flag from the command line or the npm config environment. minimist and npm config both pass an
 * explicit `--flag=false` as the string "false".
 */
function parseBooleanFlag(name: string): boolean {
  const value = args[name] ?? process.env[`npm_config_${name.replace(/-/g, '_')}`] ?? false;
  if (typeof value === 'string') {
    const normalized = value.toLowerCase();
    if (normalized !== 'true' && normalized !== 'false' && normalized !== '') {
      throw new Error(`Invalid value for --${name}: "${value}". Expected true or false.`);
    }
    return normalized !== 'false';
  }
  return !!value;
}

/**
 * --webgpu-ep
 * --no-webgpu-ep (default)
 *
 * Enable or disable the use of WebGPU EP. If enabled, the WebGPU EP will be used. If disabled, the WebGPU backend will
 * be used with JSEP.
 *
 * (temporary) This flag is used to test the WebGPU EP integration. It will be removed in the future.
 */
const USE_WEBGPU_EP = parseBooleanFlag('webgpu-ep');

/**
 * --jspi
 * --no-jspi (default)
 *
 * Enable or disable the use of JSPI. If enabled, JSPI will be used instead of ASYNCIFY.
 *
 * (temporary) This flag is used to test the JSPI integration. It will be removed in the future.
 */
const USE_JSPI = parseBooleanFlag('jspi');

/**
 * --asyncify-full
 * --no-asyncify-full (default)
 *
 * Load the full/unreduced native WebGPU Asyncify artifact (`ort-wasm-simd-threaded-full.asyncify.*`) instead of the
 * reduced one in bundles that follow the default build definitions. Requires `--webgpu-ep` and cannot be combined with
 * `--jspi`. The dedicated `ort.webgpu`, `ort.jspi`, `ort.wasm` and `ort.node` bundles are unaffected.
 *
 * (temporary) This flag is used to test the full native WebGPU build before it becomes the default.
 */
const USE_ASYNCIFY_FULL = parseBooleanFlag('asyncify-full');
if (USE_ASYNCIFY_FULL && (!USE_WEBGPU_EP || USE_JSPI)) {
  throw new Error('--asyncify-full requires --webgpu-ep and cannot be combined with --jspi.');
}

/**
 * Root folder of the source code: `<ORT_ROOT>/js/`
 */
const SOURCE_ROOT_FOLDER = path.join(__dirname, '../..');

/**
 * Default define values for the build.
 */
const DEFAULT_DEFINE = {
  'BUILD_DEFS.DISABLE_WEBGL': 'false',
  'BUILD_DEFS.DISABLE_JSEP': JSON.stringify(!!USE_WEBGPU_EP),
  'BUILD_DEFS.DISABLE_WASM': 'false',
  'BUILD_DEFS.DISABLE_WASM_PROXY': 'false',
  'BUILD_DEFS.ENABLE_JSPI': JSON.stringify(!!USE_JSPI),
  'BUILD_DEFS.ENABLE_JSPI_FALLBACK': 'false',
  'BUILD_DEFS.DEPRECATED_JSPI_BUNDLE': 'false',
  'BUILD_DEFS.ENABLE_ASYNCIFY_FULL': JSON.stringify(!!USE_ASYNCIFY_FULL),
  'BUILD_DEFS.ENABLE_BUNDLE_WASM_JS': 'false',
  'BUILD_DEFS.IS_WORKER_BUNDLE': 'false',
  'BUILD_DEFS.DISABLE_WEBGPU': JSON.stringify(!USE_WEBGPU_EP),
  'BUILD_DEFS.DISABLE_WEBNN': 'false',

  'BUILD_DEFS.IS_ESM': 'false',
  'BUILD_DEFS.ESM_IMPORT_META_URL': 'undefined',
  'BUILD_DEFS.WORKER_FILENAME': 'undefined',
  'BUILD_DEFS.WORKER_RELATIVE_URL': 'undefined',
  'BUILD_DEFS.PROXY_WORKER_NAME': 'undefined',
} as const;

const COPYRIGHT_HEADER = `/*!
 * ONNX Runtime Web v${require('../package.json').version}
 * Copyright (c) Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License.
 */`;

interface OrtBuildOptions {
  readonly isProduction?: boolean;
  readonly isNode?: boolean;
  readonly format: 'iife' | 'cjs' | 'esm';
  readonly outputName: string;
  readonly define?: Record<string, string>;
}

const terserAlreadyBuilt = new Map();

/**
 * Replace the single `new Worker(new URL(import.meta.url), <options>)` call in an Emscripten pthread loader.
 *
 * Parses balanced parentheses while skipping strings and JS comments so the full options expression (including Debug
 * `ASSERTIONS=1` multi-line options, comments, quoted `'type': 'module'`, and dynamic worker names) is preserved.
 */
function replaceEmscriptenWorkerCreation(
  contents: string,
  filepath: string,
  workerRelativeUrl: string,
  isWorkerBundle: boolean,
): string {
  const prefixPattern = /new Worker\(\s*new URL\(\s*import\.meta\.url\s*\)\s*,/g;
  const matches = [...contents.matchAll(prefixPattern)];
  if (matches.length !== 1) {
    throw new Error(
      `Unexpected number of matches for "new Worker(new URL(import.meta.url)," in "${filepath}": ${matches.length}.`,
    );
  }

  const startIndex = matches[0].index!;
  const openParenIndex = startIndex + 'new Worker'.length;
  const optionsStartIndex = startIndex + matches[0][0].length;

  let depth = 0;
  let quote: string | null = null;
  let escaped = false;
  let inLineComment = false;
  let inBlockComment = false;
  let closeParenIndex = -1;
  for (let i = openParenIndex; i < contents.length; i++) {
    const ch = contents[i];
    const next = contents[i + 1];
    if (inLineComment) {
      if (ch === '\n' || ch === '\r') {
        inLineComment = false;
      }
      continue;
    }
    if (inBlockComment) {
      if (ch === '*' && next === '/') {
        inBlockComment = false;
        i++;
      }
      continue;
    }
    if (quote) {
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '/' && next === '/') {
      inLineComment = true;
      i++;
    } else if (ch === '/' && next === '*') {
      inBlockComment = true;
      i++;
    } else if (ch === "'" || ch === '"' || ch === '`') {
      quote = ch;
    } else if (ch === '(') {
      depth++;
    } else if (ch === ')') {
      depth--;
      if (depth === 0) {
        closeParenIndex = i;
        break;
      }
    }
  }
  if (closeParenIndex === -1) {
    throw new Error(`Failed to locate closing parenthesis for "new Worker(" in "${filepath}".`);
  }

  if (!/^\.\/ort-wasm-worker-[a-z0-9-]+\.(?:min\.)?mjs$/.test(workerRelativeUrl)) {
    throw new Error(`Unexpected worker relative URL: "${workerRelativeUrl}".`);
  }
  const optionsExpr = contents.slice(optionsStartIndex, closeParenIndex);
  const staticWorkerExpr = `new Worker(new URL("${workerRelativeUrl}",import.meta.url),${optionsExpr})`;
  // Inside a dedicated worker bundle, spawn nested pthread workers directly from `self.location.href` instead of a
  // self-referencing `new URL('./ort-wasm-worker-*.min.mjs', import.meta.url)`. This keeps the bundler worker graph
  // strictly acyclic (avoiding circular chunk warnings in Webpack and infinite recursion in Turbopack), works
  // seamlessly when the proxy worker was preloaded as a cross-origin `blob:` URL, and preserves classic vs module
  // worker type by probing the HTML-spec zero-arg `importScripts()` no-op (which throws TypeError in module workers).
  //
  // Inside the main embedded bundle, keep the static `new Worker(new URL('./ort-wasm-worker-*.min.mjs', import.meta.url))`
  // branch intact for bundler transforms (Vite, Webpack 5, Parcel), while falling back to self-spawning when the bundle
  // itself is imported directly from a standalone `blob:` URL (where resolving a relative worker filename against a
  // `blob:` base throws `TypeError: Invalid URL`). Indirection via `u` and `Object.assign` prevents Webpack/Turbopack
  // from misidentifying the `blob:` fallback branch as a second circular worker entrypoint with a colliding chunk name.
  let replacement = `(()=>{const u=import.meta.url;return u.startsWith("blob:")?new Worker(u,Object.assign({},(${optionsExpr}))):${staticWorkerExpr}})()`;
  if (isWorkerBundle) {
    const typePropPattern = /(?:(['"])type\1|\btype)\s*:\s*(['"])module\2/;
    if (!typePropPattern.test(optionsExpr)) {
      throw new Error(`Expected \`type: "module"\` in worker options of "${filepath}": ${optionsExpr}`);
    }
    const runtimeWorkerOptions = optionsExpr.replace(
      typePropPattern,
      'type:(()=>{try{importScripts();return"classic"}catch{return"module"}})()',
    );
    replacement = `new Worker(self.location.href,${runtimeWorkerOptions})`;
  }

  return contents.slice(0, startIndex) + replacement + contents.slice(closeParenIndex + 1);
}

/**
 * Determine the companion dedicated worker bundle filename for an embedded ESM bundle based on its Wasm/EP build
 * definitions. Bundles sharing the same Wasm/EP configuration (such as `ort.bundle` and `ort.all.bundle`, which differ
 * only in the main-thread-only WebGL backend) share a single worker bundle.
 */
function getWorkerVariant(define: Record<string, string>): string {
  const disableJsep = define['BUILD_DEFS.DISABLE_JSEP'] === 'true';
  const disableWebgpu = define['BUILD_DEFS.DISABLE_WEBGPU'] === 'true';
  const enableJspi = define['BUILD_DEFS.ENABLE_JSPI'] === 'true';
  const enableJspiFallback = define['BUILD_DEFS.ENABLE_JSPI_FALLBACK'] === 'true';
  const enableAsyncifyFull = define['BUILD_DEFS.ENABLE_ASYNCIFY_FULL'] === 'true';
  const disableWebnn = define['BUILD_DEFS.DISABLE_WEBNN'] === 'true';

  if (!disableJsep) {
    return disableWebnn ? 'jsep-nowebnn' : 'jsep';
  }
  if (!disableWebgpu) {
    if (enableJspi) {
      return enableJspiFallback ? 'webgpu' : 'jspi';
    }
    return enableAsyncifyFull ? 'webgpu-asyncify-full' : 'webgpu-asyncify';
  }
  return 'wasm';
}

function getWorkerFilename(variant: string, isProduction: boolean): string {
  return `ort-wasm-worker-${variant}${isProduction ? '.min.mjs' : '.mjs'}`;
}

/**
 * This function is only used to minify the Emscripten generated JS code. The ESBuild minify option is not able to
 * tree-shake some unused code as expected. Specifically, there are 2 issues:
 * 1. the use of `await import("module")`
 * 2. the use of `await import("worker_threads")`, with top-level "await".
 *
 * The 2 code snippets mentioned above are guarded by feature checks to make sure they are only run in Node.js. However,
 * ESBuild fails to tree-shake them and will include them in the final bundle. It will generate code like this:
 *
 * ```js
 * // original code (example, not exact generated code)
 * var isNode = typeof process !== 'undefined' && process.versions?.node;
 * if (isNode) {
 *   const {createRequire} = await import('module');
 *   ...
 * }
 *
 * // minimized code (with setting "define: {'process': 'undefined'}")
 * var x=!0;if(x){const{createRequire:rt}=await import("module");...}
 * ```
 *
 * The remaining dynamic import call makes trouble for further building steps. To solve this issue, we use Terser to
 * minify the Emscripten generated JS code. Terser does more aggressive optimizations and is able to tree-shake the
 * unused code with special configurations.
 *
 * We assume the minimized code does not contain any dynamic import calls.
 */
async function minifyWasmModuleJsForBrowser(
  filepath: string,
  pthreadWorkerName: string,
  workerFilename: string,
  isWorkerBundle: boolean,
): Promise<string> {
  const cacheKey = `${filepath}::${pthreadWorkerName}::${workerFilename}::${isWorkerBundle ? 'worker' : 'main'}`;
  const code = terserAlreadyBuilt.get(cacheKey);
  if (code) {
    return code;
  }

  const doMinify = (async () => {
    const TIME_TAG = `BUILD:terserMinify:${cacheKey}`;
    console.time(TIME_TAG);

    let contents = await fs.readFile(filepath, { encoding: 'utf-8' });

    // Point Emscripten pthread workers at the dedicated worker bundle instead of `import.meta.url` so bundlers
    // (Vite, Webpack 5, Parcel) emit an isolated worker chunk without application DOM code or runtime polyfills.
    contents = replaceEmscriptenWorkerCreation(contents, filepath, `./${workerFilename}`, isWorkerBundle);

    // Avoid leaving duplicate static `new URL("ort-wasm-*.wasm", import.meta.url)` asset references inside the
    // embedded Emscripten loader: the main bundle resolves `.wasm` URLs once via `getBundledWasmUrls()` (and forwards
    // them via `locateFile` / `rebasedWasmUrls`), while pthread workers receive the compiled `WebAssembly.Module` via
    // `postMessage`. Removing duplicate static `.wasm` URLs prevents bundlers (especially Vite library mode) from
    // inlining multi-megabyte `.wasm` assets twice in the main bundle or at all inside the worker bundle.
    const wasmUrlPattern = /new URL\(\s*(['"])(ort-wasm-[^'"]+\.wasm)\1\s*,\s*import\.meta\.url\s*\)/g;
    const wasmUrlMatches = [...contents.matchAll(wasmUrlPattern)];
    if (wasmUrlMatches.length !== 1) {
      throw new Error(`Unexpected number of static .wasm URL matches in "${filepath}": ${wasmUrlMatches.length}.`);
    }
    contents = contents.replace(
      wasmUrlPattern,
      (_match, quote: string, wasmFilename: string) => `new URL(${quote}${wasmFilename}${quote},self.location.href)`,
    );

    // When a bundle embeds multiple Emscripten pthread loaders (e.g. JSPI + Asyncify fallback),
    // namespace each loader's pthread worker name so only the loader that spawned the worker
    // bootstraps inside that worker. Match both exact `"em-pthread"` and Debug (`ASSERTIONS=1`)
    // `"em-pthread-"` prefix literals (`'em-pthread-' + PThread.nextWorkerID`), preserving any trailing dash.
    if (pthreadWorkerName !== 'em-pthread') {
      const pthreadPattern = /(['"])em-pthread(-?)\1/g;
      const pthreadMatches = [...contents.matchAll(pthreadPattern)];
      if (pthreadMatches.length < 3) {
        throw new Error(
          `Expected at least 3 "em-pthread" occurrences in "${filepath}" while namespacing pthread worker, found ${pthreadMatches.length}.`,
        );
      }
      contents = contents.replace(
        pthreadPattern,
        (_match, quote: string, trailingDash: string) => `${quote}${pthreadWorkerName}${trailingDash}${quote}`,
      );
    }

    // Use terser to minify the code with special configurations:
    // - use `global_defs` to define `process` and `globalThis.process` as `undefined`, so terser can tree-shake the
    //   Node.js specific code.
    const terser = await import('terser');
    const result = await terser.minify(contents, {
      module: true,
      compress: {
        passes: 2,
        global_defs: { process: undefined, 'globalThis.process': undefined },
      },
    });

    console.timeEnd(TIME_TAG);

    return result.code!;
  })();

  terserAlreadyBuilt.set(cacheKey, doMinify);
  return doMinify;
}

const esbuildAlreadyBuilt = new Map<string, string>();
async function buildBundle(options: esbuild.BuildOptions) {
  // Skip if the same build options have been built before.
  const serializedOptions = JSON.stringify(options);
  const storedBuildOptions = esbuildAlreadyBuilt.get(options.outfile!);
  if (storedBuildOptions) {
    if (serializedOptions !== storedBuildOptions) {
      throw new Error(`Inconsistent build options for "${options.outfile!}".`);
    }
    console.log(`Already built "${options.outfile!}", skipping...`);
    return;
  } else {
    esbuildAlreadyBuilt.set(options.outfile!, serializedOptions);
    console.log(`Building "${options.outfile!}"...`);
  }

  // Patch banner:
  //
  // - Add copy right header.
  // - For Node + ESM, add a single line fix to make it work.
  //   (see: https://github.com/evanw/esbuild/pull/2067#issuecomment-1981642558)
  const NODE_ESM_FIX_MIN = 'import{createRequire}from"module";const require=createRequire(import.meta.url);';
  const banner = {
    js:
      options.platform === 'node' && options.format === 'esm'
        ? COPYRIGHT_HEADER + '\n' + NODE_ESM_FIX_MIN
        : COPYRIGHT_HEADER,
  };

  // Patch footer:
  //
  // For IIFE format, add a custom footer to make it compatible with CommonJS module system.
  // For other formats, no footer is needed.
  //
  // ESBuild does not support UMD format (which is a combination of IIFE and CommonJS). We don't want to generate 2
  // build targets (IIFE and CommonJS) because it will increase the package size. Instead, we generate IIFE and append
  // this footer to make it compatible with CommonJS module system.
  //
  // see also: https://github.com/evanw/esbuild/issues/507
  //
  const COMMONJS_FOOTER_MIN = 'typeof exports=="object"&&typeof module=="object"&&(module.exports=ort);';
  const footer = options.format === 'iife' ? { js: COMMONJS_FOOTER_MIN } : undefined;

  // set BUILD_DEFS for ESM.
  if (options.format === 'esm') {
    options.define = {
      ...options.define,
      'BUILD_DEFS.ESM_IMPORT_META_URL': 'import.meta.url',
      'BUILD_DEFS.IS_ESM': 'true',
    };
  }

  const result = await esbuild.build({
    logLevel: DEBUG ? (DEBUG === 'verbose' || DEBUG === 'save' ? 'verbose' : 'debug') : 'info',
    metafile: !!DEBUG,
    absWorkingDir: SOURCE_ROOT_FOLDER,
    bundle: true,
    banner,
    footer,
    ...options,
  });
  if (DEBUG) {
    if (DEBUG === 'save') {
      await fs.writeFile(
        `${path.basename(options.outfile!)}.esbuild.metafile.json`,
        JSON.stringify(result.metafile!, null, 2),
      );
    } else {
      console.log(await esbuild.analyzeMetafile(result.metafile!, { verbose: DEBUG === 'verbose' }));
    }
  }
}

/**
 * Build one ort-web target.
 *
 * The distribution code is split into multiple files:
 *  - [output-name][.min].[m]js
 *  - ort-wasm-simd-threaded[.jsep|.asyncify|.jspi].mjs or ort-wasm-simd-threaded-full.asyncify.mjs
 */
async function buildOrt({
  isProduction = false,
  isNode = false,
  format,
  outputName,
  define = DEFAULT_DEFINE,
}: OrtBuildOptions) {
  const platform = isNode ? 'node' : 'browser';
  const external = isNode
    ? ['onnxruntime-common']
    : ['node:fs/promises', 'node:fs', 'node:os', 'module', 'worker_threads'];
  const bundleFilename = `${outputName}${isProduction ? '.min' : ''}.${format === 'esm' ? 'mjs' : 'js'}`;
  const plugins: esbuild.Plugin[] = [];
  const defineOverride: Record<string, string> = {
    'BUILD_DEFS.BUNDLE_FILENAME': JSON.stringify(bundleFilename),
  };
  if (!isNode) {
    defineOverride.process = 'undefined';
    defineOverride['globalThis.process'] = 'undefined';
  }

  const createEmscriptenMjsPlugin = (
    workerVariant: string,
    workerFilename: string,
    isWorkerBundle: boolean,
    hasJspiFallback: boolean,
  ): esbuild.Plugin => ({
    name: 'emscripten-mjs-handler',
    setup(build: esbuild.PluginBuild) {
      build.onLoad({ filter: /dist[\\/]ort-wasm-simd.*\.mjs$/ }, async (args) => {
        // Namespace pthread worker names per worker variant (and per loader when JSPI + Asyncify fallback are both
        // embedded) so Webpack emits distinct worker chunks when an app imports multiple ORT entry points (e.g.,
        // `onnxruntime-web` + `onnxruntime-web/webgpu`) in the same compilation.
        let pthreadWorkerName = `em-pthread-${workerVariant}`;
        if (hasJspiFallback) {
          if (args.path.endsWith('.jspi.mjs')) {
            pthreadWorkerName = `em-pthread-${workerVariant}-jspi`;
          } else if (args.path.endsWith('.asyncify.mjs')) {
            pthreadWorkerName = `em-pthread-${workerVariant}-asyncify`;
          }
        }
        return {
          contents: await minifyWasmModuleJsForBrowser(args.path, pthreadWorkerName, workerFilename, isWorkerBundle),
        };
      });
    },
  });

  if (define['BUILD_DEFS.ENABLE_BUNDLE_WASM_JS'] === 'true') {
    const hasJspiFallback =
      define['BUILD_DEFS.ENABLE_JSPI'] === 'true' && define['BUILD_DEFS.ENABLE_JSPI_FALLBACK'] === 'true';
    const workerVariant = getWorkerVariant(define);
    const workerFilename = getWorkerFilename(workerVariant, isProduction);
    const workerRelativeUrl = `./${workerFilename}`;
    defineOverride['BUILD_DEFS.WORKER_FILENAME'] = JSON.stringify(workerFilename);
    defineOverride['BUILD_DEFS.WORKER_RELATIVE_URL'] = JSON.stringify(workerRelativeUrl);
    defineOverride['BUILD_DEFS.PROXY_WORKER_NAME'] = JSON.stringify(`ort-wasm-proxy-worker-${workerVariant}`);

    plugins.push(createEmscriptenMjsPlugin(workerVariant, workerFilename, false, hasJspiFallback));

    // Build the companion dedicated worker bundle (`ort-wasm-worker-*.min.mjs`). Strip main-thread-only WebGL/deprecation
    // flags so bundles that differ only in WebGL (`ort.bundle` vs `ort.all.bundle`) share one deduplicated worker file.
    const workerDefine: Record<string, string> = {
      ...define,
      ...defineOverride,
      'BUILD_DEFS.DISABLE_WEBGL': 'true',
      'BUILD_DEFS.DEPRECATED_JSPI_BUNDLE': 'false',
      'BUILD_DEFS.IS_WORKER_BUNDLE': 'true',
      'BUILD_DEFS.BUNDLE_FILENAME': JSON.stringify(workerFilename),
    };
    await buildBundle({
      entryPoints: ['web/lib/wasm/proxy-worker/main.ts'],
      outfile: `web/dist/${workerFilename}`,
      platform,
      format: 'esm',
      plugins: [createEmscriptenMjsPlugin(workerVariant, workerFilename, true, hasJspiFallback)],
      external,
      define: workerDefine,
      sourcemap: isProduction ? 'linked' : 'inline',
      minify: isProduction,
    });
  }

  await buildBundle({
    entryPoints: ['web/lib/index.ts'],
    outfile: `web/dist/${bundleFilename}`,
    platform,
    format,
    globalName: 'ort',
    plugins,
    external,
    define: { ...define, ...defineOverride },
    sourcemap: isProduction ? 'linked' : 'inline',
    minify: isProduction,
  });
}

async function buildTest() {
  const isProduction = BUNDLE_MODE === 'perf';

  await buildBundle({
    absWorkingDir: path.join(SOURCE_ROOT_FOLDER, 'web/test'),

    entryPoints: ['test-main.ts'],
    outfile: isProduction ? 'ort.test.min.js' : 'ort.test.js',
    platform: 'browser',
    format: 'iife',
    define: DEFAULT_DEFINE,
    sourcemap: isProduction ? false : 'inline',
    sourceRoot: path.join(SOURCE_ROOT_FOLDER, 'web/test'),
    external: ['../../node'],
    plugins: [
      // polyfill nodejs modules
      require('esbuild-plugin-polyfill-node').polyfillNode({ globals: false }),
      // make "ort" external
      {
        name: 'make-ort-external',
        setup(build: esbuild.PluginBuild) {
          build.onResolve({ filter: /^onnxruntime-common$/ }, (_args) => ({
            path: 'onnxruntime-common',
            namespace: 'make-ort-external',
          }));
          build.onLoad({ filter: /.*/, namespace: 'make-ort-external' }, (_args) => ({
            contents: 'module.exports = globalThis.ort;',
          }));
        },
      },
    ],
    minify: isProduction,
  });
}

/**
 * Perform the post-process step after ESBuild finishes the build.
 *
 * This is a custom post process step to insert magic comments to a specific import call:
 * ```
 * ... await import(...
 * ```
 * to:
 * ```
 * ... await import(/* webpackIgnore: true *\/ /* @vite-ignore *\/...
 * ```
 *
 * Why we need this?
 *
 * If a project uses Webpack to bundle the code, Webpack will try to resolve the dynamic import calls. However, we don't
 * want Webpack to resolve the dynamic import calls inside the ort-web bundle because:
 *
 * - We want to keep the ort-*.mjs and ort-*.wasm as-is. This makes it able to replace the ort-*.mjs and ort-*.wasm with
 * a custom build if needed.
 * - The Emscripten generated code uses `require()` to load Node.js modules. Those code is guarded by a feature check to
 * make sure only run in Node.js. Webpack does not recognize the feature check and will try to resolve the `require()`
 * in browser environment. This will cause the Webpack build to fail.
 * - There are multiple entry points that use dynamic import to load the ort-*.mjs and ort-*.wasm. If the content of the
 * dynamic import is resolved by Webpack, it will be duplicated in the final bundle. This will increase the bundle size.
 *
 * Additionally, Vite is unable to analyze the dynamic import calls, which triggers a warning. These dynamic imports are
 * intentional, so the warning should be ignored. Aside from suppressing the warning, this does not change any behavior.
 *
 * What about other bundlers?
 *
 * TBD
 *
 */
async function postProcess() {
  const IMPORT_MAGIC_COMMENTS = ['/*webpackIgnore:true*/', '/*@vite-ignore*/'].join(' ');
  const IMPORT_ORIGINAL = 'await import(';
  const IMPORT_NEW = `await import(${IMPORT_MAGIC_COMMENTS}`;

  const files = await fs.readdir(path.join(SOURCE_ROOT_FOLDER, 'web/dist'));
  for (const file of files) {
    // Process "ort.*.min.js", "ort.*.min.mjs", and "ort-wasm-worker-*.min.mjs" files.
    if (
      (file.endsWith('.min.js') || file.endsWith('.min.mjs')) &&
      (file.startsWith('ort.') || file.startsWith('ort-wasm-worker-'))
    ) {
      const jsFilePath = path.join(SOURCE_ROOT_FOLDER, 'web/dist', file);
      const sourcemapFilePath = jsFilePath + '.map';

      const originalJsFileSize = (await fs.stat(jsFilePath)).size;

      if (!files.includes(file + '.map')) {
        continue;
      }

      const jsFileLines = (await fs.readFile(jsFilePath, 'utf-8')).split('\n');

      let line = -1,
        column = -1,
        found = false;
      for (let i = 0; i < jsFileLines.length; i++) {
        const importColumnIndex = jsFileLines[i].indexOf(IMPORT_ORIGINAL);
        if (importColumnIndex !== -1) {
          if (found || importColumnIndex !== jsFileLines[i].lastIndexOf(IMPORT_ORIGINAL)) {
            throw new Error(`Multiple dynamic import calls found in "${jsFilePath}". Should not happen.`);
          }
          line = i + 1;
          column = importColumnIndex + IMPORT_ORIGINAL.length;
          jsFileLines[i] = jsFileLines[i].replace(IMPORT_ORIGINAL, IMPORT_NEW);
          found = true;
        }
      }
      if (!found) {
        if (file.includes('.webgl.') || file.includes('.bundle.')) {
          // skip webgl and bundle, they don't have dynamic import calls.
          continue;
        }
        throw new Error(`Dynamic import call not found in "${jsFilePath}". Should not happen.`);
      }

      const originalSourcemapString = await fs.readFile(sourcemapFilePath, 'utf-8');
      await SourceMapConsumer.with(originalSourcemapString, null, async (consumer) => {
        // create new source map and set source content
        const updatedSourceMap = new SourceMapGenerator();
        for (const source of consumer.sources) {
          const content = consumer.sourceContentFor(source);
          if (!content) {
            throw new Error(`Source content not found for source "${source}".`);
          }
          updatedSourceMap.setSourceContent(source, content);
        }

        consumer.eachMapping((mapping) => {
          if (mapping.generatedLine === line && mapping.generatedColumn >= column) {
            mapping.generatedColumn += IMPORT_MAGIC_COMMENTS.length;
          }

          updatedSourceMap.addMapping({
            generated: { line: mapping.generatedLine, column: mapping.generatedColumn },
            source: mapping.source,
            original: { line: mapping.originalLine, column: mapping.originalColumn },
            name: mapping.name,
          });
        });

        const updatedSourcemapString = updatedSourceMap.toString();

        // perform simple validation
        const originalSourcemap = JSON.parse(originalSourcemapString);
        const updatedSourcemap = JSON.parse(updatedSourcemapString);

        if (
          originalSourcemap.sources.length !== updatedSourcemap.sources.length ||
          originalSourcemap.sourcesContent.length !== updatedSourcemap.sourcesContent.length ||
          new Set(originalSourcemap.names).size !== new Set(updatedSourcemap.names).size
        ) {
          throw new Error('Failed to update source map: source map length mismatch.');
        }
        const originalMappingsCount = originalSourcemap.mappings.split(/[;,]/);
        const updatedMappingsCount = updatedSourcemap.mappings.split(/[;,]/);
        if (originalMappingsCount.length !== updatedMappingsCount.length) {
          throw new Error('Failed to update source map: mappings count mismatch.');
        }

        await fs.writeFile(sourcemapFilePath, updatedSourcemapString);
      });

      await fs.writeFile(jsFilePath, jsFileLines.join('\n'));
      const newJsFileSize = (await fs.stat(jsFilePath)).size;
      if (newJsFileSize - originalJsFileSize !== IMPORT_MAGIC_COMMENTS.length) {
        throw new Error(
          `Failed to insert magic comments to file "${file}". Original size: ${
            originalJsFileSize
          }, New size: ${newJsFileSize}`,
        );
      }
    }
  }
}

async function validate() {
  const files = await fs.readdir(path.join(SOURCE_ROOT_FOLDER, 'web/dist'));
  // validate on all "ort.*.js", "ort.*.mjs", and "ort-wasm-worker-*.mjs" files.
  const validateFiles = files.filter(
    (file) =>
      (file.endsWith('.js') || file.endsWith('.mjs')) &&
      (file.startsWith('ort.') || file.startsWith('ort-wasm-worker-')),
  );

  for (const file of validateFiles) {
    const isMinified = file.endsWith('.min.js') || file.endsWith('.min.mjs');
    const content = await fs.readFile(path.join(SOURCE_ROOT_FOLDER, 'web/dist', file), 'utf-8');

    if (isMinified) {
      // all files should not contain BUILD_DEFS definition. BUILD_DEFS should be defined in the build script only.
      //
      // If the final bundle contains BUILD_DEFS definition, it means the build script is not working correctly. In
      // this case, we should fix the build script (this file).
      //
      if (content.includes('BUILD_DEFS')) {
        throw new Error(`Validation failed: "${file}" contains BUILD_DEFS definition.`);
      }
    }

    if (file.includes('.webgl.') || file.includes('.bundle.')) {
      // no further validation required.
      //
      continue;
    }

    // all files should contain the webpack magic comment to ignore dynamic import calls.
    //
    const webpackContentToSearch = isMinified ? '/*webpackIgnore:true*/' : '/* webpackIgnore: true */';
    if (!content.includes(webpackContentToSearch)) {
      throw new Error(`Validation failed: "${file}" does not contain webpack magic comment.`);
    }

    // all files should contain the vite magic comment to suppress dynamic import call warnings.
    //
    const viteContentToSearch = isMinified ? '/*@vite-ignore*/' : '/* @vite-ignore */';
    if (!content.includes(viteContentToSearch)) {
      throw new Error(`Validation failed: "${file}" does not contain vite magic comment.`);
    }
  }
}

async function main() {
  console.timeLog('BUILD', 'Start building ort-web bundles...');

  /**
   * add all 6 build tasks for web bundles. Includes:
   * - IIFE/CJS, debug:                [name].js
   * - IIFE/CJS, production:           [name].min.js
   * - ESM, debug:                     [name].mjs
   * - ESM, production:                [name].min.mjs
   */
  const addAllWebBuildTasks = async (options: Omit<OrtBuildOptions, 'format'>) => {
    // [name].js
    await buildOrt({
      ...options,
      format: 'iife',
    });
    // [name].min.js
    await buildOrt({
      ...options,
      outputName: options.outputName,
      format: 'iife',
      isProduction: true,
    });
    // [name].mjs
    await buildOrt({
      ...options,
      outputName: options.outputName,
      format: 'esm',
    });
    // [name].min.mjs
    await buildOrt({
      ...options,
      outputName: options.outputName,
      format: 'esm',
      isProduction: true,
    });
  };

  if (BUNDLE_MODE === 'node' || BUNDLE_MODE === 'prod') {
    // ort.node.min.js
    await buildOrt({
      isProduction: true,
      isNode: true,
      format: 'cjs',
      outputName: 'ort.node',
      define: {
        ...DEFAULT_DEFINE,
        'BUILD_DEFS.ENABLE_JSPI': 'false',
        'BUILD_DEFS.ENABLE_JSPI_FALLBACK': 'false',
        'BUILD_DEFS.ENABLE_ASYNCIFY_FULL': 'false',
        'BUILD_DEFS.DISABLE_WEBGPU': 'true',
        'BUILD_DEFS.DISABLE_JSEP': 'true',
        'BUILD_DEFS.DISABLE_WEBNN': 'true',
        'BUILD_DEFS.DISABLE_WEBGL': 'true',
        'BUILD_DEFS.DISABLE_WASM_PROXY': 'true',
      },
    });
    // ort.node.min.mjs
    await buildOrt({
      isProduction: true,
      isNode: true,
      format: 'esm',
      outputName: 'ort.node',
      define: {
        ...DEFAULT_DEFINE,
        'BUILD_DEFS.ENABLE_JSPI': 'false',
        'BUILD_DEFS.ENABLE_JSPI_FALLBACK': 'false',
        'BUILD_DEFS.ENABLE_ASYNCIFY_FULL': 'false',
        'BUILD_DEFS.DISABLE_WEBGPU': 'true',
        'BUILD_DEFS.DISABLE_JSEP': 'true',
        'BUILD_DEFS.DISABLE_WEBNN': 'true',
        'BUILD_DEFS.DISABLE_WEBGL': 'true',
        'BUILD_DEFS.DISABLE_WASM_PROXY': 'true',
      },
    });
  }

  if (BUNDLE_MODE === 'dev') {
    // ort.all.js
    await buildOrt({ outputName: 'ort.all', format: 'iife', define: { ...DEFAULT_DEFINE } });
  }

  if (BUNDLE_MODE === 'perf') {
    // ort.all.min.js
    await buildOrt({
      isProduction: true,
      outputName: 'ort.all',
      format: 'iife',
    });
  }

  if (BUNDLE_MODE === 'prod') {
    // ort.all[.min].[m]js
    await addAllWebBuildTasks({ outputName: 'ort.all' });
    // ort.all.bundle.min.mjs
    await buildOrt({
      isProduction: true,
      outputName: 'ort.all.bundle',
      format: 'esm',
      define: { ...DEFAULT_DEFINE, 'BUILD_DEFS.ENABLE_BUNDLE_WASM_JS': 'true' },
    });

    // ort[.min].[m]js
    await addAllWebBuildTasks({
      outputName: 'ort',
      define: { ...DEFAULT_DEFINE, 'BUILD_DEFS.DISABLE_WEBGL': 'true' },
    });
    // ort.bundle.min.mjs
    await buildOrt({
      isProduction: true,
      outputName: 'ort.bundle',
      format: 'esm',
      define: { ...DEFAULT_DEFINE, 'BUILD_DEFS.DISABLE_WEBGL': 'true', 'BUILD_DEFS.ENABLE_BUNDLE_WASM_JS': 'true' },
    });

    // ort.webgpu[.min].[m]js (JSPI with automatic Asyncify fallback)
    await addAllWebBuildTasks({
      outputName: 'ort.webgpu',
      define: {
        ...DEFAULT_DEFINE,
        'BUILD_DEFS.ENABLE_ASYNCIFY_FULL': 'false',
        'BUILD_DEFS.DISABLE_WEBGPU': 'false',
        'BUILD_DEFS.ENABLE_JSPI': 'true',
        'BUILD_DEFS.ENABLE_JSPI_FALLBACK': 'true',
        'BUILD_DEFS.DISABLE_JSEP': 'true',
        'BUILD_DEFS.DISABLE_WEBGL': 'true',
      },
    });
    // ort.webgpu.bundle.min.mjs
    await buildOrt({
      isProduction: true,
      outputName: 'ort.webgpu.bundle',
      format: 'esm',
      define: {
        ...DEFAULT_DEFINE,
        'BUILD_DEFS.ENABLE_ASYNCIFY_FULL': 'false',
        'BUILD_DEFS.DISABLE_WEBGPU': 'false',
        'BUILD_DEFS.ENABLE_JSPI': 'true',
        'BUILD_DEFS.ENABLE_JSPI_FALLBACK': 'true',
        'BUILD_DEFS.DISABLE_JSEP': 'true',
        'BUILD_DEFS.DISABLE_WEBGL': 'true',
        'BUILD_DEFS.ENABLE_BUNDLE_WASM_JS': 'true',
      },
    });

    // ort.jspi[.min].[m]js (deprecated strict JSPI-only bundles preserved for compatibility with zero asset change)
    await addAllWebBuildTasks({
      outputName: 'ort.jspi',
      define: {
        ...DEFAULT_DEFINE,
        'BUILD_DEFS.ENABLE_ASYNCIFY_FULL': 'false',
        'BUILD_DEFS.DISABLE_WEBGPU': 'false',
        'BUILD_DEFS.ENABLE_JSPI': 'true',
        'BUILD_DEFS.ENABLE_JSPI_FALLBACK': 'false',
        'BUILD_DEFS.DEPRECATED_JSPI_BUNDLE': 'true',
        'BUILD_DEFS.DISABLE_JSEP': 'true',
        'BUILD_DEFS.DISABLE_WEBGL': 'true',
      },
    });
    // ort.jspi.bundle.min.mjs
    await buildOrt({
      isProduction: true,
      outputName: 'ort.jspi.bundle',
      format: 'esm',
      define: {
        ...DEFAULT_DEFINE,
        'BUILD_DEFS.ENABLE_ASYNCIFY_FULL': 'false',
        'BUILD_DEFS.DISABLE_WEBGPU': 'false',
        'BUILD_DEFS.ENABLE_JSPI': 'true',
        'BUILD_DEFS.ENABLE_JSPI_FALLBACK': 'false',
        'BUILD_DEFS.DEPRECATED_JSPI_BUNDLE': 'true',
        'BUILD_DEFS.DISABLE_JSEP': 'true',
        'BUILD_DEFS.DISABLE_WEBGL': 'true',
        'BUILD_DEFS.ENABLE_BUNDLE_WASM_JS': 'true',
      },
    });

    // ort.wasm[.min].[m]js
    await addAllWebBuildTasks({
      outputName: 'ort.wasm',
      define: {
        ...DEFAULT_DEFINE,
        'BUILD_DEFS.ENABLE_JSPI': 'false',
        'BUILD_DEFS.ENABLE_JSPI_FALLBACK': 'false',
        'BUILD_DEFS.ENABLE_ASYNCIFY_FULL': 'false',
        'BUILD_DEFS.DISABLE_WEBGPU': 'true',
        'BUILD_DEFS.DISABLE_JSEP': 'true',
        'BUILD_DEFS.DISABLE_WEBNN': 'true',
        'BUILD_DEFS.DISABLE_WEBGL': 'true',
      },
    });
    // ort.wasm.bundle.min.mjs
    await buildOrt({
      isProduction: true,
      outputName: 'ort.wasm.bundle',
      format: 'esm',
      define: {
        ...DEFAULT_DEFINE,
        'BUILD_DEFS.ENABLE_JSPI': 'false',
        'BUILD_DEFS.ENABLE_JSPI_FALLBACK': 'false',
        'BUILD_DEFS.ENABLE_ASYNCIFY_FULL': 'false',
        'BUILD_DEFS.DISABLE_WEBGPU': 'true',
        'BUILD_DEFS.DISABLE_JSEP': 'true',
        'BUILD_DEFS.DISABLE_WEBNN': 'true',
        'BUILD_DEFS.DISABLE_WEBGL': 'true',
        'BUILD_DEFS.ENABLE_BUNDLE_WASM_JS': 'true',
      },
    });
    // ort.webgl[.min].[m]js
    await addAllWebBuildTasks({
      outputName: 'ort.webgl',
      define: {
        ...DEFAULT_DEFINE,
        'BUILD_DEFS.DISABLE_JSEP': 'true',
        'BUILD_DEFS.DISABLE_WEBNN': 'true',
        'BUILD_DEFS.DISABLE_WASM': 'true',
        'BUILD_DEFS.DISABLE_WASM_PROXY': 'true',
      },
    });
  }

  if (BUNDLE_MODE === 'dev' || BUNDLE_MODE === 'perf') {
    await buildTest();
  }

  if (BUNDLE_MODE === 'prod') {
    console.timeLog('BUILD', 'Start post-processing...');
    await postProcess();

    console.timeLog('BUILD', 'Start validating...');
    await validate();
  }

  console.timeEnd('BUILD');
}

void main();
