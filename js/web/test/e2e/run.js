// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

'use strict';

const path = require('path');
const fs = require('fs-extra');
const { spawn } = require('child_process');
const startServer = require('./simple-http-server');
const minimist = require('minimist');

const { NODEJS_TEST_CASES, BROWSER_TEST_CASES, BUNDLER_TEST_CASES } = require('./run-data');

// commandline arguments
const parsedArgs = minimist(process.argv.slice(2));
const BROWSER = parsedArgs.browser || 'Chrome_headless';
// Preserve the existing test folder
// When this flag is set, the test folder will not be cleared before running the tests.
// NPM install will not be run again.
// This is useful for debugging test failures as it makes it much faster to re-run.
const PRESERVE = parsedArgs.preserve || parsedArgs.p;
// Optional JSON state file recording passed E2E sub-cases for cross-attempt CI test resume.
const RESUME_STATE_FILE =
  typeof parsedArgs['resume-state-file'] === 'string' && parsedArgs['resume-state-file']
    ? path.resolve(parsedArgs['resume-state-file'])
    : undefined;

const passedCases = new Set();
if (RESUME_STATE_FILE && fs.existsSync(RESUME_STATE_FILE)) {
  try {
    const parsed = JSON.parse(fs.readFileSync(RESUME_STATE_FILE, 'utf-8'));
    if (Array.isArray(parsed?.passed)) {
      for (const item of parsed.passed) {
        if (typeof item === 'string' && item.length > 0) {
          passedCases.add(item);
        }
      }
    }
  } catch (e) {
    console.warn(`[test-resume] Ignoring unreadable E2E resume state "${RESUME_STATE_FILE}": ${e.message}`);
  }
}

function savePassedCases() {
  if (!RESUME_STATE_FILE) {
    return;
  }
  try {
    fs.ensureDirSync(path.dirname(RESUME_STATE_FILE));
    const tmpFile = `${RESUME_STATE_FILE}.tmp`;
    fs.writeFileSync(tmpFile, JSON.stringify({ passed: Array.from(passedCases) }, null, 2), 'utf-8');
    fs.moveSync(tmpFile, RESUME_STATE_FILE, { overwrite: true });
  } catch (e) {
    console.warn(`[test-resume] Failed to persist E2E resume state "${RESUME_STATE_FILE}": ${e.message}`);
  }
}

async function runResumableCase(caseKey, fn) {
  if (RESUME_STATE_FILE && passedCases.has(caseKey)) {
    console.log(`[test-resume] Skipping already-passed E2E case: ${caseKey}`);
    return;
  }
  await fn();
  if (RESUME_STATE_FILE) {
    passedCases.add(caseKey);
    savePassedCases();
  }
}

// copy whole folder to out-side of <ORT_ROOT>/js/ because we need to test in a folder that no `package.json` file
// exists in its parent folder.
// here we use <ORT_ROOT>/build/js/e2e/ for the test

const TEST_E2E_SRC_FOLDER = __dirname;
const JS_ROOT_FOLDER = path.resolve(__dirname, '../../..');
const TEST_E2E_RUN_FOLDER = path.resolve(JS_ROOT_FOLDER, '../build/js/e2e');
const NPM_CACHE_FOLDER = path.resolve(TEST_E2E_RUN_FOLDER, '../npm_cache');
const CHROME_USER_DATA_FOLDER = path.resolve(TEST_E2E_RUN_FOLDER, '../user_data');
if (!PRESERVE) {
  fs.emptyDirSync(TEST_E2E_RUN_FOLDER);
  fs.emptyDirSync(NPM_CACHE_FOLDER);
  fs.emptyDirSync(CHROME_USER_DATA_FOLDER);
}
fs.copySync(TEST_E2E_SRC_FOLDER, TEST_E2E_RUN_FOLDER);

// always use a new folder as user-data-dir
let nextUserDataDirId = 0;
function getNextUserDataDir() {
  const dir = path.resolve(CHROME_USER_DATA_FOLDER, nextUserDataDirId.toString());
  nextUserDataDirId++;
  fs.emptyDirSync(dir);
  return dir;
}

async function main() {
  // find packed package
  const { globbySync } = await import('globby');

  const ORT_COMMON_FOLDER = path.resolve(JS_ROOT_FOLDER, 'common');
  const ORT_COMMON_PACKED_FILEPATH_CANDIDATES = globbySync('onnxruntime-common-*.tgz', { cwd: ORT_COMMON_FOLDER });

  const PACKAGES_TO_INSTALL = [];

  if (ORT_COMMON_PACKED_FILEPATH_CANDIDATES.length === 1) {
    PACKAGES_TO_INSTALL.push(path.resolve(ORT_COMMON_FOLDER, ORT_COMMON_PACKED_FILEPATH_CANDIDATES[0]));
  } else if (ORT_COMMON_PACKED_FILEPATH_CANDIDATES.length > 1) {
    throw new Error('multiple packages found for onnxruntime-common.');
  }

  const ORT_WEB_FOLDER = path.resolve(JS_ROOT_FOLDER, 'web');
  const ORT_WEB_PACKED_FILEPATH_CANDIDATES = globbySync('onnxruntime-web-*.tgz', { cwd: ORT_WEB_FOLDER });
  if (ORT_WEB_PACKED_FILEPATH_CANDIDATES.length !== 1) {
    throw new Error('cannot find exactly single package for onnxruntime-web.');
  }
  PACKAGES_TO_INSTALL.push(path.resolve(ORT_WEB_FOLDER, ORT_WEB_PACKED_FILEPATH_CANDIDATES[0]));

  // we start here:

  if (!PRESERVE) {
    // install dev dependencies
    await runInShell(`npm ci`);

    // npm install with "--cache" to install packed packages with an empty cache folder
    await runInShell(`npm install --cache "${NPM_CACHE_FOLDER}" ${PACKAGES_TO_INSTALL.map((i) => `"${i}"`).join(' ')}`);
  }

  // perform exports testing
  await runResumableCase('exports', async () => {
    const testExportsMain = require(path.join(TEST_E2E_RUN_FOLDER, './exports/main'));
    await testExportsMain(PRESERVE, PACKAGES_TO_INSTALL);
  });

  // perform type (typescript related) testing
  await runResumableCase('type', async () => {
    const testTypeMain = require(path.join(TEST_E2E_RUN_FOLDER, './type/main'));
    await testTypeMain(PRESERVE, PACKAGES_TO_INSTALL);
  });

  // prepare .wasm files for path override testing
  prepareWasmPathOverrideFiles();

  // Setup the wwwroot folder for hosting .wasm files (for cross-origin testing)
  const serverWwwRoot = path.resolve(TEST_E2E_RUN_FOLDER, 'wwwroot');
  fs.emptyDirSync(serverWwwRoot);

  // prepare ESM loaders
  prepareEsmLoaderFiles();

  await fs.symlink(
    path.resolve(TEST_E2E_RUN_FOLDER, 'node_modules', 'onnxruntime-web', 'dist'),
    path.join(serverWwwRoot, 'dist'),
    'junction',
  );
  await fs.symlink(
    path.resolve(TEST_E2E_RUN_FOLDER, 'test-wasm-path-override'),
    path.join(serverWwwRoot, 'test-wasm-path-override'),
    'junction',
  );
  await fs.symlink(path.resolve(TEST_E2E_RUN_FOLDER, 'test-data'), path.join(serverWwwRoot, 'test-data'), 'junction');

  // start a HTTP server for hosting .wasm files (for cross-origin testing)
  const server = startServer(serverWwwRoot, 8081);

  // await delay(1000 * 3600);  // wait for 1 hour

  try {
    // test case run in Node.js
    await testAllNodejsCases();

    // test cases with self-host (ort hosted in same origin)
    await testAllBrowserCases({ hostInKarma: true });

    // test cases without self-host (ort hosted in different origin)
    await testAllBrowserCases({ hostInKarma: false });

    // run bundlers (skip if all bundler consuming tests already passed)
    if (!RESUME_STATE_FILE || hasPendingBundlerCases()) {
      await runInShell(`npm run build`);
    }

    // test package consuming test
    await testAllBrowserPackagesConsumingCases();
  } finally {
    // close the server after all tests
    await server.close();
  }
}

function prepareEsmLoaderFiles() {
  const allEsmFiles = [...new Set(BROWSER_TEST_CASES.map((i) => i[3]).filter((i) => i && i.endsWith('.mjs')))];

  // self-hosted
  fs.emptyDirSync(path.join(TEST_E2E_RUN_FOLDER, 'esm-loaders'));
  fs.emptyDirSync(path.join(TEST_E2E_RUN_FOLDER, 'wwwroot', 'esm-loaders'));
  allEsmFiles.forEach((i) => {
    fs.writeFileSync(
      path.join(TEST_E2E_RUN_FOLDER, 'esm-loaders', i),
      `import * as x from '../node_modules/onnxruntime-web/dist/${i}'; globalThis.ort = x;`,
    );
    fs.writeFileSync(
      path.join(TEST_E2E_RUN_FOLDER, 'wwwroot', 'esm-loaders', i),
      `import * as x from '../dist/${i}'; globalThis.ort = x;`,
    );
  });
}

function prepareWasmPathOverrideFiles() {
  const folder = path.join(TEST_E2E_RUN_FOLDER, 'test-wasm-path-override');
  const sourceFile = path.join(
    TEST_E2E_RUN_FOLDER,
    'node_modules',
    'onnxruntime-web',
    'dist',
    'ort-wasm-simd-threaded',
  );
  fs.emptyDirSync(folder);
  fs.copyFileSync(`${sourceFile}.mjs`, path.join(folder, 'ort-wasm-simd-threaded.mjs'));
  fs.copyFileSync(`${sourceFile}.wasm`, path.join(folder, 'ort-wasm-simd-threaded.wasm'));
  fs.copyFileSync(`${sourceFile}.mjs`, path.join(folder, 'renamed.mjs'));
  fs.copyFileSync(`${sourceFile}.wasm`, path.join(folder, 'renamed.wasm'));
  // TODO: add .asyncify/.jspi path override filename tests
  fs.copyFileSync(`${sourceFile}.asyncify.mjs`, path.join(folder, 'ort-wasm-simd-threaded.asyncify.mjs'));
  fs.copyFileSync(`${sourceFile}.asyncify.wasm`, path.join(folder, 'ort-wasm-simd-threaded.asyncify.wasm'));
  fs.copyFileSync(`${sourceFile}.asyncify.wasm`, path.join(folder, 'ort-wasm-simd-threaded.asyncify-Ab12Cd34.wasm'));
  fs.copyFileSync(`${sourceFile}.asyncify.wasm`, path.join(folder, 'custom-renamed.wasm'));
  fs.copyFileSync(`${sourceFile}.jspi.mjs`, path.join(folder, 'ort-wasm-simd-threaded.jspi.mjs'));
  fs.copyFileSync(`${sourceFile}.jspi.wasm`, path.join(folder, 'ort-wasm-simd-threaded.jspi.wasm'));
  fs.copyFileSync(`${sourceFile}.jsep.mjs`, path.join(folder, 'ort-wasm-simd-threaded.jsep.mjs'));
  fs.copyFileSync(`${sourceFile}.jsep.wasm`, path.join(folder, 'ort-wasm-simd-threaded.jsep.wasm'));
  fs.copyFileSync(`${sourceFile}.jsep.mjs`, path.join(folder, 'jsep-renamed.mjs'));
  fs.copyFileSync(`${sourceFile}.jsep.wasm`, path.join(folder, 'jsep-renamed.wasm'));

  // Asyncify-only folder (no .jspi.* files) for testing string-prefix wasmPaths fallback on 404.
  const asyncifyOnlyFolder = path.join(TEST_E2E_RUN_FOLDER, 'test-wasm-path-override-asyncify-only');
  fs.emptyDirSync(asyncifyOnlyFolder);
  fs.copyFileSync(`${sourceFile}.asyncify.mjs`, path.join(asyncifyOnlyFolder, 'ort-wasm-simd-threaded.asyncify.mjs'));
  fs.copyFileSync(`${sourceFile}.asyncify.wasm`, path.join(asyncifyOnlyFolder, 'ort-wasm-simd-threaded.asyncify.wasm'));
}

function getBundlerCaseKeys() {
  const keys = [];
  for (const [main, format] of BUNDLER_TEST_CASES) {
    keys.push(`bundler:${main}:${format}:sab=0`);
    keys.push(`bundler:${main}:${format}:sab=1`);
  }
  return keys;
}

function hasPendingBundlerCases() {
  return getBundlerCaseKeys().some((key) => !passedCases.has(key));
}

async function testAllNodejsCases() {
  for (const caseName of NODEJS_TEST_CASES) {
    await runResumableCase(`node:${caseName}`, async () => {
      await runInShell(`node ./node_modules/mocha/bin/mocha --timeout 10000 ${caseName}`);
    });
  }
}

async function testAllBrowserCases({ hostInKarma }) {
  const originKey = hostInKarma ? 'same-origin' : 'cross-origin';
  for (const [
    testForSameOrigin,
    testForCrossOrigin,
    main,
    ortMain = 'ort.min.js',
    args = [],
    requireSharedArrayBuffer = false,
  ] of BROWSER_TEST_CASES) {
    const normalizedArgs = Array.isArray(args) ? args : [];
    if (hostInKarma && testForSameOrigin) {
      if (!requireSharedArrayBuffer) {
        await runResumableCase(
          `browser:${JSON.stringify([originKey, main, ortMain, normalizedArgs, false])}`,
          async () => {
            await runKarma({ hostInKarma, main, ortMain, args });
          },
        );
      }
      await runResumableCase(
        `browser:${JSON.stringify([originKey, main, ortMain, normalizedArgs, true])}`,
        async () => {
          await runKarma({ hostInKarma, main, ortMain, args, enableSharedArrayBuffer: true });
        },
      );
    }
    if (!hostInKarma && testForCrossOrigin) {
      if (!requireSharedArrayBuffer) {
        await runResumableCase(
          `browser:${JSON.stringify([originKey, main, ortMain, normalizedArgs, false])}`,
          async () => {
            await runKarma({ hostInKarma, main, ortMain, args });
          },
        );
      }
      await runResumableCase(
        `browser:${JSON.stringify([originKey, main, ortMain, normalizedArgs, true])}`,
        async () => {
          await runKarma({ hostInKarma, main, ortMain, args, enableSharedArrayBuffer: true });
        },
      );
    }
  }
}

async function testAllBrowserPackagesConsumingCases() {
  for (const [main, format] of BUNDLER_TEST_CASES) {
    await runResumableCase(`bundler:${main}:${format}:sab=0`, async () => {
      await runKarma({ hostInKarma: true, main, ortMain: '', format });
    });
    await runResumableCase(`bundler:${main}:${format}:sab=1`, async () => {
      await runKarma({ hostInKarma: true, main, ortMain: '', format, enableSharedArrayBuffer: true });
    });
  }
}

async function runKarma({
  hostInKarma,
  main,
  browser = BROWSER,
  ortMain = 'ort.min.js',
  format = 'iife',
  enableSharedArrayBuffer = false,
  args = [],
}) {
  const selfHostFlag = hostInKarma ? '--self-host' : '';
  const argsStr = args.map((i) => `--test-args=${i}`).join(' ');
  const formatFlag = `--format=${format}`;
  const enableSharedArrayBufferFlag = enableSharedArrayBuffer ? '--enable-shared-array-buffer' : '';
  await runInShell(
    `npx karma start --single-run --browsers ${browser} ${selfHostFlag} --ort-main=${ortMain} --test-main=${
      main
    } --user-data=${getNextUserDataDir()} ${argsStr} ${formatFlag} ${enableSharedArrayBufferFlag}`,
  );
}

async function runInShell(cmd) {
  console.log('===============================================================');
  console.log(' Running command in shell:');
  console.log(' > ' + cmd);
  console.log('===============================================================');
  let complete = false;
  const childProcess = spawn(cmd, { shell: true, stdio: 'inherit', cwd: TEST_E2E_RUN_FOLDER });
  childProcess.on('close', function (code) {
    if (code !== 0) {
      process.exit(code);
    } else {
      complete = true;
    }
  });
  while (!complete) {
    await delay(100);
  }
}

async function delay(ms) {
  return new Promise(function (resolve) {
    setTimeout(function () {
      resolve();
    }, ms);
  });
}

main();
