// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

'use strict';

const EventEmitter = require('node:events');
const fs = require('node:fs');
const http = require('node:http');
const path = require('path');
const { runShellCmd } = require('./utils');

const launchBrowserAndRunTests = async (logPrefix, port, host = 'localhost') => {
  const testResults = [];
  const puppeteer = require('puppeteer-core');
  let browser;
  try {
    browser = await puppeteer.launch({
      executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
      browser: 'chrome',
      headless: true,
      args: [
        '--enable-features=SharedArrayBuffer',
        '--ignore-gpu-blocklist',
        '--gpu-vendor-id=0x10de',
        '--no-sandbox',
        '--disable-setuid-sandbox',
      ],
    });

    for await (const flags of [
      [false, false, false],
      [false, true, false],
      [true, false, false],
      [true, true, false],
      [false, false, true],
      [false, true, true],
      [true, false, true],
      [true, true, true],
    ]) {
      const [multiThread, proxy, webgpu] = flags;
      console.log(
        `[${logPrefix}] Running test with multi-thread: ${multiThread}, proxy: ${proxy}, webgpu: ${webgpu}...`,
      );

      const page = await browser.newPage();
      const pageErrors = [];
      page.on('pageerror', (err) => {
        pageErrors.push(err.message || String(err));
      });
      try {
        await page.goto(`http://${host}:${port}`);
        // wait for the page to load
        await page.waitForSelector('#ortstate', { visible: true });
        // if multi-thread is enabled, check the checkbox
        if (multiThread) {
          await page.locator('#cb-mt').click();
        }
        // if proxy is enabled, check the checkbox
        if (proxy) {
          await page.locator('#cb-px').click();
        }
        // if webgpu is enabled, check the checkbox
        if (webgpu) {
          await page.locator('#cb-webgpu').click();
        }
        // click the load model button
        await page.locator('#btn-load').click();
        // wait for the model to load or fail
        await page.waitForFunction("['2','3'].includes(document.getElementById('ortstate').innerText)");
        // verify the model is loaded
        const modelLoadState = await page.$eval('#ortstate', (el) => el.innerText);
        if (modelLoadState !== '2') {
          const ortLog = await page.$eval('#ortlog', (el) => el.innerText);
          const errSuffix = pageErrors.length > 0 ? ` (pageErrors: ${pageErrors.join('; ')})` : '';
          testResults.push({
            multiThread,
            proxy,
            webgpu,
            success: false,
            message: `Failed to load model: ${ortLog}${errSuffix}`,
          });
          continue;
        }

        // click the run test button
        await page.locator('#btn-run').click();
        // wait for the inference run to complete or fail
        await page.waitForFunction("['5','6'].includes(document.getElementById('ortstate').innerText)");
        // verify the inference run result
        const runState = await page.$eval('#ortstate', (el) => el.innerText);
        const ortLog = await page.$eval('#ortlog', (el) => el.innerText);
        if (runState !== '5' || ortLog !== 'Test result: PASS') {
          const errSuffix = pageErrors.length > 0 ? ` (pageErrors: ${pageErrors.join('; ')})` : '';
          testResults.push({
            multiThread,
            proxy,
            webgpu,
            success: false,
            message: `Failed to run model: ${ortLog}${errSuffix}`,
          });
          continue;
        }

        if (pageErrors.length > 0) {
          testResults.push({
            multiThread,
            proxy,
            webgpu,
            success: false,
            message: `Unhandled page/worker errors: ${pageErrors.join('; ')}`,
          });
          continue;
        }

        testResults.push({ multiThread, proxy, webgpu, success: true });
      } finally {
        await page.close();
      }
    }

    return testResults;
  } finally {
    console.log(`[${logPrefix}] Closing the browser...`);
    // close the browser
    if (browser) {
      await browser.close();
    }
  }
};

async function runTest(testCaseName, logPrefix, ready, cmd, port) {
  const wd = path.join(__dirname, 'testcases', testCaseName);
  logPrefix = [testCaseName, ...logPrefix].join(':');

  console.log(`[${logPrefix}] Testing...`);
  const npmRunDevEvent = new EventEmitter();
  const npmRunDev = runShellCmd(cmd, {
    wd,
    event: npmRunDevEvent,
    ready,
    ignoreExitCode: true,
  });

  let testResults;
  npmRunDevEvent.on('serverReady', async () => {
    try {
      testResults = await launchBrowserAndRunTests(logPrefix, port);
    } finally {
      console.log(`[${logPrefix}] Killing the server...`);
      // kill the server as the last step
      npmRunDevEvent.emit('kill');
    }
  });

  await npmRunDev;

  console.log(`[${logPrefix}] test result:`, testResults);
  if (testResults.some((r) => !r.success)) {
    throw new Error(`[${logPrefix}] test failed.`);
  }
}

async function runDevTest(testCaseName, ready, port, logPrefix = '', cmd = 'npm run dev') {
  return runTest(testCaseName, logPrefix ? ['dev', logPrefix] : ['dev'], ready, cmd, port);
}

async function runProdTest(testCaseName, ready, port) {
  const wd = path.join(__dirname, 'testcases', testCaseName);

  console.log(`[${testCaseName}:prod] Building...`);
  await runShellCmd('npm run build', { wd });
  await runTest(testCaseName, ['prod'], ready, 'npm run start', port);
}

async function verifyAssets(testCaseName, testers) {
  testers = Array.isArray(testers) ? testers : [testers];
  const wd = path.join(__dirname, 'testcases', testCaseName);

  console.log(`[${testCaseName}] Verifying assets...`);

  const testResults = [];

  try {
    for (const tester of testers) {
      testResults.push(await tester(wd));
    }

    if (testResults.some((r) => !r.success)) {
      throw new Error(`[${testCaseName}] asset verification failed.`);
    }
  } finally {
    console.log(`[${testCaseName}] asset verification result:`, testResults);
  }
}

/**
 * Build a Vite app with a cross-origin `base` CDN URL and serve the HTML shell on one origin while serving built
 * assets from a separate CDN origin that returns the HTML app shell (HTTP 200) for any missing asset path.
 *
 * This verifies that cross-origin proxy startup fetches the bundler-emitted hashed worker chunk URL rather than
 * guessing an unhashed sibling filename (which would receive HTTP 200 HTML from an SPA fallback and fail).
 */
async function runCrossOriginSpaFallbackTest(testCaseName) {
  const wd = path.join(__dirname, 'testcases', testCaseName);
  const logPrefix = `${testCaseName}:prod:cross-origin-cdn`;
  const distDir = path.join(wd, 'dist');
  const mime = {
    '.html': 'text/html',
    '.css': 'text/css',
    '.js': 'text/javascript',
    '.mjs': 'text/javascript',
    '.wasm': 'application/wasm',
  };

  const resolvedDistDir = path.resolve(distDir);
  const indexHtmlPath = path.join(resolvedDistDir, 'index.html');
  const fallbackAssetRequests = [];
  const cdnServer = http.createServer((req, res) => {
    const pathname = new URL(req.url, 'http://localhost').pathname;
    const normalizedRel = path.posix.normalize(pathname).replace(/^\/+/, '');
    const candidatePath = path.resolve(resolvedDistDir, normalizedRel);
    const isInsideDist = candidatePath.startsWith(resolvedDistDir + path.sep);
    const hasAsset = isInsideDist && fs.existsSync(candidatePath) && fs.statSync(candidatePath).isFile();
    if (!hasAsset && pathname !== '/' && pathname !== '/favicon.ico') {
      fallbackAssetRequests.push(pathname);
    }
    // Missing asset paths return the SPA HTML app shell with HTTP 200 to simulate common CDN/SPA fallback servers.
    const filePath = hasAsset ? candidatePath : indexHtmlPath;
    const ext = path.extname(filePath);
    res.writeHead(200, {
      'Content-Type': mime[ext] || 'application/octet-stream',
      'Access-Control-Allow-Origin': '*',
      'Cross-Origin-Resource-Policy': 'cross-origin',
    });
    fs.createReadStream(filePath).pipe(res);
  });

  const appServer = http.createServer((req, res) => {
    const pathname = new URL(req.url, 'http://localhost').pathname;
    if (pathname === '/favicon.ico') {
      res.writeHead(204);
      res.end();
      return;
    }
    res.writeHead(200, { 'Content-Type': 'text/html' });
    fs.createReadStream(indexHtmlPath).pipe(res);
  });

  await new Promise((resolve) => cdnServer.listen(0, '127.0.0.1', resolve));
  await new Promise((resolve) => appServer.listen(0, '127.0.0.1', resolve));

  try {
    const cdnPort = cdnServer.address().port;
    const appPort = appServer.address().port;
    console.log(`[${logPrefix}] Building with cross-origin base http://127.0.0.1:${cdnPort}/...`);
    await runShellCmd(`npx vite build --base=http://127.0.0.1:${cdnPort}/`, { wd });

    console.log(`[${logPrefix}] Testing...`);
    const testResults = await launchBrowserAndRunTests(logPrefix, appPort, '127.0.0.1');
    console.log(`[${logPrefix}] test result:`, testResults);
    if (fallbackAssetRequests.length > 0) {
      throw new Error(
        `[${logPrefix}] Unexpected requests for missing/unhashed assets: ${fallbackAssetRequests.join(', ')}`,
      );
    }
    if (testResults.some((r) => !r.success)) {
      throw new Error(`[${logPrefix}] test failed.`);
    }
  } finally {
    await new Promise((resolve) => cdnServer.close(resolve));
    await new Promise((resolve) => appServer.close(resolve));
  }
}

module.exports = {
  runDevTest,
  runProdTest,
  runCrossOriginSpaFallbackTest,
  verifyAssets,
};
