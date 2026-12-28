// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

'use strict';

const args = require('minimist')(process.argv, {});
const bundleMode = args['bundle-mode'] || 'dev'; // 'dev'|'perf'
const karmaPlugins = args['karma-plugins'] || undefined;
const timeoutMocha = args['timeout-mocha'] || 60000;
const forceLocalHost = !!args['force-localhost'];
const failedTestsOutput = typeof args['failed-tests-output'] === 'string' ? args['failed-tests-output'] : undefined;
const testFilterFile = typeof args['test-filter-file'] === 'string' ? args['test-filter-file'] : undefined;

// user data directory; will be passed to the Edge/Chrome/ChromeCanary/Firefox launchers
const userDataDir = args['user-data-dir'];
// parse chromium flags
let chromiumFlags = args['chromium-flags'];
if (!chromiumFlags) {
  chromiumFlags = [];
} else if (typeof chromiumFlags === 'string') {
  chromiumFlags = [chromiumFlags];
} else if (!Array.isArray(chromiumFlags)) {
  throw new Error(`Invalid command line arg: --chromium-flags: ${chromiumFlags}`);
}

const ORT_FILE = bundleMode === 'dev' ? 'dist/ort.all.js' : 'dist/ort.all.min.js';
const TEST_FILE = bundleMode === 'dev' ? 'test/ort.test.js' : 'test/ort.test.min.js';

// it's a known issue that Safari does not work with "localhost" in BrowserStack:
// https://www.browserstack.com/question/663
//
// we need to read machine IP address to replace "localhost":
// https://stackoverflow.com/a/8440736
//
function getMachineIpAddress() {
  if (!forceLocalHost) {
    var os = require('os');
    var ifaces = os.networkInterfaces();

    for (const ifname in ifaces) {
      for (const iface of ifaces[ifname]) {
        if ('IPv4' !== iface.family || iface.internal !== false) {
          // skip over internal (i.e. 127.0.0.1) and non-ipv4 addresses
          continue;
        }

        // returns the first available IP address
        return iface.address;
      }
    }
  }

  // if no available IP address, fallback to "localhost".
  return 'localhost';
}

const hostname = getMachineIpAddress();
// In Node.js v16 and below, 'localhost' is using IPv4, so need to listen to '0.0.0.0'
// In Node.js v17+, 'localhost' is using IPv6, so need to listen to '::'
const listenAddress = Number.parseInt(process.versions.node.split('.')[0]) >= 17 ? '::' : '0.0.0.0';

function createFailedTestsReporter(outputPath, expectedFilterTitles) {
  const fs = require('fs');
  const path = require('path');

  function OrtFailedTestsReporter(baseReporterDecorator) {
    baseReporterDecorator(this);
    const failedSet = new Set();
    const executedSet = new Set();
    const executedOrder = [];
    const failureMessages = {};
    const expectedList = Array.isArray(expectedFilterTitles) ? expectedFilterTitles : [];
    let total = 0;
    let runComplete = false;
    let browserError = false;
    let hookFailureDetected = false;
    let filterMismatch = false;

    this.onSpecComplete = function (_browser, result) {
      if (result.skipped) {
        return;
      }
      const desc = result.description || '';
      // Mocha reports before/after hook failures with quoted hook names such as
      // `"before all" hook` or `"before each" hook` rather than a runnable test title.
      // Do not emit a partial case filter when a hook failed; fail closed to a full rerun.
      if (!result.success && /(^|\s)"(?:before|after)(?: all| each)?" hook/.test(desc)) {
        hookFailureDetected = true;
        return;
      }
      total++;
      const title = [...(result.suite || []), desc].filter(Boolean).join(' ').trim();
      if (title) {
        if (!executedSet.has(title)) {
          executedOrder.push(title);
        }
        executedSet.add(title);
        if (!result.success) {
          failedSet.add(title);
          const logText = Array.isArray(result.log) ? result.log.filter(Boolean).join('\n') : '';
          if (logText) {
            const combined = failureMessages[title] ? `${failureMessages[title]}\n${logText}` : logText;
            failureMessages[title] = combined.slice(0, 4096);
          }
        }
      }
    };

    this.onBrowserError = function () {
      browserError = true;
    };

    this.onRunComplete = function (_browsers, results) {
      runComplete = true;
      const completed = !browserError && !hookFailureDetected && !results.disconnected && !results.error;
      if (expectedList.length > 0 && completed && results.exitCode === 0) {
        const missing = expectedList.filter((t) => !executedSet.has(t));
        if (missing.length > 0) {
          filterMismatch = true;
          results.exitCode = 1;
          console.error(
            `[test-resume] Targeted rerun missed ${missing.length} of ${expectedList.length} expected test(s) ` +
              `(e.g. "${missing[0]}"); failing to prevent a false-green run.`,
          );
        }
      }
      if (outputPath) {
        const payload = {
          completed,
          total,
          failed: Array.from(failedSet),
          executedOrder,
          failureMessages,
        };
        if (expectedList.length > 0) {
          payload.executed = Array.from(executedSet);
        }
        fs.mkdirSync(path.dirname(path.resolve(outputPath)), { recursive: true });
        fs.writeFileSync(outputPath, JSON.stringify(payload, null, 2), 'utf-8');
      }
    };

    this.onExit = function (done) {
      if (!runComplete && outputPath) {
        try {
          fs.mkdirSync(path.dirname(path.resolve(outputPath)), { recursive: true });
          fs.writeFileSync(
            outputPath,
            JSON.stringify({ completed: false, total, failed: Array.from(failedSet) }, null, 2),
            'utf-8',
          );
        } catch {}
      }
      // Karma's emitExitAsync updates the server exit code when a listener passes a non-zero
      // exit code to done(), ensuring a filter mismatch fails even if Karma's internal
      // run_complete listener captured exitCode=0 before this reporter ran.
      done(filterMismatch ? 1 : undefined);
    };
  }
  OrtFailedTestsReporter.$inject = ['baseReporterDecorator'];
  return { 'reporter:ort-failed-tests': ['type', OrtFailedTestsReporter] };
}

function loadMochaFilter(filterPath) {
  if (!filterPath) {
    return { grep: undefined, expectedTitles: [] };
  }
  const fs = require('fs');
  const parsed = JSON.parse(fs.readFileSync(filterPath, 'utf-8'));
  const tests = Array.isArray(parsed?.tests)
    ? Array.from(new Set(parsed.tests.filter((t) => typeof t === 'string' && t.length > 0)))
    : [];
  if (tests.length === 0) {
    throw new Error(`--test-filter-file "${filterPath}" contains no test titles.`);
  }
  const escaped = tests.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  return { grep: `^(${escaped.join('|')})$`, expectedTitles: tests };
}

module.exports = function (config) {
  const { grep: mochaGrep, expectedTitles } = loadMochaFilter(testFilterFile);
  const reporters = ['mocha', 'BrowserStack'];
  let plugins = karmaPlugins;
  if (failedTestsOutput || expectedTitles.length > 0) {
    reporters.push('ort-failed-tests');
    const customPlugin = createFailedTestsReporter(failedTestsOutput, expectedTitles);
    if (Array.isArray(plugins)) {
      plugins = [...plugins, customPlugin];
    } else if (typeof plugins === 'string') {
      plugins = [plugins, customPlugin];
    } else {
      plugins = ['karma-*', customPlugin];
    }
  }
  // Pass --grep via client.args so karma-mocha explicitly constructs `new RegExp(arg)`
  // instead of relying on mocha.setup({ grep }) string-vs-regex semantics.
  const clientConfig = { captureConsole: true, mocha: { expose: ['body'], timeout: timeoutMocha } };
  if (mochaGrep) {
    clientConfig.args = ['--grep', mochaGrep];
  }

  config.set({
    // global config of your BrowserStack account
    browserStack: {
      username: process.env.BROWSERSTACK_USERNAME,
      accessKey: process.env.BROWSERSTACK_ACCESS_KEY,
      forceLocal: true,
      startTunnel: true,
      idleTimeout: '300',
    },
    frameworks: ['mocha'],
    files: [
      { pattern: ORT_FILE },
      { pattern: TEST_FILE },
      { pattern: 'test/testdata-file-cache-*.json', included: false, watched: false },
      { pattern: 'test/data/**/*', included: false, nocache: true, watched: false },
      { pattern: 'dist/*.*', included: false, watched: false },
    ],
    plugins,
    client: clientConfig,
    reporters,
    browsers: [],
    captureTimeout: 120000,
    reportSlowerThan: 100,
    browserDisconnectTimeout: 600000,
    browserNoActivityTimeout: 300000,
    browserDisconnectTolerance: 0,
    browserSocketTimeout: 60000,
    hostname,
    listenAddress,
    customLaunchers: {
      // Chromium-based browsers
      EdgeTest: { base: 'Edge', flags: chromiumFlags, edgeDataDir: userDataDir },
      ChromeTest: { base: 'Chrome', flags: chromiumFlags, chromeDataDir: userDataDir },
      ChromeCanaryTest: { base: 'ChromeCanary', flags: chromiumFlags, chromeDataDir: userDataDir },
      FirefoxTest: { base: 'Firefox', profile: userDataDir },

      //
      // ==== BrowserStack browsers ====
      //

      // Windows
      //
      BS_WIN_10_Chrome_91: {
        base: 'BrowserStack',
        os: 'Windows',
        os_version: '10',
        browser: 'Chrome',
        browser_version: '91',
      },
      BS_WIN_10_Edge_91: {
        base: 'BrowserStack',
        os: 'Windows',
        os_version: '10',
        browser: 'Edge',
        browser_version: '91',
      },
      BS_WIN_10_Firefox_89: {
        base: 'BrowserStack',
        os: 'Windows',
        os_version: '10',
        browser: 'Firefox',
        browser_version: '89',
      },

      // macOS
      //
      BS_MAC_11_Safari_14: {
        base: 'BrowserStack',
        os: 'OS X',
        os_version: 'Big Sur',
        browser: 'Safari',
        browser_version: '14.0',
      },
      BS_MAC_11_Chrome_91: {
        base: 'BrowserStack',
        os: 'OS X',
        os_version: 'Big Sur',
        browser: 'Chrome',
        browser_version: '91',
      },

      // iPhone
      //
      BS_IOS_14_iPhoneXS: { base: 'BrowserStack', device: 'iPhone XS', real_mobile: true, os: 'ios', os_version: '14' },
      BS_IOS_13_iPhoneXS: { base: 'BrowserStack', device: 'iPhone XS', real_mobile: true, os: 'ios', os_version: '13' },

      // Android
      //
      BS_ANDROID_11_Pixel_5: {
        base: 'BrowserStack',
        device: 'Google Pixel 5',
        real_mobile: true,
        os: 'android',
        os_version: '11.0',
      },
      BS_ANDROID_11_Galaxy_S_21: {
        base: 'BrowserStack',
        device: 'Samsung Galaxy S21',
        real_mobile: true,
        os: 'android',
        os_version: '11.0',
      },
      BS_ANDROID_10_Pixel_4: {
        base: 'BrowserStack',
        device: 'Google Pixel 4',
        real_mobile: true,
        os: 'android',
        os_version: '10.0',
      },
    },
  });
};
