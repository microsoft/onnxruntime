// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

// Load onnxruntime-common and testdata-config.
// NOTE: this need to be called before import any other library.
import * as ort from 'onnxruntime-common';

const ORT_WEB_TEST_CONFIG = require('./testdata-config.json') as Test.Config;

import * as platform from 'platform';

import { hasLostCachedWebGLContext } from '../lib/onnxjs/backends/webgl/webgl-context-factory';
import { Logger } from '../lib/onnxjs/instrument';

import { Test } from './test-types';

if (
  // when NPM test is launched with `-e=node` and (`-b=cpu` or `-b=webgpu`), load ONNXRuntime Node.js binding.
  platform.name === 'Node.js' &&
  (ORT_WEB_TEST_CONFIG.model.some((testGroup) =>
    testGroup.tests.some((test) => test.backend === 'cpu' || test.backend === 'webgpu'),
  ) ||
    ORT_WEB_TEST_CONFIG.op.some((testGroup) =>
      testGroup.tests.some((test) => test.backend === 'cpu' || test.backend === 'webgpu'),
    ))
) {
  // require onnxruntime-node
  require('../../node');
}

// set flags
Object.assign(ort.env, ORT_WEB_TEST_CONFIG.options.globalEnvFlags);

// Set logging configuration
for (const logConfig of ORT_WEB_TEST_CONFIG.log) {
  Logger.set(logConfig.category, logConfig.config);
}

import { ModelTestContext, OpTestContext, ProtoOpTestContext, runModelTestSet, runOpTest } from './test-runner';
import { readJsonFile } from './test-shared';

// Unit test
if (ORT_WEB_TEST_CONFIG.unittest) {
  require('./unittests');
}

// Set file cache
if (ORT_WEB_TEST_CONFIG.fileCacheUrls) {
  before('prepare file cache', async () => {
    const allJsonCache = (await Promise.all(ORT_WEB_TEST_CONFIG.fileCacheUrls!.map(readJsonFile))) as Test.FileCache[];
    for (const cache of allJsonCache) {
      ModelTestContext.setCache(cache);
    }
  });
}

function shouldSkipTest(test: Test.ModelTest | Test.OperatorTest) {
  if (!test.cases || test.cases.length === 0) {
    return true;
  }
  if (!test.platformCondition) {
    return false;
  }

  if (!platform.description) {
    throw new Error('failed to check current platform');
  }
  const regex = new RegExp(test.platformCondition);
  return !regex.test(platform.description);
}

const WEBGPU_HEALTH_CHECK_TIMEOUT_MS = 10000;

interface TrackedDeviceLoss {
  lost: boolean;
  info?: GPUDeviceLostInfo;
  listeners: Set<(info: GPUDeviceLostInfo) => void>;
}

// Attach at most one `.lost.then()` listener per GPUDevice instance and manage per-test
// waiters via a removable Set so long Mocha runs keep O(1) memory on the shared device.
const trackedWebGpuDevices = new WeakMap<GPUDevice, TrackedDeviceLoss>();

function getTrackedDeviceLoss(device: GPUDevice): TrackedDeviceLoss {
  let entry = trackedWebGpuDevices.get(device);
  if (!entry) {
    const tracker: TrackedDeviceLoss = {
      lost: false,
      listeners: new Set(),
    };
    void device.lost.then((info) => {
      tracker.lost = true;
      tracker.info = info;
      for (const listener of tracker.listeners) {
        listener(info);
      }
      tracker.listeners.clear();
    });
    trackedWebGpuDevices.set(device, tracker);
    entry = tracker;
  }
  return entry;
}

/**
 * Verifies the GPU device/context is still healthy immediately after a WebGPU or WebGL
 * test case finishes (Chromium WebGPU CTS / Dawn test-harness pattern). If the just-finished
 * test triggered an asynchronous device/context loss, fail that test itself rather than
 * allowing it to pass and poison the next unrelated test.
 *
 * Note: Under `env.wasm.proxy = true`, the GPUDevice lives inside the worker so
 * `ort.env.webgpu.device` is undefined on the main thread; cross-test poisoning in proxy
 * mode is handled by Layer 1 poison-aware CI resume.
 */
async function assertGpuDeviceHealthy(backend: string | undefined): Promise<void> {
  if (backend === 'webgpu') {
    const rawDevice = ort.env.webgpu?.device;
    if (!rawDevice) {
      return;
    }
    let device: GPUDevice | undefined;
    let resolveTimerId: ReturnType<typeof setTimeout> | undefined;
    try {
      const resolved = await Promise.race([
        Promise.resolve(rawDevice).then(
          (value) => ({ state: 'ok' as const, value }),
          (err: unknown) => ({ state: 'error' as const, err }),
        ),
        new Promise<{ state: 'timeout' }>((resolve) => {
          resolveTimerId = setTimeout(() => resolve({ state: 'timeout' }), WEBGPU_HEALTH_CHECK_TIMEOUT_MS);
        }),
      ]);
      if (resolved.state === 'timeout') {
        throw new Error(
          `WebGPU device lost or hung: awaiting env.webgpu.device timed out after ${WEBGPU_HEALTH_CHECK_TIMEOUT_MS}ms`,
        );
      }
      if (resolved.state === 'error') {
        throw new Error(`WebGPU device lost or unavailable during test: ${resolved.err}`);
      }
      device = resolved.value as GPUDevice | undefined;
    } finally {
      if (resolveTimerId !== undefined) {
        clearTimeout(resolveTimerId);
      }
    }
    if (!device || !device.lost || !device.queue) {
      return;
    }
    const tracker = getTrackedDeviceLoss(device);
    if (tracker.lost) {
      throw new Error(
        `WebGPU device lost during test (${tracker.info?.reason ?? 'unknown'}): ${tracker.info?.message ?? ''}`,
      );
    }

    let workDonePromise: Promise<{ state: 'done' } | { state: 'error'; err: unknown }>;
    try {
      // Attach `.catch()` directly so a rejection after another branch wins `Promise.race`
      // never triggers an unhandled promise rejection in Karma/Mocha.
      workDonePromise = device.queue.onSubmittedWorkDone().then(
        () => ({ state: 'done' as const }),
        (err: unknown) => ({ state: 'error' as const, err }),
      );
    } catch (err) {
      throw new Error(`WebGPU device lost or queue error during test: ${err}`);
    }

    let timerId: ReturnType<typeof setTimeout> | undefined;
    let onLostListener: ((info: GPUDeviceLostInfo) => void) | undefined;
    const lostPromise = new Promise<{ state: 'lost'; info: GPUDeviceLostInfo }>((resolve) => {
      onLostListener = (info: GPUDeviceLostInfo) => resolve({ state: 'lost', info });
      tracker.listeners.add(onLostListener);
    });
    try {
      const outcome = await Promise.race([
        lostPromise,
        workDonePromise,
        new Promise<{ state: 'timeout' }>((resolve) => {
          timerId = setTimeout(() => resolve({ state: 'timeout' }), WEBGPU_HEALTH_CHECK_TIMEOUT_MS);
        }),
      ]);
      if (outcome.state === 'lost') {
        throw new Error(
          `WebGPU device lost during test (${outcome.info?.reason ?? 'unknown'}): ${outcome.info?.message ?? ''}`,
        );
      }
      if (outcome.state === 'error') {
        if (tracker.lost) {
          throw new Error(
            `WebGPU device lost during test (${tracker.info?.reason ?? 'unknown'}): ${tracker.info?.message ?? ''}`,
          );
        }
        throw new Error(`WebGPU device queue completion failed during test: ${outcome.err}`);
      }
      if (outcome.state === 'timeout') {
        throw new Error(
          `WebGPU device lost or hung: queue.onSubmittedWorkDone() timed out after ${WEBGPU_HEALTH_CHECK_TIMEOUT_MS}ms`,
        );
      }
      // Queue completion can resolve even when device.lost has already settled; flush one microtask.
      await Promise.resolve();
      if (tracker.lost) {
        throw new Error(
          `WebGPU device lost during test (${tracker.info?.reason ?? 'unknown'}): ${tracker.info?.message ?? ''}`,
        );
      }
    } finally {
      if (onLostListener !== undefined) {
        tracker.listeners.delete(onLostListener);
      }
      if (timerId !== undefined) {
        clearTimeout(timerId);
      }
    }
  } else if (backend === 'webgl') {
    if (hasLostCachedWebGLContext()) {
      throw new Error('WebGL context lost during test');
    }
  }
}

// ModelTests
for (const group of ORT_WEB_TEST_CONFIG.model) {
  describe(`#ModelTest# - ${group.name}`, () => {
    for (const test of group.tests) {
      const describeTest = shouldSkipTest(test) ? describe.skip : describe;
      describeTest(`[${test.backend}] ${test.name}`, () => {
        let context: ModelTestContext;

        before('prepare session', async () => {
          context = await ModelTestContext.create(test, ORT_WEB_TEST_CONFIG.profile, ORT_WEB_TEST_CONFIG.options);
        });

        after('release session', async () => {
          if (context) {
            await context.release();
          }
        });

        for (const testCase of test.cases) {
          it(testCase.name, async () => {
            await runModelTestSet(context, testCase, test.name);
            await assertGpuDeviceHealthy(test.backend);
          });
        }
      });
    }
  });
}

// OpTests
for (const group of ORT_WEB_TEST_CONFIG.op) {
  describe(`#OpTest# - ${group.name}`, () => {
    for (const test of group.tests) {
      const describeTest = shouldSkipTest(test) ? describe.skip : describe;
      const backend = test.backend!;
      const useProtoOpTest = backend !== 'webgl';
      describeTest(`[${backend}]${test.operator} - ${test.name}`, () => {
        let context: ProtoOpTestContext | OpTestContext;

        before('Initialize Context', async () => {
          context = useProtoOpTest
            ? new ProtoOpTestContext(
                test,
                ORT_WEB_TEST_CONFIG.downloadModel,
                ORT_WEB_TEST_CONFIG.options.sessionOptions,
              )
            : new OpTestContext(test);
          await context.init();
          if (ORT_WEB_TEST_CONFIG.profile) {
            if (context instanceof ProtoOpTestContext) {
              context.session.startProfiling();
            } else {
              OpTestContext.profiler.start();
            }
          }
        });

        after('Dispose Context', async () => {
          if (context) {
            if (ORT_WEB_TEST_CONFIG.profile) {
              if (context instanceof ProtoOpTestContext) {
                context.session.endProfiling();
              } else {
                OpTestContext.profiler.stop();
              }
            }
            await context.dispose();
          }
        });

        for (const testCase of test.cases) {
          it(testCase.name, async () => {
            await runOpTest(testCase, context);
            await assertGpuDeviceHealthy(backend);
          });
        }
      });
    }
  });
}
