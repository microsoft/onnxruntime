// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

'use strict';

// Loses the device while a run waits for its output readback, then checks that this run and the next one both fail
// instead of hanging.
async function testDeviceLost(neverSettles) {
  if (typeof __ort_arg_jspi === 'string') {
    ort.env.wasm.jspi = __ort_arg_jspi === 'true';
  }
  setupEnvFlags(ort);

  const feeds = {
    a: new ort.Tensor('float32', new Float32Array(12).fill(1), [3, 4]),
    b: new ort.Tensor('float32', new Float32Array(12).fill(1), [4, 3]),
  };
  const expectRunFails = async (session, name) => {
    const result = await Promise.race([
      session.run(feeds).then(
        () => 'resolved',
        (e) => `rejected: ${e.message}`,
      ),
      delay(10000).then(() => 'still pending'),
    ]);
    console.log(`${name}: ${result}`);
    if (!result.startsWith('rejected')) {
      throw new Error(`Expected the ${name} to reject, but it ${result}.`);
    }
    return result;
  };

  // The previous test lost its device and released its session, so this must create a new device.
  const session = await createSession(ort, {
    executionProviders: ['webgpu'],
    extra: { session: { disable_cpu_ep_fallback: '1' } },
  });
  const originals = [
    [GPUBuffer.prototype, 'mapAsync'],
    [GPUQueue.prototype, 'onSubmittedWorkDone'],
    [GPUDevice.prototype, 'popErrorScope'],
  ].map(([prototype, method]) => [prototype, method, prototype[method]]);
  try {
    const { c } = await session.run(feeds);
    assert(c.data.every((v) => v === 4));

    const device = await ort.env.webgpu.device;
    let lost = false;
    for (const [prototype, method, original] of originals) {
      prototype[method] = function (...args) {
        const promise = original.apply(this, args);
        if (method === 'mapAsync' && !lost) {
          lost = true;
          device.destroy();
        }
        if (neverSettles && lost) {
          promise.catch(() => {}); // The caller never sees this promise, so its rejection would be unhandled.
          return new Promise(() => {});
        }
        return promise;
      };
    }

    const pending = await expectRunFails(session, 'pending run');
    assert(lost);
    if (neverSettles) {
      assert(pending.includes('WebGPU device lost'));
    }
    await expectRunFails(session, 'next run');
  } finally {
    for (const [prototype, method, original] of originals) {
      prototype[method] = original;
    }
    await session.release();
  }
}

it('Browser E2E testing - WebGPU backend device lost during a run', async function () {
  await testDeviceLost(false);
});

// Safari leaves pending GPU promises unsettled when its GPU process crashes.
it('Browser E2E testing - WebGPU backend device lost during a run, GPU promises never settle', async function () {
  await testDeviceLost(true);
});
