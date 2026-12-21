// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import { expect } from 'chai';
import { env, InferenceSession, Tensor } from 'onnxruntime-common';

import { onnx } from '../../../../lib/onnxjs/ort-schema/protobuf/onnx';

// y = 2 * x + 1, z = x * x over float32 [n] (dynamic dim when `staticSize` is omitted).
const createModel = (staticSize?: number): Uint8Array => {
  const dim: onnx.TensorShapeProto.IDimension = staticSize !== undefined ? { dimValue: staticSize } : { dimParam: 'n' };
  const valueInfo = (name: string): onnx.IValueInfoProto => ({
    name,
    type: { tensorType: { elemType: onnx.TensorProto.DataType.FLOAT, shape: { dim: [dim] } } },
  });
  const scalar = (name: string, value: number): onnx.ITensorProto => ({
    name,
    dataType: onnx.TensorProto.DataType.FLOAT,
    dims: [],
    floatData: [value],
  });
  const model = onnx.ModelProto.create({
    irVersion: 9,
    opsetImport: [{ domain: '', version: 17 }],
    graph: {
      name: 'graph_capture_io_binding',
      input: [valueInfo('x')],
      output: [valueInfo('y'), valueInfo('z')],
      initializer: [scalar('two', 2), scalar('one', 1)],
      node: [
        { opType: 'Mul', input: ['x', 'two'], output: ['t'] },
        { opType: 'Add', input: ['t', 'one'], output: ['y'] },
        { opType: 'Mul', input: ['x', 'x'], output: ['z'] },
      ],
    },
  });
  return onnx.ModelProto.encode(model).finish().slice();
};

describe('WebGPU graph capture IO binding', function () {
  let device: GPUDevice | undefined;
  const sessions: InferenceSession[] = [];
  const buffers: GPUBuffer[] = [];

  before(async function (this: Mocha.Context) {
    if (env.wasm.proxy || !(await navigator.gpu?.requestAdapter())) {
      this.skip();
    }
  });

  afterEach(async function () {
    for (const session of sessions.splice(0)) {
      await session.release();
    }
    for (const buffer of buffers.splice(0)) {
      buffer.destroy();
    }
  });

  const createSession = async (
    options: Partial<InferenceSession.SessionOptions> = {},
    staticSize?: number,
  ): Promise<InferenceSession> => {
    const session = await InferenceSession.create(createModel(staticSize), {
      executionProviders: [{ name: 'webgpu' }],
      enableGraphCapture: true,
      extra: { session: { disable_cpu_ep_fallback: '1' } },
      ...options,
    });
    sessions.push(session);
    device = (await env.webgpu.device) as GPUDevice;
    return session;
  };

  const createBuffer = (n: number): GPUBuffer => {
    const buffer = device!.createBuffer({
      size: n * Float32Array.BYTES_PER_ELEMENT,
      // eslint-disable-next-line no-bitwise
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    buffers.push(buffer);
    return buffer;
  };

  const gpuTensor = (buffer: GPUBuffer, n: number): Tensor =>
    Tensor.fromGpuBuffer(buffer, { dataType: 'float32', dims: [n] });

  const writeInput = (buffer: GPUBuffer, base: number, n: number): number[] => {
    const values = Array.from({ length: n }, (_, i) => base * 10 + i + 1);
    device!.queue.writeBuffer(buffer, 0, new Float32Array(values));
    return values;
  };

  const readBuffer = async (buffer: GPUBuffer, n: number): Promise<number[]> => {
    const byteLength = n * Float32Array.BYTES_PER_ELEMENT;
    const staging = device!.createBuffer({
      size: byteLength,
      // eslint-disable-next-line no-bitwise
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const encoder = device!.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, 0, staging, 0, byteLength);
      device!.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      return Array.from(new Float32Array(staging.getMappedRange().slice(0)));
    } finally {
      staging.destroy();
    }
  };

  const runOptions = (graphId?: string | number, tag?: string): InferenceSession.RunOptions => ({
    ...(tag !== undefined ? { tag } : {}),
    ...(graphId !== undefined ? { extra: { gpu_graph_id: graphId } } : {}),
  });

  const expectY = (input: readonly number[], actual: readonly number[]) => {
    expect(actual).to.deep.equal(input.map((v) => 2 * v + 1));
  };

  const expectZ = (input: readonly number[], actual: readonly number[]) => {
    expect(actual).to.deep.equal(input.map((v) => v * v));
  };

  const expectNoLeftoverBufferMetadata = (...gpuBuffers: GPUBuffer[]) => {
    if (!BUILD_DEFS.DISABLE_WEBGPU) {
      for (const buffer of gpuBuffers) {
        const metadataSymbols = Object.getOwnPropertySymbols(buffer).filter(
          (s) => s.description === 'gpuBufferMetadata',
        );
        expect(metadataSymbols).to.deep.equal([]);
      }
    }
  };

  const expectRejection = async (promise: Promise<unknown>): Promise<string> => {
    try {
      await promise;
    } catch (e) {
      return e instanceof Error ? e.message : String(e);
    }
    throw new Error('expected run() to be rejected');
  };

  it('replays repeatedly with pre-allocated GPUBuffer outputs across runs, tags, and interleaved sessions', async () => {
    const session = await createSession({}, 4);
    const [x, y, z] = [createBuffer(4), createBuffer(4), createBuffer(4)];

    const runAndCheck = async (step: number, options?: InferenceSession.RunOptions) => {
      const values = writeInput(x, step, 4);
      const yTensor = gpuTensor(y, 4);
      const zTensor = gpuTensor(z, 4);
      const results = await session.run({ x: gpuTensor(x, 4) }, { y: yTensor, z: zTensor }, options);
      expect(results.y).to.equal(yTensor);
      expect(results.z).to.equal(zTensor);
      expectNoLeftoverBufferMetadata(x, y, z);
      expectY(values, await readBuffer(y, 4));
      expectZ(values, await readBuffer(z, 4));
    };

    // Run 1: capture default graph
    await runAndCheck(0);
    // Interleave creating another session (shifts WASM heap allocations as in issue #34419)
    await createSession({ enableGraphCapture: false }, 4);
    // Run 2: must not throw TypeError in webgpuRegisterBuffer on a released handle
    await runAndCheck(1);
    // Run 3: replay with run-option tag allocation (shifts WASM heap allocations)
    await runAndCheck(2, runOptions(undefined, 'x'.repeat(48)));
    // Run 4: plain replay
    await runAndCheck(3);
  });

  it('replays repeatedly with ORT-allocated outputs', async () => {
    const session = await createSession({}, 4);
    const x = createBuffer(4);

    for (let step = 0; step < 4; step++) {
      const values = writeInput(x, step, 4);
      const results = await session.run({ x: gpuTensor(x, 4) });
      try {
        expectNoLeftoverBufferMetadata(x);
        expectY(values, Array.from((await results.y.getData()) as Float32Array));
        expectZ(values, Array.from((await results.z.getData()) as Float32Array));
      } finally {
        results.y.dispose();
        results.z.dispose();
      }
    }
  });

  it('preserves output mapping when fetch array order changes on subsequent runs', async () => {
    const session = await createSession({}, 4);
    const x = createBuffer(4);

    // Run 1 binds outputs in order ['y', 'z'].
    const values1 = writeInput(x, 0, 4);
    const res1 = await session.run({ x: gpuTensor(x, 4) }, ['y', 'z']);
    try {
      expectNoLeftoverBufferMetadata(x);
      expectY(values1, Array.from((await res1.y.getData()) as Float32Array));
      expectZ(values1, Array.from((await res1.z.getData()) as Float32Array));
    } finally {
      res1.y.dispose();
      res1.z.dispose();
    }

    // Run 2 requests the same outputs in reversed array order ['z', 'y'].
    const values2 = writeInput(x, 1, 4);
    const res2 = await session.run({ x: gpuTensor(x, 4) }, ['z', 'y']);
    try {
      expectNoLeftoverBufferMetadata(x);
      expectY(values2, Array.from((await res2.y.getData()) as Float32Array));
      expectZ(values2, Array.from((await res2.z.getData()) as Float32Array));
    } finally {
      res2.y.dispose();
      res2.z.dispose();
    }
  });

  it('replays repeatedly with mixed pre-allocated and ORT-allocated outputs', async () => {
    const session = await createSession({}, 4);
    const [x, y, otherY] = [createBuffer(4), createBuffer(4), createBuffer(4)];

    const runStep = async (step: number) => {
      const values = writeInput(x, step, 4);
      const yTensor = gpuTensor(y, 4);
      const res = await session.run({ x: gpuTensor(x, 4) }, { y: yTensor, z: null });
      try {
        expect(res.y).to.equal(yTensor);
        expectNoLeftoverBufferMetadata(x, y);
        expectY(values, await readBuffer(y, 4));
        expectZ(values, Array.from((await res.z.getData()) as Float32Array));
      } finally {
        res.z.dispose();
      }
    };

    for (let step = 0; step < 3; step++) {
      if (step === 1) {
        await createSession({ enableGraphCapture: false }, 4);
      }
      await runStep(step);
    }

    // A different buffer for the pre-allocated output is rejected; the ORT-allocated output does not matter.
    const msg = await expectRejection(session.run({ x: gpuTensor(x, 4) }, { y: gpuTensor(otherY, 4), z: null }));
    expect(msg).to.contain('"y"').and.contain('same GPUBuffer');
    expectNoLeftoverBufferMetadata(x, otherY);
    await runStep(3);
  });

  it('rejects changing output set or allocation mode while keeping the captured graph working', async () => {
    const session = await createSession({}, 4);
    const [x, y, z] = [createBuffer(4), createBuffer(4), createBuffer(4)];

    const values0 = writeInput(x, 0, 4);
    const res0 = await session.run({ x: gpuTensor(x, 4) });
    try {
      expectY(values0, Array.from((await res0.y.getData()) as Float32Array));
      expectZ(values0, Array.from((await res0.z.getData()) as Float32Array));
    } finally {
      res0.y.dispose();
      res0.z.dispose();
    }

    // Switching from ORT-allocated (y, z) to pre-allocated (y, z) must fail cleanly.
    const switchMsg = await expectRejection(
      session.run({ x: gpuTensor(x, 4) }, { y: gpuTensor(y, 4), z: gpuTensor(z, 4) }),
    );
    expect(switchMsg).to.contain('every run must request the same outputs').and.contain('(y, z)');
    expectNoLeftoverBufferMetadata(x, y, z);

    // Requesting a subset of outputs must also fail cleanly.
    const subsetMsg = await expectRejection(session.run({ x: gpuTensor(x, 4) }, ['y']));
    expect(subsetMsg).to.contain('every run must request the same outputs');
    expectNoLeftoverBufferMetadata(x);

    // Captured graph must still replay cleanly with the original output configuration.
    const values1 = writeInput(x, 1, 4);
    const res1 = await session.run({ x: gpuTensor(x, 4) });
    try {
      expectNoLeftoverBufferMetadata(x);
      expectY(values1, Array.from((await res1.y.getData()) as Float32Array));
      expectZ(values1, Array.from((await res1.z.getData()) as Float32Array));
    } finally {
      res1.y.dispose();
      res1.z.dispose();
    }
  });

  it('rejects a different pre-allocated output GPUBuffer for a captured graph and keeps the graph working', async () => {
    const session = await createSession({}, 4);
    const [x, y, z, otherY, otherZ] = Array.from({ length: 5 }, () => createBuffer(4));

    const runAndCheck = async (step: number, options?: InferenceSession.RunOptions) => {
      const values = writeInput(x, step, 4);
      await session.run({ x: gpuTensor(x, 4) }, { y: gpuTensor(y, 4), z: gpuTensor(z, 4) }, options);
      expectNoLeftoverBufferMetadata(x, y, z);
      expectY(values, await readBuffer(y, 4));
      expectZ(values, await readBuffer(z, 4));
    };

    // Run 1 captures the graph (any warm-up runs ORT needs happen internally) and run 2 replays it.
    await runAndCheck(0);
    await runAndCheck(1);

    // Same output name, allocation mode, shape and type, but a different GPUBuffer: the captured graph keeps writing to
    // `y` and `z`, so returning the other buffer would hand back a buffer that is never written. `gpu_graph_id`
    // defaults to 0.
    const swaps: Array<{ name: string; y: GPUBuffer; z: GPUBuffer }> = [
      { name: 'y', y: otherY, z },
      { name: 'z', y, z: otherZ },
    ];
    for (const options of [undefined, runOptions('0')]) {
      for (const swap of swaps) {
        // With a new input, executing or replaying the graph would change `y` and `z`.
        writeInput(x, 2, 4);
        const [yBefore, zBefore] = [await readBuffer(y, 4), await readBuffer(z, 4)];

        const msg = await expectRejection(
          session.run({ x: gpuTensor(x, 4) }, { y: gpuTensor(swap.y, 4), z: gpuTensor(swap.z, 4) }, options),
        );
        expect(msg).to.contain(`"${swap.name}"`).and.contain('same GPUBuffer');
        expectNoLeftoverBufferMetadata(x, swap.y, swap.z);

        // Nothing ran: the captured outputs are untouched and the other buffers were never written.
        expect(await readBuffer(y, 4)).to.deep.equal(yBefore);
        expect(await readBuffer(z, 4)).to.deep.equal(zBefore);
        expect(await readBuffer(otherY, 4)).to.deep.equal([0, 0, 0, 0]);
        expect(await readBuffer(otherZ, 4)).to.deep.equal([0, 0, 0, 0]);
      }
    }

    // The captured graph still replays into the original buffers after the rejections.
    await runAndCheck(3);
    await runAndCheck(4, runOptions('0'));
  });

  it('does not pin pre-allocated output buffers when graph capture is disabled', async () => {
    const session = await createSession({ enableGraphCapture: false, preferredOutputLocation: 'gpu-buffer' }, 4);
    const [x, y1, z1, y2, z2] = Array.from({ length: 5 }, () => createBuffer(4));

    const steps: Array<[y: GPUBuffer, z: GPUBuffer]> = [
      [y1, z1],
      [y2, z2],
      [y1, z2],
    ];
    for (const [step, [y, z]] of steps.entries()) {
      const values = writeInput(x, step, 4);
      await session.run({ x: gpuTensor(x, 4) }, { y: gpuTensor(y, 4), z: gpuTensor(z, 4) });
      expectNoLeftoverBufferMetadata(x, y, z);
      expectY(values, await readBuffer(y, 4));
      expectZ(values, await readBuffer(z, 4));
    }
  });

  if (!BUILD_DEFS.DISABLE_WEBGPU) {
    it('pins output buffers per graph ID but not for other graph IDs or uncaptured runs', async () => {
      const session = await createSession({}, 4);
      const [x, y1, z1, y2, z2, y3, z3] = Array.from({ length: 7 }, () => createBuffer(4));
      const snapshotOutputs = async () =>
        Promise.all([y1, z1, y2, z2, y3, z3].map(async (buffer) => readBuffer(buffer, 4)));

      const run = async (step: number, graphId: string, y: GPUBuffer, z: GPUBuffer) => {
        const values = writeInput(x, step, 4);
        await session.run({ x: gpuTensor(x, 4) }, { y: gpuTensor(y, 4), z: gpuTensor(z, 4) }, runOptions(graphId));
        expectNoLeftoverBufferMetadata(x, y, z);
        expectY(values, await readBuffer(y, 4));
        expectZ(values, await readBuffer(z, 4));
      };

      await run(0, '1', y1, z1); // captures graph 1 against (y1, z1)
      await run(1, '2', y2, z2); // captures graph 2 against different buffers
      await run(2, '-1', y3, z3); // uncaptured runs may use any buffers
      await run(3, '-1', y1, z2);
      await run(4, '1', y1, z1); // replays
      await run(5, '2', y2, z2);

      // Each captured graph is bound to its own buffers. "01" and 1 are other spellings of graph ID 1.
      const cases: Array<[graphId: string | number, y: GPUBuffer, z: GPUBuffer]> = [
        ['1', y2, z1],
        ['1', y1, z3],
        ['01', y3, z1],
        [1, y3, z1],
        ['2', y2, z1],
      ];
      for (const [graphId, y, z] of cases) {
        // With a new input, executing or replaying any graph would change some of the outputs.
        writeInput(x, 100, 4);
        const before = await snapshotOutputs();

        const msg = await expectRejection(
          session.run({ x: gpuTensor(x, 4) }, { y: gpuTensor(y, 4), z: gpuTensor(z, 4) }, runOptions(graphId)),
        );
        expect(msg).to.contain('same GPUBuffer');
        expectNoLeftoverBufferMetadata(x, y, z);
        expect(await snapshotOutputs()).to.deep.equal(before);
      }

      // Both graphs and uncaptured runs keep working after the rejections.
      await run(6, '1', y1, z1);
      await run(7, '2', y2, z2);
      await run(8, '-1', y3, z3);
    });
  }

  it('recovers cleanly when the first run fails before capturing', async () => {
    const session = await createSession({}, 4);
    const [x, y, z, freshZ] = [createBuffer(4), createBuffer(4), createBuffer(4), createBuffer(4)];

    // Fail during prepareInputOutputTensor (CPU input with pre-allocated GPU outputs):
    // must surface the real error rather than masking it with "Buffer is not registered".
    const cpuInputMsg = await expectRejection(
      session.run(
        { x: new Tensor('float32', new Float32Array([1, 2, 3, 4]), [4]) },
        { y: gpuTensor(y, 4), z: gpuTensor(z, 4) },
      ),
    );
    expect(cpuInputMsg).to.contain('External buffer must be provided');
    expectNoLeftoverBufferMetadata(y, z);

    // Fail during execution (wrong input shape for static [4] model) while requesting only ['y'].
    const wrongShapeBuf = createBuffer(2);
    const shapeMsg = await expectRejection(session.run({ x: gpuTensor(wrongShapeBuf, 2) }, ['y']));
    expect(shapeMsg).to.not.contain('Buffer is not registered');
    expectNoLeftoverBufferMetadata(wrongShapeBuf);

    // Subsequent valid run requesting a disjoint pre-allocated output { z } must succeed: proves the failed first run
    // cleared its bound output ('y'), did not lock graphCaptureOutputs, and did not pin the failed attempt's buffers
    // (`z`) to the graph, so a different buffer (`freshZ`) is accepted for the run that captures it.
    for (let step = 0; step < 2; step++) {
      const values = writeInput(x, step, 4);
      await session.run({ x: gpuTensor(x, 4) }, { z: gpuTensor(freshZ, 4) });
      expectNoLeftoverBufferMetadata(x, freshZ);
      expectZ(values, await readBuffer(freshZ, 4));
    }
  });

  it('recovers cleanly when an uncaptured IO-binding run fails', async () => {
    const session = await createSession({ enableGraphCapture: false, preferredOutputLocation: 'gpu-buffer' }, 4);
    const [x, wrongShapeBuf] = [createBuffer(4), createBuffer(2)];

    await expectRejection(session.run({ x: gpuTensor(wrongShapeBuf, 2) }, ['y']));
    expectNoLeftoverBufferMetadata(wrongShapeBuf);

    // Requesting a disjoint output ['z'] proves the failed run cleared its bound output ('y').
    const values = writeInput(x, 0, 4);
    const results = await session.run({ x: gpuTensor(x, 4) }, ['z']);
    try {
      expectNoLeftoverBufferMetadata(x);
      expectZ(values, Array.from((await results.z.getData()) as Float32Array));
    } finally {
      results.z.dispose();
    }
  });

  if (!BUILD_DEFS.DISABLE_WEBGPU) {
    it('enables WebGPU EP graph capture when executionProviders uses the string shorthand', async () => {
      const session = await createSession({ executionProviders: ['webgpu'] }, 4);
      const [x, otherX, y, z] = [createBuffer(4), createBuffer(4), createBuffer(4), createBuffer(4)];

      // Run 1 captures the default graph against (x -> y, z).
      const values0 = writeInput(x, 0, 4);
      await session.run({ x: gpuTensor(x, 4) }, { y: gpuTensor(y, 4), z: gpuTensor(z, 4) });
      expectNoLeftoverBufferMetadata(x, y, z);
      expectY(values0, await readBuffer(y, 4));
      expectZ(values0, await readBuffer(z, 4));

      // Verify graph capture is genuinely active on the native EP: update `x` in place while passing a different
      // zero-filled input buffer. A captured graph replays against the captured `x`, whereas an uncaptured session
      // would execute kernels against `otherX` and write y = 1, z = 0.
      const values1 = writeInput(x, 1, 4);
      device!.queue.writeBuffer(otherX, 0, new Float32Array(4));
      await session.run({ x: gpuTensor(otherX, 4) }, { y: gpuTensor(y, 4), z: gpuTensor(z, 4) });
      expectNoLeftoverBufferMetadata(otherX, y, z);
      expectY(values1, await readBuffer(y, 4));
      expectZ(values1, await readBuffer(z, 4));

      // Normal replay with the original buffers continues to work.
      const values2 = writeInput(x, 2, 4);
      await session.run({ x: gpuTensor(x, 4) }, { y: gpuTensor(y, 4), z: gpuTensor(z, 4) });
      expectNoLeftoverBufferMetadata(x, y, z);
      expectY(values2, await readBuffer(y, 4));
      expectZ(values2, await readBuffer(z, 4));
    });

    it('mixes uncaptured runs with a captured graph and replays multiple graph IDs', async () => {
      const session = await createSession();
      const [x8, y8, z8, x4, y4, z4] = [
        createBuffer(8),
        createBuffer(8),
        createBuffer(8),
        createBuffer(4),
        createBuffer(4),
        createBuffer(4),
      ];

      const runPreallocated = async (
        step: number,
        graphId: string,
        x: GPUBuffer,
        y: GPUBuffer,
        z: GPUBuffer,
        n: number,
      ) => {
        const values = writeInput(x, step, n);
        await session.run({ x: gpuTensor(x, n) }, { y: gpuTensor(y, n), z: gpuTensor(z, n) }, runOptions(graphId));
        expectNoLeftoverBufferMetadata(x, y, z);
        expectY(values, await readBuffer(y, n));
        expectZ(values, await readBuffer(z, n));
      };

      await runPreallocated(0, '-1', x8, y8, z8, 8); // uncaptured
      await runPreallocated(1, '1', x4, y4, z4, 4); // capture graph 1
      await runPreallocated(2, '2', x8, y8, z8, 8); // capture graph 2
      await runPreallocated(3, '1', x4, y4, z4, 4); // replay graph 1
      await runPreallocated(4, '2', x8, y8, z8, 8); // replay graph 2
      await runPreallocated(5, '-1', x8, y8, z8, 8); // uncaptured again
    });
  }
});
