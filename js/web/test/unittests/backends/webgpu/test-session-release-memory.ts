// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import { expect } from 'chai';
import { env, InferenceSession, Tensor } from 'onnxruntime-common';

import { onnx } from '../../../../lib/onnxjs/ort-schema/protobuf/onnx';

// Each weight below is 4 MiB, far more than the intermediate buffers a run leaves in the shared caches.
const WEIGHT_ELEMENTS = 1024 * 1024;
const WEIGHT_BYTES = WEIGHT_ELEMENTS * Float32Array.BYTES_PER_ELEMENT;
const weightValue = (i: number) => (i % 7) - 3;

const floatInfo = (name: string, dims: number[]): onnx.IValueInfoProto => ({
  name,
  type: {
    tensorType: { elemType: onnx.TensorProto.DataType.FLOAT, shape: { dim: dims.map((dimValue) => ({ dimValue })) } },
  },
});

const createModel = (
  name: string,
  inputDims: number[],
  outputDims: number[],
  initializer: onnx.ITensorProto,
  node: onnx.INodeProto,
): Uint8Array =>
  onnx.ModelProto.encode(
    onnx.ModelProto.create({
      irVersion: 9,
      opsetImport: [{ domain: '', version: 17 }],
      graph: {
        name,
        input: [floatInfo('x', inputDims)],
        output: [floatInfo('y', outputDims)],
        initializer: [initializer],
        node: [node],
      },
    }),
  )
    .finish()
    .slice();

const createWeight = (dims: number[]): onnx.ITensorProto => {
  const data = new Float32Array(WEIGHT_ELEMENTS);
  for (let i = 0; i < data.length; i++) {
    data[i] = weightValue(i);
  }
  return { name: 'w', dataType: onnx.TensorProto.DataType.FLOAT, dims, rawData: new Uint8Array(data.buffer) };
};

interface TestModel {
  name: string;
  model: Uint8Array;
  inputDims: number[];
  // The first output element when the input is all ones.
  expected: number;
}

const K = 1024;
const N = 1024;
const C = 256;
const KERNEL = 4;

// y = x * w with x [1, K] and w [K, N]. MatMul has no PrePack, so its weight is only freed at session release.
const matMul: TestModel = {
  name: 'MatMul',
  model: createModel('matmul', [1, K], [1, N], createWeight([K, N]), {
    opType: 'MatMul',
    input: ['x', 'w'],
    output: ['y'],
  }),
  inputDims: [1, K],
  expected: Array.from({ length: K }, (_, i) => weightValue(i * N)).reduce((a, b) => a + b, 0),
};

// A 4x4 Conv over a 4x4 input, so Conv prepacks its weight and frees the original.
const conv: TestModel = {
  name: 'Conv',
  model: createModel('conv', [1, C, KERNEL, KERNEL], [1, C, 1, 1], createWeight([C, C, KERNEL, KERNEL]), {
    opType: 'Conv',
    input: ['x', 'w'],
    output: ['y'],
  }),
  inputDims: [1, C, KERNEL, KERNEL],
  expected: Array.from({ length: C * KERNEL * KERNEL }, (_, i) => weightValue(i)).reduce((a, b) => a + b, 0),
};

// y = x + c over float32 [4]. It stays alive so that the WebGPU context outlives the other sessions.
const resident = createModel(
  'resident',
  [4],
  [4],
  { name: 'c', dataType: onnx.TensorProto.DataType.FLOAT, dims: [4], floatData: [1, 2, 3, 4] },
  { opType: 'Add', input: ['x', 'c'], output: ['y'] },
);

describe('WebGPU session release frees GPU memory', () => {
  const options: InferenceSession.SessionOptions = {
    executionProviders: [{ name: 'webgpu' }],
    extra: { session: { disable_cpu_ep_fallback: '1' } },
  };
  // Bytes of every GPU buffer created during the current test that has not been destroyed yet.
  const live = new Map<GPUBuffer, number>();
  const errors: string[] = [];
  const onError = (event: Event) => errors.push((event as GPUUncapturedErrorEvent).error.message);
  let device: GPUDevice | undefined;
  let originalDestroy: GPUBuffer['destroy'] | undefined;
  let residentSession: InferenceSession | undefined;

  const liveBytes = () => {
    let total = 0;
    for (const size of live.values()) {
      total += size;
    }
    return total;
  };

  const runResident = async () => {
    const { y } = await residentSession!.run({ x: new Tensor('float32', new Float32Array([1, 1, 1, 1]), [4]) });
    expect(Array.from(y.data as Float32Array)).to.deep.equal([2, 3, 4, 5]);
  };

  before(async function (this: Mocha.Context) {
    if (env.wasm.proxy || !(await navigator.gpu?.requestAdapter())) {
      this.skip();
    }
    residentSession = await InferenceSession.create(resident, options);
    await runResident();

    device = (await env.webgpu.device) as GPUDevice;
    device.addEventListener('uncapturederror', onError);
    const createBuffer = device.createBuffer.bind(device);
    device.createBuffer = (descriptor: GPUBufferDescriptor) => {
      const buffer = createBuffer(descriptor);
      live.set(buffer, descriptor.size);
      return buffer;
    };
    originalDestroy = GPUBuffer.prototype.destroy;
    const destroy = originalDestroy;
    GPUBuffer.prototype.destroy = function (this: GPUBuffer) {
      live.delete(this);
      return destroy.call(this);
    };
  });

  after(async function () {
    if (device) {
      // Remove the instance override so that the prototype method is used again.
      delete (device as Partial<GPUDevice>).createBuffer;
      device.removeEventListener('uncapturederror', onError);
    }
    if (originalDestroy) {
      GPUBuffer.prototype.destroy = originalDestroy;
    }
    await residentSession?.release();
  });

  beforeEach(() => {
    live.clear();
    errors.length = 0;
  });

  for (const testModel of [matMul, conv]) {
    it(`returns the ${testModel.name} weights of a released session while another session is alive`, async () => {
      const x = new Float32Array(testModel.inputDims.reduce((a, b) => a * b, 1)).fill(1);
      for (let cycle = 0; cycle < 3; cycle++) {
        const session = await InferenceSession.create(testModel.model, options);
        try {
          const { y } = await session.run({ x: new Tensor('float32', x, testModel.inputDims) });
          expect((y.data as Float32Array)[0]).to.equal(testModel.expected);
          // One copy of the weights: Conv frees its original weight once it is prepacked.
          expect(liveBytes(), 'live GPU bytes while the session is alive')
            .to.be.at.least(WEIGHT_BYTES)
            .and.below(2 * WEIGHT_BYTES);
        } finally {
          await session.release();
        }
        // Intermediate buffers may stay in the shared reuse caches, but no copy of the weights may remain.
        expect(liveBytes(), `live GPU bytes after releasing session ${cycle}`).to.be.lessThan(WEIGHT_BYTES);
      }
      await runResident();
      expect(errors).to.deep.equal([]);
    });
  }
});
