// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import { expect } from 'chai';
import { InferenceSession, Tensor, env } from 'onnxruntime-common';

import { onnx } from '../../../../lib/onnxjs/ort-schema/protobuf/onnx';
import { Test } from '../../../test-types';

// Exercises WebNN backend initialization (`jsepInit('webnn', ...)` or native `webnnInit(...)`), session creation,
// inference and recovery from rejected WebNN promises. CPU fallback is disabled where it would let a test pass without
// the WebNN EP. They run only when WebNN is selected with `-b=webnn` and proxy mode is off, and fail if WebNN is
// selected but unavailable.

const testConfig = require('../../../testdata-config.json') as Test.Config;

const dims = [2, 2];
const a = new Float32Array([1, 2, 3, 4]);
const b = new Float32Array([10, 20, 30, 40]);
const expected = [11, 22, 33, 44];

function createModel(node: onnx.INodeProto, inputs: string[], outputs: string[]): Uint8Array {
  const valueInfo = (name: string) => ({
    name,
    type: {
      tensorType: {
        elemType: onnx.TensorProto.DataType.FLOAT,
        shape: { dim: dims.map((dimValue) => ({ dimValue })) },
      },
    },
  });
  const model = onnx.ModelProto.create({
    irVersion: 8,
    opsetImport: [{ domain: '', version: 13 }],
    graph: { name: 'webnn_test', node: [node], input: inputs.map(valueInfo), output: outputs.map(valueInfo) },
  });
  // Proxy mode transfers this buffer; keep protobufjs's shared allocation pool attached.
  return onnx.ModelProto.encode(model).finish().slice();
}

const createAddModel = () => createModel({ opType: 'Add', input: ['a', 'b'], output: ['y'] }, ['a', 'b'], ['y']);

// The WebNN EP does not support Hardmax, so this model runs entirely on CPU. It reuses the Add model's tensor names.
const createCpuOnlyModel = () => createModel({ opType: 'Hardmax', input: ['a'], output: ['y'] }, ['a'], ['y']);

async function createMLTensorInput(context: MLContext, data: Float32Array): Promise<Tensor> {
  const mlTensor = await context.createTensor({
    dataType: 'float32',
    shape: dims,
    usage: undefined,
    writable: true,
  });
  context.writeTensor(mlTensor, data);
  return Tensor.fromMLTensor(mlTensor, { dataType: 'float32', dims, dispose: () => mlTensor.destroy() });
}

async function expectRejection(promise: Promise<unknown>, message: string): Promise<void> {
  let error: unknown;
  try {
    await promise;
  } catch (e) {
    error = e;
  }
  if (!(error instanceof Error)) {
    expect.fail(`Expected a rejection with an Error, but got: ${error}`);
  }
  expect(error.message).to.include(message);
}

const noCpuFallback: InferenceSession.SessionOptions['extra'] = { session: { disable_cpu_ep_fallback: '1' } };

describe('#UnitTest# - webnn - session initialization and inference', function () {
  // A hanging regression is ended by the Mocha timeout without running the test's own cleanup, so `afterEach` also
  // restores patched WebNN methods to keep them from leaking into later tests.
  const restorers: Array<() => void> = [];
  const restorePatches = () =>
    restorers
      .splice(0)
      .reverse()
      .forEach((restore) => restore());
  const patch = <T extends object, K extends keyof T>(target: T, key: K, value: T[K]) => {
    const original = target[key];
    restorers.push(() => {
      target[key] = original;
    });
    target[key] = value;
  };
  afterEach(restorePatches);

  const createWithFailingBuild = async (options: InferenceSession.SessionOptions) => {
    // `MLGraphBuilder` is declared only as an interface, so access the constructor through `globalThis`.
    const builderPrototype = (globalThis as unknown as { MLGraphBuilder: { prototype: MLGraphBuilder } }).MLGraphBuilder
      .prototype;
    patch(builderPrototype, 'build', async () => {
      throw new DOMException('simulated build failure', 'OperationError');
    });
    try {
      await expectRejection(
        InferenceSession.create(createAddModel(), options).then(async (session) => session.release()),
        'Failed to build WebNN graph: OperationError: simulated build failure',
      );
    } finally {
      restorePatches();
    }
  };

  before(function (this: Mocha.Context) {
    // Proxy mode does not support MLTensor IO binding or `preferredOutputLocation`.
    if (!testConfig.backends.includes('webnn') || env.wasm.proxy) {
      this.skip();
    }
    if (typeof navigator === 'undefined' || !navigator.ml) {
      throw new Error('WebNN was selected, but navigator.ml is not available.');
    }
  });

  it('runs a model with an ORT-created WebNN context', async () => {
    const session = await InferenceSession.create(createAddModel(), {
      executionProviders: [{ name: 'webnn', deviceType: 'cpu' }],
      extra: noCpuFallback,
    });
    try {
      const { y } = await session.run({ a: new Tensor('float32', a, dims), b: new Tensor('float32', b, dims) });
      expect(y.location).to.equal('cpu');
      expect(y.dims).to.deep.equal(dims);
      expect(Array.from(y.data as Float32Array)).to.deep.equal(expected);
    } finally {
      await session.release();
    }
  });

  it('runs a model with an application MLContext and MLTensor inputs and outputs', async () => {
    const context = await navigator.ml.createContext({ deviceType: 'cpu' });
    const session = await InferenceSession.create(createAddModel(), {
      executionProviders: [{ name: 'webnn', context }],
      preferredOutputLocation: 'ml-tensor',
      extra: noCpuFallback,
    });
    const inputA = await createMLTensorInput(context, a);
    const inputB = await createMLTensorInput(context, b);
    try {
      const { y } = await session.run({ a: inputA, b: inputB });
      try {
        expect(y.location).to.equal('ml-tensor');
        expect(y.dims).to.deep.equal(dims);
        expect(Array.from((await y.getData()) as Float32Array)).to.deep.equal(expected);
      } finally {
        y.dispose();
      }
    } finally {
      inputA.dispose();
      inputB.dispose();
      await session.release();
    }
  });

  it('rejects session creation when MLGraphBuilder.build() rejects and keeps existing sessions usable', async () => {
    const options: InferenceSession.SessionOptions = {
      executionProviders: [{ name: 'webnn', deviceType: 'cpu' }],
      extra: noCpuFallback,
    };
    const session = await InferenceSession.create(createAddModel(), options);
    try {
      await createWithFailingBuild(options);

      const { y } = await session.run({ a: new Tensor('float32', a, dims), b: new Tensor('float32', b, dims) });
      expect(Array.from(y.data as Float32Array)).to.deep.equal(expected);
    } finally {
      await session.release();
    }
  });

  it('does not attribute the graph inputs and outputs of a failed session to the next session', async () => {
    await createWithFailingBuild({ executionProviders: [{ name: 'webnn', deviceType: 'cpu' }], extra: noCpuFallback });

    const context = await navigator.ml.createContext({ deviceType: 'cpu' });
    const createTensor = context.createTensor.bind(context);
    let createTensorCalls = 0;
    patch(context, 'createTensor', async (descriptor: MLTensorDescriptor) => {
      createTensorCalls++;
      return createTensor(descriptor);
    });
    const session = await InferenceSession.create(createCpuOnlyModel(), {
      executionProviders: [{ name: 'webnn', context }],
    });
    try {
      const { y } = await session.run({ a: new Tensor('float32', a, dims) });
      expect(Array.from(y.data as Float32Array)).to.deep.equal([0, 1, 0, 1]);
      // Graph inputs or outputs left over from the failed session would move the CPU-only `a` or `y` into MLTensors.
      expect(createTensorCalls).to.equal(0);
    } finally {
      await session.release();
    }
  });

  it('rejects run() when an MLTensor cannot be created and recovers on the next run', async () => {
    const context = await navigator.ml.createContext({ deviceType: 'cpu' });
    const session = await InferenceSession.create(createAddModel(), {
      executionProviders: [{ name: 'webnn', context }],
      preferredOutputLocation: 'ml-tensor',
      extra: noCpuFallback,
    });
    const inputA = await createMLTensorInput(context, a);
    const inputB = await createMLTensorInput(context, b);
    try {
      // The inputs already have MLTensors, so the output MLTensor is the first one created, by the WebNN EP.
      patch(context, 'createTensor', async () => {
        throw new DOMException('simulated createTensor failure', 'OperationError');
      });
      await expectRejection(
        session.run({ a: inputA, b: inputB }).then(({ y }) => y.dispose()),
        'Failed to create MLTensors for WebNN graph inputs and outputs: OperationError: simulated createTensor failure',
      );
      restorePatches();

      const { y } = await session.run({ a: inputA, b: inputB });
      try {
        expect(Array.from((await y.getData()) as Float32Array)).to.deep.equal(expected);
      } finally {
        y.dispose();
      }
    } finally {
      inputA.dispose();
      inputB.dispose();
      await session.release();
    }
  });
});
