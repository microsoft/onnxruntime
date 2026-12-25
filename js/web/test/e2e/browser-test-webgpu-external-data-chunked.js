// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

'use strict';

// The sizes that webgpuUploadExternalBufferAsync() in onnxruntime/wasm/post-webgpu.js uses.
const UPLOAD_CHUNK_SIZE = 4 * 1024 * 1024;
const UPLOAD_WAIT_SIZE = 64 * 1024 * 1024;

const WEIGHTS_FILE = 'weights.bin';
const FLOAT = 1;
const UINT8 = 2;
const INT64 = 7;

// W0 and W1 are larger together than UPLOAD_WAIT_SIZE, but neither is alone. Their size is not a multiple of the chunk
// size, and element i of W<n> is i + n, which float32 represents exactly.
const COLUMNS = 1024;
const ROWS = 9 * 1024 + 1;
const ELEMENTS = ROWS * COLUMNS;

// A minimal protobuf writer for the model: this test needs more weights than should be checked in.
const varint = (value) => {
  const bytes = [];
  for (; value > 127; value = Math.floor(value / 128)) {
    bytes.push((value % 128) | 128);
  }
  return [...bytes, value];
};
const int = (field, value) => [...varint(field * 8), ...varint(value)];
const bytes = (field, value) => {
  const data = typeof value === 'string' ? [...new TextEncoder().encode(value)] : value.flat();
  return [...varint(field * 8 + 2), ...varint(data.length), ...data];
};
const node = (opType, inputs, output, attributes = {}, domain = '') =>
  bytes(1, [
    ...inputs.map((input) => bytes(1, input)),
    bytes(2, output),
    bytes(4, opType),
    ...Object.entries(attributes).map(([name, value]) => bytes(5, [bytes(1, name), int(3, value), int(20, 2)])),
    bytes(7, domain),
  ]);
const externalInitializer = (name, type, dims, offset, length) =>
  bytes(5, [
    ...dims.map((dim) => int(1, dim)),
    int(2, type),
    bytes(8, name),
    ...Object.entries({ location: WEIGHTS_FILE, offset, length }).map(([key, value]) =>
      bytes(13, [bytes(1, key), bytes(2, String(value))]),
    ),
    int(14, 1),
  ]);
const valueInfo = (field, name, type, dims) =>
  bytes(field, [
    bytes(1, name),
    bytes(2, bytes(1, [int(1, type), bytes(2, dims.map((dim) => bytes(1, int(1, dim))).flat())])),
  ]);

// Creates a model that gathers rows of W0 and W1, and multiplies `x` by a 4-bit matrix whose zero points are 3 bytes
// long, i.e. not a multiple of the 4 bytes that GPUQueue.writeBuffer() needs.
function createModel() {
  const largeSize = ELEMENTS * 4;
  const weights = new Uint8Array(largeSize * 2 + 48 + 12 + 3);
  const initializers = [];
  let offset = 0;
  const addInitializer = (name, type, dims, data) => {
    weights.set(new Uint8Array(data.buffer), offset);
    initializers.push(externalInitializer(name, type, dims, offset, data.byteLength));
    offset += data.byteLength;
  };
  for (let n = 0; n < 2; n++) {
    addInitializer(
      `W${n}`,
      FLOAT,
      [ROWS, COLUMNS],
      Float32Array.from({ length: ELEMENTS }, (_, i) => i + n),
    );
  }
  // Every 4-bit weight is 5 and the zero points are 1, 2 and 3, so the matrix's rows are 4, 3 and 2.
  addInitializer('B', UINT8, [3, 1, 16], new Uint8Array(48).fill(0x55));
  addInitializer('scales', FLOAT, [3], Float32Array.of(1, 1, 1));
  addInitializer('zero_points', UINT8, [3], Uint8Array.of(1, 2, 3));

  const graph = [
    node('Gather', ['W0', 'rows'], 'Y0', { axis: 0 }),
    node('Gather', ['W1', 'rows'], 'Y1', { axis: 0 }),
    node(
      'MatMulNBits',
      ['x', 'B', 'scales', 'zero_points'],
      'Y2',
      { K: 32, N: 3, bits: 4, block_size: 32 },
      'com.microsoft',
    ),
    bytes(2, 'chunked_upload'),
    ...initializers,
    valueInfo(11, 'rows', INT64, [ROWS_TO_CHECK.length]),
    valueInfo(11, 'x', FLOAT, [1, 32]),
    valueInfo(12, 'Y0', FLOAT, [ROWS_TO_CHECK.length, COLUMNS]),
    valueInfo(12, 'Y1', FLOAT, [ROWS_TO_CHECK.length, COLUMNS]),
    valueInfo(12, 'Y2', FLOAT, [1, 3]),
  ];
  const model = [
    int(1, 8),
    bytes(7, graph),
    bytes(8, [bytes(1, ''), int(2, 17)]),
    bytes(8, [bytes(1, 'com.microsoft'), int(2, 1)]),
  ];
  return { model: Uint8Array.from(model.flat()), weights };
}

// The first and last rows, and the rows on both sides of every chunk boundary.
const ROWS_PER_CHUNK = UPLOAD_CHUNK_SIZE / (COLUMNS * 4);
const ROWS_TO_CHECK = [0, ROWS - 1];
for (let row = ROWS_PER_CHUNK; row < ROWS; row += ROWS_PER_CHUNK) {
  ROWS_TO_CHECK.push(row - 1, row);
}

// Only the JSPI build can wait for the queue while it loads weights.
const skipWithoutJspi = () => {
  if (isJspiSupported()) {
    return false;
  }
  // Don't use this.skip(): Karma fails a run whose tests are all skipped.
  console.log('Skipped: WebAssembly JSPI is not supported.');
  return true;
};

const createSessionWithWeights = ({ model, weights }) =>
  ort.InferenceSession.create(model, {
    executionProviders: ['webgpu'],
    externalData: [{ data: weights, path: WEIGHTS_FILE }],
  });

// Creates a session, and records the size of each write and the number of writes before each wait for the queue. Keeps
// the queue "busy" for a while each time the upload waits for it.
async function createSessionAndRecordUploads(data) {
  const writes = [];
  const waits = [];
  let isWaiting = false;
  let writesWhileWaiting = 0;
  const { writeBuffer, onSubmittedWorkDone } = GPUQueue.prototype;
  GPUQueue.prototype.writeBuffer = function (buffer, bufferOffset, data, dataOffset, size) {
    writes.push(size ?? data.byteLength - (dataOffset ?? 0));
    writesWhileWaiting += isWaiting ? 1 : 0;
    return writeBuffer.apply(this, arguments);
  };
  GPUQueue.prototype.onSubmittedWorkDone = async function () {
    waits.push(writes.length);
    isWaiting = true;
    await onSubmittedWorkDone.apply(this, arguments);
    await delay(50);
    isWaiting = false;
  };
  try {
    const session = await createSessionWithWeights(data);
    return { session, writes, waits, writesWhileWaiting };
  } finally {
    Object.assign(GPUQueue.prototype, { writeBuffer, onSubmittedWorkDone });
  }
}

it('Browser E2E testing - WebGPU backend uploads external data in chunks', async function () {
  if (skipWithoutJspi()) {
    return;
  }

  const data = createModel();
  const { session, writes, waits, writesWhileWaiting } = await createSessionAndRecordUploads(data);
  try {
    const sum = (values) => values.reduce((a, b) => a + b, 0);
    // All weights went through writeBuffer(), each padded to 16 bytes, in chunks.
    assert(sum(writes) >= data.weights.byteLength);
    assert(Math.max(...writes) === UPLOAD_CHUNK_SIZE);
    // The upload waited in the middle of W1, once the writes of W0 and W1 added up to UPLOAD_WAIT_SIZE, and wrote
    // nothing more until the queue was done.
    assert(waits.length >= 1);
    assert(writesWhileWaiting === 0);
    let start = 0;
    for (const end of [...waits, writes.length]) {
      assert(sum(writes.slice(start, end)) < UPLOAD_WAIT_SIZE + UPLOAD_CHUNK_SIZE);
      start = end;
    }

    const { Y0, Y1, Y2 } = await session.run({
      rows: new ort.Tensor('int64', BigInt64Array.from(ROWS_TO_CHECK, BigInt), [ROWS_TO_CHECK.length]),
      x: new ort.Tensor('float32', new Float32Array(32).fill(1), [1, 32]),
    });
    for (const [n, output] of [Y0, Y1].entries()) {
      assert(output.data.length === ROWS_TO_CHECK.length * COLUMNS);
      assert(
        output.data.every((value, i) => value === ROWS_TO_CHECK[Math.floor(i / COLUMNS)] * COLUMNS + (i % COLUMNS) + n),
      );
    }
    assert(Y2.data[0] === 32 * 4 && Y2.data[1] === 32 * 3 && Y2.data[2] === 32 * 2);
  } finally {
    await session.release();
  }

  // The next session starts counting from zero, so it waits at the same points.
  const next = await createSessionAndRecordUploads(data);
  await next.session.release();
  assert(next.waits.join() === waits.join());
});

it('Browser E2E testing - WebGPU backend device lost while uploading external data', async function () {
  if (skipWithoutJspi()) {
    return;
  }

  // Lose the device when the upload waits for the queue, and never settle that wait. Safari does this when its GPU
  // process crashes.
  const data = createModel();
  const devices = [];
  let lost = false;
  const { requestDevice } = GPUAdapter.prototype;
  const { onSubmittedWorkDone } = GPUQueue.prototype;
  GPUAdapter.prototype.requestDevice = async function () {
    const device = await requestDevice.apply(this, arguments);
    devices.push(device);
    return device;
  };
  GPUQueue.prototype.onSubmittedWorkDone = function () {
    lost = true;
    devices.forEach((device) => device.destroy());
    return new Promise(() => {});
  };
  try {
    const result = await Promise.race([
      createSessionWithWeights(data).then(
        () => 'resolved',
        (e) => `rejected: ${e.message}`,
      ),
      delay(10000).then(() => 'still pending'),
    ]);
    console.log(`session creation: ${result}`);
    assert(lost);
    assert(result.startsWith('rejected'));
  } finally {
    GPUAdapter.prototype.requestDevice = requestDevice;
    GPUQueue.prototype.onSubmittedWorkDone = onSubmittedWorkDone;
  }
});
