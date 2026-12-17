// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import assert from 'assert';
import { createCipheriv, createDecipheriv, randomBytes } from 'crypto';
import { readFileSync } from 'fs';
import * as path from 'path';
import { InferenceSession, registerBackend, Tensor } from 'onnxruntime-common';

import { onnxruntimeBackend } from '../../../lib/backend';
import { binding, initOrt } from '../../../lib/binding';

const pluginPath = process.env.ORT_ENCRYPTION_PLUGIN_LIBRARY;
const contextName = 'mul.ctx';

describe('Encrypted external EPContext inference', () => {
  it('loads an encrypted compiled fixture through the public read callback', async function () {
    if (!pluginPath) {
      // eslint-disable-next-line no-invalid-this
      this.skip();
    }
    // eslint-disable-next-line no-invalid-this
    this.timeout(60000);
    // eslint-disable-next-line no-underscore-dangle
    const register = binding.__testRegisterEpContextPlugin;
    assert(register, 'Rebuild with ORT_NODEJS_TEST_EP_CONTEXT=ON to run this test.');
    initOrt();
    register(pluginPath);
    registerBackend('example_ep', onnxruntimeBackend, 100);

    // This is an already-compiled external EPContext model, not an input Mul graph.
    const fixture = readFileSync(path.join(__dirname, '../../testdata/encrypted-ep-context-mul.onnx.base64'), 'utf8');
    const compiledModel = Buffer.from(fixture.trim(), 'base64');
    const key = randomBytes(32);
    const encrypt = (plaintext: Buffer, name: string): Buffer => {
      const nonce = randomBytes(12);
      const cipher = createCipheriv('aes-256-gcm', key, nonce);
      cipher.setAAD(Buffer.from(name));
      const ciphertext = Buffer.concat([cipher.update(plaintext), cipher.final()]);
      return Buffer.concat([nonce, cipher.getAuthTag(), ciphertext]);
    };
    const decrypt = (record: Buffer, name: string): Buffer => {
      const decipher = createDecipheriv('aes-256-gcm', key, record.subarray(0, 12));
      decipher.setAuthTag(record.subarray(12, 28));
      decipher.setAAD(Buffer.from(name));
      return Buffer.concat([decipher.update(record.subarray(28)), decipher.final()]);
    };
    const encryptedModel = encrypt(compiledModel, 'compiled.onnx');
    const encryptedContext = encrypt(Buffer.from('ort-test-mul-float32-v1'), contextName);
    const model = decrypt(encryptedModel, 'compiled.onnx');
    let callbackCount = 0;
    const options: InferenceSession.SessionOptions = {
      executionProviders: ['example_ep'],
      extra: { 'ep.example.test_execute_ep_context': '1' },
      epContextDataRead: {
        maxDataSize: 1024,
        callback: (name: string) => {
          callbackCount++;
          assert.strictEqual(name, contextName);
          return decrypt(encryptedContext, name);
        },
      },
    };
    const session = await InferenceSession.create(model, options);
    try {
      assert.strictEqual(callbackCount, 1, 'external context must be loaded through the callback');
      const result = await session.run({
        x: new Tensor('float32', Float32Array.from([1, 2, 3, 4, 5, 6]), [3, 2]),
        y: new Tensor('float32', Float32Array.from([2, -1, 0, 3, 2, 1]), [3, 2]),
      });
      assert(result.z.data instanceof Float32Array);
      assert.deepStrictEqual(Array.from(result.z.data), [2, -2, 0, 12, 10, 6]);
    } finally {
      await session.release();
    }
    await assert.rejects(
      InferenceSession.create(model, {
        ...options,
        epContextDataRead: {
          maxDataSize: 1024,
          callback: () => {
            throw new Error('test callback failure');
          },
        },
      }),
      /test callback failure/,
    );
    assert.strictEqual(callbackCount, 1);
  });
});
