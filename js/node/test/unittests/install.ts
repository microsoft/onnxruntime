// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import https from 'node:https';
import os from 'node:os';
import path from 'node:path';
import { Readable } from 'node:stream';
import { mock } from 'node:test';

const AdmZip = require('adm-zip');
const { installPackages } = require('../../script/install-utils');
const { nuget } = require('../../script/install-metadata-versions');

// Run the postinstall entry point in isolation, stopping before any network or filesystem writes.
const runInstall = (env: NodeJS.ProcessEnv, ...args: string[]) =>
  spawnSync(
    process.execPath,
    [
      '-e',
      `
        require('os').platform = () => 'linux';
        require('os').arch = () => 'x64';
        require('./script/install-utils').installPackages = (packages, manifests, feeds) => {
          const [{ name, versions }] = packages;
          const [{ feed, version }] = versions;
          console.log(JSON.stringify({ name, index: feeds[feed].index, version, files: manifests.map(m => m.pathInPackage) }));
        };
        require('./script/install');
      `,
      '--',
      ...args,
    ],
    { cwd: path.join(__dirname, '../..'), env, encoding: 'utf8' },
  );

describe('Linux x64 CUDA installer', function () {
  // eslint-disable-next-line no-invalid-this
  this.timeout(10000);

  const cuda12 =
    'https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/nuget/v3/index.json';
  const checkInstall = (index: string, env: NodeJS.ProcessEnv, ...args: string[]) => {
    const result = runInstall(env, ...args);
    assert.equal(result.status, 0, result.stderr);
    assert.deepEqual(JSON.parse(result.stdout), {
      name: 'Microsoft.ML.OnnxRuntime.Gpu.Linux',
      index,
      version: nuget[0].version,
      files: ['cuda', 'shared', 'tensorrt'].map((ep) => `runtimes/linux-x64/native/libonnxruntime_providers_${ep}.so`),
    });
  };

  it('keeps the default feed for CUDA 13', () => {
    const index = require('../../script/install-metadata').feeds[nuget[0].feed].index;
    checkInstall(index, { ONNXRUNTIME_NODE_INSTALL: 'true' });
    checkInstall(index, { ONNXRUNTIME_NODE_INSTALL: 'cuda13' });
  });

  it('selects CUDA 12 with the install flag', () => {
    checkInstall(cuda12, {}, '--onnxruntime-node-install=cuda12');
    checkInstall(cuda12, { ONNXRUNTIME_NODE_INSTALL: 'cuda12' });
  });

  it('selects CUDA 12 with the deprecated v12 setting', () => {
    checkInstall(cuda12, { ONNXRUNTIME_NODE_INSTALL_CUDA: 'v12' });
  });

  it('rejects conflicting providers before downloading either package', () => {
    const result = runInstall({ ONNXRUNTIME_NODE_INSTALL: 'cuda12,cuda13' });
    assert.notEqual(result.status, 0);
    assert.match(result.stderr, /cuda12.*cuda13/);
  });

  it('rejects redirects to an insecure URL', async () => {
    const get = mock.method(https, 'get', (_url: string, callback: (response: Readable) => void) => {
      const res = Object.assign(Readable.from([]), {
        statusCode: 303,
        headers: { location: 'http://example.org/blob' },
      });
      setImmediate(callback, res);
      return res;
    });
    try {
      const pkg = { name: 'pkg', versions: [{ feed: 'test', version: '1.0' }] };
      await assert.rejects(installPackages([pkg], [], { test: { type: 'nuget', index: cuda12 } }), /HTTPS/);
      assert.equal(get.mock.callCount(), 1);
    } finally {
      get.mock.restore();
    }
  });

  it('follows the HTTPS redirect from Azure Artifacts before extracting the provider', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ort-install-'));
    const filepath = path.join(dir, 'provider.so');
    const zip = new AdmZip();
    zip.addFile('native/provider.so', Buffer.from('provider'));
    const base = 'https://example.org/flat/';
    const blob = 'https://example.org/blob';
    const responses = new Map([
      [cuda12, { resources: [{ '@type': 'PackageBaseAddress/3.0.0', '@id': base }] }],
      [`${base}pkg/index.json`, { versions: ['1.0'] }],
    ]);
    const get = mock.method(https, 'get', (url: string, callback: (response: Readable) => void) => {
      const redirect = url === `${base}pkg/1.0/pkg.1.0.nupkg`;
      const body = url === blob ? zip.toBuffer() : JSON.stringify(responses.get(url) ?? {});
      const res = Object.assign(Readable.from([body]), {
        statusCode: redirect ? 303 : 200,
        headers: redirect ? { location: blob } : { 'content-type': 'application/json' },
      });
      setImmediate(callback, res);
      return res;
    });
    try {
      const pkg = { name: 'pkg', versions: [{ feed: 'test', version: '1.0' }] };
      await installPackages([pkg], [{ filepath, pathInPackage: 'native/provider.so', packagesInfo: pkg }], {
        test: { type: 'nuget', index: cuda12 },
      });
      assert.equal(fs.readFileSync(filepath, 'utf8'), 'provider');
    } finally {
      get.mock.restore();
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});
