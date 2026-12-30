// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import { spawn } from 'child_process';
import * as assert from 'assert';
import * as path from 'path';

describe('Standalone Process Tests', () => {
  type ProcessResult = {
    code: number | null;
    signal: NodeJS.Signals | null;
    stdout: string;
    stderr: string;
  };

  // Helper function to run test script in a separate process
  const runTest = async (
    args: string[] = [],
    testFile = path.join(__dirname, 'main.js'),
    env = process.env,
    timeout?: number,
  ): Promise<ProcessResult> =>
    new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [testFile, ...args], { stdio: 'pipe', env, timeout });

      let stdout = '';
      let stderr = '';

      child.stdout.on('data', (data) => (stdout += data.toString()));
      child.stderr.on('data', (data) => (stderr += data.toString()));

      child.on('close', (code, signal) => {
        resolve({ code, signal, stdout, stderr });
      });

      child.on('error', reject);
    });

  // Helper function to verify that the child was not terminated by a signal
  const assertNormalExit = (result: ProcessResult) => {
    assert.strictEqual(result.signal, null, `Child terminated by signal ${result.signal}.\n${result.stderr}`);
    assert.strictEqual(result.code, 0, result.stderr);
  };

  // Helper function to check basic success criteria
  const assertSuccess = (result: ProcessResult) => {
    assertNormalExit(result);
    assert.ok(result.stdout.includes('SUCCESS: Inference completed'));
    assert.ok(!result.stderr.includes('mutex lock failed'));
  };

  // Helper function to check that no mutex crashes occurred
  const assertNoMutexErrors = (stderr: string) => {
    assert.ok(!stderr.includes('mutex lock failed'));
    assert.ok(!stderr.includes('std::__1::system_error'));
  };

  const runMocha = async (options: { earlyExit?: boolean; reporter?: string; args?: string[] } = {}) => {
    // The fixture needs predictable test selection and spec output regardless of the parent run.
    const mochaArgs = [
      path.join(__dirname, 'mocha-failures.js'),
      '--no-config',
      '--no-package',
      '--require',
      path.join(__dirname, '../mocha-guard.js'),
      '--reporter',
      options.reporter ?? 'spec',
      '--no-color',
      ...(options.args ?? []),
    ];
    // Bound the child lifetime in case a watch-mode regression leaves it waiting for file changes.
    return runTest(
      mochaArgs,
      require.resolve('mocha/bin/mocha.js'),
      {
        ...process.env,
        MOCHA_OPTIONS: undefined,
        ORT_TEST_EARLY_EXIT: options.earlyExit ? '1' : undefined,
      },
      30000,
    );
  };

  it('reports async 64-bit mismatches and finishes the remaining tests', async () => {
    const { code, stdout, stderr } = await runMocha();
    const output = stdout + stderr;
    assert.strictEqual(code, 2, output);
    assert.match(stdout, /-9007199254740993n/, output);
    assert.match(stdout, /-9007199254740992n/, output);
    assert.match(stdout, /18446744073709551615n/, output);
    assert.match(stdout, /18446744073709551614n/, output);
    assert.match(stdout, /continues after both failures/, output);
    assert.match(stdout, /1 passing/, output);
    assert.match(stdout, /2 failing/, output);
  });

  const modes = {
    serial: [],
    '--parallel --jobs 1': ['--parallel', '--jobs', '1'],
    '--watch': ['--watch', '--watch-files', path.join(__dirname, 'mocha-failures.js')],
  };
  for (const [mode, args] of Object.entries(modes)) {
    it(`fails if Mocha exits before finishing the suite (${mode})`, async () => {
      const { code, stdout, stderr } = await runMocha({ earlyExit: true, args });
      assert.strictEqual(code, 1, stdout + stderr);
      assert.match(stderr, /Mocha exited before the Node.js test suite finished/);
    });

    // A watch run stays alive after the reporter finishes.
    if (mode !== '--watch') {
      it(`fails if the reporter throws after printing the summary (${mode})`, async () => {
        const { code, stdout, stderr } = await runMocha({
          reporter: path.join(__dirname, 'throwing-reporter.js'),
          args,
        });
        assert.match(stdout, /2 failing/);
        assert.strictEqual(code, 1, stdout + stderr);
        assert.match(stderr, /Mocha exited before the Node.js test suite finished/);
      });
    }
  }

  for (const failZero of [false, true]) {
    it(`preserves Mocha's empty selection behavior ${failZero ? 'with' : 'without'} --fail-zero`, async () => {
      const args = failZero ? ['--grep', '^$', '--fail-zero'] : ['--grep', '^$'];
      const { code, stdout, stderr } = await runMocha({ args });
      assert.strictEqual(code, failZero ? 1 : 0, stdout + stderr);
      assert.match(stdout, /0 passing/);
      assert.doesNotMatch(stderr, /Mocha exited before the Node.js test suite finished/);
    });
  }

  it('should handle normal process exit', async () => {
    const result = await runTest([]);
    assertSuccess(result);
  });

  it('should handle process.exit() call', async () => {
    const result = await runTest(['--process-exit']);
    assertSuccess(result);
  });

  it('should handle uncaught exceptions', async () => {
    const result = await runTest(['--throw-exception']);

    assert.strictEqual(result.signal, null, `Child terminated by signal ${result.signal}.\n${result.stderr}`);
    assert.notStrictEqual(result.code, 0);
    assert.ok(result.stdout.includes('SUCCESS: Inference completed'));
    assert.ok(result.stderr.includes('Test exception'));
    assertNoMutexErrors(result.stderr);
  });

  it('should handle multiple process exits consistently', async () => {
    for (let i = 0; i < 3; i++) {
      const result = await runTest(['--process-exit']);
      assertSuccess(result);
    }
  });

  it('should handle session.release() before normal exit', async () => {
    const result = await runTest(['--release']);
    assertSuccess(result);
    assert.ok(result.stdout.includes('Session released'));
  });

  it('should handle session.release() before process.exit()', async () => {
    const result = await runTest(['--release', '--process-exit']);
    assertSuccess(result);
    assert.ok(result.stdout.includes('Session released'));
  });

  it('should handle no session.release() before process.exit()', async () => {
    const result = await runTest(['--process-exit']);
    assertSuccess(result);
    assert.ok(result.stdout.includes('Session NOT released'));
  });

  it('should allow repeated native ORT initialization', async () => {
    const result = await runTest(['--initialize-twice']);
    assertNormalExit(result);
    assert.ok(result.stdout.includes('SUCCESS: ORT initialized twice'));
  });
});
