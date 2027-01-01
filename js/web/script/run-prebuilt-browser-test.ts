// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import { spawnSync } from 'child_process';
import * as fs from 'fs-extra';
import * as path from 'path';

const suite = process.argv[2];
const input = path.resolve('test-bundles', suite);
const profile = path.join(process.env.RUNNER_TEMP!, 'web', 'test', suite);
fs.ensureDirSync(profile);
fs.ensureSymlinkSync(path.resolve('../test/data/node'), path.resolve('test/data/node'), 'junction');
fs.copyFileSync(path.join(input, 'ort.all.js'), 'dist/ort.all.js');
fs.copyFileSync(path.join(input, 'ort.test.js'), 'test/ort.test.js');
const isTestCache = (file: string) => /^testdata-file-cache-\d+\.json$/.test(file);
for (const file of fs.readdirSync('test').filter(isTestCache)) {
  fs.unlinkSync(path.join('test', file));
}
for (const file of fs.readdirSync(input).filter(isTestCache)) {
  fs.copyFileSync(path.join(input, file), path.join('test', file));
}

const args: string[] = fs.readJSONSync(path.join(input, 'karma-args.json'));
const result = spawnSync(
  process.execPath,
  [require.resolve('karma/bin/karma'), ...args, `--user-data-dir=${profile}`],
  { stdio: 'inherit' },
);
if (result.error) {
  throw result.error;
}
process.exitCode = result.status ?? 1;
