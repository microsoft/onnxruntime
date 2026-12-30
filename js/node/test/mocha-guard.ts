// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import Mocha from 'mocha';

// Preload before the CLI calls run(). Watch mode creates a new Mocha instance on
// each run, and both watch and --parallel --jobs 1 load test files inside run().
const run = Mocha.prototype.run;
Mocha.prototype.run = function (done) {
  const failIncompleteRun = (code: number) => {
    if (code === 0) {
      console.error('Mocha exited before the Node.js test suite finished.');
      process.exitCode = 1;
    }
  };

  // Empty selections skip the root hook. Reporters can still throw after the
  // root after hook, so keep the listener until Mocha reports the failure count.
  this.suite.beforeAll(() => {
    process.once('exit', failIncompleteRun);
  });
  return run.call(this, (failures: number) => {
    process.off('exit', failIncompleteRun);
    done?.(failures);
  });
};
