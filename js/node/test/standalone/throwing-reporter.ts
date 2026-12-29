// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import Mocha from 'mocha';

class ThrowingReporter extends Mocha.reporters.Spec {
  constructor(runner: Mocha.Runner, options: Mocha.MochaOptions) {
    super(runner, options);
    runner.once('end', () => {
      throw new Error('Reporter failed after printing the summary');
    });
  }
}

export = ThrowingReporter;
