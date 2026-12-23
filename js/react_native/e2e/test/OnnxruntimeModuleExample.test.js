// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

/* Initial Simple Detox Test Setup. Can potentially add more unit tests. */

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

describe('OnnxruntimeModuleExample', () => {
  let platform;

  beforeAll(async () => {
    platform = device.getPlatform();
    await device.launchApp();
  });

  beforeEach(async () => {
    await device.reloadReactNative();
  });

  it('MNIST test inference result should be correct', async () => {
    // Tap MNIST test button
    if (platform === 'android') {
      await element(by.label('mnist-test-button')).tap();
    } else {
      await waitFor(element(by.text('MNIST Test'))).toBeVisible().withTimeout(10000);
      await element(by.text('MNIST Test')).tap();
    }

    await delay(500);

    // Check the inference result
    if (platform === 'ios') {
      await expect(element(by.label('output')).atIndex(1)).toHaveText('Result: 3');
    }
    if (platform === 'android') {
      await expect(element(by.label('output'))).toHaveText('Result: 3');
    }
  });

  it('Basic Types test should run successfully', async () => {
    // Tap Basic Types test button
    if (platform === 'android') {
      await element(by.label('basic-types-test-button')).tap();
    } else {
      await waitFor(element(by.text('Basic Types Test'))).toBeVisible().withTimeout(10000);
      await element(by.text('Basic Types Test')).tap();
    }

    await delay(500);

    // Run the tests
    if (platform === 'android') {
      await element(by.label('run-tests-button')).tap();
    } else {
      await waitFor(element(by.text('Run All Tests'))).toBeVisible().withTimeout(10000);
      await element(by.text('Run All Tests')).tap();
    }
    await delay(500);

    // Check have no error
    await expect(element(by.label('statusError'))).not.toBeVisible();
  });

  it('EPContext data read test should run successfully', async () => {
    // Tap EPContext data read test button
    if (platform === 'android') {
      await element(by.id('ep-context-data-read-test-button')).tap();
    } else {
      await waitFor(element(by.text('EPContext Data Read Test'))).toBeVisible().withTimeout(10000);
      await element(by.text('EPContext Data Read Test')).tap();
    }

    await delay(500);

    // Run the tests
    if (platform === 'android') {
      await element(by.label('run-tests-button')).tap();
    } else {
      await waitFor(element(by.text('Run All Tests'))).toBeVisible().withTimeout(10000);
      await element(by.text('Run All Tests')).tap();
    }
    // The aggregate stays visible above the results list, so lower off-screen rows cannot make this
    // assertion pass accidentally. It reaches this exact text only after every check succeeds.
    await waitFor(element(by.label('ep-context-data-read-summary')))
      .toHaveText('14/14 checks passed')
      .withTimeout(120000);
  });

  // Kept in this suite: a separate test file makes Detox reboot and reinstall the simulator again.
  const encryptedWorkflowEnabled = typeof process !== 'undefined' && process.env.ORT_RN_ENCRYPTION_E2E === '1';
  const itEncryptedWorkflow = encryptedWorkflowEnabled ? it : it.skip || (() => {});
  itEncryptedWorkflow(
    'Encrypted compiled EPContext inference (real mobile binding): compiles, persists ciphertext, decrypts, ' +
      'runs inference, and rejects invalid context',
    async () => {
      await device.launchApp({ newInstance: true });
      if (platform === 'ios') {
        await waitFor(element(by.text('EPContext Data Read Test'))).toBeVisible().withTimeout(10000);
        await element(by.text('EPContext Data Read Test')).tap();
        await waitFor(element(by.text('Run Encrypted EPContext Workflow'))).toBeVisible().withTimeout(10000);
        await element(by.text('Run Encrypted EPContext Workflow')).tap();
      } else {
        await element(by.label('ep-context-data-read-test-button')).tap();
        await element(by.label('run-encrypted-ep-context')).tap();
      }
      await waitFor(element(by.label('encrypted-ep-context-result')))
        .toHaveText('Encrypted compiled model/context: two inference cases and all negative controls passed')
        .withTimeout(120000);
    },
  );
});
