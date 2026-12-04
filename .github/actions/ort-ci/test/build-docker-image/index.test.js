const core = require('@actions/core');
const github = require('@actions/github');
const { executeCommand } = require('../../src/common/utils');
const { getInputsAndConfig, performLogins, performLogouts, pushImage } = require('../../src/build-docker-image');

jest.mock('@actions/core');
jest.mock('@actions/github', () => ({
  context: { actor: 'builder', eventName: 'push', ref: 'refs/heads/main' },
}));
jest.mock('../../src/common/utils');

const originalToken = process.env.GITHUB_TOKEN;

afterEach(() => {
  if (originalToken === undefined) delete process.env.GITHUB_TOKEN;
  else process.env.GITHUB_TOKEN = originalToken;
});

function configure(image) {
  core.getInput.mockImplementation((name) => ({
    dockerfile: 'docker/Dockerfile',
    'image-name': image,
    // A stale runner input must not restore the removed authentication path.
    'azure-container-registry-name': 'legacy-registry',
  })[name] || '');
  core.getBooleanInput.mockReturnValue(false);
  return getInputsAndConfig();
}

test('non-GHCR images never invoke automatic registry authentication', async () => {
  const config = configure('registry.example.com/ort');
  const login = await performLogins(config);
  await performLogouts(login, config);
  expect(executeCommand).not.toHaveBeenCalled();
  expect(core.getInput).not.toHaveBeenCalledWith('azure-container-registry-name');
});

test('GHCR still logs in with GITHUB_TOKEN and logs out', async () => {
  process.env.GITHUB_TOKEN = 'test-token';
  const config = configure('ghcr.io/microsoft/ort');
  const login = await performLogins(config);
  expect(executeCommand).toHaveBeenNthCalledWith(
    1, 'docker', ['login', 'ghcr.io', '-u', 'builder', '--password-stdin'],
    { input: Buffer.from('test-token'), sensitive: true }
  );
  await performLogouts(login, config);
  expect(executeCommand).toHaveBeenNthCalledWith(2, 'docker', ['logout', 'ghcr.io']);
  expect(executeCommand).toHaveBeenCalledTimes(2);
});

test('missing GHCR token warns without authenticating or logging out', async () => {
  delete process.env.GITHUB_TOKEN;
  const config = configure('ghcr.io/microsoft/ort');
  const login = await performLogins(config);
  await performLogouts(login, config);
  expect(core.warning).toHaveBeenCalledWith('GITHUB_TOKEN needed but not found.');
  expect(executeCommand).not.toHaveBeenCalled();
});

test('an authenticated GHCR build retains the existing push and cache-hit policy', async () => {
  const config = { ...configure('ghcr.io/microsoft/ort'), shouldPushInput: true };
  await pushImage(config, { loggedInGhcr: true }, 'ghcr.io/microsoft/ort:checksum', false);
  expect(executeCommand).toHaveBeenCalledWith('docker', ['push', 'ghcr.io/microsoft/ort:checksum']);
  expect(core.warning).not.toHaveBeenCalled();
  executeCommand.mockClear();
  await pushImage(config, { loggedInGhcr: true }, 'ghcr.io/microsoft/ort:checksum', true);
  expect(executeCommand).not.toHaveBeenCalled();
});
