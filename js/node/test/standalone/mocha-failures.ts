// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import { assertDataEqual, requireTestCompletion } from '../test-utils';

requireTestCompletion();

if (process.env.ORT_TEST_EARLY_EXIT === '1') {
  it('exits before the suite finishes', () => process.exit(0));
}

it('reports an int64 mismatch', async () => {
  assertDataEqual('int64', BigInt64Array.of(-9007199254740993n), BigInt64Array.of(-9007199254740992n));
});

it('reports a uint64 mismatch', async () => {
  assertDataEqual('uint64', BigUint64Array.of(18446744073709551615n), BigUint64Array.of(18446744073709551614n));
});

it('continues after both failures', () => {});
