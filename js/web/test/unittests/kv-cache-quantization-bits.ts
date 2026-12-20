// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import { expect } from 'chai';

import { formatKvCacheQuantizationBits } from '../../lib/wasm/session-options';

describe('WebGPU kvCacheQuantizationBits option', () => {
  it('formats valid bit widths as strings', () => {
    expect(formatKvCacheQuantizationBits(0)).to.equal('0');
    expect(formatKvCacheQuantizationBits(4)).to.equal('4');
    expect(formatKvCacheQuantizationBits(8)).to.equal('8');
  });

  it('rejects invalid runtime values', () => {
    for (const value of ['8', true, null, 2, 16, -4, 4.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() => formatKvCacheQuantizationBits(value)).to.throw(
        `kvCacheQuantizationBits must be 0, 4, or 8: ${value}`,
      );
    }
  });
});
