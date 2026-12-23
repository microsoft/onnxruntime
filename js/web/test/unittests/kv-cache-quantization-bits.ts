// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import { expect } from 'chai';

import { buildWebGpuEpOptions } from '../../lib/wasm/webgpu-ep-options';

describe('WebGPU kvCacheQuantizationBits option', () => {
  it('forwards valid bit widths as strings', () => {
    expect(buildWebGpuEpOptions({ name: 'webgpu', kvCacheQuantizationBits: 0 })).to.deep.equal([
      ['kvCacheQuantizationBits', '0'],
    ]);
    expect(buildWebGpuEpOptions({ name: 'webgpu', kvCacheQuantizationBits: 4 })).to.deep.equal([
      ['kvCacheQuantizationBits', '4'],
    ]);
    expect(buildWebGpuEpOptions({ name: 'webgpu', kvCacheQuantizationBits: 8 })).to.deep.equal([
      ['kvCacheQuantizationBits', '8'],
    ]);
  });

  it('omits kvCacheQuantizationBits when unset or undefined', () => {
    expect(buildWebGpuEpOptions({ name: 'webgpu' })).to.deep.equal([]);
    expect(buildWebGpuEpOptions({ name: 'webgpu', kvCacheQuantizationBits: undefined })).to.deep.equal([]);
  });

  it('rejects invalid runtime values', () => {
    for (const value of ['8', true, null, 2, 16, -4, 4.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() =>
        buildWebGpuEpOptions({ name: 'webgpu', kvCacheQuantizationBits: value as unknown as 0 | 4 | 8 }),
      ).to.throw(`kvCacheQuantizationBits must be 0, 4, or 8: ${value}`);
    }
  });
});
