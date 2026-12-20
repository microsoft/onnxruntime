// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import type { InferenceSession } from 'onnxruntime-common';

export const buildWebGpuEpOptions = (
  webgpuOptions: InferenceSession.WebGpuExecutionProviderOption,
  enableGraphCapture?: boolean,
): Array<[string, string]> => {
  const options: Array<[string, string]> = [];

  // set graph capture option from session options
  if (typeof enableGraphCapture === 'boolean' && enableGraphCapture) {
    options.push(['enableGraphCapture', '1']);
  }

  // set layout option
  if (typeof webgpuOptions.preferredLayout === 'string') {
    options.push(['preferredLayout', webgpuOptions.preferredLayout]);
  }

  // set force CPU fallback nodes
  if (webgpuOptions.forceCpuNodeNames) {
    const names = Array.isArray(webgpuOptions.forceCpuNodeNames)
      ? webgpuOptions.forceCpuNodeNames
      : [webgpuOptions.forceCpuNodeNames];
    options.push(['forceCpuNodeNames', names.join('\n')]);
  }

  // set validation mode
  if (webgpuOptions.validationMode) {
    options.push(['validationMode', webgpuOptions.validationMode]);
  }

  for (const key of ['enableFeatures', 'disableFeatures'] as const) {
    const features = webgpuOptions[key];
    if (features !== undefined) {
      if (
        !Array.isArray(features) ||
        Array.from(features).some(
          (name) => typeof name !== 'string' || name.length === 0 || name.includes(',') || name.includes('\0'),
        )
      ) {
        throw new Error(`${key} must be an array of nonempty feature names without commas or null characters.`);
      }
      options.push([key, features.join(',')]);
    }
  }

  // set f32 accumulation for the MatMulNBits kernels
  if (typeof webgpuOptions.enableMatmulFp32Accumulation === 'boolean') {
    options.push(['enableMatmulFp32Accumulation', webgpuOptions.enableMatmulFp32Accumulation ? '1' : '0']);
  }

  // set KV cache quantization bit width
  const { kvCacheQuantizationBits } = webgpuOptions;
  if (kvCacheQuantizationBits !== undefined) {
    if (kvCacheQuantizationBits !== 0 && kvCacheQuantizationBits !== 4 && kvCacheQuantizationBits !== 8) {
      throw new Error(`kvCacheQuantizationBits must be 0, 4, or 8: ${kvCacheQuantizationBits}`);
    }
    options.push(['kvCacheQuantizationBits', kvCacheQuantizationBits.toString()]);
  }

  // set buffer cache modes
  for (const key of [
    'storageBufferCacheMode',
    'uniformBufferCacheMode',
    'queryResolveBufferCacheMode',
    'defaultBufferCacheMode',
  ] as const) {
    const mode = webgpuOptions[key];
    if (mode) {
      if (mode !== 'disabled' && mode !== 'lazyRelease' && mode !== 'simple' && mode !== 'bucket') {
        throw new Error(`${key} must be one of 'disabled', 'lazyRelease', 'simple' or 'bucket': ${mode}`);
      }
      options.push([key, mode]);
    }
  }

  return options;
};
