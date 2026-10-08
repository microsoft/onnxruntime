// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

import { isMainThread } from 'worker_threads';

import { InferenceSession, OnnxValue, Tensor, TensorConstructor, env } from 'onnxruntime-common';

type SessionOptions = InferenceSession.SessionOptions;
type FeedsType = {
  [name: string]: OnnxValue;
};
type FetchesType = {
  [name: string]: OnnxValue | null;
};
type ReturnType = {
  [name: string]: OnnxValue;
};
type RunOptions = InferenceSession.RunOptions;

/**
 * Binding exports a simple inference session object wrap.
 *
 * `loadModel()` returns a Promise. A session that registers a synchronous JavaScript callback is
 * constructed on a worker thread so that the event loop remains available to service that callback.
 */
export declare namespace Binding {
  export interface ValueMetadata {
    name: string;
    isTensor: boolean;
    symbolicDimensions: string[];
    shape: number[];
    type: number;
  }
  export interface InferenceSession {
    loadModel(modelPath: string, options: SessionOptions): Promise<void>;
    loadModel(buffer: ArrayBuffer, byteOffset: number, byteLength: number, options: SessionOptions): Promise<void>;

    readonly inputMetadata: ValueMetadata[];
    readonly outputMetadata: ValueMetadata[];

    run(feeds: FeedsType, fetches: FetchesType, options: RunOptions): ReturnType;

    endProfiling(): void;

    dispose(): void;
  }

  export interface InferenceSessionConstructor {
    new (): InferenceSession;
  }

  export interface SupportedBackend {
    name: string;
    bundled: boolean;
  }
}

// export native binding
export const binding =
  // eslint-disable-next-line @typescript-eslint/no-require-imports, @typescript-eslint/no-var-requires
  require(`../bin/napi-v6/${process.platform}/${process.arch}/onnxruntime_binding.node`) as {
    // eslint-disable-next-line @typescript-eslint/naming-convention
    InferenceSession: Binding.InferenceSessionConstructor;
    listSupportedBackends: () => Binding.SupportedBackend[];
    initOrtOnce: (logLevel: number, tensorConstructor: TensorConstructor, isMainThread: boolean) => void;
    /** @internal Native callback bridge used by binding tests, not a supported API. */
    // eslint-disable-next-line @typescript-eslint/naming-convention
    __testEpContextDataReadCallback: (
      callback: (name: string) => unknown,
      maxDataSize: number,
      name: string,
    ) => Promise<Buffer>;
    /** @internal Compares native WebGPU buffer handles for binding lifetime tests. */
    // eslint-disable-next-line @typescript-eslint/naming-convention
    __testGpuBuffersAlias: (first: Tensor, second: Tensor) => boolean;
    /** @internal Available only in ORT_NODEJS_TEST_EP_CONTEXT builds. */
    // eslint-disable-next-line @typescript-eslint/naming-convention
    __testCompileEpContextModel?: (
      libraryPath: string,
      registrationName: string,
      inputModel: Buffer,
    ) => { model: Buffer; context: Buffer; contextName: string };
    /** @internal Available only in ORT_NODEJS_TEST_EP_CONTEXT builds. */
    // eslint-disable-next-line @typescript-eslint/naming-convention
    __testUnregisterEpContextPlugin?: (registrationName: string) => void;
  };

let ortInitialized = false;
export const initOrt = (): void => {
  if (!ortInitialized) {
    ortInitialized = true;
    let logLevel = 2;
    if (env.logLevel) {
      switch (env.logLevel) {
        case 'verbose':
          logLevel = 0;
          break;
        case 'info':
          logLevel = 1;
          break;
        case 'warning':
          logLevel = 2;
          break;
        case 'error':
          logLevel = 3;
          break;
        case 'fatal':
          logLevel = 4;
          break;
        default:
          throw new Error(`Unsupported log level: ${env.logLevel}`);
      }
    }
    binding.initOrtOnce(logLevel, Tensor, isMainThread);
  }
};
