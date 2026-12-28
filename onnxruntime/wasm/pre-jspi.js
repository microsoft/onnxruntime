// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

//
// This file contains the pre-run code for the ORT WebAssembly JSPI module. The code in this file will be injected into
// the final module using Emscripten's `--pre-js` option.
//
// This file will only be used in build with flag `-s JSPI=1`.

/**
 * Minification-stable capability flag indicating that this WASM build includes the JSPI async
 * Blob external-data loader (`OrtLoadWebAssemblyExternalDataAsync`).
 */
Module["hasJspiBlobExternalData"] = true;
