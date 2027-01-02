// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <stdint.h>

#include "onnxruntime_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Sets the target elastic MoE GPU memory reclaim budget (in bytes) across active offload sessions on `device_id`.
// Pass `reclaim_bytes == 0` to restore all previously evicted elastic pages.
// Writes the actual remaining evicted bytes across all matching sessions on `device_id` to `*out_evicted_bytes`
// when `out_evicted_bytes != NULL`.
// Returns ORT_OK (0) on success, or an OrtErrorCode describing an invalid argument/device, unavailable elastic offload
// session/slab, or failed reclaim/restoration.
OrtErrorCode OrtCudaMoeTrySetDeviceElasticReclaimBytes(int device_id,
                                                       uint64_t reclaim_bytes,
                                                       uint64_t* out_evicted_bytes)
#ifdef __cplusplus
    noexcept
#endif
    ;

// Best-effort convenience wrapper returning the actual remaining evicted bytes across matching sessions on `device_id`
// (or 0 when no offload session is active on `device_id`).
uint64_t OrtCudaMoeSetDeviceElasticReclaimBytes(int device_id, uint64_t reclaim_bytes)
#ifdef __cplusplus
    noexcept
#endif
    ;

// Evicts elastic MoE expert pages on `device_id` until at least `min_free_bytes` of device memory are usable
// (as reported by the platform usable-VRAM query, which excludes platform/driver safety margins).
// Writes the actual remaining evicted bytes across active sessions on `device_id` to `*out_evicted_bytes`
// when `out_evicted_bytes != NULL`.
// Returns ORT_OK (0) if enough usable memory is available (evicting nothing if already satisfied),
// ORT_INVALID_ARGUMENT if `device_id` is invalid, or ORT_FAIL if elastic experts cannot free enough memory.
OrtErrorCode OrtCudaMoeEnsureFreeVram(int device_id, uint64_t min_free_bytes, uint64_t* out_evicted_bytes)
#ifdef __cplusplus
    noexcept
#endif
    ;

// Restores previously evicted elastic MoE expert pages on `device_id` into usable device memory beyond
// `keep_free_bytes`. Layers are restored whole, so the last restored layer may consume part of `keep_free_bytes`.
// Writes the actual remaining evicted bytes across active sessions on `device_id` to `*out_evicted_bytes`
// when `out_evicted_bytes != NULL`.
// Returns ORT_OK (0) on success, ORT_INVALID_ARGUMENT if `device_id` is invalid, or ORT_FAIL if restoration fails.
OrtErrorCode OrtCudaMoeRestoreVram(int device_id, uint64_t keep_free_bytes, uint64_t* out_evicted_bytes)
#ifdef __cplusplus
    noexcept
#endif
    ;

#ifdef __cplusplus
}
#endif
