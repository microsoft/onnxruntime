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
// Returns NULL on success, or an OrtStatus* describing an invalid argument/device, unavailable elastic offload
// session/slab, or failed reclaim/restoration (caller must release via OrtApi::ReleaseStatus).
OrtStatus* OrtCudaMoeTrySetDeviceElasticReclaimBytes(int device_id,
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

#ifdef __cplusplus
}
#endif
