# Multi-GPU Parallel MoE Co-Execution Architecture (`session.moe.offload.peer_device_ids`)

This document specifies the ONNX Runtime framework, session admission planner, CUDA Graph replay coordinator,
and kernel protocols for **Multi-GPU Parallel Mixture-of-Experts (MoE) Co-Execution** across **2 to 8 CUDA GPUs**
(`1` Primary GPU + up to `7` Peer GPUs) for both `com.microsoft::QMoE` (`QMoEOffload`: NVFP4, MXFP4, INT4, INT3,
INT2) and GGUF `com.microsoft::MoEPacked` (`IQ3_XXS`, `IQ2_XXS`, `Q4_K`, `Q6_K`, `Q8_0`, etc.).

Related documentation:
- **Portable CPU/GPU Offload Architecture**: [docs/moe-cpu-offload/qmoe_offload.md](./qmoe_offload.md)
- **CUDA `MoE` / `QMoE` Operator Reference**: [docs/contrib_ops/cuda/moe_qmoe.md](../contrib_ops/cuda/moe_qmoe.md)

---

## 1. Motivation & Design Goals

Large sparse MoE models (e.g., 48 layers $\times$ 512 experts/layer = 24,576 experts, 17–63 GiB of quantized
expert weights) concentrate **90%–95% of total parameter bytes** inside MoE expert banks while keeping dense
attention, recurrent state (GatedDeltaNet), RMSNorm, and router projections compact (`~3–6 GiB`).

Traditional multi-GPU strategies impose heavy structural costs on consumer and workstation PCIe topologies
(including Windows WDDM where `cudaDeviceCanAccessPeer == 0` disables direct BAR1 P2P):

1. **Sequential Pipeline Parallelism**: Splitting layers into sequential stages (`GPU 0 -> GPU 1 -> ...`)
   leaves $N - 1$ GPUs idle during single-request decode, requires partitioning the ONNX graph into $N$ separate
   `ModelProto` artifacts, and duplicates ORT arena/workspace/KV reservation overhead across stages.
2. **Dense Tensor Parallelism (`MatMulNBits` / `MatMulPacked` AllReduce)**: Sharding per-layer dense projections
   across non-P2P PCIe requires two cross-GPU `AllReduce` barriers per transformer layer (`96` synchronizations
   for a 48-layer decode step). Over PCIe (`~25 us` latency per mapped round-trip + `[M, hidden]` payload),
   96 barriers add `~3–6 ms/step`—exceeding the entire single-GPU dense compute time (`~5–6 ms/step`) while
   breaking single-stream CUDA Graph capture.

**Parallel MoE Co-Execution** solves both problems without modifying or splitting the ONNX model:

- A **single canonical `InferenceSession`** runs on the **Primary GPU** (`device_id`, hosting dense weights,
  KV/recurrent state, `lm_head`, and **Tier-0** hottest MoE experts).
- Up to **7 Peer GPUs** (`peer_device_ids`, `kMaxPeerMoeDevices = 7`, up to **8 GPUs total**) act as dedicated,
  zero-KV-overhead **parallel MoE co-processors**, holding **globally disjoint Tier-1..7 expert sets** in their
  local HBM/GDDR and co-executing every MoE layer **simultaneously** with the Primary GPU and (when total VRAM
  is still smaller than the full checkpoint) the host CPU's AVX-512 / AVX2 cold-expert pool.
- When aggregate VRAM across the $1 + P$ GPUs covers all $L \times E$ experts (e.g., $3\times 16\text{ GB}$ for
  `17.3 GiB` INT2/INT3 or $4\times 16\text{ GB}$ / $8\times 12\text{ GB}$ for `39.8 GiB` GGUF), **100% of routed
  experts execute on GPUs in parallel** and the zero-cold doorbell short-circuit bypasses CPU execution completely.

---

## 2. Source Map

| Subsystem | Primary Files |
|---|---|
| Policy, Packed Slot Encoding & `IMoeOffloadNode` ABI | [`onnxruntime/core/framework/moe_offload_plan.h`](../../onnxruntime/core/framework/moe_offload_plan.h), [`include/onnxruntime/core/session/onnxruntime_session_options_config_keys.h`](../../include/onnxruntime/core/session/onnxruntime_session_options_config_keys.h) |
| N-GPU Disjoint Water-Filling Planner & Multi-Peer CUDA Graph Controller | [`onnxruntime/core/providers/cuda/qmoe_session_controller.h`](../../onnxruntime/core/providers/cuda/qmoe_session_controller.h) |
| CUDA EP Graph Replay Hooks (`graph_annotation_id`) | [`onnxruntime/core/providers/cuda/cuda_execution_provider.cc`](../../onnxruntime/core/providers/cuda/cuda_execution_provider.cc), [`onnxruntime/core/providers/cuda/plugin/cuda_ep.cc`](../../onnxruntime/core/providers/cuda/plugin/cuda_ep.cc) |
| Shared-Expert Cross-Op Overlap Bridge (`GatedAdd` $\leftrightarrow$ MoE) | [`onnxruntime/core/providers/cuda/moe_shared_expert_bridge.h`](../../onnxruntime/core/providers/cuda/moe_shared_expert_bridge.h), [`onnxruntime/contrib_ops/cuda/bert/gated_add.cc`](../../onnxruntime/contrib_ops/cuda/bert/gated_add.cc) |
| `QMoE` / `QMoEOffload` Multi-Peer Decode & Prefill | [`onnxruntime/contrib_ops/cuda/moe/qmoe_kernels.h`](../../onnxruntime/contrib_ops/cuda/moe/qmoe_kernels.h), [`onnxruntime/contrib_ops/cuda/moe/qmoe_kernels.cu`](../../onnxruntime/contrib_ops/cuda/moe/qmoe_kernels.cu), [`onnxruntime/contrib_ops/cuda/moe/qmoe_offload.h`](../../onnxruntime/contrib_ops/cuda/moe/qmoe_offload.h), [`onnxruntime/contrib_ops/cuda/moe/qmoe_offload.cc`](../../onnxruntime/contrib_ops/cuda/moe/qmoe_offload.cc), [`onnxruntime/contrib_ops/cuda/moe/moe_quantization.cc`](../../onnxruntime/contrib_ops/cuda/moe/moe_quantization.cc) |
| `MoEPacked` (GGUF) Multi-Peer Decode & Prefill | [`onnxruntime/contrib_ops/cuda/moe/moe_packed.h`](../../onnxruntime/contrib_ops/cuda/moe/moe_packed.h), [`onnxruntime/contrib_ops/cuda/moe/moe_packed.cu`](../../onnxruntime/contrib_ops/cuda/moe/moe_packed.cu), [`onnxruntime/contrib_ops/cuda/moe/moe_packed.cc`](../../onnxruntime/contrib_ops/cuda/moe/moe_packed.cc) |
| `MatMulPacked` Vectorized `Q6_K` Prefill Dequant | [`onnxruntime/contrib_ops/cuda/quantization/matmul_packed.cu`](../../onnxruntime/contrib_ops/cuda/quantization/matmul_packed.cu) |
| Multi-GPU Admission Unit Tests | [`onnxruntime/test/providers/cuda/test_cases/qmoe_offload_admission_test.cc`](../../onnxruntime/test/providers/cuda/test_cases/qmoe_offload_admission_test.cc) |

---

## 3. Configuration & Session Options

| Session Option Key | Environment Fallback | Accepted Values | Description |
|---|---|---|---|
| `session.moe.offload.peer_device_ids` | `ORT_MOE_OFFLOAD_PEER_DEVICES` | `"disabled"` (default), `"auto"`, or `"d1[,d2,...,d7]"` | Selects `1..7` distinct Ampere+ (`sm_80+`) peer CUDA device ordinals different from the session's primary `device_id`. `"auto"` discovers up to 7 eligible peer GPUs ordered by descending usable free VRAM and SM throughput. |
| `session.moe.offload.peer_device_expert_bytes` | `ORT_MOE_OFFLOAD_PEER_EXPERT_BYTES` | `"auto"` (default) or integer bytes | Per-peer GPU expert slab budget. `"auto"` queries live `cudaMemGetInfo` on each peer GPU and deducts `peer_reserve_device_bytes` + transient peer working workspace (`384–560 MiB`). |
| `session.moe.offload.peer_reserve_device_bytes` | — | `"auto"` (`256 MiB`) or integer bytes | Safety headroom left unallocated on each peer GPU for CUDA context/driver state. |

Validation invariants enforced in `MoeOffloadSessionPolicy::ParseFromConfigOptions` and `PlanAndAdmitSession`:
- Maximum `kMaxParallelMoeDevices = 8` (`1` primary + `kMaxPeerMoeDevices = 7` peer GPUs); specifying `>= 8` peer IDs or duplicate GPU ordinals returns `INVALID_ARGUMENT`.
- Referencing the primary `device_id`, an out-of-range ordinal, or a pre-Ampere (`compute_major < 8`) device returns `INVALID_ARGUMENT`.

---

## 4. Globally Disjoint $N$-GPU Water-Filling Admission

During `QMoESessionController::PlanAndAdmitSession()` (`OnSessionInitializationEnd`, after dense initializers are already placed on Primary GPU):

```mermaid
flowchart TD
    Profile["STRP Popularity Profile (expert-profile.bin)<br/>or Uniform Layer Ranking"] --> Tier0
    Tier0["1. Primary GPU (device_id)<br/>Admit Tier-0 Core + Elastic + Spare Slots"] --> Occ["Initialize occupied[layer][expert] bitmask"]
    Occ --> Loop["2. For each Peer GPU p = 0 .. P-1 (P <= 7)"]
    Loop --> Floor["2a. Per-layer minimum floor (4 slots/layer)"]
    Floor --> Global["2b. Global STRP marginal-gain water-fill<br/>(skip occupied[layer][expert] == 1)"]
    Global --> Rem["2c. Round-robin remainder water-fill"]
    Rem --> Next{"All L*E experts<br/>admitted?"}
    Next -- "No, next peer" --> Loop
    Next -- "Yes or peers done" --> Unlock["3. Evict/unlock uploaded host mmap pages<br/>across Primary Core + all P Peers"]
```

1. **Disjointness Guarantee**: A single `occupied[num_layers][num_experts]` matrix tracks every expert admitted on Primary GPU and Peers `0 .. p - 1`. No expert is ever duplicated across any pair of GPUs; online decode promotion on Primary GPU also checks `peer_expert_slot[e] < 0` before promoting a cold expert.
2. **Early Saturation**: If Peers `0 .. k` collectively absorb 100% of remaining experts (`occupied_counts[i] == num_experts` for all layers), unused trailing peer GPUs `k + 1 .. P - 1` allocate zero buffers and launch zero streams.
3. **Host RAM Page Reclamation**: All experts permanently admitted on Peer GPUs `0 .. P - 1` are passed to `EvictUploadedHostPages`, releasing their backing host working-set pages immediately after H2D upload.

---

## 5. $(1 + P + \text{CPU})$ Parallel Decode Protocol & Dual/Multi-Graph Replay

### 5.1 Compact Packed Peer Slot Descriptor (`2 KiB` L1 Table)

Rather than maintaining $P$ separate `int32_t[num_experts]` lookup tables on the Primary GPU, both `QMoEOffload` and `MoEPacked` encode `(peer_idx, local_slot)` into a **single `int32_t` entry** (`moe_offload_plan.h`):

$$\text{packed\_peer}[e] = \begin{cases} (\text{peer\_idx} \ll 20) \mid \text{local\_slot} & \text{if expert } e \text{ resides on Peer GPU } \text{peer\_idx} \in [0, 6] \\ -1 & \text{otherwise} \end{cases}$$

- Primary GPU `Classify` performs **one L1 cache lookup** (`d_peer_slot_table_primary[e]`) regardless of whether 1 or 7 peer GPUs are active, supporting up to $2^{20} = 1,048,576$ slots per peer GPU.
- Each Peer GPU `p` stores its own unshifted local table `d_slot_table_peer[e] = local_slot` (or `-1`) in its local VRAM.

### 5.2 Zero-Copy Portable Mapped Doorbells (WDDM & TCC Compatible)

Because consumer PCIe switches and Windows WDDM disallow direct BAR1 P2P (`cudaDeviceCanAccessPeer == 0`), cross-GPU decode signaling uses pinned host memory allocated with **`cudaHostAllocMapped | cudaHostAllocPortable`** and mapped into each GPU's virtual address space via `cudaHostGetDevicePointer`:

- **`QMoEOffload` Zero-Extra-Pinned-Memory Layout**:
  - Reuses the existing 256-byte `meta_ptr` footer inside `PersistentDecodeState::pinned`:
    - `meta_ptr + 0`: `doorbell_req_host` (`uint64_t`, CPU doorbell request)
    - `meta_ptr + 8`: `doorbell_done_host` (`uint64_t`, CPU doorbell completion)
    - `meta_ptr + 16`: `doorbell_tile_rows_host` (`int32_t`)
    - `meta_ptr + 24`: `peer_doorbell_req_host[0..6]` (`7 \times 8 = 56\text{ B}`)
    - `meta_ptr + 80`: `peer_doorbell_done_host[0..6]` (`7 \times 8 = 56\text{ B}`)
  - **Disjoint `host_result` Scatter**: Every route `(token, k_idx)` owns a unique cache-line-aligned row `target_row = k_idx * tile_rows + token` (`5,120` bytes for `hidden_size = 2560` BF16). Peer GPUs `0..P-1` and the CPU write strictly disjoint `target_row` slices into the **same** `host_result` buffer—requiring **zero extra pinned payload memory** as GPU count scales from 2 to 8, and preserving deterministic `k_idx = 0..k-1` accumulation order (**bit-for-bit identical SHA-256 output** to single-GPU execution).
- **`MoEPacked` Per-Peer Mailbox Array**:
  - Allocates `MoEPackedPeerDecodePinned[P]` (`~82 KiB` per peer per layer). Primary GPU classifies peer routes into `peer_pinned[p_dev]`; each Peer GPU `p` runs Tensor-Core `FC1+SwiGLU` and `FC2` on its resident GGUF banks, reduces token partial sums into FP32 `peer_pinned[p].host_peer_output`, and signals `peer_pinned[p].peer_doorbell_done = seq`. Primary GPU sums `Tier-0 + sum_{p=0..P-1} Tier-(p+1) + Tier-CPU` in FP32 before rounding to BF16/FP16 once.
  - Peer residency is supported for `MoEPacked` layers without a shared-weight group and with at least one cold expert (`resident_slots < num_experts`). Optional gate/up and down per-expert scales are uploaded to each peer in peer-local slot order and used by both resident decode and prefill kernels.
  - Layers with admitted peer experts keep a static primary placement: history-dependent primary promotions can change the partition of FP32 partial sums and break repeat-request parity. Layers without admitted peers retain the existing adaptive-placement policy.
  - Cold-expert prefill waves stay on the primary for layers with per-expert scales; peer wave staging does not carry those scales. Resident peer experts can still execute on the peer during prefill.
  - Elastic reclaim/restore preserves each physical slot's prior expert and republishes its per-slot scales; restore does not duplicate an expert that remains peer-resident.
  - For unscaled peer cold-wave prefill, the peer tail is selected from current-chunk route counts with expert-ID tie-breaking; persistent EMA only controls the primary promotion head.

Peer allocation or simultaneous GPU utilization during prefill does not prove peer
participation during decode. The current small-row peer decode path is entered through
the CPU-enabled doorbell path. With `session.moe.offload.cpu_execution="disabled"`,
small-row execution instead streams missing experts on the primary; peer-resident
weights can be streamed again rather than computed on the peer. For `MoEPacked`,
the synchronous prefill path uses resident peer compute only when `chunk_rows >= 16`.
Measure prefill and decode separately before treating a peer profile as a decode speedup.

### 5.3 Synchronized Multi-GPU Captured CUDA Graphs (`OnBeforeGraphReplay`)

Launching 48 separate cross-GPU host threads or persistent megakernels per step incurs WDDM scheduling stalls (`~3.84 ms/step`). Instead, `QMoESessionController` captures **synchronized 48-layer `cudaGraphExec_t` executables** on every Peer GPU:

```mermaid
sequenceDiagram
    participant Host as Host Thread (CUDA EP)
    participant P0 as Peer GPUs 0..P-1 (peer_decode_stream[p])
    participant G0 as Primary GPU 0 (main stream)
    participant CPU as CPU SpinPool (Tier-2 Cold Tail)

    Host->>P0: OnBeforeGraphReplay(annotation_id):<br/>cudaGraphLaunch(peer_graph[p]) + cudaStreamQuery() flush
    Host->>G0: cudaGraphLaunch(primary_graph)
    par Layer L = 0 .. 47 (All Devices Concurrent)
        G0->>P0: Classify writes host_input + peer_req[0..P-1] = seq
        G0->>CPU: Classify writes cpu_req = seq (or done = seq if cold == 0)
        G0->>G0: Tier-0 Resident Expert GEMMs + Shared-Expert GEMM
        P0->>P0: Spin-latch seq -> Tier-(p+1) Expert GEMMs -> Scatter -> peer_done[p] = seq
        CPU->>CPU: Tier-2 AVX-512 Cold Experts -> cpu_done = seq
        G0->>G0: GatedAdd consumes MoeSharedExpertBridge:<br/>Wait(peer_done[0..P-1], cpu_done) + MergeFinalize + ProjectedSigmoidGateMul
    end
```

- **Wrap-Safe Sequence Latching**: Peer wait kernels spin on `static_cast<int64_t>(*req - *d_last_seq) > 0` and latch `*d_last_seq = cur_seq`, allowing eager warmup runs and captured CUDA Graph replays to interleave in any order without sequence counter drift.
- **Node-Local Peer Indices**: A node keeps only the peers that hold its experts, so the controller resolves each session peer to the node-local index with `PeerDeviceId(i) == device_id` (eager and captured paths) and skips nodes without experts on that peer.
- **Failure Cancellation**: Every peer wait kernel also polls one session-wide mapped pinned cancel word. `OnRunEnd` drains the primary streams, sets the word, synchronizes the peer streams, then clears it; `Shutdown` sets it before its peer syncs. A cancelled wait does no work and keeps its last sequence, so a peer graph launched before a failed primary replay (or an aborted node) cannot hang the run, and later runs stay in step. `OnBeforeGraphReplay` releases its in-flight replay count on every failure path.
- **Zero-Cold CPU Doorbell Short-Circuit**: Whenever `cold_count == 0` on layer $L$ (common at `80%+` hit rate on 2 GPUs and universal at `100%` GPU residency on 3–8 GPUs), `Classify` writes `*doorbell_done_host = seq` directly on the GPU, completely eliminating CPU wakeup latency for that layer.

---

## 6. Shared-Expert Cross-Operator Overlap (`MoeSharedExpertBridge`)

In Qwen3.8-Flash-Next and DeepSeek/Qwen-style MoE architectures, each MoE block computes:

$$\text{mlp\_out} = \text{GatedAdd}\big(\underbrace{\text{MoE}(x)}_{\text{routed\_out}},\; \underbrace{W_{\text{shared\_down}} \cdot \sigma_{\text{gate}}(x)}_{\text{shared\_out}},\; x,\; w_{\text{gate}}\big)$$

In topological order, `shared_down/MatMulBf16` immediately follows `QMoE` / `MoEPacked` and has **zero data dependency** on `routed_out`. Without cross-op coordination, stalling Primary GPU inside `QMoE` / `MoEPacked` on `peer_done` + `cpu_done` serializes 48 `shared_down` cuBLAS GEMMs *after* the cross-device wait.

`MoeSharedExpertBridge` (`core/providers/cuda/moe_shared_expert_bridge.h`) eliminates this serialization across both `QMoEOffload` and `MoEPacked`. The bridge is owned by the session's `QMoESessionController`, so concurrent sessions never share pending entries:
1. During `GetCapability`, the EP marks a MoE routed output eligible only when it has exactly one consumer, a `com.microsoft` `GatedAdd` assigned to the same CUDA EP, and is not a graph output. No other kernel can therefore read the routed output before the deferred launch.
2. During decode (`M <= 8`), when `output(0)` is eligible, `QMoEOffload` and `MoEPacked` launch `Classify` + Primary GPU Tier-0 GEMMs, `Defer` their `Wait+Finalize` launch, and **return immediately without stalling Primary GPU's stream**. `MoEPacked` does not defer while its L2 prefetch is active.
3. Primary GPU immediately executes `shared_down/MatMulBf16` **in parallel with Peer GPUs `0..P-1` and CPU**.
4. `GatedAdd<BFloat16>::ComputeInternal` calls `bridge->Consume(stream, x_ptr, y_ptr)`, recording the deferred kernel immediately before `LaunchProjectedSigmoidGateMul`—compatible with CUDA Graph stream capture.
5. The controller drops pending entries at run start and flushes them at run end (or drops them when the run failed), so no entry outlives the run that recorded it.

---

## 7. Multi-GPU / Multi-PCIe Parallel Prefill (`QMoESharedPeerPrefillEngine` & `MoEPackedSharedPeerPrefillEngine`)

For prompt prefill chunks (`tile_rows >= 32` in `QMoEOffload`, `chunk_rows >= 16` in `MoEPacked`):
1. **Simultaneous Multi-GPU Resident Execution (`0` PCIe Weight Bytes)**: Routes hitting Primary GPU (`Tier-0`) run on `stream`, while routes hitting Peer GPU `p` (`Tier-(p+1)`) are dispatched concurrently to persistent worker `PeerPrefillEngine[device_id, peer_id[p]]` across all $P$ peer GPUs (`5.5M–14.5M` peer routes per `8K`–`64K` prompt). Each peer returns its weighted partial sums in FP32; Primary GPU waits for every peer and runs one fused finalize that adds its own FP32 sum and all peer partials before a single BF16/FP16 rounding, so the split matches single-GPU rounding.
2. **Capacity-Balanced Multi-PCIe Cold-Expert Streaming**: When cold expert banks are bandwidth-dominated (`>= 1.2 MiB/expert`, such as GGUF `IQ3_XXS` or `INT4`), cold experts are partitioned across Primary GPU and Peers `0..P-1` proportional to each GPU's residual capacity after accounting for its resident expert load—aggregating independent PCIe root-port H2D DMA engines (`12.50 GB/s` measured across 2 PCIe root ports vs. `6.88 GB/s` single-GPU, scaling to $P + 1$ root ports). On compact `INT2`/`INT3` banks (`0.55–0.85 MiB/expert`), cold streaming stays on Primary GPU so DDR5 scale-transposition bandwidth is not contended while Peer GPUs saturate on their resident `Tier-1..P` experts.

---

## 8. Operator Parallelism Trade-Off Analysis: Why MoE Co-Execution Beats Non-P2P `MatMulNBits` / `MatMulPacked` Sharding

Inspecting the exact Qwen3.8-Flash-Next ONNX packages (`RC6 2b375` and `UD-IQ3_XXS`) quantifies why parallelizing MoE (`QMoE` / `MoEPacked`) dominates sharding dense `MatMulNBits` / `MatMulPacked` on PCIe systems:

| Operator Family | `RC6` Weight MiB | `UD-IQ3_XXS` Weight MiB | Per-Step Decode Compute (`RTX 5060 Ti` GDDR7 `448 GB/s`) | Cross-GPU PCIe Sync Cost if Sharded (`canAccessPeer = 0`) | Verdict |
|---|---:|---:|---:|---:|---|
| **`QMoE` / `MoEPacked` (48 layers)** | **`37,950 MiB` (`81.8%`)** | **`47,963 MiB` (`87.7%`)** | **`35–130 ms/step`** when offloaded to CPU (`~70–90 us/cold expert`) | **`1.19 ms/step` total** (`24.7 us/layer` inside dual captured CUDA graphs; **hides completely behind Tier-0 GPU + CPU**) | **Massive Win (`1.5x–2.5x` decode speedup; `+5,300–6,700` extra GPU expert slots per 12 GB peer GPU)** |
| **Per-Layer `MatMulNBits` (97 nodes) / `MatMulPacked` (158 nodes)** | `2,771 MiB` (`42.8 MiB` max/node) | `2,135 MiB` (`26.6 MiB` max/node) | `~95 us/node` (`~5.5 ms` across all 48 layers) | `96` cross-GPU barriers $\times$ `~55 us` (`doorbell + 260 KiB BF16 D2H/H2D`) = **`+5.3 ms/step` overhead**, plus **`1.4–2.8 GiB` VRAM lost on Peer GPU** (`-1,200` to `-2,400` MoE slots = **`+9–18 ms/step` extra CPU MoE misses!**) | **Net Loss (`-12 to -20 ms/step` slower on PCIe)**. Only viable on NVLink (`>= 300 GB/s` P2P) after 100% of MoE experts already fit in VRAM. |
| **`lm_head` (`MatMulNBits` / `MatMulPacked`, `[2560, 248320]`)** | `644 MiB` | `497 MiB` | `1.1–1.4 ms` **once per verify step** (`Slice_last2` restricts `M <= 8` even in prefill) | `~0.35 ms` PCIe gather + **`500–644 MiB` Peer VRAM cost** (`~500–850` evicted MoE slots = **`+3.5–6.0 ms/step` lost** on 48 MoE layers) | **Net Loss when any MoE layer has cold misses**; single-GPU `MatMulPackedBf16DequantFastKernel` vectorized SWAR `Q6_K` (`128`-weight warp stage) optimizes `MatMulPacked` in-place with zero cross-GPU traffic. |

---

## 9. Reference Benchmark Results (`RTX 5060 Ti 16 GB SM120` || `RTX 3060 12 GB SM86`, Windows WDDM)

Measured end-to-end across `8K`, `32K`, and `64K` prompt contexts (`new_tokens = 64`, DFlash2 MTP enabled, non-P2P PCIe WDDM):

| Model Package | Context | 1-GPU (`5060 Ti`) | 2-GPU Sequential (`1,0`) | **2-GPU Parallel (`0,1` v3)** | Key Gains vs. 1-GPU / Sequential |
|---|---:|---|---|---|---|
| **`RC6 2b375` (`QMoEOffload`)** | `8K` | `26.96 tok/s` (`41.23` warm), `12.57 s` TTFT | `30.06–35.77 tok/s` (`52.34–53.57` warm), `10.28–12.91 s` TTFT | **`34.37 tok/s` (`81.32` warm, `61.1 ms/cyc`)**, **`9.24–9.51 s` TTFT**, `9,398` slots (`77.7%` hit) | **`1.97x` warm / `1.27x` cold decode**, **`1.32x` faster TTFT** vs. 1-GPU; bit-exact SHA-256 (`082359da8ea8...`) |
| **`RC6 2b375` (`QMoEOffload`)** | `32K` | `25.81 tok/s`, `52.66 s` TTFT | `31.59–33.73 tok/s`, `38.33–60.47 s` TTFT | **`39.02–54.31 tok/s` (`58.0–62.1 ms/cyc`)**, **`39.00–40.40 s` TTFT**, `8,939` slots (`76.1%` hit) | **`1.51x–2.10x` decode**, **`1.30x–1.35x` faster TTFT** vs. 1-GPU |
| **`RC6 2b375` (`QMoEOffload`)** | `64K` | `15.87 tok/s`, `105.67 s` TTFT | `23.93–29.12 tok/s`, `74.50–117.54 s` TTFT | **`29.96–40.14 tok/s` (`63.7 ms/cyc`)**, **`80.59 s` TTFT**, `8,609` slots (`75.1%` hit) | **`1.89x–2.53x` decode**, **`1.31x` faster TTFT** vs. 1-GPU |
| **`UD-IQ3_XXS` (`MoEPacked` + `MatMulPacked`)** | `8K` | `19.96 tok/s` (`23.42` warm), `13.70 s` TTFT | `29.48–30.01 tok/s` (`30.57–33.66` warm), `10.06–13.53 s` TTFT | **`34.15 tok/s` (`40.17` warm, `73.8 ms/cyc`)**, **`8.79 s` TTFT**, `8,103` slots (`73.7%` hit) | **`1.71x` decode**, **`1.56x` faster TTFT** vs. 1-GPU (`+11.8%` faster prefill from vectorized SWAR `Q6_K`, `+12.2%` faster decode from `MoeSharedExpertBridge`); bit-exact SHA-256 (`1d3c1965692b...`) |
| **`UD-IQ3_XXS` (`MoEPacked` + `MatMulPacked`)** | `32K` | `20.95 tok/s`, `56.90 s` TTFT | `29.39–29.91 tok/s`, `36.23–57.09 s` TTFT | **`33.75 tok/s` (`77.8 ms/cyc`)**, **`44.52 s` TTFT**, `7,974` slots (`71.0%` hit) | **`1.61x` decode**, **`1.28x` faster TTFT** vs. 1-GPU |
| **`UD-IQ3_XXS` (`MoEPacked` + `MatMulPacked`)** | `64K` | `16.43 tok/s`, `116.00 s` TTFT | `19.76–26.52 tok/s`, `72.09–118.38 s` TTFT | **`30.76 tok/s` (`75.85 ms/cyc`)**, **`82.09 s` TTFT**, `7,974` slots (`70.7%` hit) | **`1.87x` decode** (`1.16x–1.56x` vs. sequential), **`1.41x` faster TTFT** vs. 1-GPU |
