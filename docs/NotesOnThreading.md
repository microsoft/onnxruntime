# Notes on Threading in ORT

This document is intended for ORT developers.

ORT allows the usage of either OpenMP or non-OpenMP (ORT) threads for execution. Threadpool management
is abstracted behind: (1) ThreadPool class in [threadpool.h](https://github.com/microsoft/onnxruntime/blob/main/include/onnxruntime/core/platform/threadpool.h) and (2) functions in [thread_utils.h](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/util/thread_utils.h).

When developing an op, please use these abstractions to parallelize your code. These abstractions centralize 2 things.
When OpenMP is enabled, they resort to using OpenMP. When OpenMP is disabled they resort to sequential execution if the threadpool ptr is NULL or schedule the tasks on the threadpool otherwise.

Examples of these abstractions are: ([threadpool.h](https://github.com/microsoft/onnxruntime/blob/main/include/onnxruntime/core/platform/threadpool.h) has more documentation for these)
* TryParallelFor
* TrySimpleParallelFor
* TryBatchParallelFor
* ShouldParallelize
* DegreeOfParallelism

These static methods abstract over the different implementation choices.  They can run over the ORT thread pool, or run over OpenMP, or run sequentially.

In addition, ThreadPool::ParallelSection allows a series of loops to
be grouped together in a single parallel section. This allows an
operator to amortize loop entry/exit costs in cases where it is
impractical to refactor code into a single large loop.

**Please do not write #ifdef pragma omp in operator code**.

For intra op parallelism ORT users can use either OpenMP or ORT threadpool. The choice of using OpenMP is indicated by building ORT with ```--use_openmp``` switch. For inter op parallelism, however, we always use the ORT threadpool.

## Session options for tiny models

For models whose single-inference time is O(100 µs – 1 ms) — e.g. MLP-scale
robot-control policies — the default `intra_op_num_threads` is a first-order
performance knob. Measured on a Ryzen AI Max+ 395 (Zen 5, CPU EP), median of
400 runs after a 20-run warm-up, `inter_op_num_threads=1`, no batching:

| intra_op threads | policy latency | world-model latency |
|---:|---:|---:|
| 1 | 1.086 ms | 1.225 ms |
| 2 | 0.784 ms | 0.702 ms |
| 4 | 0.464 ms | 0.416 ms |
| 8 | 0.287 ms | 0.218 ms |

3.8× and 5.6× respectively; the gain kept growing up to 8 threads for these
shapes, so the intuition "threads do not help below ~1 ms" does not hold here.

Guidance:

- Benchmark `intra_op_num_threads` before assuming the default is best for
  tiny models.
- `intra_op_num_threads=1` is the right **baseline for fair comparisons**
  (quantisation, model A/B), not necessarily the fastest setting.
- The pairing matters: keep `inter_op_num_threads=1` for single-session,
  single-request workloads.
- On multi-tenant services, bound the thread count by request concurrency, not
  `nproc`; oversubscription can regress (measure, do not assume).

Reproduce with:

```python
so = ort.SessionOptions()
so.intra_op_num_threads = 8   # sweep this
so.inter_op_num_threads = 1
sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
```
