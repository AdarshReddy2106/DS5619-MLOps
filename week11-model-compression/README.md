# Lab 11 — Model Compression Benchmark

**Track B (BMD-45 vehicle detection) · Week 11 · DS5619 Machine Learning Systems Operations**

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python generate_for_student.py --student-id 102301018
```

Generates personalized `data/weights.json` (256 weights: 40 informative, 216 noise) and `data/eval_data.json` (300 labeled evaluation examples) using student ID `102301018` (seed: `699739476`).

---

## How the TODO Functions Were Implemented

All 5 required functions were completed in `src/compression.py`:

### 1. `model_size_bytes(weights, dtype_bytes)`
* **Goal**: Compute storage size in bytes for a dense array of weights.
* **Implementation**:
  ```python
  return len(weights) * dtype_bytes
  ```
* Evaluates 4 bytes/parameter for FP32, 2 bytes for FP16, and 1 byte for INT8.

### 2. `prune_weights(weights, sparsity)`
* **Goal**: Zero out the fraction of weights with the smallest absolute values without mutating the original list.
* **Implementation**:
  * Calculated the number of weights to prune: `n_prune = int(sparsity * len(weights))`.
  * Handled boundaries: returns a copy of `weights` if `n_prune <= 0`, or all zeros if `n_prune >= len(weights)`.
  * Sorted weight indices by magnitude: `sorted(range(len(weights)), key=lambda i: abs(weights[i]))`.
  * Marked the first `n_prune` indices and returned a new list with those positions set to `0.0`.

### 3. `sparse_coo_size_bytes(weights, value_bytes=4, index_bytes=4)`
* **Goal**: Compute the storage size in bytes if non-zero weights are stored in a sparse Coordinate (COO) format.
* **Implementation**:
  ```python
  n_nonzero = sum(1 for w in weights if w != 0.0)
  return n_nonzero * (value_bytes + index_bytes)
  ```
* Each non-zero weight stores both its value (4 bytes) and its index (4 bytes). All-zero or empty inputs return `0`.

### 4. `quantize_int8(weights)`
* **Goal**: Symmetric linear quantization mapping floats to signed 8-bit integers (`[-127, 127]`).
* **Implementation**:
  * Safe edge case: if `weights` is empty or all elements are `0.0`, returns all-zero integers with `scale = 1.0`.
  * Computed scale factor: `scale = max(abs(w) for w in weights) / 127.0`.
  * Quantized and clamped each weight:
    ```python
    q = int(round(w / scale))
    q_clamped = max(-127, min(127, q))
    ```
  * Returns `(quantized_weights, scale)`. The largest absolute weight maps directly to $\pm 127$.

### 5. `benchmark_model(label, weights, eval_examples, dtype_bytes, n_latency_reps=50)`
* **Goal**: Measure storage size, accuracy, and average inference latency.
* **Implementation**:
  * Evaluated `size_bytes` via `model_size_bytes(weights, dtype_bytes)`.
  * Evaluated `accuracy` by comparing `predict(weights, ex["features"]) == ex["label"]`, rounded to 4 decimal places.
  * Measured latency dynamically across `n_latency_reps` full evaluation passes using `time.perf_counter()`, converted total elapsed seconds to average milliseconds per pass, and rounded to 4 decimal places.

---

## Verification & Benchmark Results

### 1. Self-Check (Unit Tests)

```bash
pytest tests/ -q
```

Output:
```
.............                                                            [100%]
13 passed in 0.90s
```

All 13 tests passed, verifying dense sizing, pruning immutability, quantization scale and error bounds, sparse COO sizing, dynamic latency timing, and end-to-end pipeline execution.

### 2. Pipeline Execution

```bash
python src/run_pipeline.py
```

Benchmark output:
```
label                  size_bytes   ratio  accuracy  latency_ms
baseline_fp32                1024   1.00x   100.00%      5.6510
pruned_dense_fp32            1024   1.00x    99.67%      4.5694
pruned_sparse_coo             616   1.66x    99.67%      4.5694
quantized_int8                256   4.00x    98.67%      4.9330

Wrote compression_report.json
```

---

## Conclusions from the Lab

1. **The Pruning Pitfall (Dense vs. Sparse Storage)**:
   * Zeroing out weights in a dense array (`pruned_dense_fp32`) does not reduce model size. It still takes **1024 bytes** (1.00x) because every zero still occupies a 4-byte FP32 slot.
   * In a sparse format (`pruned_sparse_coo`), only non-zero weights are stored, but each non-zero element must pay for its coordinate index (`4 + 4 = 8 bytes`).
   * At 70% sparsity, 77 non-zero weights survive, reducing size to $77 \times 8 = \mathbf{616\text{ bytes}}$ (1.66x compression).
   * **Takeaway**: Sparse COO storage only saves space when sparsity is $>50\%$; below 50%, storing indices actually increases model size.

2. **The 0.95-Sparsity Accuracy Cliff**:
   * Out of 256 weights, only **40 are informative** ($|w| \ge 0.5$) and 216 are near-zero noise ($|w| < 0.03$).
   * At **70% sparsity**, 179 weights are pruned. Since $179 \le 216$, only noise weights are removed, leaving all 40 informative weights intact and maintaining **99.67% accuracy**.
   * When testing `PRUNE_SPARSITY = 0.95`, 243 weights are pruned. This forces the pruner to eliminate 27 of the 40 informative weights ($243 - 216 = 27$), leaving only 13 informative weights alive. Accuracy collapses from **99.67% down to 77.67%**.
   * **Takeaway**: Over-parameterized models easily tolerate pruning up to their true informational capacity, but suffer catastrophic accuracy loss once informative weights are pruned.

3. **INT8 Quantization as the Best Baseline**:
   * INT8 quantization reduces size from **1024 bytes to 256 bytes** (an exact **4.00x compression**) with virtually no drop in accuracy ($100.0\% \to 98.67\%$).
   * Unlike sparse pruning, quantization requires no per-weight indexing overhead and runs efficiently on standard hardware integer kernels.

---

