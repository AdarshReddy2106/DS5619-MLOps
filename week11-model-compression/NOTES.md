# NOTES.md — Week 11: Model Compression Benchmark

**Student ID used with `generate_for_student.py`:**
<!-- paste the --student-id value you used -->
student_id: 102301018
seed: 699739476

## pruned_dense_fp32 vs. pruned_sparse_coo

In the benchmark results:
- **`pruned_dense_fp32`**: 1024 bytes, 1.00x compression ratio, 99.67% accuracy
- **`pruned_sparse_coo`**: 616 bytes, 1.66x compression ratio, 99.67% accuracy

Both variants use the exact same underlying weights (70% magnitude-pruned), so their predictions and accuracy are identical (99.67%). However, their storage footprints differ significantly:

1. **The Pruning Pitfall in Dense Storage (`pruned_dense_fp32`)**: Zeroing out weights "on paper" does not automatically compress a model. A standard dense array stores every entry regardless of whether it is zero or non-zero. All 256 parameters still occupy 4 bytes (FP32), yielding `256 * 4 = 1024 bytes` — exactly the same size as the unpruned baseline. Without sparse-aware representation or sparse hardware support, dense pruning achieves zero storage savings.
2. **Sparse Storage Overhead and Trade-off (`pruned_sparse_coo`)**: In a COO (coordinate) sparse format, zeros are omitted from storage. However, each non-zero survivor must now store its coordinate index alongside its value (`4 bytes value + 4 bytes index = 8 bytes per non-zero weight`). With 70% sparsity, 179 weights are zeroed and 77 survive, requiring `77 * 8 = 616 bytes`. 
3. **The Trade-off**: Sparse storage saves memory only when the sparsity is high enough that eliminating zeros compensates for the index metadata overhead of the surviving non-zero weights (the break-even point for 8-byte COO vs 4-byte dense is >50% sparsity).

## The 0.95-sparsity experiment

When editing `PRUNE_SPARSITY` to `0.95` in `src/run_pipeline.py` and re-running:
- **Accuracy**: Drops sharply from 99.67% down to **77.67%** (a ~22% accuracy cliff).
- **Surviving weights**: Only 13 non-zero weights survive (`int(0.95 * 256) = 243` weights pruned, leaving `256 - 243 = 13` weights; `sparse_coo_size_bytes = 13 * 8 = 104` bytes).

**Why this makes sense given only 40 of 256 weights are informative:**
- The model structure contains 256 total weights, partitioned into **40 informative weights** (|w| >= 0.5) and **216 near-zero noise weights** (|w| < 0.03).
- At **70% sparsity**, `int(0.70 * 256) = 179` weights are pruned. Because 179 <= 216, the magnitude-based pruner zeroes out exclusively noise weights, leaving all 40 informative weights completely untouched. Hence, accuracy remains near 100%.
- At **95% sparsity**, 243 weights must be pruned. Because there are only 216 noise weights available to prune, the algorithm is forced to prune `243 - 216 = 27` of the 40 informative weights.
- Only 13 informative weights remain intact (over 67% of the model's predictive capacity is discarded). Losing this critical signal degrades the classifier's ability to distinguish positive from negative examples, resulting in the dramatic accuracy cliff.
