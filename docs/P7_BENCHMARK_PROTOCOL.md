# P7 benchmark protocol

1. Declare deterministic seed and repeated-run count.
2. Build manifest and SHA-256 hash of input records.
3. Select recording/entity/condition/action partitions.
4. Reject every cross-split overlap.
5. Fit normalization and thresholds on training/validation only.
6. Execute untouched test partitions once per repeated run.
7. Report prediction MAE/RMSE and tail error separately.
8. Report classification balanced accuracy, false positives, false negatives,
   missed faults, and confusion matrix.
9. Report parameter, memory, latency, event, checkpoint, and fixed-point costs.
10. Preserve negative results and no-energy claims.
