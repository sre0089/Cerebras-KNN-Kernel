# Algorithm

## Distance Metric

The kernel uses squared L2 distance:

```text
dist(x, q) = sum_j((x[j] - q[j])^2)
```

Squared distance preserves nearest-neighbor ordering while avoiding a square root.

## Local Top-K

For each local row:

1. Compute squared L2 distance.
2. Compare the candidate against the PE-local output list.
3. Insert it before the first larger `(distance, local_index)` pair.
4. Shift lower-ranked candidates down.

The local output list stays sorted after each insertion.

## Large-K Path

When `K >= rows_per_pe`, every local row is part of the PE-local candidate set. The kernel writes each local row's distance directly to the output buffer instead of insertion sorting.

## Global Merge

The host reads all PE-local candidate buffers. For each local candidate:

```text
global_index = shard_id * rows_per_pe + local_index
```

It filters padded rows, sorts by `(distance, global_index)`, and returns the first `K` entries.

## Tie-Breaking

Tie-breaking is deterministic because the final ordering uses original row index as the secondary key. This handles all-equal rows and duplicate vectors consistently.
