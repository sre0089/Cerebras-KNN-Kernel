# Design

## Goal

The goal of this implementation is to compute Top-K nearest neighbors for a single query vector against a database matrix using Cerebras CSL. The device-side portion computes squared L2 distances and PE-local Top-K candidates. The host performs the final global Top-K merge.

## Grid Layout

`layout.csl` creates a `P x P` rectangle of processing elements. Each PE receives the same program, parameterized by:

- `rows_per_pe`: number of padded rows assigned to each PE
- `d_dim`: vector dimension
- `K`: requested number of nearest neighbors
- `memcpy_params`: per-column memcpy routing parameters

The exported symbols are:

- `X`: PE-local shard of the database
- `q`: PE-local copy of the query vector
- `out`: PE-local output buffer
- `compute`: exported kernel entry point

## Memory Layout

On each PE:

```text
X   : [rows_per_pe * d_dim] f32
q   : [d_dim] f32
out : [K * 2] f32
```

`out` stores interleaved pairs:

```text
out[2*i]     = distance
out[2*i + 1] = local row index
```

The host code pads shards so every PE receives the same fixed-size `X` buffer. It separately tracks valid row counts so padded rows are ignored during the host merge.

## Host Flow

`host/run.py` performs five main steps:

1. Load a deterministic test case from `reference.py`.
2. Partition `D` into `P * P` shards with `ceil(N / (P * P))` rows per shard.
3. Copy each shard to its PE and replicate `q` to every PE.
4. Launch the CSL `compute` kernel.
5. Read back PE-local candidates and globally sort by `(distance, index)`.

The final host merge maps each PE's local row index back to the original row index:

```text
global_index = shard_id * rows_per_pe + local_index
```

## PE Compute Flow

Each PE scans its local rows. For each row, it computes:

```text
distance = sum_j((X[row, j] - q[j])^2)
```

For `K < rows_per_pe`, the PE maintains an insertion-sorted local Top-K list. A candidate is inserted before the first existing output whose `(distance, index)` is larger.

For `K >= rows_per_pe`, every local row is a local candidate, so the kernel bypasses insertion sorting and writes one `(distance, local_index)` pair per row.

## Determinism

Ordering is based on the tuple:

```text
(distance, original row index)
```

Inside a PE, ties use the local row index. Since each shard maps to a contiguous range of original indices, local ordering is consistent within that shard. During host merge, local indices are converted to global indices and the final sort uses `(distance, global_index)`.

This produces deterministic results for equal-distance rows and duplicate vectors.

## Complexity

Per PE distance work:

```text
O(rows_per_pe * d_dim)
```

Local Top-K maintenance:

```text
O(rows_per_pe * K)
```

The large-`K` fast path reduces local Top-K overhead when `K >= rows_per_pe`, because all rows are emitted directly.

## Future Direction

The main architectural improvement would be moving the final global merge onto the wafer. That would require routing `(distance, index)` pairs across the PE grid and performing deterministic reductions on device instead of collecting all local candidates on the host.
