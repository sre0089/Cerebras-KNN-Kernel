# Cerebras KNN Kernel

This repository documents a Cerebras CSL implementation of a Top-K nearest-neighbor kernel. The code shards a database matrix across a `P x P` grid of Cerebras processing elements, computes squared L2 distances on device, maintains PE-local Top-K candidates, and performs the final global merge on the Python host.

## What This Implements

- `D`: a database matrix with shape `(N, d)`
- `q`: a query vector with shape `(d,)`
- `K`: the number of nearest rows to return
- `P`: the width and height of the PE grid

Each processing element (PE) computes the squared Euclidean distance for its local rows.

```text
dist(row, q) = sum((row[j] - q[j])^2)
```

Each PE emits up to `K` `(distance, local_index)` candidates. The host maps local indices back to global row indices and sorts by `(distance, index)` to produce deterministic Top-K output.

## Repository Layout

```text
.
+-- csl/
|   +-- layout.csl          # P x P PE layout and exported symbols
|   +-- pe_program.csl      # PE-local distance and Top-K kernel
+-- host/
|   +-- run.py              # Host-side sharding, memcpy, launch, merge
|   +-- reference.py        # NumPy oracle and deterministic test cases
+-- tests/
|   +-- original_grader_tests/
|       +-- test_correctness.py
|       +-- conftest.py
+-- docker/
|   +-- Dockerfile
|   +-- README.md
+-- docs/
|   +-- architecture.md
|   +-- algorithm.md
|   +-- sdk-notes.md
+-- DESIGN.md
+-- DEVELOPMENT_LOG.md
+-- LIMITATIONS.md
```

## Architecture Summary

```text
Host Python
  - generates or loads D and q
  - shards D into P * P row blocks
  - copies one shard and one query copy to each PE
          |
          v
Cerebras P x P PE grid
  - each PE computes squared L2 distances for local rows
  - each PE keeps local Top-K candidates
          |
          v
Host Python
  - reads all PE-local candidates
  - converts local indices to global indices
  - performs final deterministic Top-K merge
```

## Worked Example on a 2 × 2 Grid

For `q = (0, 0)` and `K = 2`, the database contains 12 points. The host sends the same query
to every processing element (PE) in a 2 × 2 grid. Each PE keeps two of its three rows.
The table shows candidates as **global row ID → squared distance** after the host restores the offsets.

| | Column 0 | Column 1 |
|---|---|---|
| **Row 0** | PE 0 · rows 0–2 · **1 → 1**, 2 → 4 | PE 1 · rows 3–5 · **3 → 1**, 4 → 9 |
| **Row 1** | PE 2 · rows 6–8 · 7 → 1, 6 → 4 | PE 3 · rows 9–11 · 9 → 2, 10 → 5 |

Rows 1, 3 and 7 tie at squared distance 1. The row ID breaks the tie, so the
host returns **rows 1 and 3**. Row 7 ranks first on PE 2 and third overall.

```mermaid
flowchart LR
  A["Host · 12 points + query"] --> B["4 shards · 3 rows each"]
  B --> C["PEs compute squared L2 in parallel"]
  C --> D["2 candidates per PE"]
  D --> E["Host merges 8 candidates"]
  E --> F["Rows 1 and 3"]
```

<details>
<summary>Reproduce the merge on a CPU with Python and NumPy</summary>

Run from the repository root. This illustrates the partition and merge with the
[NumPy oracle](host/reference.py). It does not exercise the device kernel.

```python
import numpy as np
from host.reference import topk_reference

points = np.array([
    [3, 4], [1, 0], [0, 2],
    [0, 1], [3, 0], [4, 0],
    [2, 0], [-1, 0], [0, 5],
    [1, 1], [1, 2], [4, 4],
], dtype=np.float32)
query = np.zeros(2, dtype=np.float32)
candidates = []
for pe, shard in enumerate(np.split(points, 4)):
    indices, distances = topk_reference(shard, query, 2)
    for local, distance in zip(indices, distances):
        candidates.append((float(distance), pe * len(shard) + int(local)))
winners = [row for distance, row in sorted(candidates)[:2]]
assert winners == topk_reference(points, query, 2)[0].tolist() == [1, 3]
print(winners)
```

Compare the [local selection](csl/pe_program.csl) with the [host merge](host/run.py#L123-L139).

</details>

## Key Files

- [`csl/layout.csl`](csl/layout.csl) configures the `P x P` PE rectangle, imports memcpy parameters, assigns `pe_program.csl` to every PE, and exports `X`, `q`, `out`, and `compute`.
- [`csl/pe_program.csl`](csl/pe_program.csl) contains the PE kernel. It computes squared L2 distance for each local row and maintains local Top-K output.
- [`host/run.py`](host/run.py) handles host/device memory movement, kernel launch, result collection, and global merge.
- [`host/reference.py`](host/reference.py) contains a NumPy implementation used as the correctness oracle.

## Original Correctness Coverage

The [original tests](tests/original_grader_tests) covered the following cases.

- baseline workload
- `K = 1`
- large `K`
- uneven `N` not divisible by `P * P`
- all rows equal
- duplicate rows at different indices

The [development log](DEVELOPMENT_LOG.md) records a successful run of the original harness.

## Current Status

The host still replicates the query and merges the candidates. Moving both operations
onto the fabric would reduce the work the Python host handles for each query.

The Cerebras SDK is required to run the kernel and is distributed separately.
The device tests have not been rerun in this reorganized repository.
The NumPy example checks the selection and merge on CPU only.

[Design](DESIGN.md) · [Limitations](LIMITATIONS.md) · [SDK notes](docs/sdk-notes.md)
