# Cerebras KNN Kernel

This repository documents a Cerebras CSL implementation of a Top-K nearest-neighbor kernel. The code shards a database matrix across a `P x P` grid of Cerebras processing elements, computes squared L2 distances on device, maintains PE-local Top-K candidates, and performs the final global merge on the Python host.

The project is preserved as a technical case study and reference artifact. The Cerebras SDK is not included in this repository, and the code has not been re-tested in this reorganized copy.

## Follow one query through four processing elements

Take a query at `(0, 0)` and ask for the two nearest points. The host sends the same query
to every processing element (PE) in a 2 × 2 grid. Each PE keeps two of its three rows.
The table shows candidates as **global row ID → squared distance** after the host restores the offsets.

| | Column 0 | Column 1 |
|---|---|---|
| **Row 0** | PE 0 · rows 0–2 · **1 → 1**, 2 → 4 | PE 1 · rows 3–5 · **3 → 1**, 4 → 9 |
| **Row 1** | PE 2 · rows 6–8 · 7 → 1, 6 → 4 | PE 3 · rows 9–11 · 9 → 2, 10 → 5 |

Three rows tie at distance 1. The host sorts by distance and then original row ID, so
**rows 1 and 3 win**. Row 7 loses the tie even though it won its own shard.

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

## What This Implements

Given:

- `D`: a database matrix with shape `(N, d)`
- `q`: a query vector with shape `(d,)`
- `K`: the number of nearest rows to return
- `P`: the width and height of the PE grid

The kernel computes squared Euclidean distances:

```text
dist(row, q) = sum((row[j] - q[j])^2)
```

Each PE owns a shard of rows from `D`, computes local distances, and emits local `(distance, local_index)` candidates. The host maps local indices back to global row indices and sorts by `(distance, index)` to produce deterministic Top-K output.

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

## Key Files

- `csl/layout.csl` configures the `P x P` PE rectangle, imports memcpy parameters, assigns `pe_program.csl` to every PE, and exports `X`, `q`, `out`, and `compute`.
- `csl/pe_program.csl` contains the PE kernel. It computes squared L2 distance for each local row and maintains local Top-K output.
- `host/run.py` handles host/device memory movement, kernel launch, result collection, and global merge.
- `host/reference.py` contains a NumPy implementation used as the correctness oracle.

## Original Correctness Coverage

The original harness covered:

- baseline workload
- `K = 1`
- large `K`
- uneven `N` not divisible by `P * P`
- all rows equal
- duplicate rows at different indices

The development notes record a previous successful run of the original harness. This reorganized repository is documentation-first and does not claim a fresh SDK test run.

## Current Status

This is a documented CSL kernel artifact, not a packaged Python library. It is useful for understanding:

- how database rows were sharded across a Cerebras PE grid
- how host/device memcpy was wired through `SdkRuntime`
- how PE-local squared L2 distance was computed in CSL
- how deterministic Top-K ordering was handled
- what remains to make the implementation fully on-fabric

See `DESIGN.md` for the technical design and `LIMITATIONS.md` for the main caveats.
