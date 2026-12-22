# Cerebras KNN Kernel

How many distances does the host need to collect to find the two nearest points?
In this Cerebras CSL kernel, each processing element sends back just its two best
candidates. Python handles the final merge.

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

## Why the local top K is enough

A point in third place on its own shard already has two points ahead of it.
It can't finish in the global top two. The same argument works for any `K`
as long as the local and global comparisons break ties in the same order.

The [host](host/run.py) splits an `N × d` matrix across a `P × P` grid,
pads uneven shards and copies the same query to each PE. The
[CSL kernel](csl/pe_program.csl) sums the squared differences across the `d`
coordinates and keeps up to `K` candidates per shard. The host converts local
indices back to row IDs and merges the results.

## Verification

The [original tests](tests/original_grader_tests) cover uneven shards, duplicate
rows, all-equal distances and both small and large `K`. The
[development log](DEVELOPMENT_LOG.md) records the original run. The device tests haven't
been rerun in this reorganized copy. They require the Cerebras SDK.
The example above checks the merge on CPU only.

[Grid layout](csl/layout.csl) · [Design](DESIGN.md) · [Limitations](LIMITATIONS.md) · [SDK notes](docs/sdk-notes.md)
