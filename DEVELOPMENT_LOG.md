# Development Log

This file summarizes the implementation path preserved from the original project notes.

## Environment

Development was done with the Cerebras SDK through a Linux-style environment. The original workflow used `cslc`, `cs_python`, and the Python `SdkRuntime` bindings.

The runtime import that matched the SDK version was:

```python
from cerebras.sdk.runtime.sdkruntimepybind import (
    SdkRuntime,
    MemcpyDataType,
    MemcpyOrder,
)
```

## Runtime Pipeline

The first milestone was establishing a full host/device round trip:

- host-to-device memcpy
- kernel launch through `runner.launch("compute")`
- device-to-host memcpy
- readable output buffers in Python

The early kernel returned dummy values to verify symbol export and memory routing before implementing the actual algorithm.

## Type Mismatch

An early version used integer buffers for data that the host interpreted as floating-point values. This produced invalid tiny float outputs. The fix was to use `f32` buffers for the dataset, query, and distance output.

## Distance Computation

The first real compute milestone was squared L2 distance for a single row:

```text
sum((x_i - q_i)^2)
```

That validated indexing, flattening, and arithmetic on device.

## Sharding

The database was partitioned into `P * P` shards. Each shard contained `rows_per_pe` rows, with padding for uneven cases. The host tracked valid row counts so padded rows could be ignored during merge.

## Multi-PE Layout

The layout moved to:

```c
@set_rectangle(P, P)
```

The memcpy parameters needed to be based on the PE column coordinate, not a linear PE id. Using `memcpy.get_params(x)` resolved runtime stalls during multi-PE copies.

## Local Top-K

The PE-local Top-K algorithm used insertion into an ordered output buffer. A bug caused repeated candidates until insertion was guarded with an `inserted` flag so each row could be inserted at most once.

## Uneven Workloads

For cases where `N` was not divisible by `P * P`, padded rows could accidentally appear in results. The host-side `valid_counts` array fixed this by filtering invalid local indices after reading back PE outputs.

## Tie-Breaking

Duplicate and all-equal cases required deterministic ordering. The implementation orders candidates by distance first and row index second. The final host merge uses global row indices, so equal-distance rows are returned in original index order.

## Large-K Fast Path

When `K >= rows_per_pe`, all local rows are valid local candidates. The PE kernel bypasses insertion sorting and writes distances directly, which avoids unnecessary `O(rows_per_pe * K)` behavior.

## Final Architecture

The resulting implementation:

- shards `D` across a `P x P` grid
- replicates `q` to each PE
- computes squared L2 distances on device
- keeps PE-local Top-K candidates
- collects candidates on the host
- performs deterministic global merge in Python
