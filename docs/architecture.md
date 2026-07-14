# Architecture

The implementation is split between host Python and CSL device code.

## Host Responsibilities

The host prepares data for the fixed PE memory layout:

- generate or load the test case
- compute `rows_per_pe = ceil(N / (P * P))`
- pad the database into equal-sized PE shards
- copy one shard of `D` to each PE
- copy the query vector `q` to each PE
- launch the device kernel
- read back local candidates
- merge candidates globally

## Device Responsibilities

Each PE receives:

- one database shard
- one copy of the query vector
- one output buffer

The PE computes squared L2 distances for its shard and writes local Top-K candidates into `out`.

## Data Movement

```text
Host D shards + q copies
        |
        v
P x P PE grid
        |
        v
PE-local candidate buffers
        |
        v
Host global merge
```

The implementation uses SDK memcpy support rather than custom on-fabric query broadcast or candidate reduction.
