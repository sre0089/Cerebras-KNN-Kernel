# Limitations

This repository is a documentation-first archive of the implementation.

## SDK Availability

The Cerebras SDK is not included. The code has not been re-run in this reorganized repository because the current environment does not have the SDK installed.

## Host-Side Global Merge

The final global Top-K merge is performed in `host/run.py`, not on the Cerebras fabric. The CSL kernel computes PE-local distances and PE-local Top-K candidates.

## Host-Driven Query Replication

The query vector is copied from the host to every PE. The implementation does not use an on-fabric broadcast for `q`.

## Simple Local Top-K Structure

For `K < rows_per_pe`, the PE kernel uses insertion-based Top-K maintenance. This is straightforward and deterministic, but not optimal for large `K`.

## Performance Not Reprofiled

No fresh cycle measurements are included for this reorganized copy. The repo focuses on code organization and technical explanation rather than current benchmark claims.

## Original Harness Layout Changed

The original challenge harness expected `layout.csl`, `pe_program.csl`, and `run.py` to be in the same directory. This repository separates source into `csl/` and `host/` for readability, so the archived tests should be treated as reference material unless paths are adapted.
