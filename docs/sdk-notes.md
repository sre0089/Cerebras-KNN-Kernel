# SDK Notes

This repository does not include the Cerebras SDK.

The original code expected access to:

- `cslc`
- `cs_python`
- Cerebras `SdkRuntime`
- SDK memcpy support

The original compile flow used `layout.csl` with parameters such as:

```text
P
d_dim
rows_per_pe
K
```

The original runtime flow used:

```python
runner = SdkRuntime(name, suppress_simfab_trace=True)
runner.load()
runner.run()
runner.memcpy_h2d(...)
runner.launch("compute", nonblock=False)
runner.memcpy_d2h(...)
runner.stop()
```

Because this repository reorganizes source files into `csl/` and `host/`, paths may need to be adapted before running with the original harness.
