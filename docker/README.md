# Docker Notes

The Dockerfile is preserved from the original development environment notes. It was intended to provide an Ubuntu-based environment with Apptainer and the Cerebras SDK available on `PATH`.

The SDK itself is not included. A future user would need to place an extracted SDK directory at:

```text
docker/sdk/
```

before building the image.

This Docker setup has not been re-tested as part of the repository reorganization.
