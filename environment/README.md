# Environment setup

The notebooks need an NVIDIA GPU (1x H100 80 GB recommended).

- **`brev.sh`**: startup script for `nvcr.io/nvidia/pytorch:26.06-py3` on
  NVIDIA Brev. It installs Earth2Studio at a pinned commit, creates the
  "StormCast (PhysicsNeMo 1.3)" kernel for the StormCast module, starts
  `prefetch.py` in the background, and opens JupyterLab in `docs/notebooks/`
  on port 8888.
- **`prefetch.py`**: saves a fallback copy (about 10 GB) of every model and
  data request in the Earth2Studio chapters. The notebooks use it only when a
  live download fails or stalls.
- **`Dockerfile`**: container image for the Earth2Studio notebooks. It is not
  kept in step with `brev.sh`: it pins a different Earth2Studio commit from a
  different repository, and it does not create the StormCast kernel, the
  `/dli/workshop` links, or the prefetched fallback copy.
- **`../docker-compose.yml`**: Brev Docker Compose mode. It starts the
  container and runs `brev.sh` from the `main` branch of this repository.

`brev.sh` starts JupyterLab without a token or password, so only run it where
access to port 8888 is already restricted, as it is behind Brev's login.
