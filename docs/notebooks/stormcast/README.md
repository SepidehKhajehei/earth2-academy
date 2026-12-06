> **Earth2Academy StormCast module.** Adapted from the GTC 2026 lab in
> [openhackathons-org/End-to-End-AI-for-Science](https://github.com/openhackathons-org/End-to-End-AI-for-Science/tree/main/workspace/python/jupyter_notebook/GTC2026_HandsOnWithEarth-2)
> (Apache-2.0). Changes for running on a single cloud GPU (NVIDIA Brev):
>
> - `scripts/prepare_mini_dataset.py` builds a small dataset (3 days of hourly
>   HRRR + ERA5 for training, 1 day for validation, Bay Area window, a few MB)
>   instead of the year of data provided on the GTC lab machines.
> - The training notebook prepares the data, runs training (default 5,000
>   steps; the original used 20,000), and exports the model.
> - The mini dataset is loaded into memory, and validation plots only the first
>   two samples (`training.validation_plot_samples`), which makes training
>   much faster on one GPU.
> - Runs in its own kernel, "StormCast (PhysicsNeMo 1.3)", because
>   the lab uses the PhysicsNeMo 1.x API. `environment/brev.sh` creates it and
>   maps `/dli/workshop`, `/data` and `/output` to this folder and
>   `/workspace/stormcast/`.
> - The original `Dockerfile` and `entrypoint.sh` are not included; use the
>   repository's Brev setup instead.

# Hands-On with Earth-2: Building Local and National Weather Resilience with AI

This workshop on using Earth-2 for high-resolution weather modeling has been presented at GTC 2026.

**Workshop recording:** [DLIT81485](https://www.nvidia.com/en-us/on-demand/session/gtc26-dlit81485/)

The training pipeline is based on the [StormCast example](https://github.com/NVIDIA/physicsnemo/tree/main/examples/weather/stormcast) in the PhysicsNeMo GitHub repository.

## Instructions

- Build your environment using the `Dockerfile`:

```
docker build -t earth2workshop:25.06 .
```

- Start your container on a system with an NVIDIA GPU:

```
docker run --gpus all --ipc host --pid host --shm-size 16g \
    -v /path/to/GTC2026_HandsOnWithEarth-2:/dli/workshop \
    -v /path/to/data:/data \
    -v /path/to/output:/output \
    -p 8888:8888 \
    -p 6006:6006 \
    -t earth2workshop:25.06
```

- Navigate to `localhost:8888` in a web browser.
- Follow the notebooks `01-training.ipynb` and `02-inference.ipynb`.
- For a more detailed description of the training example, see `OVERVIEW.md`.

## Resources

- [Original workshop recording](https://www.nvidia.com/en-us/on-demand/session/gtc26-dlit81485/)
- [Example in the PhysicsNeMo GitHub repository](https://github.com/NVIDIA/physicsnemo/tree/main/examples/weather/stormcast)
- [Earth2Studio GitHub repository](https://github.com/NVIDIA/earth2studio)
- [Earth2Studio DLI workshop](https://learn.nvidia.com/courses/course-detail?course_id=course-v1:DLI+S-FX-31+V1)
