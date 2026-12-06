# Earth2Academy

[![Site](https://img.shields.io/website?url=https%3A%2F%2Fnvidia.github.io%2Fearth2academy%2F&label=MkDocs&up_message=online&down_message=offline&logo=GitHub&style=flat-square)](https://nvidia.github.io/earth2academy/)
[![Made with Jupyter](https://img.shields.io/badge/Made%20with-Jupyter-green?style=flat-square&logo=Jupyter&color=green)](https://jupyter.org/try)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg?style=flat-square)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg?style=flat-square)](pyproject.toml)

Welcome to Earth2Academy! A hands-on training course on building AI
inference workflows with [Earth2Studio](https://github.com/NVIDIA/earth2studio),
NVIDIA's open-source framework for AI weather and climate models.

The materials and notebooks in this course live in `docs/` and can be
served locally as an MkDocs Material site (see below). The notebooks are
in `docs/notebooks/`.

## Course Outline

Two sessions of hands-on Jupyter notebooks in `docs/notebooks/`.

### Session 1: Training a regional model (StormCast) with PhysicsNeMo
`docs/notebooks/stormcast/`, adapted from the GTC 2026 lab
*Hands-On with Earth-2* (see that folder's README).

1. Training: build a small HRRR/ERA5 dataset and train a mini StormCast
   diffusion model over the San Francisco Bay Area
2. Inference: run the trained model in Earth2Studio

### Session 2: AI weather and climate workflows with Earth2Studio
`docs/notebooks/earth2studio/`

1. Welcome to NVIDIA Earth-2
2. Medium-Range Forecasting
3. Exploration and Validation
4. Downscaling Pipeline

Chapters 5 to 8 (Severe Weather & Nowcasting, Nowcasting, Data
Assimilation, and Seasonal, Climate & Coupled Earth-System Modeling) are
not part of the current session. They are kept in
[`backup/earth2studio/`](backup/README.md).

## Prerequisites

Basic Python/Jupyter, plus a background in *either* meteorology *or*
machine learning. Material targets Earth2Studio **0.19.0a0**, the
commit pinned in `environment/brev.sh` (`d654ad2`).

## ⌨️ Getting set up

Clone and serve the course site locally:

```bash
git clone https://github.com/SepidehKhajehei/earth2-academy.git
cd earth2-academy
pip install -r requirements.txt   # or: uv sync
mkdocs serve
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000).

### Running the notebooks

The notebooks need an NVIDIA GPU (1x H100 80 GB recommended) and
Earth2Studio with several model extras. The easiest path is the NVIDIA
Brev launchable, which uses `docker-compose.yml` to start
`nvcr.io/nvidia/pytorch:26.06-py3`, runs `environment/brev.sh` to install
Earth2Studio, sets up a separate PhysicsNeMo 1.3 kernel for session 1, and
opens JupyterLab in `docs/notebooks/` on port 8888.
To build the same environment yourself, run `environment/brev.sh` inside
that container image (see `environment/README.md`).

Run the notebooks in order: in session 1, the inference notebook uses the
model exported by the training notebook; in session 2, chapter 3 reads the
forecast that chapter 2 writes to `/workspace/data`. Session 1 notebooks use
the "StormCast (PhysicsNeMo 1.3)" kernel.

## Acknowledgments

This course builds on NVIDIA's GTC 2025 Earth-2 lab, *Applying AI Weather
Models With NVIDIA Earth-2* (DLIT71336), and its public notebooks at
[openhackathons-org/End-to-End-AI-for-Science](https://github.com/openhackathons-org/End-to-End-AI-for-Science).
See `docs/resources.md` for the full catalog of primary sources and
related trainings this course draws on.

## License

Course materials are licensed under [Apache 2.0](LICENSE).
