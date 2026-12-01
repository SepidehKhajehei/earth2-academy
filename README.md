# Earth2Academy

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Welcome to Earth2Academy! A hands-on training course on building AI
inference workflows with [Earth2Studio](https://github.com/NVIDIA/earth2studio),
NVIDIA's open-source framework for AI weather and climate models.

The materials and notebooks in this course live in `docs/` and can be
served locally as an MkDocs Material site (see below). The notebooks are
in `docs/notebooks/`.

## Course Outline

Eight hands-on chapters, each a Jupyter notebook in `docs/notebooks/`:

### Forecasting
1. Welcome to NVIDIA Earth-2
2. Medium-Range Forecasting
3. Exploration and Validation
4. Downscaling Pipeline

### Severe Weather & Nowcasting
5. Severe Weather & Nowcasting
6. Nowcasting

### Data Assimilation
7. Data Assimilation

### Seasonal & Climate
8. Seasonal, Climate & Coupled Earth-System Modeling

## Prerequisites

Basic Python/Jupyter, plus a background in *either* meteorology *or*
machine learning. Material targets Earth2Studio **0.18.0**.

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
Earth2Studio, and opens JupyterLab in `docs/notebooks/` on port 8888.
To build the same environment yourself, run `environment/brev.sh` inside
that container image (see `environment/README.md`).

Run the chapters in order: chapter 3 reads the forecast that chapter 2
writes to `/workspace/data`.

## Acknowledgments

This course builds on NVIDIA's GTC 2025 Earth-2 lab, *Applying AI Weather
Models With NVIDIA Earth-2* (DLIT71336), and its public notebooks at
[openhackathons-org/End-to-End-AI-for-Science](https://github.com/openhackathons-org/End-to-End-AI-for-Science).
See `docs/resources.md` for the full catalog of primary sources and
related trainings this course draws on.

## License

Course materials are licensed under [Apache 2.0](LICENSE).
