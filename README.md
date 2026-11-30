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

Fourteen sessions across five tracks — Foundations, Forecasting,
Advanced Earth-System Workflows, Severe Weather & Nowcasting, and Data
Assimilation.

### Foundations
1. Welcome & Earth2Studio Vision
2. Science of AI Weather & Earth-System Modeling
3. Earth2Studio Software Architecture, Models & Observations
4. Earth2Studio Data & I/O

### Forecasting
5. Hands-On: Your First Earth2 Forecast
6. Forecast Analysis & Visualization
7. Medium-Range Forecasting
8. Ensembles & Uncertainty Quantification

### Advanced Earth-System Workflows
9. Downscaling & Super-Resolution
12. Seasonal, Climate & Coupled Earth-System Modeling
13. Forecast Verification & Evaluation

### Severe Weather & Nowcasting
10. Severe Weather & Nowcasting
14. Nowcasting

### Data Assimilation
11. Data Assimilation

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

### Running the lab notebooks

Three session notebooks (05 first forecast, 13 validation, 09
downscaling) contain NVIDIA's GTC 2025 Earth-2 lab exercises in full
plus marked Earth2Academy additions. Unlike the other sessions, these
need a GPU and Earth2Studio
with the `sfno`, `corrdiff`, `precip-afno-v2`, `perturbation`,
`statistics` and `data` extras:

```bash
pip install -r requirements-notebooks.txt   # see file header for torch-harmonics/makani
cd docs/notebooks && E2A_DATA=./data jupyter lab
```

## Acknowledgments

This course builds on NVIDIA's GTC 2025 Earth-2 lab, *Applying AI Weather
Models With NVIDIA Earth-2* (DLIT71336), and its public notebooks at
[openhackathons-org/End-to-End-AI-for-Science](https://github.com/openhackathons-org/End-to-End-AI-for-Science).
See `docs/resources.md` for the full catalog of primary sources and
related trainings this course draws on.

## License

Course materials are licensed under [Apache 2.0](LICENSE).
