# Earth2Academy

[![Made with Jupyter](https://img.shields.io/badge/Made%20with-Jupyter-green?style=flat-square&logo=Jupyter&color=green)](https://jupyter.org/try)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg?style=flat-square)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg?style=flat-square)](pyproject.toml)

**Welcome to Earth2Academy!**

A hands-on training course on building AI inference workflows with
[Earth2Studio](https://github.com/NVIDIA/earth2studio), NVIDIA's open-source
framework for AI weather and climate models.

The materials and notebooks in this course live in `docs/` and can be
served locally as an MkDocs Material site (see below).

## Course Outline

The course is organized into modules under `docs/notebooks/`. Workshop pages
under `docs/workshops/` pick modules and put them in order for an event.

### Earth2Studio: AI weather and climate workflows

`docs/notebooks/earth2studio/`

1. [Welcome to NVIDIA Earth-2](docs/notebooks/earth2studio/01-welcome-and-introduction.ipynb)
2. [Medium-Range Forecasting](docs/notebooks/earth2studio/02-medium-range-forecasting.ipynb)
3. [Exploration and Validation](docs/notebooks/earth2studio/03-exploration-and-validation.ipynb)
4. [Downscaling Pipeline](docs/notebooks/earth2studio/04-downscaling-pipeline.ipynb)

### StormCast: training a regional model with PhysicsNeMo

`docs/notebooks/stormcast/`, adapted from the GTC 2026 lab *Hands-On with
Earth-2* (see that folder's README).

1. [Training StormCast with PhysicsNeMo](docs/notebooks/stormcast/01-training.ipynb): build a small HRRR/ERA5 dataset
   and train a mini StormCast diffusion model over the San Francisco Bay Area
2. [Running Nowcasting with StormCast](docs/notebooks/stormcast/02-inference.ipynb): run the trained model in
   Earth2Studio

Run the notebooks of a module in order: Earth2Studio notebook 3 reads the
forecast that notebook 2 writes, and the StormCast inference notebook uses the
model exported by the training notebook.

Chapters 5 to 8 of the Earth2Studio module (Severe Weather & Nowcasting,
Nowcasting, Data Assimilation, and Seasonal, Climate & Coupled Earth-System
Modeling) are not part of the current course. They are kept in
`backup/session-2-earth2studio/`.

## Prerequisites

Basic Python and Jupyter, plus a background in *either* meteorology *or*
machine learning.

## ⌨️ Getting set up

### Browse the course site locally

Clone the repository and serve the site:

```bash
git clone https://github.com/SepidehKhajehei/earth2-academy.git
cd earth2-academy
pip install -r requirements.txt   # or: uv sync
mkdocs serve
```

Then open <http://127.0.0.1:8000>.

### Run the notebooks

The notebooks need an NVIDIA GPU (1x H100 80 GB recommended) and Earth2Studio
with several model extras. They target a pre-1.0 Earth2Studio, pinned in
`environment/brev.sh`.

The supported path is NVIDIA Brev: `docker-compose.yml` starts
`nvcr.io/nvidia/pytorch:26.06-py3` and runs `environment/brev.sh`, which
installs Earth2Studio, creates the "StormCast (PhysicsNeMo 1.3)" kernel used
by the StormCast notebooks, and opens JupyterLab in `docs/notebooks/` on port
8888. To build the same environment yourself, run `environment/brev.sh`
inside that container image. See `environment/README.md`.

The notebooks download models and data live. `brev.sh` also saves a fallback
copy in the background (about 10 GB), which the Earth2Studio notebooks use
whenever a live download fails or stalls. To run that step yourself:

```bash
export E2A_PREFETCH_DIR=/workspace/data/prefetch   # the default location
EARTH2STUDIO_CACHE="$E2A_PREFETCH_DIR/cache" python environment/prefetch.py
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `docs/notebooks/<module>/` | Course notebooks, one folder per module, rendered by `mkdocs-jupyter` (not executed at build time) |
| `docs/workshops/`, `docs/resources.md` | Workshop pages and links to prior trainings |
| `docs/assets/`, `overrides/` | Theme CSS, logos, and MkDocs Material template overrides |
| `environment/`, `docker-compose.yml` | GPU environment setup for NVIDIA Brev, and the download prefetch script |
| `mkdocs.yml` | Site configuration and navigation |
| `Dockerfile`, `environment/Dockerfile` | CPU image that serves the site, and a GPU image for the notebooks |
| `backup/` | Notebooks removed from the current course, kept for reference |
| `.pre-commit-config.yaml` | Lint hooks, including `nbstripout` to keep notebook outputs out of git |

## Contributing

1. Create a branch for your changes:
   ```bash
   git checkout -b my-new-session
   ```
2. Install the hooks so notebook outputs are stripped before commit:
   ```bash
   pip install pre-commit && pre-commit install
   ```
3. Add or edit a notebook under `docs/notebooks/<module>/` and list it in the `nav`
   section of `mkdocs.yml`.
4. Check the site builds cleanly:
   ```bash
   mkdocs build --strict
   ```
5. Push your branch and open a pull request.

## Support

If you have questions or find a problem, please
[open a GitHub issue](https://github.com/SepidehKhajehei/earth2-academy/issues/new).

## License

Course materials are licensed under [Apache 2.0](LICENSE).
