FROM nvcr.io/nvidia/pytorch:26.06-py3

WORKDIR /workspace/exercises

ENV EARTH2STUDIO_CACHE=/workspace/earth2cache \
    EARTH2STUDIO_PACKAGE_TIMEOUT=1200 \
    NGC_CLI_ORG=no-org \
    NGC_CLI_TEAM=no-team \
    LOGURU_LEVEL=INFO
ENV DEBIAN_FRONTEND=noninteractive \
    NATTEN_CUDA_ARCH=9.0 \
    NATTEN_N_WORKERS=8
ENV E2S_TAG=0602bd509e5f796b594a5eb55322b3f26459dc65
ENV E2S_EXTRAS=aifsens,aurora,cosmo,cyclone,da-cosmo,da-healda,da-interp,data,statistics,stormcast-conus,stormscope,utils,windgust-afno

# Install dependencies
COPY --from=ghcr.io/astral-sh/uv:0.12.1 /uv /uvx /bin/

# The base image contains torch==2.13.0 with patches
RUN uv pip install --system --break-system-packages "natten==0.21.7+torch2130cu132" -f https://whl.natten.org

RUN uv pip install --system --break-system-packages --upgrade \
    ipywidgets \
    jupyterlab
RUN uv pip install --system --break-system-packages \
    --no-build-isolation-package earth2grid \
    "earth2studio[${E2S_EXTRAS}] @ git+https://github.com/swbg/earth2studio.git@${E2S_TAG}"
RUN uv pip install --system --break-system-packages \
    cartopy \
    seaborn \
    windpowerlib==0.2.2
RUN uv pip uninstall --system --break-system-packages \
    jupyterlab-code-formatter \
    jupyterlab-tensorboard-pro

RUN python -c "import earth2studio; print('earth2studio', earth2studio.__version__)" && \
    python -c "import natten; print(natten.HAS_LIBNATTEN)" && \
    python -c "import flash_attn; print('flash_attn', flash_attn.__version__)"
