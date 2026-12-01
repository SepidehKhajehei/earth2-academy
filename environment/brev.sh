#!/usr/bin/env bash
set -euo pipefail

# Persist the runtime environment for future login shells.
cat > /etc/profile.d/earth2studio.sh <<'EOF'
export EARTH2STUDIO_CACHE=/workspace/data/earth2cache
export EARTH2STUDIO_PACKAGE_TIMEOUT=1200
export NGC_CLI_ORG=no-org
export NGC_CLI_TEAM=no-team
export LOGURU_LEVEL=INFO
export E2A_DATA=/workspace/data
EOF
chmod 644 /etc/profile.d/earth2studio.sh
source /etc/profile.d/earth2studio.sh

# Locate the cloned repo: next to this script, or wherever Brev cloned it.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)"
REPO_DIR=""
for d in "${SCRIPT_DIR}/.." /workspace/earth2academy /workspace/earth2-academy /home/*/earth2-academy /home/*/earth2academy /root/earth2-academy "$PWD"; do
    if [[ -d "$d/docs/notebooks" ]]; then REPO_DIR="$(cd "$d" && pwd)"; break; fi
done
if [[ -z "$REPO_DIR" ]]; then
    REPO_DIR=/workspace/earth2academy
    git clone --depth 1 https://github.com/SepidehKhajehei/earth2-academy.git "$REPO_DIR"
fi
NOTEBOOK_DIR="$REPO_DIR/docs/notebooks"
mkdir -p /workspace/data "$EARTH2STUDIO_CACHE"

export E2S_TAG=d654ad243d54a69b3d0251275dc29e0c96d402a1
export E2S_EXTRAS=aifsens,aurora,cosmo,cyclone,da-cosmo,da-healda,da-interp,data,statistics,stormcast-conus,stormscope,utils,windgust-afno

curl -LsSf https://astral.sh/uv/0.13.1/install.sh |
    env UV_UNMANAGED_INSTALL=/usr/local/bin sh

# The base image contains torch==2.13.0 with patches.
uv pip install --system --break-system-packages \
    'natten==0.21.7+torch2130cu132' -f https://whl.natten.org

uv pip install --system --break-system-packages \
    --no-build-isolation-package earth2grid \
    "earth2studio[${E2S_EXTRAS}] @ git+https://github.com/NVIDIA/earth2studio.git@${E2S_TAG}"
uv pip install --system --break-system-packages \
    cartopy \
    ipywidgets \
    jupyterlab \
    seaborn \
    windpowerlib==0.2.2
uv pip uninstall --system --break-system-packages \
    jupyterlab-code-formatter \
    jupyterlab-tensorboard-pro

python -c "import earth2studio; print('earth2studio', earth2studio.__version__)"
python -c "import natten; print(natten.HAS_LIBNATTEN)"
python -c "import flash_attn; print('flash_attn', flash_attn.__version__)"

cd "$NOTEBOOK_DIR"
exec jupyter lab \
    --ip 0.0.0.0 \
    --allow-root \
    --no-browser \
    --ServerApp.root_dir="$NOTEBOOK_DIR" \
    --ServerApp.token="" \
    --ServerApp.password=""
