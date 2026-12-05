"""Download model weights into the Earth2Studio cache at instance setup.

Learners otherwise download them live in the notebooks, where anonymous
HuggingFace downloads can hit rate limits and stall in "Retrying ..." loops.
Going through each model's own Package fills the cache exactly as the
notebooks expect, so `load_model(load_default_package())` finds the files and
skips the download. Set HF_TOKEN in the Brev environment to download with a
higher rate limit.
"""

import sys
import time

from earth2studio.models.auto import Package
from earth2studio.models.px import AIFSENS

FILES = [
    (AIFSENS.load_default_package, "aifs-ens-crps-1.0.ckpt"),
    (
        lambda: Package(
            "https://get.ecmwf.int/repository/earthkit/regrid/db/1/mir_16_linear",
            cache_options={
                "cache_storage": Package.default_cache(
                    "aifs-ens-1.0/interpolation_matrix"
                ),
                "same_names": True,
            },
        ),
        "9533e90f8433424400ab53c7fafc87ba1a04453093311c0b5bd0b35fedc1fb83.npz",
    ),
    (
        lambda: Package(
            "https://get.ecmwf.int/repository/earthkit/regrid/db/1/mir_16_linear/",
            cache_options={
                "cache_storage": Package.default_cache(
                    "aifs-ens-1.0/inverse_interpolation_matrix"
                ),
                "same_names": True,
            },
        ),
        "7f0be51c7c1f522592c7639e0d3f95bcbff8a044292aa281c1e73b842736d9bf.npz",
    ),
]

failed = 0
for make_package, name in FILES:
    for attempt in range(1, 4):
        try:
            path = make_package().resolve(name)
            print(f"prefetch ok: {path}", flush=True)
            break
        except Exception as e:  # noqa: BLE001
            print(f"prefetch {name} attempt {attempt} failed: {e}", flush=True)
            time.sleep(30 * attempt)
    else:
        failed += 1

sys.exit(1 if failed else 0)
