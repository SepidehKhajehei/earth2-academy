"""Prefetch every model and data request in Session 2, chapters 1-4.

Run at instance setup (brev.sh) with EARTH2STUDIO_CACHE pointing into the
prefetch directory, so this copy is kept separate from the live cache the
notebooks use. The notebooks still download live first; utils/fallback.py
loads this copy only when a live download fails or stalls.

Keep the REQUESTS below in sync with the notebooks: same times, variables,
lead times, and fallback names as the `with_fallback(..., "<name>")` calls.
"""

import os
import sys
import time
import traceback

import numpy as np

# Be more patient with ECMWF here than in class (set before importing fallback).
os.environ.setdefault("E2A_ECMWF_RETRIES", "10")
os.environ.setdefault("E2A_ECMWF_RETRY_AFTER", "30")

NOTEBOOK_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "docs", "notebooks", "session-2-earth2studio"
)
sys.path.insert(0, NOTEBOOK_DIR)

import torch  # noqa: E402
import xarray as xr  # noqa: E402
from earth2studio.data import (  # noqa: E402
    ARCO_ERA5,
    GFS,
    IFS,
    IFS_FX,
    NCAR_ERA5,
    WB2Climatology,
    fetch_data,
)
from earth2studio.lexicon import IFSLexicon  # noqa: E402
from earth2studio.models.auto import Package  # noqa: E402
from earth2studio.models.dx import CorrDiffCosmoEra5  # noqa: E402
from earth2studio.models.px import AIFSENS, Aurora1p5Ensemble  # noqa: E402
from utils.fallback import PREFETCH_DIR, data_path, save_prefetched  # noqa: E402

failed: list[str] = []


def attempt(label, fn, tries=3):
    for i in range(1, tries + 1):
        try:
            t0 = time.time()
            out = fn()
            print(f"ok   {label} ({time.time() - t0:.0f} s)", flush=True)
            return out
        except Exception:  # noqa: BLE001
            print(f"FAIL {label} (attempt {i}/{tries})", flush=True)
            traceback.print_exc()
            time.sleep(30 * i)
    failed.append(label)
    return None


def H(h):
    return np.timedelta64(h, "h")


# --- Models -------------------------------------------------------------------

# AIFSENS.load_model() fetches four invariant fields from IFS on the "aws"
# mirror, which has returned 503 for this file. Build its cache file from
# Google first (load_model() uses the cached file if it exists).
def aifs_invariants():
    path = os.path.join(Package.default_cache("aifs-ens-1.0"), "invariants.pt")
    if os.path.exists(path):
        return
    errors = []
    for source in ["google", "aws"]:
        try:
            x, _ = fetch_data(
                source=IFS(source=source, cache=True, verbose=False),
                time=np.array([np.datetime64("2026-01-01T00:00:00")]),
                variable=["lsm", "sdor", "slor", "z"],
            )
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(x.squeeze(), path)
            return
        except Exception as e:  # noqa: BLE001
            errors.append(f"{source}: {e}")
    raise RuntimeError("; ".join(errors))


attempt("AIFS-ENS invariants", aifs_invariants)
aifs = attempt("AIFS-ENS model", lambda: AIFSENS.load_model(AIFSENS.load_default_package()))
aifs_ic = aifs.input_coords() if aifs is not None else None
del aifs

aurora = attempt(
    "Aurora 1.5 ensemble model",
    lambda: Aurora1p5Ensemble.load_model(Aurora1p5Ensemble.load_default_package()),
)
aurora_ic = aurora.input_coords() if aurora is not None else None
del aurora

attempt(
    "CorrDiff COSMO-ERA5 model",
    lambda: CorrDiffCosmoEra5.load_model(
        CorrDiffCosmoEra5.load_default_package(), mode="diffusion", resolution="rea6"
    ),
)

# --- Data -----------------------------------------------------------------------
# (name, source, start times, variables, lead times). For analysis sources the
# notebooks fetch start + lead; for forecast sources (IFS_FX) start and lead.

BERYL = np.datetime64("2024-07-04T00:00")
REQUESTS = []
if aifs_ic is not None:
    aifs_vars, aifs_leads = list(aifs_ic["variable"]), aifs_ic["lead_time"]
    REQUESTS += [
        # ch1: run.deterministic(["2026-09-01"], 16, AIFSENS, IFS)
        ("ifs", IFS, [np.datetime64("2026-09-01T00:00")], aifs_vars, aifs_leads),
        # ch2: run.ensemble from ARCO ERA5, Hurricane Beryl
        ("arco_era5", ARCO_ERA5, [BERYL], aifs_vars, aifs_leads),
        # ch4: AIFS-ENS initial condition from IFS
        ("ifs", IFS, [np.datetime64("2026-07-10T06:00")], aifs_vars, aifs_leads),
    ]
if aurora_ic is not None:
    # ch2: Aurora ensemble from ARCO ERA5
    REQUESTS.append(("arco_era5", ARCO_ERA5, [BERYL], list(aurora_ic["variable"]), aurora_ic["lead_time"]))

ch2_times = [np.datetime64("2023-03-24T12:00"), np.datetime64("2024-06-17T18:00")]
ch2_vars = ["t2m", "tcwv", "u10m", "v10m"]
ch3_leads = np.array([H(6 * i) for i in range(33)])  # 32 six-hour steps from chapter 2
ch3_vars = ["t2m", "u10m", "z500"]
ch4_leads = np.array([H(6 * i) for i in range(13)])
ch4_vars = [v for v in ["u10m", "v10m", "t2m", "q2m", "fg10m"] if v in IFSLexicon.VOCAB]
REQUESTS += [
    ("arco_era5", ARCO_ERA5, ch2_times, ch2_vars, [H(0)]),  # ch2 exploring ERA5
    ("gfs", GFS, ch2_times, ch2_vars, [H(0)]),  # ch2 exploring GFS
    ("ncar_era5", NCAR_ERA5, [np.datetime64("2026-03-01T00:00")], ["u10m", "v10m"], [H(0)]),  # ch2
    ("arco_era5", ARCO_ERA5, [BERYL], ch3_vars, ch3_leads),  # ch3 verification
    ("wb2_climatology", WB2Climatology, [BERYL], ch3_vars, ch3_leads),  # ch3 ACC
    ("ifs_fx", IFS_FX, [np.datetime64("2026-07-10T06:00")], ch4_vars, ch4_leads),  # ch4 comparison
]

sources = {}


def have(name, t, variables):
    path = data_path(name, t)
    if not os.path.exists(path):
        return False
    with xr.open_dataarray(path) as da:
        return set(variables) <= set(map(str, da["variable"].values))


def make(cls):
    if cls not in sources:
        sources[cls] = cls(source="google") if cls in (IFS, IFS_FX) else cls()
    return sources[cls]


for name, cls, starts, variables, leads in REQUESTS:
    for start in starts:
        if cls is IFS_FX:
            todo = [ld for ld in leads if not os.path.exists(data_path(name, start, ld))]
            if todo:
                attempt(
                    f"{name} {start} {len(todo)} leads",
                    lambda: save_prefetched(name, make(cls)([start], np.array(todo), variables)),
                )
            continue
        for lead in leads:
            t = start + lead
            if have(name, t, variables):
                continue
            label = f"{name} {t} ({len(variables)} variables)"
            attempt(label, lambda: save_prefetched(name, make(cls)([t], variables)))

print(f"prefetch finished; data in {PREFETCH_DIR}", flush=True)
if failed:
    print("FAILED:\n  " + "\n  ".join(failed), flush=True)
    sys.exit(1)
