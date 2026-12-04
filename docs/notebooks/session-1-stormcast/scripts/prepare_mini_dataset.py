"""Build the small StormCast-mini dataset used by the session-1 notebooks.

Downloads a few days of hourly HRRR (u10m, v10m, t2m) and ERA5 (26 variables)
for a 64 x 64 HRRR window around San Jose, CA, and writes the layout expected
by ``datasets/data_loader_hrrr_era5_mini.py``:

    <data_dir>/era5/train/2024.zarr   <data_dir>/era5/val/2025.zarr
    <data_dir>/hrrr/train/2024.zarr   <data_dir>/hrrr/val/2025.zarr
    <data_dir>/hrrr/invariants.zarr
    <data_dir>/era5/stats/{means,stds}.npy
    <data_dir>/hrrr/stats/{means,stds}.npy

The full GTC 2026 lab used a year of data; this keeps the download to a few
minutes so the lab can run on a fresh cloud instance.

Usage: python scripts/prepare_mini_dataset.py [--data-dir /data] [--force]
"""

import argparse
import fcntl
import os
import shutil

import numpy as np
import xarray as xr
from scipy.ndimage import uniform_filter

from earth2studio.data import HRRR

try:  # earth2studio >= 0.13
    from earth2studio.data import ARCO_ERA5 as ERA5Source
except ImportError:  # older releases
    from earth2studio.data import ARCO as ERA5Source

# HRRR window around San Jose; must match StormCastMini.load_model defaults
# (hrrr_lat_lim=(549, 613), hrrr_lon_lim=(157, 221)).
Y0, Y1, X0, X1 = 549, 613, 157, 221
SAN_JOSE = (37.3382, -121.8863)
ERA5_HALF_WINDOW = 8  # 16 x 16 ERA5 points (4 deg) around San Jose

HRRR_VARIABLES = ["u10m", "v10m", "t2m"]
ERA5_VARIABLES = [
    "u10m", "v10m", "t2m", "tcwv", "sp", "msl",
    "u1000", "u850", "u500", "u250", "v1000", "v850", "v500", "v250",
    "z1000", "z850", "z500", "z250", "t1000", "t850", "t500", "t250",
    "q1000", "q850", "q500", "q250",
]

SPLITS = {
    # split: (zarr name, first hour, number of hourly samples)
    "train": ("2024", "2024-07-01T00:00", 72),
    "val": ("2025", "2025-07-01T00:00", 24),
}
CHUNK_HOURS = 12


def hourly(start: str, n: int) -> np.ndarray:
    t0 = np.datetime64(start, "ns")
    return t0 + np.arange(n) * np.timedelta64(1, "h")


def write_zarr(ds: xr.Dataset, path: str) -> None:
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ds.to_zarr(path, mode="w", consolidated=True)


def fetch_hrrr(times: np.ndarray) -> xr.Dataset:
    source = HRRR(cache=False, verbose=False)
    parts = []
    for i in range(0, len(times), CHUNK_HOURS):
        da = source(times[i : i + CHUNK_HOURS], HRRR_VARIABLES)
        parts.append(da.isel(hrrr_y=slice(Y0, Y1), hrrr_x=slice(X0, X1)).load())
        print(f"  HRRR {str(times[i])[:13]} ... done", flush=True)
    da = xr.concat(parts, dim="time")
    return xr.Dataset(
        {"HRRR": (("time", "channel", "y", "x"), da.values.astype(np.float32))},
        coords={
            "time": da.time.values,
            "channel": HRRR_VARIABLES,
            "latitude": (("y", "x"), da.lat.values),
            "longitude": (("y", "x"), da.lon.values % 360),
        },
    )


def era5_window() -> tuple[slice, slice]:
    lat = np.linspace(90, -90, 721)
    lon = np.linspace(0, 360, 1440, endpoint=False)
    i = int(np.argmin(np.abs(lat - SAN_JOSE[0])))
    j = int(np.argmin(np.abs(lon - SAN_JOSE[1] % 360)))
    h = ERA5_HALF_WINDOW
    return slice(i - h, i + h), slice(j - h, j + h)


def fetch_era5(times: np.ndarray) -> xr.Dataset:
    source = ERA5Source(cache=False, verbose=False)
    lat_win, lon_win = era5_window()
    parts = []
    for i in range(0, len(times), CHUNK_HOURS):
        da = source(times[i : i + CHUNK_HOURS], ERA5_VARIABLES)
        parts.append(da.isel(lat=lat_win, lon=lon_win).load())
        print(f"  ERA5 {str(times[i])[:13]} ... done", flush=True)
    da = xr.concat(parts, dim="time")
    return xr.Dataset(
        {"data": (("time", "channel", "latitude", "longitude"), da.values.astype(np.float32))},
        coords={
            "time": da.time.values,
            "channel": ERA5_VARIABLES,
            "latitude": da.lat.values,
            "longitude": da.lon.values % 360,
        },
    )


def build_invariants() -> xr.Dataset:
    da = HRRR(cache=False, verbose=False)(np.array([np.datetime64("2024-07-01T00:00", "ns")]), ["lsm", "z"])
    da = da.isel(time=0, hrrr_y=slice(Y0, Y1), hrrr_x=slice(X0, X1)).load()
    lsm = da.sel(variable="lsm").values.astype(np.float32)
    elev = da.sel(variable="z").values.astype(np.float32)
    mean = uniform_filter(elev, size=3, mode="nearest")
    var = uniform_filter(elev**2, size=3, mode="nearest") - mean**2
    coords = {"latitude": (("y", "x"), da.lat.values), "longitude": (("y", "x"), da.lon.values % 360)}
    return xr.Dataset(
        {
            "lsm_mean": (("y", "x"), lsm),
            "elev_mean": (("y", "x"), elev),
            "elev_std": (("y", "x"), np.sqrt(np.clip(var, 0, None)).astype(np.float32)),
        },
        coords=coords,
    )


def save_stats(values: np.ndarray, out_dir: str) -> None:
    """Per-channel mean/std over (time, y, x) for a [time, channel, y, x] array."""
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "means.npy"), values.mean(axis=(0, 2, 3)).astype(np.float32))
    np.save(os.path.join(out_dir, "stds.npy"), values.std(axis=(0, 2, 3)).astype(np.float32))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default=os.environ.get("STORMCAST_DATA_DIR", "/data"))
    parser.add_argument("--force", action="store_true", help="rebuild even if the dataset exists")
    args = parser.parse_args()
    d = args.data_dir
    os.makedirs(d, exist_ok=True)
    done_flag = os.path.join(d, ".prepared")
    # Serialise concurrent runs (e.g. the startup script and a notebook cell):
    # a second run waits here, then finds the finished dataset.
    lock = open(os.path.join(d, ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Another dataset build is running; waiting for it to finish...", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
    if os.path.exists(done_flag) and not args.force:
        print(f"Dataset already prepared in {d} (use --force to rebuild).")
        return

    print("Invariants (HRRR land mask + terrain)...", flush=True)
    write_zarr(build_invariants(), os.path.join(d, "hrrr", "invariants.zarr"))

    for split, (name, start, n) in SPLITS.items():
        times = hourly(start, n)
        print(f"{split}: {n} hourly samples from {start}", flush=True)
        hrrr = fetch_hrrr(times)
        era5 = fetch_era5(times)
        write_zarr(hrrr, os.path.join(d, "hrrr", split, f"{name}.zarr"))
        write_zarr(era5, os.path.join(d, "era5", split, f"{name}.zarr"))
        if split == "train":
            save_stats(hrrr["HRRR"].values, os.path.join(d, "hrrr", "stats"))
            save_stats(era5["data"].values, os.path.join(d, "era5", "stats"))

    open(done_flag, "w").close()
    print(f"Done. Dataset written to {d}")


if __name__ == "__main__":
    main()
