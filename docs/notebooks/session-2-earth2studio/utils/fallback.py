"""Live download first, prefetched copy as a fallback.

Every model and data source in chapters 1-4 downloads from a remote server
(HuggingFace, ECMWF open data, Google Cloud, NCAR, NOAA). With many learners
at once, a server can throttle or stall, and some clients then retry for a very
long time. The helpers here try the live download first; if it fails or takes
longer than a time limit, they load the copy that `environment/prefetch.py`
saved at instance setup, and print a short note.

    model = load_model(AIFSENS)                     # instead of AIFSENS.load_model(AIFSENS.load_default_package())
    arco_era5 = with_fallback(ARCO_ERA5(), "arco_era5")

Settings (environment variables):
    E2A_PREFETCH_DIR   where setup saved the copies (default /workspace/data/prefetch)
    E2A_DATA_TIMEOUT   seconds before a data request falls back (default 300)
    E2A_MODEL_TIMEOUT  seconds before a model load falls back (default 900)
"""

from __future__ import annotations

import inspect
import os
import threading
from collections.abc import Callable
from typing import Any

import ecmwf.opendata.client as opendata_client
import numpy as np
import pandas as pd
import xarray as xr

PREFETCH_DIR = os.environ.get("E2A_PREFETCH_DIR", "/workspace/data/prefetch")
DATA_TIMEOUT = float(os.environ.get("E2A_DATA_TIMEOUT", 300))
MODEL_TIMEOUT = float(os.environ.get("E2A_MODEL_TIMEOUT", 900))

# ECMWF's open-data client retries a failing request 500 times, 120 s apart,
# which looks like a hung cell. Fail after a few short retries instead, so the
# fallback can take over.
if not getattr(opendata_client.Client, "_e2a_patched", False):
    _client_init = opendata_client.Client.__init__

    def _fast_fail_init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs.setdefault("maximum_retries", int(os.environ.get("E2A_ECMWF_RETRIES", 3)))
        kwargs.setdefault("retry_after", int(os.environ.get("E2A_ECMWF_RETRY_AFTER", 10)))
        _client_init(self, *args, **kwargs)

    opendata_client.Client.__init__ = _fast_fail_init
    opendata_client.Client._e2a_patched = True


def _note(msg: str) -> None:
    print(f"[fallback] {msg}", flush=True)


def _run_with_timeout(fn: Callable[[], Any], timeout: float) -> Any:
    """Run fn() in a worker thread; raise TimeoutError if it takes too long.

    A timed-out call keeps running in the background (Python can't stop a
    thread), but its result is ignored.
    """
    result: dict[str, Any] = {}

    def target() -> None:
        try:
            result["value"] = fn()
        except BaseException as e:  # noqa: BLE001
            result["error"] = e

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError(f"no result after {timeout:.0f} s")
    if "error" in result:
        raise result["error"]
    return result["value"]


# --- Models -------------------------------------------------------------------


def prefetch_cache_dir() -> str:
    return os.path.join(PREFETCH_DIR, "cache")


def load_model(model_cls: Any, *args: Any, timeout: float | None = None, **kwargs: Any) -> Any:
    """`model_cls.load_model(model_cls.load_default_package(), ...)` with a fallback.

    The fallback loads the same package from the prefetched Earth2Studio cache.
    After one fallback, later loads of that model on this instance go straight
    to the prefetched copy.
    """

    def load() -> Any:
        return model_cls.load_model(model_cls.load_default_package(), *args, **kwargs)

    name = model_cls.__name__
    marker = os.path.join(PREFETCH_DIR, f".use-prefetched-{name}")
    if not os.path.exists(marker):
        try:
            return _run_with_timeout(load, timeout or MODEL_TIMEOUT)
        except Exception as e:  # noqa: BLE001
            _note(f"live download of {name} failed ({type(e).__name__}: {e}).")
            try:
                open(marker, "w").close()
            except OSError:
                pass
    _note(f"loading {name} from the copy prefetched at setup.")
    previous = os.environ.get("EARTH2STUDIO_MODEL_CACHE")
    os.environ["EARTH2STUDIO_MODEL_CACHE"] = prefetch_cache_dir()
    try:
        return load()
    finally:
        if previous is None:
            os.environ.pop("EARTH2STUDIO_MODEL_CACHE", None)
        else:
            os.environ["EARTH2STUDIO_MODEL_CACHE"] = previous


# --- Data -----------------------------------------------------------------------


def _times(time: Any) -> np.ndarray:
    return np.atleast_1d(pd.to_datetime(np.atleast_1d(time)).values.astype("datetime64[ns]"))


def _leads(lead_time: Any) -> np.ndarray:
    return np.atleast_1d(pd.to_timedelta(np.atleast_1d(lead_time)).values.astype("timedelta64[ns]"))


def _variables(variable: Any) -> list[str]:
    return [str(v) for v in np.atleast_1d(variable)]


def data_path(name: str, time: np.datetime64, lead: np.timedelta64 | None = None) -> str:
    key = pd.Timestamp(time).strftime("%Y%m%dT%H%M")
    if lead is not None:
        key += f"_{int(pd.Timedelta(lead).total_seconds() // 3600):+04d}h"
    return os.path.join(PREFETCH_DIR, "data", name, f"{key}.nc")


def save_prefetched(name: str, da: xr.DataArray) -> None:
    """Split a fetched DataArray into one file per time (and lead time), adding
    variables to any file that already exists. Used by environment/prefetch.py."""
    leads = da["lead_time"].values if "lead_time" in da.dims else [None]
    for t in da["time"].values:
        for lead in leads:
            part = da.sel(time=[t]) if lead is None else da.sel(time=[t], lead_time=[lead])
            path = data_path(name, t, lead)
            if os.path.exists(path):
                old = xr.load_dataarray(path, decode_timedelta=True)
                new_vars = [v for v in part["variable"].values if v not in old["variable"].values]
                if not new_vars:
                    continue
                part = xr.concat([old, part.sel(variable=new_vars)], dim="variable")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            part.name = "data"
            part.attrs = {}
            part.to_netcdf(path + ".tmp", format="NETCDF4")
            os.replace(path + ".tmp", path)


def load_prefetched(name: str, time: Any, variable: Any, lead_time: Any = None) -> xr.DataArray:
    variables = _variables(variable)
    leads = None if lead_time is None else _leads(lead_time)
    per_time = []
    for t in _times(time):
        if leads is None:
            da = xr.load_dataarray(data_path(name, t), decode_timedelta=True)
        else:
            da = xr.concat(
                [xr.load_dataarray(data_path(name, t, lead), decode_timedelta=True) for lead in leads],
                dim="lead_time",
            )
        per_time.append(da.sel(variable=variables))
    out = xr.concat(per_time, dim="time")
    out.name = None
    return out


class _Fallback:
    def __init__(self, source: Any, name: str, timeout: float | None = None):
        self.source = source
        self.name = name
        self.timeout = timeout or DATA_TIMEOUT
        self.use_prefetched = False

    def _fetch(self, live: Callable[[], xr.DataArray], prefetched: Callable[[], xr.DataArray]) -> xr.DataArray:
        if not self.use_prefetched:
            try:
                return _run_with_timeout(live, self.timeout)
            except Exception as e:  # noqa: BLE001
                _note(
                    f"live download from {type(self.source).__name__} failed "
                    f"({type(e).__name__}: {e}); using data prefetched at setup."
                )
                # Stay on the prefetched copy for the rest of this session, so a
                # stalled server isn't retried for every time step.
                self.use_prefetched = True
        try:
            return prefetched()
        except FileNotFoundError as e:
            raise RuntimeError(
                f"The live download failed and no prefetched copy of this request "
                f"exists ({e.filename}). Check {PREFETCH_DIR}/prefetch.log."
            ) from None

    def __getattr__(self, attr: str) -> Any:
        if attr == "source":  # not set yet (e.g. while unpickling)
            raise AttributeError(attr)
        return getattr(self.source, attr)

    def __repr__(self) -> str:
        return f"with_fallback({self.source!r}, {self.name!r})"


class FallbackSource(_Fallback):
    def __call__(self, time: Any, variable: Any) -> xr.DataArray:
        return self._fetch(
            lambda: self.source(time, variable),
            lambda: load_prefetched(self.name, time, variable),
        )


class FallbackForecastSource(_Fallback):
    def __call__(self, time: Any, lead_time: Any, variable: Any) -> xr.DataArray:
        return self._fetch(
            lambda: self.source(time, lead_time, variable),
            lambda: load_prefetched(self.name, time, variable, lead_time),
        )


def with_fallback(source: Any, name: str, timeout: float | None = None) -> _Fallback:
    """Wrap an Earth2Studio data source so that a failed or stalled request
    is served from the copy prefetched at setup under `name`."""
    if "lead_time" in inspect.signature(source.__call__).parameters:
        return FallbackForecastSource(source, name, timeout)
    return FallbackSource(source, name, timeout)
