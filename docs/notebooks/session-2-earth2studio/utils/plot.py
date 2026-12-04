from typing import Optional

import cartopy.crs as ccrs
import matplotlib.animation as animation
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xarray as xr
from cartopy.io.ogc_clients import WMTSRasterSource
from matplotlib import gridspec
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable

from .utils import align_coords

plt.rcParams["animation.html"] = "jshtml"

sns.set_style("whitegrid")
sns.set_palette("colorblind")


def figure_global(
    da: xr.DataArray,
    loc_lat: Optional[float] = None,
    loc_lon: Optional[float] = None,
    norm: Optional[mcolors.Normalize] = None,
    path: Optional[str] = None,
    cmap: str = "viridis",
    projection: Optional[str] = None,
    colorbar: bool = False,
):
    kwargs = {"cmap": cmap}
    if norm is not None:
        kwargs["norm"] = norm

    if projection == "Robinson":
        fig, ax = plt.subplots(
            subplot_kw={"projection": ccrs.Robinson()}, figsize=(8, 5)
        )
    else:
        proj = ccrs.NearsidePerspective(
            central_longitude=loc_lon, central_latitude=loc_lat
        )
        fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"projection": proj})

    pc = ax.pcolormesh(da.lon, da.lat, da, transform=ccrs.PlateCarree(), **kwargs)

    ax.coastlines(linewidth=1, color="#FFFFFFCC")
    ax.gridlines(linestyle="--", color="#FFFFFF55")

    for spine in ax.spines.values():
        spine.set_edgecolor("white")

    if colorbar:
        cax = ax.inset_axes([0.04, 0.02, 0.015, 0.4])
        cb = fig.colorbar(pc, cax=cax)
        cb.outline.set_edgecolor("black")

    fig.tight_layout()
    if path is not None:
        plt.savefig(path, dpi=300, transparent=True)
    else:
        plt.show()


def animate_global(
    da: xr.DataArray,
    projection: Optional[ccrs.Projection] = None,
    pcolormesh_kwargs: Optional[dict] = None,
    cb_label: Optional[str] = None,
    max_frames: int = 32,
):
    print("Creating animation...", end="")
    start_time = da.time.values[0]
    da = da.sel(time=start_time).drop_vars("time")

    if projection is None:
        projection = ccrs.PlateCarree()

    if pcolormesh_kwargs is None:
        pcolormesh_kwargs = {}

    fig, ax = plt.subplots(subplot_kw={"projection": projection}, figsize=(8, 5))

    # Fix the color range over the frames that are actually animated
    n_frames = min(max_frames, len(da.lead_time))
    frames = da.isel(lead_time=slice(n_frames))
    vmin = pcolormesh_kwargs.get("vmin", float(frames.min()))
    vmax = pcolormesh_kwargs.get("vmax", float(frames.max()))

    im = ax.pcolormesh(
        da.lon,
        da.lat,
        da.isel(lead_time=0).squeeze(),
        transform=ccrs.PlateCarree(),
        **{"cmap": "coolwarm", **pcolormesh_kwargs, "vmin": vmin, "vmax": vmax},
    )

    ax.set_title(f"{start_time} (lead time: 0 h)")
    ax.coastlines(linewidth=1.0)

    def animate(step: int):
        print(".", end="")
        im.set_array(da.isel(lead_time=step).squeeze())
        step_time = np.datetime_as_string(start_time + da.lead_time[step], unit="s")
        ax.set_title(f"{step_time.replace('T', ' ')} (lead time: {6 * step} h)")

    # Inset colorbar
    norm = Normalize(vmin, vmax, clip=True)
    cmap = pcolormesh_kwargs.get("cmap", "coolwarm")

    cax = ax.inset_axes([0.02, 0.1, 0.015, 0.6])
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, label=cb_label)

    fig.tight_layout()
    plt.close("all")

    return animation.FuncAnimation(
        fig,
        animate,
        min(max_frames, len(da.lead_time)),
        blit=False,
        repeat=True,
        interval=500,
    )


def animate_local(
    da: xr.DataArray,
    loc_lat: float,
    loc_lon: float,
    pcolormesh_kwargs: Optional[dict] = None,
    cb_label: Optional[str] = None,
    max_frames: int = 32,
):
    print("Creating animation...", end="")
    start_time = da.time.values[0]
    da = da.sel(time=start_time).drop_vars("time")

    if pcolormesh_kwargs is None:
        pcolormesh_kwargs = {}

    proj = ccrs.PlateCarree(central_longitude=loc_lon)
    fig, ax = plt.subplots(subplot_kw={"projection": proj}, figsize=(6, 5))

    loc_lat, loc_lon = align_coords(loc_lat, loc_lon)
    # Relabel longitudes continuously around the center so the window can cross 0°/360°
    lon = (da.lon - loc_lon + 180) % 360 - 180 + loc_lon
    da = da.assign_coords(lon=lon).sortby("lon")
    loc_da = da.sel(
        lon=slice(loc_lon - 12, loc_lon + 12), lat=slice(loc_lat + 12, loc_lat - 12)
    )

    # Fix the color range over the frames that are actually animated
    n_frames = min(max_frames, len(loc_da.lead_time))
    frames = loc_da.isel(lead_time=slice(n_frames))
    vmin = pcolormesh_kwargs.get("vmin", float(frames.min()))
    vmax = pcolormesh_kwargs.get("vmax", float(frames.max()))

    im = ax.pcolormesh(
        loc_da.lon,
        loc_da.lat,
        loc_da.isel(lead_time=0),
        transform=ccrs.PlateCarree(),
        **{"cmap": "coolwarm", **pcolormesh_kwargs, "vmin": vmin, "vmax": vmax},
    )

    ax.set_title(f"{start_time} (lead time: 0 h)")
    ax.coastlines(linewidth=1.0)

    def animate(step: int):
        print(".", end="")
        im.set_array(loc_da.isel(lead_time=step))
        step_time = np.datetime_as_string(start_time + loc_da.lead_time[step], unit="s")
        ax.set_title(f"{step_time.replace('T', ' ')} (lead time: {6 * step} h)")

    # Inset colorbar
    norm = Normalize(vmin, vmax, clip=True)
    cmap = pcolormesh_kwargs.get("cmap", "coolwarm")

    cax = ax.inset_axes([0.02, 0.02, 0.015, 0.4])
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, label=cb_label)

    fig.tight_layout()
    plt.close("all")

    return animation.FuncAnimation(
        fig,
        animate,
        n_frames,
        blit=False,
        repeat=True,
        interval=500,
    )


def plot_line_ensemble(
    da: xr.DataArray,
    loc_lat: float,
    loc_lon: float,
    ylabel: str,
):
    start_time = da.time.values[0]
    da = da.sel(time=start_time).drop_vars("time")

    loc_lat, loc_lon = align_coords(loc_lat, loc_lon)
    loc_da = da.sel(lon=loc_lon, lat=loc_lat)
    lead_time = loc_da.lead_time / np.timedelta64(1, "h")

    if len(loc_da.ensemble) > 4:
        cmap = sns.color_palette("mako", as_cmap=True)
        palette = [cmap(x) for x in np.linspace(0.2, 0.7, len(loc_da.ensemble))]
    else:
        palette = None

    fig, ax = plt.subplots(nrows=3, figsize=(7, 6), sharex=True)

    mean = loc_da.mean("ensemble")
    palette = sns.color_palette(palette)
    for i in range(len(loc_da.ensemble)):
        ax[0].plot(lead_time, loc_da.isel(ensemble=i), color=palette[i])
        ax[1].plot(lead_time, loc_da.isel(ensemble=i) - mean, color=palette[i])

    ax[0].set_title("Ensemble members")
    ax[1].set_title("Deviation from ensemble mean")

    ax[2].plot(lead_time, loc_da.std("ensemble"), color=palette[0])
    ax[2].set_title("Standard deviation")
    ax[2].set_xlabel("Lead time [h]")

    for axi in ax:
        axi.set_ylabel(ylabel)
        axi.set_xlim(min(lead_time) - 2, max(lead_time) + 2)

    fig.tight_layout()
    plt.show()


def plot_global_ensemble(
    da: xr.DataArray,
    loc_lat: float,
    loc_lon: float,
    pcolormesh_kwargs: Optional[dict] = None,
    cb_label: Optional[str] = None,
    max_samples: int = 3,
):
    start_time = da.time.values[0]
    da = da.sel(time=start_time).drop_vars("time")

    if len(da.lead_time.shape):
        da = da.isel(lead_time=-1)

    if pcolormesh_kwargs is None:
        pcolormesh_kwargs = {}
    max_samples = min(max_samples, len(da.ensemble))

    proj = ccrs.NearsidePerspective(central_longitude=loc_lon, central_latitude=loc_lat)
    fig = plt.figure(figsize=((max_samples + 1.4) * 3.2, 3.5))
    # max_samples samples, colorbar, std, colorbar
    gs = gridspec.GridSpec(
        nrows=1, ncols=max_samples + 3, width_ratios=[1] * max_samples + [0.2, 1, 0.2]
    )
    ax = [plt.subplot(gs[i], projection=proj) for i in range(max_samples)]

    cmap = "mako"
    vmin, vmax = da.min(), da.max()

    for i in range(max_samples):
        im = ax[i].pcolormesh(
            da.lon,
            da.lat,
            da.isel(ensemble=i),
            transform=ccrs.PlateCarree(),
            **{"cmap": cmap, "vmin": vmin, "vmax": vmax, **pcolormesh_kwargs},
        )
        ax[i].coastlines(linewidth=1.0)
        ax[i].gridlines(linestyle="--")
        ax[i].set_title(f"Ensemble member #{i + 1}")
    cax = plt.subplot(gs[max_samples])
    cax.axis("off")
    cax = cax.inset_axes([0.00, 0.00, 0.2, 1.0])
    fig.colorbar(im, cax=cax, label=cb_label)

    sax = plt.subplot(gs[max_samples + 1], projection=proj)
    im = sax.pcolormesh(
        da.lon,
        da.lat,
        da.std(dim="ensemble"),
        transform=ccrs.PlateCarree(),
        cmap=pcolormesh_kwargs.get("cmap", cmap),
    )
    sax.coastlines(linewidth=1.0)
    sax.gridlines(linestyle="--")
    sax.set_title(f"Standard deviation ({len(da.ensemble)} members)")
    cax = plt.subplot(gs[max_samples + 2])
    cax.axis("off")
    cax = cax.inset_axes([0.00, 0.00, 0.2, 1.0])
    fig.colorbar(im, cax=cax, label=cb_label)

    fig.tight_layout()
    plt.show()


def plot_wind_power_output(
    ds: xr.Dataset,
    wt,
    start_time: np.datetime64,
):
    start_time = ds.time.values[0]
    ds = ds.sel(time=start_time).drop_vars("time")

    # Identify cut in and out wind speeds
    pc = wt.power_plant.power_curve
    cutin = pc[pc.value > 0].iloc[0].wind_speed
    cutout = pc[pc.value > 0].iloc[-1].wind_speed

    # Create extended power curve
    pc = pd.concat(
        [
            pd.DataFrame([(0, 0)], columns=pc.columns),
            pc,
            pd.DataFrame([(cutout, 0), (cutout + 1, 0)], columns=pc.columns),
        ]
    )

    lead_time = ds.lead_time / np.timedelta64(1, "h")

    if len(ds.ensemble) > 4:
        cmap = sns.color_palette("mako", as_cmap=True)
        palette = [cmap(x) for x in np.linspace(0.2, 0.7, len(ds.ensemble))]
    else:
        palette = None

    # fig, ax = plt.subplots(ncols=3, figsize=(14, 5))
    fig = plt.figure(figsize=(14, 4))
    gs = gridspec.GridSpec(nrows=1, ncols=3, width_ratios=[1, 0.6, 1])
    ax = [plt.subplot(gs[i]) for i in range(3)]

    palette = sns.color_palette(palette)
    for i in range(len(ds.ensemble)):
        ax[0].plot(
            lead_time,
            ds.ws_hh.isel(ensemble=i),
            color=palette[i],
            alpha=0.5,
            linestyle=":",
        )
        ax[2].plot(
            lead_time,
            ds.power_output.isel(ensemble=i),
            color=palette[i],
            alpha=0.5,
            linestyle=":",
        )

    ax[0].plot(lead_time, ds.ws_hh.mean(dim="ensemble"), color=palette[0])
    ax[2].plot(lead_time, ds.power_output.mean(dim="ensemble"), color=palette[0])

    ax[0].set_title("Wind speed at hub height")
    ax[0].set_xlabel("Lead time [h]")
    ax[0].set_ylabel("Wind speed [m/s]")
    ax[0].axhline(y=cutout, color="grey", linestyle="-")
    ax[0].axhline(y=cutin, color="grey", linestyle="-")

    ax[1].plot(pc.value / 1e6, pc.wind_speed, color=palette[0])
    ax[1].set_xlabel("Power output [MW]")
    ax[1].set_ylabel("Wind speed [m/s]")
    ax[1].set_title("Power curve of wind turbine")

    ax[2].set_title("Power output")
    ax[2].set_xlabel("Lead time [h]")
    ax[2].set_ylabel("Power output [MW]")

    ax[0].set_ylim(0, cutout + 1)
    ax[1].set_ylim(0, cutout + 1)

    fig.tight_layout()
    plt.show()


def plot_score_line(
    ds_score: xr.Dataset, start_time: np.datetime64, vars: list[str], ylabels: list[str]
):
    fig, ax = plt.subplots(nrows=len(vars), figsize=(6, 2 * len(vars)), sharex=True)

    def _plot_score(i: int, var: str, ylabel: str):
        ax[i].plot(
            ds_score.lead_time / np.timedelta64(1, "h"),
            ds_score[var].sel(time=start_time),
        )
        ax[i].set_title(var)
        ax[i].set_ylabel(ylabel)

    for i, (var, ylabel) in enumerate(zip(vars, ylabels)):
        _plot_score(i, var, ylabel)

    ax[-1].set_xlabel("Lead time [h]")

    fig.tight_layout()
    plt.show()


def plot_rank_examples():
    fig, ax = plt.subplots(ncols=5, figsize=(8, 1.7))

    xx = np.linspace(-1, 1, 20)
    ax[0].plot(xx, 1 + 0 * xx)
    ax[1].plot(xx, xx**2)
    ax[2].plot(xx, 1 - xx**2)
    ax[3].plot(xx, xx)
    ax[4].plot(xx, -xx)

    for axi in ax:
        axi.set_xticks([])
        axi.set_yticks([])

    ax[0].set_title("Perfect")
    ax[1].set_title("Underdispersive")
    ax[2].set_title("Overdispersive")
    ax[3].set_title("Negative bias")
    ax[4].set_title("Positive bias")

    fig.tight_layout()
    plt.show()


def plot_rank_histograms(
    rh: xr.Dataset, start_time: np.datetime64, vars: list[str], appr_n: int = 4
):
    lead_times = rh.lead_time[1 :: len(rh.lead_time) // appr_n]
    ncols = len(lead_times)

    fig, ax = plt.subplots(
        nrows=len(vars), ncols=ncols, figsize=(ncols * 2, 1.5 * len(vars))
    )

    def _plot_hist(i: int, var: str):
        for j, lead_time in enumerate(lead_times):
            tmp = rh.sel(time=start_time, lead_time=lead_time)[var]
            ax[i, j].plot(
                tmp.sel(histogram_data="bin_centers"),
                tmp.sel(histogram_data="bin_counts"),
            )
            ax[i, j].set_xticks([])
            ax[i, j].set_xlim(0, 1)
            ax[i, j].set_yticks([])
            ax[i, j].set_ylim(0, None)

            if i == 0:
                ax[i, j].set_title(f"{int(lead_time / np.timedelta64(1, 'h'))} h")

        ax[i, 0].set_ylabel(var)

    for i, var in enumerate(vars):
        _plot_hist(i, var)

    fig.tight_layout()
    plt.show()


def plot_downscaling(
    lo_res: xr.Dataset,
    hi_res: xr.Dataset,
    var: str,
    projection: Optional[str] = None,
    max_times: int = 6,
    normalize: bool = False,
    cb_label: Optional[str] = None,
):
    start_time = hi_res.time.values[0]
    lo_res = lo_res.sel(time=start_time).drop_vars("time")
    hi_res = hi_res.sel(time=start_time).drop_vars("time")
    max_times = min(max_times, len(hi_res.lead_time))

    if projection == "RotatedPole":
        # CorrDiff-COSMO-ERA5
        proj = ccrs.RotatedPole(pole_latitude=39.25, pole_longitude=-162.0)
    else:
        proj = ccrs.PlateCarree(
            central_longitude=float(lo_res.lon[len(lo_res.lon) // 2])
        )
    fig, ax = plt.subplots(
        ncols=max_times,
        nrows=2,
        subplot_kw={"projection": proj},
        figsize=(max_times * 2.7, 5),
    )

    if normalize:
        vmin = min(lo_res[var].min(), hi_res[var].min())
        vmax = max(lo_res[var].max(), hi_res[var].max())
    else:
        vmin, vmax = None, None

    for i in range(max_times):
        im0 = ax[0, i].pcolormesh(
            lo_res.lon,
            lo_res.lat,
            lo_res[var].isel(lead_time=i),
            transform=ccrs.PlateCarree(),
            cmap="coolwarm",
            vmin=vmin,
            vmax=vmax,
        )
        im1 = ax[1, i].pcolormesh(
            hi_res.lon,
            hi_res.lat,
            hi_res[var].isel(sample=0, lead_time=i),
            transform=ccrs.PlateCarree(),
            cmap="coolwarm",
            vmin=vmin,
            vmax=vmax,
        )

        ax[0, i].coastlines(linewidth=1.0)
        ax[1, i].coastlines(linewidth=1.0)

        if i == 0:
            ax[0, i].set_title(np.datetime_as_string(start_time, "m").replace("T", " "))
        else:
            ax[0, i].set_title(
                f"+{int(hi_res.lead_time[i] / np.timedelta64(1, 'h'))} h"
            )

        ax[0, i].set_xlim(ax[1, i].get_xlim())
        ax[0, i].set_ylim(ax[1, i].get_ylim())

    cax = make_axes_locatable(ax[0, -1]).append_axes(
        "right", size="5%", pad=0.1, axes_class=plt.Axes
    )
    fig.colorbar(im0, cax=cax, label=cb_label)
    cax = make_axes_locatable(ax[1, -1]).append_axes(
        "right", size="5%", pad=0.1, axes_class=plt.Axes
    )
    fig.colorbar(im1, cax=cax, label=cb_label)

    # Colorbar messes up sizes, make all axes the same size
    # for axi in ax.flatten():
    #     axi.set_aspect("auto", adjustable=None)

    ax[0, 0].set_yticks([])
    ax[0, 0].set_ylabel("IFS")
    ax[1, 0].set_yticks([])
    ax[1, 0].set_ylabel("CorrDiff")

    fig.tight_layout()
    plt.show()


def plot_downscaled_forecast(
    hi_res: xr.Dataset,
    var: str,
    projection: Optional[str] = None,
    loc_lon: float = 0.0,
    max_times: int = 6,
    cb_label: Optional[str] = None,
    add_wmts: bool = False,
    pcolormesh_kwargs: Optional[dict] = None,
):
    start_time = hi_res.time.values[0]
    hi_res = hi_res.sel(time=start_time).drop_vars("time")
    max_times = min(max_times, len(hi_res.lead_time))

    if pcolormesh_kwargs is None:
        pcolormesh_kwargs = {}

    if projection == "RotatedPole":
        # CorrDiff-COSMO-ERA5
        proj = ccrs.RotatedPole(pole_latitude=39.25, pole_longitude=-162.0)
    else:
        proj = ccrs.PlateCarree(central_longitude=loc_lon)
    fig, ax = plt.subplots(
        ncols=max_times,
        subplot_kw={"projection": proj},
        figsize=(max_times * 2.7, 2.7),
    )

    if add_wmts:
        cmap = plt.get_cmap("coolwarm")
        cmap = cmap(np.arange(cmap.N))
        cmap[:, -1] = np.clip(np.exp(1.2 * np.linspace(0, 1, len(cmap))) - 1, 0, 1)
        cmap = ListedColormap(cmap)

        print("Retrieving BlueMarble imagery from NASA/Goddard Space Flight Center")
        url = "http://gibs.earthdata.nasa.gov/wmts/epsg4326/best/wmts.cgi"
        layer = "BlueMarble_NextGeneration"
        wmts_source = WMTSRasterSource(url, layer)
    else:
        cmap = "coolwarm"

    for i in range(max_times):
        im = ax[i].pcolormesh(
            hi_res.lon,
            hi_res.lat,
            hi_res[var].isel(lead_time=i, sample=0),
            transform=ccrs.PlateCarree(),
            **{"cmap": cmap, **pcolormesh_kwargs},
        )

        ax[i].coastlines(linewidth=1.0)

        if i == 0:
            ax[i].set_title(np.datetime_as_string(start_time, "m").replace("T", " "))
        else:
            ax[i].set_title(f"+{int(hi_res.lead_time[i] / np.timedelta64(1, 'h'))} h")

        if add_wmts:
            ax[i].add_raster(wmts_source)

    cax = make_axes_locatable(ax[-1]).append_axes(
        "right", size="5%", pad=0.1, axes_class=plt.Axes
    )
    fig.colorbar(im, cax=cax, label=cb_label)

    # Colorbar messes up sizes, make all axes the same size
    # for axi in ax:
    #     axi.set_aspect("auto", adjustable=None)

    ax[0].set_yticks([])
    ax[0].set_ylabel("CorrDiff")

    fig.tight_layout()
    plt.show()


def plot_downscaled_samples(
    hi_res: xr.DataArray,
    var: str,
    projection: Optional[str] = None,
    loc_lon: float = 0.0,
    max_samples: int = 4,
    cb_label: Optional[str] = None,
    pcolormesh_kwargs: Optional[dict] = None,
):
    start_time = hi_res.time.values[0]
    hi_res = hi_res.sel(time=start_time).drop_vars("time")
    max_samples = min(max_samples, len(hi_res.sample))

    if pcolormesh_kwargs is None:
        pcolormesh_kwargs = {}

    if projection == "RotatedPole":
        # CorrDiff-COSMO-ERA5
        proj = ccrs.RotatedPole(pole_latitude=39.25, pole_longitude=-162.0)
    else:
        proj = ccrs.PlateCarree(central_longitude=loc_lon)

    fig = plt.figure(figsize=((max_samples + 1.4) * 3, 2.7))
    # max_samples samples, colorbar, std, colorbar
    gs = gridspec.GridSpec(
        nrows=1, ncols=max_samples + 3, width_ratios=[1] * max_samples + [0.2, 1, 0.2]
    )
    ax = [plt.subplot(gs[i], projection=proj) for i in range(max_samples)]

    for i in range(max_samples):
        im = ax[i].pcolormesh(
            hi_res.lon,
            hi_res.lat,
            hi_res[var].isel(lead_time=0, sample=i),
            transform=ccrs.PlateCarree(),
            **{"cmap": "coolwarm", **pcolormesh_kwargs},
        )
        ax[i].coastlines(linewidth=1.0)
        ax[i].set_title(f"Sample #{i + 1}")
    cax = plt.subplot(gs[max_samples])
    cax.axis("off")
    cax = cax.inset_axes([0.00, 0.00, 0.2, 1.0])
    fig.colorbar(im, cax=cax, label=cb_label)

    sax = plt.subplot(gs[max_samples + 1], projection=proj)
    im = sax.pcolormesh(
        hi_res.lon,
        hi_res.lat,
        hi_res[var].isel(lead_time=0).std(dim="sample"),
        transform=ccrs.PlateCarree(),
        **{"cmap": "coolwarm", **pcolormesh_kwargs},
    )
    sax.coastlines(linewidth=1.0)
    sax.set_title(f"Standard deviation ({len(hi_res.sample)} samples)")
    cax = plt.subplot(gs[max_samples + 2])
    cax.axis("off")
    cax = cax.inset_axes([0.00, 0.00, 0.2, 1.0])
    fig.colorbar(im, cax=cax, label=cb_label)

    ax[0].set_yticks([])
    ax[0].set_ylabel("CorrDiff")

    fig.tight_layout()
    plt.show()


def plot_pop(
    pop_lo: np.ndarray,
    msk_lo: np.ndarray,
    pop_hi: np.ndarray,
    msk_hi: np.ndarray,
):
    proj = ccrs.RotatedPole(pole_latitude=39.25, pole_longitude=-162.0)

    fig, ax = plt.subplots(
        ncols=4, figsize=(4 * 2.7, 2.7), subplot_kw={"projection": proj}
    )

    ax[0].pcolormesh(
        pop_lo.lon, pop_lo.lat, pop_lo, transform=ccrs.PlateCarree(), cmap="coolwarm"
    )
    ax[0].set_title("Population (low-res)")
    ax[1].pcolormesh(
        msk_lo.lon, msk_lo.lat, msk_lo, transform=ccrs.PlateCarree(), cmap="coolwarm"
    )
    ax[1].set_title("Mask (low-res)")
    ax[2].pcolormesh(
        pop_hi.grid_longitude,
        pop_hi.grid_latitude,
        pop_hi,
        transform=proj,
        cmap="coolwarm",
    )
    ax[2].set_title("Population (high-res)")
    ax[3].pcolormesh(
        msk_hi.grid_longitude,
        msk_hi.grid_latitude,
        msk_hi,
        transform=proj,
        cmap="coolwarm",
    )
    ax[3].set_title("Mask (high-res)")

    for axi in ax:
        axi.coastlines(linewidth=1.0)

    ax[0].set_xlim(ax[2].get_xlim())
    ax[0].set_ylim(ax[2].get_ylim())
    ax[1].set_xlim(ax[3].get_xlim())
    ax[1].set_ylim(ax[3].get_ylim())

    fig.tight_layout()
    plt.show()


def plot_pop_t2m(
    pop_lo: xr.DataArray,
    msk_lo: xr.DataArray,
    pop_hi: xr.DataArray,
    msk_hi: xr.DataArray,
    ylabel: str,
):
    fig, ax = plt.subplots(figsize=(5, 4))

    ax.plot(
        pop_hi.lead_time / np.timedelta64(1, "h"),
        pop_hi.isel(time=0).mean(dim="sample"),
        label="CorrDiff (population)",
    )
    ax.plot(
        pop_lo.lead_time / np.timedelta64(1, "h"),
        pop_lo.isel(time=0),
        label="IFS_FX (population)",
    )
    ax.plot(
        msk_hi.lead_time / np.timedelta64(1, "h"),
        msk_hi.isel(time=0).mean(dim="sample"),
        label="CorrDiff (mask)",
    )
    ax.plot(
        msk_lo.lead_time / np.timedelta64(1, "h"),
        msk_lo.isel(time=0),
        label="IFS_FX (mask)",
    )

    ax.set_xlabel("Lead time [h]")
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower right")

    fig.tight_layout()
    plt.show()
