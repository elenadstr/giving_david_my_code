#!/usr/bin/env python3
"""
IVT anomalies preceding compound 

Two-stages
----------------
    # stage 0:just checking the data, run this first on a suspect member
    python IVT_composites_all_ensembles.py inspect --member 1649
    this is becuase 1649 was giving me some dodgy answers
    
    # stage 1: one member at a time; saves raw anomaly fields tonetcdf 
    python IVT_composites_all_ensembles.py member --member 1649

    # stage 2: once every member file exists, combine and plot
    python IVT_composites_all_ensembles.py ensmean

Stage 1 writes, per member and period, to --cache:
    clim_{ens}_{period}.nc   JJA-mean climatology (reused on re-runs)
    anom_{ens}_{period}.nc   per-episode anomalies (event, lag, lat, lon)
                             + the composite mean and the episode count
 stage 1 parallelises.

Baseline (--baseline)
    hist (default) : every anomaly, including 2050-2079 episodes, is taken
                     against the member's own 1980-2010 JJA mean, so future
                     composites contain the forced mean-state change.
    own            : each period is referenced to its own JJA mean

"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import cftime
import matplotlib
import numpy as np
import pandas as pd
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

import cartopy.crs as ccrs  # noqa: E402
import cartopy.feature as cfeature  # noqa: E402

# Natural Earth shapefiles are fetched lazily *at draw time*, so a missing
# cache on a compute node with no outbound network raises inside savefig().
# Probe once here and warn instead of losing the figure.
try:
    next(iter(cfeature.COASTLINE.geometries()))
    HAVE_COAST = True
except Exception:  # pragma: no cover
    HAVE_COAST = False
    warnings.warn("cartopy cannot load Natural Earth coastlines (no cache and "
                  "no network?); maps will be drawn without them")


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------
ENSEMBLES = ['0000', '1113', '1554', '1649', '1843', '1935',
             '2123', '2242', '2305', '2335', '2491', '2868']

DATA_ROOT = "/data/users/qump1/data/qump_hadgem3/GA7/COUPLED/indices/IVT/{ensemble}"
FILE_TMPL = ("daily_r001i1p0{ensemble}_"
             "vertically_integrated_water_vapour_transport_magnitude_"
             "{year:04d}{mon}.nc")

EPISODE_CSV = ("/home/users/elena.dauster/giving_david_my_data/data/"
               "CC_compound_outputs/eca_episodes_national_JJAS.csv")
DATE_COL = "start_yyyymmdd"
WET_THRESHOLD = 20
DELT = 4

PERIODS = {"1980-2010": (1980, 2010), "2050-2079": (2050, 2079)}
BASELINE_PERIOD = "1980-2010"

JJA_MONTHS = (6, 7, 8)
EVENT_MONTHS = (5, 6, 7, 8, 9)   # JJAS episodes + a 3-day lead reach into May
LAGS = (-3, -2, -1, 0)

BOX = dict(lat=(21.0, 68.0), lon=(-82.0, 15.0))

BASE = Path("/home/users/elena.dauster/giving_david_my_data/IVT_and_extremes")
OUTDIR = BASE / "IVT_anomaly_plots"
CACHE = BASE / "IVT_anomaly_data"

UNITS = r"kg m$^{-1}$ s$^{-1}$"
CMAP = "PuOr"          # purple = high / positive, orange = low / negative
IVT_MIN = 0.0          # IVT magnitude cannot be negative

MONTH_ABBR = {1: 'jan', 2: 'feb', 3: 'mar', 4: 'apr', 5: 'may', 6: 'jun',
              7: 'jul', 8: 'aug', 9: 'sep', 10: 'oct', 11: 'nov', 12: 'dec'}


# --------------------------------------------------------------------------
# 360-day calendar helpers
# --------------------------------------------------------------------------
def ord360(t) -> int:
    return int(t.year) * 360 + (int(t.month) - 1) * 30 + (int(t.day) - 1)


def from_ord360(o: int) -> cftime.Datetime360Day:
    o = int(o)
    year, rem = divmod(o, 360)
    month, day = divmod(rem, 30)
    return cftime.Datetime360Day(year, month + 1, day + 1)


def datestr(t) -> str:
    return f"{t.year:04d}-{t.month:02d}-{t.day:02d}"


_DATE_RE = re.compile(r"(\d{4})[-/]?(\d{2})[-/]?(\d{2})")


def parse_start_date(value) -> cftime.Datetime360Day:
    """Parse a start date into a 360-day date. Rejects day 31, which cannot
    exist in this calendar and would mean the CSV went through a Gregorian
    conversion somewhere."""
    if isinstance(value, cftime.datetime):
        return cftime.Datetime360Day(value.year, value.month, value.day)
    s = str(value).strip()
    m = _DATE_RE.search(s)
    if not m:
        raise ValueError(f"cannot parse date {value!r}")
    y, mo, d = (int(g) for g in m.groups())
    if d > 30:
        raise ValueError(f"date {s!r} has day {d}: not a 360-day date")
    return cftime.Datetime360Day(y, mo, d)


def period_of(date) -> str | None:
    for name, (y0, y1) in PERIODS.items():
        if y0 <= date.year <= y1:
            return name
    return None


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def _decode_kw():
    try:                                   # xarray >= 2025.x
        return dict(decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
    except AttributeError:                 # older xarray
        return dict(use_cftime=True)


def month_file(ens, year, month, root=None):
    """Path of one monthly file, or None."""
    d = (root or DATA_ROOT).format(ensemble=ens)
    exact = os.path.join(d, FILE_TMPL.format(ensemble=ens, year=year,
                                             mon=MONTH_ABBR[month]))
    hits = sorted(glob.glob(exact)) or sorted(glob.glob(
        os.path.join(d, f"*{ens}*{year:04d}{MONTH_ABBR[month]}*.nc")))
    return hits[0] if hits else None


def _pick_variable(ds: xr.Dataset) -> xr.DataArray:
    named = [v for v in ds.data_vars
             if re.search(r"(ivt|water_vapour_transport|vapor_transport)",
                          v, re.I)]
    cands = [c for c in (named or [v for v in ds.data_vars
                                   if ds[v].ndim >= 2])
             if not re.search(r"bnds|bounds", c, re.I)]
    if not cands:
        raise ValueError(f"no IVT-like variable in {list(ds.data_vars)}")
    if len(cands) > 1:
        warnings.warn(f"several candidates {cands}; using {cands[0]}")
    return ds[cands[0]]


def _standardise(da: xr.DataArray) -> xr.DataArray:
    ren = {}
    for c in da.coords:
        lc = str(c).lower()
        if lc in ("latitude", "lat", "grid_latitude"):
            ren[c] = "lat"
        elif lc in ("longitude", "lon", "grid_longitude"):
            ren[c] = "lon"
        elif lc in ("t", "time_counter"):
            ren[c] = "time"
    da = da.rename(ren)
    for d in list(da.dims):
        if d not in ("time", "lat", "lon") and da.sizes[d] == 1:
            da = da.squeeze(d, drop=True)
    extra = [d for d in da.dims if d not in ("time", "lat", "lon")]
    if extra:
        raise ValueError(f"unexpected dimensions {extra}")
    return da


def subset_box(da: xr.DataArray) -> xr.DataArray:
    lon = da["lon"]
    if float(lon.max()) > 180.0:
        da = da.assign_coords(lon=(((lon + 180) % 360) - 180))
    da = da.sortby("lon").sortby("lat")
    la0, la1 = BOX["lat"]
    lo0, lo1 = BOX["lon"]
    out = da.sel(lat=slice(la0, la1), lon=slice(lo0, lo1))
    if out.sizes.get("lat", 0) == 0 or out.sizes.get("lon", 0) == 0:
        raise ValueError("analysis box empty after subsetting")
    return out


class Grid:
    """Lat/lon of the analysis box, fixed by the first file read."""
    lat = None
    lon = None

    @classmethod
    def check(cls, lat, lon, path):
        if cls.lat is None:
            cls.lat, cls.lon = lat, lon
        elif lat.shape != cls.lat.shape or not np.allclose(lat, cls.lat):
            raise ValueError(f"{path}: grid differs from the first file read")


def read_month(path, max_ivt):
    """Read one monthly file, subset the box, mask non-physical values.

    Returns (ords, values[time, lat, lon] float32 with NaN for bad, n_bad,
    n_total). Reading one file at a time and keeping only the box means no
    dask graph, no cross-file coordinate alignment, and ~8 kB per day held.
    """
    with xr.open_dataset(path, **_decode_kw()) as ds:
        da = subset_box(_standardise(_pick_variable(ds)))
        vals = np.asarray(da.values, dtype="float32")
        times = da["time"].values
        lat = np.asarray(da["lat"].values, dtype="float64")
        lon = np.asarray(da["lon"].values, dtype="float64")
    Grid.check(lat, lon, path)

    cal = getattr(times[0], "calendar", "360_day")
    if "360" not in str(cal):
        warnings.warn(f"{path}: calendar is {cal!r}, not 360_day")

    bad = ~np.isfinite(vals) | (vals < IVT_MIN) | (vals > max_ivt)
    n_bad = int(bad.sum())
    if n_bad:
        vals = vals.copy()
        vals[bad] = np.nan
    ords = np.array([ord360(t) for t in times], dtype=np.int64)
    return ords, vals, n_bad, vals.size


# --------------------------------------------------------------------------
# stage 0: inspect
# --------------------------------------------------------------------------
def cmd_inspect(args):
    """Report the data health of one member: what the fill value is, which
    files carry it, and how much of the field it covers."""
    ens = args.member
    root = args.root
    print(f"=== inspect member {ens} ===")

    sample = None
    for period, (y0, y1) in PERIODS.items():
        for y in range(y0, y1 + 1):
            for mo in JJA_MONTHS:
                sample = month_file(ens, y, mo, root)
                if sample:
                    break
            if sample:
                break
        if sample:
            break
    if sample is None:
        print("no files found at all -- check the root path and member id")
        return 1

    print(f"\nsample file: {sample}")
    with xr.open_dataset(sample, mask_and_scale=False, **_decode_kw()) as ds:
        var = _pick_variable(ds)
        print(f"variable   : {var.name}  dims={dict(var.sizes)} "
              f"dtype={var.dtype}")
        for k in ("_FillValue", "missing_value", "scale_factor", "add_offset",
                  "units", "valid_min", "valid_max"):
            if k in var.attrs or k in var.encoding:
                print(f"  {k:<13}= {var.attrs.get(k, var.encoding.get(k))}")
        raw = np.asarray(var.values, dtype="float64").ravel()
        print(f"  raw (undecoded) min/max = {np.nanmin(raw):.4g} / "
              f"{np.nanmax(raw):.4g}")

    print(f"\nscanning JJA files (masking outside [0, {args.max_ivt:g}]) ...")
    rows, worst = [], []
    for period, (y0, y1) in PERIODS.items():
        tot_bad = tot_n = missing = 0
        vmin, vmax = np.inf, -np.inf
        for y in range(y0, y1 + 1):
            for mo in JJA_MONTHS:
                p = month_file(ens, y, mo, root)
                if p is None:
                    missing += 1
                    continue
                with xr.open_dataset(p, **_decode_kw()) as ds:
                    v = np.asarray(subset_box(_standardise(
                        _pick_variable(ds))).values, dtype="float64")
                bad = ~np.isfinite(v) | (v < IVT_MIN) | (v > args.max_ivt)
                tot_bad += int(bad.sum())
                tot_n += v.size
                if (~bad).any():
                    vmin = min(vmin, float(v[~bad].min()))
                    vmax = max(vmax, float(v[~bad].max()))
                if bad.any():
                    ext = v[bad]
                    ext = ext[np.isfinite(ext)]
                    worst.append((100 * bad.mean(), f"{y}{MONTH_ABBR[mo]}",
                                  float(ext.min()) if ext.size else np.nan,
                                  float(ext.max()) if ext.size else np.nan))
        rows.append((period, tot_bad, tot_n, vmin, vmax, missing))

    print(f"\n{'period':<12}{'bad %':>9}{'valid min':>12}{'valid max':>12}"
          f"{'files missing':>15}")
    for period, tb, tn, vmin, vmax, miss in rows:
        frac = 100 * tb / tn if tn else float("nan")
        print(f"{period:<12}{frac:>9.3f}{vmin:>12.1f}{vmax:>12.1f}"
              f"{miss:>15d}")

    if worst:
        worst.sort(reverse=True)
        print("\nworst-affected months (% of box, file, min/max of the "
              "masked values):")
        for pct, tag, lo, hi in worst[:10]:
            print(f"  {pct:6.2f}%  {tag}   {lo:.4g} .. {hi:.4g}")
        print("\n-> those extreme values are a fill/missing sentinel that was "
              "not decoded.\n   The member and ensmean stages mask them "
              "automatically.")
    else:
        print("\nno non-physical values found: this member is clean.")
    return 0


# --------------------------------------------------------------------------
# climatology
# --------------------------------------------------------------------------
def clim_path(cache, ens, period):
    return Path(cache) / f"clim_{ens}_{period}.nc"


def get_climatology(ens, period, args):
    """JJA mean field for one member/period, cached to NetCDF.

    Streams one file at a time and accumulates a NaN-aware sum, so peak memory
    is one month of the box and there is no 93-file alignment step.
    """
    path = clim_path(args.cache, ens, period)
    if path.exists() and not args.overwrite:
        with xr.open_dataset(path) as ds:
            da = ds["clim"].load()
            nd = int(ds.attrs.get("n_days", -1))
        Grid.check(np.asarray(da["lat"].values, dtype="float64"),
                   np.asarray(da["lon"].values, dtype="float64"), str(path))
        print(f"[{ens}] climatology {period}: cached ({nd} days)")
        return da.values.astype("float32")

    y0, y1 = PERIODS[period]
    tot = cnt = None
    n_days = n_bad = n_tot = n_missing = 0
    for y in range(y0, y1 + 1):
        for mo in JJA_MONTHS:
            p = month_file(ens, y, mo, args.root)
            if p is None:
                n_missing += 1
                continue
            _, vals, nb, nt = read_month(p, args.max_ivt)
            if tot is None:
                tot = np.zeros(vals.shape[1:], dtype="float64")
                cnt = np.zeros(vals.shape[1:], dtype="int64")
            good = np.isfinite(vals)
            tot += np.where(good, vals, 0.0).sum(axis=0)
            cnt += good.sum(axis=0)
            n_days += vals.shape[0]
            n_bad += nb
            n_tot += nt

    if tot is None:
        raise FileNotFoundError(f"[{ens}] no JJA files for {period}")
    expected = (y1 - y0 + 1) * 90
    if n_days != expected:
        warnings.warn(f"[{ens}] {period}: {n_days} JJA days, expected "
                      f"{expected} ({n_missing} files missing)")

    frac = n_bad / n_tot if n_tot else 0.0
    print(f"[{ens}] climatology {period}: {n_days} JJA days, "
          f"{100 * frac:.3f}% masked")
    if frac > args.max_bad_frac:
        raise ValueError(
            f"[{ens}] {period}: {100 * frac:.2f}% of values are outside "
            f"[0, {args.max_ivt:g}] -- run `inspect --member {ens}` before "
            "trusting anything built from this member")

    with np.errstate(invalid="ignore"):
        clim = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    clim = clim.astype("float32")

    da = xr.DataArray(clim, dims=("lat", "lon"),
                      coords={"lat": Grid.lat, "lon": Grid.lon}, name="clim")
    ds = da.to_dataset()
    ds.attrs.update(member=ens, period=period, n_days=n_days,
                    masked_fraction=float(frac), months="JJA",
                    max_ivt=args.max_ivt)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, encoding={"clim": {"zlib": True, "complevel": 4}})
    return clim


# --------------------------------------------------------------------------
# episodes
# --------------------------------------------------------------------------
def load_episodes(csv_path, ens, args):
    df = pd.read_csv(csv_path, dtype={"ensemble": str})
    for col in ("wet_threshold", "delT", "ensemble", args.date_col):
        if col not in df.columns:
            raise KeyError(f"{csv_path}: missing column {col!r}; found "
                           f"{list(df.columns)}")
    df["ensemble"] = df["ensemble"].astype(str).str.strip().str.zfill(4)
    df = df[(df["wet_threshold"] == args.wet_threshold)
            & (df["delT"] == args.delt) & (df["ensemble"] == ens)]

    dates = []
    for v in df[args.date_col].values:
        try:
            dates.append(parse_start_date(v))
        except ValueError as exc:
            warnings.warn(f"[{ens}] skipping {args.date_col}: {exc}")
    return sorted(set(dates), key=ord360)


# --------------------------------------------------------------------------
# stage 1: one member
# --------------------------------------------------------------------------
def anom_path(cache, ens, period):
    return Path(cache) / f"anom_{ens}_{period}.nc"


def cmd_member(args):
    ens = args.member
    if ens not in ENSEMBLES:
        warnings.warn(f"{ens} is not in the configured ensemble list")

    episodes = load_episodes(args.csv, ens, args)
    by_period = defaultdict(list)
    for d in episodes:
        p = period_of(d)
        if p is None:
            continue
        if d.month not in EVENT_MONTHS:
            warnings.warn(f"[{ens}] {datestr(d)} outside May-Sep; skipped")
            continue
        by_period[p].append(d)
    print(f"[{ens}] {len(episodes)} episodes "
          f"(wet_threshold={args.wet_threshold}, delT={args.delt}); "
          + ", ".join(f"{p}: {len(v)}" for p, v in sorted(by_period.items())))

    clims = {}
    for p in ([BASELINE_PERIOD] if args.baseline == "hist" else list(PERIODS)):
        clims[p] = get_climatology(ens, p, args)

    written = []
    for period, dates in sorted(by_period.items()):
        if args.max_events:
            dates = dates[:args.max_events]
        clim = clims[period if args.baseline == "own" else BASELINE_PERIOD]

        # only the (year, month) actually touched by an episode or its lead
        need = sorted({(from_ord360(ord360(d) + lag).year,
                        from_ord360(ord360(d) + lag).month)
                       for d in dates for lag in LAGS})
        wanted = {ord360(d) + lag for d in dates for lag in LAGS}
        day = {}
        n_bad = n_tot = 0
        for (y, mo) in need:
            p = month_file(ens, y, mo, args.root)
            if p is None:
                warnings.warn(f"[{ens}] missing {y}{MONTH_ABBR[mo]}")
                continue
            ords, vals, nb, nt = read_month(p, args.max_ivt)
            n_bad += nb
            n_tot += nt
            for i, o in enumerate(ords):
                if int(o) in wanted:
                    day[int(o)] = vals[i]

        frac = n_bad / n_tot if n_tot else 0.0
        if frac > args.max_bad_frac:
            raise ValueError(f"[{ens}] {period}: {100 * frac:.2f}% of event-"
                             f"window values masked; run `inspect`")

        keep, arrs = [], []
        for d in dates:
            fields = [day.get(ord360(d) + lag) for lag in LAGS]
            if any(f is None for f in fields):
                miss = [datestr(from_ord360(ord360(d) + lag))
                        for lag, f in zip(LAGS, fields) if f is None]
                warnings.warn(f"[{ens}] {datestr(d)}: no data for "
                              f"{', '.join(miss)}; episode dropped")
                continue
            keep.append(datestr(d))
            arrs.append(np.stack(fields) - clim[None, :, :])
        if not keep:
            warnings.warn(f"[{ens}] {period}: no usable episodes")
            continue

        anom = np.stack(arrs).astype("float32")        # (event, lag, lat, lon)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            composite = np.nanmean(anom, axis=0).astype("float32")

        ds = xr.Dataset(
            {"composite": (("lag", "lat", "lon"), composite)},
            coords={"lag": list(LAGS), "lat": Grid.lat, "lon": Grid.lon,
                    "event": np.array(keep, dtype="U10")})
        if args.save_events:
            ds["anomaly"] = (("event", "lag", "lat", "lon"), anom)
        ds.attrs.update(member=ens, period=period, n_events=len(keep),
                        baseline=args.baseline, clim_months="JJA",
                        masked_fraction=float(frac), max_ivt=args.max_ivt,
                        units="kg m-1 s-1")
        out = anom_path(args.cache, ens, period)
        out.parent.mkdir(parents=True, exist_ok=True)
        enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}
        ds.to_netcdf(out, encoding=enc)
        written.append(out)

        hi = float(np.nanpercentile(np.abs(composite), 99))
        flag = "  <-- suspicious, run `inspect`" if hi > 1e4 else ""
        print(f"[{ens}] {period}: {len(keep)} episodes -> {out.name} "
              f"({out.stat().st_size / 1e6:.1f} MB), "
              f"99th pct |anomaly| = {hi:.1f}{flag}")

    # ---- member figures ---------------------------------------------------
    comps = {}
    for period in PERIODS:
        p = anom_path(args.cache, ens, period)
        if p.exists():
            with xr.open_dataset(p) as ds:
                comps[period] = ds["composite"].load()

    n = 0
    for period, comp in comps.items():
        n += bool(plot_lag_panels(
            comp,
            f"IVT anomaly composite - member {ens} - {period}\n"
            f"{base_label(args)}",
            Path(args.outdir) / "4panel" / "members" /
            f"IVT_anomaly_{ens}_composite_{period}.png"))
    for lag in LAGS:
        n += bool(plot_period_pair(
            comps, lag,
            f"IVT anomaly composite - member {ens} - day {lag}\n"
            f"{base_label(args)}",
            Path(args.outdir) / "2x1" / "members" /
            f"IVT_anomaly_{ens}_day{lag:+d}.png"))

    if args.per_episode_plots:
        for period in comps:
            with xr.open_dataset(anom_path(args.cache, ens, period)) as ds:
                if "anomaly" not in ds:
                    warnings.warn("per-episode plots need --save-events")
                    break
                for i, ev in enumerate(ds["event"].values):
                    n += bool(plot_lag_panels(
                        ds["anomaly"].isel(event=i).load(),
                        f"IVT anomaly - member {ens} - episode {ev} "
                        f"({period})\n{base_label(args)}",
                        Path(args.outdir) / "4panel" / "members" /
                        f"IVT_anomaly_{ens}_{ev}.png"))

    print(f"[{ens}] wrote {n} figures and {len(written)} data files")
    return 0


# --------------------------------------------------------------------------
# stage 2: ensemble mean
# --------------------------------------------------------------------------
def cmd_ensmean(args):
    members = args.members or ENSEMBLES
    comps = {}

    for period in PERIODS:
        stack, wts = [], []
        for ens in members:
            p = anom_path(args.cache, ens, period)
            if not p.exists():
                warnings.warn(f"[{ens}] {period}: {p.name} not found; "
                              "run the member stage first")
                continue
            with xr.open_dataset(p) as ds:
                c = ds["composite"].load()
                nev = int(ds.attrs["n_events"])
                bad = float(ds.attrs.get("masked_fraction", 0.0))
            hi = float(np.nanpercentile(np.abs(c.values), 99))
            if hi > args.reject_above:
                warnings.warn(
                    f"[{ens}] {period}: 99th pct |anomaly| = {hi:.3g} > "
                    f"{args.reject_above:g}; EXCLUDED from the ensemble mean. "
                    f"Run `inspect --member {ens}`.")
                continue
            stack.append(c)
            wts.append(nev)
            print(f"  [{ens}] {period}: n={nev}, {100 * bad:.3f}% masked, "
                  f"99th pct |anomaly| = {hi:.1f}")
        if not stack:
            warnings.warn(f"{period}: no usable members")
            continue

        arr = np.stack([s.values for s in stack]).astype("float64")
        w = np.asarray(wts, dtype="float64")
        w = w / w.sum() if args.weight == "events" \
            else np.full(len(stack), 1.0 / len(stack))
        # Renormalise the weights per grid point over the members that are
        # actually valid there, so a member masked in one corner is *excluded*
        # from that corner rather than contributing a zero and dragging the
        # mean towards it.
        valid = np.isfinite(arr)
        wt = w[:, None, None, None] * valid
        wsum = wt.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(wsum > 0,
                            (np.where(valid, arr, 0.0) * wt).sum(axis=0)
                            / np.where(wsum > 0, wsum, 1.0), np.nan)
        comps[period] = xr.DataArray(mean.astype("float32"),
                                     dims=stack[0].dims, coords=stack[0].coords)
        print(f"{period}: ensemble mean over {len(stack)} members "
              f"({int(sum(wts))} episodes), weighting = {args.weight}")

        out = Path(args.cache) / f"ensmean_{period}.nc"
        ds = comps[period].rename("composite").to_dataset()
        ds.attrs.update(period=period, n_members=len(stack),
                        n_events=int(sum(wts)), weight=args.weight,
                        baseline=args.baseline)
        ds.to_netcdf(out, encoding={"composite": {"zlib": True,
                                                  "complevel": 4}})

    n = 0
    for period, comp in comps.items():
        n += bool(plot_lag_panels(
            comp,
            f"IVT anomaly composite - ensemble mean - {period}\n"
            f"{base_label(args)}",
            Path(args.outdir) / "4panel" / "ensemble_mean" /
            f"IVT_anomaly_ensemble_mean_composite_{period}.png"))
    for lag in LAGS:
        n += bool(plot_period_pair(
            comps, lag,
            f"IVT anomaly composite - ensemble mean - day {lag}\n"
            f"{base_label(args)}",
            Path(args.outdir) / "2x1" / "ensemble_mean" /
            f"IVT_anomaly_ensemble_mean_day{lag:+d}.png"))

    if args.shared_dates:
        n += _shared_date_plots(members, args)

    print(f"wrote {n} figures under {Path(args.outdir).resolve()}")
    return 0


def _shared_date_plots(members, args):
    """Ensemble mean for start dates that several members happen to share."""
    pool = defaultdict(list)
    for period in PERIODS:
        for ens in members:
            p = anom_path(args.cache, ens, period)
            if not p.exists():
                continue
            with xr.open_dataset(p) as ds:
                if "anomaly" not in ds:
                    continue
                for i, ev in enumerate(ds["event"].values):
                    pool[(period, str(ev))].append(
                        ds["anomaly"].isel(event=i).load())
    n = 0
    for (period, ev), fields in pool.items():
        if len(fields) < args.min_members:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = fields[0].copy(data=np.nanmean(
                np.stack([f.values for f in fields]), axis=0))
        n += bool(plot_lag_panels(
            mean,
            f"IVT anomaly - ensemble mean - episode {ev} ({period})\n"
            f"{base_label(args)}",
            Path(args.outdir) / "4panel" / "ensemble_mean" /
            f"IVT_anomaly_ensemble_mean_{ev}.png"))
    return n


def base_label(args):
    return ("anomaly wrt 1980-2010 JJA climatology" if args.baseline == "hist"
            else "anomaly wrt own-period JJA climatology")


# --------------------------------------------------------------------------
# plotting
# --------------------------------------------------------------------------
def _symmetric_limit(arrays, pct=98.0):
    vals = np.concatenate([np.asarray(a).ravel() for a in arrays])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 1.0
    v = float(np.percentile(np.abs(vals), pct))
    if not np.isfinite(v) or v <= 0:
        v = float(np.max(np.abs(vals)))
    return v if np.isfinite(v) and v > 0 else 1.0


def _decorate(ax):
    lo0, lo1 = BOX["lon"]
    la0, la1 = BOX["lat"]
    ax.set_extent([lo0, lo1, la0, la1], crs=ccrs.PlateCarree())
    if HAVE_COAST:
        ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
        ax.add_feature(cfeature.BORDERS, linewidth=0.3, alpha=0.5)


def _pcolor(ax, field, vmax):
    return ax.pcolormesh(
        field["lon"].values, field["lat"].values, np.asarray(field.values),
        cmap=CMAP, norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
        shading="auto", transform=ccrs.PlateCarree())


def plot_lag_panels(comp, title, outpath, vmax=None):
    """4-panel figure, one panel per lag. `comp` has a leading `lag` dim."""
    lags = [int(l) for l in comp["lag"].values]
    vmax = vmax or _symmetric_limit([comp.values])
    fig = plt.figure(figsize=(12.4, 6.8))
    axes = fig.subplots(2, 2, squeeze=False,
                        subplot_kw={"projection": ccrs.PlateCarree()}).ravel()
    mesh = None
    for ax, lag in zip(axes, lags):
        mesh = _pcolor(ax, comp.sel(lag=lag), vmax)
        _decorate(ax)
        ax.set_title(f"Day {lag}" if lag else "Day 0 (episode start)",
                     fontsize=10, pad=4)
    for ax in axes[len(lags):]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=12, y=0.985)
    fig.subplots_adjust(left=0.04, right=0.90, top=0.88, bottom=0.04,
                        wspace=0.04, hspace=0.22)
    cax = fig.add_axes([0.915, 0.12, 0.015, 0.70])
    fig.colorbar(mesh, cax=cax).set_label(f"IVT anomaly ({UNITS})", fontsize=9)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=140)
    plt.close(fig)
    return outpath


def plot_period_pair(comps, lag, title, outpath, vmax=None):
    """2x1 figure: 1980-2010 on top, 2050-2079 below, for one lag."""
    order = list(PERIODS)
    flds = [comps[p].sel(lag=lag) if p in comps else None for p in order]
    present = [f for f in flds if f is not None]
    if not present:
        return None
    vmax = vmax or _symmetric_limit([f.values for f in present])
    fig = plt.figure(figsize=(6.8, 6.4))
    axes = fig.subplots(2, 1, squeeze=False,
                        subplot_kw={"projection": ccrs.PlateCarree()}).ravel()
    mesh = None
    for ax, fld, lab in zip(axes, flds, order):
        if fld is None:
            ax.set_visible(False)
            continue
        mesh = _pcolor(ax, fld, vmax)
        _decorate(ax)
        ax.set_title(lab, fontsize=10, pad=4)
    fig.suptitle(title, fontsize=12, y=0.985)
    fig.subplots_adjust(left=0.08, right=0.85, top=0.88, bottom=0.04,
                        hspace=0.16)
    cax = fig.add_axes([0.865, 0.10, 0.022, 0.74])
    fig.colorbar(mesh, cax=cax).set_label(f"IVT anomaly ({UNITS})", fontsize=9)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=140)
    plt.close(fig)
    return outpath


# --------------------------------------------------------------------------
# self-test
# --------------------------------------------------------------------------
def cmd_selftest(args):
    import tempfile
    global PERIODS

    tmp = Path(tempfile.mkdtemp(prefix="ivt_selftest_"))
    PERIODS = {"1980-2010": (1980, 1982), "2050-2079": (2050, 2052)}
    members = ["0000", "1113"]
    lat = np.arange(15.0, 75.1, 2.5)
    lon = np.arange(-90.0, 25.1, 2.5)
    rng = np.random.default_rng(0)

    for ens in members:
        d = tmp / ens
        d.mkdir(parents=True, exist_ok=True)
        for (y0, y1) in PERIODS.values():
            for y in range(y0, y1 + 1):
                for mo in EVENT_MONTHS:
                    t = [cftime.Datetime360Day(y, mo, dd)
                         for dd in range(1, 31)]
                    base = 200 + 50 * np.sin(np.deg2rad(lat))[:, None] \
                        + 0 * lon[None, :]
                    warm = 60.0 if y >= 2050 else 0.0
                    data = base + warm + rng.normal(0, 20,
                                                    (30, lat.size, lon.size))
                    if ens == "1113":      # emulate an undecoded fill value
                        data[:, 5:8, 10:13] = -9.9e33   # inside the box
                    da = xr.DataArray(
                        data.astype("float32"),
                        dims=("time", "latitude", "longitude"),
                        coords={"time": t, "latitude": lat, "longitude": lon},
                        name="vertically_integrated_water_vapour_transport"
                             "_magnitude")
                    da.to_netcdf(
                        d / FILE_TMPL.format(ensemble=ens, year=y,
                                             mon=MONTH_ABBR[mo]),
                        encoding={"time": {"units": "days since 1980-01-01",
                                           "calendar": "360_day"}})

    rows = []
    for ens in members:
        for y, mo, dd in [(1981, 6, 1), (1982, 7, 15), (2051, 8, 20),
                          (2052, 9, 5)]:
            rows.append(dict(ensemble=ens, wet_threshold=20, delT=4,
                             start_yyyymmdd=f"{y:04d}-{mo:02d}-{dd:02d}"))
        rows.append(dict(ensemble=ens, wet_threshold=10, delT=4,
                         start_yyyymmdd="1981-06-10"))   # filtered out
    csv = tmp / "episodes.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)

    assert datestr(from_ord360(ord360(cftime.Datetime360Day(2051, 6, 1)) - 3)) \
        == "2051-05-28"
    assert datestr(from_ord360(ord360(cftime.Datetime360Day(2051, 1, 1)) - 1)) \
        == "2050-12-30"

    args.root = str(tmp / "{ensemble}")
    args.csv = str(csv)
    args.cache = str(tmp / "IVT_anomaly_data")
    args.outdir = str(tmp / "IVT_anomaly_plots")
    args.members = members

    for ens in members:
        args.member = ens
        cmd_inspect(args)
        cmd_member(args)
    cmd_ensmean(args)

    for ens in members:
        for period in PERIODS:
            with xr.open_dataset(anom_path(args.cache, ens, period)) as ds:
                assert ds.attrs["n_events"] == 2, ds.attrs
                v = ds["composite"].values
                assert np.nanmax(np.abs(v)) < 1e4, "fill value leaked through"
                if ens == "1113":     # masked patch must be NaN, not huge
                    ilat = np.where((Grid.lat >= 27) & (Grid.lat <= 33))[0]
                    ilon = np.where((Grid.lon >= -66) & (Grid.lon <= -59))[0]
                    assert np.isnan(
                        v[:, ilat.min():ilat.max() + 1,
                          ilon.min():ilon.max() + 1]).any()
    print(f"\nself-test OK -> {tmp}")
    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
EPILOG = """
speed notes
  * one member per process; members are independent, run them as a
    job array and then call `ensmean` once, which only touches the small
    cached files:
        MEMBERS=(0000 1113 1554 1649 1843 1935 2123 2242 2305 2335 2491 2868)
        sbatch --array=0-11 --wrap \\
          "python IVT_composites_all_ensembles.py member --member"
  * climatologies are cached to NetCDF; re-runs skip them unless --overwrite.
  * only the months an episode actually touches are read, not all of May-Sep.
"""


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--root", default=DATA_ROOT)
        sp.add_argument("--csv", default=EPISODE_CSV)
        sp.add_argument("--date-col", default=DATE_COL)
        sp.add_argument("--cache", default=str(CACHE))
        sp.add_argument("--outdir", default=str(OUTDIR))
        sp.add_argument("--baseline", choices=("hist", "own"), default="hist")
        sp.add_argument("--wet-threshold", type=int, default=WET_THRESHOLD)
        sp.add_argument("--delt", type=int, default=DELT)
        sp.add_argument("--max-ivt", type=float, default=5000.0,
                        help="values outside [0, MAX] are masked as fill")
        sp.add_argument("--max-bad-frac", type=float, default=0.10,
                        help="abort if more than this fraction is masked")
        return sp

    sp = common(sub.add_parser("inspect", help="data health check"))
    sp.add_argument("--member", required=True)
    sp.set_defaults(func=cmd_inspect)

    sp = common(sub.add_parser("member", help="process one member"))
    sp.add_argument("--member", required=True)
    sp.add_argument("--overwrite", action="store_true",
                    help="recompute cached climatologies")
    sp.add_argument("--max-events", type=int, default=0)
    sp.add_argument("--per-episode-plots", action="store_true")
    sp.add_argument("--no-save-events", dest="save_events",
                    action="store_false",
                    help="store only the composite, not every episode")
    sp.set_defaults(func=cmd_member, save_events=True)

    sp = common(sub.add_parser("ensmean", help="combine member files"))
    sp.add_argument("--members", nargs="+", default=None)
    sp.add_argument("--weight", choices=("members", "events"),
                    default="members",
                    help="equal weight per member (default) or per episode")
    sp.add_argument("--reject-above", type=float, default=1e4,
                    help="drop a member whose composite exceeds this")
    sp.add_argument("--shared-dates", action="store_true",
                    help="also plot start dates shared by several members")
    sp.add_argument("--min-members", type=int, default=2)
    sp.set_defaults(func=cmd_ensmean)

    sp = common(sub.add_parser("selftest", help="synthetic end-to-end test"))
    sp.set_defaults(func=cmd_selftest, overwrite=True, max_events=0,
                    per_episode_plots=False, save_events=True,
                    weight="members", reject_above=1e4, shared_dates=True,
                    min_members=2)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main() or 0)