"""MSLP composites over compound-event days by driver category (paper Fig 9).

Adapts the legacy script to the corrected UK-wide compound events
(eca_episodes_national_JJAS.csv, event_type == "compound") and fixes several
latent bugs (documented below). Three stages:

  1. build_category_dates  -- assign each compound event a driver category and
     expand to per-day rows (the compound_dates_with_drivers.csv equivalent).
  2. composite_mslp        -- composite PSL anomalies over those days per
     category/period/member and save ensemble-mean NetCDFs (needs iris + the
     qump/HadGEM3 PSL archive).
  3. plot_mslp_figure      -- the maps + percentage-bars figure.
exclusive precedence triple>pair>single;
window-level "driver present if it overlaps ANY day of the window"; JJA only;
periods 1980-1999 vs 2060-2079.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import iris

from .driver_attribution import add_days_360, _overlaps, load_drivers

lat_constraint = iris.Constraint(latitude=lambda cell: 35 <= cell<= 80)
lon_constraint = iris.Constraint(longitude=lambda cell: -45 <= cell <= 40)

__all__ = ["MSLPConfig", "categorize_drivers", "date_range_360",
           "build_category_dates", "composite_mslp", "plot_mslp_figure"]

# the four plotted categories (must partition all events)
PLOT_CATEGORIES = ("A_B_S", "A_S", "S_only", "Other")
PLOT_LABELS = ("AR + Block + Storm", "AR + Storm", "Storm", "Other")


@dataclass
class MSLPConfig:
    national_episodes_csv: str
    ar_csv: str
    storms_csv_template: str
    blocking_hist_csv_template: str
    blocking_fut_csv_template: str
    out_dir: str = "/home/users/elena.dauster/giving_david_my_data/data/CC_compound_outputs/mslp/"

    psl_dir_template: str = ("/data/users/qump1/data/qump_hadgem3/GA7/COUPLED/"
                             "ukcp18_csspchina_daily_by_decade/"
                             "r001i1p0{ensemble}/global/psl")
    ensembles: Sequence[str] = ("2335", "1649", "0000", "1554", "1843",
                                "1935", "2123", "2242", "2305", "2491",
                                "2868", "1113")
    wet_threshold: float = 20.0
    delT: int = 4
    onset_offset: int = 1                    # user-specified for this figure
    period_hist: tuple = (1980, 1999)
    period_fut: tuple = (2060, 2079)
    season_months: frozenset = frozenset({"06", "07", "08"})


def date_range_360(start, end):
    """Inclusive list of int yyyymmdd dates on the 360-day calendar."""
    start, end = int(start), int(end)
    out, cur = [], start
    guard = 0
    while True:
        out.append(cur)
        if cur == end:
            break
        cur = add_days_360(cur, 1)
        guard += 1
        if guard > 100000:      # safety: malformed start>end
            break
    return out


def categorize_drivers(has_ar, has_block, has_storm, partition_to_plot=True):
    """Exclusive category from window-level driver flags (triple > pair >
    single). If ``partition_to_plot`` (default), collapse every category
    except A_B_S / A_S / S_only into 'Other', so the four plotted categories
    partition all events (Other = None + A_only + B_only + A_B + B_S)."""
    if has_ar and has_block and has_storm:
        cat = "A_B_S"
    elif has_ar and has_block:
        cat = "A_B"
    elif has_ar and has_storm:
        cat = "A_S"
    elif has_block and has_storm:
        cat = "B_S"
    elif has_ar:
        cat = "A_only"
    elif has_block:
        cat = "B_only"
    elif has_storm:
        cat = "S_only"
    else:
        cat = "None"
    if partition_to_plot and cat not in ("A_B_S", "A_S", "S_only"):
        return "Other"
    return cat


def _load_compound_windows_raw(cfg: MSLPConfig, ensemble, period):
    """Compound windows (start,end) for one ensemble/period, onset-adjusted."""
    df = pd.read_csv(cfg.national_episodes_csv,
                     dtype={"start_yyyymmdd": str, "end_yyyymmdd": str,
                            "ensemble": str})
    y0, y1 = period
    df = df[(df.ensemble == str(ensemble)) & (df.event_type == "compound")
            & (df.wet_threshold == cfg.wet_threshold) & (df.delT == cfg.delT)]
    df = df[df.start_yyyymmdd.str[4:6].isin(cfg.season_months)]
    yy = df.start_yyyymmdd.str[:4].astype(int)
    df = df[(yy >= y0) & (yy <= y1)]
    return [(add_days_360(int(s), cfg.onset_offset), int(e))
            for s, e in zip(df.start_yyyymmdd, df.end_yyyymmdd)]


def build_category_dates(cfg: MSLPConfig) -> pd.DataFrame:
    """Per-day rows tagging each compound day with its window's driver
    category. Equivalent to the legacy compound_dates_with_drivers.csv, with
    the four categories partitioning all events."""
    import os
    rows = []
    for ensemble in cfg.ensembles:
        for period_name, period, blocking in (
                ("historical", cfg.period_hist, "hist"),
                ("future", cfg.period_fut, "fut")):
            windows = _load_compound_windows_raw(cfg, ensemble, period)
            ar, bl, st = load_drivers(cfg, ensemble, period, blocking=blocking)
            for cstart, cend in windows:
                days = date_range_360(cstart, cend)
                has_ar = any(_overlaps(d, d, s, e) for d in days for s, e in ar)
                has_bl = any(_overlaps(d, d, s, e) for d in days for s, e in bl)
                has_st = any(_overlaps(d, d, s, e) for d in days for s, e in st)
                cat = categorize_drivers(has_ar, has_bl, has_st)
                for d in days:
                    rows.append({"ensemble": ensemble, "date": d,
                                 "period": period_name,
                                 "compound_window_start": cstart,
                                 "compound_window_end": cend, "category": cat,
                                 "has_AR": has_ar, "has_Block": has_bl,
                                 "has_Storm": has_st})
    df = pd.DataFrame(rows)
    os.makedirs(cfg.out_dir, exist_ok=True)
    df.to_csv(f"{cfg.out_dir}/compound_dates_with_drivers.csv", index=False)
    return df


def category_percentages(dates_df: pd.DataFrame):
    """Per-ensemble % of compound events in each plotted category, and the
    ensemble means. Returns (ens_pct, ens_mean)."""
    events = dates_df.drop_duplicates(
        subset=["ensemble", "period", "compound_window_start",
                "compound_window_end"])
    ensembles = events.ensemble.astype(str).unique()
    ens_pct = {p: {c: [] for c in PLOT_CATEGORIES}
               for p in ("historical", "future")}
    for ens in ensembles:
        for period in ("historical", "future"):
            sub = events[(events.ensemble.astype(str) == ens)
                         & (events.period == period)]
            total = len(sub)
            for c in PLOT_CATEGORIES:
                n = (sub.category == c).sum()
                ens_pct[period][c].append(100 * n / total if total else 0.0)
    ens_mean = {p: {c: float(np.mean(ens_pct[p][c])) for c in PLOT_CATEGORIES}
                for p in ("historical", "future")}
    return ens_pct, ens_mean


# --------------------------------------------------------------------------- #
# PSL compositing (needs iris + the qump PSL archive)
# --------------------------------------------------------------------------- #
def composite_mslp(cfg: MSLPConfig, dates_df: pd.DataFrame):
    import glob
    import os
    import warnings
    import iris
    from iris.time import PartialDateTime

    lat_constraint = iris.Constraint(latitude=lambda cell: 35 <= cell<= 80)
    filled = _filled_dates_by_category(dates_df)
    anomalies_hist_ref = {c: {"historical": [], "future": []} for c in PLOT_CATEGORIES}
    anomalies_own_ref  = {c: {"historical": [], "future": []} for c in PLOT_CATEGORIES}

    for ensemble in cfg.ensembles:
        clim, cubes = {}, {}
        for period_name, yr_lo, yr_hi in (("historical", 1979, 1999),
                                          ("future", 2059, 2079)):
            files = _psl_files_for_years(cfg, ensemble, yr_lo, yr_hi)
            jja = iris.load(files).concatenate_cube().extract(
                iris.Constraint(time=lambda c: PartialDateTime(month=6)
                                <= c.point <= PartialDateTime(month=8)))
            jja.convert_units("hPa")
            jja = jja.extract(lat_constraint)
            cubes[period_name] = jja
            clim[period_name] = jja.collapsed("time", iris.analysis.MEAN)

        for cat in PLOT_CATEGORIES:
            for period_name, yr0, yr1 in (("historical", 1980, 1999),
                                          ("future", 2060, 2079)):
                dd = filled[cat][
                    (filled[cat].period == period_name)
                    & (filled[cat].ensemble == ensemble)]
                anomalies_hist_ref[cat][period_name].append(
                    _anom_or_nan(dd, cubes[period_name], clim["historical"],
                                 yr0, yr1))
                anomalies_own_ref[cat][period_name].append(
                    _anom_or_nan(dd, cubes[period_name], clim[period_name],
                                 yr0, yr1))

    os.makedirs(cfg.out_dir, exist_ok=True)

    def _build_means(anomalies_dict, nc_suffix):
        means = {}
        for cat in PLOT_CATEGORIES:
            means[cat] = {}
            for period in ("historical", "future"):
                stack = np.stack([c.data for c in anomalies_dict[cat][period]])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    mean_data = np.nanmean(stack, axis=0)
                n_members = int(np.max(np.sum(~np.isnan(stack), axis=0)))
                em = anomalies_dict[cat][period][0].copy()
                em.data = mean_data
                em.attributes["n_members"] = n_members
                em = em.extract(lat_constraint & lon_constraint)
                iris.save(em, f"{cfg.out_dir}/mslp_anomaly_{cat}_{period}"
                              f"_ensemble_mean_{nc_suffix}.nc")
                means[cat][period] = em
        return means

    means_hist_ref = _build_means(anomalies_hist_ref, "wrt_hist_clim")
    means_own_ref  = _build_means(anomalies_own_ref,  "wrt_own_clim")
    return means_hist_ref, means_own_ref


def _filled_dates_by_category(dates_df):
    out = {}
    for cat in PLOT_CATEGORIES:
        ev = dates_df[dates_df.category == cat][
            ["ensemble", "period", "compound_window_start",
             "compound_window_end"]].drop_duplicates()
        rows = []
        for r in ev.itertuples():
            for d in date_range_360(r.compound_window_start,
                                    r.compound_window_end):
                rows.append({"ensemble": r.ensemble, "period": r.period,
                             "date": d})
        out[cat] = pd.DataFrame(rows, columns=["ensemble", "period", "date"])
    return out


def _psl_files_for_years(cfg, ensemble, yr_lo, yr_hi):
    import glob
    import os
    path = cfg.psl_dir_template.format(ensemble=ensemble)
    files = []
    for fn in sorted(glob.glob(os.path.join(path, "*.nc"))):
        yrs = fn.replace(".nc", "")[-8:]
        if yr_lo <= int(yrs[:4]) <= yr_hi:
            files.append(fn)
    return files


def _anom_or_nan(dates_df, cube, clim_cube, yr0, yr1):
    import iris
    if len(dates_df) == 0:
        nan = clim_cube.copy()
        nan.data = np.full_like(clim_cube.data, np.nan, dtype=float)
        return nan
    cubelist = iris.cube.CubeList()
    for year in range(yr0, yr1 + 1):
        day_labels = [f"{int(d):08d}" for d in dates_df.date
                      if int(str(int(d))[:4]) == year
                      and int(str(int(d))[4:6]) in (6, 7, 8)]
        if not day_labels:
            continue
        sel = cube.extract(iris.Constraint(
            yyyymmdd=lambda cell: cell.point in day_labels))
        if sel is None:
            continue
        for d in day_labels:
            one = sel.extract(iris.Constraint(
                yyyymmdd=lambda cell: cell.point == d))
            if one:
                cubelist.append(one)
    if len(cubelist) == 0:
        nan = clim_cube.copy()
        nan.data = np.full_like(clim_cube.data, np.nan, dtype=float)
        return nan
    events = cubelist.merge_cube()
    events_clim = events.collapsed("time", iris.analysis.MEAN)
    events_clim.convert_units("hPa")
    return events_clim - clim_cube


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
def plot_mslp_figure(cfg: MSLPConfig, dates_df: pd.DataFrame,
                     means: Optional[dict], out_path: str,
                     levels=None, clim_label: str = ""):
    """Maps (category x period) + per-category percentage bars (paper Fig 9).

    ``means`` maps category -> {'historical','future'} -> iris cube. If None,
    the NetCDFs written by composite_mslp are loaded from cfg.out_dir.
    ``clim_label`` is appended to the colorbar label to distinguish the two
    figures, e.g. "wrt own clim" or "wrt historical clim".
    """
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import cartopy.crs as ccrs
    import iris
    import iris.plot as iplt

    if means is None:
        means = {}
        for cat in PLOT_CATEGORIES:
            means[cat] = {}
            for period in ("historical", "future"):
                means[cat][period] = iris.load_cube(
                    f"{cfg.out_dir}/mslp_anomaly_{cat}_{period}"
                    f"_ensemble_mean.nc")

    ens_pct, ens_mean = category_percentages(dates_df)
    if levels is None:
        levels = np.linspace(-10, 10, 21)
    all_data = [means[c][p].data for c in PLOT_CATEGORIES
                for p in ("historical", "future")]
    vmin = min(np.nanmin(d) for d in all_data)
    vmax = max(np.nanmax(d) for d in all_data)
    div = mcolors.TwoSlopeNorm(vmin=min(vmin, -1e-6), vcenter=0,
                               vmax=max(vmax, 1e-6))

    fig = plt.figure(figsize=(14, 5))
    gs_maps = fig.add_gridspec(2, 4, left=0.12, right=0.95, top=0.95,
                               bottom=0.44, hspace=0.1, wspace=0.08)
    gs_bars = fig.add_gridspec(1, 4, left=0.12, right=0.95, top=0.25,
                               bottom=0.05, wspace=0.08)
    row_titles = ["Historical  \n(1980-1999)", "Future    \n(2060-2079)"]
    cf = None
    for row, period in enumerate(("historical", "future")):
        for i, (cat, title) in enumerate(zip(PLOT_CATEGORIES, PLOT_LABELS)):
            ax = fig.add_subplot(gs_maps[row, i], projection=ccrs.PlateCarree())
            cf = iplt.contourf(means[cat][period], levels=levels,
                               cmap="RdBu_r", norm=div, axes=ax)
            ax.coastlines()
            if row == 0:
                ax.set_title(title, fontsize=12)
            if i == 0:
                ax.text(-0.15, 0.5, row_titles[row], rotation=90,
                        transform=ax.transAxes, fontsize=12, va="center",
                        ha="right")

    cbar_ax = fig.add_axes([0.25, 0.4, 0.55, 0.025])
    cb_label = "MSLP anomaly (hPa)"
    if clim_label:
        cb_label += f"  [{clim_label}]"
    fig.colorbar(cf, cax=cbar_ax, orientation="horizontal").set_label(
        cb_label, fontsize=11)

    y_max = max(max(max(ens_pct[p][c]) for p in ("historical", "future"))
                for c in PLOT_CATEGORIES) or 1.0
    ensembles = dates_df.ensemble.astype(str).unique()
    for i, cat in enumerate(PLOT_CATEGORIES):
        ax = fig.add_subplot(gs_bars[0, i])
        ax.bar([0], [ens_mean["historical"][cat]], color="steelblue",
               alpha=0.85, width=0.5)
        ax.bar([1], [ens_mean["future"][cat]], color="tomato", alpha=0.85,
               width=0.5)
        ax.scatter([0] * len(ens_pct["historical"][cat]),
                   ens_pct["historical"][cat], color="navy", s=12, zorder=5,
                   alpha=0.7)
        ax.scatter([1] * len(ens_pct["future"][cat]),
                   ens_pct["future"][cat], color="darkred", s=12, zorder=5,
                   alpha=0.7)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Hist", "Fut"], fontsize=9)
        ax.set_xlim(-0.55, 1.55); ax.set_ylim(0, y_max)
        if i == 0:
            ax.set_ylabel("% of events", fontsize=12)
            ax.tick_params(axis="y", labelsize=9)
        else:
            ax.set_yticklabels([])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path