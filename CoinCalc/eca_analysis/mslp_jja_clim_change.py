"""Ensemble-mean change in JJA mean sea-level pressure climatology.

Computes:
    delta_MSLP = mean(PSL_JJA, 2060-2079) - mean(PSL_JJA, 1980-1999)

averaged across all QUMP/HadGEM3 ensemble members.  Saves the ensemble-mean
change as a NetCDF and produces an optional single-panel map.

Usage (standalone):
    python mslp_jja_clim_change.py
or import and call ``compute_jja_clim_change(cfg)`` / ``plot_clim_change()``.
"""

from __future__ import annotations

import glob
import os
import warnings
from typing import Sequence

import iris
import iris.analysis
import iris.plot as iplt
import numpy as np
from iris.time import PartialDateTime

# ------------------------------------------------------------------ defaults #
PSL_DIR_TEMPLATE = (
    "/data/users/qump1/data/qump_hadgem3/GA7/COUPLED/"
    "ukcp18_csspchina_daily_by_decade/"
    "r001i1p0{ensemble}/global/psl"
)
ENSEMBLES: Sequence[str] = (
    "2335", "1649", "0000", "1554", "1843",
    "1935", "2123", "2242", "2305", "2491",
    "2868", "1113",
)
PERIOD_HIST = (1980, 1999)
PERIOD_FUT  = (2060, 2079)
OUT_DIR = "/home/users/elena.dauster/giving_david_my_data/data/CC_compound_outputs/mslp/"

# Geographic domain (same as mslp_composites.py)
LAT_CONSTRAINT = iris.Constraint(latitude=lambda cell: 35 <= cell <= 80)
LON_CONSTRAINT = iris.Constraint(longitude=lambda cell: -45 <= cell <= 40)

JJA_CONSTRAINT = iris.Constraint(
    time=lambda c: PartialDateTime(month=6) <= c.point <= PartialDateTime(month=8)
)


# -------------------------------------------------------------- file helpers #
def _psl_files_for_years(psl_dir_template: str, ensemble: str,
                         yr_lo: int, yr_hi: int) -> list[str]:
    """Glob PSL NetCDFs for one ensemble member, filtered to [yr_lo, yr_hi]."""
    path = psl_dir_template.format(ensemble=ensemble)
    files = []
    for fn in sorted(glob.glob(os.path.join(path, "*.nc"))):
        stem = os.path.basename(fn).replace(".nc", "")
        # filename convention: …_YYYY????–YYYY????.nc  (decade files)
        # take the first four digits of the last 8-char date-range token
        yrs = stem[-8:]
        try:
            if yr_lo <= int(yrs[:4]) <= yr_hi:
                files.append(fn)
        except ValueError:
            continue
    return files


# ----------------------------------------------------------- main computation #
def compute_jja_clim_change(
    psl_dir_template: str = PSL_DIR_TEMPLATE,
    ensembles: Sequence[str] = ENSEMBLES,
    period_hist: tuple[int, int] = PERIOD_HIST,
    period_fut: tuple[int, int] = PERIOD_FUT,
    out_dir: str = OUT_DIR,
) -> iris.cube.Cube:
    """Return (and save) the ensemble-mean JJA MSLP climatology change.

    Returns
    -------
    iris.cube.Cube
        Ensemble-mean (future − historical) JJA-mean MSLP on the
        lat/lon domain defined by LAT_CONSTRAINT / LON_CONSTRAINT.
        Units: hPa.
    """
    yr_lo_hist, yr_hi_hist = period_hist
    yr_lo_fut,  yr_hi_fut  = period_fut

    # one delta cube per member
    member_deltas: list[iris.cube.Cube] = []

    for ensemble in ensembles:
        print(f"  Processing member {ensemble} …")

        # --- historical ---
        files_hist = _psl_files_for_years(
            psl_dir_template, ensemble, yr_lo_hist - 1, yr_hi_hist
        )
        if not files_hist:
            warnings.warn(f"No historical PSL files for ensemble {ensemble}; skipping.")
            continue
        jja_hist = (
            iris.load(files_hist)
            .concatenate_cube()
            .extract(JJA_CONSTRAINT)
        )
        jja_hist.convert_units("hPa")
        clim_hist = jja_hist.collapsed("time", iris.analysis.MEAN)

        # --- future ---
        files_fut = _psl_files_for_years(
            psl_dir_template, ensemble, yr_lo_fut - 1, yr_hi_fut
        )
        if not files_fut:
            warnings.warn(f"No future PSL files for ensemble {ensemble}; skipping.")
            continue
        jja_fut = (
            iris.load(files_fut)
            .concatenate_cube()
            .extract(JJA_CONSTRAINT)
        )
        jja_fut.convert_units("hPa")
        clim_fut = jja_fut.collapsed("time", iris.analysis.MEAN)

        # delta for this member
        delta = clim_fut - clim_hist
        delta.rename("change_in_air_pressure_at_sea_level")
        member_deltas.append(delta)

    if not member_deltas:
        raise RuntimeError("No ensemble members could be processed.")

    # --- ensemble mean ---
    stack = np.stack([c.data for c in member_deltas], axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        em_data = np.nanmean(stack, axis=0)

    em = member_deltas[0].copy()
    em.data = em_data
    em.attributes["n_members"] = len(member_deltas)
    em.attributes["period_hist"] = f"{yr_lo_hist}-{yr_hi_hist}"
    em.attributes["period_fut"]  = f"{yr_lo_fut}-{yr_hi_fut}"

    # crop to plotting domain
    em = em.extract(LAT_CONSTRAINT & LON_CONSTRAINT)

    os.makedirs(out_dir, exist_ok=True)
    out_nc = os.path.join(
        out_dir,
        f"mslp_jja_clim_change_{yr_lo_fut}-{yr_hi_fut}"
        f"_minus_{yr_lo_hist}-{yr_hi_hist}_ensemble_mean.nc",
    )
    iris.save(em, out_nc)
    print(f"Saved ensemble-mean change to {out_nc}")
    return em


# --------------------------------------------------------------- plot helper #
def plot_clim_change(
    delta_cube: iris.cube.Cube,
    out_path: str = "mslp_jja_clim_change.png",
    levels=None,
) -> str:
    """Single-panel filled-contour map of the ensemble-mean JJA MSLP change.

    Parameters
    ----------
    delta_cube:
        Cube returned by ``compute_jja_clim_change()``.
    out_path:
        File path for the saved figure.
    levels:
        Contour levels (hPa).  Defaults to ±4 hPa in 0.5 hPa steps.

    Returns
    -------
    str  The saved figure path.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import cartopy.crs as ccrs

    if levels is None:
        levels = np.arange(-4.0, 4.25, 0.5)

    yr_lo_hist = delta_cube.attributes.get("period_hist", "1980-1999")
    yr_lo_fut  = delta_cube.attributes.get("period_fut",  "2060-2079")
    n_members  = delta_cube.attributes.get("n_members", "?")

    vmax = max(abs(float(np.nanmin(delta_cube.data))),
               abs(float(np.nanmax(delta_cube.data))))
    div = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    fig, ax = plt.subplots(
        figsize=(8, 5),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    cf = iplt.contourf(delta_cube, levels=levels, cmap="RdBu_r",
                       norm=div, axes=ax)
    ax.coastlines(linewidth=0.8)
    ax.set_title(
        f"Ensemble-mean JJA MSLP change\n"
        f"{yr_lo_fut} − {yr_lo_hist}  (n={n_members} members)",
        fontsize=12,
    )
    cbar = fig.colorbar(cf, ax=ax, orientation="horizontal",
                        pad=0.05, fraction=0.046)
    cbar.set_label("MSLP change (hPa)", fontsize=11)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {out_path}")
    return out_path


# ---------------------------------------------------------------- standalone #
if __name__ == "__main__":
    delta = compute_jja_clim_change()
    plot_clim_change(
        delta,
        out_path=os.path.join(
            OUT_DIR, "mslp_jja_clim_change_2060-2079_minus_1980-1999.png"
        ),
    )
