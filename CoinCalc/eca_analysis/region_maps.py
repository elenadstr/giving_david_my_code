"""Regional maps of compound-clustering significance.

Takes the tidy ``compound_eca_windows.csv`` from
:mod:`eca_analysis.compound_eca_windows` and, for chosen (period, regime)
cells, counts how many ensemble members were significant, then shades each UK
region by that count on a map.

Reproduces the three-panel figure (e.g. 1980-2010 fixed, 2050-2080 fixed,
2050-2080 thermodynamic). The count per region is
``sum over ensembles of significant`` for that (period, regime) -- exactly the
``sum(results_*[region][ens][period_index])`` in the original notebook.

The merge between the analysis regions (underscored codes / pretty names) and
the GeoJSON's own region field is the fragile part: if a name doesn't match,
that region silently vanishes from the map. This module therefore requires an
explicit ``code_to_geo`` mapping and **prints any analysis region that fails to
match a geometry**, rather than dropping it quietly.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

__all__ = ["significance_counts", "plot_region_maps", "DEFAULT_CODE_TO_GEO"]

DEFAULT_CODE_TO_GEO = {
    "East_Midlands": "East Midlands",
    "East_Scotland": "East Scotland",
    "East_of_England": "East of England",
    "North_East_England": "North East England",
    "North_Scotland": "North Scotland",
    "North_West_England": "North West England",
    "Northern_Ireland": "Northern Ireland",
    "South_East_England": "South East England",
    "South_West_England": "South West England",
    "Wales": "Wales",
    "West_Midlands": "West Midlands",
    "West_Scotland": "West Scotland",
    "Yorkshire_and_Humber": "Yorkshire and Humber",
}


def significance_counts(
    df: pd.DataFrame,
    panels: Sequence[tuple],
    code_to_geo: Optional[dict] = None,
) -> pd.DataFrame:
    """Wide table: one row per region, one column per (period, regime) panel,
    value = number of ensemble members significant for that cell.

    ``panels`` is a list of ``(period, regime, column_label)`` tuples, e.g.
    ``[("1980-2010", "fixed", "1980-2010 fixed"), ...]``.
    ``code_to_geo`` maps analysis region codes to GeoJSON names (defaults to
    :data:`DEFAULT_CODE_TO_GEO`).
    """
    code_to_geo = code_to_geo or DEFAULT_CODE_TO_GEO
    out = {"geo_region": [], "code": []}
    codes = sorted(df.region.unique())
    out["code"] = codes
    out["geo_region"] = [code_to_geo.get(c, None) for c in codes]
    for period, regime, label in panels:
        sub = df[(df.period == period) & (df.regime == regime)]
        counts = sub.groupby("region").significant.sum()
        out[label] = [int(counts.get(c, 0)) for c in codes]
    return pd.DataFrame(out)


def plot_region_maps(
    counts: pd.DataFrame,
    geojson_path: str,
    panels: Sequence[tuple],
    out_path: str,
    geo_field: str = "geo_region",
    n_members: int = 12,
    cmap: str = "managua",
    panel_labels: Optional[Sequence[str]] = None,
):
    """Plot one UK choropleth per panel, shaded by significant-member count.

    ``counts`` is the output of :func:`significance_counts` (must contain a
    ``geo_region`` column and one column per panel label). ``panels`` is the
    same list passed to :func:`significance_counts`; the third element of each
    tuple is the column label to plot. ``geo_field`` is the GeoJSON attribute
    holding region names.

    Prints any analysis region whose ``geo_region`` did not match a geometry,
    so silent drops are visible.
    """
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib import gridspec

    gdf = gpd.read_file(geojson_path)
    labels_to_plot = [p[2] for p in panels]
    merged = gdf.merge(counts, left_on=geo_field, right_on="geo_region",
                       how="left")

    # report unmatched analysis regions (present in counts, absent from map)
    geo_names = set(gdf[geo_field].astype(str))
    unmatched = [f"{c} -> {g!r}" for c, g in zip(counts.code, counts.geo_region)
                 if g not in geo_names]
    if unmatched:
        print("WARNING: these analysis regions did not match a GeoJSON "
              f"'{geo_field}' and will be blank on the map:")
        for u in unmatched:
            print("   ", u)
        print("   available geo_region values:", sorted(geo_names))

    fig = plt.figure(figsize=(14, 6))
    gs = gridspec.GridSpec(1, len(labels_to_plot), figure=fig,
                           wspace=0.01, hspace=0)
    axes = [fig.add_subplot(gs[0, j]) for j in range(len(labels_to_plot))]
    boundaries = list(range(0, n_members + 2))         # 0..n_members inclusive
    norm = mpl.colors.BoundaryNorm(boundaries, ncolors=256)
    tags = panel_labels or [chr(ord("a") + i) + "."
                            for i in range(len(labels_to_plot))]

    for ax, col, tag in zip(axes, labels_to_plot, tags):
        merged.plot(column=col, ax=ax, cmap=cmap, edgecolor="black", aspect=1,
                    norm=norm, legend=False,
                    missing_kwds={"color": "lightgrey", "label": "no data"})
        ax.axis("off")
        ax.set_aspect("equal")
        ax.text(-0.08, 0.95, tag, transform=ax.transAxes, fontsize=16,
                va="center", ha="center")

    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm._A = []
    cbar = fig.colorbar(sm, ax=axes, orientation="vertical", fraction=0.03,
                        pad=0.04, spacing="proportional")
    cbar.set_label("Number of ensemble members")
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_path, unmatched