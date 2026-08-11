#!/usr/bin/env python3
"""Reproduce the three-panel regional plots of compound-clustering
significance, from the compound_eca_windows.csv produced earlier.

Edit the paths/panels below, then:  python run_region_maps.py
"""
import pandas as pd
from eca_analysis.region_maps import (
    significance_counts, plot_region_maps, DEFAULT_CODE_TO_GEO,
)

#the tidy CSV from run_compound_eca_windows.py
CSV = "/home/users/elena.dauster/giving_david_my_data/data/CC_compound_outputs/window_figs/compound_eca_windows.csv"

GEOJSON = "/data/users/ukcpsis/ukcp/ukcp-spatial-files/spatial-files/ukcp18-uk-land-region-hires/ukcp18-uk-land-region-hires.geojson"

#which (period, regime) cells to map, and each panel's column label
PANELS = [
    ("1980-2010", "fixed",         "1980 - 2010 fixed threshold"),
    ("2050-2080", "fixed",         "2050 - 2080 fixed threshold"),
    ("2050-2080", "thermodynamic", "2050 - 2080 thermo threshold"),]

OUT = "/home/users/elena.dauster/giving_david_my_data/data/CC_compound_outputs/colouring_regions.png"

# If the first run prints unmatched regions, copy the printed geo_region values
# into this mapping and re-run. (Common: South East England may be
# "London and South East England"; check the Scotland split.)
CODE_TO_GEO = dict(DEFAULT_CODE_TO_GEO)
# CODE_TO_GEO["South_East_England"] = "London and South East England"

if __name__ == "__main__":
    df = pd.read_csv(CSV, dtype={"ensemble": str})
    n_members = df.ensemble.nunique()
    counts = significance_counts(df, PANELS, CODE_TO_GEO)
    print(counts.to_string(index=False))
    out, unmatched = plot_region_maps(
        counts, GEOJSON, PANELS, OUT,
        geo_field="geo_region", n_members=n_members)
    if unmatched:
        print("\nFix the CODE_TO_GEO mapping above for the regions listed, then re-run.")
    else:
        print(f"\nwrote {out}  ({n_members} members)")