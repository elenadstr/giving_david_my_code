#!/usr/bin/env python3
"""Reproduce the sliding-window compound-ECA figures (fixed + thermodynamic).

Edit the config, then run:  python run_compound_eca_windows.py
Outputs to <out_dir>:
  compound_eca_windows_fixed_<ens>.png
  compound_eca_windows_thermodynamic_<ens>.png
  compound_eca_windows.csv   (region/period/regime/threshold/k_trig/band/significant)
"""
from eca_analysis.compound_eca_windows import WindowConfig, run_window_analysis

# 13 standard regions -> display names for panel titles
REGIONS = ("East_Midlands", "East_Scotland", "East_of_England",
           "North_East_England", "North_Scotland", "North_West_England",
           "Northern_Ireland", "South_East_England", "South_West_England",
           "Wales", "West_Midlands", "West_Scotland", "Yorkshire_and_Humber")
NAMES = {r: r.replace("_", " ") for r in REGIONS}

cfg = WindowConfig(
    data_dir="/home/users/elena.dauster/giving_david_my_data/data/cpm_hourly_rainfall",
    out_dir="/home/users/elena.dauster/giving_david_my_data/data/CC_compound_outputs/window_figs",
    ensembles=("0000", "1113", "1554", "1649", "1843", "1935",
               "2123", "2242", "2305", "2335", "2491", "2868"),
    regions=REGIONS,
    region_names=NAMES,
    fixed_threshold=20.0,
    delT=4,                 # ECA window (pick per run)
    tau=1,                  # matches the pipeline
    year_blocked=True,      # corrected default; set False to reproduce old PNGs
    null_model="pooled",  # Eq (1) binomial on window totals (paper
    #                       method); "blocked" = exact per-season sum
    thermo_points="thermo", # recount coincidences on the percentile-matched
    #                         series (the defensible uplift test). This feeds
    #                         the significance column used by the region maps.
    # periods / window_width / window_step default to the 8 30-yr windows
)

if __name__ == "__main__":
    df = run_window_analysis(cfg)
    n_sig = df.groupby(["regime"]).significant.mean().round(3)
    print("\nfraction of (region,period) significant:\n", n_sig)