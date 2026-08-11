#!/usr/bin/env python3
"""Reproduce the 4-panel single-region figure (band+points a/b, significance
heatmaps c/d) for one region, using the corrected year-blocked engine.

Edit the config, then:  python run_region_4panel.py
"""
from eca_analysis.compound_eca_windows import (
    WindowConfig, run_window_analysis, plot_region_4panel,
)

REGION = "Wales"
FOCUS_ENSEMBLE = "0000"          # the member shown in panels a) and b)

cfg = WindowConfig(
    data_dir="/home/users/elena.dauster/giving_david_my_data/data/cpm_hourly_rainfall",
    out_dir="/home/users/elena.dauster/giving_david_my_data/data/CC_compound_outputs/wales_4panel",
    ensembles=("0000", "1113", "1554", "1649", "1843", "1935",
               "2123", "2242", "2305", "2335", "2491", "2868"),
    regions=(REGION,),
    fixed_threshold=20.0,
    delT=4,
    tau=1,
    year_blocked=True,       # corrected default; False reproduces old PNGs
    null_model="pooled",  # Eq (1) binomial on window totals (paper
    #                       method); "blocked" = exact per-season sum
    thermo_points="thermo",  # matches THIS 4-panel script (recount on thermo
    #                          series); use "fixed" to match the map/multi-panel
    #                          convention (red points stay on fixed threshold)
)

if __name__ == "__main__":
    df = run_window_analysis(cfg)     # also writes the per-ensemble band PNGs + CSV
    import os
    out = os.path.join(cfg.out_dir, f"{REGION}_comparison_4panel.png")
    plot_region_4panel(df, cfg, REGION, ensemble=FOCUS_ENSEMBLE,
                       out_path=out, region_display=REGION.replace("_", " "))
    print(f"wrote {out}")