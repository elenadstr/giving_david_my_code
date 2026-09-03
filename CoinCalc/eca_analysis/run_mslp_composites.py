#!/usr/bin/env python3
"""Reproduce the MSLP-composite figure (paper Fig 9) on corrected compound
events. Edit paths, then:  python run_mslp_composites.py

Three stages: (1) tag compound days with driver categories,
(2) composite JJA PSL anomalies over those days (needs iris + the qump PSL
archive), (3) draw the maps + percentage-bar figure.

Set RECOMPUTE_COMPOSITES = False to skip stage 2 and re-plot from the saved
ensemble-mean NetCDFs (fast styling iterations).
"""
from eca_analysis.mslp_composites import (
    MSLPConfig, build_category_dates, composite_mslp, plot_mslp_figure,
)

DATA_ROOT = "/home/users/elena.dauster/Documents/python/CoinCalc"
NEW_OUT = "/home/users/elena.dauster/giving_david_my_data/data/CC_compound_outputs"

cfg = MSLPConfig(
    national_episodes_csv=f"{NEW_OUT}/eca_episodes_national_JJAS.csv",
    ar_csv=f"{DATA_ROOT}/ARs/ar_events_start_end.csv",
    storms_csv_template=f"{DATA_ROOT}/storms/storms_{{ensemble}}_grouped.csv",
    blocking_hist_csv_template=(
        f"{DATA_ROOT}/blocks/blocking_events_Iceland_{{ensemble}}_1979_18_grouped.csv"),
    blocking_fut_csv_template=(
        f"{DATA_ROOT}/blocks/blocking_events_Iceland_{{ensemble}}_2060_79_grouped.csv"),
    out_dir=f"{NEW_OUT}/mslp",
    wet_threshold=20.0,
    delT=4,
    onset_offset=-1,            
    period_hist=(1980, 1999),
    period_fut=(2060, 2079),
)

RECOMPUTE_COMPOSITES = True

if __name__ == "__main__":
    print("Tagging compound days with driver categories...")
    dates_df = build_category_dates(cfg)
    events = dates_df.drop_duplicates(
        ["ensemble", "period", "compound_window_start", "compound_window_end"])
    print(events.groupby(["period", "category"]).size().to_string())

    means_hist_ref = means_own_ref = None
    if RECOMPUTE_COMPOSITES:
        print("\nCompositing PSL anomalies (this reads the qump archive)...")
        means_hist_ref, means_own_ref = composite_mslp(cfg, dates_df)

    out1 = plot_mslp_figure(
        cfg, dates_df, means_hist_ref,
        f"{cfg.out_dir}/mslp_anomaly_wrt_hist_clim.png",
        clim_label="wrt historical clim")
    print(f"\nwrote {out1}")

    out2 = plot_mslp_figure(
        cfg, dates_df, means_own_ref,
        f"{cfg.out_dir}/mslp_anomaly_wrt_own_clim.png",
        clim_label="wrt own clim")
    print(f"wrote {out2}")