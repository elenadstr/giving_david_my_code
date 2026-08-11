#!/usr/bin/env python3
"""Driver attribution (gamma decomposition + rolling gamma) on the CORRECTED
compound events.

Edit the paths below, then:  python run_driver_attribution.py

Inputs:
* eca_episodes_national_JJAS.csv  -- from run_eca.py / the pipeline
  (UK-wide compound events; onset = true first extreme day)
* your existing AR / storm / blocking CSVs (unchanged formats)

Outputs (to OUT_DIR):
* combinations_hist.csv / combinations_fut.csv  -- legacy column names
  (p(C), p(A), p(C|A and S), ...), so the existing bar-chart plotting code
  runs unchanged after pointing it at these files
* all_decomposition_results.csv -- legacy `{prefix}_t_total` columns PLUS
  explicit `{prefix}_t1/t2/t3`, so panel (b) can use named columns instead of
  recomp
* annual_{ens}.csv / gamma_{ens}.csv -- same schema the rolling-gamma figure
  scripts already read from OUT_DIR
"""
import pandas as pd

from eca_analysis.driver_attribution import (
    AttributionConfig, annual_records, rolling_gamma, run_attribution,
)

DATA_ROOT = "/home/users/elena.dauster/Documents/python/CoinCalc"
NEW_OUT = "/home/users/elena.dauster/giving_david_my_data/data/decomposition"

cfg = AttributionConfig(
    # corrected UK-wide compound events (from the new pipeline)
    national_episodes_csv=f"{NEW_OUT}/eca_episodes_national_JJAS.csv",
    # driver files: unchanged legacy locations/formats
    ar_csv=f"{DATA_ROOT}/ARs/ar_events_start_end.csv",
    storms_csv_template=f"{DATA_ROOT}/storms/storms_{{ensemble}}_grouped.csv",
    blocking_hist_csv_template=(
        f"{DATA_ROOT}/blocks/blocking_events_Iceland_{{ensemble}}_1979_18_grouped.csv"),
    blocking_fut_csv_template=(
        f"{DATA_ROOT}/blocks/blocking_events_Iceland_{{ensemble}}_2060_79_grouped.csv"),
    out_dir=f"{NEW_OUT}/attribution",
    wet_threshold=20.0,
    delT=4,                       # must match the pipeline run you're using
    season_months=frozenset({"06", "07", "08"}),   # JJA (blocking data limit)
    days_per_year=90,             # JJA on the 360-day calendar
    onset_offset=-1,              # window starts 1 day before true onset
    period_hist=(1980, 1999),     # paper Fig 6: 1979-1999 vs 2060-2079 (JJA)
    period_fut=(2060, 2079),
)

ROLLING_YEARS = (1980, 2079)     # full century for the rolling gamma
HALF_WINDOW = 5                  # 10-yr centred window
MIN_DRIVER_EVENTS = 3

if __name__ == "__main__":
    print("Decomposition (hist vs fut)...")
    hist_df, fut_df, decomp = run_attribution(cfg)
    print(decomp[["ensemble", "A_S_t_total", "A_B_S_t_total",
                  "A_S_t1", "A_S_t2", "A_S_t3"]].round(5).to_string(index=False))

    print("\nRolling gamma per member...")
    for ens in cfg.ensembles:
        print(f"  {ens}...", flush=True)
        ann = annual_records(cfg, ens, *ROLLING_YEARS)
        gam = rolling_gamma(ann, cfg.days_per_year,
                            half_w=HALF_WINDOW, min_drv=MIN_DRIVER_EVENTS)
        ann.to_csv(f"{cfg.out_dir}/annual_{ens}.csv")
        gam.to_csv(f"{cfg.out_dir}/gamma_{ens}.csv")
    print(f"\nAll outputs in {cfg.out_dir}")
    print("Point the existing plotting scripts' OUT_DIR at that folder; "
          "column names are unchanged.")