#!/usr/bin/env python3
"""you can edit this run script for the JJAS compound-event ECA pipeline.
you need to have the eca_analysis package installed (it's fairly  quick)
edit the config below, then:

    python run_eca.py

"""
import numpy as np
from eca_analysis.pipeline import ECAConfig, run
from eca_analysis import flag_wet_events

cfg = ECAConfig(
    # ---- paths -----------------------------------------------------------
    # input NetCDFs expected. the code is optimised for the UKCP18 p110 data, 
    # but you can use any data with the same structure, or you have to edit 
    # some things. curentlu, the code expects the following structure:
    # :  <data_dir>/<region>/<prefix><ensemble>_<region>.nc
    data_dir="/home/users/elena.dauster/Documents/python/CoinCalc/data_for_ECA",
    # outputs written to:
    #   <out_dir>/events_yyyymmdd/<prefix><ens>_events_<thr>mmh_delT_<d>_JJAS.csv
    #   <out_dir>/eca_summary_JJAS.csv
    out_dir="/home/users/elena.dauster/Documents/python/CoinCalc/data/events_yyyymmdd",

    # ---- what to run -----------------------------------------------------
    ensembles=("0000", "1113", "1554", "1649", "1843", "1935", "2123", "2242", "2305",
                "2335", "2491", "2868"),

    wet_thresholds=(20, 24, 28),     # mm/h wet-day thresholds
    delT_values=(1, 2, 3, 4),        # ECA window widths
    tau=1,                           # ECA lag
    len_wet=1,                       # consecutive days a wet event requires
    season=(6, 7, 8, 9),             # JJAS; blocks are per calendar year
    ensemble_prefix="p110",          # filename prefix

    # ---- statistics ------------------------------------------------------
    sigtest="poisson",               # exact analytic (fast); or
    # sigtest="shuffle.surrogate",   # within-block shuffle test (slow:
    # shuffle_reps=1000,             #   reps x blocks x regions x combos)
    # seed=42,                       # reproducible shuffle p-values

    # ---- advanced: swap the event detector -------------------------------
    # Any callable (data, len_wet, threshold) -> 0/1 array, applied per
    # (year, JJAS) block. Default is flag_wet_events (strict > threshold).
    # ex:inclusive threshold instead:
    # detector=lambda d, n, t: (np.asarray(d) >= t).astype(int),
    detector=flag_wet_events,        # (default)
)

if __name__ == "__main__":
    summary = run(cfg)
    print(summary.groupby(["wet_threshold", "delT"])
          [["n_events", "n_compound_days", "n_compound_episodes"]].sum())