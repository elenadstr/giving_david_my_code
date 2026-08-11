#!/usr/bin/env python3
"""Render the attribution figures from the corrected-data CSVs produced by
run_driver_attribution.py.

Run AFTER run_driver_attribution.py:   python run_attribution_plots.py

Produces in <ATTRIB_DIR>/figs/:
  compound_event_decomposition.png   (Fig-6-style two-panel bar chart)
  rolling_gamma_AR_Storm.png         (Fig-7-style gamma evolution)
  timeseries_coinciding_AR_Storm.png (joint AR-and-Storm events per year)

Panel (b) of the decomposition uses the explicit A_S_t1..3 / A_B_S_t1..3
columns with orange = AR+Storm and cyan = AR+Storm+HPNS, matching the paper
caption (the legacy snippet had the two combinations swapped between
variables and labels).
"""
from eca_analysis.attribution_plots import (
    plot_decomposition, plot_rolling_gamma, plot_joint_AS_timeseries,
)

ATTRIB_DIR = ("/home/users/elena.dauster/giving_david_my_data/data/"
              "CC_compound_outputs/attribution")

ENSEMBLES = ("0000", "1113", "1554", "1649", "1843", "1935",
             "2123", "2242", "2305", "2335", "2491", "2868")
YEAR_START, YEAR_END = 1980, 2079
HIGHLIGHT = ("0000", "1113", "2868", "2305")   # thicker gamma lines

if __name__ == "__main__":
    figs = f"{ATTRIB_DIR}/figs"
    p1 = plot_decomposition(
        f"{ATTRIB_DIR}/all_decomposition_results.csv",
        f"{figs}/compound_event_decomposition.png")
    p2 = plot_rolling_gamma(
        ATTRIB_DIR, ENSEMBLES, f"{figs}/rolling_gamma_AR_Storm.png",
        year_start=YEAR_START, year_end=YEAR_END, highlight=HIGHLIGHT)
    p3 = plot_joint_AS_timeseries(
        ATTRIB_DIR, ENSEMBLES, f"{figs}/timeseries_coinciding_AR_Storm.png",
        year_start=YEAR_START, year_end=YEAR_END)
    for p in (p1, p2, p3):
        print(f"wrote {p}")