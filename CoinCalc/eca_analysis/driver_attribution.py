"""Driver attribution for compound events (gamma decomposition), adapted to
the corrected pipeline outputs.


Date arithmetic is 360-day-calendar aware (the legacy rolling-gamma code used
Gregorian ``datetime``, which mis-steps across month boundaries on this
calendar).

* Season filter defaults to JJA {06,07,08} because blocking data exists only
  for JJA; configurable for AR/Storm-only analyses.
* Driver-combination DENOMINATORS use the chronological unique-sets sweep;
  compound NUMERATORS use raw-event overlap with exclusive categorisation --
  exactly as in the paper's method description and legacy code.

Output frames use the same column names as the legacy scripts
(`p(C)`, `p(C|A and S)`, `A_S_t_total`, ...) so existing plotting code runs
unchanged on corrected data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "AttributionConfig", "add_days_360",
    "load_compound_windows", "unique_driver_sets",
    "classify_compound_drivers", "attribution_probs",
    "decomposition_terms", "build_decomposition_table",
    "find_joint_AS_events", "annual_records", "rolling_gamma",
]

EVENT_TYPES = ("A", "B", "S")   # AR, Block (HPNS), Storm
COMBO_KEYS = ("A", "B", "S", "A and B", "A and S", "B and S",
              "A and B and S", "none")
_MAPPING = {(0, 0, 0): "none", (0, 0, 1): "S", (0, 1, 0): "B",
            (0, 1, 1): "B and S", (1, 0, 0): "A", (1, 0, 1): "A and S",
            (1, 1, 0): "A and B", (1, 1, 1): "A and B and S"}


# --------------------------------------------------------------------------- #
# 360-day calendar arithmetic
# --------------------------------------------------------------------------- #
def add_days_360(yyyymmdd: int, offset: int) -> int:
    """Add ``offset`` days to an integer yyyymmdd label on the 360-day
    calendar (every month has 30 days). Works for negative offsets.

    """
    y, m, d = yyyymmdd // 10000, (yyyymmdd // 100) % 100, yyyymmdd % 100
    total = (y * 12 + (m - 1)) * 30 + (d - 1) + offset
    y2, rem = divmod(total, 360)
    m2, d2 = divmod(rem, 30)
    return y2 * 10000 + (m2 + 1) * 100 + (d2 + 1)


def _overlaps(s1, e1, s2, e2) -> bool:
    """Inclusive interval overlap on integer yyyymmdd labels (ordering of the
    labels is calendar-safe; only arithmetic needs the 360-day helper)."""
    return int(s1) <= int(e2) and int(e1) >= int(s2)


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
@dataclass
class AttributionConfig:
    national_episodes_csv: str          # eca_episodes_national_JJAS.csv
    ar_csv: str                         # ar_events_start_end.csv
    storms_csv_template: str            # .../storms_{ensemble}_grouped.csv
    blocking_hist_csv_template: str     # .../blocking_..._{ensemble}_1979_18_grouped.csv
    blocking_fut_csv_template: str      # .../blocking_..._{ensemble}_2060_79_grouped.csv
    out_dir: str = "."
    ensembles: Sequence[str] = ("0000", "1113", "1554", "1649", "1843",
                                "1935", "2123", "2242", "2305", "2335",
                                "2491", "2868")
    wet_threshold: float = 20.0
    delT: int = 4
    season_months: frozenset = frozenset({"06", "07", "08"})  # JJA (blocking)
    days_per_year: int = 90             # 3 x 30 on the 360-day calendar
    onset_offset: int = -1              # window starts 1 day before CE onset
    period_hist: tuple = (1980, 1999)
    period_fut: tuple = (2060, 2079)


# --------------------------------------------------------------------------- #
# compound windows from the corrected national episodes
# --------------------------------------------------------------------------- #
def load_compound_windows(cfg: AttributionConfig, ensemble: str,
                          year_range: Optional[tuple] = None) -> pd.DataFrame:
    """Attribution windows for one ensemble's UK-wide compound events.

    Returns columns: start_date, end_date (ints, window already includes the
    ``onset_offset`` pre-onset day), year, n_extreme_days.

    Filters: event_type == "compound" (>=2 extreme days by construction),
    configured threshold and delT, episode START month in season_months
    (legacy behaviour: an August-starting episode keeps any September days).
    """
    df = pd.read_csv(cfg.national_episodes_csv,
                     dtype={"start_yyyymmdd": str, "end_yyyymmdd": str,
                            "ensemble": str})
    df = df[(df.ensemble == str(ensemble))
            & (df.event_type == "compound")
            & (df.wet_threshold == cfg.wet_threshold)
            & (df.delT == cfg.delT)]
    df = df[df.start_yyyymmdd.str[4:6].isin(cfg.season_months)]
    if year_range is not None:
        y = df.start_yyyymmdd.str[:4].astype(int)
        df = df[(y >= year_range[0]) & (y <= year_range[1])]
    out = pd.DataFrame({
        "start_date": [add_days_360(int(s), cfg.onset_offset)
                       for s in df.start_yyyymmdd],
        "end_date": df.end_yyyymmdd.astype(int).values,
        "year": df.start_yyyymmdd.str[:4].astype(int).values,
        "n_extreme_days": df.duration.values,
    })
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# driver loading (legacy file formats, unchanged)
# --------------------------------------------------------------------------- #
def _season_filter(series_dates, months: frozenset):
    return series_dates.astype(int).astype(str).str[4:6].isin(months)


def load_drivers(cfg: AttributionConfig, ensemble: str, year_range: tuple,
                 blocking: str):
    """Return (ar_events, block_events, storm_events) as lists of
    (start, end) int tuples for the given period. ``blocking`` in
    {"hist", "fut"} selects which blocking file (data only exists for the two
    end-of-century windows)."""
    y0, y1 = year_range

    ar = pd.read_csv(cfg.ar_csv)
    ar = ar[(ar.ensemble == int(ensemble)) & (ar.AR_duration >= 1)]
    yrs = ar.AR_start_date.astype(int).astype(str).str[:4].astype(int)
    ar = ar[(yrs >= y0) & (yrs <= y1)]
    ar = ar[_season_filter(ar.AR_start_date, cfg.season_months)]
    ar_events = [(int(r.AR_start_date), int(r.AR_end_date))
                 for r in ar.itertuples()]

    st = pd.read_csv(cfg.storms_csv_template.format(ensemble=ensemble))
    st = st[st.duration >= 1]
    yrs = st.event_start.astype(int).astype(str).str[:4].astype(int)
    st = st[(yrs >= y0) & (yrs <= y1)]
    st = st[_season_filter(st.event_start, cfg.season_months)]
    st_events = [(int(r.event_start), int(r.event_end))
                 for r in st.itertuples()]

    tmpl = (cfg.blocking_hist_csv_template if blocking == "hist"
            else cfg.blocking_fut_csv_template)
    bl = pd.read_csv(tmpl.format(ensemble=ensemble))
    bl = bl[bl.duration >= 1]
    yrs = bl.event_start.astype(int).astype(str).str[:4].astype(int)
    bl = bl[(yrs >= y0) & (yrs <= y1)]
    bl_events = [(int(r.event_start), int(r.event_end))
                 for r in bl.itertuples()]

    return ar_events, bl_events, st_events


# --------------------------------------------------------------------------- #
# unique-sets chronological sweep (faithful port of the legacy algorithm)
# --------------------------------------------------------------------------- #
def unique_driver_sets(ar_events, bl_events, st_events) -> dict:
    """Group A/B/S driver events into unique, non-overlapping temporal sets
    and count each combination. Direct port of the legacy sweep: at each step
    take the earliest unconsumed event across types, pull in any other type's
    next event that overlaps the growing set, record the combination, advance.
    """
    all_events = dict(zip(EVENT_TYPES, [list(ar_events), list(bl_events),
                                        list(st_events)]))
    for et in EVENT_TYPES:
        all_events[et].sort()
    max_len = {et: len(all_events[et]) for et in EVENT_TYPES}
    nevent = {et: 0 for et in EVENT_TYPES}
    counts = dict(zip(COMBO_KEYS, [0] * len(COMBO_KEYS)))

    def nxt(et):
        return (all_events[et][nevent[et]]
                if nevent[et] < max_len[et] else None)

    while nevent != max_len:
        avail = {et: nxt(et) for et in EVENT_TYPES if nxt(et) is not None}
        earliest = min(v[0] for v in avail.values())
        include = {et: v for et, v in avail.items() if v[0] == earliest}
        exclude = {et: v for et, v in avail.items() if v[0] != earliest}

        changed = True
        while changed:
            changed = False
            for et in sorted(exclude, key=lambda k: exclude[k]):
                s, e = exclude[et]
                if any(_overlaps(s, e, s2, e2)
                       for s2, e2 in include.values()):
                    include[et] = exclude.pop(et)
                    changed = True
                    break

        key = ("A" in include, "B" in include, "S" in include)
        counts[_MAPPING[tuple(int(k) for k in key)]] += 1
        for et in include:
            nevent[et] += 1
    return counts


# --------------------------------------------------------------------------- #
# compound-event categorisation (numerators)
# --------------------------------------------------------------------------- #
def classify_compound_drivers(windows: pd.DataFrame, ar_events, bl_events,
                              st_events) -> dict:
    """For each compound window, record which drivers overlap it at least
    once, categorised exclusively (legacy behaviour: raw driver events, not
    unique sets, are used for this overlap test)."""
    counts = {"A_only": 0, "B_only": 0, "S_only": 0, "A_B": 0, "A_S": 0,
              "B_S": 0, "A_B_S": 0, "None": 0}
    key_map = {(1, 0, 0): "A_only", (0, 1, 0): "B_only", (0, 0, 1): "S_only",
               (1, 1, 0): "A_B", (1, 0, 1): "A_S", (0, 1, 1): "B_S",
               (1, 1, 1): "A_B_S", (0, 0, 0): "None"}
    for r in windows.itertuples():
        has = tuple(int(any(_overlaps(r.start_date, r.end_date, s, e)
                            for s, e in ev))
                    for ev in (ar_events, bl_events, st_events))
        counts[key_map[has]] += 1
    return counts


# --------------------------------------------------------------------------- #
# probabilities table (legacy column names preserved)
# --------------------------------------------------------------------------- #
_NUMER = {"A": "A_only", "B": "B_only", "S": "S_only", "A and B": "A_B",
          "A and S": "A_S", "B and S": "B_S", "A and B and S": "A_B_S"}


def attribution_probs(ensemble, windows, driver_counts, combo_counts,
                      n_years, days_per_year) -> dict:
    total_days = days_per_year * n_years
    out = {"ensemble": ensemble, "p(C)": len(windows) / total_days}
    for k, nk in _NUMER.items():
        nD = driver_counts[k]
        nCD = combo_counts[nk]
        out[f"p({k})"] = nD / total_days
        out[f"p({k} and C)"] = nCD / total_days
        out[f"p(C|{k})"] = nCD / nD if nD > 0 else 0.0
        out[f"{k} count"] = nD
    return out


# --------------------------------------------------------------------------- #
# decomposition terms (t1, t2, t3) with the exact identity preserved
# --------------------------------------------------------------------------- #
def decomposition_terms(hist: pd.Series, fut: pd.Series, key: str) -> dict:
    """t1 = dgamma * p_h(D); t2 = dp(D) * gamma_h; t3 = dgamma * dp(D).
    Exact identity: t1+t2+t3 == gamma_f*p_f(D) - gamma_h*p_h(D)."""
    gam_h = hist[f"p(C|{key})"] - hist["p(C)"]
    gam_f = fut[f"p(C|{key})"] - fut["p(C)"]
    dgam = gam_f - gam_h
    dpD = fut[f"p({key})"] - hist[f"p({key})"]
    t1 = dgam * hist[f"p({key})"]
    t2 = dpD * gam_h
    t3 = dgam * dpD
    return {"t1": t1, "t2": t2, "t3": t3, "t_total": t1 + t2 + t3,
            "delta_p_event": dpD, "delta_p_C": fut["p(C)"] - hist["p(C)"]}


_PREFIX = {"A": "A_only", "B": "B_only", "S": "S_only", "A and B": "A_B",
           "A and S": "A_S", "B and S": "B_S", "A and B and S": "A_B_S"}


def build_decomposition_table(hist_df: pd.DataFrame,
                              fut_df: pd.DataFrame) -> pd.DataFrame:
    """All-combination decomposition, legacy column names
    (``{prefix}_t_total`` etc.) plus explicit ``{prefix}_t1/t2/t3`` columns so
    the panel-(b) breakdown can never mix up which combo a term belongs to
    (the legacy plotting snippet swapped 'A and S' / 'A and B and S')."""
    hist_df = hist_df.set_index("ensemble")
    fut_df = fut_df.set_index("ensemble")
    rows = []
    for ens in hist_df.index:
        row = {"ensemble": ens}
        for key, prefix in _PREFIX.items():
            t = decomposition_terms(hist_df.loc[ens], fut_df.loc[ens], key)
            row[f"{prefix}_delta_p_event"] = t["delta_p_event"]
            row[f"{prefix}_delta_p_C"] = t["delta_p_C"]
            row[f"{prefix}_t_total"] = t["t_total"]
            row[f"{prefix}_t1"] = t["t1"]
            row[f"{prefix}_t2"] = t["t2"]
            row[f"{prefix}_t3"] = t["t3"]
        rows.append(row)
    return (pd.DataFrame(rows)
            .sort_values("A_only_delta_p_C")
            .reset_index(drop=True))


# --------------------------------------------------------------------------- #
# rolling gamma for AR-and-Storm (legacy method, corrected inputs)
# --------------------------------------------------------------------------- #
def find_joint_AS_events(ar_events, st_events):
    """Pairwise AR/storm overlaps (legacy simplification, kept)."""
    joint = []
    for a_s, a_e in ar_events:
        for s_s, s_e in st_events:
            if _overlaps(a_s, a_e, s_s, s_e):
                start = min(a_s, s_s)
                joint.append({"start": start, "end": max(a_e, s_e),
                              "year": start // 10000})
    return joint


def annual_records(cfg: AttributionConfig, ensemble: str,
                   year_start: int, year_end: int) -> pd.DataFrame:
    """Per-year n_C, n_AS_all, n_C_given_AS (legacy column names)."""
    windows = load_compound_windows(cfg, ensemble,
                                    year_range=(year_start, year_end))
    ar_events, _bl, st_events = load_drivers(
        cfg, ensemble, (year_start, year_end), blocking="hist")
    joint = pd.DataFrame(find_joint_AS_events(ar_events, st_events))
    rows = []
    for yr in range(year_start, year_end + 1):
        w = windows[windows.year == yr]
        j = joint[joint.year == yr] if len(joint) else joint
        n_c_as = sum(
            any(_overlaps(r.start_date, r.end_date, jr.start, jr.end)
                for jr in j.itertuples())
            for r in w.itertuples()) if len(j) else 0
        rows.append({"year": yr, "n_C": len(w), "n_AS_all": len(j),
                     "n_C_given_AS": n_c_as})
    return pd.DataFrame(rows).set_index("year")


def rolling_gamma(annual: pd.DataFrame, days_per_year: int,
                  half_w: int = 5, min_drv: int = 3) -> pd.DataFrame:
    """Centred rolling gamma(A and S, t) (legacy semantics and columns)."""
    years = annual.index.values
    out = []
    for t in years:
        lo, hi = t - half_w, t + half_w
        if lo < years[0] or hi > years[-1]:
            out.append({"year": t, "gamma_AS": np.nan, "p_C": np.nan,
                        "p_C_given_AS": np.nan, "n_AS_all": np.nan,
                        "n_C_given_AS": np.nan})
            continue
        win = annual.loc[lo:hi]
        p_c = win.n_C.sum() / (len(win) * days_per_year)
        n_as = win.n_AS_all.sum()
        if n_as < min_drv:
            p_cgas, gam = np.nan, np.nan
        else:
            p_cgas = win.n_C_given_AS.sum() / n_as
            gam = p_cgas - p_c
        out.append({"year": t, "gamma_AS": gam, "p_C": p_c,
                    "p_C_given_AS": p_cgas, "n_AS_all": n_as,
                    "n_C_given_AS": win.n_C_given_AS.sum()})
    return pd.DataFrame(out).set_index("year")


# --------------------------------------------------------------------------- #
# top-level runner
# --------------------------------------------------------------------------- #
def run_attribution(cfg: AttributionConfig):
    """Produce combinations_hist/fut and the decomposition table for all
    ensembles (legacy-compatible CSVs written to cfg.out_dir)."""
    import os
    os.makedirs(cfg.out_dir, exist_ok=True)
    hist_rows, fut_rows = [], []
    for ens in cfg.ensembles:
        for period, blocking, sink in (
                (cfg.period_hist, "hist", hist_rows),
                (cfg.period_fut, "fut", fut_rows)):
            windows = load_compound_windows(cfg, ens, year_range=period)
            ar, bl, st = load_drivers(cfg, ens, period, blocking=blocking)
            dcounts = unique_driver_sets(ar, bl, st)
            ccounts = classify_compound_drivers(windows, ar, bl, st)
            n_years = period[1] - period[0] + 1
            sink.append(attribution_probs(ens, windows, dcounts, ccounts,
                                          n_years, cfg.days_per_year))
    hist_df = pd.DataFrame(hist_rows)
    fut_df = pd.DataFrame(fut_rows)
    decomp = build_decomposition_table(hist_df, fut_df)
    hist_df.to_csv(f"{cfg.out_dir}/combinations_hist.csv", index=False)
    fut_df.to_csv(f"{cfg.out_dir}/combinations_fut.csv", index=False)
    decomp.to_csv(f"{cfg.out_dir}/all_decomposition_results.csv", index=False)
    return hist_df, fut_df, decomp