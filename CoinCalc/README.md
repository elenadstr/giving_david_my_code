# eca_analysis — pure-Python ECA (JJAS, year-blocked)

I am happy to say, that this is the full python imlementation for
the rpy2/Coincalc dependency. There were some issues with it that meant
it wasn't usable directly and some tweaks were made, but it now riuns.

I don't run the 'event-analysis ' package as the engine cause: 
1. Returns only rates/p-values, never coincidence indices. But mu compound/
single CSVs are built from indices
2. Requires `pandas.DatetimeIndex`, which doesn't work with our 360 day
calendar
3. The analytical p-value uses:ΔT/(T−τ) and CoinCalc uses (ΔT+1)/(T−τ)
, so the rates match but the p-values don't

Currently, it has a JJAS restriciton, which can obvs be changed. 
!! it currently has a per-year blocking, this will need to be modified
if we want to do winter compounds. That being said, this is something 
i have done in UKCI, but that one doesn't use ECA. I don't think it's 
too hard to fix, I just haven't had time or the need to do it yet !!

## Compound-event definition (maintainer-confirmed, supersedes legacy)
A wet event is **compound** iff another wet event lies within the ECA window
(lags τ..τ+ΔT) before OR after it, in the same (year, JJAS) block — i.e. 
the union of the self-ECA precursor and trigger indicces. Events with no such
neighbour are **single**. Episodes = connected components of that linkage
(≥ 2 events).

ex: (τ=1, ΔT≥2): `[0,1,0,0,1,1,0,1,0,0,0,0,0,1]`
→ compound positions {1,4,5,7} (one episode, 4 extremes), single {13}
(13 is single even though it lies exactly 6 days after 7: linkage is the ECA
window). Pinned by `test_compound_membership_maintainer_example`.


## per-compound-event statistics
(eca_eipsodes_JJAS.csv)
Each pipeline run now also writes one row per compound episode: 
- start_yyyymmdd: first/last day of the episode
- duration: number of extreme-rain days
- length: span of the episode
- year: JJAS block year
- index: time-steo indices
- rain_days: member dates 

## Regional vs national episodes (two CSVs)

Each run writes two per-episode tables:

eca_episodes_regional_JJAS.csv -- one row per compound episode within a single region (columns: ensemble, region, wet_threshold, delT, year, start/end index, start/end_yyyymmdd, duration, length, rain_days).
eca_episodes_national_JJAS.csv -- one row per UK-wide episode. A day is nationally wet if ANY region has an extreme that day; linkage then runs on that pooled daily series, so an event that is in one region one day and a different region the next is counted as a single event. Same columns plus a regions column listing every region that contributed a rain day to the episode. No region column (it is UK-wide by construction).

Both use the identical start/end/duration/length definitions and the same ECA-window linkage and (year, JJAS) blocking; only the input series differs (one region vs. the OR across regions). duration counts distinct wet days (a day with two wet regions still counts once). Both files always carry a header row even when a (threshold, delT) combination yields no episodes.

Note: an event can be national without being compound in any single region (e.g. Scotland day 1 + Wales day 2: neither region has a 2-day episode, but the UK does). Conversely a strong regional episode always appears nationally, possibly merged with neighbouring days from other regions.



## Layout
- `eca_analysis/eca.py` — core ECA (`eca_ts` = CC.eca.ts port with indices &
  counts; `eca_blocked` = year-blocked aggregate with exact Poisson-binomial
  or within-block shuffle significance; `flag_wet_events`; `jjas_year_blocks`)
- `eca_analysis/compound.py` — `compound_membership`, `compound_episodes`,
  `classify_days`, and the `legacy_*` functions
- `eca_analysis/pipeline.py` — drop-in driver (edit paths in `ECAConfig` /
  `__main__`); writes the same single/compound/no-events CSVs (JJAS-only,
  suffix `_JJAS`) plus `eca_summary_JJAS.csv` with counts, rates, p-values,
  compound/single day counts and episode counts
- `tests/` — `python -m pytest tests/` (14 tests: fuzz vs literal R
  transcription, p-value formula, independent cross-check vs the PyPI
  `event-analysis` package, block-boundary properties, maintainer example,
  end-to-end pipeline on synthetic 360-day data)

## Sliding window compund ECA figs

Run via `run_compound_eca_windows.py` (edit paths/delT). Outputs two PNGs per ensemble plus `compound_eca_windows.csv`
(ensemble, region, period, regime, threshold, k_trig, band_lo, band_hi,
significant). The `significant` column is the `results_fixed/thermo` dict in
long form.

`year_blocked=True` (default) blocks JJAS by year within each window (no
Sep->next-Jun bridging; null is an exact Poisson-binomial). `year_blocked=False`
concatenates JJAS across the window to reproduce the original PNGs exactly --
its numbers run higher because cross-year coincidences are retained. The band
comes from the same `trigger_null_pmf` used for the pipeline p-values, so band
and significance never disagree.