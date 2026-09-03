"""Figures for the driver-attribution analysis (corrected inputs).

Reads the CSVs written by ``run_driver_attribution.py``:
  all_decomposition_results.csv, combinations_hist/fut.csv,
  annual_{ens}.csv, gamma_{ens}.csv
makeS: 
  1. plot_decomposition   -- two-panel Fig-6-style bar chart. Panel (b) uses
     the explicit ``A_S_t1..``/``A_B_S_t1..`` columns, with orange = AR+Storm
     and cyan = AR+Storm+HPNS as in the paper caption (the legacy snippet had
     these two swapped between variables and labels).
  2. plot_rolling_gamma   -- two-panel Fig-7-style gamma evolution.
  3. plot_joint_AS_timeseries -- yearly joint AR-and-Storm event counts.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
import pandas as pd

__all__ = ["plot_decomposition", "plot_rolling_gamma",
           "plot_joint_AS_timeseries"]

_COMBO_COLS = ["A_only_t_total", "B_only_t_total", "S_only_t_total",
               "A_B_t_total", "A_S_t_total", "B_S_t_total", "A_B_S_t_total"]
_COMBO_COLORS = ["#e6194b", "plum", "#ffe119", "#4363d8",
                 "#f58231", "#911eb4", "darkturquoise"]
_COMBO_LABELS = ["AR only", "Block only", "Storm only", "AR and Block, no S",
                 "AR and Storm, no B", "Block and Storm, no AR",
                 "AR, Block and Storm"]


def _stack_pos_neg(ax, x, layers, colors, width, labels=None):
    """Stacked bars handling mixed-sign layers (positives stack up,
    negatives stack down) -- same convention as the legacy figures."""
    n = len(layers[0])
    bot_p, bot_n = np.zeros(n), np.zeros(n)
    for i, (vals, col) in enumerate(zip(layers, colors)):
        vals = np.asarray(vals, dtype=float)
        lbl = labels[i] if labels else "_nolegend_"
        pos = np.where(vals > 0, vals, 0)
        neg = np.where(vals < 0, vals, 0)
        ax.bar(x, pos, width=width, bottom=bot_p, color=col, label=lbl,
               edgecolor="black", linewidth=0.4)
        ax.bar(x, neg, width=width, bottom=bot_n, color=col,
               edgecolor="black", linewidth=0.4)
        bot_p += pos
        bot_n += neg


def plot_decomposition(decomp_csv: str, out_path: str):
    """Two-panel decomposition figure from all_decomposition_results.csv."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    d = pd.read_csv(decomp_csv, dtype={"ensemble": str})
    d = d.sort_values("A_only_delta_p_C").reset_index(drop=True)
    ens = d.ensemble.astype(str)
    n = len(d)
    x = np.arange(n)
    bw = 0.4

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 15))

    # ---- (a) delta p(C) vs stacked combination contributions ----
    ax1.bar(x - bw / 2, d["A_only_delta_p_C"], width=bw,
            color="lavender", edgecolor="black", linewidth=0.5, alpha=0.9,
            label=r"$\Delta p(C)$")
    _stack_pos_neg(ax1, x + bw / 2, [d[c].values for c in _COMBO_COLS],
                   _COMBO_COLORS, bw)
    handles = [plt.Rectangle((0, 0), 1, 1, fc="lavender",
                             edgecolor="black", linewidth=0.5)]
    labels = [r"$\Delta p(C)$"]
    for c, l in zip(_COMBO_COLORS, _COMBO_LABELS):
        handles.append(plt.Rectangle((0, 0), 1, 1, fc=c,
                                     edgecolor="black", linewidth=0.5))
        labels.append(l)
    ax1.set_ylabel("Probability", fontsize=14)
    ax1.set_xticks(x)
    ax1.set_title("Decomposition of $\Delta p(C)$ into contributions from AR, HPNS block and storm combinations", fontsize=16)
    ax1.set_xticklabels(ens, rotation=45, ha="right")
    ax1.legend(handles, labels, loc="upper left", frameon=True, fontsize=14)
    ax1.axhline(0, color="black", linewidth=0.8)

    # ---- (b) AR+Storm & AR+Storm+HPNS totals, plus t1/t2/t3 breakdown ----
    # Paper caption convention: orange = AR+Storm (A_S), cyan = AR+Storm+HPNS
    # (A_B_S). Explicit columns -> no recomputation, no swapped variables.
    c_as, c_abs = "orange", "cyan"
    t_colors = ["red", "hotpink", "lightpink"]
    bw2, gap = 0.30, 0.08
    spacing = 2 * bw2 + gap + 0.30
    xb = np.arange(n) * spacing

    _stack_pos_neg(ax2, xb, [d["A_S_t_total"].values,
                             d["A_B_S_t_total"].values],
                   [c_as, c_abs], bw2)
    _stack_pos_neg(ax2, xb + bw2 + gap,
                   [d["A_S_t1"].values, d["A_S_t2"].values,
                    d["A_S_t3"].values,
                    d["A_B_S_t1"].values, d["A_B_S_t2"].values,
                    d["A_B_S_t3"].values],
                   t_colors + t_colors, bw2)

    ax2.set_xticks(xb + (bw2 + gap) / 2)
    ax2.set_xticklabels(ens, rotation=45, ha="right")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Probability", fontsize=14)
    ax2.set_xlabel("Ensemble member", fontsize=14)
    ax2.set_title("Decomposition of AR+Storm and AR+Storm+HPNS block contributions into t$_1$/t$_2$/t$_3$ terms", fontsize=16)
    ax2.legend(handles=[
        mpatches.Patch(color=c_as, label="A+S contribution"),
        mpatches.Patch(color=c_abs, label="A+B+S contribution"),
        mpatches.Patch(color=t_colors[0], label=r"t$_1$ = $\Delta\gamma\cdot p(D)_h$"),
        mpatches.Patch(color=t_colors[1], label=r"t$_2$ = $\Delta p(D)\cdot\gamma_h$"),
        mpatches.Patch(color=t_colors[2], label=r"t$_3$ = $\Delta\gamma\cdot\Delta p(D)$"),
    ], loc="upper left", fontsize=14, frameon=True)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _load_gamma_members(out_dir: str, ensembles, year_start, year_end):
    years = np.arange(year_start, year_end + 1)
    cols = {}
    for c in ("gamma_AS", "p_C", "p_C_given_AS"):
        arr = np.full((len(years), len(ensembles)), np.nan)
        for j, ens in enumerate(ensembles):
            path = f"{out_dir}/gamma_{ens}.csv"
            if os.path.exists(path):
                g = pd.read_csv(path, index_col="year")
                arr[:, j] = g[c].reindex(years).values
        cols[c] = arr
    return years, cols


def plot_rolling_gamma(out_dir: str, ensembles: Sequence[str], out_path: str,
                       year_start: int = 1980, year_end: int = 2079,
                       highlight: Sequence[str] = ("0000", "1113", "2868",
                                                   "2305")):
    """Two-panel rolling-gamma figure from gamma_{ens}.csv files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm

    years, cols = _load_gamma_members(out_dir, ensembles, year_start, year_end)
    g_arr = cols["gamma_AS"]
    with np.errstate(all="ignore"):
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("ignore", RuntimeWarning)  # all-NaN edge years
            pC_mean = np.nanmean(cols["p_C"], axis=1)
            pCgAS_mean = np.nanmean(cols["p_C_given_AS"], axis=1)
            ens_mean = np.nanmean(g_arr, axis=1)
            ens_min = np.nanmin(g_arr, axis=1)
            ens_max = np.nanmax(g_arr, axis=1)

    col_gamma, col_pC = "#E07B39", "#3A86B4"
    cmap = cm.get_cmap("tab20", len(ensembles))

    fig, axes = plt.subplots(2, 1, figsize=(14, 11), sharex=True,
                             gridspec_kw={"hspace": 0.06})

    ax = axes[0]
    ax.plot(years, pC_mean, color=col_pC, lw=2.0,
            label=r"$p(C,\,t)$: background CE rate")
    ax.plot(years, pCgAS_mean, color=col_gamma, lw=2.0,
            label=r"$p(C\,|\,A\cap S,\,t)$: CE rate given AR$\cap$Storm")
    ax.fill_between(years, pC_mean, pCgAS_mean,
                    where=pCgAS_mean >= pC_mean, color=col_gamma, alpha=0.15,
                    label=r"gap = $\gamma(A\cap S,\,t)$")
    ax.set_ylabel("Probability", fontsize=14)
    ax.legend(fontsize=11, loc="upper left")
    ax.grid(alpha=0.25)

    ax = axes[1]
    for j, ens in enumerate(ensembles):
        vals = g_arr[:, j]
        if np.all(np.isnan(vals)):
            continue
        if ens in highlight:
            ax.plot(years, vals, color=cmap(j), lw=2.0, alpha=0.7,
                    label=ens, zorder=4)
        else:
            ax.plot(years, vals, color=cmap(j), lw=0.9, alpha=0.45, label=ens)
    ax.fill_between(years, ens_min, ens_max, color=col_gamma, alpha=0.10,
                    label="Ensemble range")
    ax.plot(years, ens_mean, color=col_gamma, lw=2.5, zorder=5,
            label="Ensemble mean")
    ax.axhline(0, color="grey", lw=0.8, ls=":", zorder=1)
    ax.set_ylabel(r"$\gamma(A\cap S,\,t)$", fontsize=14)
    ax.set_xlabel("Year", fontsize=14)
    ax.legend(fontsize=11, ncol=4, loc="upper left")
    ax.grid(alpha=0.25)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_joint_AS_timeseries(out_dir: str, ensembles: Sequence[str],
                             out_path: str, year_start: int = 1980,
                             year_end: int = 2079,
                             highlight: Sequence[str] = ("0000",)):
    """Yearly joint AR-and-Storm event counts from annual_{ens}.csv."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm

    years = np.arange(year_start, year_end + 1)
    arr = np.full((len(years), len(ensembles)), np.nan)
    for j, ens in enumerate(ensembles):
        path = f"{out_dir}/annual_{ens}.csv"
        if os.path.exists(path):
            a = pd.read_csv(path, index_col="year")
            arr[:, j] = a["n_AS_all"].reindex(years).values

    mean = np.nanmean(arr, axis=1)

    def smooth(x, w=11):
        out = np.full_like(x, np.nan)
        hw = w // 2
        for i in range(len(x)):
            sl = x[max(0, i - hw): min(len(x), i + hw + 1)]
            out[i] = np.nanmean(sl) if np.any(~np.isnan(sl)) else np.nan
        return out

    cmap = cm.get_cmap("tab20", len(ensembles))
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    for j, ens in enumerate(ensembles):
        vals = arr[:, j]
        if np.all(np.isnan(vals)):
            continue
        lw, alpha, z = (2.0, 0.7, 4) if ens in highlight else (0.9, 0.45, 2)
        ax.plot(years, vals, color=cmap(j), lw=lw, alpha=alpha, label=ens,
                zorder=z)
    ax.fill_between(years, np.nanmin(arr, axis=1), np.nanmax(arr, axis=1),
                    color="steelblue", alpha=0.10, label="Ensemble range")
    ax.plot(years, mean, color="darkblue", lw=2.8, zorder=5,
            label="Ensemble mean")
    ax.plot(years, smooth(mean), color="red", lw=2.2, ls="--", zorder=6,
            label="11-yr smoothed mean")
    ax.set_xlabel("Year", fontsize=14)
    ax.set_ylabel(r"Number of joint AR$\cap$Storm events / year", fontsize=14)
    ax.legend(fontsize=10, ncol=4, loc="upper left")
    ax.grid(alpha=0.25)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path