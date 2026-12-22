"""Figures shared by the Streamlit app and the README (matplotlib, light theme).

Colours follow the variant, never its rank: baseline, optimised and robust always
use categorical slots 1-3 of a colour-blind-validated palette.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

VARIANT_COLORS = {"baseline": "#257de0", "optimised": "#f47230", "robust": "#00b894"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

METRIC_LABELS = {
    "cancelled": "Cancelled flights over the horizon",
    "otp": "On-time performance (arrival ≤ 15 min late)",
    "stability": "Schedule stability (share flown by planned tail)",
    "swapped_flights": "Flights flown by a swapped-in tail",
    "missed_checks": "Missed A-checks",
    "avg_arr_delay_min": "Average arrival delay (min)",
}


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def mc_distributions(runs: pd.DataFrame, metrics: list[str]) -> plt.Figure:
    """Box plots of Monte Carlo metrics, one panel per metric, one box per variant."""
    variants = [v for v in VARIANT_COLORS if v in set(runs["variant"])]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.6), squeeze=False)
    for ax, metric in zip(axes[0], metrics, strict=True):
        data = [runs.loc[runs["variant"] == v, metric].to_numpy() for v in variants]
        bp = ax.boxplot(
            data,
            patch_artist=True,
            widths=0.55,
            showfliers=True,
            medianprops={"color": TEXT, "linewidth": 2},
            whiskerprops={"color": TEXT_2, "linewidth": 1.2},
            capprops={"color": TEXT_2, "linewidth": 1.2},
            flierprops={"marker": "o", "markersize": 3, "alpha": 0.4, "markeredgecolor": TEXT_2},
        )
        for patch, v in zip(bp["boxes"], variants, strict=True):
            patch.set_facecolor(VARIANT_COLORS[v])
            patch.set_alpha(0.85)
            patch.set_edgecolor("white")
            patch.set_linewidth(2)
        ax.set_xticks(range(1, len(variants) + 1), variants, color=TEXT)
        ax.set_title(METRIC_LABELS.get(metric, metric), fontsize=10, color=TEXT, loc="left")
        _style(ax)
    n = runs.groupby("variant").size().iloc[0]
    fig.suptitle(
        f"Monte Carlo disruption simulation, {n} runs per variant (same draws)",
        fontsize=11,
        color=TEXT,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    return fig


def weight_sensitivity(oat: pd.DataFrame, current: dict[str, float]) -> plt.Figure:
    """Net flow of each variant as one criterion's weight sweeps from 0 to 1."""
    crits = list(dict.fromkeys(oat["criterion"]))
    fig, axes = plt.subplots(
        1, len(crits), figsize=(3.6 * len(crits), 3.2), sharey=True, squeeze=False
    )
    for ax, c in zip(axes[0], crits, strict=True):
        sub = oat[oat["criterion"] == c]
        for v, g in sub.groupby("alternative"):
            ax.plot(
                g["weight"], g["phi"], color=VARIANT_COLORS.get(v, TEXT_2), linewidth=2, label=v
            )
        ax.axvline(current[c], color=TEXT_2, linewidth=1, linestyle=":")
        ax.set_title(f"weight on {c}", fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("weight", fontsize=9, color=TEXT_2)
        _style(ax)
    axes[0][0].set_ylabel("PROMETHEE II net flow φ", fontsize=9, color=TEXT_2)
    axes[0][-1].legend(frameon=False, fontsize=9, loc="best")
    fig.suptitle(
        "Ranking sensitivity: dotted line = BWM weight", fontsize=11, color=TEXT, x=0.01, ha="left"
    )
    fig.tight_layout()
    return fig
