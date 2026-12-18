"""Charts for the analysis side of the project. Needs matplotlib: pip install -e ".[analysis]"."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from insurance_pricing.features import CATEGORIES, FEATURE_SETS

# Validated categorical slots 1 and 2 (light surface); text uses neutral inks, never series colors
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#ececec"
AXIS = "#bdbdbd"
GLM_COLOR = "#257de0"      # slot 1: blue
ONE_WAY_COLOR = "#f47230"  # slot 2: orange
XGB_COLOR = "#00b894"      # slot 3: aqua


def plot_relativities(table: pd.DataFrame, base: dict, path: str | Path) -> Path:
    """One panel per rating factor: one-way vs GLM relativity, GLM with 95% intervals.

    All panels share one log scale (relativities multiply), so panel heights can be compared
    directly: the taller the spread, the more that factor moves the price. The share of
    exposure in each level is printed under its label instead of on a second axis.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    factors = FEATURE_SETS["glm"]["categorical"]
    compare = "xgb_relativity" in table.columns  # GLM vs XGBoost chart; one-way is left out
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2), facecolor=SURFACE)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.84, bottom=0.09, wspace=0.18, hspace=0.42)

    for ax, factor in zip(axes.flat, factors, strict=False):
        rows = table[table["factor"] == factor].set_index("level").loc[CATEGORIES[factor]]
        x = np.arange(len(rows))
        glm = rows["glm_relativity"].to_numpy()
        yerr = np.vstack([glm - rows["ci_low"].to_numpy(), rows["ci_high"].to_numpy() - glm])
        ordered = len(rows) > 2

        ax.set_facecolor(SURFACE)
        ax.set_yscale("log")
        ax.set_ylim(0.4, 10)
        ax.set_yticks([0.5, 1, 2, 4, 8])
        ax.set_yticklabels(["0.5×", "1×", "2×", "4×", "8×"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axhline(1.0, color=AXIS, linewidth=1.0, zorder=1)

        other_column = "xgb_relativity" if compare else "one_way_relativity"
        ax.plot(x, rows[other_column], color=XGB_COLOR if compare else ONE_WAY_COLOR,
                linewidth=1.6 if ordered else 0, marker="s" if compare else "D", markersize=6.5,
                markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=5 if compare else 3)
        ax.errorbar(x, glm, yerr=yerr, color=GLM_COLOR, linewidth=2.0 if ordered else 0,
                    marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.2,
                    elinewidth=1.4, capsize=0, zorder=4)

        # label only the extremes of the GLM series, away from the other series so nothing collides
        base_index = int(np.argmax(rows["is_base"]))
        one_way = rows[other_column].to_numpy()
        for i in {int(np.argmax(glm)), int(np.argmin(glm))} - {base_index}:
            if i == len(rows) - 1 and ordered:  # last point: put the label to its right, in the margin
                offset, align, va = (11, 0), "left", "center"
            elif one_way[i] > glm[i]:
                offset, align, va = (0, -13), "center", "top"
            else:
                offset, align, va = (0, 13), "center", "bottom"
            ax.annotate(f"{glm[i]:.2f}×", (x[i], glm[i]), textcoords="offset points", xytext=offset,
                        ha=align, va=va, fontsize=9, color=TEXT, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([f"{lvl}\n{share * 100:.1f}%" for lvl, share in
                            zip(rows.index, rows["exposure_share"], strict=True)],
                           fontsize=8.5, color=TEXT_MUTED)
        ax.set_xlim(-0.5, len(rows) - 0.5 + (0.45 if ordered else 0))  # room for a label past the last point
        ax.tick_params(axis="y", labelsize=9, colors=TEXT_MUTED, length=0)
        ax.tick_params(axis="x", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.set_title(factor.replace("_", " "), loc="left", fontsize=12, color=TEXT, fontweight="bold")

    # last panel: legend and reading notes
    note = axes.flat[len(factors)]
    note.axis("off")
    handles = [
        Line2D([0], [0], color=GLM_COLOR, marker="o", markersize=8, linewidth=2,
               markeredgecolor=SURFACE, label="GLM relativity (95% interval)"),
        Line2D([0], [0], color=XGB_COLOR if compare else ONE_WAY_COLOR, marker="s" if compare else "D",
               markersize=6.5, linewidth=1.6, markeredgecolor=SURFACE,
               label="XGBoost partial dependence" if compare else "One-way: observed vs base level"),
    ]
    note.legend(handles=handles, loc="upper left", frameon=False, fontsize=10, labelcolor=TEXT)
    numeric = table[table["factor"].isin(FEATURE_SETS["glm"]["numeric"])]
    lines = [
        "Base level of each factor (largest exposure) = 1×.",
        "Percentages under the labels: share of exposure.",
        f"Base frequency: {base['frequency']:.4f} claims per year.",
    ]
    for row in numeric.itertuples():
        lines.append(f"{row.factor}: {row.glm_relativity:.3f}× per +1 unit "
                     f"({row.ci_low:.3f} to {row.ci_high:.3f}).")
    note.text(0.0, 0.62, "\n".join(lines), transform=note.transAxes, fontsize=10, color=TEXT_MUTED,
              va="top", linespacing=1.7)

    if compare:
        title = "GLM vs XGBoost: how each rating factor moves the claim frequency"
        subtitle = ("Both are ratios to the same base level. Where green leaves blue, XGBoost learned "
                    "something the GLM cannot. Log scale.")
    else:
        title = "How each rating factor moves the claim frequency"
        subtitle = ("Where blue and orange differ, the factor was borrowing signal from "
                    "other factors. Log scale, shared by all panels.")
    fig.text(0.06, 0.945, title, fontsize=17, color=TEXT, fontweight="bold", ha="left")
    fig.text(0.06, 0.905, subtitle, fontsize=10.5, color=TEXT_MUTED, ha="left")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_importance(table: pd.DataFrame, path: str | Path) -> Path:
    """Two panels, same variable order: XGBoost's SHAP importance, and permutation for both models."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    table = table.sort_values("shap_mean_abs", ascending=True)  # biggest ends up on top
    y = np.arange(len(table))
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=SURFACE, sharey=True)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.78, bottom=0.12, wspace=0.08)

    left.barh(y, table["shap_mean_abs"], height=0.6, color=XGB_COLOR)
    for yi, value, share in zip(y, table["shap_mean_abs"], table["shap_share_%"], strict=True):
        left.text(value + table["shap_mean_abs"].max() * 0.015, yi, f"{share:.0f}%", va="center",
                  fontsize=10, color=TEXT, fontweight="bold")
    left.set_xlim(0, table["shap_mean_abs"].max() * 1.18)
    left.set_title("XGBoost: size of each variable's effect (SHAP)", loc="left", fontsize=12,
                   color=TEXT, fontweight="bold")
    left.set_xlabel("average effect on log-frequency  (label = share of total)", fontsize=9.5, color=TEXT_MUTED)

    height = 0.34
    right.barh(y + height / 2, table["perm_glm"], height=height, color=GLM_COLOR)
    right.barh(y - height / 2, table["perm_xgb"], height=height, color=XGB_COLOR)
    right.set_xlim(0, max(table["perm_glm"].max(), table["perm_xgb"].max()) * 1.08)
    right.set_title("Both models: how much worse when scrambled", loc="left", fontsize=12,
                    color=TEXT, fontweight="bold")
    right.set_xlabel("increase in test deviance (bigger = relied on more)", fontsize=9.5, color=TEXT_MUTED)
    right.legend(handles=[Patch(color=GLM_COLOR, label="GLM"), Patch(color=XGB_COLOR, label="XGBoost")],
                 loc="lower right", frameon=False, fontsize=10, labelcolor=TEXT)

    for ax in (left, right):
        ax.set_facecolor(SURFACE)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=9, colors=TEXT_MUTED, length=0)
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(AXIS)
    left.set_yticks(y)
    left.set_yticklabels(table.index, fontsize=11, color=TEXT)

    fig.text(0.13, 0.93, "Which variables matter?", fontsize=17, color=TEXT, fontweight="bold", ha="left")
    fig.text(0.13, 0.875, "A variable the GLM cannot use well shows a short blue bar next to a long green "
             "one. Computed on the test set.", fontsize=10.5, color=TEXT_MUTED, ha="left")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path
