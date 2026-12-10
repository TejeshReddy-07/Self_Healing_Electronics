"""Step 7 - Comparative and statistical visualisation.

Reads the tables written by mechanical_analysis.py and statistical_analysis.py
(so every figure is traceable to a CSV) and draws:
    stat_01  tensile parameters per material (2 x 2: every test + mean +/- SD)
    stat_02  recovery of each cut / treated test relative to pristine (horizontal bars)
    stat_03  Spearman correlation matrix (lower triangle)
    stat_04  modified z-scores (outlier screening)
    stat_05  MA5 test-date (batch) effect
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import config as C

log = C.get_logger("visualisation")

PARAMS = [("max_stress_MPa", "Max. tensile stress (MPa)", "Strength"),
          ("strain_at_break_pct", "Strain at break (%)", "Extensibility"),
          ("toughness_MJ_per_m3", "Toughness (MJ m$^{-3}$)", "Toughness"),
          ("secant_modulus_50pct_MPa", "Secant modulus at 50 % (MPa)", "Stiffness")]
COND_MARKER = {"healed_24h_RT": ("D", "Cut + healed 24 h, RT"),
               "healed_1h_75C": ("s", "Cut + healed 1 h, 75 °C"),
               "unconfirmed_shwb": ("X", "Condition unconfirmed"),
               "unconfirmed_heat120C15min": ("X", "Condition unconfirmed")}
COND_SHORT = {"healed_24h_RT": "healed 24 h RT", "healed_1h_75C": "healed 1 h 75 °C",
              "unconfirmed_shwb": "'shwb' (unconfirmed)", "unconfirmed_heat120C15min": "'heat120c15min' (unconfirmed)"}


def fig_parameters(res: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
    rng = np.random.default_rng(7)
    for ax, (col, label, short) in zip(axes.flat, PARAMS):
        for k, mat in enumerate(C.MATERIAL_ORDER):
            st = C.material_style(mat)
            pr = res[(res["material"] == mat) & (res["condition"] == "pristine")][col].dropna()
            x = k + rng.uniform(-0.09, 0.09, len(pr))
            ax.scatter(x, pr, s=34, color=st["color"], facecolors="white" if "25" in mat else st["color"],
                       linewidths=1.4, zorder=3)
            if len(pr) > 1:
                ax.errorbar(k + 0.26, pr.mean(), yerr=pr.std(ddof=1), fmt="o", ms=5, color=C.INK,
                            elinewidth=1.4, capsize=4, zorder=4)
            other = res[(res["material"] == mat) & (res["condition"] != "pristine")]
            for _, r in other.iterrows():
                mk, _ = COND_MARKER[r["condition"]]
                ax.scatter(k - 0.28, r[col], s=40, marker=mk, color=C.INK,
                           facecolors="none" if mk != "X" else C.INK, linewidths=1.2, zorder=3)
        ax.set_xticks(range(4), C.MATERIAL_ORDER)
        ax.set_xlim(-0.6, 3.6)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(label)
        ax.set_title(short, fontsize=11.5)
        ax.grid(axis="x", visible=False)
    handles = [Line2D([], [], ls="", marker="o", color=C.CHEM_COLOURS["MA"], label="Pristine MA (filled 5 kDa, open 25 kDa)"),
               Line2D([], [], ls="", marker="o", color=C.CHEM_COLOURS["MI"], label="Pristine MI"),
               Line2D([], [], ls="-", marker="o", color=C.INK, label="Mean ± SD of pristine tests"),
               Line2D([], [], ls="", marker="D", mfc="none", color=C.INK, label="Cut + healed 24 h, RT"),
               Line2D([], [], ls="", marker="s", mfc="none", color=C.INK, label="Cut + healed 1 h, 75 °C"),
               Line2D([], [], ls="", marker="X", color=C.INK, label="Condition unconfirmed")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("MA25 is the most extensible and toughest network", x=0.01, ha="left", fontsize=13.5, fontweight="bold")
    fig.text(0.01, 0.94, "Tensile parameters of every test; pristine tests to the right of each tick, "
             "cut or treated tests to the left", fontsize=9.5, color=C.MUTED)
    fig.tight_layout(rect=(0, 0.1, 1, 0.93))
    C.save(fig, "stat_01_mechanical_parameters_by_material.png")


def fig_healing(heal: pd.DataFrame) -> None:
    h = heal.dropna(subset=["ratio_max_stress_MPa_pct"]).copy()
    h["label"] = h["material"] + "  " + h["condition"].map(COND_SHORT)
    metrics = [("ratio_max_stress_MPa_pct", "Max. stress", C.CHEM_COLOURS["MA"]),
               ("ratio_strain_at_break_pct_pct", "Strain at break", "#16263a"),
               ("ratio_toughness_MJ_per_m3_pct", "Toughness", "#a9b4c2")]
    refs = ["same-date pristine", "all pristine of same material"]
    order = h[h["reference"] == refs[1]]["label"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    for ax, ref in zip(axes, refs):
        d = h[h["reference"] == ref].set_index("label").reindex(order)
        y = np.arange(len(order))[::-1]
        w = 0.26
        for j, (col, lab, colr) in enumerate(metrics):
            vals = d[col].to_numpy()
            ax.barh(y + (1 - j) * w, np.nan_to_num(vals), w * 0.9, color=colr, label=lab)
            for yy, v in zip(y + (1 - j) * w, vals):
                if np.isfinite(v):
                    ax.text(v + 2, yy, f"{v:.0f}", va="center", fontsize=8, color=C.INK)
        for yy, v in zip(y, d[metrics[0][0]].to_numpy()):
            if not np.isfinite(v):
                ax.text(3, yy, "no pristine test on this date", va="center", fontsize=8.5, color=C.MUTED, style="italic")
        ax.axvline(100, color=C.INK, lw=1, ls="--")
        ax.text(100, len(order) - 0.45, " pristine = 100 %", fontsize=8.5, color=C.INK, va="bottom")
        ax.set_yticks(y, order)
        ax.set_xlim(0, 135)
        ax.set_xlabel("Value relative to pristine mean (%)")
        ax.set_title(f"Reference: {ref}", fontsize=11)
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower right")
    fig.suptitle("Cut MA specimens regain most of their strength after healing", x=0.01, ha="left",
                 fontsize=13.5, fontweight="bold")
    fig.text(0.01, 0.92, "One test per condition, so no error bars. Unconfirmed conditions are ratios, "
             "not healing efficiencies.", fontsize=9.5, color=C.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    C.save(fig, "stat_02_healing_ratios.png")


def fig_spearman(res: pd.DataFrame) -> None:
    cols = [c for c, _, _ in PARAMS]
    names = [s for _, _, s in PARAMS]
    pr = res[res["condition"] == "pristine"][cols]
    rho = pr.corr(method="spearman").to_numpy()
    n = len(cols)
    cmap = LinearSegmentedColormap.from_list("div", [C.CHEM_COLOURS["MI"], "#f4f3ef", C.CHEM_COLOURS["MA"]])
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    masked = np.where(np.tril(np.ones((n, n)), k=-1).astype(bool), rho, np.nan)
    im = ax.imshow(masked[1:, :-1], cmap=cmap, vmin=-1, vmax=1)
    for i in range(1, n):
        for j in range(n - 1):
            if j < i:
                v = rho[i, j]
                ax.text(j, i - 1, f"{v:+.2f}", ha="center", va="center", fontsize=12, fontweight="bold",
                        color="white" if abs(v) > 0.6 else C.INK)
    ax.set_xticks(range(n - 1), names[:-1])
    ax.set_yticks(range(n - 1), names[1:])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Spearman ρ")
    cb.outline.set_visible(False)
    ax.set_title("Extensibility and toughness move together")
    C.subtitle(ax, f"Pristine tests, n = {len(pr)}, materials pooled (mostly a 5 vs 25 kDa effect)")
    C.save(fig, "stat_03_spearman_correlation.png")


def fig_outliers(out: pd.DataFrame) -> None:
    d = out[out["metric"] == "Max. tensile stress (MPa)"]
    mats = [m for m in C.MATERIAL_ORDER if m in d["material"].unique()]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.axhspan(-C.ROBUST_Z_THRESHOLD, C.ROBUST_Z_THRESHOLD, color="#f1f0eb", zorder=0)
    for k, mat in enumerate(mats):
        g = d[d["material"] == mat]
        st = C.material_style(mat)
        x = np.full(len(g), k) + np.linspace(-0.12, 0.12, len(g))
        ax.scatter(x, g["modified_z"], s=40, color=st["color"], facecolors="white" if "25" in mat else st["color"],
                   linewidths=1.4, zorder=3)
        for xi, (_, r) in zip(x, g.iterrows()):
            if r["outlier"]:
                ax.annotate(f"tested {r['test_date']}", (xi, r["modified_z"]), xytext=(10, 0),
                            textcoords="offset points", fontsize=8.5, va="center", color=C.INK)
    for yv in (C.ROBUST_Z_THRESHOLD, -C.ROBUST_Z_THRESHOLD):
        ax.axhline(yv, color="#c0392b", ls="--", lw=1)
    ax.text(len(mats) - 0.5, C.ROBUST_Z_THRESHOLD, f"|z| = {C.ROBUST_Z_THRESHOLD}", color="#c0392b",
            fontsize=8.5, va="bottom", ha="right")
    ax.set_xticks(range(len(mats)), mats)
    ax.set_xlim(-0.5, len(mats) - 0.5)
    ax.set_ylabel("Modified z-score (–)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Two low-strength MA5 tests stand out")
    C.subtitle(ax, "Outlier screening of max. tensile stress within each material (groups with n ≥ 3); flagged, not removed")
    C.save(fig, "stat_04_outlier_screening_max_stress.png")


def fig_date_effect(res: pd.DataFrame) -> None:
    d = res[(res["material"] == "MA5") & (res["condition"] == "pristine")].sort_values("test_date")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, (col, lab, short) in zip(axes, PARAMS[:2]):
        dates = sorted(d["test_date"].unique())
        x = d["test_date"].map({t: i for i, t in enumerate(dates)})
        ax.scatter(x, d[col], s=46, color=C.CHEM_COLOURS["MA"], zorder=3)
        ax.set_xticks(range(len(dates)), dates)
        ax.set_xlim(-0.5, len(dates) - 0.5)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Test date (from file name)")
        ax.set_ylabel(lab)
        ax.set_title(short, fontsize=11.5)
        ax.grid(axis="x", visible=False)
    fig.suptitle("MA5 results depend on the test date", x=0.01, ha="left", fontsize=13.5, fontweight="bold")
    fig.text(0.01, 0.905, "Pristine MA5 tests; the 13 Dec 2023 and 13 Jan 2024 specimens are weaker, "
             "pointing to batch variation", fontsize=9.5, color=C.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    C.save(fig, "stat_05_MA5_test_date_effect.png")


def main() -> None:
    C.apply_plot_style()
    res = pd.read_csv(C.TABLE_DIR / "mechanical_results_per_specimen.csv")
    heal = pd.read_csv(C.TABLE_DIR / "healing_efficiency.csv")
    out = pd.read_csv(C.TABLE_DIR / "stats_outliers.csv")
    fig_parameters(res)
    fig_healing(heal)
    fig_spearman(res)
    fig_outliers(out)
    fig_date_effect(res)
    log.info("Comparative figures written to %s", C.FIG_DIR)


if __name__ == "__main__":
    main()
