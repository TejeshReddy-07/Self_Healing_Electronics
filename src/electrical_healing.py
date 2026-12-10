"""Step 5b - Electrical self-healing analysis (runs ONLY on measured data).

The original dataset contains no electrical measurements on damaged or healed
specimens. This module is the ready-made analysis for when such measurements
exist. It looks for

    Dataset/Electrical_Healing/electrical_healing_measurements.csv

(format: Dataset/Electrical_Healing/README.md and the TEMPLATE file). If the
file is absent it records that no measured data exist and does nothing else:
it never invents values.

What it computes
    Breakdown healing efficiency, per site and cycle
        eta_E = E_BD(healed, cycle k) / E_BD(pristine)   (same specimen and site)
    Weibull fits (MLE) of pristine vs healed breakdown strength per material
    Wilcoxon signed-rank test, pristine vs healed (paired by site)
    MA vs MI comparison of eta_E: exact Mann-Whitney + Hedges' g
    Insulation-resistance recovery in log space
        r = (log R_healed - log R_damaged) / (log R_pristine - log R_damaged)
        0 = no recovery, 1 = full recovery
    Efficiency over repeated damage-and-repair cycles

Outputs (prefix 'ehl_')
    <tables>/ehl_breakdown_pairs.csv, ehl_breakdown_summary.csv, ehl_weibull.csv,
    ehl_tests.csv, ehl_resistance_recovery.csv, ehl_resistance_summary.csv
    <figures>/ehl_*.png
    Results/Tables/electrical_healing_status.csv  (always written by main())
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

import config as C
from electrical_analysis import weibull_mle
from statistical_analysis import hedges_g, holm

log = C.get_logger("electrical_healing")

DATA_DIR = C.DATASET_DIR / "Electrical_Healing"
MEASURED_FILE = DATA_DIR / "electrical_healing_measurements.csv"

REQUIRED = ["specimen_id", "material", "test_type", "state", "cycle", "healing_time_h",
            "healing_temp_C", "site_id", "value", "unit"]
ALLOWED = {
    "material": set(C.MATERIAL_ORDER),
    "test_type": {"breakdown", "resistance"},
    "state": {"pristine", "damaged", "healed"},
}
UNITS = {"breakdown": "kV/mm", "resistance": "ohm"}


class HealingDataError(ValueError):
    """Raised when a measurement file breaks the documented format."""


# ------------------------------------------------------------------ validation
def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check the file against README.md rules; return a cleaned copy or raise."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise HealingDataError(f"Missing columns: {missing}")
    df = df.copy()
    for col in ("material", "test_type", "state", "unit", "specimen_id", "site_id"):
        df[col] = df[col].astype(str).str.strip()
    for col, allowed in ALLOWED.items():
        bad = sorted(set(df[col]) - allowed)
        if bad:
            raise HealingDataError(f"Column '{col}' has values outside {sorted(allowed)}: {bad}")
    for col in ("cycle", "healing_time_h", "healing_temp_C", "value"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df["value"].isna().any():
        raise HealingDataError(f"{int(df['value'].isna().sum())} rows have a non-numeric 'value'")
    if (df["value"] <= 0).any():
        raise HealingDataError("All values must be positive")
    for tt, unit in UNITS.items():
        wrong = df[(df["test_type"] == tt) & (df["unit"] != unit)]
        if len(wrong):
            raise HealingDataError(f"{tt} values must be in {unit}; found {sorted(set(wrong['unit']))}")
    healed = df["state"] == "healed"
    if df.loc[healed, ["healing_time_h", "healing_temp_C"]].isna().any().any():
        raise HealingDataError("Every 'healed' row needs healing_time_h and healing_temp_C")
    bd = df[df["test_type"] == "breakdown"]
    if (bd["state"] == "damaged").any():
        raise HealingDataError("Breakdown rows use states 'pristine' and 'healed' only (a breakdown IS the damage)")
    key = ["specimen_id", "site_id", "test_type", "state", "cycle", "healing_time_h"]
    dup = df.duplicated(subset=key, keep=False)
    if dup.any():
        raise HealingDataError(f"{int(dup.sum())} duplicated measurement rows (same specimen/site/state/cycle/time)")
    df["cycle"] = df["cycle"].fillna(0).astype(int)
    df["condition"] = np.where(healed, df["healing_time_h"].map(lambda v: f"{v:g} h") + " / "
                               + df["healing_temp_C"].map(lambda v: f"{v:g} °C"), "")
    return df


# ------------------------------------------------------------------ analyses
def breakdown_pairs(df: pd.DataFrame) -> pd.DataFrame:
    bd = df[df["test_type"] == "breakdown"]
    pri = bd[bd["state"] == "pristine"].set_index(["specimen_id", "site_id"])["value"]
    heal = bd[bd["state"] == "healed"].copy()
    heal["E_pristine_kV_per_mm"] = [pri.get((s, t), np.nan) for s, t in zip(heal["specimen_id"], heal["site_id"])]
    heal = heal.dropna(subset=["E_pristine_kV_per_mm"]).rename(columns={"value": "E_healed_kV_per_mm"})
    heal["efficiency_pct"] = 100 * heal["E_healed_kV_per_mm"] / heal["E_pristine_kV_per_mm"]
    return heal[["specimen_id", "site_id", "material", "cycle", "condition", "E_pristine_kV_per_mm",
                 "E_healed_kV_per_mm", "efficiency_pct"]]


def bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 7) -> tuple[float, float]:
    if len(x) < 3:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x), replace=True).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarise_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mat, cond, cyc), g in pairs.groupby(["material", "condition", "cycle"]):
        x = g["efficiency_pct"].to_numpy()
        lo, hi = bootstrap_ci(x)
        rows.append(dict(material=mat, condition=cond, cycle=cyc, n_sites=len(x), mean_eff_pct=x.mean(),
                         sd_pct=x.std(ddof=1) if len(x) > 1 else np.nan, median_pct=np.median(x),
                         ci95_low=lo, ci95_high=hi))
    return pd.DataFrame(rows).round(2)


def weibull_table(df: pd.DataFrame) -> pd.DataFrame:
    bd = df[df["test_type"] == "breakdown"]
    rows = []
    for (mat, state), g in bd.groupby(["material", "state"]):
        x = g["value"].to_numpy()
        if len(x) >= 3:
            k, lam = weibull_mle(x)
            rows.append(dict(material=mat, state=state, n=len(x), mean_kV_per_mm=x.mean(),
                             weibull_scale=lam, weibull_shape=k))
    return pd.DataFrame(rows).round(3)


def tests(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mat, cond), g in pairs[pairs["cycle"] == 1].groupby(["material", "condition"]):
        if len(g) >= 6:
            w = stats.wilcoxon(g["E_pristine_kV_per_mm"], g["E_healed_kV_per_mm"])
            rows.append(dict(test="Wilcoxon signed-rank, pristine vs healed (cycle 1)", group=f"{mat} {cond}",
                             n=len(g), statistic=w.statistic, p_value=w.pvalue, hedges_g=np.nan))
    first = pairs[pairs["cycle"] == 1]
    for cond in sorted(first["condition"].unique()):
        for kda in ("5", "25"):
            a = first[(first["material"] == f"MA{kda}") & (first["condition"] == cond)]["efficiency_pct"].to_numpy()
            b = first[(first["material"] == f"MI{kda}") & (first["condition"] == cond)]["efficiency_pct"].to_numpy()
            if len(a) >= 2 and len(b) >= 2:
                mw = stats.mannwhitneyu(a, b, alternative="two-sided",
                                        method="exact" if len(a) + len(b) <= 40 else "asymptotic")
                rows.append(dict(test="Mann-Whitney U, efficiency MA vs MI (cycle 1)", group=f"MA{kda} vs MI{kda} {cond}",
                                 n=len(a) + len(b), statistic=mw.statistic, p_value=mw.pvalue, hedges_g=hedges_g(a, b)))
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = holm(t["p_value"].tolist())
    return t.round(5)


def resistance_recovery(df: pd.DataFrame) -> pd.DataFrame:
    rs = df[df["test_type"] == "resistance"]
    out = []
    for (spec, site), g in rs.groupby(["specimen_id", "site_id"]):
        p, d = g[g["state"] == "pristine"]["value"], g[g["state"] == "damaged"]["value"]
        if p.empty or d.empty:
            continue
        lp, ld = np.log10(p.iloc[0]), np.log10(d.iloc[0])
        for _, r in g[g["state"] == "healed"].iterrows():
            out.append(dict(specimen_id=spec, site_id=site, material=r["material"], cycle=r["cycle"],
                            healing_temp_C=r["healing_temp_C"], healing_time_h=r["healing_time_h"],
                            R_pristine_ohm=p.iloc[0], R_damaged_ohm=d.iloc[0], R_healed_ohm=r["value"],
                            recovery_fraction=(np.log10(r["value"]) - ld) / (lp - ld) if lp != ld else np.nan))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ figures
def _stamp(fig, watermark: str | None):
    if watermark:
        fig.text(0.5, 0.5, watermark, fontsize=26, color="#e34948", alpha=0.18, ha="center", va="center",
                 rotation=25, fontweight="bold")
        fig.text(0.01, 0.005, watermark, fontsize=9, color="#e34948")


def figures(df, pairs, wb, rec, fig_dir: Path, watermark: str | None):
    fig_dir.mkdir(parents=True, exist_ok=True)
    first = pairs[pairs["cycle"] == 1]
    if len(first):
        conds = sorted(first["condition"].unique())
        fig, ax = plt.subplots(figsize=(9, 5))
        rng = np.random.default_rng(3)
        labels = []
        for k, (mat, cond) in enumerate([(m, c) for c in conds for m in C.MATERIAL_ORDER]):
            x = first[(first["material"] == mat) & (first["condition"] == cond)]["efficiency_pct"]
            labels.append(f"{mat}\n{cond}")
            if len(x) == 0:
                continue
            st = C.material_style(mat)
            ax.plot(k + rng.uniform(-.12, .12, len(x)), x, "o", ms=6, color=st["color"],
                    mfc="white" if "25" in mat else st["color"])
            ax.plot([k - .25, k + .25], [x.mean()] * 2, color="#2a2a28", lw=2)
        ax.axhline(100, color="#8a8a84", ls="--", lw=1)
        ax.set_xticks(range(len(labels)), labels, fontsize=8)
        ax.set_ylabel("Breakdown healing efficiency (%)")
        ax.set_title("Electrical breakdown strength after healing, % of the same site's first breakdown")
        _stamp(fig, watermark)
        C.save(fig, fig_dir / "ehl_01_breakdown_efficiency.png")

    bd = df[df["test_type"] == "breakdown"]
    if len(bd):
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for mat in C.MATERIAL_ORDER:
            for state, mk in (("pristine", "o"), ("healed", "s")):
                x = np.sort(bd[(bd["material"] == mat) & (bd["state"] == state) & (bd["cycle"] <= 1)]["value"].to_numpy())
                if len(x) < 3:
                    continue
                F = (np.arange(1, len(x) + 1) - .3) / (len(x) + .4)
                st = C.material_style(mat)
                ax.plot(x, np.log(-np.log(1 - F)), mk, ms=5, color=st["color"],
                        mfc="white" if state == "healed" else st["color"], label=f"{mat} {state}")
        ax.set_xscale("log")
        ax.set_xlabel("Breakdown strength (kV mm$^{-1}$)")
        ax.set_ylabel("ln(−ln(1 − F))")
        ax.set_title("Weibull plot: first breakdown (filled) vs after healing (open)")
        ax.legend(frameon=False, fontsize=8, ncol=2)
        _stamp(fig, watermark)
        C.save(fig, fig_dir / "ehl_02_weibull_pristine_vs_healed.png")

    if len(pairs) and pairs["cycle"].max() > 1:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        conds = sorted(pairs["condition"].unique())
        for (mat, cond), g in pairs.groupby(["material", "condition"]):
            m = g.groupby("cycle")["efficiency_pct"].mean()
            col = C.material_style(mat)["color"]
            ax.plot(m.index, m.values, marker="o", color=col, mfc="white" if "25" in mat else col,
                    ls=["-", ":", "--", "-."][conds.index(cond) % 4], label=f"{mat}, {cond}")
        ax.set_xlabel("Damage-and-repair cycle")
        ax.set_ylabel("Mean breakdown healing efficiency (%)")
        ax.set_title("Healing efficiency over repeated breakdown cycles")
        ax.legend(frameon=False, fontsize=8)
        _stamp(fig, watermark)
        C.save(fig, fig_dir / "ehl_03_efficiency_vs_cycle.png")

    if len(rec):
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        for (mat, temp), g in rec.groupby(["material", "healing_temp_C"]):
            m = g.groupby("healing_time_h")["recovery_fraction"].mean()
            col = C.material_style(mat)["color"]
            ax.plot(m.index, m.values, marker="o", color=col, mfc="white" if "25" in mat else col,
                    ls="-" if temp <= 30 else ":", label=f"{mat}, {temp:g} °C")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_ylim(-0.05, 1.1)
        ax.axhline(1, color="#8a8a84", ls="--", lw=1)
        ax.set_xlabel("Healing time (h)")
        ax.set_ylabel("Insulation recovery (0 = damaged, 1 = pristine)")
        ax.set_title("Insulation recovery during healing (solid 25 °C, dotted 75 °C)")
        ax.legend(frameon=False, fontsize=8)
        _stamp(fig, watermark)
        C.save(fig, fig_dir / "ehl_04_resistance_recovery.png")


# ------------------------------------------------------------------ entry points
def analyse(df: pd.DataFrame, table_dir: Path, fig_dir: Path, watermark: str | None = None) -> dict:
    """Run every analysis on a validated measurement table and write outputs."""
    C.apply_plot_style()
    df = validate(df)
    table_dir.mkdir(parents=True, exist_ok=True)
    pairs = breakdown_pairs(df)
    summ = summarise_pairs(pairs)
    wb = weibull_table(df)
    tst = tests(pairs)
    rec = resistance_recovery(df)
    rsum = (rec.groupby(["material", "healing_temp_C", "healing_time_h"])["recovery_fraction"]
            .agg(["count", "mean", "std"]).round(3).reset_index()) if len(rec) else pd.DataFrame()
    for name, t in (("breakdown_pairs", pairs), ("breakdown_summary", summ), ("weibull", wb),
                    ("tests", tst), ("resistance_recovery", rec), ("resistance_summary", rsum)):
        t.to_csv(table_dir / f"ehl_{name}.csv", index=False)
    figures(df, pairs, wb, rec, fig_dir, watermark)
    return {"pairs": pairs, "summary": summ, "weibull": wb, "tests": tst, "recovery": rec, "rec_summary": rsum}


def main() -> dict | None:
    """Pipeline step: analyse measured data if (and only if) the file exists."""
    status = C.TABLE_DIR / "electrical_healing_status.csv"
    if not MEASURED_FILE.exists():
        pd.DataFrame([{"status": "not run", "reason": f"no measured data file at {MEASURED_FILE.relative_to(C.PROJECT_ROOT).as_posix()}",
                       "note": "No electrical measurements on damaged or healed specimens exist in the dataset. "
                               "Nothing was simulated or estimated in Results/."}]).to_csv(status, index=False)
        log.info("No measured electrical-healing data found - step skipped (see Dataset/Electrical_Healing/README.md)")
        return None
    df = pd.read_csv(MEASURED_FILE)
    res = analyse(df, C.TABLE_DIR, C.FIG_DIR)
    pd.DataFrame([{"status": "analysed", "reason": f"{len(df)} measured rows",
                   "note": "Results computed from measured data in Dataset/Electrical_Healing"}]).to_csv(status, index=False)
    log.info("Electrical healing: %d paired breakdown sites, %d resistance recovery points",
             len(res["pairs"]), len(res["recovery"]))
    return res


if __name__ == "__main__":
    main()
