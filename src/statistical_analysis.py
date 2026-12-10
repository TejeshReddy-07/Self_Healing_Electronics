"""Step 6 - Statistical analysis.

Design decisions (stated so they can be criticised):
* Unit of analysis = one tensile test. Group statistics use pristine tests
  only; healed and unconfirmed-condition tests are compared against them
  individually (n = 1 each, so no inferential test is possible for them).
* Two-group comparisons use Welch's t-test (unequal variances) AND the exact
  Mann-Whitney U test, with Hedges' g as effect size. p-values are
  Holm-corrected within each metric. With n = 2-6 per group the tests have
  very low power; the smallest p-value the exact Mann-Whitney test can reach
  is reported so the reader can see when 'significance' is impossible.
* Outliers: modified z-score (median/MAD, Iglewicz & Hoaglin, |z| > 3.5)
  within each material, plus a sensitivity analysis rather than deletion.
* Correlation: Spearman rank correlation across pristine tests (monotonic,
  robust to the small n and non-normality).
* EBD: Kruskal-Wallis across four materials, pairwise exact Mann-Whitney
  with Holm correction. The 10 values per material may come from one film
  (not stated in the source), so independence is an assumption.

Outputs (Results/Tables)
    stats_mechanical_descriptive.csv, stats_mechanical_comparisons.csv,
    stats_mechanical_sensitivity.csv, stats_outliers.csv,
    stats_spearman_correlation.csv, stats_test_date_effect.csv,
    healing_efficiency.csv, stats_ebd_tests.csv, comparison_with_source_paper.csv
"""
from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy import stats

import config as C

log = C.get_logger("statistical_analysis")

METRICS = {
    "max_stress_MPa": "Max. tensile stress (MPa)",
    "strain_at_break_pct": "Strain at break (%)",
    "toughness_MJ_per_m3": "Toughness, area to break (MJ m^-3)",
    "secant_modulus_50pct_MPa": "Secant modulus at 50 % (MPa)",
    "youngs_modulus_MPa": "Young's modulus 2-10 % (MPa)",
}
COMPARISONS = [("MA5", "MI5"), ("MA25", "MI25"), ("MA5", "MA25"), ("MI5", "MI25")]


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return np.nan
    j = 1 - 3 / (4 * (na + nb) - 9)
    return float((a.mean() - b.mean()) / sp * j)


def min_mw_p(na: int, nb: int) -> float:
    """Smallest two-sided exact Mann-Whitney p-value attainable with these n."""
    return min(1.0, 2.0 / comb(na + nb, na))


def metric_values(df: pd.DataFrame, metric: str) -> pd.Series:
    if metric == "youngs_modulus_MPa":
        df = df[df["modulus_fit_reliable"]]
    return df[metric].dropna()


def descriptive(pr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mat in C.MATERIAL_ORDER:
        g = pr[pr["material"] == mat]
        for m, label in METRICS.items():
            v = metric_values(g, m)
            rows.append(dict(material=mat, metric=label, n=len(v), mean=v.mean(),
                             sd=v.std(ddof=1) if len(v) > 1 else np.nan,
                             cv_pct=100 * v.std(ddof=1) / v.mean() if len(v) > 1 else np.nan,
                             median=v.median(), min=v.min(), max=v.max()))
    d = pd.DataFrame(rows).round(4)
    d.to_csv(C.TABLE_DIR / "stats_mechanical_descriptive.csv", index=False)
    return d


def compare(pr: pd.DataFrame, tag: str = "main") -> pd.DataFrame:
    rows = []
    for m, label in METRICS.items():
        block = []
        for a, b in COMPARISONS:
            va = metric_values(pr[pr["material"] == a], m).to_numpy()
            vb = metric_values(pr[pr["material"] == b], m).to_numpy()
            rec = dict(analysis=tag, metric=label, group_A=a, group_B=b, n_A=len(va), n_B=len(vb),
                       mean_A=va.mean() if len(va) else np.nan, mean_B=vb.mean() if len(vb) else np.nan)
            if len(va) >= 2 and len(vb) >= 2:
                rec["welch_t_p"] = stats.ttest_ind(va, vb, equal_var=False).pvalue
                rec["mann_whitney_p"] = stats.mannwhitneyu(va, vb, alternative="two-sided", method="exact").pvalue
                rec["min_attainable_mw_p"] = min_mw_p(len(va), len(vb))
                rec["hedges_g"] = hedges_g(va, vb)
            else:
                rec.update(welch_t_p=np.nan, mann_whitney_p=np.nan,
                           min_attainable_mw_p=np.nan, hedges_g=np.nan)
            block.append(rec)
        valid = [r for r in block if np.isfinite(r["welch_t_p"])]
        for key in ("welch_t_p", "mann_whitney_p"):
            adj = holm([r[key] for r in valid]) if valid else []
            for r, a in zip(valid, adj):
                r[key + "_holm"] = a
        for r in block:
            mw_possible = np.isfinite(r["min_attainable_mw_p"]) and r["min_attainable_mw_p"] <= C.ALPHA
            if not np.isfinite(r["welch_t_p"]):
                r["interpretation"] = "Insufficient data (n < 2 in a group)"
            elif not mw_possible:
                r["interpretation"] = "Underpowered: exact test cannot reach p < 0.05 with these n"
            elif r.get("welch_t_p_holm", 1) < C.ALPHA and r.get("mann_whitney_p_holm", 1) < C.ALPHA:
                r["interpretation"] = "Difference supported by both tests after Holm correction (exploratory)"
            elif np.isclose(r["mann_whitney_p"], r["min_attainable_mw_p"]):
                r["interpretation"] = ("Groups do not overlap (smallest possible exact p), but not significant "
                                       "after Holm correction; n too small for a firm conclusion")
            else:
                r["interpretation"] = "No difference supported after Holm correction"
        rows.extend(block)
    out = pd.DataFrame(rows).round(5)
    return out


def outliers(pr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mat in C.MATERIAL_ORDER:
        g = pr[pr["material"] == mat]
        for m, label in METRICS.items():
            v = metric_values(g, m)
            if len(v) < 3:
                continue
            med = v.median()
            mad = np.median(np.abs(v - med))
            for i, x in v.items():
                z = 0.6745 * (x - med) / mad if mad > 0 else 0.0
                rows.append(dict(material=mat, metric=label, sample_id=g.loc[i, "sample_id"],
                                 test_date=g.loc[i, "test_date"], value=x, modified_z=round(z, 2),
                                 outlier=abs(z) > C.ROBUST_Z_THRESHOLD))
    o = pd.DataFrame(rows)
    o.to_csv(C.TABLE_DIR / "stats_outliers.csv", index=False)
    return o


def date_effect(pr: pd.DataFrame) -> pd.DataFrame:
    t = (pr.groupby(["material", "test_date"])
         .agg(n=("sample_id", "count"), mean_max_stress_MPa=("max_stress_MPa", "mean"),
              mean_strain_at_break_pct=("strain_at_break_pct", "mean"),
              mean_toughness_MJ_per_m3=("toughness_MJ_per_m3", "mean"))
         .round(4).reset_index())
    t.to_csv(C.TABLE_DIR / "stats_test_date_effect.csv", index=False)
    return t


def spearman(pr: pd.DataFrame) -> pd.DataFrame:
    cols = ["max_stress_MPa", "strain_at_break_pct", "toughness_MJ_per_m3", "secant_modulus_50pct_MPa"]
    rows = []
    for a, b in combinations(cols, 2):
        d = pr[[a, b]].dropna()
        rho, p = stats.spearmanr(d[a], d[b])
        rows.append(dict(var_1=a, var_2=b, n=len(d), spearman_rho=round(rho, 3), p_value=round(p, 4)))
    s = pd.DataFrame(rows)
    s.to_csv(C.TABLE_DIR / "stats_spearman_correlation.csv", index=False)
    return s


def healing_efficiency(res: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pr = res[res["condition"] == "pristine"]
    others = res[res["condition"] != "pristine"]
    for _, r in others.iterrows():
        refs = {"all pristine of same material": pr[pr["material"] == r["material"]],
                "same-date pristine": pr[(pr["material"] == r["material"]) & (pr["test_date"] == r["test_date"])]}
        for ref_name, ref in refs.items():
            if ref.empty:
                rows.append(dict(sample_id=r["sample_id"], material=r["material"], condition=r["condition"],
                                 reference=ref_name, n_reference=0, note="no pristine test on this date"))
                continue
            rec = dict(sample_id=r["sample_id"], material=r["material"], condition=r["condition"],
                       reference=ref_name, n_reference=len(ref))
            for m in ("max_stress_MPa", "strain_at_break_pct", "toughness_MJ_per_m3"):
                rec[f"ratio_{m}_pct"] = round(100 * r[m] / ref[m].mean(), 1)
            rec["note"] = ("healing efficiency (n=1 healed test)" if r["condition"].startswith("healed")
                           else "ratio only - condition unconfirmed, not a healing efficiency")
            rows.append(rec)
    h = pd.DataFrame(rows)
    h.to_csv(C.TABLE_DIR / "healing_efficiency.csv", index=False)
    return h


def ebd_tests() -> pd.DataFrame:
    ebd = pd.read_csv(C.PROCESSED_DIR / "ebd" / "ebd_long.csv")
    groups = {m: ebd.loc[ebd["material"] == m, "breakdown_kV_per_mm"].to_numpy() for m in C.MATERIAL_ORDER}
    kw = stats.kruskal(*groups.values())
    rows = [dict(test="Kruskal-Wallis (4 materials)", group_A="all", group_B="", statistic=kw.statistic,
                 p_value=kw.pvalue, hedges_g=np.nan)]
    pair = []
    for a, b in COMPARISONS:
        mw = stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided", method="exact")
        pair.append(dict(test="Mann-Whitney U (exact)", group_A=a, group_B=b, statistic=mw.statistic,
                         p_value=mw.pvalue, hedges_g=hedges_g(groups[a], groups[b])))
    for r, adj in zip(pair, holm([r["p_value"] for r in pair])):
        r["p_holm"] = adj
    t = pd.DataFrame(rows + pair).round(5)
    t.to_csv(C.TABLE_DIR / "stats_ebd_tests.csv", index=False)
    return t


def paper_comparison(desc: pd.DataFrame, heal: pd.DataFrame) -> pd.DataFrame:
    """Compare recomputed values with numbers printed in Ramah et al. (2024)."""
    ebd = pd.read_csv(C.TABLE_DIR / "ebd_weibull.csv").set_index("material")
    published = {"MA5": "65 ± 16", "MA25": "64 ± 9", "MI5": "77 ± 27", "MI25": "93 ± 16"}
    rows = [dict(quantity=f"EBD {m} (kV/mm)", source_paper=published[m],
                 this_reanalysis=f"{ebd.loc[m, 'mean_kV_per_mm']:.1f} ± {ebd.loc[m, 'sd_kV_per_mm']:.1f}")
            for m in C.MATERIAL_ORDER]
    for mat in ("MA5", "MA25"):
        h = heal[(heal["material"] == mat) & (heal["condition"] == "healed_24h_RT")
                 & (heal["reference"] == "same-date pristine")]
        if not h.empty:
            h = h.iloc[0]
            rows.append(dict(quantity=f"Healing efficiency {mat}, 24 h RT (%)", source_paper="85",
                             this_reanalysis=(f"stress {h['ratio_max_stress_MPa_pct']}, strain "
                                              f"{h['ratio_strain_at_break_pct_pct']}, toughness "
                                              f"{h['ratio_toughness_MJ_per_m3_pct']} (vs same-date pristine)")))
    t = pd.DataFrame(rows)
    t.to_csv(C.TABLE_DIR / "comparison_with_source_paper.csv", index=False)
    return t


def main() -> dict:
    res = pd.read_csv(C.TABLE_DIR / "mechanical_results_per_specimen.csv")
    pr = res[(res["condition"] == "pristine") & res["include_in_group_stats"]]
    desc = descriptive(pr)
    comp = compare(pr, "main (all pristine tests)")
    comp.to_csv(C.TABLE_DIR / "stats_mechanical_comparisons.csv", index=False)

    # sensitivity analyses: drop MA25 second export; drop modified-z outliers
    out = outliers(pr)
    sens_a = compare(pr[pr["specimen"] != "s1 (2nd export)"], "sensitivity: MA25 s1 2nd export removed")
    flagged = set(out.loc[out["outlier"], "sample_id"])
    sens_b = compare(pr[~pr["sample_id"].isin(flagged)], f"sensitivity: {len(flagged)} outlier test(s) removed")
    pd.concat([comp, sens_a, sens_b]).to_csv(C.TABLE_DIR / "stats_mechanical_sensitivity.csv", index=False)

    de = date_effect(pr)
    sp = spearman(pr)
    heal = healing_efficiency(res)
    ebd = ebd_tests()
    pc = paper_comparison(desc, heal)
    log.info("Outliers flagged: %s", sorted(flagged) or "none")
    log.info("EBD tests:\n%s", ebd.to_string(index=False))
    log.info("Paper comparison:\n%s", pc.to_string(index=False))
    return {"descriptive": desc, "comparisons": comp, "outliers": out, "date": de,
            "spearman": sp, "healing": heal, "ebd": ebd, "paper": pc}


if __name__ == "__main__":
    main()
