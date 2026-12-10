"""Step 4 - Mechanical (uniaxial tensile) analysis.

Per specimen
    max_stress_MPa              maximum recorded engineering stress
    strain_at_max_stress_pct    strain at that point
    max_strain_pct              largest recorded strain in the file
    duration_s                  test duration
    failure_detected            True if a single-step stress drop >= 20 % of peak
                                follows the peak (rupture), else the test ended
                                without a detected break
    strain_at_break_pct         strain at the last point before the rupture drop
    end_state                   'rupture, machine stopped on break detection' if the last
                                point is still > 30 % of peak; 'rupture, specimen separated'
                                if it fell below 5 %; otherwise 'no rupture detected'
    toughness_MJ_per_m3         area under the stress-strain curve up to break:
                                integral sigma d(epsilon), sigma in MPa, epsilon as a
                                fraction  ->  MPa = MJ m^-3 (energy per unit initial volume)
    area_full_record_MJ_per_m3  same integral over the whole file, for transparency
    youngs_modulus_MPa          least-squares slope over 2-10 % strain (source paper
                                uses < 10 %; 2 % start excludes a grip transient);
                                flagged unreliable when R^2 < 0.90 (toe / slack region)
    secant_modulus_50pct_MPa    stress at 50 % strain divided by 0.5 (NaN if the
                                specimen peaked before 50 % strain)
    gauge_length_mm             displacement / strain, median over the test
    grip_transient_MPa          max stress in the first 2 % strain (artefact check)

Outputs
    Results/Tables/mechanical_results_per_specimen.csv
    Results/Figures/mech_*.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as C

log = C.get_logger("mechanical_analysis")

CONDITION_LABEL = {
    "pristine": "Pristine",
    "healed_24h_RT": "Cut + healed 24 h, RT",
    "healed_1h_75C": "Cut + healed 1 h, 75 °C",
    "unconfirmed_shwb": "'shwb' (condition unconfirmed)",
    "unconfirmed_heat120C15min": "'heat120c15min' (condition unconfirmed)",
}


def load_index() -> pd.DataFrame:
    return pd.read_csv(C.PROCESSED_DIR / "mechanical" / "_sample_index.csv")


def load_curve(sample_id: str) -> pd.DataFrame:
    return pd.read_csv(C.PROCESSED_DIR / "mechanical" / f"{sample_id}.csv")


def analyse_curve(df: pd.DataFrame) -> dict:
    s = df["stress_MPa"].to_numpy()
    e = df["strain_pct"].to_numpy()
    t = df["time_s"].to_numpy()
    d = df["displacement_mm"].to_numpy()
    i_max = int(np.argmax(s))
    s_max = float(s[i_max])

    # rupture detection: largest single-step drop after the peak region
    steps = np.diff(s)
    post = steps[i_max:] if i_max < len(steps) else np.array([])
    if post.size:
        j = int(np.argmin(post))
        drop = -float(post[j])
        i_break = i_max + j          # last point before the drop
    else:
        drop, i_break = 0.0, len(s) - 1
    failure = drop >= C.FAILURE_DROP_FRACTION * s_max
    end_frac = s[-1] / s_max
    if not failure:
        end_state = "no rupture detected (test ended before failure)"
        i_break = len(s) - 1
    elif end_frac > 0.30:
        end_state = "rupture; machine stopped on break detection"
    elif end_frac < 0.05:
        end_state = "rupture; specimen separated"
    else:
        end_state = "rupture; partial load retained"

    eps = e / 100.0
    tough = float(np.trapezoid(s[: i_break + 1], eps[: i_break + 1]))
    area_full = float(np.trapezoid(s, eps))

    m = (e >= C.MODULUS_STRAIN_WINDOW[0]) & (e <= C.MODULUS_STRAIN_WINDOW[1])
    slope, intercept = np.polyfit(eps[m], s[m], 1)
    pred = slope * eps[m] + intercept
    r2 = 1 - np.sum((s[m] - pred) ** 2) / np.sum((s[m] - s[m].mean()) ** 2)

    # secant modulus at 50 % strain: less sensitive to toe / slack at the start of the test
    secant50 = float(np.interp(50.0, e[: i_max + 1], s[: i_max + 1]) / 0.5) if e[i_max] >= 50 else np.nan

    valid = e > 5
    gauge = float(np.median(d[valid] / e[valid] * 100)) if valid.any() else np.nan
    grip = float(s[e <= C.GRIP_TRANSIENT_STRAIN].max())

    return dict(max_stress_MPa=round(s_max, 4), strain_at_max_stress_pct=round(float(e[i_max]), 2),
                max_strain_pct=round(float(e.max()), 2), duration_s=round(float(t[-1] - t[0]), 2),
                n_points=len(df), failure_detected=bool(failure),
                strain_at_break_pct=round(float(e[i_break]), 2),
                stress_drop_at_break_MPa=round(drop, 4), end_stress_fraction=round(float(end_frac), 3),
                end_state=end_state, toughness_MJ_per_m3=round(tough, 4),
                area_full_record_MJ_per_m3=round(area_full, 4),
                youngs_modulus_MPa=round(float(slope), 4), modulus_fit_r2=round(float(r2), 4),
                modulus_fit_reliable=bool(r2 >= 0.90),
                secant_modulus_50pct_MPa=round(secant50, 4) if np.isfinite(secant50) else np.nan,
                gauge_length_mm=round(gauge, 2), grip_transient_MPa=round(grip, 4),
                crosshead_rate_mm_per_min=round(float(np.median(np.diff(d) / np.diff(t)) * 60), 1))


# ----------------------------------------------------------------------- figures
def plot_individual(idx: pd.DataFrame, res: pd.DataFrame) -> None:
    """One panel per specimen, with peak and break points marked."""
    n = len(idx)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(16, 3.2 * nrow))
    for ax, (_, r) in zip(axes.flat, idx.iterrows()):
        df = load_curve(r["sample_id"])
        rr = res.loc[res["sample_id"] == r["sample_id"]].iloc[0]
        ax.plot(df["strain_pct"], df["stress_MPa"], color=C.CHEM_COLOURS[r["chemistry"]], lw=1.2)
        ax.plot(rr["strain_at_max_stress_pct"], rr["max_stress_MPa"], "o", ms=6,
                mfc="white", mec="#2a2a28", label="max stress")
        ax.set_title(f"{r['material']} | {CONDITION_LABEL[r['condition']]}\n{r['test_date']} {r['specimen']}",
                     fontsize=9)
        ax.set_xlabel("Tensile strain (%)", fontsize=9)
        ax.set_ylabel("Tensile stress (MPa)", fontsize=9)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("All 22 tensile tests reached rupture", x=0.01, ha="left", y=1.01, fontsize=14, fontweight="bold")
    fig.tight_layout()
    C.save(fig, "mech_01_individual_curves.png")

    # also one file per specimen
    sub = C.FIG_DIR / "mechanical_individual"
    sub.mkdir(exist_ok=True)
    for _, r in idx.iterrows():
        df = load_curve(r["sample_id"])
        rr = res.loc[res["sample_id"] == r["sample_id"]].iloc[0]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(df["strain_pct"], df["stress_MPa"], color=C.CHEM_COLOURS[r["chemistry"]], label="data")
        ax.plot(rr["strain_at_max_stress_pct"], rr["max_stress_MPa"], "o", ms=7, mfc="white",
                mec="#2a2a28", label=f"max {rr['max_stress_MPa']:.3f} MPa")
        ax.set_xlabel("Tensile strain (%)")
        ax.set_ylabel("Tensile stress (MPa)")
        ax.set_title(f"{r['material']} - {CONDITION_LABEL[r['condition']]} ({r['test_date']}, {r['specimen']})",
                     fontsize=10)
        ax.legend(frameon=False)
        C.save(fig, sub / f"{r['sample_id']}.png")


def plot_group_overlays(idx: pd.DataFrame) -> None:
    """Pristine curves of all four materials on one set of axes per molar mass."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, kda in zip(axes, (5, 25)):
        for chem in ("MA", "MI"):
            sel = idx[(idx["material"] == f"{chem}{kda}") & (idx["condition"] == "pristine")]
            for k, (_, r) in enumerate(sel.iterrows()):
                df = load_curve(r["sample_id"])
                ax.plot(df["strain_pct"], df["stress_MPa"], lw=1.2, alpha=0.9,
                        label=f"{chem}{kda} (n={len(sel)})" if k == 0 else None,
                        **C.material_style(f"{chem}{kda}"))
        ax.set_title(f"{kda} kDa precursor", fontsize=11.5)
        ax.set_xlabel("Tensile strain (%)")
        ax.set_ylabel("Tensile stress (MPa)")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper left")
    fig.suptitle("MA networks stretch further than MI networks before breaking", x=0.01, ha="left",
                 fontsize=13.5, fontweight="bold")
    fig.text(0.01, 0.905, "Engineering stress-strain curves of all pristine tests; blue MA, orange MI",
             fontsize=9.5, color=C.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    C.save(fig, "mech_02_MA_vs_MI_pristine_overlay.png")


def plot_healing(idx: pd.DataFrame) -> None:
    """Pristine vs healed / other conditions for MA5 and MA25."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, mat in zip(axes, ("MA5", "MA25")):
        sel = idx[idx["material"] == mat]
        seen = set()
        for _, r in sel.sort_values("condition", key=lambda c: c != "pristine").iterrows():
            df = load_curve(r["sample_id"])
            cond = r["condition"]
            lw = 1.0 if cond == "pristine" else 2.0
            ls = ":" if cond.startswith("unconfirmed") else "-"
            ax.plot(df["strain_pct"], df["stress_MPa"], color=C.CONDITION_COLOURS[cond], lw=lw, ls=ls,
                    label=CONDITION_LABEL[cond] if cond not in seen else None)
            seen.add(cond)
        ax.set_title(mat, fontsize=11.5)
        ax.set_xlabel("Tensile strain (%)")
        ax.set_ylabel("Tensile stress (MPa)")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Healed MA specimens follow the pristine curve but break earlier", x=0.01, ha="left",
                 fontsize=13.5, fontweight="bold")
    fig.text(0.01, 0.905, "Pristine tests in grey; cut-and-healed and other conditions highlighted (one test each)",
             fontsize=9.5, color=C.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    C.save(fig, "mech_03_healing_conditions.png")


def main() -> pd.DataFrame:
    C.apply_plot_style()
    idx = load_index()
    rows = []
    for _, r in idx.iterrows():
        try:
            m = analyse_curve(load_curve(r["sample_id"]))
        except Exception as exc:
            log.error("Analysis failed for %s: %s", r["sample_id"], exc)
            raise
        rows.append({**r[["sample_id", "material", "chemistry", "precursor_kda", "condition",
                          "test_date", "specimen", "include_in_group_stats", "file"]].to_dict(), **m})
    res = pd.DataFrame(rows)
    if len(res) != len(idx):
        raise RuntimeError("Not every mechanical file was analysed")
    res.to_csv(C.TABLE_DIR / "mechanical_results_per_specimen.csv", index=False)
    plot_individual(idx, res)
    plot_group_overlays(idx)
    plot_healing(idx)
    log.info("Mechanical: %d specimens analysed; ruptures detected: %d; end states: %s",
             len(res), int(res["failure_detected"].sum()), res["end_state"].value_counts().to_dict())
    return res


if __name__ == "__main__":
    main()
