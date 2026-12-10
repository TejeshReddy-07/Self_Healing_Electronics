"""Step 5 - Electrical evidence: dielectric spectroscopy (BDS), electrical
breakdown (EBD) and an explicit audit of electrical self-healing evidence.

BDS   Values of eps', eps'', tan(delta), sigma' extracted at 20 C and chosen
      frequencies; permittivity and loss vs frequency and temperature plots.
EBD   Two-parameter Weibull fits to the raw breakdown values:
        - maximum likelihood (scipy, location fixed at 0)
        - median-rank regression with Benard ranks, (i-0.3)/(n+0.4), which is
          what the source workbook uses; reproduced here as a cross-check
      plus bootstrap 95 % CIs (2000 resamples, fixed seed).
Audit Scans every analysable file's column names and file/sheet names for
      markers of electrical self-healing data (resistance, before/after
      damage, recovery over time, repeated cycles).

Outputs
    Results/Tables/bds_values_20C.csv, ebd_weibull.csv, electrical_evidence_audit.csv
    Results/Figures/elec_*.png
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

import config as C
import io_utils as io

log = C.get_logger("electrical_analysis")
RNG_SEED = 20241124


# --------------------------------------------------------------------------- BDS
def load_bds() -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted((C.PROCESSED_DIR / "bds").glob("*_temperature_sweep.csv"))]
    if not frames:
        raise FileNotFoundError("No processed BDS files - run clean_data.py first")
    return pd.concat(frames, ignore_index=True)


def bds_table(bds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mat in C.MATERIAL_ORDER:
        d = bds[(bds["material"] == mat) & (bds["temperature_C"] == 20)]
        for f in (0.1, 1.0, 1e3, 1e6):
            r = d.loc[np.isclose(d["frequency_Hz"], f)]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append(dict(material=mat, temperature_C=20, frequency_Hz=f,
                             eps_real=round(r["eps_real"], 3), eps_imag=float(f"{r['eps_imag']:.3e}"),
                             tan_delta=float(f"{r['tan_delta']:.3e}"),
                             sigma_real_S_per_cm=float(f"{r['sigma_real_S_per_cm']:.3e}")))
    t = pd.DataFrame(rows)
    t.to_csv(C.TABLE_DIR / "bds_values_20C.csv", index=False)
    return t


def plot_bds(bds: pd.DataFrame) -> None:
    specs = [
        ("eps_real", "Relative permittivity ε′ (–)", "linear", "elec_01_permittivity_vs_frequency_20C.png",
         "MA5 stores more charge only at low frequency", "Relative permittivity at 20 °C"),
        ("tan_delta", "Loss tangent tan δ (–)", "log", "elec_02_tan_delta_vs_frequency_20C.png",
         "MA5 has the highest loss above 1 Hz", "Loss tangent at 20 °C"),
        ("sigma_real_S_per_cm", "AC conductivity σ′ (S cm$^{-1}$)", "log",
         "elec_03_ac_conductivity_vs_frequency_20C.png", "AC conductivity rises with frequency for all networks",
         "Real part of AC conductivity at 20 °C"),
    ]
    for col, ylab, yscale, fname, title, sub in specs:
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ends = []
        for mat in C.MATERIAL_ORDER:
            d = bds[(bds["material"] == mat) & (bds["temperature_C"] == 20)].sort_values("frequency_Hz").dropna(subset=[col])
            st = C.material_style(mat)
            ax.plot(d["frequency_Hz"], d[col], marker="o", ms=4.5, mfc="white" if "25" in mat else st["color"], **st)
            ends.append((d["frequency_Hz"].iloc[-1], d[col].iloc[-1], mat, st["color"]))
        ax.set_xscale("log")
        ax.set_yscale(yscale)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        C.subtitle(ax, sub + " · BDS temperature sweep, 8 frequencies")
        C.label_lines(ax, ends)
        C.save(fig, fname)

    for freq, fname in ((1.0, "elec_04_permittivity_vs_temperature_1Hz.png"),
                        (1e3, "elec_05_permittivity_vs_temperature_1kHz.png")):
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ends = []
        for mat in C.MATERIAL_ORDER:
            d = bds[(bds["material"] == mat) & np.isclose(bds["frequency_Hz"], freq)].sort_values("temperature_C")
            d = d.dropna(subset=["eps_real"])
            st = C.material_style(mat)
            ax.plot(d["temperature_C"], d["eps_real"], marker="o", ms=3.8, mfc="white" if "25" in mat else st["color"], **st)
            ends.append((d["temperature_C"].iloc[-1], d["eps_real"].iloc[-1], mat, st["color"]))
        ax.set_xlabel("Temperature (°C)")
        ax.set_ylabel("Relative permittivity ε′ (–)")
        ax.set_title(f"Permittivity versus temperature at {freq:g} Hz" if freq < 1000 else "Permittivity versus temperature at 1 kHz")
        C.subtitle(ax, "Low-temperature step lies near the PDMS glass transition (about −125 °C)")
        C.label_lines(ax, ends)
        C.save(fig, fname)


# --------------------------------------------------------------------------- EBD
def weibull_mrr(x: np.ndarray) -> tuple[float, float, float, float]:
    """Median-rank regression with Benard ranks.

    Returns (shape, scale, R^2, scale_workbook_convention):
      shape, scale  - consistent Y-on-X fit: Y = shape*X - shape*ln(scale)
      scale_wb      - the source workbook's convention, EXP(INTERCEPT(X, Y)),
                      i.e. the scale taken from the X-on-Y regression while the
                      shape comes from Y-on-X (mixed convention, reproduced
                      only to verify the workbook numbers).
    """
    xs = np.sort(x)
    n = len(xs)
    F = (np.arange(1, n + 1) - 0.3) / (n + 0.4)
    X, Y = np.log(xs), np.log(-np.log(1 - F))
    slope, intercept, r, _, _ = stats.linregress(X, Y)
    scale_wb = float(np.exp(stats.linregress(Y, X).intercept))
    return slope, float(np.exp(-intercept / slope)), r ** 2, scale_wb


def weibull_mle(x: np.ndarray) -> tuple[float, float]:
    shape, _, scale = stats.weibull_min.fit(x, floc=0)
    return float(shape), float(scale)


def ebd_analysis() -> pd.DataFrame:
    ebd = pd.read_csv(C.PROCESSED_DIR / "ebd" / "ebd_long.csv")
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for mat in C.MATERIAL_ORDER:
        x = ebd.loc[ebd["material"] == mat, "breakdown_kV_per_mm"].to_numpy()
        b_mle, h_mle = weibull_mle(x)
        b_mrr, h_mrr, r2, h_wbconv = weibull_mrr(x)
        boot = np.array([weibull_mle(rng.choice(x, len(x), replace=True)) for _ in range(2000)])
        wb = io.read_ebd_sheet(C.EBD_FILE, mat)["sheet_weibull"]
        rows.append(dict(material=mat, n=len(x), mean_kV_per_mm=round(x.mean(), 2),
                         sd_kV_per_mm=round(x.std(ddof=1), 2), median_kV_per_mm=round(np.median(x), 2),
                         min_kV_per_mm=x.min(), max_kV_per_mm=x.max(),
                         weibull_scale_MLE=round(h_mle, 2), weibull_shape_MLE=round(b_mle, 2),
                         scale_95CI=f"{np.percentile(boot[:, 1], 2.5):.1f}-{np.percentile(boot[:, 1], 97.5):.1f}",
                         shape_95CI=f"{np.percentile(boot[:, 0], 2.5):.1f}-{np.percentile(boot[:, 0], 97.5):.1f}",
                         weibull_scale_MRR=round(h_mrr, 2), weibull_shape_MRR=round(b_mrr, 3),
                         MRR_R2=round(r2, 4), workbook_scale=round(wb["h"], 2), workbook_shape=round(wb["b"], 3),
                         workbook_R2=round(wb["R2"], 4),
                         workbook_convention_scale_recomputed=round(h_wbconv, 2),
                         MRR_matches_workbook=bool(np.isclose(h_wbconv, wb["h"], rtol=1e-6)
                                                   and np.isclose(b_mrr, wb["b"], rtol=1e-3))))
    t = pd.DataFrame(rows)
    t.to_csv(C.TABLE_DIR / "ebd_weibull.csv", index=False)
    plot_ebd(ebd, t)
    return t


def plot_ebd(ebd: pd.DataFrame, t: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for mat in C.MATERIAL_ORDER:
        x = np.sort(ebd.loc[ebd["material"] == mat, "breakdown_kV_per_mm"].to_numpy())
        n = len(x)
        F = (np.arange(1, n + 1) - 0.3) / (n + 0.4)
        st = C.material_style(mat)
        ax.plot(x, np.log(-np.log(1 - F)), "o", ms=6, color=st["color"],
                mfc="white" if "25" in mat else st["color"], label=f"{mat} data")
        r = t.loc[t["material"] == mat].iloc[0]
        xx = np.linspace(x.min() * 0.9, x.max() * 1.1, 50)
        ax.plot(xx, r["weibull_shape_MLE"] * np.log(xx / r["weibull_scale_MLE"]), lw=1.4,
                label=f"{mat} MLE fit (η={r['weibull_scale_MLE']:.0f}, β={r['weibull_shape_MLE']:.1f})", **st)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ax.xaxis.set_major_locator(FixedLocator([40, 50, 60, 80, 100, 120]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Breakdown strength E$_{BD}$ (kV mm$^{-1}$)")
    ax.set_ylabel("ln(−ln(1 − F))")
    ax.set_title("MI25 withstands the highest electric field")
    C.subtitle(ax, "Weibull plot of breakdown strength, n = 10 per material, maximum-likelihood fits")
    ax.legend(fontsize=8, loc="upper left")
    C.save(fig, "elec_06_ebd_weibull_plot.png")

    fig, ax = plt.subplots(figsize=(7, 4.8))
    data = [ebd.loc[ebd["material"] == m, "breakdown_kV_per_mm"].to_numpy() for m in C.MATERIAL_ORDER]
    ax.boxplot(data, tick_labels=C.MATERIAL_ORDER, widths=0.5, showfliers=False,
               medianprops={"color": "#2a2a28"})
    rng = np.random.default_rng(1)
    for k, (m, x) in enumerate(zip(C.MATERIAL_ORDER, data), start=1):
        ax.plot(k + rng.uniform(-0.12, 0.12, len(x)), x, "o", ms=6, alpha=0.85,
                color=C.material_style(m)["color"], mfc="white" if "25" in m else None)
    ax.set_ylabel("Breakdown strength (kV mm$^{-1}$)")
    ax.set_xlabel("Material")
    ax.set_title("Breakdown strength by material")
    C.subtitle(ax, "Every measurement shown; box = median and interquartile range")
    C.save(fig, "elec_07_ebd_distribution.png")


# ------------------------------------------------------------------------ audit
CRITERIA = [
    ("Electrical resistance measurements", r"resist|ohm|Ω"),
    ("Electrical conductivity measurements", r"sig|conduct|S/cm"),
    ("Resistance / conductivity before and after damage", r"heal|cut|damag|before|after|sh24|csh|shwb"),
    ("Recovery of an electrical property over time", r"time"),
    ("Repeated damage-and-repair cycles", r"cycle"),
    ("Dielectric or impedance measurements", r"eps|permitt|imped|z'"),
    ("Electrical breakdown measurements", r"breakdown|ebd|kv"),
]


def evidence_audit() -> pd.DataFrame:
    inv = pd.read_csv(C.TABLE_DIR / "data_inventory.csv")
    elec = inv[inv["folder"].isin(["bds", "ebd"])]
    bds_cols = " ".join(load_bds().columns)
    elec_text = " ".join(elec["relative_path"]) + " " + " ".join(elec["columns"].fillna("")) + " " + bds_cols
    all_text = " ".join(inv["relative_path"]) + " " + " ".join(inv["columns"].fillna(""))
    rows = []
    for crit, pat in CRITERIA:
        in_elec = re.findall(pat, elec_text, flags=re.I)
        in_any = re.findall(pat, all_text, flags=re.I)
        rows.append(dict(criterion=crit, keyword_hits_in_electrical_files=len(in_elec),
                         keyword_hits_anywhere=len(in_any)))
    audit = pd.DataFrame(rows)
    verdict = {
        "Electrical resistance measurements": ("No", "No resistance column or file anywhere in the dataset."),
        "Electrical conductivity measurements": ("Partial", "BDS gives AC conductivity sigma' (0.1 Hz-1 MHz) of intact films only."),
        "Resistance / conductivity before and after damage": ("No", "Healing codes (sh24hrt, 1h75csh, shwb) occur only in tensile files; no electrical file refers to a damaged or healed specimen."),
        "Recovery of an electrical property over time": ("No", "BDS/EBD files have no time axis; 'time' hits come only from tensile files."),
        "Repeated damage-and-repair cycles": ("No", "No cycle data of any kind."),
        "Dielectric or impedance measurements": ("Yes", "Novocontrol BDS temperature sweeps (eps', eps'', tan delta) for MA5, MA25, MI5, MI25."),
        "Electrical breakdown measurements": ("Yes", "10 breakdown values per material (kV/mm) on intact films; no repeated breakdown on the same spot."),
    }
    audit["present"] = audit["criterion"].map(lambda c: verdict[c][0])
    audit["evidence_and_comment"] = audit["criterion"].map(lambda c: verdict[c][1])
    measured = C.DATASET_DIR / "Electrical_Healing" / "electrical_healing_measurements.csv"
    audit.loc[len(audit)] = {
        "criterion": "Measured electrical-healing file added (Dataset/Electrical_Healing)",
        "keyword_hits_in_electrical_files": 0, "keyword_hits_anywhere": 0,
        "present": "Yes" if measured.exists() else "No",
        "evidence_and_comment": ("Measured file present - see report section 10.4" if measured.exists()
                                 else "Not yet; protocol and analysis module are ready (PROTOCOL.md)")}
    audit.to_csv(C.TABLE_DIR / "electrical_evidence_audit.csv", index=False)
    return audit


def main() -> dict:
    C.apply_plot_style()
    bds = load_bds()
    tab = bds_table(bds)
    plot_bds(bds)
    ebd = ebd_analysis()
    audit = evidence_audit()
    log.info("BDS eps' at 20 C, 1 Hz: %s",
             tab[tab["frequency_Hz"] == 1.0].set_index("material")["eps_real"].to_dict())
    log.info("EBD Weibull (MLE scale): %s; MRR reproduces workbook: %s",
             dict(zip(ebd["material"], ebd["weibull_scale_MLE"])), bool(ebd["MRR_matches_workbook"].all()))
    log.info("Electrical self-healing audit: %s", dict(zip(audit["criterion"], audit["present"])))
    return {"bds": tab, "ebd": ebd, "audit": audit}


if __name__ == "__main__":
    main()
