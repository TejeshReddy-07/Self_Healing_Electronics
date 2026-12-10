"""Step 3 - FTIR analysis.

Method
    1. Absorbance A = -log10(T/100) (computed in clean_data).
    2. Offset-correct: subtract median A in a featureless band (1850-2000 cm-1).
    3. Normalise to the Si-CH3 symmetric deformation peak (1240-1280 cm-1),
       an internal standard present in every PDMS-based sample, so spectra
       recorded with different ATR contact can be compared.
    4. Difference spectra (B - A) on the common wavenumber grid.
    5. Quantitative comparison: Pearson r, RMS difference, largest |dA|,
       integrated |dA| per functional-group region.
    6. Peak picking (scipy.signal.find_peaks) and assignment against a
       literature table with an explicit evidence level for each band.

Outputs
    Results/Tables/ftir_peaks.csv, ftir_pair_metrics.csv,
    ftir_region_differences.csv, ftir_carbonyl_summary.csv
    Results/Figures/ftir_*.png
    Dataset/Processed/ftir/normalised_spectra.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import pearsonr

import config as C

log = C.get_logger("ftir_analysis")

# --------------------------------------------------------------- assignment table
# evidence levels:
#   "Established (literature)"   - standard PDMS / functional-group band, cited
#   "Source paper"               - assignment stated by Ramah et al. (2024) for these samples
#   "Tentative (this work)"      - plausible group-frequency match, not confirmed
ASSIGNMENTS = [
    # (low, high, assignment, evidence, reference key)
    (2955, 2970, "C-H asymmetric stretch of Si-CH3", "Established (literature)", "Launer 1987"),
    (2895, 2915, "C-H symmetric stretch of Si-CH3", "Established (literature)", "Launer 1987"),
    (2535, 2575, "S-H stretch (unreacted thiol, excess PETMP)", "Source paper", "Ramah et al. 2024; Socrates 2001"),
    (1795, 1805, "Imide C=O stretch (unsaturated cyclic imide, MI prepolymer)", "Source paper", "Ramah et al. 2024"),
    (1728, 1745, "C=O stretch after thiol-Michael addition (network)", "Source paper", "Ramah et al. 2024"),
    (1705, 1720, "C=O stretch (maleimide / maleamic acid amide)", "Source paper", "Ramah et al. 2024"),
    (1685, 1697, "Imide C=O stretch (MI prepolymer)", "Source paper", "Ramah et al. 2024"),
    (1620, 1640, "C=O stretch, conjugated carboxylic acid (MA prepolymer)", "Source paper", "Ramah et al. 2024"),
    (1560, 1585, "N-H bend (amide, open maleamic acid structure)", "Source paper", "Ramah et al. 2024"),
    (1405, 1415, "CH3 asymmetric deformation of Si-CH3", "Established (literature)", "Launer 1987"),
    (1255, 1265, "Si-CH3 symmetric deformation", "Established (literature)", "Launer 1987"),
    (1050, 1100, "Si-O-Si asymmetric stretch", "Established (literature)", "Launer 1987"),
    (1000, 1030, "Si-O-Si asymmetric stretch", "Established (literature)", "Launer 1987"),
    (780, 810, "Si-C stretch / CH3 rocking in Si(CH3)2", "Established (literature)", "Launer 1987"),
    (680, 710, "Si-C stretch region", "Tentative (this work)", "Launer 1987"),
]

PAIRS = [  # (A, B, label) - difference is B - A
    ("MA5_network_0d", "MA5_network_30d", "MA5 network: 30 d - 0 d"),
    ("MI5_network_0d", "MI5_network_30d", "MI5 network: 30 d - 0 d"),
    ("MI5_network_0d", "MA5_network_0d", "Networks (0 d): MA5 - MI5"),
    ("MI5_prepolymer", "MA5_prepolymer", "Prepolymers: MA5 - MI5"),
    ("MA5_prepolymer", "MA5_network_0d", "MA5: network - prepolymer"),
    ("MI5_prepolymer", "MI5_network_0d", "MI5: network - prepolymer"),
    ("APDMS", "MA5_prepolymer", "MA5 prepolymer - APDMS"),
    ("APDMS", "MI5_prepolymer", "MI5 prepolymer - APDMS"),
]

LABELS = {"APDMS": "Aminopropyl-PDMS (precursor)", "MA5_prepolymer": "MA5 prepolymer",
          "MI5_prepolymer": "MI5 prepolymer", "MA5_network_0d": "MA5 network, 0 d",
          "MA5_network_30d": "MA5 network, 30 d", "MI5_network_0d": "MI5 network, 0 d",
          "MI5_network_30d": "MI5 network, 30 d"}


def style(sample: str) -> dict:
    chem = "APDMS" if sample == "APDMS" else sample[:2]
    ls = ":" if "prepolymer" in sample else ("--" if "30d" in sample else "-")
    return {"color": C.CHEM_COLOURS[chem], "linestyle": ls}


def assign(wn: float) -> tuple[str, str, str]:
    for lo, hi, text, level, ref in ASSIGNMENTS:
        if lo <= wn <= hi:
            return text, level, ref
    return "Unassigned", "Not assigned", ""


def load_normalised() -> pd.DataFrame:
    """Return wide table: wavenumber + one normalised-absorbance column per sample."""
    fmap = pd.read_csv(C.FTIR_MAP)
    fmap = fmap[fmap["duplicate_of"].isna()]
    grid, cols = None, {}
    for sid in fmap["sample_id"]:
        df = pd.read_csv(C.PROCESSED_DIR / "ftir" / f"{sid}.csv")
        wn, a = df["wavenumber_cm-1"].to_numpy(), df["absorbance"].to_numpy()
        if grid is None:
            grid = wn
        elif not np.allclose(grid, wn):
            a = np.interp(grid, wn, a)  # defensive; all files currently share one grid
        base = np.median(a[(grid >= C.FTIR_BASELINE_BAND[0]) & (grid <= C.FTIR_BASELINE_BAND[1])])
        a = a - base
        band = (grid >= C.FTIR_NORMALISATION_BAND[0]) & (grid <= C.FTIR_NORMALISATION_BAND[1])
        cols[sid] = a / a[band].max()
    out = pd.DataFrame({"wavenumber_cm-1": grid, **cols})
    out.to_csv(C.PROCESSED_DIR / "ftir" / "normalised_spectra.csv", index=False)
    return out


def pick_peaks(spec: pd.DataFrame) -> pd.DataFrame:
    wn = spec["wavenumber_cm-1"].to_numpy()
    rng = (wn >= C.FTIR_ANALYSIS_RANGE[0]) & (wn <= C.FTIR_ANALYSIS_RANGE[1])
    rows = []
    for sid in [c for c in spec.columns if c != "wavenumber_cm-1"]:
        y = spec[sid].to_numpy()[rng]
        x = wn[rng]
        idx, props = find_peaks(y, prominence=C.FTIR_PEAK_PROMINENCE, distance=10)
        for i, p in zip(idx, props["prominences"]):
            text, level, ref = assign(x[i])
            rows.append(dict(sample=sid, wavenumber_cm1=round(float(x[i]), 1),
                             norm_absorbance=round(float(y[i]), 4), prominence=round(float(p), 4),
                             assignment=text, evidence_level=level, reference=ref))
    peaks = pd.DataFrame(rows)
    peaks.to_csv(C.TABLE_DIR / "ftir_peaks.csv", index=False)
    return peaks


def carbonyl_summary(spec: pd.DataFrame) -> pd.DataFrame:
    """Position and normalised height of the strongest band in 1650-1820 cm-1."""
    wn = spec["wavenumber_cm-1"].to_numpy()
    m = (wn >= 1650) & (wn <= 1820)
    rows = []
    for sid in [c for c in spec.columns if c != "wavenumber_cm-1"]:
        y = spec[sid].to_numpy()[m]
        i = int(np.argmax(y))
        rows.append(dict(sample=sid, carbonyl_max_cm1=round(float(wn[m][i]), 1),
                         carbonyl_height_rel_SiCH3=round(float(y[i]), 4),
                         carbonyl_area_rel=round(float(np.trapezoid(y.clip(min=0), wn[m])), 3)))
    df = pd.DataFrame(rows)
    df.to_csv(C.TABLE_DIR / "ftir_carbonyl_summary.csv", index=False)
    return df


def pair_metrics(spec: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    wn = spec["wavenumber_cm-1"].to_numpy()
    rng = (wn >= C.FTIR_ANALYSIS_RANGE[0]) & (wn <= C.FTIR_ANALYSIS_RANGE[1])
    rows, region_rows = [], []
    for a, b, label in PAIRS:
        d = spec[b].to_numpy() - spec[a].to_numpy()
        r, _ = pearsonr(spec[a].to_numpy()[rng], spec[b].to_numpy()[rng])
        i = int(np.argmax(np.abs(d[rng])))
        rows.append(dict(comparison=label, sample_A=a, sample_B=b, pearson_r=round(r, 5),
                         rms_difference=round(float(np.sqrt(np.mean(d[rng] ** 2))), 5),
                         max_abs_difference=round(float(abs(d[rng][i])), 4),
                         at_wavenumber_cm1=round(float(wn[rng][i]), 1)))
        for name, (lo, hi) in C.FTIR_REGIONS.items():
            m = (wn >= lo) & (wn <= hi)
            region_rows.append(dict(comparison=label, region=name,
                                    integrated_abs_difference=round(float(np.trapezoid(np.abs(d[m]), wn[m])), 4),
                                    net_difference=round(float(np.trapezoid(d[m], wn[m])), 4)))
    pm, rd = pd.DataFrame(rows), pd.DataFrame(region_rows)
    pm.to_csv(C.TABLE_DIR / "ftir_pair_metrics.csv", index=False)
    rd.to_csv(C.TABLE_DIR / "ftir_region_differences.csv", index=False)
    return pm, rd


# ----------------------------------------------------------------------- figures
def _ftir_axes(ax, xlim=(4000, 650)):
    ax.set_xlim(*xlim)
    ax.set_xlabel("Wavenumber (cm$^{-1}$)")


def plot_raw_transmittance() -> None:
    fmap = pd.read_csv(C.FTIR_MAP)
    fmap = fmap[fmap["duplicate_of"].isna()]
    fig, ax = plt.subplots(figsize=(9, 5))
    for sid in fmap["sample_id"]:
        df = pd.read_csv(C.PROCESSED_DIR / "ftir" / f"{sid}.csv")
        ax.plot(df["wavenumber_cm-1"], df["transmittance_pct"], lw=1.1,
                label=LABELS[sid], **style(sid))
    _ftir_axes(ax, (4000, 400))
    ax.set_ylabel("Transmittance (%)")
    ax.set_title("ATR-FTIR spectra as recorded")
    C.subtitle(ax, "Seven unique files; two byte-identical duplicates excluded")
    ax.legend(ncol=2, loc="lower left")
    C.save(fig, "ftir_01_raw_transmittance_all.png")


def plot_stack(spec, samples, fname, title, xlim=(4000, 650), offset=1.2, sub=""):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    wn = spec["wavenumber_cm-1"]
    for k, sid in enumerate(samples):
        ax.plot(wn, spec[sid] + k * offset, lw=1.2, label=LABELS[sid], **style(sid))
    _ftir_axes(ax, xlim)
    ax.set_ylabel("Normalised absorbance (Si-CH$_3$ = 1), offset for clarity")
    ax.set_title(title)
    if sub:
        C.subtitle(ax, sub)
    ax.legend(loc="upper left")
    C.save(fig, fname)


def plot_carbonyl_zoom(spec, samples, fname, title, sub=""):
    fig, ax = plt.subplots(figsize=(8, 5))
    wn = spec["wavenumber_cm-1"]
    m = (wn >= 1450) & (wn <= 1850)
    for sid in samples:
        ax.plot(wn[m], spec[sid][m], label=LABELS[sid], **style(sid))
    _ftir_axes(ax, (1850, 1450))
    ax.set_ylabel("Normalised absorbance (Si-CH$_3$ = 1)")
    ax.set_title(title)
    if sub:
        C.subtitle(ax, sub)
    ax.legend(loc="upper right")
    C.save(fig, fname)


def plot_differences(spec):
    wn = spec["wavenumber_cm-1"]
    m = wn >= 650
    fig, axes = plt.subplots(4, 2, figsize=(11.5, 9.0), sharex=True)
    for ax, (a, b, label) in zip(axes.T.flat, PAIRS):
        d = (spec[b] - spec[a])[m]
        lim = max(abs(d.min()), abs(d.max())) * 1.1
        ax.axhline(0, color="#8a8a84", lw=0.8)
        ax.fill_between(wn[m], d, 0, where=d > 0, color=C.CHEM_COLOURS["MA"], alpha=0.25, lw=0)
        ax.fill_between(wn[m], d, 0, where=d < 0, color=C.CHEM_COLOURS["MI"], alpha=0.25, lw=0)
        ax.plot(wn[m], d, color=C.INK, lw=0.9)
        ax.set_ylim(-lim, lim)
        ax.set_xlim(4000, 650)
        ax.set_title(label, fontsize=10.5)
        ax.set_ylabel("ΔA")
    for ax in axes[-1]:
        ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    fig.suptitle("Where the spectra differ: difference spectra (B − A)", x=0.01, y=0.995, ha="left",
                 fontsize=13.5, fontweight="bold")
    fig.text(0.01, 0.962, "Normalised absorbance; blue = higher in B, orange = higher in A. Left: ageing and "
             "MA vs MI. Right: effect of each reaction step.", fontsize=9.5, color=C.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    C.save(fig, "ftir_06_difference_spectra.png")


def main() -> dict:
    C.apply_plot_style()
    spec = load_normalised()
    peaks = pick_peaks(spec)
    co = carbonyl_summary(spec)
    pm, rd = pair_metrics(spec)

    plot_raw_transmittance()
    plot_stack(spec, ["APDMS", "MA5_prepolymer", "MI5_prepolymer"], "ftir_02_precursor_prepolymers.png",
               "Carbonyl bands appear when the precursor is converted",
               sub="Absorbance normalised to the Si–CH$_3$ band, offset for clarity")
    plot_stack(spec, ["MA5_network_0d", "MI5_network_0d"], "ftir_03_MA5_vs_MI5_networks.png",
               "MA5 and MI5 networks differ mainly in the carbonyl region",
               sub="0-day networks; normalised absorbance, offset for clarity")
    plot_carbonyl_zoom(spec, ["MA5_prepolymer", "MI5_prepolymer", "MA5_network_0d", "MI5_network_0d"],
                       "ftir_04_carbonyl_region_prepolymer_vs_network.png",
                       "The carbonyl band shifts upward on cross-linking",
                       sub="Carbonyl and amide region; prepolymers dotted, networks solid")
    plot_carbonyl_zoom(spec, ["MA5_network_0d", "MA5_network_30d", "MI5_network_0d", "MI5_network_30d"],
                       "ftir_05_carbonyl_region_ageing.png", "MA5 carbonyl band weakens after 30 days; MI5 is unchanged",
                       sub="0 days solid, 30 days dashed; one spectrum per time point")
    plot_differences(spec)
    log.info("FTIR: %d peaks picked; carbonyl maxima: %s", len(peaks),
             dict(zip(co["sample"], co["carbonyl_max_cm1"])))
    log.info("FTIR pair metrics:\n%s", pm.to_string(index=False))
    return {"peaks": peaks, "carbonyl": co, "pairs": pm, "regions": rd}


if __name__ == "__main__":
    main()
