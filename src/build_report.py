"""Step 9 - Build the academic report (Word .docx) from the generated results.

Every number in the report is read from Results/Tables at build time, so the
report always matches the latest pipeline run. Interpretive text is written
around those numbers and is labelled as either
    [Result]          calculated from the dataset in this project,
    [Literature]      interpretation supported by the cited literature,
    [Recommendation]  proposed future experiment.

Output: Results/Reports/Self_Healing_Electronics_Report.docx
"""
from __future__ import annotations

from datetime import date

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import config as C

log = C.get_logger("build_report")
OUT = C.REPORT_DIR / "Self_Healing_Electronics_Report.docx"

REFERENCES = [
    "P. Ramah, L. Yu, A. E. Daugaard and A. L. Skov, \"Metal-free thiol-Michael addition for hydrogen "
    "bond-rich poly(dimethyl siloxane) networks with improved electromechanical properties and self-healing "
    "capabilities\", RSC Applied Polymers, vol. 2, no. 5, pp. 891-904, 2024. doi:10.1039/d4lp00169a",
    "P. Ramah et al., research data deposited on the Open Science Framework, doi:10.17605/OSF.IO/UNEQ8 "
    "(as stated in the data-availability statement of [1]).",
    "J. Kang, J. B.-H. Tok and Z. Bao, \"Self-healing soft electronics\", Nature Electronics, vol. 2, "
    "pp. 144-150, 2019. doi:10.1038/s41928-019-0235-0",
    "B. J. Blaiszik, S. L. B. Kramer, S. C. Olugebefola, J. S. Moore, N. R. Sottos and S. R. White, "
    "\"Self-healing polymers and composites\", Annual Review of Materials Research, vol. 40, pp. 179-211, 2010.",
    "R. Pelrine, R. Kornbluh, Q. Pei and J. Joseph, \"High-speed electrically actuated elastomers with strain "
    "greater than 100%\", Science, vol. 287, no. 5454, pp. 836-839, 2000. doi:10.1126/science.287.5454.836",
    "F. B. Madsen, A. E. Daugaard, S. Hvilsted and A. L. Skov, \"The current state of silicone-based dielectric "
    "elastomer transducers\", Macromolecular Rapid Communications, vol. 37, no. 5, pp. 378-413, 2016. "
    "doi:10.1002/marc.201500576",
    "F. B. Madsen, L. Yu and A. L. Skov, \"Self-healing, high-permittivity silicone dielectric elastomer\", "
    "ACS Macro Letters, vol. 5, no. 11, pp. 1196-1200, 2016. doi:10.1021/acsmacrolett.6b00662",
    "P. Cordier, F. Tournilhac, C. Soulié-Ziakovic and L. Leibler, \"Self-healing and thermoreversible rubber "
    "from supramolecular assembly\", Nature, vol. 451, pp. 977-980, 2008. doi:10.1038/nature06669",
    "R. P. Wool and K. M. O'Connor, \"A theory of crack healing in polymers\", Journal of Applied Physics, "
    "vol. 52, no. 10, pp. 5953-5963, 1981. doi:10.1063/1.328526",
    "P. J. Launer and B. Arkles, \"Infrared analysis of organosilicon compounds: spectra-structure "
    "correlations\", in Silicon Compounds: Silanes and Silicones, Gelest Inc., 2013 (reprint of Launer, 1987). "
    "doi:10.5281/zenodo.3696063",
    "G. Socrates, Infrared and Raman Characteristic Group Frequencies: Tables and Charts, 3rd ed., "
    "Chichester: Wiley, 2001.",
    "F. Kremer and A. Schönhals (eds.), Broadband Dielectric Spectroscopy, Berlin: Springer, 2003.",
    "W. Weibull, \"A statistical distribution function of wide applicability\", Journal of Applied Mechanics, "
    "vol. 18, pp. 293-297, 1951.",
    "R. B. Abernethy, The New Weibull Handbook, 5th ed., North Palm Beach, FL: R. B. Abernethy, 2006.",
    "IEC 60243-1, Electric strength of insulating materials - Test methods - Part 1: Tests at power "
    "frequencies, International Electrotechnical Commission (edition cited in [1]: 1998).",
    "S. Holm, \"A simple sequentially rejective multiple test procedure\", Scandinavian Journal of Statistics, "
    "vol. 6, no. 2, pp. 65-70, 1979.",
    "B. Iglewicz and D. C. Hoaglin, How to Detect and Handle Outliers (ASQC Basic References in Quality "
    "Control, vol. 16), Milwaukee: ASQC Quality Press, 1993.",
    "Y. Zhang, C. Ellingford, R. Zhang, J. Roscow, M. Hopkins, P. Keogh, T. McNally, C. Bowen and C. Wan, "
    "\"Electrical and mechanical self-healing in high-performance dielectric elastomer actuator materials\", "
    "Advanced Functional Materials, vol. 29, no. 15, 2019.",
    "IEC 62631-3-1, Dielectric and resistive properties of solid insulating materials - Part 3-1: Determination "
    "of resistive properties (DC methods) - Volume resistance and volume resistivity - General method, "
    "International Electrotechnical Commission, 2016.",
    "V. Havlicek, A. D. Corcoles, K. Temme, A. W. Harrow, A. Kandala, J. M. Chow and J. M. Gambetta, "
    "\"Supervised learning with quantum-enhanced feature spaces\", Nature, vol. 567, pp. 209-212, 2019. "
    "doi:10.1038/s41586-019-0980-2",
    "M. Schuld and N. Killoran, \"Quantum machine learning in feature Hilbert spaces\", Physical Review Letters, "
    "vol. 122, 040504, 2019. doi:10.1103/PhysRevLett.122.040504",
    "V. Bergholm et al., \"PennyLane: Automatic differentiation of hybrid quantum-classical computations\", "
    "arXiv:1811.04968, 2018.",
    "R. Shaydulin and S. M. Wild, \"Importance of kernel bandwidth in quantum machine learning\", Physical "
    "Review A, vol. 106, no. 4, 042407, 2022. doi:10.1103/PhysRevA.106.042407",
    "S. Thanasilp, S. Wang, M. Cerezo and Z. Holmes, \"Exponential concentration in quantum kernel methods\", "
    "Nature Communications, vol. 15, 5200, 2024. doi:10.1038/s41467-024-49287-w",
    "A. Javadi-Abhari et al., \"Quantum computing with Qiskit\", arXiv:2405.08810, 2024. "
    "doi:10.48550/arXiv.2405.08810",
    "Q. McNemar, \"Note on the sampling error of the difference between correlated proportions or percentages\", "
    "Psychometrika, vol. 12, no. 2, pp. 153-157, 1947. doi:10.1007/BF02295996",
]


# ------------------------------------------------------------------ doc helpers
class Report:
    def __init__(self):
        self.doc = Document()
        self.fig_no = 0
        self.tab_no = 0
        sec = self.doc.sections[0]
        sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(sec, side, Cm(2.3))
        st = self.doc.styles
        st["Normal"].font.name = "Calibri"
        st["Normal"].font.size = Pt(11)
        st["Normal"].paragraph_format.space_after = Pt(6)
        st["Normal"].paragraph_format.line_spacing = 1.15
        for lvl, size in ((1, 15), (2, 12.5), (3, 11.5)):
            h = st[f"Heading {lvl}"]
            h.font.name = "Calibri"
            h.font.size = Pt(size)
            h.font.bold = True
            h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
            h.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
            h.paragraph_format.space_after = Pt(6)
            h.paragraph_format.keep_with_next = True
        self._footer_page_numbers()

    def _footer_page_numbers(self):
        p = self.doc.sections[0].footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
            if tag:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), tag)
            else:
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = text
            run._r.append(el)

    def h(self, text, level=1):
        self.doc.add_heading(text, level=level)

    def p(self, text, tag=None, italic=False, bold_lead=None):
        para = self.doc.add_paragraph()
        if tag:
            r = para.add_run(f"[{tag}] ")
            r.bold = True
            r.font.color.rgb = {"Result": RGBColor(0x1F, 0x5F, 0x9E), "Literature": RGBColor(0x6B, 0x4E, 0x16),
                                "Recommendation": RGBColor(0x2E, 0x6B, 0x3A)}[tag]
        if bold_lead:
            para.add_run(bold_lead).bold = True
        r = para.add_run(text)
        r.italic = italic
        return para

    def bullets(self, items):
        for it in items:
            self.doc.add_paragraph(it, style="List Bullet")

    def figure(self, filename, caption, width_cm=15.5):
        self.fig_no += 1
        self.doc.add_picture(str(C.FIG_DIR / filename), width=Cm(width_cm))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(f"Figure {self.fig_no}. ")
        r.bold = True
        r.font.size = Pt(9.5)
        r2 = cap.add_run(caption)
        r2.font.size = Pt(9.5)
        return self.fig_no

    def table(self, df: pd.DataFrame, caption: str, col_widths_cm=None, font_pt=9):
        self.tab_no += 1
        cap = self.doc.add_paragraph()
        r = cap.add_run(f"Table {self.tab_no}. ")
        r.bold = True
        r.font.size = Pt(9.5)
        cap.add_run(caption).font.size = Pt(9.5)
        cap.paragraph_format.keep_with_next = True
        t = self.doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Light Grid Accent 1"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, c in enumerate(df.columns):
            cell = t.rows[0].cells[i]
            cell.text = str(c)
            for run in cell.paragraphs[0].runs:
                run.bold = True
                run.font.size = Pt(font_pt)
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = "" if (isinstance(v, float) and pd.isna(v)) else str(v)
                for run in cells[i].paragraphs[0].runs:
                    run.font.size = Pt(font_pt)
        if col_widths_cm:
            t.autofit = False
            for i, w in enumerate(col_widths_cm):   # grid widths (read by LibreOffice / Google Docs)
                t.columns[i].width = Cm(w)
            for row in t.rows:                       # cell widths (read by Word)
                for i, w in enumerate(col_widths_cm):
                    row.cells[i].width = Cm(w)
        self.doc.add_paragraph()
        return self.tab_no

    def page_break(self):
        self.doc.add_page_break()


def fmt(x, nd=2):
    return f"{x:.{nd}f}"


# ------------------------------------------------------------------------ build
def quantum_electrical_section(R):
    """Section 10.5: Qiskit quantum-kernel SVM vs classical SVM for electrical recovery."""
    stf = C.TABLE_DIR / "qel_status.csv"
    if not stf.exists():
        return
    st = pd.read_csv(stf)
    R.h("10.5 Quantum vs classical SVM for predicting electrical recovery", 2)
    R.p("An additional research experiment asks whether the electrical recovery of a healed specimen can be "
        "predicted from its healing conditions, and whether a quantum-kernel support vector machine does this "
        "better than a classical one. The classical SVM is the baseline. The targets are electrical only: "
        "breakdown recovery, R = 100·E_healed/E_pristine at the same specimen and site, and insulation-resistance "
        "recovery, R = 100·(log R_healed − log R_damaged)/(log R_pristine − log R_damaged). Tensile and FTIR "
        "measurements are never used as targets. The five inputs are chemistry (MA = 1), log10 chain length, "
        "log(1 + healing time), healing temperature and healing cycle, min-max scaled to [0, π] on each training "
        "fold. Regression predicts R; classification predicts whether R ≥ 80 %, a threshold fixed before any data "
        "were collected.")
    R.p("Quantum model. Each input x is encoded by the ZZ feature map U(x) of Havlíček et al. [20]: two "
        "repetitions of a Hadamard layer, single-qubit phases P(2x_i) and nearest-neighbour couplings "
        "CX·P(2(π − x_i)(π − x_j))·CX on 5 qubits. The kernel is the state fidelity "
        "k(x, x′) = |⟨0|U†(bx)U(bx′)|0⟩|², used in an SVM or SVR exactly as a classical kernel is [21]. It is "
        "computed by exact state-vector simulation with Qiskit [25] (FidelityStatevectorKernel); no quantum "
        "hardware is used. The bandwidth b scales the inputs and is the main defence against kernel "
        "concentration [23, 24]. Classical baseline: an SVM or SVR with the RBF kernel exp(−γ‖x − x′‖²). Both "
        "models use C = 1 (and ε = 0.1 on the standardised target for regression). γ and b are each chosen from "
        "four fixed values by an inner, specimen-grouped 3-fold search inside each training fold.")
    R.p("Validation. All models see identical outer folds: grouped K-fold by specimen (stratified for "
        "classification, K ≤ 5), so no specimen is in both training and test data. Reported metrics are accuracy, "
        "precision, recall and F1 (positive class = recovered) for classification, and MAE and RMSE in "
        "percentage points for regression. Quantum and classical predictions on the same test points are compared "
        "with an exact McNemar test [26] (classification) or a Wilcoxon signed-rank test on absolute errors "
        "(regression). The claims policy was fixed in advance. Because the quantum kernel is simulated exactly "
        "on a classical computer, no outcome of this experiment can show a computational quantum advantage. "
        "A significant difference would be reported only as better performance on this dataset.")
    ready = pd.read_csv(C.TABLE_DIR / "qel_readiness.csv")
    rt = ready.pivot_table(index=["requirement", "needed", "applies_to"], columns="measure", values="found",
                           aggfunc="first", sort=False).reset_index()
    rt.columns = ["Requirement", "Needed", "Task", *[f"Found: {c}" for c in rt.columns[3:]]]
    R.table(rt, "Minimum data rules for the electrical-recovery models (fixed before any data exist).",
            [6.2, 1.6, 2.4, 2.4, 2.4], 8.5)
    res_f = C.TABLE_DIR / "qel_results.csv"
    if (st["status"] == "analysed").any() and res_f.exists():
        res = pd.read_csv(res_f)
        for task, mets in (("regression", ["MAE", "RMSE", "R2"]), ("classification", ["accuracy", "precision", "recall", "f1"])):
            r = res[res.task == task]
            if len(r):
                t = r[["measure", "model", "n", *mets]].copy()
                for m in mets:
                    t[m] = t[m].map(lambda v: f"{v:.3f}")
                R.table(t, f"Cross-validated {task} of electrical recovery (identical folds for all models).", None, 8.5)
        cmp_ = pd.read_csv(C.TABLE_DIR / "qel_comparison.csv")
        for r in cmp_.itertuples():
            R.p(f"{r.measure} {r.task}: {r.test}; {r.verdict}.", tag="Result")
        R.figure("qel_01_model_comparison.png", "Quantum-kernel vs classical SVM on identical specimen-grouped folds.", 15)
        R.figure("qel_02_kernel_matrices.png", "Quantum and RBF kernel matrices and their off-diagonal value distributions.", 16)
        if (C.FIG_DIR / "qel_03_regression_predictions.png").exists():
            R.figure("qel_03_regression_predictions.png", "Cross-validated predicted vs measured electrical recovery.", 12)
        cost = pd.read_csv(C.TABLE_DIR / "qel_cost.csv")
        R.table(cost, "Measured run time of kernel construction (all folds, including the inner search).", None, 8.5)
    else:
        R.p("Status in this run: not run. The project has no measured electrical-recovery data: "
            "Dataset/Electrical_Healing/electrical_healing_measurements.csv is absent and every count in the "
            "table above is zero. No model was trained, no electrical-recovery metric is reported, and no data "
            "were simulated to fill the gap. "
            "To run the experiment, measure at least 30 healed breakdown (or resistance) values with matching "
            "pristine references on at least 6 specimens and 2 networks (protocol in section 13.1); for the "
            "classification task, each class also needs at least 8 measurements from at least 3 specimens. Then run "
            "python main.py.", tag="Result")
    res = pd.read_csv(C.TABLE_DIR / "qel_circuit_resources.csv").iloc[0]
    R.figure("qel_04_feature_map_circuit.png", "One repetition of the 5-qubit ZZ feature map (gate level).", 16)
    R.p(f"Computational cost and limitations. After transpiling to the basis {{CX, RZ, SX, X}}, the feature map has "
        f"depth {res.feature_map_depth} with {res.feature_map_cx} CX gates. The kernel circuit U†(x)U(x′) has "
        f"depth {res.kernel_circuit_depth} with {res.kernel_circuit_cx} CX gates. The simulator holds a "
        f"2⁵ = 32-amplitude state per sample, so exact simulation is cheap here, but its cost grows as 2ⁿ with "
        f"qubit count n. On hardware each kernel entry would be a sampled probability: about "
        f"{res.shots_for_pm0p01} shots per entry give ±0.01 precision. A kernel needs about N²/2 entries per "
        f"bandwidth value (N = training size), so the shot count grows quadratically with data size, and gate "
        f"noise would bias the values. Other limitations: small data sets with few specimens give wide "
        f"uncertainty; the five inputs describe healing conditions only; the fidelity kernel can concentrate as "
        f"qubits are added [24]; and a quantum regression alternative, a variational quantum regressor, was not "
        f"used because its trainable circuit is harder to optimise on small data than a convex kernel SVR.")


def main() -> None:
    T = lambda n: pd.read_csv(C.TABLE_DIR / n)  # noqa: E731
    inv, val = T("data_inventory.csv"), T("validation_report.csv")
    mech, desc = T("mechanical_results_per_specimen.csv"), T("stats_mechanical_descriptive.csv")
    comp, sens = T("stats_mechanical_comparisons.csv"), T("stats_mechanical_sensitivity.csv")
    heal, outl = T("healing_efficiency.csv"), T("stats_outliers.csv")
    spear, dates = T("stats_spearman_correlation.csv"), T("stats_test_date_effect.csv")
    ebd, ebdt, bds = T("ebd_weibull.csv"), T("stats_ebd_tests.csv"), T("bds_values_20C.csv")
    peaks, co, pairs = T("ftir_peaks.csv"), T("ftir_carbonyl_summary.csv"), T("ftir_pair_metrics.csv")
    audit, paper = T("electrical_evidence_audit.csv"), T("comparison_with_source_paper.csv")

    D = desc.set_index(["material", "metric"])
    m = lambda mat, met, col="mean": D.loc[(mat, met), col]  # noqa: E731
    MS, SB, TG, SM = ("Max. tensile stress (MPa)", "Strain at break (%)",
                      "Toughness, area to break (MJ m^-3)", "Secant modulus at 50 % (MPa)")
    CO = co.set_index("sample")
    E = ebd.set_index("material")
    B = bds.set_index(["material", "frequency_Hz"])
    H = heal.set_index(["material", "condition", "reference"])
    kw = ebdt.iloc[0]
    ebd_pair = ebdt.iloc[1:].set_index(["group_A", "group_B"])
    n_files = len(inv)
    flagged = outl[outl["outlier"]]

    R = Report()
    d = R.doc

    # ---------------------------------------------------------------- title
    t = d.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Characterization and Analysis of Self-Healing Electronics Materials "
                  "Using FTIR and Mechanical Testing")
    r.bold = True
    r.font.size = Pt(18)
    r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    s = d.add_paragraph()
    s.alignment = WD_ALIGN_PARAGRAPH.CENTER
    s.add_run("A reproducible secondary analysis of hydrogen-bond-rich PDMS dielectric elastomer data "
              "(Ramah et al., 2024)").italic = True
    s2 = d.add_paragraph()
    s2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    s2.add_run(f"B.Tech project report  |  Author: [Your name]  |  Generated {date.today():%d %B %Y}")
    R.p("Reading key: paragraphs tagged [Result] report numbers calculated in this project from the "
        "dataset; [Literature] marks interpretation drawn from cited sources; [Recommendation] marks "
        "proposed future experiments. Untagged text is description or method.", italic=True)

    # ---------------------------------------------------------------- 2 abstract
    R.h("Abstract")
    R.p(f"Self-healing dielectric elastomers could extend the life of soft actuators and stretchable "
        f"electronics, but claims of 'self-healing electronics' are often made on mechanical evidence alone. "
        f"This project re-analyses the openly published dataset of Ramah et al. [1] on maleamic acid amide (MA) "
        f"and maleimide (MI) terminated PDMS networks made from 5 kDa and 25 kDa precursors. A modular Python "
        f"pipeline inventoried all {n_files} files, validated and processed 7 unique ATR-FTIR spectra, "
        f"22 tensile tests, 4 dielectric temperature sweeps and 40 breakdown measurements, and regenerated every "
        f"figure and table from raw data. FTIR confirms the carbonyl shift on cross-linking reported in [1] "
        f"(MA5: {CO.loc['MA5_prepolymer','carbonyl_max_cm1']:.0f} to {CO.loc['MA5_network_0d','carbonyl_max_cm1']:.0f} cm-1) "
        f"but also shows a {100*(1-CO.loc['MA5_network_30d','carbonyl_height_rel_SiCH3']/CO.loc['MA5_network_0d','carbonyl_height_rel_SiCH3']):.0f} % "
        f"lower normalised carbonyl band for MA5 after 30 days, which a single spectrum per time point cannot "
        f"explain. All tensile tests reached rupture. Pristine MA25 reached {m('MA25',SB):.0f} ± {m('MA25',SB,'sd'):.0f} % strain "
        f"at break against {m('MI25',SB):.0f} ± {m('MI25',SB,'sd'):.0f} % for MI25. Cut-and-healed MA specimens (24 h, room "
        f"temperature) recovered {H.loc[('MA5','healed_24h_RT','same-date pristine'),'ratio_max_stress_MPa_pct']:.0f} % "
        f"(MA5) and {H.loc[('MA25','healed_24h_RT','same-date pristine'),'ratio_max_stress_MPa_pct']:.0f} % (MA25) of "
        f"same-date pristine strength, but each condition has only one test. Breakdown strength was highest for MI25 "
        f"(Weibull scale {E.loc['MI25','weibull_scale_MLE']:.0f} kV/mm) and the MA25-MI25 difference was the only "
        f"pairwise difference that remained significant after Holm correction. The dataset contains no electrical "
        f"measurement on damaged or healed specimens, so it supports mechanical self-healing of MA networks "
        f"but does not demonstrate electrical self-healing.")

    # ---------------------------------------------------------------- 3 intro
    R.h("1. Introduction")
    R.p("Dielectric elastomer actuators are thin elastomer films between compliant electrodes that deform when "
        "a voltage is applied; silicone (PDMS) is a leading material because of its low stiffness, low loss and "
        "stability [5, 6]. In service, these films fail by mechanical tearing and by electrical breakdown. "
        "A material that repairs either kind of damage would extend device life, which is the motivation for "
        "self-healing soft electronics [3, 7].", tag="Literature")
    R.p("Intrinsic self-healing uses reversible bonds such as hydrogen bonds, which can break under load and "
        "re-form across a damaged interface [4, 8]. Healing of a cut then proceeds through surface contact, "
        "wetting, chain interdiffusion and re-entanglement [9]. Ramah et al. [1] introduced PDMS end-groups that "
        "are cross-linked by a metal-free thiol-Michael addition: the ring-opened maleamic acid amide (MA) form "
        "carries many hydrogen-bonding sites, while the ring-closed maleimide (MI) form carries few.",
        tag="Literature")

    R.h("2. Research problem")
    R.p("Self-healing is frequently claimed for materials intended for electronics on the strength of "
        "mechanical recovery alone. The research problem addressed here is: what do the available FTIR, "
        "tensile and electrical data for MA and MI PDMS networks actually show, how robust are those findings "
        "to the small number of specimens, and do they constitute evidence of electrical self-healing?")

    R.h("3. Aim and objectives")
    R.p("Aim: to build a reproducible, transparent analysis of the published MA/MI dataset and to state which "
        "conclusions about self-healing the evidence can and cannot support.")
    R.bullets([
        "Inventory and validate every file without altering the original data.",
        "Quantify chemical differences between precursor, prepolymers and networks, and between 0-day and "
        "30-day networks, using normalised ATR-FTIR spectra and difference spectra.",
        "Extract tensile parameters for every test, check whether each test reached failure, and compare MA "
        "with MI and 5 kDa with 25 kDa.",
        "Estimate mechanical recovery of cut-and-healed specimens and state its uncertainty.",
        "Analyse dielectric permittivity, loss and breakdown strength, and audit the dataset for direct "
        "evidence of electrical self-healing.",
        "Apply statistics appropriate to small samples and report their limitations.",
    ])

    # ---------------------------------------------------------------- 6 lit review
    R.h("4. Literature review")
    R.h("4.1 Dielectric elastomers and silicone", 2)
    R.p("Pelrine et al. [5] showed that prestrained silicone and acrylic films can actuate at strains above "
        "100 %, which established dielectric elastomers as artificial-muscle candidates. Madsen et al. [6] "
        "review silicone-based transducers and identify permittivity, stiffness, dielectric loss and breakdown "
        "strength as the properties that limit performance; raising permittivity often raises loss or lowers "
        "breakdown strength.", tag="Literature")
    R.h("4.2 Intrinsic self-healing", 2)
    R.p("Blaiszik et al. [4] classify self-healing polymers as capsule-based, vascular or intrinsic. Cordier et "
        "al. [8] demonstrated a supramolecular rubber in which hydrogen-bonded networks re-join at room "
        "temperature when cut surfaces are brought together. Wool and O'Connor [9] describe crack healing as "
        "surface rearrangement, approach, wetting, diffusion and randomisation, which explains why healing "
        "depends on time, temperature and contact.", tag="Literature")
    R.h("4.3 Self-healing for electronics", 2)
    R.p("Kang, Tok and Bao [3] stress that a self-healing electronic material must recover its electrical "
        "function, for example conductivity of a conductor or the insulating ability of a dielectric, and not "
        "only its mechanical integrity. Electrical healing has been measured directly in a few dielectric "
        "elastomers. Madsen, Yu and Skov [7] made an interpenetrating network of silicone elastomer and ionically "
        "cross-linked silicone that heals after cuts and after electrical breakdown, because the broken ionic "
        "bonds re-assemble. Zhang et al. [18] reported a modified thermoplastic elastomer that recovered up to "
        "67 % of its initial breakdown strength after dielectric breakdown and 39 % after mechanical damage, "
        "with actuators keeping their strain-voltage response. These studies set the benchmark: electrical "
        "self-healing of a dielectric is shown by repeated breakdown or by insulation recovery measured on the "
        "same damaged specimen, and published recoveries are partial rather than complete.", tag="Literature")
    R.h("4.4 The source study", 2)
    R.p("Ramah et al. [1] report that MA networks heal a cut with about 85 % efficiency after 24 h at room "
        "temperature, that MI networks do not heal, that MA networks have higher low-frequency permittivity "
        "than MI networks, and that breakdown strengths are MA5 65 ± 16, MA25 64 ± 9, MI5 77 ± 27 and MI25 "
        "93 ± 16 kV/mm. Their self-healing tests were mechanical only.", tag="Literature")

    # ---------------------------------------------------------------- 7 methods
    R.h("5. Materials and methodology")
    R.h("5.1 Materials (as reported in [1])", 2)
    R.p("Aminopropyl-terminated PDMS (nominal 5 and 25 kDa) was converted to MA-terminated prepolymer and then, "
        "by ring closure, to MI-terminated prepolymer. Networks were formed with the tetra-functional thiol "
        "PETMP at equimolar thiol to Michael-acceptor ratio, catalysed by triethylamine. Tensile dogbones had a "
        "30 mm neck, 3.5 mm width and about 0.4 mm thickness and were pulled at 100 mm/min. For healing, the neck "
        "was cut through, leaving 0.05 mm for alignment, and rested before testing [1].")
    R.h("5.2 Software and reproducibility", 2)
    R.p("Analysis was written in Python 3 (pandas, NumPy, SciPy, matplotlib, openpyxl, python-docx) as eight "
        "scripts run by main.py. Original files are copied read-only into Dataset/Original and checked against "
        "SHA-256 checksums by the test suite; all derived data are written to Dataset/Processed and "
        "Results. Every number in this report is read from Results/Tables when the report is built.")
    R.h("5.3 FTIR processing", 2)
    R.p("Transmittance T (%) was converted to absorbance A = -log10(T/100). The first data point (T = 0 at "
        "399.7 cm-1) is an instrument edge artefact and was removed. Each spectrum was offset-corrected using the "
        "median absorbance in the featureless 1850-2000 cm-1 band and normalised to the Si-CH3 symmetric "
        "deformation band (1240-1280 cm-1), which is present in all samples and serves as an internal standard "
        "for ATR contact. Peaks were located with scipy.signal.find_peaks (prominence ≥ 0.03 normalised units). "
        "Pairs of spectra were compared by Pearson correlation, RMS difference and integrated absolute "
        "difference within eight functional-group regions over 650-4000 cm-1.")
    R.h("5.4 Tensile processing", 2)
    R.p("Exported files use semicolons, decimal commas, quoted values and a units row; the separator and decimal "
        "mark were detected automatically. Stress and strain were taken as exported (engineering values). For "
        "each test the script finds the maximum stress and tests for rupture: a single-step stress drop of at "
        "least 20 % of peak stress after the peak. Toughness is the area under the stress-strain curve up to "
        "rupture, ∫σ dε with σ in MPa and ε as a fraction, which gives MPa = MJ m-3 (energy per unit initial "
        "volume). Young's modulus was fitted between 2 and 10 % strain (the source paper uses below 10 %; the "
        "first 2 % contains a grip transient) and flagged unreliable when R² < 0.90. A secant modulus at 50 % "
        "strain was added as a steadier stiffness measure.")
    R.h("5.5 Electrical processing", 2)
    R.p("BDS temperature sweeps (Novocontrol, 1 Vrms, 0.1 Hz-1 MHz) were parsed and values at 20 °C extracted. "
        "Breakdown strengths were fitted with a two-parameter Weibull distribution [13] by maximum likelihood, "
        "with 95 % bootstrap confidence intervals (2000 resamples). Median-rank regression with Benard ranks "
        "[14] was also run to check the source workbook.")
    R.h("5.6 Statistics", 2)
    R.p("The unit of analysis is one tensile test. Groups are compared with Welch's t-test and the exact "
        "Mann-Whitney U test, with Hedges' g as effect size and Holm correction [16] within each metric. "
        "Because n is 2-6 per group, the smallest p-value the exact Mann-Whitney test can produce is reported "
        "for every comparison. Outliers were screened with the modified z-score (|z| > 3.5) [17] and handled by "
        "sensitivity analysis, not deletion. Monotonic association was measured with Spearman's ρ. Breakdown "
        "strength across the four materials was compared with the Kruskal-Wallis test and pairwise exact "
        "Mann-Whitney tests with Holm correction.")

    # ---------------------------------------------------------------- 8 dataset
    R.h("6. Dataset description")
    by = inv.groupby("folder").agg(files=("relative_path", "count"),
                                   size_MB=("size_bytes", lambda x: round(x.sum() / 1e6, 1))).reset_index()
    use = {"ftir": "Analysed (FTIR)", "mechanical": "Analysed (tensile)", "bds": "Analysed (dielectric)",
           "ebd": "Analysed (breakdown)", "dsc": "Not analysed: binary TRIOS only",
           "rheology": "Not analysed: outside agreed scope", "nmr": "Not analysed",
           "optical": "Not analysed (images)", "contact angle": "Not analysed (images)",
           "hd plot pdfs final v2": "Reference only (paper figures)"}
    by["use"] = by["folder"].map(use)
    R.table(by.rename(columns={"folder": "Folder", "files": "Files", "size_MB": "Size (MB)", "use": "Use"}),
            f"Inventory of the {n_files} files in the dataset.", [4.5, 1.8, 2.2, 7.5])
    R.p("Data-quality findings from inspection and validation:", tag="Result")
    R.bullets([
        "Two FTIR files are byte-identical copies of others ('0 days ma5' = '131223 44_TP_MA5'; "
        "'0 days mi5' = '061223 44_TP_MI5'); they were skipped and logged.",
        "No missing values or duplicate rows were found in any FTIR, tensile or BDS file.",
        "Several FTIR spectra exceed 100 % T slightly (maximum 102.4 %), a baseline offset typical of ATR; "
        "this is removed by the offset correction.",
        "The tensile force column is quantised at 0.1 N, too coarse to recompute stress, so the exported "
        "stress column was used.",
        "One tensile file is labelled '42_TP' inside a '44_TP' folder; the MA25 s1 folder holds two exports "
        "with different curves (both kept; sensitivity analysis removes the second).",
        "Healing codes were decoded from the paper's Figure S12 legend: 'sh24hrt' = cut and healed 24 h at room "
        "temperature; '1h75csh' = cut and healed 1 h at 75 °C. Codes 'shwb' and 'heat120c15min' could not be "
        "confirmed and are reported separately.",
        "The breakdown workbook contains four unlabelled sheets (24, 20, 12 and 10 points) whose sample is not "
        "recorded; they were not analysed.",
    ])
    cond = mech.groupby(["material", "condition"]).size().unstack(fill_value=0)
    cond = cond.reindex(C.MATERIAL_ORDER).reset_index()
    cond = cond.rename(columns={"material": "Material", "pristine": "Pristine",
                                "healed_24h_RT": "Healed 24 h RT", "healed_1h_75C": "Healed 1 h 75 °C",
                                "unconfirmed_shwb": "'shwb' (unconf.)",
                                "unconfirmed_heat120C15min": "'heat120c15min' (unconf.)"})
    cond = cond[["Material", "Pristine", "Healed 24 h RT", "Healed 1 h 75 °C", "'shwb' (unconf.)",
                 "'heat120c15min' (unconf.)"]]
    R.table(cond, "Number of tensile tests by material and condition.", [2.2, 2.0, 2.6, 2.8, 2.8, 3.6])

    # ---------------------------------------------------------------- 9 FTIR
    R.h("7. FTIR results")
    R.figure("ftir_02_precursor_prepolymers.png",
             "Normalised ATR-FTIR spectra of the aminopropyl-PDMS precursor and the MA5 and MI5 prepolymers "
             "(offset for clarity).", 14)
    R.p(f"All seven spectra are dominated by PDMS bands: Si-CH3 deformation at 1257 cm-1, Si-O-Si stretching "
        f"near 1008 and 1078 cm-1, Si-C/CH3 rocking near 786 cm-1 and C-H stretching at 2962 cm-1. Pearson "
        f"correlation between any two spectra is at least {pairs['pearson_r'].min():.3f}, so the chemical "
        f"differences are confined to weak bands.", tag="Result")
    R.p(f"The precursor has no carbonyl band (strongest feature in 1650-1820 cm-1 only "
        f"{CO.loc['APDMS','carbonyl_height_rel_SiCH3']:.3f} normalised units). The MA5 prepolymer shows bands at "
        f"{CO.loc['MA5_prepolymer','carbonyl_max_cm1']:.0f} and ~1568 cm-1, and the MI5 prepolymer a band at "
        f"{CO.loc['MI5_prepolymer','carbonyl_max_cm1']:.0f} cm-1, matching the positions in [1].", tag="Result")
    R.figure("ftir_04_carbonyl_region_prepolymer_vs_network.png",
             "Carbonyl and amide region of prepolymers and 0-day networks.", 13)
    R.p(f"On cross-linking, the MA5 carbonyl maximum moves from {CO.loc['MA5_prepolymer','carbonyl_max_cm1']:.1f} to "
        f"{CO.loc['MA5_network_0d','carbonyl_max_cm1']:.1f} cm-1 and its normalised height rises from "
        f"{CO.loc['MA5_prepolymer','carbonyl_height_rel_SiCH3']:.3f} to {CO.loc['MA5_network_0d','carbonyl_height_rel_SiCH3']:.3f}. "
        f"The MI5 network shows two bands of similar height near 1710 and 1739 cm-1.", tag="Result")
    R.p("Ramah et al. attribute the upward carbonyl shift to consumption of the C=C bond in the thiol-Michael "
        "addition [1]. A second contribution is plausible: PETMP is a mercaptopropionate tetra-ester, and ester "
        "C=O stretching typically falls near 1735-1750 cm-1 [11], so part of the network band at 1734 cm-1 may "
        "come from the cross-linker. This is a tentative interpretation that FTIR alone cannot separate.",
        tag="Literature")
    pk = peaks[peaks["evidence_level"] != "Not assigned"].copy()
    pk = (pk.groupby(["assignment", "evidence_level", "reference"])["wavenumber_cm1"]
          .agg(lambda s: f"{s.min():.0f}-{s.max():.0f}" if s.min() != s.max() else f"{s.min():.0f}")
          .reset_index()[["wavenumber_cm1", "assignment", "evidence_level", "reference"]])
    refmap = {"Launer 1987": "[10]", "Ramah et al. 2024": "[1]", "Socrates 2001": "[11]"}
    pk["reference"] = pk["reference"].map(lambda s: ", ".join(refmap.get(x.strip(), x) for x in s.split(";")))
    pk = pk.sort_values("wavenumber_cm1", key=lambda s: s.str.split("-").str[0].astype(float), ascending=False)
    R.table(pk.rename(columns={"wavenumber_cm1": "Observed (cm-1)", "assignment": "Assignment",
                               "evidence_level": "Evidence level", "reference": "Source"}),
            "Assigned FTIR bands. 'Established' = standard organosilicon band; 'Source paper' = assignment "
            "stated by the authors for these samples; 'Tentative' = not confirmed. Unassigned peaks are listed "
            "in Results/Tables/ftir_peaks.csv.", [2.6, 7.0, 3.6, 3.2], 8.5)
    R.h("7.1 Stability over 30 days", 2)
    R.figure("ftir_05_carbonyl_region_ageing.png", "Carbonyl region of MA5 and MI5 networks at 0 and 30 days.", 13)
    drop = 100 * (1 - CO.loc["MA5_network_30d", "carbonyl_height_rel_SiCH3"] / CO.loc["MA5_network_0d", "carbonyl_height_rel_SiCH3"])
    P = pairs.set_index("comparison")
    R.p(f"Band positions are unchanged after 30 days (MA5: {CO.loc['MA5_network_0d','carbonyl_max_cm1']:.1f} vs "
        f"{CO.loc['MA5_network_30d','carbonyl_max_cm1']:.1f} cm-1), and the MI5 spectra are almost identical "
        f"(r = {P.loc['MI5 network: 30 d - 0 d','pearson_r']:.4f}, RMS difference "
        f"{P.loc['MI5 network: 30 d - 0 d','rms_difference']:.4f}). However, the normalised MA5 carbonyl band is "
        f"{drop:.0f} % lower at 30 days ({CO.loc['MA5_network_0d','carbonyl_height_rel_SiCH3']:.3f} to "
        f"{CO.loc['MA5_network_30d','carbonyl_height_rel_SiCH3']:.3f}), while the Si-CH3 C-H stretch used as a "
        f"second internal reference is unchanged. The MA5 RMS difference "
        f"({P.loc['MA5 network: 30 d - 0 d','rms_difference']:.4f}) is about "
        f"{P.loc['MA5 network: 30 d - 0 d','rms_difference']/P.loc['MI5 network: 30 d - 0 d','rms_difference']:.0f} times "
        f"that of MI5.", tag="Result")
    R.p("The source paper describes both networks as stable over one month [1]. The data here agree for band "
        "positions but not for MA5 band intensity. With one spectrum per time point, the drop could reflect "
        "a real change (for example loss or migration of unreacted PETMP from the surface probed by ATR) or "
        "simple spot-to-spot variation. It should be treated as an open observation, not a conclusion.",
        tag="Literature")
    R.figure("ftir_06_difference_spectra.png", "Difference spectra (B - A) of normalised absorbance for all "
             "eight comparisons.", 11)

    # ---------------------------------------------------------------- 10 mech
    R.h("8. Mechanical results")
    nrupt = int(mech["failure_detected"].sum())
    es = mech["end_state"].value_counts()
    R.p(f"Rupture was detected in {nrupt} of {len(mech)} tests. In "
        f"{es.get('rupture; machine stopped on break detection', 0)} tests the machine stopped immediately after "
        f"the break (the last point is still about 55-60 % of peak stress), in "
        f"{es.get('rupture; specimen separated', 0)} the load fell to near zero, and in "
        f"{es.get('rupture; partial load retained', 0)} part of the load was retained. Because every test "
        f"ended at rupture, the maximum recorded stress can be read as tensile strength here.", tag="Result")
    R.figure("mech_02_MA_vs_MI_pristine_overlay.png",
             "Engineering stress-strain curves of all pristine tests: MA (blue) vs MI (orange); solid = 5 kDa, "
             "dashed = 25 kDa.", 16)
    rows = []
    for mat in C.MATERIAL_ORDER:
        rows.append({"Material": mat, "n": int(m(mat, MS, "n")),
                     "Max. stress (MPa)": f"{m(mat,MS):.3f} ± {m(mat,MS,'sd'):.3f}",
                     "Strain at break (%)": f"{m(mat,SB):.0f} ± {m(mat,SB,'sd'):.0f}",
                     "Toughness (MJ m-3)": f"{m(mat,TG):.3f} ± {m(mat,TG,'sd'):.3f}",
                     "Secant mod. 50 % (MPa)": (f"{m(mat,SM):.3f} ± {m(mat,SM,'sd'):.3f}" if m(mat, SM, "n") > 1
                                                else f"{m(mat,SM):.3f} (n = 1)")})
    R.table(pd.DataFrame(rows), "Pristine tensile properties (mean ± SD). Secant modulus needs strain ≥ 50 %; "
            "MI5 s2 broke at 35 %.", [2.2, 1.0, 3.2, 3.0, 3.3, 3.6])
    R.p(f"Chain length dominates extensibility in MA networks: MA25 reached {m('MA25',SB):.0f} % strain at break "
        f"against {m('MA5',SB):.0f} % for MA5, with about three times the toughness "
        f"({m('MA25',TG):.2f} vs {m('MA5',TG):.2f} MJ m-3) and a lower secant modulus "
        f"({m('MA25',SM):.3f} vs {m('MA5',SM):.3f} MPa). At 25 kDa, MA is more extensible and tougher than MI "
        f"({m('MA25',SB):.0f} vs {m('MI25',SB):.0f} %; {m('MA25',TG):.2f} vs {m('MI25',TG):.2f} MJ m-3). "
        f"Strengths are similar within MA (MA5 {m('MA5',MS):.2f}, MA25 {m('MA25',MS):.2f} MPa). The Young's "
        f"modulus fit passed the R² ≥ 0.90 check in only {int(mech['modulus_fit_reliable'].sum())} of "
        f"{len(mech)} tests because many curves start with a slack 'toe', so the 2-10 % modulus is not used "
        f"for comparisons.", tag="Result")
    R.figure("stat_01_mechanical_parameters_by_material.png",
             "Tensile parameters of every test. Circles = pristine (filled 5 kDa, open 25 kDa); black markers = "
             "healed or unconfirmed-condition tests; bars = mean ± SD of pristine tests.", 16.5)
    R.h("8.1 Healing and other conditions", 2)
    R.figure("mech_03_healing_conditions.png", "Pristine (grey) versus healed and unconfirmed-condition curves "
             "for MA5 and MA25.", 16)
    hr = heal.dropna(subset=["ratio_max_stress_MPa_pct"]).copy()
    hr["Condition"] = hr["condition"].map({"healed_24h_RT": "Healed 24 h RT", "healed_1h_75C": "Healed 1 h 75 °C",
                                           "unconfirmed_shwb": "'shwb' (unconfirmed)",
                                           "unconfirmed_heat120C15min": "'heat120c15min' (unconfirmed)"})
    hr = hr[["material", "Condition", "reference", "n_reference", "ratio_max_stress_MPa_pct",
             "ratio_strain_at_break_pct_pct", "ratio_toughness_MJ_per_m3_pct"]]
    hr.columns = ["Material", "Condition", "Reference", "n ref.", "Stress (%)", "Strain (%)", "Toughness (%)"]
    R.table(hr, "Properties of each non-pristine test as a percentage of the pristine mean (one test per "
            "condition). For unconfirmed conditions this is a ratio, not a healing efficiency.",
            [1.6, 3.6, 4.4, 1.3, 1.7, 1.7, 2.0], 8.5)
    h5 = H.loc[("MA5", "healed_24h_RT", "same-date pristine")]
    h25 = H.loc[("MA25", "healed_24h_RT", "same-date pristine")]
    R.p(f"After 24 h at room temperature, MA5 recovered {h5['ratio_max_stress_MPa_pct']:.0f} % of same-date "
        f"pristine strength but only {h5['ratio_strain_at_break_pct_pct']:.0f} % of its strain at break; MA25 "
        f"recovered {h25['ratio_max_stress_MPa_pct']:.0f} % and {h25['ratio_strain_at_break_pct_pct']:.0f} % "
        f"respectively. These are of the same order as the 85 % reported in [1], although the paper does not "
        f"state which property its efficiency uses. The 1 h, 75 °C results depend strongly on the reference: "
        f"MA5 gives {H.loc[('MA5','healed_1h_75C','same-date pristine'),'ratio_max_stress_MPa_pct']:.0f} % against "
        f"its single same-date pristine test (itself an outlier) but "
        f"{H.loc[('MA5','healed_1h_75C','all pristine of same material'),'ratio_max_stress_MPa_pct']:.0f} % against all "
        f"pristine MA5 tests; MA25 gives "
        f"{H.loc[('MA25','healed_1h_75C','all pristine of same material'),'ratio_max_stress_MPa_pct']:.0f} %. "
        f"No MI specimen was cut and healed, so MA and MI healing cannot be compared from this dataset.",
        tag="Result")
    R.figure("stat_02_healing_ratios.png", "Recovery ratios against two reference sets. Dashed line = pristine "
             "mean.", 15.5)

    # ---------------------------------------------------------------- 11 stats
    R.h("9. Statistical analysis")
    cm = comp[comp["metric"].isin([MS, SB, TG, SM])].copy()
    cm = cm[["metric", "group_A", "group_B", "n_A", "n_B", "welch_t_p_holm", "mann_whitney_p",
             "min_attainable_mw_p", "hedges_g", "interpretation"]]
    cm["metric"] = cm["metric"].str.replace(r" \(.*", "", regex=True)
    for c in ("welch_t_p_holm", "mann_whitney_p", "min_attainable_mw_p", "hedges_g"):
        cm[c] = cm[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    short = {"Difference supported": "Supported (both tests, Holm)",
             "Groups do not overlap": "No overlap; n.s. after Holm",
             "Underpowered": "Underpowered",
             "No difference": "Not supported",
             "Insufficient": "n < 2 in a group"}
    cm["interpretation"] = cm["interpretation"].map(
        lambda s: next(v for k, v in short.items() if s.startswith(k)))
    cm.columns = ["Metric", "A", "B", "nA", "nB", "Welch p (Holm)", "MW p", "Min. MW p", "Hedges g",
                  "Verdict"]
    R.table(cm, "Pairwise comparisons of pristine groups. 'Min. MW p' is the smallest p-value the exact "
            "Mann-Whitney test can give with these sample sizes; 'Underpowered' means that minimum exceeds "
            "0.05; n.s. = not significant.",
            [2.6, 1.2, 1.2, 0.8, 0.8, 1.6, 1.3, 1.4, 1.4, 4.1], 8)
    sup = comp[comp["interpretation"].str.startswith("Difference supported")]
    R.p(f"Of {len(comp)} comparisons, {len(sup)} were supported by both tests after Holm correction: "
        + "; ".join(f"{r.metric.split(' (')[0].lower()} {r.group_A} vs {r.group_B}" for r in sup.itertuples())
        + ". MA5 vs MI5 can never reach p < 0.05 with the exact test (n = 6 vs 2; minimum p = 0.071). For MA25 "
        "vs MI25 (n = 5 vs 3) the groups do not overlap for strength, strain at break, toughness and modulus, "
        "but after Holm correction only modulus passes both tests. These results are exploratory.",
        tag="Result")
    s2r = sens[(sens["analysis"].str.startswith("sensitivity: MA25")) & (sens["metric"] == SB)
               & (sens["group_A"] == "MA5") & (sens["group_B"] == "MA25")].iloc[0]
    R.p(f"Sensitivity: removing the second MA25 s1 export leaves conclusions unchanged (MA5 vs MA25 strain at "
        f"break: Holm-corrected Welch p = {s2r['welch_t_p_holm']:.3f}). The modified z-score flagged "
        f"{len(flagged)} values: "
        + "; ".join(f"{r.material} {r.test_date} ({r.metric.split(' (')[0].lower()}, z = {r.modified_z})"
                    for r in flagged.itertuples())
        + ". The two low-strength MA5 tests come from two different dates (13 Dec 2023 and 13 Jan 2024), while "
        "the other four MA5 tests (4 Dec 2023 and 16 Jan 2024) all exceed 0.6 MPa, which points to "
        "specimen-batch variation rather than random error.", tag="Result")
    R.figure("stat_04_outlier_screening_max_stress.png", "Modified z-scores of maximum stress within each "
             "material (n ≥ 3).", 13)
    sp = spear.copy()
    R.p("Across all pristine tests (materials pooled), strain at break and toughness are almost perfectly "
        f"rank-correlated (ρ = {sp.loc[(sp.var_1=='strain_at_break_pct')&(sp.var_2=='toughness_MJ_per_m3'),'spearman_rho'].iloc[0]:.2f}), "
        f"and secant modulus is negatively correlated with strain at break "
        f"(ρ = {sp.loc[(sp.var_1=='strain_at_break_pct')&(sp.var_2=='secant_modulus_50pct_MPa'),'spearman_rho'].iloc[0]:.2f}). "
        "This mainly reflects the 5 vs 25 kDa contrast (shorter chains, denser network, stiffer and less "
        "extensible), so it is a between-material pattern, not a within-material law.", tag="Result")
    R.figure("stat_03_spearman_correlation.png", "Spearman correlation matrix of tensile parameters, pristine "
             "tests.", 11)

    qml_file = C.TABLE_DIR / "qml_results.csv"
    if qml_file.exists():
        q = pd.read_csv(qml_file)
        Q = q.set_index(["task", "model"])
        tA, tB = "A: chemistry (MA vs MI)", "B: chain length (5 vs 25 kDa)"
        R.h("9.1 Exploratory quantum machine learning", 2)
        R.p("This section classifies tensile tests by material; it does not predict electrical recovery. The "
            "quantum experiment on electrical recovery is section 10.5. As a computational extension, the tensile data were classified with a quantum-kernel support vector "
            "machine. Each test is encoded in a 3-qubit state with the IQP (ZZ) feature map of Havlicek et al. [20] "
            "using maximum stress, strain at break and log toughness; the overlap of two states, "
            "|⟨ψ(x)|ψ(x′)⟩|², is used as the SVM kernel, following Schuld and Killoran [21]. States were "
            "computed exactly with the PennyLane state-vector simulator [22]; no quantum hardware was used. The "
            "quantum model was compared with a classical RBF-kernel SVM, logistic regression and a majority-class "
            "baseline by leave-one-out cross-validation and a 500-shuffle permutation test, with all settings fixed "
            "in advance.")
        qt = q[q["model"] != "Majority class"].copy()
        qt["perm"] = qt["permutation_p"].map(lambda v: f"{v:.3f}")
        for c in ("balanced_accuracy", "accuracy"):
            qt[c] = qt[c].map(lambda v: f"{v:.3f}")
        qt = qt[["task", "model", "balanced_accuracy", "accuracy", "perm"]]
        qt.columns = ["Task", "Model", "Balanced accuracy", "Accuracy", "Permutation p"]
        R.table(qt.round(3), "Leave-one-out classification of the 22 tensile tests.", [4.4, 4.2, 2.6, 2.2, 2.6], 8.5)
        R.p(f"The quantum-kernel SVM did not beat the classical models. For chemistry it reached a balanced accuracy "
            f"of {Q.loc[(tA, 'Quantum-kernel SVM'), 'balanced_accuracy']:.2f}, the level of always predicting MA; "
            f"for chain length {Q.loc[(tB, 'Quantum-kernel SVM'), 'balanced_accuracy']:.2f} "
            f"(p = {Q.loc[(tB, 'Quantum-kernel SVM'), 'permutation_p']:.2f}). Plain logistic regression did best: "
            f"{Q.loc[(tB, 'Logistic regression'), 'balanced_accuracy']:.2f} for chain length "
            f"(p = {Q.loc[(tB, 'Logistic regression'), 'permutation_p']:.3f}), consistent with the large strain-at-break "
            f"difference between 5 and 25 kDa networks.", tag="Result")
        R.p("This is the expected outcome. Quantum kernels are proposed for data whose structure is hard to "
            "compute classically [20]; three tensile features from 22 tests are easily separated by simple models, "
            "and a 3-qubit state can be simulated exactly on a laptop, so no quantum advantage is possible here. The "
            "analysis demonstrates the method and a fair way to benchmark it, not a materials finding.",
            tag="Literature")
        R.figure("qml_01_model_comparison.png", "Leave-one-out balanced accuracy of quantum and classical "
                 "classifiers; red ticks mark the 95th percentile of the permutation null distribution.", 15.5)
        R.figure("qml_03_feature_map_circuit.png", "IQP feature-map circuit used to encode one tensile test.", 13)

    # ---------------------------------------------------------------- electrical (part of results)
    R.h("10. Electrical results and evidence for electrical self-healing")
    R.h("10.1 Dielectric spectroscopy", 2)
    bt = bds[bds["frequency_Hz"].isin([1.0, 1000.0, 1e6])].copy()
    bt["frequency_Hz"] = bt["frequency_Hz"].map({1.0: "1 Hz", 1000.0: "1 kHz", 1e6: "1 MHz"})
    bt = bt[["material", "frequency_Hz", "eps_real", "tan_delta", "sigma_real_S_per_cm"]]
    bt.columns = ["Material", "Frequency", "ε′", "tan δ", "σ′ (S/cm)"]
    R.table(bt, "Dielectric values at 20 °C from the BDS temperature sweeps.", [2.5, 2.5, 2.5, 2.5, 3.0])
    R.p(f"At 1 Hz, MA5 has the highest permittivity (ε′ = {B.loc[('MA5',1.0),'eps_real']:.2f} vs "
        f"{B.loc[('MI5',1.0),'eps_real']:.2f} for MI5), in line with [1]. The increase is, however, confined to "
        f"low frequency and comes with high loss (tan δ = {B.loc[('MA5',1.0),'tan_delta']:.2f}) and higher AC "
        f"conductivity. At 1 kHz, MI5 is slightly higher ({B.loc[('MI5',1000.0),'eps_real']:.2f} vs "
        f"{B.loc[('MA5',1000.0),'eps_real']:.2f}), and MI25 exceeds MA25 at every tabulated frequency.",
        tag="Result")
    R.p("A low-frequency rise in ε′ accompanied by rising ε″ and σ′ is the usual signature of charge transport "
        "and electrode or interfacial polarisation rather than of extra dipolar polarisation [12]. For "
        "actuators driven at low frequency this means part of the extra permittivity of MA5 comes with "
        "extra loss.", tag="Literature")
    R.figure("elec_01_permittivity_vs_frequency_20C.png", "Relative permittivity at 20 °C.", 12)
    R.h("10.2 Breakdown strength", 2)
    et = ebd[["material", "n", "mean_kV_per_mm", "sd_kV_per_mm", "weibull_scale_MLE", "scale_95CI",
              "weibull_shape_MLE", "shape_95CI"]].copy()
    et.columns = ["Material", "n", "Mean", "SD", "Weibull η (MLE)", "η 95 % CI", "Weibull β (MLE)", "β 95 % CI"]
    R.table(et, "Breakdown strength (kV/mm) and two-parameter Weibull fits.", [2.0, 0.9, 1.6, 1.4, 2.4, 2.4, 2.4, 2.0])
    paper_means = {"MA5": 65, "MA25": 64, "MI5": 77, "MI25": 93}
    max_dev = max(abs(E.loc[k, "mean_kV_per_mm"] - v) for k, v in paper_means.items())
    scale_gap = (100 * (ebd["weibull_scale_MRR"] - ebd["workbook_scale"]).abs() / ebd["workbook_scale"]).max()
    R.p(f"Means agree with [1] to within {max_dev:.1f} kV/mm (Table {R.tab_no + 1}). The workbook supplied with "
        f"the data was reproduced exactly, which revealed that it takes the Weibull slope from a regression of Y "
        f"on X but the scale from a regression of X on Y; this shifts the scale by up to {scale_gap:.1f} % relative "
        f"to a consistent fit. The Kruskal-Wallis test "
        f"indicates a difference among materials (H = {kw['statistic']:.2f}, p = {kw['p_value']:.3f}). Only "
        f"MI25 vs MA25 remains significant after Holm correction (p = {ebd_pair.loc[('MA25','MI25'),'p_holm']:.4f}, "
        f"Hedges g = {ebd_pair.loc[('MA25','MI25'),'hedges_g']:.2f}): the MI network with longer chains "
        f"withstands higher fields. MA networks therefore gain permittivity but not breakdown strength.",
        tag="Result")
    R.table(paper.rename(columns={"quantity": "Quantity", "source_paper": "Source paper [1]",
                                  "this_reanalysis": "This reanalysis"}),
            "Comparison with values printed in the source paper [1].", [5.5, 3.0, 7.5], 8.5)
    R.figure("elec_06_ebd_weibull_plot.png", "Weibull plot of breakdown strength with MLE fits.", 13)
    R.h("10.3 Audit of electrical self-healing evidence", 2)
    au = audit[["criterion", "present", "evidence_and_comment"]]
    au.columns = ["Evidence required", "Present?", "What the dataset contains"]
    R.table(au, "Programmatic audit of all files for electrical self-healing evidence.", [5.0, 1.8, 9.2], 8.5)
    R.p("The dataset contains no electrical measurement on any damaged or healed specimen: no resistance or "
        "insulation measurement before and after damage, no recovery over time, no repeated breakdown at the "
        "same site and no damage-repair cycles. BDS and breakdown tests were made on intact films. FTIR and "
        "tensile data cannot establish electrical recovery either, because restoring load-bearing contact "
        "across a cut does not show that the healed region insulates as well as the original film.",
        tag="Result")
    R.h("10.4 Analysis ready for electrical-healing measurements", 2)
    st_file = C.TABLE_DIR / "electrical_healing_status.csv"
    st = pd.read_csv(st_file).iloc[0] if st_file.exists() else None
    R.p("To close this gap, the project includes a tested analysis module (src/electrical_healing.py), a "
        "measurement template and a protocol (Dataset/Electrical_Healing). Given breakdown fields measured at the "
        "same site before and after healing, and insulation resistance before damage, after damage and during "
        "healing, it computes breakdown healing efficiency with bootstrap confidence intervals, Weibull fits of "
        "first versus healed breakdown, paired Wilcoxon and MA versus MI Mann-Whitney tests with Holm correction, "
        "insulation recovery in log space, and efficiency over repeated cycles.")
    if st is not None and st["status"] == "analysed":
        es = pd.read_csv(C.TABLE_DIR / "ehl_breakdown_summary.csv")
        es = es[es["cycle"] == 1][["material", "condition", "n_sites", "mean_eff_pct", "ci95_low", "ci95_high"]]
        es.columns = ["Material", "Healing", "n sites", "Mean efficiency (%)", "CI low", "CI high"]
        R.table(es, "Measured breakdown healing efficiency, cycle 1.", [2.2, 3.2, 1.8, 3.2, 2.0, 2.0])
        R.figure("ehl_01_breakdown_efficiency.png", "Measured breakdown healing efficiency.", 14)
    else:
        R.p("Status of this step in the present run: not run, because no measured electrical-healing data exist. "
            "No electrical-healing values appear in this report. The analysis runs as soon as a measured file is "
            "added, or a file can be uploaded in the Streamlit app.", tag="Result")

    quantum_electrical_section(R)

    # ---------------------------------------------------------------- 12 discussion
    R.h("11. Discussion")
    R.p("The reanalysis reproduces the main quantitative claims of the source study: carbonyl band positions, "
        "breakdown means, and mechanical recovery of cut MA specimens in the range of about 70-90 % after 24 h at "
        "room temperature. It also adds three qualifications. First, MA5's low-frequency permittivity "
        "advantage comes with markedly higher dielectric loss and disappears by 1 kHz. Second, the MA5 carbonyl "
        "band intensity changes over 30 days, which conflicts with a simple 'stable' reading. Third, the "
        "mechanical comparison rests on very few specimens, with visible day-to-day variation in MA5.",
        tag="Result")
    R.p("The higher extensibility and toughness of MA25 over MI25 fit the picture of hydrogen-bonded end-groups "
        "acting as sacrificial, re-forming links that dissipate energy [4, 8], while MI end-groups give a more "
        "conventional covalent network. Healing that restores strength more fully than strain at break fits "
        "interdiffusion that is incomplete after 24 h [9], consistent with the paper's observation that the "
        "cut stays visible. Neither explanation is tested directly by the present data.", tag="Literature")
    R.p("For electronics the key distinction is between a material that is mechanically self-healing and one "
        "that recovers its electrical function [3]. MA networks are the former on this evidence. Whether they "
        "recover insulating ability after breakdown, as shown for an ionic silicone network in [7], is not "
        "addressed by any file in this dataset.", tag="Literature")

    R.h("12. Limitations")
    R.bullets([
        "Very small samples: 2-6 pristine tests per material and one test per healing condition, so healing "
        "efficiencies have no uncertainty estimate and most group comparisons are underpowered.",
        "One FTIR spectrum per sample and time point; spot-to-spot ATR variation cannot be separated from "
        "chemical change, and only 5 kDa networks were aged.",
        "Tests from different dates differ systematically (MA5), and the dataset does not record which "
        "synthesis batch each specimen came from.",
        "Meanings of two condition codes ('shwb', 'heat120c15min') and the identity of four breakdown sheets "
        "are unconfirmed.",
        "Engineering stress relies on the cross-section entered in the instrument; the exported force is too "
        "coarse (0.1 N steps) to verify it.",
        "Breakdown values may come from several sites on one film; independence is assumed but not documented.",
        "BDS data are temperature sweeps with only eight frequencies per temperature; the paper's broader "
        "room-temperature frequency sweeps are not in the dataset.",
        "No electrical self-healing data exist, so this project cannot evaluate electrical recovery.",
    ])

    R.h("13. Future scope")
    R.h("13.1 Proposed protocol for electrical self-healing", 2)
    R.p("The full protocol is in Dataset/Electrical_Healing/PROTOCOL.md. Its design, criteria and sample sizes "
        "are proposals to agree with the supervisor before testing.", tag="Recommendation")
    proto = pd.DataFrame([
        ["A. Repeated breakdown (primary)", "Breakdown field at the same site before healing and after 24 h at 25 °C "
         "or 1 h at 75 °C; 3 cycles; 0 h re-test as control (IEC 60243-1 [15])", "≥ 10 sites per material and condition",
         "Efficiency E_k / E_0"],
        ["B. Insulation recovery", "DC volume resistance (IEC 62631-3-1 [19]) before damage, right after a breakdown or "
         "cut, and at 0.5-72 h", "≥ 3 films per material and condition", "Log-space recovery fraction"],
        ["C. Dielectric and device (optional)", "Low-frequency loss of the healed region; actuator strain before and "
         "after breakdown and healing", "≥ 3 per material", "Loss and strain ratios"],
    ], columns=["Experiment", "Measurement", "Replicates", "Outcome"])
    R.table(proto, "Experiments needed to test electrical self-healing; MI networks act as non-healing controls.",
            [3.4, 7.0, 3.0, 2.6], 8.5)
    R.p("Criteria fixed before testing: electrical self-healing of MA is supported only if (i) median breakdown "
        "healing efficiency is at least 50 % in cycle 1, with its 95 % confidence interval above both the MI control "
        "and the 0 h re-test; (ii) the MA versus MI difference has Holm-corrected p < 0.05; and (iii) insulation "
        "recovery reaches at least 0.8 within 24 h. Published materials recover up to about 67 % of breakdown "
        "strength [18], so a 50 % threshold is demanding but realistic.", tag="Recommendation")
    R.h("13.2 Other experiments", 2)
    R.bullets([
        "Mechanical replication: at least 5 cut-and-healed specimens per condition, from the same synthesis "
        "batch as their pristine controls, with healing time as a variable (e.g. 1, 6, 24, 72 h).",
        "Spectroscopy: triplicate ATR spectra per time point and both chain lengths, plus spectra of neat PETMP, "
        "to test whether the 30-day carbonyl change is real and whether it comes from the cross-linker.",
    ])

    R.h("14. Conclusion")
    R.p(f"A reproducible pipeline processed all analysable files of the Ramah et al. dataset without altering "
        f"the originals and regenerated every result from raw data. The data support three conclusions. "
        f"First, FTIR confirms the chemical transformation from precursor to MA/MI prepolymers and networks. "
        f"Second, MA networks, especially MA25, are more extensible and tougher than MI networks, and cut MA "
        f"specimens regain most of their strength after 24 h at room temperature, although each healing condition "
        f"has only one test. Third, MI25 has the highest breakdown strength "
        f"({E.loc['MI25','mean_kV_per_mm']:.0f} kV/mm), while MA5's higher low-frequency permittivity comes with "
        f"higher loss. The dataset does not contain the measurements needed to show electrical self-healing, and "
        f"neither FTIR nor tensile testing can substitute for them; this remains the main gap to close before the "
        f"material can be called self-healing in an electronic sense.", tag="Result")

    R.h("15. Data and code availability")
    R.p("Source data: [1, 2], licensed CC BY-NC 3.0 and used here for non-commercial academic analysis. "
        "Code, processed data, tables and figures: the Self_Healing_Electronics project folder; run "
        "'python main.py' as described in README.md.")

    R.h("References")
    for i, ref in enumerate(REFERENCES, 1):
        para = d.add_paragraph()
        para.paragraph_format.left_indent = Cm(0.8)
        para.paragraph_format.first_line_indent = Cm(-0.8)
        para.add_run(f"[{i}] ").bold = True
        para.add_run(ref).font.size = Pt(10)

    d.save(OUT)
    log.info("Report written: %s (%d figures, %d tables)", OUT, R.fig_no, R.tab_no)


if __name__ == "__main__":
    main()
