"""Interactive results explorer (Streamlit).

    streamlit run app.py

Everything shown here is recalculated live from the raw files in
Dataset/Original (read-only) whenever you
  * move a control in the sidebar,
  * edit the sample map in the 'Sample map' tab, or
  * change a data file, a metadata file or the source code (the app reloads).

The sidebar settings are for exploration. To make a setting the project
default, change it in src/config.py and press 'Run full pipeline', which
regenerates Results/ and the Word report.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import config as C  # noqa: E402
import io_utils as io  # noqa: E402
from clean_data import mech_id  # noqa: E402
from electrical_analysis import weibull_mle  # noqa: E402
from ftir_analysis import LABELS, PAIRS, assign  # noqa: E402
from mechanical_analysis import CONDITION_LABEL, analyse_curve  # noqa: E402
from statistical_analysis import compare  # noqa: E402

st.set_page_config(page_title="Self-Healing Electronics - Results Explorer", layout="wide")

MAT_COLOURS = {"MA5": C.CHEM_COLOURS["MA"], "MA25": C.CHEM_COLOURS["MA"],
               "MI5": C.CHEM_COLOURS["MI"], "MI25": C.CHEM_COLOURS["MI"]}
MAT_DASH = {"MA5": "solid", "MI5": "solid", "MA25": "dash", "MI25": "dash"}
CONDITIONS = list(CONDITION_LABEL.keys())


# ------------------------------------------------------------------ file watching
def signature(paths) -> tuple:
    """(path, modified-time) pairs: any edited file changes the cache key."""
    return tuple(sorted((str(p), p.stat().st_mtime) for p in paths if p.exists()))


def check_data():
    if not C.ORIGINAL_DIR.exists():
        st.error(f"Original data folder not found: {C.ORIGINAL_DIR}")
        st.stop()


# ------------------------------------------------------------------ loaders
@st.cache_data(show_spinner="Reading tensile files...")
def load_tensile(_sig) -> dict[str, pd.DataFrame]:
    curves = {}
    for p in sorted(C.MECH_DIR.rglob("*.csv")):
        df, _ = io.read_tensile(p)
        df.columns = ["time_s", "displacement_mm", "force_kN", "strain_pct", "stress_MPa"]
        curves[p.relative_to(C.MECH_DIR).as_posix()] = df
    return curves


@st.cache_data(show_spinner="Reading FTIR files...")
def load_ftir(_sig, map_sig) -> dict[str, pd.DataFrame]:
    fmap = pd.read_csv(C.FTIR_MAP)
    out = {}
    for _, r in fmap[fmap["duplicate_of"].isna()].iterrows():
        df = io.read_ftir(C.FTIR_DIR / r["file"])
        df = df[df["transmittance_pct"] > 0].copy()
        df["absorbance"] = -np.log10(df["transmittance_pct"] / 100.0)
        out[r["sample_id"]] = df
    return out


@st.cache_data(show_spinner="Reading dielectric files...")
def load_bds(_sig) -> pd.DataFrame:
    frames = []
    for p in sorted(C.BDS_DIR.glob("*.txt")):
        df, _ = io.read_bds(p)
        df.insert(0, "material", re.search(r"(M[AI]\d+)", p.name).group(1))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


@st.cache_data(show_spinner="Reading breakdown workbook...")
def load_ebd(_sig) -> pd.DataFrame:
    rows = []
    for m in io.EBD_MATERIAL_SHEETS:
        for v in io.read_ebd_sheet(C.EBD_FILE, m)["values_kV_per_mm"]:
            rows.append({"material": m, "breakdown_kV_per_mm": v})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ calculations
@st.cache_data(show_spinner="Analysing tensile tests...")
def analyse_all(curves_sig, _curves: dict, smap: pd.DataFrame, drop_frac: float, mod_window: tuple):
    C.FAILURE_DROP_FRACTION = drop_frac
    C.MODULUS_STRAIN_WINDOW = mod_window
    rows = []
    for _, r in smap.iterrows():
        if r["file"] not in _curves:
            continue
        m = analyse_curve(_curves[r["file"]])
        rows.append({"sample_id": mech_id(r), "material": r["material"], "condition": r["condition"],
                     "test_date": r["test_date"], "specimen": r["specimen"],
                     "include_in_group_stats": bool(r["include_in_group_stats"]), "file": r["file"], **m})
    return pd.DataFrame(rows)


def normalise_ftir(spectra: dict, base_band, norm_band) -> pd.DataFrame:
    grid = None
    cols = {}
    for sid, df in spectra.items():
        wn, a = df["wavenumber_cm-1"].to_numpy(), df["absorbance"].to_numpy()
        if grid is None:
            grid = wn
        else:
            a = np.interp(grid, wn, a)
        a = a - np.median(a[(grid >= base_band[0]) & (grid <= base_band[1])])
        band = (grid >= norm_band[0]) & (grid <= norm_band[1])
        cols[sid] = a / a[band].max()
    return pd.DataFrame({"wavenumber": grid, **cols})


def healing_table(res: pd.DataFrame) -> pd.DataFrame:
    pr = res[res["condition"] == "pristine"]
    rows = []
    for _, r in res[res["condition"] != "pristine"].iterrows():
        for ref_name, ref in (("all pristine", pr[pr["material"] == r["material"]]),
                              ("same-date pristine", pr[(pr["material"] == r["material"])
                                                        & (pr["test_date"] == r["test_date"])])):
            rec = {"material": r["material"], "condition": CONDITION_LABEL.get(r["condition"], r["condition"]),
                   "reference": ref_name, "n_ref": len(ref)}
            for col, lab in (("max_stress_MPa", "stress %"), ("strain_at_break_pct", "strain %"),
                             ("toughness_MJ_per_m3", "toughness %")):
                rec[lab] = round(100 * r[col] / ref[col].mean(), 1) if len(ref) else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


def outlier_table(pr: pd.DataFrame, metric: str, thr: float) -> pd.DataFrame:
    rows = []
    for mat, g in pr.groupby("material"):
        v = g[metric].dropna()
        if len(v) < 3:
            continue
        med, mad = v.median(), np.median(np.abs(v - v.median()))
        for i, x in v.items():
            z = 0.6745 * (x - med) / mad if mad > 0 else 0.0
            rows.append({"material": mat, "test_date": g.loc[i, "test_date"], "specimen": g.loc[i, "specimen"],
                         "value": round(x, 4), "modified_z": round(z, 2), "outlier": abs(z) > thr})
    return pd.DataFrame(rows)


# ================================================================== UI
check_data()
st.title("Self-Healing Electronics - Results Explorer")
st.caption("MA / MI terminated PDMS networks (data: Ramah et al., RSC Appl. Polym. 2024). "
           "All values are recalculated live from the raw files.")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Analysis settings")
    st.caption("Changes apply instantly. Defaults come from src/config.py.")
    st.subheader("Tensile")
    drop_frac = st.slider("Rupture: min. single-step stress drop (% of peak)", 5, 60,
                          int(C.FAILURE_DROP_FRACTION * 100), 5) / 100
    mod_window = st.slider("Young's modulus fit window (% strain)", 0.0, 30.0,
                           tuple(float(x) for x in C.MODULUS_STRAIN_WINDOW), 0.5)
    st.subheader("FTIR")
    norm_band = st.slider("Normalisation band (cm-1)", 1200, 1320, tuple(int(x) for x in C.FTIR_NORMALISATION_BAND), 5)
    base_band = st.slider("Baseline band (cm-1)", 1800, 2200, tuple(int(x) for x in C.FTIR_BASELINE_BAND), 10)
    prominence = st.slider("Peak-picking prominence", 0.005, 0.2, float(C.FTIR_PEAK_PROMINENCE), 0.005)
    st.subheader("Statistics")
    z_thr = st.slider("Outlier cut-off |modified z|", 2.0, 5.0, float(C.ROBUST_Z_THRESHOLD), 0.1)
    materials = st.multiselect("Materials shown", C.MATERIAL_ORDER, C.MATERIAL_ORDER)
    st.divider()
    st.subheader("Regenerate project outputs")
    st.caption("Runs main.py with the defaults in src/config.py and rebuilds Results/ and the Word report.")
    if st.button("Run full pipeline", type="primary"):
        with st.spinner("Running main.py (about 1-2 minutes)..."):
            proc = subprocess.run([sys.executable, str(ROOT / "main.py")], cwd=ROOT,
                                  capture_output=True, text=True)
        if proc.returncode == 0:
            st.success("Pipeline finished - Results/ and the report are updated.")
        else:
            st.error("Pipeline failed - see log below.")
        st.code((proc.stdout + proc.stderr)[-3000:], language="text")

# ---------------------------------------------------------------- data + session sample map
mech_sig = signature(C.MECH_DIR.rglob("*.csv"))
curves = load_tensile(mech_sig)
if "smap" not in st.session_state or st.session_state.get("smap_sig") != signature([C.MECH_MAP]):
    st.session_state.smap = pd.read_csv(C.MECH_MAP)
    st.session_state.smap_sig = signature([C.MECH_MAP])
smap = st.session_state.smap
res = analyse_all(mech_sig, curves, smap, drop_frac, tuple(mod_window))
res_v = res[res["material"].isin(materials)]
pr = res_v[(res_v["condition"] == "pristine") & res_v["include_in_group_stats"]]

tabs = st.tabs(["Overview", "FTIR", "Mechanical", "Healing", "Statistics", "Electrical",
                "Self-healing evidence", "Electrical healing", "Sample map", "Figures", "Quantum ML (tensile)", "Quantum electrical recovery"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    ebd = load_ebd(signature([C.EBD_FILE]))
    c = st.columns(4)
    c[0].metric("Tensile tests analysed", f"{len(res)}")
    c[1].metric("Ruptures detected", f"{int(res['failure_detected'].sum())} / {len(res)}")
    c[2].metric("FTIR spectra (unique)", f"{len(load_ftir(signature(C.FTIR_DIR.glob('*')), signature([C.FTIR_MAP])))}")
    c[3].metric("Breakdown values", f"{len(ebd)}")
    st.subheader("Pristine means by material")
    if len(pr):
        summ = pr.groupby("material").agg(
            n=("sample_id", "count"),
            max_stress_MPa=("max_stress_MPa", "mean"), max_stress_sd=("max_stress_MPa", "std"),
            strain_at_break_pct=("strain_at_break_pct", "mean"), strain_sd=("strain_at_break_pct", "std"),
            toughness_MJ_m3=("toughness_MJ_per_m3", "mean"), toughness_sd=("toughness_MJ_per_m3", "std"),
            secant_mod_50_MPa=("secant_modulus_50pct_MPa", "mean")).round(3)
        summ = summ.reindex([m for m in C.MATERIAL_ORDER if m in summ.index])
        st.dataframe(summ, width="stretch")
    eb = ebd[ebd["material"].isin(materials)].groupby("material")["breakdown_kV_per_mm"].agg(["count", "mean", "std"])
    st.subheader("Breakdown strength (kV/mm)")
    st.dataframe(eb.round(2), width="stretch")
    st.info("The dataset has no electrical measurements on damaged or healed specimens, so it shows "
            "mechanical healing and electrical properties, not electrical self-healing. "
            "See the 'Self-healing evidence' tab.")

# ---------------------------------------------------------------- FTIR
with tabs[1]:
    spectra = load_ftir(signature(C.FTIR_DIR.glob("*")), signature([C.FTIR_MAP]))
    spec = normalise_ftir(spectra, base_band, norm_band)
    samples = [s for s in spec.columns if s != "wavenumber"]
    left, right = st.columns([1, 3])
    with left:
        chosen = st.multiselect("Spectra", samples, ["MA5_network_0d", "MA5_network_30d",
                                                       "MI5_network_0d", "MI5_network_30d"],
                                format_func=lambda s: LABELS.get(s, s))
        xr = st.slider("Wavenumber range (cm-1)", 400, 4000, (1450, 1850), 10)
        offset = st.number_input("Vertical offset between spectra", 0.0, 3.0, 0.0, 0.1)
    with right:
        fig = go.Figure()
        m = (spec["wavenumber"] >= xr[0]) & (spec["wavenumber"] <= xr[1])
        for k, s in enumerate(chosen):
            fig.add_trace(go.Scatter(x=spec.loc[m, "wavenumber"], y=spec.loc[m, s] + k * offset,
                                     name=LABELS.get(s, s), mode="lines"))
        fig.update_layout(template="simple_white", height=480, xaxis_title="Wavenumber (cm⁻¹)",
                          yaxis_title=f"Absorbance normalised to {norm_band[0]}-{norm_band[1]} cm⁻¹ band",
                          xaxis_autorange="reversed", legend_title_text="")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Difference spectrum")
    pair = st.selectbox("Comparison (B - A)", [p[2] for p in PAIRS])
    a, b, _ = next(p for p in PAIRS if p[2] == pair)
    dfig = go.Figure(go.Scatter(x=spec["wavenumber"], y=spec[b] - spec[a], mode="lines", line_color="#2a2a28"))
    dfig.add_hline(y=0, line_color="#8a8a84")
    dfig.update_layout(template="simple_white", height=320, xaxis_autorange="reversed",
                       xaxis_title="Wavenumber (cm⁻¹)", yaxis_title="ΔA (normalised)")
    st.plotly_chart(dfig, width="stretch")
    rng = (spec["wavenumber"] >= 650)
    c1, c2, c3 = st.columns(3)
    c1.metric("Pearson r", f"{stats.pearsonr(spec.loc[rng, a], spec.loc[rng, b])[0]:.5f}")
    c2.metric("RMS difference", f"{np.sqrt(np.mean((spec.loc[rng, b] - spec.loc[rng, a]) ** 2)):.5f}")
    cm = (spec["wavenumber"] >= 1650) & (spec["wavenumber"] <= 1820)
    c3.metric("Carbonyl max height B / A", f"{spec.loc[cm, b].max() / spec.loc[cm, a].max():.2f}")

    st.subheader("Picked peaks and assignments")
    rows = []
    for s in samples:
        y, x = spec.loc[rng, s].to_numpy(), spec.loc[rng, "wavenumber"].to_numpy()
        idx, props = find_peaks(y, prominence=prominence, distance=10)
        for i, p in zip(idx, props["prominences"]):
            t, lvl, ref = assign(x[i])
            rows.append({"sample": LABELS.get(s, s), "wavenumber": round(x[i], 1), "height": round(y[i], 3),
                         "prominence": round(p, 3), "assignment": t, "evidence": lvl})
    st.dataframe(pd.DataFrame(rows), width="stretch", height=300)

# ---------------------------------------------------------------- mechanical
with tabs[2]:
    l, r = st.columns([1, 3])
    with l:
        conds = st.multiselect("Conditions", CONDITIONS, ["pristine"], format_func=lambda c: CONDITION_LABEL[c])
        mark = st.checkbox("Mark maximum stress", True)
    sel = res_v[res_v["condition"].isin(conds)]
    with r:
        fig = go.Figure()
        for _, row in sel.iterrows():
            d = curves[row["file"]]
            fig.add_trace(go.Scatter(x=d["strain_pct"], y=d["stress_MPa"], mode="lines",
                                     line=dict(color=MAT_COLOURS[row["material"]], dash=MAT_DASH[row["material"]],
                                               width=1.4),
                                     name=f"{row['material']} {row['test_date']} {row['specimen']}"))
            if mark:
                fig.add_trace(go.Scatter(x=[row["strain_at_max_stress_pct"]], y=[row["max_stress_MPa"]],
                                         mode="markers", marker=dict(color="white", size=8,
                                                                     line=dict(color="#2a2a28", width=1.5)),
                                         showlegend=False, hoverinfo="skip"))
        fig.update_layout(template="simple_white", height=520, xaxis_title="Tensile strain (%)",
                          yaxis_title="Tensile stress (MPa)", legend_font_size=10)
        st.plotly_chart(fig, width="stretch")
        st.caption("Blue = MA, orange = MI; solid = 5 kDa, dashed = 25 kDa.")
    metric = st.selectbox("Parameter by material", ["max_stress_MPa", "strain_at_break_pct", "toughness_MJ_per_m3",
                                                    "secant_modulus_50pct_MPa", "youngs_modulus_MPa"])
    sfig = px.strip(sel, x="material", y=metric, color="condition", hover_data=["test_date", "specimen"],
                    category_orders={"material": C.MATERIAL_ORDER})
    sfig.update_layout(template="simple_white", height=380)
    st.plotly_chart(sfig, width="stretch")
    show = ["material", "condition", "test_date", "specimen", "max_stress_MPa", "strain_at_break_pct",
            "toughness_MJ_per_m3", "secant_modulus_50pct_MPa", "youngs_modulus_MPa", "modulus_fit_r2",
            "failure_detected", "end_state"]
    st.dataframe(sel[show], width="stretch")
    st.download_button("Download this table (CSV)", sel[show].to_csv(index=False), "mechanical_results.csv")

# ---------------------------------------------------------------- healing
with tabs[3]:
    st.write("Each non-pristine test as a percentage of the pristine mean of the same material. "
             "There is one test per condition, so these ratios have no error bars.")
    ht = healing_table(res_v)
    st.dataframe(ht, width="stretch")
    if len(ht):
        long = ht.melt(id_vars=["material", "condition", "reference"], value_vars=["stress %", "strain %", "toughness %"],
                       var_name="property", value_name="percent of pristine")
        ref = st.radio("Reference", ["same-date pristine", "all pristine"], horizontal=True)
        long = long[long["reference"] == ref]
        long["test"] = long["material"] + " | " + long["condition"]
        hfig = px.bar(long, x="test", y="percent of pristine", color="property", barmode="group",
                      color_discrete_sequence=["#1baf7a", "#6250d6", "#8a8a84"])
        hfig.add_hline(y=100, line_dash="dash")
        hfig.update_layout(template="simple_white", height=420, xaxis_title="")
        st.plotly_chart(hfig, width="stretch")

# ---------------------------------------------------------------- statistics
with tabs[4]:
    st.write("Pristine tests with 'include in group stats' ticked (edit in the 'Sample map' tab).")
    comp = compare(pr, "live")
    cols = ["metric", "group_A", "group_B", "n_A", "n_B", "mean_A", "mean_B", "welch_t_p_holm",
            "mann_whitney_p", "min_attainable_mw_p", "hedges_g", "interpretation"]
    st.dataframe(comp[[c for c in cols if c in comp.columns]], width="stretch", height=420)
    st.subheader("Outlier screening")
    om = st.selectbox("Metric", ["max_stress_MPa", "strain_at_break_pct", "toughness_MJ_per_m3",
                                 "secant_modulus_50pct_MPa"], key="om")
    ot = outlier_table(pr, om, z_thr)
    st.dataframe(ot.style.apply(lambda r: ["background-color:#fde2e1" if r["outlier"] else "" for _ in r], axis=1)
                 if len(ot) else ot, width="stretch")
    st.subheader("Spearman correlation (pristine, materials pooled)")
    cc = ["max_stress_MPa", "strain_at_break_pct", "toughness_MJ_per_m3", "secant_modulus_50pct_MPa"]
    if len(pr) > 3:
        rho = pr[cc].corr(method="spearman")
        st.plotly_chart(px.imshow(rho.round(2), text_auto=True, zmin=-1, zmax=1,
                                  color_continuous_scale=["#eb6834", "#f2f1ec", "#2a78d6"]),
                        width="stretch")

# ---------------------------------------------------------------- electrical
with tabs[5]:
    bds = load_bds(signature(C.BDS_DIR.glob("*.txt")))
    bds = bds[bds["material"].isin(materials)]
    q = {"Permittivity ε′": "eps_real", "Loss ε″": "eps_imag", "tan δ": "tan_delta",
         "AC conductivity σ′ (S/cm)": "sigma_real_S_per_cm"}
    l, r = st.columns(2)
    with l:
        qty = st.selectbox("Quantity", list(q))
        temp = st.select_slider("Temperature (°C)", sorted(bds["temperature_C"].unique()), 20)
        d = bds[bds["temperature_C"] == temp].sort_values("frequency_Hz")
        f1 = px.line(d, x="frequency_Hz", y=q[qty], color="material", markers=True, log_x=True,
                     log_y=q[qty] != "eps_real", color_discrete_map=MAT_COLOURS, line_dash="material",
                     line_dash_map=MAT_DASH)
        f1.update_layout(template="simple_white", title=f"{qty} vs frequency at {temp} °C",
                         xaxis_title="Frequency (Hz)", yaxis_title=qty)
        st.plotly_chart(f1, width="stretch")
    with r:
        freq = st.select_slider("Frequency (Hz)", sorted(bds["frequency_Hz"].unique()), 1.0)
        d2 = bds[np.isclose(bds["frequency_Hz"], freq)].sort_values("temperature_C")
        f2 = px.line(d2, x="temperature_C", y=q[qty], color="material", markers=True,
                     log_y=q[qty] != "eps_real", color_discrete_map=MAT_COLOURS, line_dash="material",
                     line_dash_map=MAT_DASH)
        f2.update_layout(template="simple_white", title=f"{qty} vs temperature at {freq:g} Hz",
                         xaxis_title="Temperature (°C)", yaxis_title=qty)
        st.plotly_chart(f2, width="stretch")

    st.subheader("Breakdown strength - Weibull")
    ebd_v = ebd[ebd["material"].isin(materials)]
    wfig = go.Figure()
    wrows = []
    for mat in [m for m in C.MATERIAL_ORDER if m in materials]:
        x = np.sort(ebd_v.loc[ebd_v["material"] == mat, "breakdown_kV_per_mm"].to_numpy())
        F = (np.arange(1, len(x) + 1) - 0.3) / (len(x) + 0.4)
        b, h = weibull_mle(x)
        wrows.append({"material": mat, "n": len(x), "mean": x.mean(), "sd": x.std(ddof=1),
                      "Weibull scale η": h, "Weibull shape β": b})
        wfig.add_trace(go.Scatter(x=x, y=np.log(-np.log(1 - F)), mode="markers", name=f"{mat} data",
                                  marker_color=MAT_COLOURS[mat],
                                  marker_symbol="circle-open" if "25" in mat else "circle"))
        xx = np.linspace(x.min() * 0.9, x.max() * 1.1, 50)
        wfig.add_trace(go.Scatter(x=xx, y=b * np.log(xx / h), mode="lines", name=f"{mat} fit",
                                  line=dict(color=MAT_COLOURS[mat], dash=MAT_DASH[mat])))
    wfig.update_layout(template="simple_white", height=440, xaxis_type="log",
                       xaxis_title="Breakdown strength (kV/mm)", yaxis_title="ln(−ln(1 − F))")
    st.plotly_chart(wfig, width="stretch")
    st.dataframe(pd.DataFrame(wrows).round(2), width="stretch")
    if len(materials) >= 2:
        kw = stats.kruskal(*[ebd_v.loc[ebd_v["material"] == m, "breakdown_kV_per_mm"] for m in materials])
        st.write(f"Kruskal-Wallis across selected materials: H = {kw.statistic:.2f}, p = {kw.pvalue:.4f}")

# ---------------------------------------------------------------- audit
with tabs[6]:
    audit_file = C.TABLE_DIR / "electrical_evidence_audit.csv"
    if audit_file.exists():
        st.dataframe(pd.read_csv(audit_file)[["criterion", "present", "evidence_and_comment"]],
                     width="stretch")
    else:
        st.warning("Run the full pipeline once to generate the audit table.")
    st.markdown("""
**Experiments needed to show electrical self-healing**
- Repeated breakdown at the same site after healing (24 h RT, 75 °C), with MI as control
- Insulation (DC resistance / leakage current, low-frequency BDS) before damage, after damage and during healing
- Actuation strain of a dielectric elastomer actuator before and after breakdown + healing
""")

# ---------------------------------------------------------------- electrical healing (measured data only)
with tabs[7]:
    import tempfile
    import electrical_healing as EH
    st.subheader("Electrical self-healing: upload your data")
    st.write("Upload a CSV of measured electrical-healing data to get the graphs. Two formats are accepted:")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**1. Raw measurements**: pristine / damaged / healed values per specimen and site "
                    "(breakdown in kV/mm, resistance in ohm).")
        st.download_button("Download raw-measurement template", (EH.DATA_DIR / "TEMPLATE_electrical_healing.csv").read_bytes(),
                           "TEMPLATE_electrical_healing.csv", mime="text/csv")
    with t2:
        st.markdown("**2. Recovery table**: one row per healed measurement with its recovery % "
                    "(source_id, material, measure, damage, healing_time_h, healing_temp_C, cycle, recovery_pct).")
        st.download_button("Download recovery-table template", (EH.DATA_DIR / "TEMPLATE_recovery_table.csv").read_bytes(),
                           "TEMPLATE_recovery_table.csv", mime="text/csv")
    with st.expander("Format rules and experiment protocol"):
        st.markdown((EH.DATA_DIR / "README.md").read_text(encoding="utf-8"))
        st.markdown((EH.DATA_DIR / "PROTOCOL.md").read_text(encoding="utf-8"))
    up = st.file_uploader("Upload electrical-healing CSV", type="csv", key="eh_upload")
    if up is not None:
        try:
            st.session_state["eh_df"] = pd.read_csv(up)
            st.session_state["eh_name"] = up.name
        except Exception as err:  # unreadable file
            st.error(f"Could not read the file: {err}")
    df_up = st.session_state.get("eh_df")
    if df_up is None:
        st.info("No file uploaded yet.")
    else:
        st.caption(f"File: {st.session_state.get('eh_name')}  |  {len(df_up)} rows")
        if "recovery_pct" in df_up.columns:
            try:
                import quantum_electrical as QE
                T = QE.recovery_table_from_upload(df_up)
            except Exception as err:
                st.error(f"File rejected: {err}")
            else:
                L = df_up.loc[df_up["recovery_pct"].notna()].copy()
                gcol = "source_id" if "source_id" in L.columns else "specimen_id"
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Recovery values", len(L))
                k2.metric("Sources / specimens", L[gcol].nunique())
                k3.metric("Median recovery", f"{L.recovery_pct.median():.0f} %")
                k4.metric(">= 80 % recovery", f"{(L.recovery_pct >= 80).sum()} of {len(L)}")
                L["condition"] = (L.healing_time_h.map(lambda h: f"{h*3600:.0f} s" if h < 1/60 else
                                                       (f"{h*60:.0f} min" if h < 1 else f"{h:g} h"))
                                  + " at " + L.healing_temp_C.map(lambda t: f"{t:g} °C") + ", cycle " + L.cycle.astype(str))
                L["label"] = L[gcol].astype(str) + " | " + L["material"].astype(str)
                cmap = {"conductivity": "#2a78d6", "current": "#7b4fd6", "resistance": "#1b9e77", "breakdown": "#eb6834"}
                f1 = px.strip(L.sort_values("recovery_pct"), x="recovery_pct", y="label", color="measure",
                              hover_data=["condition", "damage"], color_discrete_map=cmap,
                              labels={"recovery_pct": "electrical recovery after healing (% of original)", "label": ""},
                              title="Recovery of every measurement")
                f1.add_vline(x=80, line_dash="dash", line_color="#8a8a84", annotation_text="80 %")
                f1.update_traces(marker=dict(size=11))
                f1.update_layout(height=max(380, 28 * L.label.nunique()), plot_bgcolor="white")
                st.plotly_chart(f1, width="stretch")
                g1, g2 = st.columns(2)
                with g1:
                    f2 = px.scatter(L, x="healing_time_h", y="recovery_pct", color="measure", log_x=True,
                                    hover_data=[gcol, "healing_temp_C"], color_discrete_map=cmap,
                                    labels={"healing_time_h": "healing time (h, log scale)", "recovery_pct": "recovery (%)"},
                                    title="Recovery vs healing time")
                    f2.update_traces(marker=dict(size=10)); f2.update_layout(plot_bgcolor="white")
                    st.plotly_chart(f2, width="stretch")
                with g2:
                    f3 = px.box(L, x="measure", y="recovery_pct", color="measure", points="all", color_discrete_map=cmap,
                                labels={"recovery_pct": "recovery (%)", "measure": ""}, title="Recovery by measured property")
                    f3.update_layout(plot_bgcolor="white", showlegend=False)
                    st.plotly_chart(f3, width="stretch")
                with st.expander("Data table"):
                    st.dataframe(L.drop(columns=["label"]), width="stretch")
                st.success("Now open the **Quantum electrical recovery** tab to compare classical and quantum SVMs on this file.")
        else:
            try:
                tmp = Path(tempfile.mkdtemp())
                res_up = EH.analyse(df_up, tmp / "tables", tmp / "figures")
            except EH.HealingDataError as err:
                st.error(f"File rejected: {err}")
            else:
                st.write("Breakdown healing efficiency (cycle 1)")
                st.dataframe(res_up["summary"][res_up["summary"]["cycle"] == 1], width="stretch")
                if len(res_up["tests"]):
                    st.write("Statistical tests")
                    st.dataframe(res_up["tests"], width="stretch")
                for f in sorted((tmp / "figures").glob("*.png")):
                    st.image(str(f), width="stretch")
                st.success("Now open the **Quantum electrical recovery** tab to compare classical and quantum SVMs on this file.")

# ---------------------------------------------------------------- sample map editor
with tabs[8]:
    st.write("Edit a test's condition or whether it counts in group statistics. Results in every tab "
             "update immediately. 'Save' writes the change to Dataset/Metadata/mechanical_sample_map.csv "
             "(a backup of the old file is kept); the raw data are never modified.")
    edited = st.data_editor(
        smap, width="stretch", height=520, key="editor",
        disabled=[c for c in smap.columns if c not in ("condition", "include_in_group_stats", "note")],
        column_config={"condition": st.column_config.SelectboxColumn("condition", options=CONDITIONS),
                       "include_in_group_stats": st.column_config.CheckboxColumn("include_in_group_stats")})
    if not edited.equals(smap):
        st.session_state.smap = edited
        st.rerun()
    c1, c2 = st.columns(2)
    if c1.button("Save sample map to file"):
        backup = C.MECH_MAP.with_suffix(".backup.csv")
        if not backup.exists():
            backup.write_bytes(C.MECH_MAP.read_bytes())
        st.session_state.smap.to_csv(C.MECH_MAP, index=False)
        st.session_state.smap_sig = signature([C.MECH_MAP])
        st.success(f"Saved. Original kept as {backup.name}. Press 'Run full pipeline' to update the report.")
    if c2.button("Discard unsaved edits"):
        st.session_state.pop("smap", None)
        st.rerun()

# ---------------------------------------------------------------- report
with tabs[9]:
    figs = sorted(C.FIG_DIR.glob("*.png"))
    if figs:
        f = st.selectbox("Saved figure", figs, format_func=lambda p: p.name)
        st.image(str(f), width="stretch")

# ---------------------------------------------------------------- quantum ML
with tabs[10]:
    st.subheader("Exploratory quantum machine learning")
    st.write("A quantum-kernel SVM classifies each tensile test by network type. Each test (max. stress, strain "
             "at break, log toughness) is encoded in a 3-qubit IQP feature map; the overlap of two quantum states "
             "is the SVM kernel. States are computed exactly on PennyLane's simulator, so no quantum hardware is used. "
             "The model is benchmarked against classical models with leave-one-out validation and a permutation test.")
    qres = C.TABLE_DIR / "qml_results.csv"
    if st.button("Re-run quantum analysis (1-2 minutes)"):
        with st.spinner("Simulating quantum kernels and permutation tests..."):
            proc = subprocess.run([sys.executable, str(ROOT / "src" / "quantum_ml.py")], cwd=ROOT,
                                  capture_output=True, text=True)
        if proc.returncode == 0:
            st.success("Quantum analysis updated.")
        else:
            st.error("Quantum analysis failed (is pennylane installed?)")
            st.code((proc.stdout + proc.stderr)[-2000:], language="text")
    if qres.exists():
        q = pd.read_csv(qres)
        st.dataframe(q, width="stretch")
        best = q.loc[q.groupby("task")["balanced_accuracy"].idxmax()][["task", "model", "balanced_accuracy"]]
        st.info("Best model per task: " + "; ".join(f"{r.task}: {r.model} ({r.balanced_accuracy:.2f})"
                                                     for r in best.itertuples())
                + ". With 22 tests, no quantum advantage is expected; the quantum kernel is shown as a method.")
        for f in ("qml_01_model_comparison.png", "qml_02_quantum_kernel.png", "qml_03_feature_map_circuit.png"):
            if (C.FIG_DIR / f).exists():
                st.image(str(C.FIG_DIR / f), width="stretch")
    else:
        st.warning("No quantum results yet - press the button above or run python main.py.")

# ---------------------------------------------------- quantum electrical recovery
with tabs[11]:
    import tempfile
    st.subheader("Quantum vs classical SVM for predicting electrical recovery")
    st.write("Baseline: classical SVM/SVR (RBF kernel). Research experiment: SVM/SVR with a Qiskit quantum kernel "
             "k(x,x') = |<0|U(x)^dagger U(x')|0>|^2 (5-qubit ZZ feature map, exact state-vector simulation, no hardware). "
             "Targets are electrical recovery only. All models use identical grouped folds. "
             "Mathematics: docs/QUANTUM_ELECTRICAL_METHODS.md.")
    df_q = st.session_state.get("eh_df")
    if df_q is None:
        st.info("Upload a CSV on the **Electrical healing** tab first; it is used here automatically.")
    else:
        st.caption(f"Using: {st.session_state.get('eh_name')}  ({len(df_q)} rows)")
        if st.button("Run classical vs quantum comparison", key="qel_run"):
            tmp = Path(tempfile.mkdtemp(prefix="qel_"))
            inp = tmp / "upload.csv"
            df_q.to_csv(inp, index=False)
            with st.spinner("Simulating quantum kernels (separate process)..."):
                proc = subprocess.run([sys.executable, str(ROOT / "src" / "quantum_electrical.py"),
                                       "--input", str(inp), "--out", str(tmp)], cwd=ROOT, capture_output=True, text=True)
            if proc.returncode != 0:
                st.error("The comparison failed. Is qiskit installed (pip install -r requirements.txt)? Details:")
                st.code((proc.stdout + proc.stderr)[-2500:], language="text")
            else:
                out = {"status": pd.read_csv(tmp / "qel_status.csv"), "readiness": pd.read_csv(tmp / "qel_readiness.csv")}
                if (tmp / "qel_results.csv").exists():
                    out["results"] = pd.read_csv(tmp / "qel_results.csv")
                st.session_state["qel_out"] = (out, tmp)
        if "qel_out" in st.session_state:
            out, tmp = st.session_state["qel_out"]
            st.dataframe(out["status"], width="stretch")
            if "results" not in out:
                st.warning("Not enough data for the models. The table shows which minimum data rule is not met.")
                st.dataframe(out["readiness"], width="stretch")
            else:
                st.markdown("**Metrics** (regression: MAE, RMSE; classification: accuracy, precision, recall, F1)")
                st.dataframe(out["results"].round(3), width="stretch")
                for name, label in (("qel_comparison.csv", "Quantum vs classical (paired test)"),
                                    ("qel_cost.csv", "Computational cost (s)")):
                    if (tmp / name).exists():
                        st.markdown(f"**{label}**")
                        st.dataframe(pd.read_csv(tmp / name), width="stretch")
                st.caption("The quantum kernel is simulated exactly on a classical computer, so no result here can "
                           "show quantum advantage; a significant difference means only 'better on this dataset'.")
                for f in ("qel_01_model_comparison.png", "qel_02_kernel_matrices.png", "qel_03_regression_predictions.png"):
                    if (tmp / f).exists():
                        st.image(str(tmp / f), width="stretch")
    st.divider()
    st.markdown("**Quantum circuit used**")
    rf = C.TABLE_DIR / "qel_circuit_resources.csv"
    if rf.exists():
        st.dataframe(pd.read_csv(rf), width="stretch")
    if (C.FIG_DIR / "qel_04_feature_map_circuit.png").exists():
        st.image(str(C.FIG_DIR / "qel_04_feature_map_circuit.png"), width="stretch")
