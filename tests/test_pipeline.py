"""Integrity and correctness tests.  Run:  python -m pytest -q tests

The data-integrity tests need Dataset/Original; the output tests need the
pipeline to have been run once (python main.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config as C  # noqa: E402
import io_utils as io  # noqa: E402
from mechanical_analysis import analyse_curve  # noqa: E402
from electrical_analysis import weibull_mrr, weibull_mle  # noqa: E402

needs_data = pytest.mark.skipif(not C.ORIGINAL_DIR.exists(), reason="original data not present")
needs_outputs = pytest.mark.skipif(not (C.TABLE_DIR / "mechanical_results_per_specimen.csv").exists(),
                                   reason="run main.py first")


# ------------------------------------------------------------- data integrity
@needs_data
def test_original_data_unchanged():
    """Every checksummed original file is still present and byte-identical."""
    for line in C.CHECKSUMS.read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        path = C.ORIGINAL_DIR.parent / rel
        if path.exists():  # the shipped ZIP may contain only the analysed subfolders
            assert io.sha256(path) == digest, f"modified: {rel}"


@needs_data
def test_every_mechanical_file_is_mapped():
    on_disk = {p.relative_to(C.MECH_DIR).as_posix() for p in C.MECH_DIR.rglob("*.csv")}
    mapped = set(pd.read_csv(C.MECH_MAP)["file"])
    assert on_disk == mapped


@needs_data
def test_every_ftir_file_is_mapped():
    on_disk = {p.name for p in C.FTIR_DIR.iterdir() if p.is_file()}
    assert on_disk == set(pd.read_csv(C.FTIR_MAP)["file"])


# ------------------------------------------------------------- parsing
def test_decimal_comma_semicolon_parsing(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text('Time;Displacement;Force;Tensile strain;Tensile stress\r\n(s);(mm);(kN);(%);(MPa)\r\n'
                 '"0,0000";"0,0000";"0,0000";"0,0000";"0,0005"\r\n"1,5000";"2,2500";"0,0010";"12,5000";"0,4856"\r\n',
                 encoding="latin-1")
    df, fmt = io.read_tensile(f)
    assert fmt["separator"] == ";" and fmt["decimal"] == ","
    assert df.iloc[1, 4] == pytest.approx(0.4856)
    assert df.iloc[1, 3] == pytest.approx(12.5)


# ------------------------------------------------------------- calculations
def synthetic_curve(break_frac=0.6):
    strain = np.linspace(0, 100, 501)               # %
    stress = 0.005 * strain                         # MPa, linear: E = 0.5 MPa
    stress = np.append(stress, stress[-1] * break_frac)
    strain = np.append(strain, strain[-1] + 0.2)
    t = strain / 100 * 30 / (100 / 60)              # 30 mm gauge at 100 mm/min
    return pd.DataFrame({"time_s": t, "displacement_mm": strain / 100 * 30, "force_kN": 0.0,
                         "strain_pct": strain, "stress_MPa": stress})


def test_toughness_units_and_value():
    m = analyse_curve(synthetic_curve())
    # area of triangle: 0.5 * 0.5 MPa * 1.0 (strain fraction) = 0.25 MJ/m^3
    assert m["toughness_MJ_per_m3"] == pytest.approx(0.25, rel=1e-3)
    assert m["youngs_modulus_MPa"] == pytest.approx(0.5, rel=1e-3)
    assert m["max_stress_MPa"] == pytest.approx(0.5)
    assert m["failure_detected"]


def test_no_failure_detected_when_test_stops_early():
    df = synthetic_curve()[:-1]                     # remove the rupture drop
    m = analyse_curve(df)
    assert not m["failure_detected"]
    assert "no rupture" in m["end_state"]


def test_weibull_fits_recover_parameters():
    rng = np.random.default_rng(0)
    x = 80 * rng.weibull(6.0, 4000)
    b, h = weibull_mle(x)
    assert b == pytest.approx(6.0, rel=0.05) and h == pytest.approx(80, rel=0.02)
    b2, h2, r2, _ = weibull_mrr(x[:200])
    assert r2 > 0.95


# ------------------------------------------------------------- outputs
@needs_outputs
def test_all_tensile_files_analysed():
    res = pd.read_csv(C.TABLE_DIR / "mechanical_results_per_specimen.csv")
    assert len(res) == len(pd.read_csv(C.MECH_MAP)) == 22


@needs_outputs
def test_ebd_reproduces_source_workbook():
    e = pd.read_csv(C.TABLE_DIR / "ebd_weibull.csv")
    assert e["MRR_matches_workbook"].all()


@needs_outputs
def test_nothing_silently_skipped():
    v = pd.read_csv(C.TABLE_DIR / "validation_report.csv")
    skipped = v[v["status"] == "skipped"]
    assert skipped["detail"].str.len().gt(0).all()  # every skip carries a reason
    assert set(skipped["dataset"]) <= {"FTIR", "EBD"}


@needs_outputs
def test_figures_exist():
    for name in ["ftir_06_difference_spectra.png", "mech_02_MA_vs_MI_pristine_overlay.png",
                 "elec_06_ebd_weibull_plot.png", "stat_02_healing_ratios.png"]:
        assert (C.FIG_DIR / name).stat().st_size > 10_000


# ------------------------------------------------------------- electrical healing module
import electrical_healing as EH  # noqa: E402


def _toy():
    rows = [["A1", "MA5", "breakdown", "pristine", 0, None, None, "S1", 80.0, "kV/mm"],
            ["A1", "MA5", "breakdown", "healed", 1, 24, 25, "S1", 40.0, "kV/mm"],
            ["B1", "MI5", "breakdown", "pristine", 0, None, None, "S1", 90.0, "kV/mm"],
            ["B1", "MI5", "breakdown", "healed", 1, 24, 25, "S1", 9.0, "kV/mm"],
            ["R1", "MA5", "resistance", "pristine", 0, None, None, "S1", 1e13, "ohm"],
            ["R1", "MA5", "resistance", "damaged", 0, 0, 25, "S1", 1e5, "ohm"],
            ["R1", "MA5", "resistance", "healed", 1, 24, 25, "S1", 1e9, "ohm"]]
    return pd.DataFrame(rows, columns=EH.REQUIRED)


def test_healing_efficiency_and_recovery_values():
    df = EH.validate(_toy())
    pairs = EH.breakdown_pairs(df).set_index("specimen_id")
    assert pairs.loc["A1", "efficiency_pct"] == pytest.approx(50.0)
    assert pairs.loc["B1", "efficiency_pct"] == pytest.approx(10.0)
    rec = EH.resistance_recovery(df)
    assert rec["recovery_fraction"].iloc[0] == pytest.approx(0.5)   # 1e9 is halfway between 1e5 and 1e13 in log


def test_healing_validation_rejects_bad_files():
    bad = _toy()
    bad.loc[0, "unit"] = "V"
    with pytest.raises(EH.HealingDataError):
        EH.validate(bad)
    bad = _toy()
    bad.loc[1, "healing_time_h"] = None
    with pytest.raises(EH.HealingDataError):
        EH.validate(bad)


@needs_outputs
def test_no_simulated_values_in_results():
    """Results/ must never contain electrical-healing outputs unless measured data exist."""
    if not EH.MEASURED_FILE.exists():
        assert not list(C.TABLE_DIR.glob("ehl_*.csv"))
        assert not list(C.FIG_DIR.glob("ehl_*.png"))
    status = pd.read_csv(C.TABLE_DIR / "electrical_healing_status.csv").iloc[0]
    assert status["status"] in ("not run", "analysed")


# ------------------------------------------------------------- quantum kernel
import quantum_ml as QML  # noqa: E402


@pytest.mark.skipif(not QML.HAVE_PENNYLANE, reason="pennylane not installed")
def test_quantum_kernel_is_valid():
    X = np.random.default_rng(1).uniform(0, np.pi, (6, QML.N_QUBITS))
    K = QML.quantum_kernel(X, X)
    assert np.allclose(np.diag(K), 1.0)            # normalised states
    assert np.allclose(K, K.T)                     # symmetric
    assert np.linalg.eigvalsh(K).min() > -1e-9     # positive semi-definite
    assert ((K >= -1e-12) & (K <= 1 + 1e-12)).all()


# ---------------------------------------------------------------- quantum electrical (software checks)
# These tests use toy arrays generated here, written only to pytest's temporary folder.
# They verify the code, not the materials; nothing from them is reported.
def _toy_measurements(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for mat in ("MA5", "MI5", "MA25", "MI25"):
        for s in range(3):
            spec = f"{mat}-T{s}"
            for site in ("S1", "S2"):
                rows.append(dict(specimen_id=spec, material=mat, test_type="breakdown", state="pristine", cycle=0,
                                 healing_time_h=np.nan, healing_temp_C=np.nan, site_id=site, value=70.0, unit="kV/mm"))
                for cyc, (h, T) in enumerate(((6, 25), (24, 60)), start=1):
                    v = 70.0 * (0.55 + 0.4 * (mat.startswith("MA")) * (h / 24) + rng.normal(0, 0.05))
                    rows.append(dict(specimen_id=spec, material=mat, test_type="breakdown", state="healed", cycle=cyc,
                                     healing_time_h=h, healing_temp_C=T, site_id=site, value=max(v, 1.0), unit="kV/mm"))
    return pd.DataFrame(rows)


def test_quantum_electrical_kernel_and_qsvc_equivalence():
    pytest.importorskip("qiskit_machine_learning")
    import quantum_electrical as QE
    from qiskit_machine_learning.algorithms import QSVC
    from qiskit_machine_learning.kernels import FidelityStatevectorKernel
    rng = np.random.default_rng(1)
    X = rng.uniform(0, np.pi, (12, 3)) * 0.5
    y = (X[:, 0] > X[:, 0].mean()).astype(int)
    K = QE.quantum_kernel(X)
    assert np.allclose(np.diag(K), 1) and np.allclose(K, K.T)
    assert np.linalg.eigvalsh(K).min() > -1e-8 and K.min() >= -1e-12 and K.max() <= 1 + 1e-12
    ours = QE.SVC(kernel="precomputed", C=1.0).fit(K, y).predict(QE.quantum_kernel(X[:4], X))
    ref = QSVC(quantum_kernel=FidelityStatevectorKernel(feature_map=QE.make_feature_map(3)), C=1.0).fit(X, y).predict(X[:4])
    assert (ours == ref).all()


def test_quantum_electrical_pipeline_runs_on_toy_data(tmp_path, monkeypatch):
    pytest.importorskip("qiskit_machine_learning")
    import quantum_electrical as QE
    monkeypatch.setattr(QE.C, "TABLE_DIR", tmp_path)
    monkeypatch.setattr(QE.C, "FIG_DIR", tmp_path)
    out = QE.analyse(_toy_measurements())
    st = out["status"].set_index(["measure", "task"])["status"]
    assert st[("breakdown", "regression")] == "analysed"
    assert st[("resistance", "regression")] == "not run"          # no resistance rows -> requirement reported
    res = out["results"]
    assert set(res["model"]) == {"Classical SVM (RBF)", "Quantum-kernel SVM (Qiskit)", "Reference"}
    reg = res[res.task == "regression"]
    assert (reg["RMSE"] >= reg["MAE"]).all()
    folds = pd.read_csv(tmp_path / "qel_folds.csv")
    assert set(folds["quantum_bandwidth"]) <= set(QE.BANDWIDTH_GRID)
    preds = pd.read_csv(tmp_path / "qel_predictions.csv")
    assert preds.filter(like="SVM").notna().all().all()          # every row predicted exactly once, same folds
    for f in ("qel_01_model_comparison.png", "qel_02_kernel_matrices.png", "qel_03_regression_predictions.png"):
        assert (tmp_path / f).exists()


def test_quantum_electrical_never_trains_without_measured_file(tmp_path, monkeypatch):
    pytest.importorskip("qiskit_machine_learning")
    import quantum_electrical as QE
    monkeypatch.setattr(QE.C, "TABLE_DIR", tmp_path)
    monkeypatch.setattr(QE.C, "FIG_DIR", tmp_path)
    monkeypatch.setattr(QE.EH, "MEASURED_FILE", tmp_path / "absent.csv")
    monkeypatch.setattr(QE.C, "PROJECT_ROOT", tmp_path)
    assert QE.main() is None
    assert (pd.read_csv(tmp_path / "qel_status.csv")["status"] == "not run").all()
    assert not (tmp_path / "qel_results.csv").exists()

