"""Step 6c - Quantum vs classical SVM for predicting ELECTRICAL recovery.

Research question
    From the healing conditions of an electrical measurement (network chemistry,
    precursor chain length, healing time, healing temperature, healing cycle),
    can a model predict how much of the electrical property was recovered?
    A classical SVM is the baseline; a quantum-kernel SVM (Qiskit) is an
    additional research experiment.

Data (measured only)
    Dataset/Electrical_Healing/electrical_healing_measurements.csv, validated by
    electrical_healing.validate(). Targets are ELECTRICAL recovery only:
      * breakdown   : recovery % = E_healed / E_pristine x 100 (same specimen and site)
      * resistance  : recovery % = 100 x (log R_healed - log R_damaged) / (log R_pristine - log R_damaged)
    Mechanical (tensile) and chemical (FTIR) measurements are never used as targets.
    If the file is missing, or fails the readiness rules below, nothing is
    trained and the missing requirement is written to Results/Tables.

Tasks (per electrical measure)
    Regression     : target = recovery %                -> MAE, RMSE (and R^2)
    Classification : target = recovered (>= RECOVERY_THRESHOLD_PCT)
                                                         -> accuracy, precision, recall, F1

Models (all on IDENTICAL folds)
    Classical baseline : SVC / SVR with RBF kernel
    Quantum experiment : SVC / SVR with the Qiskit fidelity quantum kernel
                         k(x, x') = |<0| U(x)^dagger U(x') |0>|^2, U = ZZ feature map
    Reference          : majority class / training-mean predictor

Validation
    Outer: grouped K-fold by specimen (StratifiedGroupKFold for classification),
           so no specimen is in both training and test data.
    Inner: on each training fold only, a 3-fold grouped search picks the RBF gamma
           and the quantum-kernel bandwidth from fixed grids of equal size (4 values
           each). C = 1 and epsilon = 0.1 (standardised target) are fixed.
    Paired comparison of quantum vs classical on the same test predictions:
           exact McNemar test (classification), Wilcoxon signed-rank on absolute
           errors (regression).

Claims policy (fixed before any data exist)
    The quantum kernel is computed by exact classical simulation of the state
    vector, so this experiment cannot demonstrate a computational quantum
    advantage under any outcome. At most, if the quantum model is better with
    paired p < 0.05, the report says it "performed better on this dataset".
"""
from __future__ import annotations

import time
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC, SVR

import config as C
import electrical_healing as EH

log = C.get_logger("quantum_electrical")

try:
    from qiskit import transpile
    from qiskit_machine_learning.kernels import FidelityStatevectorKernel
    try:
        from qiskit.circuit.library import zz_feature_map as _zz

        def make_feature_map(n: int, reps: int = 2):
            return _zz(feature_dimension=n, reps=reps, entanglement="linear")
    except ImportError:  # Qiskit < 2.1
        from qiskit.circuit.library import ZZFeatureMap

        def make_feature_map(n: int, reps: int = 2):
            return ZZFeatureMap(feature_dimension=n, reps=reps, entanglement="linear")
    HAVE_QISKIT = True
except ImportError:  # pragma: no cover
    HAVE_QISKIT = False

# --------------------------------------------------------------- fixed settings
SEED = 20261125
RECOVERY_THRESHOLD_PCT = 80.0        # "recovered" class; set before any data exist
REPS = 2                             # ZZ feature-map repetitions
C_SVM = 1.0
EPS_SVR = 0.1                        # on the standardised target
GAMMA_GRID = [0.03, 0.1, 0.3, 1.0]   # classical RBF, features in [0, pi]
BANDWIDTH_GRID = [0.1, 0.25, 0.5, 1.0]  # quantum: x -> bandwidth * x  (Shaydulin & Wild 2022)
MAX_FOLDS = 5
FEATURES = ["chem_MA", "log10_kDa", "log1p_healing_time_h", "healing_temp_C", "cycle"]
FEATURE_LABELS = {"chem_MA": "chemistry (MA=1)", "log10_kDa": "log10 chain length",
                  "log1p_healing_time_h": "log(1+healing time)", "healing_temp_C": "healing temperature",
                  "cycle": "healing cycle"}

# Readiness rules (minimum data before any model is trained)
MIN_OBS = 30
MIN_SPECIMENS = 6
MIN_MATERIALS = 2
MIN_PER_CLASS = 8
MIN_SPECIMENS_PER_CLASS = 3

MEASURES = {"breakdown": "Breakdown-strength recovery", "resistance": "Insulation-resistance recovery",
            "table": "Electrical recovery (uploaded recovery table)"}
RAW_MEASURES = ("breakdown", "resistance")

# Recovery-table format (one row per healed measurement with its recovery %), e.g. values compiled from papers
TABLE_COLUMNS = ["material", "measure", "damage", "healing_time_h", "healing_temp_C", "cycle", "recovery_pct"]
LIT_FEATURES = ["measure_breakdown", "damage_electrical", "log1p_healing_time_h", "healing_temp_C", "cycle"]
FEATURE_LABELS.update({"measure_breakdown": "measure (breakdown=1)", "damage_electrical": "damage (electrical=1)"})


# ======================================================================= data
def recovery_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per healed electrical measurement with its recovery % and features."""
    df = EH.validate(df)
    rows = []
    for tt in ("breakdown", "resistance"):
        d = df[df["test_type"] == tt]
        for (spec, site), g in d.groupby(["specimen_id", "site_id"]):
            p = g[g["state"] == "pristine"]["value"]
            if p.empty:
                continue
            if tt == "resistance":
                dmg = g[g["state"] == "damaged"]["value"]
                if dmg.empty:
                    continue
                lp, ld = np.log10(p.iloc[0]), np.log10(dmg.iloc[0])
                if lp == ld:
                    continue
            for _, r in g[g["state"] == "healed"].iterrows():
                rec = (100 * r["value"] / p.iloc[0] if tt == "breakdown"
                       else 100 * (np.log10(r["value"]) - ld) / (lp - ld))
                rows.append(dict(measure=tt, specimen_id=spec, site_id=site, material=r["material"],
                                 cycle=int(r["cycle"]), healing_time_h=float(r["healing_time_h"]),
                                 healing_temp_C=float(r["healing_temp_C"]), recovery_pct=rec))
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["chem_MA"] = t["material"].str.startswith("MA").astype(float)
    t["log10_kDa"] = np.log10(t["material"].str.extract(r"(\d+)")[0].astype(float))
    t["log1p_healing_time_h"] = np.log1p(t["healing_time_h"])
    t["recovered"] = (t["recovery_pct"] >= RECOVERY_THRESHOLD_PCT).astype(int)
    return t


def readiness(t: pd.DataFrame, measure: str, features: list[str] = FEATURES) -> pd.DataFrame:
    """Check the fixed minimum-data rules for one electrical measure."""
    d = t[t["measure"] == measure] if len(t) else t
    n = len(d)
    spec = d["specimen_id"].nunique() if n else 0
    mats = d["material"].nunique() if n else 0
    varying = [f for f in features if n and d[f].nunique() > 1]
    rows = [("Healed measurements with a matching pristine reference", f">= {MIN_OBS}", n, n >= MIN_OBS, "both"),
            ("Distinct specimens (for grouped cross-validation)", f">= {MIN_SPECIMENS}", spec, spec >= MIN_SPECIMENS, "both"),
            ("Networks (materials)", f">= {MIN_MATERIALS}", mats, mats >= MIN_MATERIALS, "both"),
            ("Features that vary", ">= 1", len(varying), len(varying) >= 1, "both")]
    for cls, name in ((1, f"recovered (>= {RECOVERY_THRESHOLD_PCT:g} %)"), (0, f"not recovered (< {RECOVERY_THRESHOLD_PCT:g} %)")):
        k = int((d["recovered"] == cls).sum()) if n else 0
        ks = d.loc[d["recovered"] == cls, "specimen_id"].nunique() if n else 0
        rows.append((f"Class '{name}': observations", f">= {MIN_PER_CLASS}", k, k >= MIN_PER_CLASS, "classification"))
        rows.append((f"Class '{name}': specimens", f">= {MIN_SPECIMENS_PER_CLASS}", ks, ks >= MIN_SPECIMENS_PER_CLASS, "classification"))
    out = pd.DataFrame(rows, columns=["requirement", "needed", "found", "met", "applies_to"])
    out.insert(0, "measure", measure)
    return out


# ================================================================== kernels
def quantum_kernel(XA: np.ndarray, XB: np.ndarray | None = None, reps: int = REPS) -> np.ndarray:
    """Fidelity kernel |<psi(a)|psi(b)>|^2 with the ZZ feature map, exact state-vector simulation."""
    k = FidelityStatevectorKernel(feature_map=make_feature_map(XA.shape[1], reps))
    return k.evaluate(XA) if XB is None else k.evaluate(XA, XB)


def rbf_kernel(XA: np.ndarray, XB: np.ndarray, gamma: float) -> np.ndarray:
    d2 = ((XA[:, None, :] - XB[None, :, :]) ** 2).sum(-1)
    return np.exp(-gamma * d2)


@dataclass
class FoldKernels:
    train: np.ndarray
    test: np.ndarray


def _fit_predict(K: FoldKernels, y_tr: np.ndarray, task: str) -> np.ndarray:
    if task == "classification":
        m = SVC(kernel="precomputed", C=C_SVM, class_weight="balanced").fit(K.train, y_tr)
        return m.predict(K.test)
    mu, sd = y_tr.mean(), y_tr.std() or 1.0
    m = SVR(kernel="precomputed", C=C_SVM, epsilon=EPS_SVR).fit(K.train, (y_tr - mu) / sd)
    return m.predict(K.test) * sd + mu


def _score(y, p, task):
    if task == "classification":
        return f1_score(y, p, zero_division=0)
    return -mean_absolute_error(y, p)


def _inner_select(Ks: dict, y: np.ndarray, groups: np.ndarray, task: str):
    """Pick the grid value with the best inner-CV score (training fold only)."""
    n_in = min(3, len(np.unique(groups)))
    cv = GroupKFold(n_splits=n_in)
    best, best_s = None, -np.inf
    for val, K in Ks.items():
        s = []
        for a, b in cv.split(K, y, groups):
            if task == "classification" and len(np.unique(y[a])) < 2:
                continue
            p = _fit_predict(FoldKernels(K[np.ix_(a, a)], K[np.ix_(b, a)]), y[a], task)
            s.append(_score(y[b], p, task))
        m = np.mean(s) if s else -np.inf
        if m > best_s:
            best, best_s = val, m
    return best


# ================================================================ experiment
def folds_for(d: pd.DataFrame, task: str):
    groups = d["specimen_id"].to_numpy()
    k = min(MAX_FOLDS, len(np.unique(groups)))
    if task == "classification":
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
        return list(cv.split(d, d["recovered"], groups))
    return list(GroupKFold(n_splits=k).split(d, d["recovery_pct"], groups))


def run_task(d: pd.DataFrame, measure: str, task: str, features: list[str] = FEATURES) -> dict:
    feats = [f for f in features if d[f].nunique() > 1]
    X = d[feats].to_numpy(float)
    y = (d["recovered"] if task == "classification" else d["recovery_pct"]).to_numpy()
    groups = d["specimen_id"].to_numpy()
    folds = folds_for(d, task)
    preds = {m: np.full(len(y), np.nan) for m in ("Classical SVM (RBF)", "Quantum-kernel SVM (Qiskit)", "Reference")}
    chosen, cost = [], {"quantum_kernel_s": 0.0, "classical_kernel_s": 0.0, "kernel_entries": 0}
    for i, (tr, te) in enumerate(folds):
        sc = MinMaxScaler((0, np.pi)).fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), np.clip(sc.transform(X[te]), 0, np.pi)
        # classical
        t0 = time.perf_counter()
        Kc = {g: rbf_kernel(Xtr, Xtr, g) for g in GAMMA_GRID}
        g = _inner_select(Kc, y[tr], groups[tr], task)
        preds["Classical SVM (RBF)"][te] = _fit_predict(FoldKernels(Kc[g], rbf_kernel(Xte, Xtr, g)), y[tr], task)
        cost["classical_kernel_s"] += time.perf_counter() - t0
        # quantum
        t0 = time.perf_counter()
        Kq = {b: quantum_kernel(b * Xtr) for b in BANDWIDTH_GRID}
        b = _inner_select(Kq, y[tr], groups[tr], task)
        preds["Quantum-kernel SVM (Qiskit)"][te] = _fit_predict(
            FoldKernels(Kq[b], quantum_kernel(b * Xte, b * Xtr)), y[tr], task)
        cost["quantum_kernel_s"] += time.perf_counter() - t0
        cost["kernel_entries"] += len(BANDWIDTH_GRID) * len(tr) * (len(tr) - 1) // 2 + len(te) * len(tr)
        # reference
        preds["Reference"][te] = (np.bincount(y[tr].astype(int)).argmax() if task == "classification"
                                  else y[tr].mean())
        chosen.append(dict(measure=measure, task=task, fold=i + 1, n_train=len(tr), n_test=len(te),
                           rbf_gamma=g, quantum_bandwidth=b))
    rows = []
    for m, p in preds.items():
        r = dict(measure=measure, task=task, model=m, n=len(y), n_features=len(feats), n_folds=len(folds))
        if task == "classification":
            r.update(accuracy=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0),
                     recall=recall_score(y, p, zero_division=0), f1=f1_score(y, p, zero_division=0))
        else:
            r.update(MAE=mean_absolute_error(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))), R2=r2_score(y, p))
        rows.append(r)
    q, c = preds["Quantum-kernel SVM (Qiskit)"], preds["Classical SVM (RBF)"]
    if task == "classification":
        b01, b10 = int(((q == y) & (c != y)).sum()), int(((q != y) & (c == y)).sum())
        p = stats.binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
        better = "quantum" if b01 > b10 else "classical" if b10 > b01 else "tie"
        test = f"exact McNemar (quantum-only correct {b01}, classical-only correct {b10})"
    else:
        dq, dc = np.abs(q - y), np.abs(c - y)
        p = stats.wilcoxon(dq, dc).pvalue if np.any(dq != dc) else 1.0
        better = "quantum" if dq.mean() < dc.mean() else "classical" if dc.mean() < dq.mean() else "tie"
        test = "Wilcoxon signed-rank on absolute errors"
    verdict = (f"{better} model performed better on this dataset (p = {p:.3g}); not evidence of quantum advantage"
               if p < 0.05 and better != "tie" else f"no evidence of a difference (p = {p:.3g})")
    comp = dict(measure=measure, task=task, test=test, p_value=p, better=better, verdict=verdict)
    pr = d[["specimen_id", "site_id", "material", "healing_time_h", "healing_temp_C", "cycle"]].copy()
    pr["measure"], pr["task"], pr["y_true"] = measure, task, y
    for m, p_ in preds.items():
        pr[m] = p_
    return dict(results=rows, comparison=comp, folds=chosen, cost=dict(measure=measure, task=task, **cost),
                preds=pr, X=X, y=y, feats=feats, bandwidth=pd.Series([f["quantum_bandwidth"] for f in chosen]).mode()[0],
                gamma=pd.Series([f["rbf_gamma"] for f in chosen]).mode()[0])


# ================================================================== circuit
def circuit_resources(n: int = len(FEATURES), reps: int = REPS) -> dict:
    fm = make_feature_map(n, reps)
    x = np.linspace(0.3, 2.8, n)
    bound = fm.assign_parameters(x)
    kern = bound.compose(make_feature_map(n, reps).assign_parameters(x[::-1]).inverse())
    tf = transpile(bound, basis_gates=["cx", "rz", "sx", "x"], optimization_level=1, seed_transpiler=SEED)
    tk = transpile(kern, basis_gates=["cx", "rz", "sx", "x"], optimization_level=1, seed_transpiler=SEED)
    return dict(qubits=n, reps=reps, parameters=fm.num_parameters,
                feature_map_depth=tf.depth(), feature_map_cx=tf.count_ops().get("cx", 0),
                kernel_circuit_depth=tk.depth(), kernel_circuit_cx=tk.count_ops().get("cx", 0),
                shots_for_pm0p01=int(np.ceil(1 / (4 * 0.01 ** 2))))


def plot_circuit(n: int = len(FEATURES)):
    """Draw one repetition of the ZZ feature map at gate level (H, P, CX); the full map repeats it REPS times."""
    from qiskit import QuantumCircuit, QuantumRegister
    from qiskit.circuit import ParameterVector
    x = ParameterVector("x", n)
    qr = QuantumRegister(n, "q")
    qc = QuantumCircuit(qr)
    qc.h(qr)
    for i in range(n):
        qc.p(2 * x[i], i)
    for i in range(n - 1):
        qc.cx(i, i + 1)
        qc.p(2 * (np.pi - x[i]) * (np.pi - x[i + 1]), i + 1)
        qc.cx(i, i + 1)
    fig = qc.draw("mpl", fold=-1, style={"backgroundcolor": "#FFFFFF"}, scale=0.9)
    fig.set_size_inches(13, 4.4)
    fig.text(0.02, 0.855, "Qubit encoding:  " + "   ".join(f"q{i} = x[{i}] {FEATURE_LABELS[f]}"
                                                     for i, f in enumerate(FEATURES[:n])),
             fontsize=9, color=C.INK)
    fig.suptitle(f"ZZ feature map U(x): one of {REPS} repetitions on {n} qubits",
                 x=0.02, ha="left", fontweight="bold", fontsize=12)
    fig.text(0.02, 0.905, "H on every qubit, phase P(2x_i), then ZZ coupling of neighbours via CX - P(2(pi-x_i)(pi-x_j)) - CX. "
             "Kernel: k(x,x') = |<0|U(x)^dagger U(x')|0>|^2", fontsize=9, color=C.MUTED)
    C.save(fig, "qel_04_feature_map_circuit.png", note=False)


# ================================================================== figures
ELEC_NOTE = "Data: measured electrical-healing file (Dataset/Electrical_Healing)  |  Analysis: Self_Healing_Electronics"


_CTX = {"prefix": "qel", "note": ELEC_NOTE, "group": "specimen"}


def _save(fig, name, y=-0.01):
    name = name.replace("qel_", _CTX["prefix"] + "_", 1)
    fig.text(0.0, y, _CTX["note"], fontsize=7.5, color="#8a8a84", ha="left", va="top", transform=fig.transFigure)
    C.save(fig, name, note=False)


MODEL_COL = {"Classical SVM (RBF)": "#2a78d6", "Quantum-kernel SVM (Qiskit)": "#7b4fd6", "Reference": "#b8b8b8"}


def plot_comparison(res: pd.DataFrame):
    tasks = res[["measure", "task"]].drop_duplicates().to_records(index=False)
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.4 * len(tasks), 4.4), squeeze=False, layout="constrained")
    for ax, (meas, task) in zip(axes[0], tasks):
        r = res[(res.measure == meas) & (res.task == task)].set_index("model")
        mets = ["accuracy", "precision", "recall", "f1"] if task == "classification" else ["MAE", "RMSE"]
        w = 0.8 / len(r)
        for j, (m, row) in enumerate(r.iterrows()):
            xs = np.arange(len(mets)) + (j - (len(r) - 1) / 2) * w
            ax.bar(xs, row[mets].to_numpy(float), w * 0.9, color=MODEL_COL[m], label=m)
            for xx, v in zip(xs, row[mets]):
                ax.text(xx, v, f"{v:.2f}" if task == "classification" else f"{v:.1f}",
                        ha="center", va="bottom", fontsize=7, color=C.INK)
        ax.set_xticks(range(len(mets)), mets)
        ax.set_ylabel("score (higher is better)" if task == "classification" else "error in recovery % points (lower is better)")
        ax.set_title(f"{MEASURES[meas]}: {task}", loc="left", fontsize=10)
    axes[0][0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle(f"Quantum-kernel vs classical SVM on identical {_CTX['group']}-grouped folds", x=0.02, ha="left", fontweight="bold")
    _save(fig, "qel_01_model_comparison.png")


def plot_kernels(runs: list[dict]):
    r = runs[0]
    order = np.argsort(r["y"], kind="stable")
    X = MinMaxScaler((0, np.pi)).fit_transform(r["X"])[order]
    Kq = quantum_kernel(r["bandwidth"] * X)
    Kc = rbf_kernel(X, X, r["gamma"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[1, 1, 1.1]), layout="constrained")
    for ax, K, name in ((axes[0], Kq, f"Quantum kernel (bandwidth {r['bandwidth']:g})"),
                        (axes[1], Kc, f"Classical RBF kernel (gamma {r['gamma']:g})")):
        im = ax.imshow(K, vmin=0, vmax=1, cmap="Blues")
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_xlabel("measurement (sorted by target)")
        ax.set_ylabel("measurement (sorted by target)")
    fig.colorbar(im, ax=axes[1], shrink=0.8, label="k(x, x')")
    iu = np.triu_indices_from(Kq, 1)
    bins = np.linspace(0, 1, 31)
    axes[2].hist(Kc[iu], bins, color=MODEL_COL["Classical SVM (RBF)"], alpha=0.7, label="classical RBF")
    axes[2].hist(Kq[iu], bins, color=MODEL_COL["Quantum-kernel SVM (Qiskit)"], alpha=0.7, label="quantum")
    axes[2].set_xlabel("k(x, x')")
    axes[2].set_ylabel("pairs")
    axes[2].legend(frameon=False)
    fig.suptitle(f"Quantum and classical kernel matrices: {MEASURES[r['preds']['measure'].iloc[0]].lower()}",
                 x=0.02, ha="left", fontweight="bold")
    axes[2].text(0, 1.0, "off-diagonal values piled at 0 would signal kernel concentration",
                 transform=axes[2].transAxes, fontsize=8, color=C.MUTED, va="bottom")
    axes[2].set_title("Off-diagonal kernel values", loc="left", fontsize=10, pad=16)
    _save(fig, "qel_02_kernel_matrices.png")


def plot_regression(runs: list[dict]):
    rr = [r for r in runs if r["preds"]["task"].iloc[0] == "regression"]
    if not rr:
        return
    fig, axes = plt.subplots(1, len(rr), figsize=(5.4 * len(rr), 4.6), squeeze=False, layout="constrained")
    for ax, r in zip(axes[0], rr):
        p = r["preds"]
        ax.scatter(p["y_true"], p["Classical SVM (RBF)"], s=46, facecolor="none", lw=1.4,
                   edgecolor=MODEL_COL["Classical SVM (RBF)"], label="Classical SVM (RBF)")
        ax.scatter(p["y_true"], p["Quantum-kernel SVM (Qiskit)"], s=14, marker="D", lw=0,
                   color=MODEL_COL["Quantum-kernel SVM (Qiskit)"], label="Quantum-kernel SVM (Qiskit)")
        lo, hi = np.nanmin(p["y_true"]), np.nanmax(p["y_true"])
        ax.plot([lo, hi], [lo, hi], color=C.MUTED, lw=1, ls="--")
        ax.set_xlabel("measured recovery (%)")
        ax.set_ylabel("predicted recovery (%)")
        ax.set_title(MEASURES[p["measure"].iloc[0]], loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Cross-validated predictions vs measured electrical recovery", x=0.02, ha="left", fontweight="bold")
    _save(fig, "qel_03_regression_predictions.png")


# ======================================== recovery-table format (uploaded by the user)
def is_recovery_table(df: pd.DataFrame) -> bool:
    return "recovery_pct" in df.columns


def recovery_table_from_upload(L: pd.DataFrame) -> pd.DataFrame:
    """Recovery-table upload -> the layout used by run_task(). Groups = source_id (or specimen_id)."""
    miss = [c for c in TABLE_COLUMNS if c not in L.columns]
    group = "source_id" if "source_id" in L.columns else "specimen_id" if "specimen_id" in L.columns else None
    if miss or group is None:
        raise ValueError(f"Recovery table needs columns {TABLE_COLUMNS} plus source_id or specimen_id; missing "
                         f"{miss + ([] if group else ['source_id/specimen_id'])}")
    L = L.dropna(subset=TABLE_COLUMNS + [group]).copy()
    bad = sorted(set(L["measure"]) - {"conductivity", "current", "resistance", "breakdown"})
    if bad:
        raise ValueError(f"'measure' must be conductivity, current, resistance or breakdown (electrical only); found {bad}")
    t = pd.DataFrame({"measure": "table", "specimen_id": L[group].astype(str), "site_id": np.arange(len(L)),
                      "material": L["material"].astype(str), "cycle": L["cycle"].astype(int),
                      "healing_time_h": L["healing_time_h"].astype(float),
                      "healing_temp_C": L["healing_temp_C"].astype(float),
                      "recovery_pct": L["recovery_pct"].astype(float)})
    t["measure_breakdown"] = (L["measure"] == "breakdown").astype(float).to_numpy()
    t["damage_electrical"] = (L["damage"] == "electrical").astype(float).to_numpy()
    t["log1p_healing_time_h"] = np.log1p(t["healing_time_h"])
    t["recovered"] = (t["recovery_pct"] >= RECOVERY_THRESHOLD_PCT).astype(int)
    return t.reset_index(drop=True)


def analyse_recovery_table(df: pd.DataFrame) -> dict:
    """Quantum vs classical comparison on an uploaded recovery table. Writes to C.TABLE_DIR / C.FIG_DIR."""
    C.apply_plot_style()
    t = recovery_table_from_upload(df)
    ready = readiness(t, "table", LIT_FEATURES)
    ready.to_csv(C.TABLE_DIR / "qel_readiness.csv", index=False)
    base = ready[ready.applies_to == "both"]["met"].all()
    runs, status = [], []
    for task in ("regression", "classification"):
        ok = base and (task == "regression" or ready[ready.applies_to == "classification"]["met"].all())
        if not ok:
            unmet = ready[~ready["met"] & ready["applies_to"].isin(["both", task])]
            status.append(dict(measure="table", task=task, status="not run",
                               reason="; ".join(f"{r.requirement}: found {r.found}, need {r.needed}" for r in unmet.itertuples())))
            continue
        runs.append(run_task(t, "table", task, LIT_FEATURES))
        status.append(dict(measure="table", task=task, status="analysed",
                           reason=f"{len(t)} values from {t.specimen_id.nunique()} groups"))
    pd.DataFrame(status).to_csv(C.TABLE_DIR / "qel_status.csv", index=False)
    out = {"status": pd.DataFrame(status), "readiness": ready}
    if not runs:
        return out
    res = pd.DataFrame([r for x in runs for r in x["results"]])
    res.round(4).to_csv(C.TABLE_DIR / "qel_results.csv", index=False)
    pd.DataFrame([x["comparison"] for x in runs]).to_csv(C.TABLE_DIR / "qel_comparison.csv", index=False)
    pd.DataFrame([x["cost"] for x in runs]).round(3).to_csv(C.TABLE_DIR / "qel_cost.csv", index=False)
    old = dict(_CTX)
    try:
        _CTX.update(group="source", note="Data: uploaded recovery table  |  Analysis: Self_Healing_Electronics")
        plot_comparison(res)
        plot_kernels(runs)
        plot_regression(runs)
    finally:
        _CTX.update(old)
    out["results"] = res
    return out


# ==================================================================== main
def _clear_old():
    for p in list(C.TABLE_DIR.glob("qel_*.csv")) + list(C.FIG_DIR.glob("qel_0[1-3]_*.png")):
        p.unlink()


def analyse(df: pd.DataFrame) -> dict:
    """Run every task whose readiness rules are met. df = measured rows only."""
    C.apply_plot_style()
    t = recovery_table(df)
    ready = pd.concat([readiness(t, m) for m in RAW_MEASURES], ignore_index=True)
    ready.to_csv(C.TABLE_DIR / "qel_readiness.csv", index=False)
    runs, status = [], []
    for meas in RAW_MEASURES:
        rm = ready[ready.measure == meas]
        base = rm[rm.applies_to == "both"]["met"].all()
        for task in ("regression", "classification"):
            ok = base and (task == "regression" or rm[rm.applies_to == "classification"]["met"].all())
            if not ok:
                unmet = rm[~rm["met"] & rm["applies_to"].isin(["both", task])]
                status.append(dict(measure=meas, task=task, status="not run",
                                   reason="; ".join(f"{r.requirement}: found {r.found}, need {r.needed}" for r in unmet.itertuples())))
                continue
            log.info("Quantum electrical: %s %s on %d measurements", meas, task, (t.measure == meas).sum())
            runs.append(run_task(t[t.measure == meas].reset_index(drop=True), meas, task))
            status.append(dict(measure=meas, task=task, status="analysed", reason=f"{(t.measure == meas).sum()} measurements"))
    pd.DataFrame(status).to_csv(C.TABLE_DIR / "qel_status.csv", index=False)
    if not runs:
        return {"status": pd.DataFrame(status), "readiness": ready}
    res = pd.DataFrame([r for x in runs for r in x["results"]])
    res.round(4).to_csv(C.TABLE_DIR / "qel_results.csv", index=False)
    pd.DataFrame([x["comparison"] for x in runs]).to_csv(C.TABLE_DIR / "qel_comparison.csv", index=False)
    pd.DataFrame([f for x in runs for f in x["folds"]]).to_csv(C.TABLE_DIR / "qel_folds.csv", index=False)
    pd.DataFrame([x["cost"] for x in runs]).round(3).to_csv(C.TABLE_DIR / "qel_cost.csv", index=False)
    pd.concat([x["preds"] for x in runs]).to_csv(C.TABLE_DIR / "qel_predictions.csv", index=False)
    plot_comparison(res)
    plot_kernels(runs)
    plot_regression(runs)
    return {"status": pd.DataFrame(status), "readiness": ready, "results": res}


def main() -> dict | None:
    if not HAVE_QISKIT:
        log.warning("qiskit / qiskit-machine-learning not installed - quantum electrical step skipped")
        pd.DataFrame([{"measure": "all", "task": "all", "status": "not run",
                       "reason": "qiskit and qiskit-machine-learning are not installed"}]).to_csv(
            C.TABLE_DIR / "qel_status.csv", index=False)
        return None
    _clear_old()
    C.apply_plot_style()
    pd.DataFrame([circuit_resources()]).to_csv(C.TABLE_DIR / "qel_circuit_resources.csv", index=False)
    plot_circuit()
    if not EH.MEASURED_FILE.exists():
        ready = pd.concat([readiness(pd.DataFrame(), m) for m in RAW_MEASURES], ignore_index=True)
        ready.to_csv(C.TABLE_DIR / "qel_readiness.csv", index=False)
        pd.DataFrame([dict(measure=m, task=t, status="not run",
                           reason="no measured electrical recovery data "
                                  f"({EH.MEASURED_FILE.relative_to(C.PROJECT_ROOT).as_posix()} is absent); "
                                  "nothing was trained and no data were simulated")
                      for m in RAW_MEASURES for t in ("regression", "classification")]).to_csv(
            C.TABLE_DIR / "qel_status.csv", index=False)
        log.info("Quantum electrical: no measured electrical recovery data - models not trained")
        return None
    return analyse(pd.read_csv(EH.MEASURED_FILE))


def run_upload(csv_path: str, out_dir: str) -> int:
    """CLI used by the Streamlit app: analyse an uploaded CSV in a separate process, outputs to out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    C.TABLE_DIR, C.FIG_DIR = out, out
    df = pd.read_csv(csv_path)
    res = analyse_recovery_table(df) if is_recovery_table(df) else analyse(df)
    res["readiness"].to_csv(out / "qel_readiness.csv", index=False)
    if "results" in res:
        res["results"].round(4).to_csv(out / "qel_results.csv", index=False)
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="CSV to analyse (raw measurements or recovery table)")
    ap.add_argument("--out", help="output folder for tables and figures")
    a = ap.parse_args()
    if a.input:
        raise SystemExit(run_upload(a.input, a.out))
    main()
