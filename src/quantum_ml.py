"""Step 6b - Exploratory quantum machine learning (quantum-kernel SVM).

Question: can the tensile behaviour of a test tell which network it came from?
    Task A  chemistry      MA vs MI
    Task B  chain length   5 kDa vs 25 kDa

Method
    Features (per tensile test): max. stress, strain at break, log10 toughness.
    Encoding: IQP / ZZ feature map (Havlicek et al., Nature 2019) on 3 qubits,
        2 repetitions, features min-max scaled to [0, pi] on the training fold.
    Quantum kernel: k(x, x') = |<psi(x)|psi(x')>|^2, computed on PennyLane's
        exact state-vector simulator (default.qubit) - no quantum hardware.
    Classifier: support vector machine with the precomputed quantum kernel.
    Benchmarks: SVM with classical RBF kernel, logistic regression, majority class.
    Validation: leave-one-out cross-validation; balanced accuracy (classes are
        unbalanced); permutation test (500 label shuffles) for each model.
    All settings are fixed in advance (C = 1, 2 repetitions, [0, pi]) and never
    tuned on the data, so the comparison is not biased towards any model.

Honest scope: 22 tests is far too few for any quantum advantage to be shown or
expected. This step demonstrates the technique and tests it against classical
baselines; it is not evidence about the materials beyond what the tensile data
already show.

Outputs
    Results/Tables/qml_results.csv, qml_predictions.csv, qml_status.csv
    Results/Figures/qml_01_model_comparison.png, qml_02_quantum_kernel.png,
                    qml_03_feature_map_circuit.png
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

import config as C

log = C.get_logger("quantum_ml")

FEATURES = ["max_stress_MPa", "strain_at_break_pct", "log10_toughness"]
N_QUBITS = len(FEATURES)
N_REPEAT = 2
N_PERMUTATIONS = 500
SEED = 20261125
TASKS = {"A: chemistry (MA vs MI)": "chemistry", "B: chain length (5 vs 25 kDa)": "precursor_kda"}

try:
    import pennylane as qml
    _DEV = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(_DEV)
    def _state(x):
        qml.IQPEmbedding(x, wires=range(N_QUBITS), n_repeats=N_REPEAT)
        return qml.state()
    HAVE_PENNYLANE = True
except ImportError:  # optional dependency
    HAVE_PENNYLANE = False


# ------------------------------------------------------------------ kernels
def quantum_states(X: np.ndarray) -> np.ndarray:
    return np.array([np.asarray(_state(x)) for x in X])


def quantum_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """k(a, b) = |<psi(a)|psi(b)>|^2 for every pair of rows."""
    SA, SB = quantum_states(A), quantum_states(B)
    return np.abs(SA.conj() @ SB.T) ** 2


def load_data() -> pd.DataFrame:
    res = pd.read_csv(C.TABLE_DIR / "mechanical_results_per_specimen.csv")
    res["log10_toughness"] = np.log10(res["toughness_MJ_per_m3"])
    return res.dropna(subset=FEATURES).reset_index(drop=True)


# ------------------------------------------------------------------ evaluation
def loo_folds(X: np.ndarray):
    """Pre-compute everything that does not depend on the labels (reused by the permutation test)."""
    folds = []
    for i in range(len(X)):
        tr = np.array([j for j in range(len(X)) if j != i])
        mm = MinMaxScaler(feature_range=(0, np.pi)).fit(X[tr])
        Xtr, Xte = mm.transform(X[tr]), np.clip(mm.transform(X[[i]]), 0, np.pi)
        ss = StandardScaler().fit(X[tr])
        folds.append(dict(i=i, tr=tr, Ktr=quantum_kernel(Xtr, Xtr), Kte=quantum_kernel(Xte, Xtr),
                          Ztr=ss.transform(X[tr]), Zte=ss.transform(X[[i]])))
    return folds


def predict_loo(folds, y: np.ndarray, model: str) -> np.ndarray:
    pred = np.empty_like(y)
    for f in folds:
        ytr = y[f["tr"]]
        if len(np.unique(ytr)) < 2:
            pred[f["i"]] = ytr[0]
            continue
        if model == "Quantum-kernel SVM":
            clf = SVC(kernel="precomputed", C=1.0).fit(f["Ktr"], ytr)
            pred[f["i"]] = clf.predict(f["Kte"])[0]
        elif model == "Classical RBF SVM":
            pred[f["i"]] = SVC(kernel="rbf", C=1.0, gamma="scale").fit(f["Ztr"], ytr).predict(f["Zte"])[0]
        elif model == "Logistic regression":
            pred[f["i"]] = LogisticRegression(max_iter=1000).fit(f["Ztr"], ytr).predict(f["Zte"])[0]
        else:  # majority class
            vals, counts = np.unique(ytr, return_counts=True)
            pred[f["i"]] = vals[np.argmax(counts)]
    return pred


MODELS = ["Quantum-kernel SVM", "Classical RBF SVM", "Logistic regression", "Majority class"]


def evaluate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = df[FEATURES].to_numpy(float)
    folds = loo_folds(X)
    rng = np.random.default_rng(SEED)
    rows, preds = [], []
    for task, col in TASKS.items():
        y = df[col].astype(str).to_numpy()
        for model in MODELS:
            p = predict_loo(folds, y, model)
            bacc = balanced_accuracy_score(y, p)
            if model != "Majority class":
                null = np.array([balanced_accuracy_score(yp, predict_loo(folds, yp, model))
                                 for yp in (rng.permutation(y) for _ in range(N_PERMUTATIONS))])
                p_perm = (1 + np.sum(null >= bacc)) / (1 + N_PERMUTATIONS)
                null95 = float(np.percentile(null, 95))
            else:
                p_perm, null95 = np.nan, np.nan
            rows.append(dict(task=task, model=model, n=len(y), accuracy=float(np.mean(p == y)),
                             balanced_accuracy=bacc, permutation_p=p_perm, chance_95th_pct=null95))
            preds += [dict(task=task, model=model, sample_id=s, true=t, predicted=q)
                      for s, t, q in zip(df["sample_id"], y, p)]
    return pd.DataFrame(rows).round(4), pd.DataFrame(preds)


# ------------------------------------------------------------------ figures
def fig_comparison(res: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharex=True)
    colours = {"Quantum-kernel SVM": "#6250d6", "Classical RBF SVM": C.CHEM_COLOURS["MA"],
               "Logistic regression": "#16263a", "Majority class": "#a9b4c2"}
    for ax, task in zip(axes, TASKS):
        d = res[res["task"] == task].set_index("model").reindex(MODELS)
        y = np.arange(len(MODELS))[::-1]
        ax.barh(y, d["balanced_accuracy"], 0.6, color=[colours[m] for m in MODELS])
        for yy, (m, r) in zip(y, d.iterrows()):
            lab = f"{r['balanced_accuracy']:.2f}"
            if np.isfinite(r["permutation_p"]):
                lab += f"   p = {r['permutation_p']:.3f}"
            right = np.nanmax([r["balanced_accuracy"], r["chance_95th_pct"]])
            ax.text(right + 0.03, yy, lab, va="center", fontsize=9)
            if np.isfinite(r["chance_95th_pct"]):
                ax.plot([r["chance_95th_pct"]] * 2, [yy - 0.38, yy + 0.38], color="#c0392b", lw=1.6)
        ax.axvline(0.5, color=C.MUTED, ls="--", lw=1)
        ax.set_yticks(y, MODELS)
        ax.set_xlim(0, 1.25)
        ax.set_xlabel("Leave-one-out balanced accuracy")
        ax.set_title(task, fontsize=11.5)
        ax.grid(axis="y", visible=False)
    fig.suptitle("A simple classical model beats the quantum kernel on 22 tensile tests", x=0.01, ha="left",
                 fontsize=13.5, fontweight="bold")
    fig.text(0.01, 0.9, "Red tick: 95th percentile of 500 label shuffles (chance level); dashed line: 0.5. "
             "Quantum kernel simulated exactly on a classical computer. Majority-class scores 0 in task B "
             "because leaving one test out always makes the other class the majority.", fontsize=9.5, color=C.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    C.save(fig, "qml_01_model_comparison.png")


def fig_kernel(df: pd.DataFrame) -> None:
    order = df.sort_values(["chemistry", "precursor_kda", "sample_id"]).index
    X = MinMaxScaler(feature_range=(0, np.pi)).fit_transform(df.loc[order, FEATURES].to_numpy(float))
    K = quantum_kernel(X, X)
    labels = (df.loc[order, "material"]).tolist()
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(K, cmap="Purples", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label(r"Quantum kernel $|\langle\psi(x)|\psi(x')\rangle|^2$")
    cb.outline.set_visible(False)
    ax.set_title("Quantum kernel matrix of the 22 tensile tests")
    C.subtitle(ax, "Sorted by network; brighter = more similar in the 8-dimensional quantum state space")
    C.save(fig, "qml_02_quantum_kernel.png")


def fig_circuit() -> None:
    x = np.array([0.4, 1.1, 2.0])
    try:
        drawer = qml.draw_mpl(_state, decimals=None, style="pennylane", level="device")
    except TypeError:  # older PennyLane
        drawer = qml.draw_mpl(_state, decimals=None, style="pennylane", expansion_strategy="device")
    fig, ax = drawer(x)
    fig.suptitle("IQP feature map: Hadamard, RZ(x) and ZZ-entangling (MultiRZ) gates, 3 qubits, repeated twice",
                 x=0.02, ha="left", fontsize=12, fontweight="bold")
    C.save(fig, "qml_03_feature_map_circuit.png")


def main() -> pd.DataFrame | None:
    status = C.TABLE_DIR / "qml_status.csv"
    if not HAVE_PENNYLANE:
        pd.DataFrame([{"status": "not run", "reason": "pennylane not installed (pip install pennylane)"}]).to_csv(status, index=False)
        log.warning("PennyLane not installed - quantum ML step skipped")
        return None
    C.apply_plot_style()
    df = load_data()
    res, preds = evaluate(df)
    res.to_csv(C.TABLE_DIR / "qml_results.csv", index=False)
    preds.to_csv(C.TABLE_DIR / "qml_predictions.csv", index=False)
    pd.DataFrame([{"status": "analysed", "reason": f"{len(df)} tests, {N_QUBITS} qubits, simulator default.qubit"}]).to_csv(status, index=False)
    fig_comparison(res)
    fig_kernel(df)
    try:
        fig_circuit()
    except Exception as exc:  # drawing style differences between PennyLane versions
        log.warning("Circuit drawing skipped: %s", exc)
    log.info("Quantum ML results:\n%s", res.to_string(index=False))
    return res


if __name__ == "__main__":
    main()
