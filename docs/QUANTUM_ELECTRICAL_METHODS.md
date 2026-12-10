# Quantum vs classical SVM for predicting electrical recovery

Module: `src/quantum_electrical.py` (pipeline step 6c). App tab: **Quantum electrical recovery**.
Report: section 10.5.

**Status in this project: not run.** No measured electrical-recovery data exist
(`Dataset/Electrical_Healing/electrical_healing_measurements.csv` is absent). No model has been
trained and no data were simulated. The module is complete and tested. It runs automatically once
measured data are added and pass the minimum data rules (section 7).

---

## 1. Research question

Can electrical recovery be predicted from the healing conditions? Does a quantum-kernel SVM predict
it better than a classical SVM? The classical SVM is the baseline. The quantum SVM is an additional
research experiment.

## 2. Data and targets

Only measured electrical data are used. Rows are validated by `electrical_healing.validate()`; the
format is in `Dataset/Electrical_Healing/README.md`. There is one observation per healed measurement,
paired with the pristine value from the same specimen and electrode site.

| Measure | Electrical recovery target R (%) |
|---|---|
| Breakdown strength | R = 100 · E_healed / E_pristine |
| Insulation resistance | R = 100 · (log R_healed − log R_damaged) / (log R_pristine − log R_damaged) |

Tensile (mechanical) and FTIR (chemical) measurements are **never** used as targets. Each measure is
modelled separately; they are not mixed.

- **Regression:** predict R.
- **Classification:** predict y = 1 if R ≥ 80 %, else 0. The threshold `RECOVERY_THRESHOLD_PCT` was fixed before any data exist.

**Features** (d = 5, describing healing conditions only):

| Feature | Meaning |
|---|---|
| x₀ | chemistry (MA = 1, MI = 0) |
| x₁ | log₁₀ chain length (kDa) |
| x₂ | log(1 + healing time in h) |
| x₃ | healing temperature (°C) |
| x₄ | healing cycle |

Features that do not vary are dropped, so there is one qubit per remaining feature. On each training
fold the features are min-max scaled to [0, π]. The scaler is fitted on that training fold only, then
applied to its test fold.

## 3. Classical baseline

RBF kernel: k_RBF(x, x′) = exp(−γ ‖x − x′‖²), with γ ∈ {0.03, 0.1, 0.3, 1.0}.

- **SVM (classification):** solve
  min ½‖w‖² + C Σ ξᵢ subject to yᵢ (w·φ(xᵢ) + b) ≥ 1 − ξᵢ, ξᵢ ≥ 0.
  This uses C = 1 and class-balanced weights.
- **SVR (regression):** fit with an ε-insensitive loss, ε = 0.1, on the target standardised within the training fold.

## 4. Quantum model

### 4.1 Feature map

For input x the circuit is U(x) = [U_Φ(x) H^⊗n]^r, with r = 2 repetitions. The ZZ feature map
(Havlíček et al., 2019) is:

U_Φ(x) = exp( i Σᵢ φᵢ(x) Zᵢ + i Σ₍ᵢ,ᵢ₊₁₎ φᵢⱼ(x) Zᵢ Zⱼ ), where φᵢ = xᵢ and φᵢⱼ = (π − xᵢ)(π − xⱼ).

The entanglement is linear (nearest neighbours). At gate level:

- H on each qubit;
- phase gate P(2xᵢ) on qubit i;
- for each neighbour pair (i, i+1): CX(i, i+1) · P(2(π − xᵢ)(π − xᵢ₊₁)) on qubit i+1 · CX(i, i+1).

![circuit](../Results/Figures/qel_04_feature_map_circuit.png)

### 4.2 Quantum kernel

|ψ(x)⟩ = U(b·x) |0⟩^⊗n

k_Q(x, x′) = |⟨ψ(x)|ψ(x′)⟩|² = |⟨0| U†(b·x) U(b·x′) |0⟩|²

The kernel is symmetric and positive semi-definite, with k_Q(x, x) = 1 and 0 ≤ k_Q ≤ 1. The
bandwidth b ∈ {0.1, 0.25, 0.5, 1.0} rescales the inputs. Without it, fidelity kernels tend to
concentrate near 0 and the model cannot learn (Shaydulin & Wild 2022; Thanasilp et al. 2024).

The kernel is computed with Qiskit `FidelityStatevectorKernel`, which simulates the 2ⁿ-amplitude
state vector **exactly**. No quantum hardware and no shot noise are involved.

### 4.3 QSVM and QSVR

The quantum kernel matrix K_Q replaces k_RBF in the same SVM/SVR (precomputed kernel, same C and ε).
This is mathematically identical to Qiskit's `QSVC`/`QSVR`, and a unit test checks that the
predictions are equal. Using a precomputed kernel lets both models share the exact same folds and
solver.

**Regression approach.** A quantum-kernel SVR was chosen because its training problem is convex and it
is directly comparable with the classical SVR. A variational quantum regressor (a trainable
parameterised circuit) was not used: it is a non-convex optimisation, hard to train on small data, and
not comparable like-for-like with the baseline.

## 5. Validation

- **Outer loop:** K-fold split grouped by `specimen_id`, with K = min(5, number of specimens).
  Classification uses `StratifiedGroupKFold` with seed 20261125; regression uses `GroupKFold`. No
  specimen appears in both training and test data. **Every model uses the same folds.**
- **Inner loop:** only inside each training fold, a specimen-grouped 3-fold search picks γ (classical)
  or b (quantum). Each search has a grid of the same size (4 values) and the same selection score
  (F1 for classification, MAE for regression).
- **Reference model:** majority class (classification) or the training-fold mean (regression).

### Metrics

Metrics are computed on the pooled cross-validated predictions.

| Task | Metrics |
|---|---|
| Classification (positive class = recovered) | accuracy, precision, recall, F1 |
| Regression (percentage points) | MAE = mean\|y − ŷ\|, RMSE = √mean(y − ŷ)², plus R² |

### Paired comparison of quantum and classical models

- **Classification:** exact McNemar test on the discordant predictions (McNemar, 1947).
- **Regression:** Wilcoxon signed-rank test on |y − ŷ_Q| vs |y − ŷ_C|.

## 6. Claims policy (fixed in advance)

The quantum kernel is computed by exact **classical** simulation. Under any outcome, this experiment
cannot show a computational quantum advantage. The verdict column (`qel_comparison.csv`) can only say:

- "no evidence of a difference", or
- "<model> performed better on this dataset (p < 0.05); not evidence of quantum advantage".

## 7. Minimum data rules

These rules were fixed before any data exist. They are written to `Results/Tables/qel_readiness.csv`.

| Requirement | Needed | Applies to |
|---|---|---|
| Healed measurements with matching pristine reference | ≥ 30 | both tasks |
| Distinct specimens | ≥ 6 | both tasks |
| Networks (materials) | ≥ 2 | both tasks |
| Features that vary | ≥ 1 | both tasks |
| Observations per class (recovered / not) | ≥ 8 each | classification |
| Specimens per class | ≥ 3 each | classification |

If a rule is not met, that task is skipped and `qel_status.csv` states which rule failed and by how much.

## 8. Computational cost

Circuit resources are in `qel_circuit_resources.csv`. They are measured after transpiling to the basis
{CX, RZ, SX, X} with 5 qubits and 2 repetitions:

| Circuit | Depth | CX gates |
|---|---|---|
| Feature map U(x) | 24 | 16 |
| Kernel circuit U†(x)U(x′) | 45 | 30 |

- **Simulator:** memory and time per state grow as 2ⁿ (32 amplitudes for n = 5). Kernel matrices need
  O(N²) overlaps. Measured run times are in `qel_cost.csv`.
- **Hardware (if used later):** each kernel entry is a sampled probability, with standard error
  ≤ 1/(2√shots). That means about 2,500 shots per entry for ±0.01. A kernel needs about N²/2 entries
  per bandwidth value, so the shot count grows quadratically with N, and gate noise biases the values.

## 9. Limitations

- Small data sets with few specimens give wide uncertainty. Grouped cross-validation is honest but has
  high variance.
- The features describe healing conditions only; specimen-level variation (thickness, defects) is not modelled.
- Fidelity kernels can concentrate exponentially as qubits are added. The bandwidth search reduces this
  but does not remove it.
- Exact simulation scales as 2ⁿ, so it is feasible only for small n. On hardware, shot noise and gate
  noise would add error.
- The 80 % threshold is a convention. The regression task does not depend on it.

## 10. Files

| File | Content |
|---|---|
| `Results/Tables/qel_status.csv` | analysed or not run for each measure and task, with the reason |
| `qel_readiness.csv` | minimum data rules vs what was found |
| `qel_results.csv`, `qel_predictions.csv`, `qel_folds.csv` | metrics, per-row predictions, the selected γ and b for each fold |
| `qel_comparison.csv`, `qel_cost.csv`, `qel_circuit_resources.csv` | paired test with verdict, run time, circuit cost |
| `Results/Figures/qel_01`–`qel_04` | model comparison, kernel matrices, regression predictions, circuit |

## References

- V. Havlíček et al., *Nature* 567, 209–212 (2019). doi:10.1038/s41586-019-0980-2
- M. Schuld and N. Killoran, *Phys. Rev. Lett.* 122, 040504 (2019). doi:10.1103/PhysRevLett.122.040504
- R. Shaydulin and S. M. Wild, *Phys. Rev. A* 106, 042407 (2022). doi:10.1103/PhysRevA.106.042407
- S. Thanasilp, S. Wang, M. Cerezo and Z. Holmes, *Nat. Commun.* 15, 5200 (2024). doi:10.1038/s41467-024-49287-w
- A. Javadi-Abhari et al., "Quantum computing with Qiskit", arXiv:2405.08810 (2024)
- Q. McNemar, *Psychometrika* 12, 153–157 (1947). doi:10.1007/BF02295996

