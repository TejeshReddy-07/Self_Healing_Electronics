# Self-Healing Electronics – FTIR, Mechanical and Electrical Analysis

A reproducible Python project that re-analyses the open dataset behind

> P. Ramah, L. Yu, A. E. Daugaard, A. L. Skov, *RSC Applied Polymers* **2** (2024) 891–904,
> doi:10.1039/d4lp00169a (data: doi:10.17605/OSF.IO/UNEQ8, licence CC BY-NC 3.0)

for maleamic-acid-amide (MA) and maleimide (MI) terminated PDMS networks made from 5 kDa and 25 kDa
precursors. It analyses FTIR spectra, tensile tests, dielectric spectroscopy (BDS) and electrical breakdown (EBD)
data, audits the data for evidence of **electrical** self-healing, and builds a Word report from the results.

## Quick start (Windows, PowerShell, VS Code)

```powershell
cd Self_Healing_Electronics
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py                      # full pipeline, ~1 min
python -m pytest -q tests           # integrity + calculation tests
```

`python main.py --skip-report` runs everything except the Word report.
Each step can also be run on its own from `src/` (e.g. `python src/ftir_analysis.py`), in the order listed below.


## Interactive Results Explorer (live prototype)

```cmd
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
or double-click `run_app.bat`. The app opens at http://localhost:8501.

* **Sidebar controls** (rupture threshold, modulus window, FTIR bands, peak prominence, outlier cut-off,
  materials) recalculate every chart and table instantly.
* **Sample map tab**: change a test's condition or exclude it from statistics; results update immediately.
  "Save" writes `Dataset/Metadata/mechanical_sample_map.csv` (a `.backup.csv` copy of the original is kept).
* **Editing files**: saving a Python file (`app.py`, `src/*.py`) reloads the app automatically
  (`.streamlit/config.toml` sets `runOnSave`). After changing a data or metadata file, press **R**
  in the browser (or touch any control) and the new values are used.
* **Run full pipeline** button regenerates `Results/` and the Word report with the defaults in `src/config.py`.
  Sidebar settings are for exploration; change `src/config.py` to make one permanent.
* Stop the app with Ctrl + C in the terminal.


## Electrical self-healing (ready for measured data)

The original dataset has **no** electrical measurements on damaged or healed specimens, so the project
does not claim electrical self-healing. Everything needed to test it is included:

| Part | Where |
|---|---|
| Experiment protocol (repeated breakdown, insulation recovery, pass/fail criteria) | `Dataset/Electrical_Healing/PROTOCOL.md` |
| Measurement template and format rules | `Dataset/Electrical_Healing/TEMPLATE_electrical_healing.csv`, `README.md` |
| Analysis module (efficiency, Weibull, paired tests, insulation recovery, cycles) | `src/electrical_healing.py`, pipeline step 5b |
| App tab to analyse an uploaded measurement file | Streamlit app, "Electrical healing" tab |

When real measurements exist, save them as `Dataset/Electrical_Healing/electrical_healing_measurements.csv`
and run `python main.py`: the report then shows measured healing efficiencies in section 10.4.

## Data

`Dataset/Original/DATA/` holds the raw files and is treated as **read-only**; nothing in the
pipeline writes there. The shipped project contains the four analysed folders (`ftir`, `mechanical`,
`bds`, `ebd`). To restore the complete dataset (NMR, DSC, rheology, images, figure PDFs), unzip the
original `DATA.zip` so that its inner `DATA` folder becomes `Dataset/Original/DATA`.
`Dataset/Metadata/original_checksums.sha256` lists SHA-256 hashes of all 279 original files;
`tests/` verifies every file that is present.

| Folder | Content |
|---|---|
| `Dataset/Original` | raw data, untouched |
| `Dataset/Metadata` | sample maps (file → material, condition), provenance notes, checksums |
| `Dataset/Processed` | cleaned, tidy CSVs written by `clean_data.py` |
| `Results/Tables` | every computed table (CSV) |
| `Results/Figures` | all figures, 300 dpi PNG (`mechanical_individual/` = one plot per tensile test) |
| `Results/Reports` | Word report, `results_summary.md`, `key_numbers.json`, `figure_index.csv` |
| `logs/pipeline.log` | run log |

## Pipeline

| Step | Script | Does |
|---|---|---|
| 1 | `src/inspect_dataset.py` | inventories all files: format, records, columns, units, missing values, duplicates, checksums |
| 2 | `src/clean_data.py` | validates and converts raw files; skips byte-identical duplicates with a logged reason |
| 3 | `src/ftir_analysis.py` | absorbance, Si-CH3 normalisation, peak picking + evidence-graded assignments, difference spectra |
| 4 | `src/mechanical_analysis.py` | max stress, strain at break, toughness (MJ m⁻³), moduli, rupture detection, curve plots |
| 5 | `src/electrical_analysis.py` | BDS values and plots, Weibull fits of breakdown strength, electrical self-healing evidence audit |
| 6 | `src/statistical_analysis.py` | descriptive stats, Welch / exact Mann-Whitney + Holm, outliers, sensitivity, Spearman, healing ratios |
| 7 | `src/visualisation.py` | comparative and statistical figures |
| 8 | `src/generate_results.py` | `key_numbers.json`, `results_summary.md`, figure index |
| 9 | `src/build_report.py` | `Results/Reports/Self_Healing_Electronics_Report.docx` (all numbers read from tables) |

Shared code: `src/config.py` (paths, parameters, plot style) and `src/io_utils.py` (readers for every format).

## Key analysis choices (change them in `src/config.py`)

* FTIR normalised to the Si-CH3 band at 1240–1280 cm⁻¹ after offset correction at 1850–2000 cm⁻¹.
* Tensile rupture = single-step stress drop ≥ 20 % of peak; modulus fitted at 2–10 % strain.
* Toughness = ∫σ dε up to rupture with ε as a fraction → MPa = MJ m⁻³.
* Outliers: modified z-score > 3.5 (handled by sensitivity analysis, not deletion).

## Assumptions to confirm

The meaning of tensile codes `shwb` and `heat120c15min`, and the sample identity of the four
unlabelled EBD sheets, are not documented. They are reported separately and excluded from group
statistics. Edit `Dataset/Metadata/mechanical_sample_map.csv` if you learn their meaning, then rerun.

## Scope note

The dataset contains no electrical measurements on damaged or healed specimens. The project therefore
reports mechanical healing and electrical *properties*, and explicitly does **not** claim electrical self-healing.

## Exploratory quantum machine learning (step 6b)

`src/quantum_ml.py` classifies each tensile test by network type (MA vs MI, and 5 vs 25 kDa) using a
**quantum-kernel SVM**. Three features (max. stress, strain at break, log10 toughness) are encoded in a
3-qubit IQP feature map (Havlíček et al., 2019), and the kernel is the squared overlap of two quantum states.
The states are computed exactly on PennyLane's `default.qubit` **simulator**, so no quantum hardware is used.

The quantum model is benchmarked against a classical RBF SVM, logistic regression and a majority-class
baseline, using leave-one-out validation and a 500-permutation test. Outputs: `Results/Tables/qml_*.csv`,
`Results/Figures/qml_0*.png`, and report section 9.1. App: the **Quantum ML** tab.

Honest scope: with 22 tests and 3 features, no quantum advantage is expected and none is found. Logistic
regression is the best model. Treat this step as a demonstration of the method, not as evidence for it.

Requires `pennylane` and `scikit-learn`. If they are missing, the step is skipped and the rest of the pipeline still runs.

## Quantum vs classical SVM for electrical recovery (step 6c, Qiskit)

`src/quantum_electrical.py` compares a classical SVM/SVR (RBF kernel, the baseline) with a quantum-kernel
SVM/SVR. The quantum kernel uses a Qiskit 5-qubit ZZ feature map and is computed by exact state-vector
simulation. The models predict **electrical** recovery only: breakdown-strength recovery % or
insulation-resistance recovery %. The inputs are healing conditions (chemistry, chain length, healing time,
temperature and cycle). Both models use identical specimen-grouped folds and report accuracy, precision,
recall and F1 (classification) or MAE and RMSE (regression), plus a paired McNemar or Wilcoxon test. The
full maths, the circuit, cost and limitations are in `docs/QUANTUM_ELECTRICAL_METHODS.md`.

**Current status: not run, because the project has no measured electrical-recovery data.** The step trains
nothing on simulated data. It writes `Results/Tables/qel_status.csv` and `qel_readiness.csv`, which state
exactly what data are missing. Add measured data to `Dataset/Electrical_Healing/electrical_healing_measurements.csv`
(see `PROTOCOL.md`) and rerun `python main.py`. App: **Quantum electrical recovery** tab, which can also
analyse an uploaded measured file.

The earlier step 6b (`src/quantum_ml.py`, PennyLane) is a separate experiment. It classifies tensile
tests by material and does not predict electrical recovery.

Requires `qiskit`, `qiskit-machine-learning` and `pylatexenc`. If they are missing, the step is skipped.

### Uploading data in the app
The **Electrical healing** tab takes a CSV in either of two formats:
1. **Raw measurements** (`Dataset/Electrical_Healing/TEMPLATE_electrical_healing.csv`): pristine, damaged and healed
   values per specimen and site. The app computes healing efficiency, Weibull fits, tests and figures.
2. **Recovery table** (`Dataset/Electrical_Healing/TEMPLATE_recovery_table.csv`): one row per healed measurement
   with columns `source_id, material, measure, damage, healing_time_h, healing_temp_C, cycle, recovery_pct`.
   The app shows recovery graphs.

The **Quantum electrical recovery** tab then runs the classical vs quantum SVM comparison on the uploaded file,
provided it meets the minimum data rules (at least 30 values from at least 6 specimens or sources).
