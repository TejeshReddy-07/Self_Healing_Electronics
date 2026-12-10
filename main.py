"""Run the complete, reproducible analysis pipeline.

    python main.py                 # full pipeline (inspection -> results -> report)
    python main.py --skip-report   # everything except the Word report

Each step can also be run on its own from the src/ folder, in this order.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config as C  # noqa: E402
import inspect_dataset, clean_data, ftir_analysis, mechanical_analysis  # noqa: E402,E401
import electrical_analysis, statistical_analysis, visualisation, generate_results  # noqa: E402,E401
import electrical_healing  # noqa: E402
import quantum_ml  # noqa: E402
import quantum_electrical  # noqa: E402

STEPS = [
    ("1 Dataset inspection", inspect_dataset.main),
    ("2 Cleaning and validation", clean_data.main),
    ("3 FTIR analysis", ftir_analysis.main),
    ("4 Mechanical analysis", mechanical_analysis.main),
    ("5 Electrical analysis (BDS, EBD, evidence audit)", electrical_analysis.main),
    ("5b Electrical self-healing (measured data only)", electrical_healing.main),
    ("6 Statistical analysis", statistical_analysis.main),
    ("6b Quantum machine learning (simulator)", quantum_ml.main),
    ("6c Quantum vs classical SVM for electrical recovery (Qiskit, measured data only)", quantum_electrical.main),
    ("7 Comparative visualisation", visualisation.main),
    ("8 Results generation", generate_results.main),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-report", action="store_true", help="do not build the Word report")
    args = parser.parse_args()
    log = C.get_logger("main")
    steps = list(STEPS)
    if not args.skip_report:
        import build_report  # imported lazily: needs python-docx
        steps.append(("9 Word report", build_report.main))
    t0 = time.time()
    for name, fn in steps:
        log.info("=== %s ===", name)
        try:
            fn()
        except Exception:
            log.exception("Step '%s' failed - pipeline stopped", name)
            return 1
    log.info("Pipeline finished in %.1f s. Outputs in %s", time.time() - t0, C.RESULTS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
