"""Step 8 - Final results generation.

Collects the headline numbers from every results table into
    Results/Reports/key_numbers.json      (machine-readable, used by the report builder)
    Results/Reports/results_summary.md    (human-readable summary)
    Results/Reports/figure_index.csv      (every figure with its source table)
Nothing here is typed by hand: all values are read from the generated tables.
"""
from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

import config as C

log = C.get_logger("generate_results")

FIGURE_SOURCES = {
    "ftir_": "Dataset/Processed/ftir/normalised_spectra.csv; Tables/ftir_*.csv",
    "mech_": "Dataset/Processed/mechanical/*.csv; Tables/mechanical_results_per_specimen.csv",
    "elec_0": "Dataset/Processed/bds/*.csv; Dataset/Processed/ebd/ebd_long.csv; Tables/ebd_weibull.csv",
    "stat_": "Tables/stats_*.csv; Tables/healing_efficiency.csv",
}


def t(name: str) -> pd.DataFrame:
    return pd.read_csv(C.TABLE_DIR / name)


def main() -> dict:
    inv = t("data_inventory.csv")
    val = t("validation_report.csv")
    mech = t("mechanical_results_per_specimen.csv")
    desc = t("stats_mechanical_descriptive.csv")
    comp = t("stats_mechanical_comparisons.csv")
    heal = t("healing_efficiency.csv")
    ebd = t("ebd_weibull.csv")
    ebd_tests = t("stats_ebd_tests.csv")
    bds = t("bds_values_20C.csv")
    co = t("ftir_carbonyl_summary.csv")
    pairs = t("ftir_pair_metrics.csv")
    audit = t("electrical_evidence_audit.csv")
    paper = t("comparison_with_source_paper.csv")
    outl = t("stats_outliers.csv")

    key = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "inventory": {"n_files": int(len(inv)), "by_folder": inv["folder"].value_counts().to_dict(),
                      "read_errors": int((inv["read_error"].fillna("") != "").sum())},
        "validation": val.groupby(["dataset", "status"]).size().rename("n").reset_index().to_dict("records"),
        "mechanical_per_specimen": mech.to_dict("records"),
        "mechanical_descriptive": desc.to_dict("records"),
        "mechanical_comparisons": comp.to_dict("records"),
        "healing": heal.to_dict("records"),
        "outliers": outl[outl["outlier"]].to_dict("records"),
        "ebd": ebd.to_dict("records"),
        "ebd_tests": ebd_tests.to_dict("records"),
        "bds_20C": bds.to_dict("records"),
        "ftir_carbonyl": co.to_dict("records"),
        "ftir_pairs": pairs.to_dict("records"),
        "electrical_audit": audit.to_dict("records"),
        "paper_comparison": paper.to_dict("records"),
    }
    (C.REPORT_DIR / "key_numbers.json").write_text(json.dumps(key, indent=2, default=float), encoding="utf-8")

    figs = sorted(p for p in C.FIG_DIR.rglob("*.png"))
    fig_rows = [{"figure": p.relative_to(C.RESULTS_DIR).as_posix(),
                 "source": next((v for k, v in FIGURE_SOURCES.items() if p.name.startswith(k)), "per-specimen curve")}
                for p in figs]
    pd.DataFrame(fig_rows).to_csv(C.REPORT_DIR / "figure_index.csv", index=False)

    piv = desc.pivot(index="metric", columns="material", values="mean")[C.MATERIAL_ORDER]
    lines = [
        "# Results summary (auto-generated)",
        f"Generated {key['generated']}. All numbers are read from Results/Tables.",
        "",
        f"* Files inventoried: {key['inventory']['n_files']} (read errors: {key['inventory']['read_errors']}).",
        f"* Tensile tests analysed: {len(mech)}; rupture detected in {int(mech['failure_detected'].sum())}.",
        f"* Figures generated: {len(figs)}.",
        "",
        "## Pristine tensile means by material",
        piv.round(3).to_markdown(),
        "",
        "## Healing / condition ratios (%)",
        heal.drop(columns=["sample_id"]).to_markdown(index=False),
        "",
        "## Electrical breakdown (Weibull)",
        ebd[["material", "n", "mean_kV_per_mm", "sd_kV_per_mm", "weibull_scale_MLE", "weibull_shape_MLE",
             "scale_95CI"]].to_markdown(index=False),
        "",
        "## Dielectric values at 20 °C",
        bds.to_markdown(index=False),
        "",
        "## FTIR carbonyl band",
        co.to_markdown(index=False),
        "",
        "## Electrical self-healing evidence audit",
        audit[["criterion", "present", "evidence_and_comment"]].to_markdown(index=False),
        "",
        "## Comparison with source paper",
        paper.to_markdown(index=False),
    ]
    (C.REPORT_DIR / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote key_numbers.json, results_summary.md, figure_index.csv (%d figures)", len(figs))
    return key


if __name__ == "__main__":
    main()
