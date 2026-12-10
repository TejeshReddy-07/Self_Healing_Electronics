"""Step 2 - Data cleaning and validation.

Reads every analysable raw file, applies documented validation rules and
writes tidy processed copies to Dataset/Processed. Originals are untouched.

Rules
    FTIR        drop the first point (T = 0 % at 399.7 cm-1, an instrument
                edge artefact), flag T > 100 %, add absorbance A = -log10(T/100),
                skip byte-identical duplicate files (listed in ftir_sample_map).
    Mechanical  parse ';' / decimal-comma format, rename to standard columns,
                flag non-finite values, non-monotonic time, negative stress.
    BDS         parse, check temperature/frequency grid completeness.
    EBD         extract raw values from the four labelled material sheets.

Outputs
    Dataset/Processed/{ftir,mechanical,bds,ebd}/*.csv
    Results/Tables/validation_report.csv
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import config as C
import io_utils as io

log = C.get_logger("clean_data")


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def mech_id(row) -> str:
    return slug(f"{row['material']}_{row['condition']}_{row['test_date']}_{row['specimen']}")


def clean_ftir(report: list) -> None:
    fmap = pd.read_csv(C.FTIR_MAP)
    on_disk = {p.name for p in C.FTIR_DIR.glob("*") if p.is_file()}
    missing_from_map = on_disk - set(fmap["file"])
    if missing_from_map:
        raise RuntimeError(f"FTIR files with no metadata entry: {missing_from_map}")
    for _, r in fmap.iterrows():
        path = C.FTIR_DIR / r["file"]
        if isinstance(r["duplicate_of"], str):
            if io.sha256(path) != io.sha256(C.FTIR_DIR / r["duplicate_of"]):
                raise RuntimeError(f"{r['file']} listed as duplicate but content differs")
            report.append(dict(dataset="FTIR", file=r["file"], status="skipped",
                               detail=f"byte-identical duplicate of {r['duplicate_of']}"))
            continue
        df = io.read_ftir(path)
        n_raw = len(df)
        edge = df["transmittance_pct"] <= 0
        df = df[~edge].copy()
        over = int((df["transmittance_pct"] > 100).sum())
        df["absorbance"] = -np.log10(df["transmittance_pct"] / 100.0)
        df["flag_T_above_100"] = df["transmittance_pct"] > 100
        out = C.PROCESSED_DIR / "ftir" / f"{r['sample_id']}.csv"
        df.to_csv(out, index=False)
        step = df["wavenumber_cm-1"].diff().median()
        report.append(dict(dataset="FTIR", file=r["file"], status="processed",
                           detail=(f"{n_raw} rows; removed {int(edge.sum())} T<=0 edge point(s); "
                                   f"{over} points with T>100 % (max {df['transmittance_pct'].max():.2f} %); "
                                   f"range {df['wavenumber_cm-1'].min():.1f}-{df['wavenumber_cm-1'].max():.1f} cm-1; "
                                   f"spacing {step:.3f} cm-1"), output=out.name))


def clean_mechanical(report: list) -> pd.DataFrame:
    mmap = pd.read_csv(C.MECH_MAP)
    on_disk = {p.relative_to(C.MECH_DIR).as_posix() for p in C.MECH_DIR.rglob("*.csv")}
    unmapped = on_disk - set(mmap["file"])
    absent = set(mmap["file"]) - on_disk
    if unmapped or absent:
        raise RuntimeError(f"Mechanical map mismatch. Unmapped: {unmapped}; missing: {absent}")
    mmap["sample_id"] = mmap.apply(mech_id, axis=1)
    if mmap["sample_id"].duplicated().any():
        raise RuntimeError("Non-unique mechanical sample ids")
    for _, r in mmap.iterrows():
        df, fmt = io.read_tensile(C.MECH_DIR / r["file"])
        df.columns = ["time_s", "displacement_mm", "force_kN", "strain_pct", "stress_MPa"]
        issues = []
        if df.isna().any().any():
            issues.append(f"{int(df.isna().sum().sum())} non-numeric values")
        if not df["time_s"].is_monotonic_increasing:
            issues.append("time not monotonic")
        neg = int((df["stress_MPa"] < -0.01).sum())
        if neg:
            issues.append(f"{neg} points with stress < -0.01 MPa (noise near zero load)")
        dup = int(df.duplicated().sum())
        if dup:
            issues.append(f"{dup} duplicate rows")
        force_step = np.diff(np.unique(df["force_kN"].round(6))).min() * 1000
        out = C.PROCESSED_DIR / "mechanical" / f"{r['sample_id']}.csv"
        df.to_csv(out, index=False)
        report.append(dict(dataset="Mechanical", file=r["file"], status="processed",
                           detail=(f"{len(df)} rows; sep '{fmt['separator']}', decimal '{fmt['decimal']}'; "
                                   f"force resolution {force_step:.2f} N; "
                                   + ("; ".join(issues) if issues else "no issues")),
                           output=out.name))
    mmap.to_csv(C.PROCESSED_DIR / "mechanical" / "_sample_index.csv", index=False)
    return mmap


def bds_material(path) -> str:
    m = re.search(r"(M[AI]\d+)", path.name)
    if not m:
        raise RuntimeError(f"Cannot identify material in BDS file {path.name}")
    return m.group(1)


def clean_bds(report: list) -> None:
    for path in sorted(C.BDS_DIR.glob("*.txt")):
        df, meta = io.read_bds(path)
        mat = bds_material(path)
        per_t = df.groupby("temperature_C")["frequency_Hz"].nunique()
        incomplete = per_t[per_t != per_t.max()]
        df.insert(0, "material", mat)
        out = C.PROCESSED_DIR / "bds" / f"{mat}_temperature_sweep.csv"
        df.to_csv(out, index=False)
        report.append(dict(dataset="BDS", file=path.name, status="processed",
                           detail=(f"{len(df)} rows; {df['temperature_C'].nunique()} temperatures "
                                   f"({df['temperature_C'].min():.0f} to {df['temperature_C'].max():.0f} C); "
                                   f"{per_t.max()} frequencies ({df['frequency_Hz'].min():g}-{df['frequency_Hz'].max():g} Hz); "
                                   f"{meta['fixed_values']}; "
                                   + (f"incomplete temps: {list(incomplete.index)}" if len(incomplete) else "grid complete")),
                           output=out.name))


def clean_ebd(report: list) -> None:
    rows = []
    for sheet in io.list_ebd_sheets(C.EBD_FILE):
        d = io.read_ebd_sheet(C.EBD_FILE, sheet)
        if sheet in io.EBD_MATERIAL_SHEETS:
            for v in d["values_kV_per_mm"]:
                rows.append({"material": sheet, "breakdown_kV_per_mm": v})
            report.append(dict(dataset="EBD", file=f"EBD weibull.xlsx [{sheet}]", status="processed",
                               detail=f"{len(d['values_kV_per_mm'])} values; workbook Weibull fit {d['sheet_weibull']}",
                               output="ebd_long.csv"))
        else:
            report.append(dict(dataset="EBD", file=f"EBD weibull.xlsx [{sheet}]", status="skipped",
                               detail=f"{len(d['values_kV_per_mm'])} values; sheet has no sample label - identity unknown"))
    pd.DataFrame(rows).to_csv(C.PROCESSED_DIR / "ebd" / "ebd_long.csv", index=False)


def main() -> pd.DataFrame:
    C.ensure_dirs()
    report: list = []
    clean_ftir(report)
    clean_mechanical(report)
    clean_bds(report)
    clean_ebd(report)
    rep = pd.DataFrame(report)
    rep.to_csv(C.TABLE_DIR / "validation_report.csv", index=False)
    log.info("Validation: %s", rep.groupby(["dataset", "status"]).size().to_dict())
    return rep


if __name__ == "__main__":
    main()
