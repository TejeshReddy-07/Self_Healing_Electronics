"""Step 1 - Dataset inspection.

Walks Dataset/Original and writes a complete inventory of every file:
format, size, checksum, record count, columns/units, missing values,
duplicate rows and whether (and why not) it is analysed.

Outputs
    Results/Tables/data_inventory.csv
    Results/Tables/duplicate_files.csv
"""
from __future__ import annotations

from collections import defaultdict

import pandas as pd

import config as C
import io_utils as io

log = C.get_logger("inspect_dataset")

ANALYSED = {"ftir": "FTIR analysis", "mechanical": "Mechanical analysis",
            "bds": "Electrical (dielectric) analysis", "ebd": "Electrical (breakdown) analysis"}
NOT_ANALYSED_REASON = {
    "rheology": "Out of agreed scope (user chose FTIR + tensile + BDS + EBD)",
    "dsc": "TA TRIOS proprietary binary; no text export provided",
    "nmr": "Instrument raw/processed NMR files; outside scope",
    "optical": "Micrographs; outside quantitative scope",
    "contact angle": "Images; outside quantitative scope",
    "hd plot pdfs final v2": "Source paper's final figures; reference only",
}


def describe_file(path) -> dict:
    """Return inventory fields for one file; never raises."""
    folder = path.relative_to(C.ORIGINAL_DIR).parts[0]
    rec = {"folder": folder, "relative_path": path.relative_to(C.ORIGINAL_DIR).as_posix(),
           "extension": path.suffix.lower(), "size_bytes": path.stat().st_size,
           "sha256": io.sha256(path), "detected_format": "", "n_records": None,
           "columns": "", "units": "", "missing_values": None, "duplicate_rows": None,
           "analysed_in": ANALYSED.get(folder, ""), "not_analysed_reason": NOT_ANALYSED_REASON.get(folder, ""),
           "read_error": ""}
    try:
        if folder == "ftir":
            df = io.read_ftir(path)
            rec.update(detected_format="CSV, comma-separated, no header, 2 columns",
                       n_records=len(df), columns="wavenumber; transmittance",
                       units="cm-1; %", missing_values=int(df.isna().sum().sum()),
                       duplicate_rows=int(df.duplicated().sum()))
        elif folder == "mechanical":
            df, fmt = io.read_tensile(path)
            rec.update(detected_format=f"CSV sep='{fmt['separator']}' decimal='{fmt['decimal']}' {fmt['line_endings']}, units row",
                       n_records=len(df), columns="; ".join(fmt["units"].keys()),
                       units="; ".join(fmt["units"].values()),
                       missing_values=int(df.isna().sum().sum()),
                       duplicate_rows=int(df.duplicated().sum()))
        elif folder == "bds":
            df, meta = io.read_bds(path)
            rec.update(detected_format="Novocontrol text export, tab-separated",
                       n_records=len(df), columns="; ".join(df.columns),
                       units="Hz; degC; -; -; -; -; S/cm; S/cm; S/cm; F",
                       missing_values=int(df.isna().sum().sum()),
                       duplicate_rows=int(df.duplicated().sum()))
        elif folder == "ebd":
            sheets = io.list_ebd_sheets(path)
            n = {s: len(io.read_ebd_sheet(path, s)["values_kV_per_mm"]) for s in sheets}
            rec.update(detected_format="Excel workbook (Weibull template)",
                       n_records=sum(n.values()),
                       columns="sheets: " + ", ".join(f"{s}({k})" for s, k in n.items()),
                       units="kV/mm (unit per source paper Fig. S11)", missing_values=0)
        elif io.is_binary(path):
            rec["detected_format"] = f"binary ({path.suffix})"
        else:
            text = io.read_text(path)
            rec.update(detected_format=f"text ({path.suffix})", n_records=len(text.splitlines()))
    except Exception as exc:  # inventory must never stop on one bad file
        rec["read_error"] = f"{type(exc).__name__}: {exc}"
        log.warning("Could not parse %s: %s", rec["relative_path"], exc)
    return rec


def main() -> pd.DataFrame:
    if not C.ORIGINAL_DIR.exists():
        raise FileNotFoundError(f"Original data not found at {C.ORIGINAL_DIR}. See README.")
    files = sorted(p for p in C.ORIGINAL_DIR.rglob("*") if p.is_file())
    log.info("Inventorying %d files in %s", len(files), C.ORIGINAL_DIR)
    inv = pd.DataFrame([describe_file(p) for p in files])

    # duplicate files by content hash
    groups = defaultdict(list)
    for _, r in inv.iterrows():
        groups[r["sha256"]].append(r["relative_path"])
    dups = [{"sha256": h, "n_copies": len(p), "files": " | ".join(p)} for h, p in groups.items() if len(p) > 1]
    dup_df = pd.DataFrame(dups, columns=["sha256", "n_copies", "files"])
    inv["duplicate_of_other_file"] = inv["sha256"].map(lambda h: len(groups[h]) > 1)

    C.ensure_dirs()
    inv.to_csv(C.TABLE_DIR / "data_inventory.csv", index=False)
    dup_df.to_csv(C.TABLE_DIR / "duplicate_files.csv", index=False)

    summary = inv.groupby("folder").agg(files=("relative_path", "count"),
                                        MB=("size_bytes", lambda s: round(s.sum() / 1e6, 2)))
    log.info("Inventory by folder:\n%s", summary.to_string())
    log.info("Byte-identical duplicate groups: %d", len(dup_df))
    errs = inv[inv["read_error"] != ""]
    if len(errs):
        log.warning("%d files had read errors (see data_inventory.csv)", len(errs))
    return inv


if __name__ == "__main__":
    main()
