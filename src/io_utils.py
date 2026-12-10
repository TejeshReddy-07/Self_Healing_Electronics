"""Readers for every raw data format in the dataset.

All readers are read-only: they never write to Dataset/Original.
"""
from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import openpyxl


class DataFormatError(ValueError):
    """Raised when a file does not match the expected structure."""


# ----------------------------------------------------------------------- generic
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_text(path: Path, n_bytes: int | None = None) -> str:
    """Decode text robustly (instrument exports mix UTF-8 and Latin-1)."""
    if n_bytes is None:
        raw = path.read_bytes()
    else:
        with path.open("rb") as fh:          # close promptly (OneDrive / Windows file locks)
            raw = fh.read(n_bytes)
    for enc in ("utf-8", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise DataFormatError(f"Cannot decode {path}")


def is_binary(path: Path, n_bytes: int = 2048) -> bool:
    with path.open("rb") as fh:
        chunk = fh.read(n_bytes)
    return b"\x00" in chunk


# -------------------------------------------------------------------------- FTIR
def read_ftir(path: Path) -> pd.DataFrame:
    """Headerless two-column CSV: wavenumber (cm-1), transmittance (%)."""
    df = pd.read_csv(path, header=None, names=["wavenumber_cm-1", "transmittance_pct"])
    if df.shape[1] != 2 or df.isna().any().any():
        raise DataFormatError(f"{path.name}: expected two numeric columns without gaps")
    if not df["wavenumber_cm-1"].is_monotonic_increasing:
        raise DataFormatError(f"{path.name}: wavenumber axis is not monotonic")
    return df


# -------------------------------------------------------------------- mechanical
def sniff_delimited(path: Path) -> tuple[str, str]:
    """Detect field separator and decimal mark of an instrument CSV export."""
    sample = read_text(path, 4096)
    lines = [ln for ln in sample.splitlines() if ln.strip()]
    sep = csv.Sniffer().sniff("\n".join(lines[:5]), delimiters=";,\t").delimiter
    data_line = lines[2] if len(lines) > 2 else lines[-1]
    decimal = "," if re.search(r"\d,\d", data_line) and sep != "," else "."
    return sep, decimal


def read_tensile(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read an Instron Bluehill export with a header row and a units row.

    Returns the data (numeric, original column names + unit suffix) and the
    detected format so the processing report can state it.
    """
    sep, decimal = sniff_delimited(path)
    text = read_text(path)
    lines = text.splitlines()
    header = [h.strip().strip('"') for h in lines[0].split(sep)]
    units = [u.strip().strip('"').strip("()") for u in lines[1].split(sep)]
    expected = ["Time", "Displacement", "Force", "Tensile strain", "Tensile stress"]
    if header != expected:
        raise DataFormatError(f"{path.name}: unexpected header {header}")
    df = pd.read_csv(path, sep=sep, decimal=decimal, skiprows=[1], quotechar='"',
                     encoding="latin-1")
    df = df.apply(pd.to_numeric, errors="coerce")
    df.columns = [f"{h} ({u})" for h, u in zip(header, units)]
    fmt = {"separator": sep, "decimal": decimal, "units": dict(zip(header, units)),
           "line_endings": "CRLF" if "\r\n" in text[:500] else "LF"}
    return df, fmt


# --------------------------------------------------------------------------- BDS
def read_bds(path: Path) -> tuple[pd.DataFrame, dict]:
    """Novocontrol temperature-sweep export (tab separated, 3 header lines)."""
    lines = read_text(path).splitlines()
    title = lines[0].strip()
    fixed = lines[1].strip()
    cols = [c.strip() for c in lines[2].split("\t")]
    rename = {"Freq. [Hz]": "frequency_Hz", "Eps'": "eps_real", "Eps''": "eps_imag",
              "|Eps|": "eps_abs", "Tan(Delta)": "tan_delta", "Sig' [S/cm]": "sigma_real_S_per_cm",
              "Sig'' [S/cm]": "sigma_imag_S_per_cm", "|Sig| [S/cm]": "sigma_abs_S_per_cm",
              "Cp' [F]": "Cp_F"}
    clean = []
    for c in cols:
        if c.startswith("Temp."):
            clean.append("temperature_C")
        elif c in rename:
            clean.append(rename[c])
        else:
            raise DataFormatError(f"{path.name}: unknown BDS column '{c}'")
    rows = [ln.split("\t") for ln in lines[3:] if ln.strip()]
    df = pd.DataFrame(rows, columns=clean).apply(pd.to_numeric, errors="coerce")
    return df, {"title": title, "fixed_values": fixed}


# --------------------------------------------------------------------------- EBD
EBD_MATERIAL_SHEETS = ["MA5", "MA25", "MI5", "MI25"]


def read_ebd_sheet(path: Path, sheet: str) -> dict:
    """Extract raw breakdown values and the workbook's own Weibull results.

    Layout: header row 4 ('i-values', 'X-age to failure sorted', ...),
    data from row 5 down to the row labelled 'mean'; regression results
    'b=', 'h=', 'R2 =' in column D/E.
    """
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    ws = wb[sheet]
    values, stats = [], {}
    for row in ws.iter_rows(min_row=5, values_only=True):
        if row[0] == "mean":
            break
        if isinstance(row[0], (int, float)) and isinstance(row[1], (int, float)):
            values.append(float(row[1]))
    for row in ws.iter_rows(values_only=True):
        if row[3] in ("b=", "h=", "R2 ="):
            stats[row[3].strip(" =")] = float(row[4])
    wb.close()
    if not values:
        raise DataFormatError(f"{path.name}[{sheet}]: no breakdown values found")
    return {"values_kV_per_mm": np.array(values), "sheet_weibull": stats}


def list_ebd_sheets(path: Path) -> list[str]:
    wb = openpyxl.load_workbook(path, read_only=True)
    names = wb.sheetnames
    wb.close()
    return names
