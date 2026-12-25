import sys
from pathlib import Path

import numpy as np
import pandas as pd

from inspect_omni import FILLS, add_timestamp, read_omni_raw

# Columns we keep for the anomaly detector (plus Kp/Dst/AE for geomagnetic checks)
KEEP = ["Vsw", "Np", "Tp", "B_avg", "Bx", "By_gsm", "Bz_gsm", "Na_Np",
        "P_flow", "E_field", "plasma_beta", "Alfven_mach", "sunspot_R",
        "Kp", "Dst", "AE"]

# Loose physical limits: anything outside is almost certainly a bad measurement,
# not a real event. (Real CMEs stay well inside these.)
LIMITS = {
    "Vsw": (200, 1500),      # km/s
    "Np": (0.01, 100),       # cm^-3
    "Tp": (1e3, 1e7),        # K
    "B_avg": (0, 100),       # nT
    "Bz_gsm": (-100, 100),   # nT
}


def replace_fills(df):
    """Return a copy where every known NASA OMNI2 fill code is replaced with NaN."""
    out = df.copy()
    for name, fill in FILLS.items():
        if name in out.columns:
            col = pd.to_numeric(out[name], errors="coerce")
            out[name] = col.where(col != fill, np.nan)
    return out


def range_check(df):
    """Set out-of-range values to NaN; return cleaned df and counts removed."""
    out = df.copy()
    removed = {}
    for name, (lo, hi) in LIMITS.items():
        if name not in out.columns:
            continue
        bad = out[name].notna() & ((out[name] < lo) | (out[name] > hi))
        removed[name] = int(bad.sum())
        out.loc[bad, name] = np.nan
    return out, removed


def gap_summary(series):
    """Lengths (in hours) of each consecutive run of NaN in a series."""
    is_na = series.isna()
    run_id = (is_na != is_na.shift()).cumsum()
    runs = is_na.groupby(run_id).agg(["first", "size"])
    return runs.loc[runs["first"], "size"].tolist()


def prepare_hourly_timeline(df):
    """Remove exact duplicate rows, reject conflicting duplicates, add missing hours."""
    if df.empty:
        raise ValueError("The input contains no records.")

    input_rows = len(df)
    duplicate_mask = df.index.duplicated(keep=False)
    duplicate_groups = int(df.index[duplicate_mask].nunique())
    duplicate_extra_rows = int(df.index.duplicated(keep="first").sum())
    duplicate_pct = 100 * duplicate_extra_rows / input_rows

    exact_duplicates = df.reset_index().duplicated(keep="first")
    dropped_exact = int(exact_duplicates.sum())
    if dropped_exact:
        df = df.loc[~exact_duplicates.to_numpy()]

    duplicated = df.index.duplicated(keep=False)
    if duplicated.any():
        examples = df.index[duplicated].unique()[:5].astype(str).tolist()
        n_groups = int(df.index[duplicated].nunique())
        conflict_rows = int(df.index.duplicated(keep="first").sum())
        conflict_pct = 100 * conflict_rows / input_rows
        raise ValueError(
            f"Found {n_groups} conflicting duplicate timestamps "
            f"({conflict_rows} extra rows, {conflict_pct:.2f}% of {input_rows} input rows); "
            f"resolve them before cleaning. Examples: {examples}"
        )

    df = df.sort_index()
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", name=df.index.name)
    missing_times = full.difference(df.index)
    missing_time_pct = 100 * len(missing_times) / len(full) if len(full) else 0.0
    quality = {
        "input_rows": input_rows,
        "duplicate_timestamp_groups": duplicate_groups,
        "duplicate_extra_rows": duplicate_extra_rows,
        "duplicate_extra_rows_pct": duplicate_pct,
        "exact_duplicate_rows_removed": dropped_exact,
        "conflicting_duplicate_timestamps": 0,
        "missing_timestamps_inserted": len(missing_times),
        "missing_timestamps_pct": missing_time_pct,
        "missing_timestamp_examples": [str(t) for t in missing_times[:10]],
    }
    return df.reindex(full), quality


def clean_dataframe(df: pd.DataFrame):
    """Clean an already-parsed DataFrame (e.g. from CSV upload).

    Applies fill-code replacement across all known OMNI2 columns (including Bx,
    Alfven_mach, plasma_beta), deduplicates/reindexes onto a complete hourly
    timeline, and runs physical range checks.
    Returns (cleaned_df, removed_counts, quality_report).
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a DatetimeIndex named 'time'.")
    out = df.copy()
    out.index.name = "time"
    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = replace_fills(out)
    out = out.sort_index()
    out, quality = prepare_hourly_timeline(out)
    out, removed = range_check(out)
    return out, removed, quality


def save_dat(df, path):
    """Write a whitespace-separated, column-aligned text file."""
    out = df.copy()
    out.index = out.index.strftime("%Y-%m-%dT%H:%M:%S")
    out.index.name = "time"
    out = out.reset_index()
    text = out.to_string(index=False, float_format=lambda x: f"{x:.2f}",
                         na_rep="NaN")
    Path(path).write_text("# " + text + "\n")


def read_clean_dat(path):
    """Read a file written by save_dat back into a DataFrame."""
    df = pd.read_csv(path, sep=r"\s+", comment=None, skiprows=1,
                     header=None, na_values=["NaN"])
    with open(path) as fh:
        names = fh.readline().lstrip("# ").split()
    df.columns = ["time"] + [n for n in names if n != "time"]
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def clean_with_quality(raw_path):
    """Read and clean a raw OMNI2 .dat file; return (df, removed, quality)."""
    raw = read_omni_raw(raw_path)
    df = add_timestamp(raw).set_index("time")
    df, removed, quality = clean_dataframe(df)
    keep_cols = [c for c in KEEP if c in df.columns]
    return df[keep_cols], removed, quality


def clean(raw_path):
    """Read and clean a raw OMNI2 .dat file; return (df, removed)."""
    df, removed, quality = clean_with_quality(raw_path)
    df.attrs["quality_report"] = quality
    return df, removed


if __name__ == "__main__":
    raw_path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/omni2_2025.dat")
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    df, removed, quality = clean_with_quality(raw_path)
    stem = raw_path.stem

    lines = [f"Cleaning report for {raw_path.name}",
             f"Rows: {len(df)}   Range: {df.index.min()} -> {df.index.max()}",
             f"Input rows: {quality.get('input_rows', len(df))}",
             f"Duplicate timestamp groups: {quality.get('duplicate_timestamp_groups', 0)}",
             f"Duplicate extra rows: {quality.get('duplicate_extra_rows', 0)} "
             f"({quality.get('duplicate_extra_rows_pct', 0.0):.2f}% of input rows)",
             f"Exact duplicate rows removed: {quality.get('exact_duplicate_rows_removed', 0)}",
             f"Conflicting duplicate timestamps: {quality.get('conflicting_duplicate_timestamps', 0)}",
             f"Missing hourly timestamps inserted: {quality.get('missing_timestamps_inserted', 0)} "
             f"({quality.get('missing_timestamps_pct', 0.0):.2f}% of expected timeline)",
             "Missing timestamp examples: " + (", ".join(quality.get("missing_timestamp_examples", [])) or "none"),
             "", "Out-of-range values set to NaN:"]
    lines += [f"  {k}: {v}" for k, v in removed.items()]
    lines += ["", f"{'column':12s} {'n_missing':>9s} {'pct':>5s} {'n_gaps':>6s} {'longest_gap_h':>13s}"]
    for c in KEEP:
        gaps = gap_summary(df[c])
        lines.append(f"{c:12s} {int(df[c].isna().sum()):9d} "
                     f"{100*df[c].isna().mean():5.1f} {len(gaps):6d} {max(gaps, default=0):13d}")
    report = "\n".join(lines)
    print(report)

    df.to_csv(out_dir / f"{stem}_clean.csv", index_label="time")
    save_dat(df, out_dir / f"{stem}_clean.dat")
    (out_dir / f"{stem}_cleaning_report.txt").write_text(report + "\n")
    print(f"\nSaved to {out_dir}/")
