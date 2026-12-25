import sys
from pathlib import Path
import pandas as pd

# (name, width, fill value or None). Order = NASA word numbers 1..55.
COLUMNS = [
    ("year", 4, None), ("doy", 4, None), ("hour", 3, None),
    ("bartels", 5, 9999), ("imf_sc_id", 3, 99), ("plasma_sc_id", 3, 99),
    ("n_imf_pts", 4, 999), ("n_plasma_pts", 4, 999),
    ("B_avg", 6, 999.9), ("B_mag_of_avg", 6, 999.9),
    ("B_lat_gse", 6, 999.9), ("B_lon_gse", 6, 999.9),
    ("Bx", 6, 999.9), ("By_gse", 6, 999.9), ("Bz_gse", 6, 999.9),
    ("By_gsm", 6, 999.9), ("Bz_gsm", 6, 999.9),
    ("sig_B_avg", 6, 999.9), ("sig_B", 6, 999.9), ("sig_Bx", 6, 999.9),
    ("sig_By", 6, 999.9), ("sig_Bz", 6, 999.9),
    ("Tp", 9, 9999999.0), ("Np", 6, 999.9), ("Vsw", 6, 9999.0),
    ("flow_lon", 6, 999.9), ("flow_lat", 6, 999.9),
    ("Na_Np", 6, 9.999), ("P_flow", 6, 99.99),
    ("sig_T", 9, 9999999.0), ("sig_N", 6, 999.9), ("sig_V", 6, 9999.0),
    ("sig_phi_V", 6, 999.9), ("sig_theta_V", 6, 999.9), ("sig_Na_Np", 6, 9.999),
    ("E_field", 7, 999.99), ("plasma_beta", 7, 999.99), ("Alfven_mach", 6, 999.9),
    ("Kp", 3, 99), ("sunspot_R", 4, 999), ("Dst", 6, 99999), ("AE", 5, 9999),
    ("pflux_1MeV", 10, 999999.99), ("pflux_2MeV", 9, 999999.99),
    ("pflux_4MeV", 9, 999999.99), ("pflux_10MeV", 9, 999999.99),
    ("pflux_30MeV", 9, 999999.99), ("pflux_60MeV", 9, 999999.99),
    ("pflux_flag", 3, None),           # 0 is a real flag value, not a fill
    ("ap", 4, 999), ("f107", 6, 999.9), ("PC_N", 6, 999.9),
    ("AL", 6, 99999), ("AU", 6, 99999), ("mms_mach", 5, 99.9),
]
NAMES = [c[0] for c in COLUMNS]
WIDTHS = [c[1] for c in COLUMNS]
FILLS = {name: fill for name, _, fill in COLUMNS if fill is not None}
RECORD_LEN = sum(WIDTHS)  # 55 fields = 327 chars
MIN_VALID_RECORD_LEN = RECORD_LEN - 15  # allow minor trailing-space trimming


def validate_omni_dat_file(path) -> None:
    """Verify that `path` contains valid NASA OMNI2 fixed-width records."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"OMNI2 file not found: {path}")
    sample_lines = []
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.rstrip("\r\n")
            if stripped:
                sample_lines.append(stripped)
            if len(sample_lines) >= 20:
                break
    if not sample_lines:
        raise ValueError(f"OMNI2 file '{p.name}' is empty.")
    lengths = [len(s) for s in sample_lines]
    min_len = min(lengths)
    if min_len < MIN_VALID_RECORD_LEN:
        raise ValueError(
            f"Invalid OMNI2 .dat format in '{p.name}': found line length {min_len} chars, "
            f"expected ~{RECORD_LEN} chars (55 fixed-width NASA OMNI2 fields). "
            f"Ensure you downloaded the raw .dat file rather than a truncated or reformatted file."
        )


def read_omni_raw(path):
    """Validate and read fixed-width NASA OMNI2 records (fill values kept)."""
    validate_omni_dat_file(path)
    df = pd.read_fwf(path, widths=WIDTHS, names=NAMES, header=None)
    if df.empty:
        raise ValueError(f"OMNI2 file '{Path(path).name}' produced no rows.")
    for col in ("year", "doy", "hour"):
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any():
            raise ValueError(f"Invalid non-numeric '{col}' values in OMNI2 file '{Path(path).name}'.")
    if not df["doy"].between(1, 366).all() or not df["hour"].between(0, 23).all():
        raise ValueError(f"Out-of-range doy/hour values in OMNI2 file '{Path(path).name}'.")
    return df


def add_timestamp(df):
    """Hour field marks the first hour of the average, 0..23."""
    ts = (pd.to_datetime(df["year"].astype(int).astype(str) + "-01-01")
          + pd.to_timedelta(df["doy"] - 1, unit="D")
          + pd.to_timedelta(df["hour"], unit="h"))
    return df.assign(time=ts)


def inspect(df):
    print(f"Expected record length : {RECORD_LEN} chars, {len(NAMES)} columns")
    print(f"Rows                   : {len(df)}")
    df = add_timestamp(df)
    t = df["time"]
    print(f"Coverage               : {t.min()}  ->  {t.max()}")
    full = pd.date_range(t.min(), t.max(), freq="h")
    print(f"Expected hourly rows   : {len(full)}  (missing timestamps: {len(full.difference(t))})")
    print(f"Duplicate timestamps   : {t.duplicated().sum()}")
    print("\nFill-value (missing) counts for key columns:")
    key = ["B_avg", "Bz_gsm", "Tp", "Np", "Vsw", "P_flow", "E_field",
           "plasma_beta", "Alfven_mach", "Kp", "Dst", "AE"]
    rows = []
    for c in key:
        n = int((df[c] == FILLS[c]).sum())
        rows.append((c, FILLS[c], n, round(100 * n / len(df), 1)))
    print(pd.DataFrame(rows, columns=["column", "fill", "n_missing", "pct"]).to_string(index=False))
    print("\nRaw min/max (fill values will show up here, as expected):")
    print(df[["B_avg", "Bz_gsm", "Tp", "Np", "Vsw", "Dst"]].agg(["min", "max"]).T)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/omni2_2025.dat"
    raw = read_omni_raw(path)
    inspect(raw)
