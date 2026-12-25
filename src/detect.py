"""Segment 5: statistical (rolling robust z-score) anomaly detector.

For each hour and each parameter we ask: how far is the value from the local
"normal" (rolling median), measured in units of local variation (rolling MAD)?

    robust_z = 0.6745 * (x - rolling_median) / rolling_MAD

All detector parameters (window, z_threshold, bz_limit, bz_min_hours,
min_periods) are accepted explicitly by `score()` so callers never need to
mutate module globals.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- default settings (override via score() kwargs) -------------------------
WINDOW = "27D"
MIN_PERIODS = 24 * 7          # need >= 7 days of valid data in the window
Z_THRESHOLD = 3.5
LOG_COLS = ["Np", "Tp", "B_avg"]            # scored on a log10 scale
SCORE_COLS = ["Vsw", "Np", "Tp", "B_avg"]   # combined into the anomaly score
BZ_LIMIT = -10.0              # nT
BZ_MIN_HOURS = 3
DIRECTION = {"Vsw": "both", "Np": "both", "Tp": "both", "B_avg": "both"}
MIN_SPREAD = {"Vsw": 5.0, "Np": 0.03, "Tp": 0.03, "B_avg": 0.02, "Bz_gsm": 0.3}
SENTINELS = {"Vsw": 9999.0, "Np": 999.9, "Tp": 9999999.0, "B_avg": 999.9,
             "Bz_gsm": 999.9, "Dst": 99999.0}
REQUIRED = ["Vsw", "Np", "Tp", "B_avg", "Bz_gsm", "Dst"]
# -----------------------------------------------------------------------------


def validate(df):
    """Check inputs, convert fill codes to NaN, return a complete hourly frame."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("index must be a DatetimeIndex (read with index_col='time', parse_dates=True)")
    if df.index.duplicated().any():
        raise ValueError(f"{int(df.index.duplicated().sum())} duplicate timestamps")
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()

    df = df.copy()
    for col, fill in SENTINELS.items():
        n = int((df[col] == fill).sum())
        if n:
            df.loc[df[col] == fill, col] = np.nan

    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full)
    df.index.name = "time"
    return df


def mad(x):
    """Median absolute deviation of an array (ignores NaN)."""
    med = np.nanmedian(x)
    return np.nanmedian(np.abs(x - med))


def to_log10(series):
    """log10 of positive values; zero/negative become NaN instead of -inf."""
    return np.log10(series.where(series > 0))


def robust_z(series, min_spread, mode, window=WINDOW, min_periods=MIN_PERIODS):
    """Rolling robust z-score. Returns (z, number_of_hours_where_floor_applied)."""
    n_valid = int(series.notna().sum())
    eff_min = min(min_periods, max(6, n_valid // 3)) if n_valid > 0 else min_periods
    if mode == "realtime":
        roll = series.shift(1).rolling(window, min_periods=eff_min)
    elif mode == "retrospective":
        roll = series.rolling(window, center=True, min_periods=eff_min)
    else:
        raise ValueError("mode must be 'retrospective' or 'realtime'")
    med = roll.median()
    spread = roll.apply(mad, raw=True)
    floored = int((spread < min_spread).sum())
    z = 0.6745 * (series - med) / spread.clip(lower=min_spread)
    return z, floored


def sustained(mask, min_len):
    """Keep runs of True lasting >= min_len consecutive rows (= hours)."""
    run_id = (mask != mask.shift()).cumsum()
    run_len = mask.groupby(run_id).transform("size")
    return mask & (run_len >= min_len)


def score(df, mode="retrospective", *, window=WINDOW, z_threshold=Z_THRESHOLD,
          bz_limit=BZ_LIMIT, bz_min_hours=BZ_MIN_HOURS, min_periods=MIN_PERIODS):
    """Score hourly OMNI data without mutating module globals."""
    out = validate(df)
    assert (out.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()

    floor_hits = {}
    for col in SCORE_COLS + ["Bz_gsm"]:
        x = to_log10(out[col]) if col in LOG_COLS else out[col]
        out[f"z_{col}"], floor_hits[col] = robust_z(
            x, MIN_SPREAD[col], mode, window=window, min_periods=min_periods
        )

    mag = pd.DataFrame(index=out.index)
    for col in SCORE_COLS:
        z = out[f"z_{col}"]
        mag[col] = z.abs() if DIRECTION[col] == "both" else z.clip(lower=0)
    out["score"] = mag.max(axis=1)
    out["driver"] = mag.fillna(-1).idxmax(axis=1)
    out.loc[out["score"].isna(), "driver"] = ""

    out["flag_z"] = (out["score"] > z_threshold).fillna(False)
    south = (out["Bz_gsm"] <= bz_limit).fillna(False)
    out["flag_bz"] = sustained(south, bz_min_hours)
    out["flag"] = out["flag_z"] | out["flag_bz"]
    out.loc[out["flag_bz"] & ~out["flag_z"], "driver"] = "Bz_sustained"
    out.loc[~out["flag"], "driver"] = ""
    out.attrs["floor_hits"] = floor_hits
    out.attrs["mode"] = mode
    out.attrs["settings"] = {
        "window": window,
        "z_threshold": z_threshold,
        "bz_limit": bz_limit,
        "bz_min_hours": bz_min_hours,
        "min_periods": min_periods,
    }
    return out


def summarise(out):
    n = len(out)
    print(f"Mode: {out.attrs.get('mode', 'unknown')}")
    print(f"Hours scored (score available): {int(out['score'].notna().sum())} of {n}")
    print(f"Hours where the MIN_SPREAD floor applied: {out.attrs.get('floor_hits', {})}")
    nflag = int(out["flag"].sum())
    print(f"Flagged hours: {nflag}  ({100 * nflag / n:.1f}%)")
    print(f"  by z-score   : {int(out['flag_z'].sum())}")
    print(f"  by Bz rule   : {int(out['flag_bz'].sum())}")
    if nflag == 0:
        print("No hours flagged: nothing to summarise (try a lower z_threshold).")
        return
    print("\nFlagged hours by driver:")
    print(out.loc[out["flag"], "driver"].value_counts().to_string())

    storm = out["Dst"] < -50
    valid = out["Dst"].notna()
    fl, nf = out["flag"] & valid, ~out["flag"] & valid
    print("\nSanity check against Dst (not used by the detector):")
    print(f"  P(Dst < -50)           overall : {100 * storm[valid].mean():.1f}%")
    print(f"  P(Dst < -50 | flagged)         : {100 * storm[fl].mean():.1f}%")
    if nf.any():
        print(f"  P(Dst < -50 | not flagged)     : {100 * storm[nf].mean():.1f}%")
    print("\nTop 10 hours by combined score:")
    cols = ["Vsw", "Np", "Tp", "B_avg", "Bz_gsm", "Dst", "score", "driver"]
    print(out.nlargest(10, "score")[cols].round(2).to_string())


def plot_flags(out, path):
    cfg = out.attrs.get("settings", {})
    z_thr = cfg.get("z_threshold", Z_THRESHOLD)
    bz_lim = cfg.get("bz_limit", BZ_LIMIT)
    bz_min = cfg.get("bz_min_hours", BZ_MIN_HOURS)
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(12, 10))
    for ax, col in zip(axes[:4], ["Vsw", "Np", "B_avg", "Bz_gsm"]):
        ax.plot(out.index, out[col], lw=0.5, color="C0")
        f = out.loc[out["flag"] & out[col].notna(), col]
        ax.scatter(f.index, f, s=6, color="red", zorder=3)
        ax.set_ylabel(col)
    axes[0].set_title(f"Statistical detector ({out.attrs.get('mode', '')}): red = flagged hours "
                      f"(|z| > {z_thr} or Bz <= {bz_lim:g} nT for >= {bz_min} h)")
    axes[4].plot(out.index, out["score"], lw=0.5, color="gray")
    axes[4].axhline(z_thr, color="red", ls="--", lw=0.8)
    axes[4].set_ylabel("combined\nscore")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    csv = Path(sys.argv[1] if len(sys.argv) > 1 else "data/processed/omni2_2025_clean.csv")
    proc = Path(sys.argv[2] if len(sys.argv) > 2 else "data/processed")
    res = Path(sys.argv[3] if len(sys.argv) > 3 else "results")
    mode = sys.argv[4] if len(sys.argv) > 4 else "retrospective"
    proc.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv, index_col="time", parse_dates=True)
    out = score(df, mode)

    stem = csv.stem.replace("_clean", "")
    suffix = "" if mode == "retrospective" else f"_{mode}"
    scored_path = proc / f"{stem}_scored{suffix}.csv"
    plot_path = res / f"{stem}_stat_flags{suffix}.png"
    out.to_csv(scored_path, index_label="time")
    plot_flags(out, plot_path)
    summarise(out)
    print(f"\nSaved {scored_path} and {plot_path}")
