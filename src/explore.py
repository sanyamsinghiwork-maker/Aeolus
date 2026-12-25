"""Segment 4: explore the cleaned OMNI data.

Makes plots and a summary table in results/:
  overview_2025.png      stacked time series with known events marked
  histograms_2025.png    distributions (raw and log scale)
  rolling_median_Vsw.png 27-day rolling median of speed (does "normal" drift?)
  zoom_<date>.png        5-day zoom around each event
  summary_stats.csv      mean, median, MAD, skew per column

Usage (from the project root):
  python src/explore.py data/processed/omni2_2025_clean.csv results
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # draw to files; no window needed
import matplotlib.pyplot as plt

COLS = ["Vsw", "Np", "B_avg", "Bz_gsm", "Dst"]
UNITS = {"Vsw": "km/s", "Np": "cm$^{-3}$", "B_avg": "nT", "Bz_gsm": "nT", "Dst": "nT"}
EVENTS = ["2025-06-01", "2025-11-12"]      # found in the data: peak speed, min Bz


REQUIRED = ["Vsw", "Np", "Tp", "B_avg", "Bz_gsm", "Dst"]


def load(path):
    """Read the cleaned CSV and fail loudly if it is not what we expect."""
    df = pd.read_csv(path, index_col="time", parse_dates=True)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"{path}: 'time' column was not parsed as dates")
    return df


def stacked_plot(df, ax_list, events):
    for ax, col in zip(ax_list, COLS):
        ax.plot(df.index, df[col], lw=0.6)
        ax.set_ylabel(f"{col}\n({UNITS[col]})")
        for e in events:                                   # loop inside a loop
            ax.axvline(pd.Timestamp(e), color="red", ls="--", lw=0.8)
    ax_list[COLS.index("Bz_gsm")].axhline(0, color="k", lw=0.5)   # north/south divider
    ax_list[COLS.index("Dst")].axhline(-50, color="orange", lw=0.8, ls=":")  # storm level


def overview(df, out):
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(12, 10))
    stacked_plot(df, axes, EVENTS)
    axes[0].set_title("OMNI hourly solar wind and Dst, 2025 (red = events, orange = Dst -50 nT)")
    plt.tight_layout()
    fig.savefig(out / "overview_2025.png", dpi=150)
    plt.close(fig)


def log10_positive(series):
    """log10 of the strictly positive, non-missing values only.

    log10 of 0 is -inf and of a negative number is NaN, so those are dropped.
    """
    x = series.dropna()
    return np.log10(x[x > 0])


def histograms(df, out):
    fig, axes = plt.subplots(2, 5, figsize=(16, 6))
    for i, col in enumerate(COLS):
        axes[0, i].hist(df[col].dropna(), bins=60)
        axes[0, i].set_title(col)
        # bottom row: log10 for the strongly skewed positive variables
        if col in ("Np", "Vsw", "B_avg"):
            axes[1, i].hist(log10_positive(df[col]), bins=60)
            axes[1, i].set_title(f"log10({col})")
        else:
            axes[1, i].axis("off")
    # Tp is skewed too, show it in the free slot of the bottom row
    axes[1, 3].axis("on")
    axes[1, 3].hist(log10_positive(df["Tp"]), bins=60)
    axes[1, 3].set_title("log10(Tp)")
    plt.tight_layout()
    fig.savefig(out / "histograms_2025.png", dpi=150)
    plt.close(fig)


def summary_table(df):
    rows = {}
    for col in df.columns:
        x = df[col].dropna()
        med = x.median()
        mad = (x - med).abs().median()
        rows[col] = {"mean": x.mean(), "median": med, "std": x.std(),
                     "MAD": mad, "robust_sigma": 1.4826 * mad, "skew": x.skew(),
                     "min": x.min(), "max": x.max()}
    return pd.DataFrame(rows).T


def rolling_plot(df, out):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(df.index, df["Vsw"], lw=0.4, color="lightgray", label="hourly")
    ax.plot(df.index, df["Vsw"].rolling("27D", min_periods=24).median(),
            color="C0", label="27-day rolling median")
    q = df["Vsw"].rolling("27D", min_periods=24)
    # .to_numpy() avoids type problems in some matplotlib/pandas versions
    ax.fill_between(df.index.to_numpy(), q.quantile(0.1).to_numpy(),
                    q.quantile(0.9).to_numpy(), alpha=0.2, label="10-90% range")
    ax.set_ylabel("Vsw (km/s)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out / "rolling_median_Vsw.png", dpi=150)
    plt.close(fig)


def zoom(df, event, out, days=3):
    t0 = pd.Timestamp(event)
    sub = df.loc[t0 - pd.Timedelta(days=days): t0 + pd.Timedelta(days=days)]
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(11, 9))
    stacked_plot(sub, axes, [event])
    axes[0].set_title(f"Zoom: {event} +/- {days} days")
    plt.tight_layout()
    fig.savefig(out / f"zoom_{event}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    csv = Path(sys.argv[1] if len(sys.argv) > 1 else "data/processed/omni2_2025_clean.csv")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "results")
    out.mkdir(parents=True, exist_ok=True)

    df = load(csv)
    print("Loaded", df.shape, df.index.min(), "->", df.index.max())

    overview(df, out)
    histograms(df, out)
    rolling_plot(df, out)
    for e in EVENTS:
        zoom(df, e, out)

    stats = summary_table(df)
    stats.round(2).to_csv(out / "summary_stats.csv")
    print("\n", stats.round(2).to_string())
    print(f"\nSaved plots and summary_stats.csv to {out}/")
