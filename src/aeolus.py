"""Segment 7: end-to-end solar-wind anomaly detection from raw NASA OMNI files.

    python src/aeolus.py data/raw/omni2_2025.dat data/raw/omni2_2026.dat --train-years 2025
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import detect
from clean_omni import clean
from detect_ml import MLDetector
from intervals import describe, evaluate, find_intervals
from event_probability import attribute_anomaly_types
from literature_events import detect_events as detect_literature_events

PLOT_COLS = [("Vsw", "Vsw (km/s)"), ("Np", "Np (cm$^{-3}$)"), ("B_avg", "|B| (nT)"),
             ("Bz_gsm", "Bz GSM (nT)"), ("Dst", "Dst (nT)")]
COLORS = {"stat": "tab:red", "ml": "tab:blue", "both": "tab:purple"}


def rounded(df, nd=3):
    """Round numeric columns only (datetime columns are left alone)."""
    out = df.copy()
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(nd)
    return out


def load_files(paths):
    frames, removed_total = [], {}
    for p in paths:
        df, removed = clean(p)
        frames.append(df)
        for k, v in removed.items():
            removed_total[k] = removed_total.get(k, 0) + v
    df = pd.concat(frames).sort_index()
    if df.index.duplicated().any():
        raise ValueError("duplicate timestamps across input files (overlapping years?)")
    return df, removed_total


def run_detectors(df, mode="retrospective", train_years=None, flag_rate=0.035,
                  *, window=detect.WINDOW, z_threshold=detect.Z_THRESHOLD,
                  bz_limit=detect.BZ_LIMIT):
    scored = detect.score(df, mode, window=window, z_threshold=z_threshold, bz_limit=bz_limit)
    years = scored.index.year
    train = scored[years.isin(train_years)] if train_years else scored
    if int(train["z_Vsw"].notna().sum()) < 24:
        scored["ml_score"] = np.nan
        scored["flag_ml"] = False
        scored["flag_any"] = scored["flag"]
        return scored, None
    ml = MLDetector(flag_rate=flag_rate).fit(train)
    scored = ml.score(scored)
    scored.loc[scored["flag_ml"] & ~scored["flag"], "driver"] = "ML (multivariate)"
    scored["flag_any"] = scored["flag"] | scored["flag_ml"]
    return scored, ml


def build_catalogue(scored, calibrated_hourly=None):
    ivs = find_intervals(scored["flag_any"])
    cat = describe(scored, ivs)
    if cat.empty:
        return cat
    n_stat, n_ml = [], []
    for s, e in zip(cat["start"], cat["end"]):
        seg = scored.loc[s:e]
        n_stat.append(int(seg["flag"].sum()))
        n_ml.append(int(seg["flag_ml"].sum()))
    cat["n_stat_h"], cat["n_ml_h"] = n_stat, n_ml
    cat["detected_by"] = np.select(
        [(cat.n_stat_h > 0) & (cat.n_ml_h > 0), cat.n_stat_h > 0], ["both", "stat"], "ml")
    cat = cat.drop(columns=["n_flagged_h"])
    cat = attribute_anomaly_types(scored, cat, calibrated_hourly=calibrated_hourly)
    return cat


def per_year_metrics(scored):
    rows = []
    for year, g in scored.groupby(scored.index.year):
        for name, col in [("statistical", "flag"), ("isolation_forest", "flag_ml"),
                          ("either", "flag_any")]:
            rows.append({"year": year, "detector": name, **evaluate(g, col)})
    return pd.DataFrame(rows)


def overlap_stats(scored, cat):
    a, b = scored["flag"], scored["flag_ml"]
    inter, union = int((a & b).sum()), int((a | b).sum())
    return {
        "stat_hours": int(a.sum()), "ml_hours": int(b.sum()),
        "both_hours": inter, "hour_jaccard": round(inter / union, 3) if union else np.nan,
        "intervals_total": len(cat),
        **{f"intervals_{k}": int((cat.detected_by == k).sum()) for k in ["stat", "ml", "both"]},
    }


def write_summary(path, args, scored, cat, removed, ml):
    ym = per_year_metrics(scored)
    ov = overlap_stats(scored, cat)
    cfg = scored.attrs.get("settings", {})
    L = []
    L.append("AEOLUS solar-wind anomaly detection - run summary")
    L.append("=" * 60)
    L.append(f"Input files        : {', '.join(Path(p).name for p in args.files)}")
    L.append(f"Hourly rows        : {len(scored)}  "
             f"({scored.index.min()} -> {scored.index.max()})")
    L.append(f"Out-of-range values set to NaN: {removed}")
    L.append("Valid-data share   : " + ", ".join(
        f"{c} {100 * scored[c].notna().mean():.1f}%" for c in ["Vsw", "Np", "Tp", "B_avg", "Bz_gsm", "Dst"]))
    L.append("")
    L.append("SETTINGS")
    L.append(f"  baseline mode        : {args.mode}")
    L.append(f"  window / min periods : {cfg.get('window', detect.WINDOW)} / {cfg.get('min_periods', detect.MIN_PERIODS)} h")
    L.append(f"  |z| threshold        : {cfg.get('z_threshold', detect.Z_THRESHOLD)}   (score = max over {detect.SCORE_COLS})")
    L.append(f"  Bz rule              : Bz <= {cfg.get('bz_limit', detect.BZ_LIMIT):g} nT for >= {cfg.get('bz_min_hours', detect.BZ_MIN_HOURS)} h")
    L.append(f"  Isolation Forest     : flag rate {args.flag_rate}, trained on "
             f"{args.train_years or 'all input years'}, threshold {ml.threshold:.4f}")
    L.append("  interval merge gap / min flagged hours : 6 h / 2 h")
    L.append("")
    L.append("DETECTORS VS Dst (storm = Dst <= -50 nT; Dst never used by the detectors)")
    L.append(ym.to_string(index=False))
    L.append("")
    L.append("STAT VS ML AGREEMENT")
    L += [f"  {k:20s}: {v}" for k, v in ov.items()]
    L.append("")
    L.append("CATALOGUE")
    L.append(f"  intervals: {len(cat)}   geoeffective (Dst <= -50 within interval+24 h): "
             f"{int(cat.geoeffective.sum())}")
    if "most_likely_type" in cat.columns:
        L.append("  by unified physics attribution (Li et al. 2021 + Background/Unknown):")
        L += ["    " + s for s in cat.most_likely_type.value_counts().to_string().splitlines()]
    if "periodicity_flag" in cat.columns:
        L.append("  by shuffle-tested periodicity (~27.3d Carrington rotation):")
        L += ["    " + s for s in cat.periodicity_flag.value_counts().to_string().splitlines()]
        if "recurrence_p_value" in cat.columns and cat["recurrence_p_value"].notna().any():
            L.append(f"    catalogue recurrence p-value = {cat['recurrence_p_value'].iloc[0]:.4f}, "
                     f"z = {cat['recurrence_z_score'].iloc[0]:.2f}")
    L.append("  by storm class:")
    L += ["    " + s for s in cat.storm_class.value_counts().to_string().splitlines()]
    L.append("")
    L.append("TOP 10 INTERVALS BY Dst MINIMUM")
    top = cat.sort_values("Dst_min").head(10)[
        ["id", "start", "duration_h", "Vsw_max", "B_max", "Bz_min", "Dst_min",
         "most_likely_type", "top_probability_pct", "detected_by"]]
    L.append(rounded(top, 1).to_string(index=False))
    path.write_text("\n".join(L) + "\n")
    return "\n".join(L)


def shade(ax, cat, t0=None, t1=None):
    for _, r in cat.iterrows():
        if t0 is not None and (r.end < t0 or r.start > t1):
            continue
        ax.axvspan(r.start, r.end + pd.Timedelta(hours=1), color=COLORS[r.detected_by],
                   alpha=0.25, lw=0)


def plot_year(scored, cat, year, path):
    g = scored[scored.index.year == year]
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(14, 10))
    for ax, (col, lab) in zip(axes, PLOT_COLS):
        ax.plot(g.index, g[col], lw=0.5, color="0.2")
        ax.set_ylabel(lab)
        shade(ax, cat, g.index.min(), g.index.max())
    axes[3].axhline(0, color="k", lw=0.5)
    axes[4].axhline(-50, color="orange", ls=":", lw=1)
    axes[0].set_title(f"{year}: anomalous intervals (red = statistical, blue = ML, "
                      "purple = both); orange line = Dst -50 nT")
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_event(scored, r, path, days=3):
    t0, t1 = r.start - pd.Timedelta(days=days), r.end + pd.Timedelta(days=days)
    g = scored.loc[t0:t1]
    fig, axes = plt.subplots(6, 1, sharex=True, figsize=(11, 10))
    for ax, (col, lab) in zip(axes[:5], PLOT_COLS):
        ax.plot(g.index, g[col], lw=0.8)
        ax.set_ylabel(lab)
        ax.axvspan(r.start, r.end + pd.Timedelta(hours=1), color=COLORS[r.detected_by], alpha=0.25)
    axes[3].axhline(0, color="k", lw=0.5)
    axes[4].axhline(-50, color="orange", ls=":")
    axes[5].plot(g.index, g["score"], lw=0.8, label="stat score")
    axes[5].plot(g.index, g["ml_score"] * 10, lw=0.8, label="ML score x10")
    axes[5].axhline(detect.Z_THRESHOLD, color="r", ls="--", lw=0.6)
    axes[5].legend(loc="upper right", fontsize=7)
    axes[0].set_title(f"Interval {int(r.id)}: {r.start:%Y-%m-%d %H:%M} -> {r.end:%Y-%m-%d %H:%M} | "
                      f"{r.most_likely_type} | Dst min {r.Dst_min:.0f} nT | {r.detected_by}")
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("files", nargs="+", help="raw OMNI2 hourly .dat file(s)")
    ap.add_argument("--mode", default="retrospective", choices=["retrospective", "realtime"])
    ap.add_argument("--train-years", type=int, nargs="*", default=None)
    ap.add_argument("--flag-rate", type=float, default=0.035)
    ap.add_argument("--out-processed", default="data/processed")
    ap.add_argument("--out-results", default="results")
    ap.add_argument("--out-events", default="data/events")
    ap.add_argument("--events", type=int, default=8, help="number of event zoom plots")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)

    for p in args.files:
        if not Path(p).is_file():
            raise SystemExit(f"file not found: {p}")
    proc, res, event_dir = Path(args.out_processed), Path(args.out_results), Path(args.out_events)
    proc.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    event_dir.mkdir(parents=True, exist_ok=True)

    df, removed = load_files(args.files)
    y0, y1 = df.index.year.min(), df.index.year.max()
    tag = args.tag or (f"{y0}" if y0 == y1 else f"{y0}-{y1}")
    if args.mode == "realtime":
        tag += "_realtime"

    scored, ml = run_detectors(df, args.mode, args.train_years, args.flag_rate)
    cat = build_catalogue(scored)
    literature_events = detect_literature_events(df)

    df.to_csv(proc / f"omni_{tag}_clean.csv", index_label="time")
    scored.to_csv(proc / f"omni_{tag}_scored.csv", index_label="time")
    rounded(cat).to_csv(res / f"intervals_{tag}.csv", index=False)
    literature_path = event_dir / f"omni_{tag}_literature_events.csv"
    literature_events.to_csv(literature_path, index=False)
    text = write_summary(res / f"summary_{tag}.txt", args, scored, cat, removed, ml)
    print(text)

    for year in sorted(set(scored.index.year)):
        plot_year(scored, cat, year, res / f"overview_{tag}_{year}.png")
    ev_dir = res / f"events_{tag}"
    ev_dir.mkdir(exist_ok=True)
    for old in ev_dir.glob("interval_*.png"):
        old.unlink()
    for _, r in cat.dropna(subset=["Dst_min"]).sort_values("Dst_min").head(args.events).iterrows():
        plot_event(scored, r, ev_dir / f"interval_{int(r.id):03d}.png")
    print(f"\nWrote outputs for tag '{tag}' to {proc}/, {res}/ and {literature_path}")


if __name__ == "__main__":
    main()
