"""Segments 6-7 helpers: turn hourly flags into an interval catalogue.

  find_intervals   merge flagged hours into continuous anomalous intervals
  describe         per-interval properties, Dst response, and periodicity test
  find_storms      geomagnetic storms from Dst (used as an independent check)
  evaluate         flag rate, storm recall and interval precision for one flag

Uses unified Li et al. (2021) physics from `physics.py` (Lopez & Freeman Eq. 1
Tex and proton-only beta <= 0.1 Eq. 2). Periodicity is evaluated with a Monte
Carlo shuffle test against random timestamps over the same data span.
"""
import numpy as np
import pandas as pd

from physics import LOW_BETA_MAX, LOW_TP_RATIO_MAX, expected_temperature_k, proton_plasma_beta

STORM_DST = -50.0       # nT, moderate storm (Gonzalez et al. 1994)
POST_HOURS = 24         # Dst is searched from interval start to end + this
MERGE_GAP_H = 6         # flagged runs closer than this are one interval
MIN_HOURS = 2           # drop isolated single-hour flags
BASELINE_DAYS = 13.5    # half window used for the "normal" level
CARRINGTON_DAYS = 27.2753
MIN_RECURRENCE_SPAN_DAYS = 3.0 * CARRINGTON_DAYS  # >= 3 rotations (~81.8 d)


# ---------------------------------------------------------------- intervals
def find_intervals(flag, merge_gap=MERGE_GAP_H, min_hours=MIN_HOURS):
    """Return list of (start, end) timestamps (inclusive) of anomalous intervals."""
    f = flag.fillna(False).astype(bool)
    if not f.any():
        return []
    run_id = (f != f.shift()).cumsum()
    runs = [(g.index[0], g.index[-1]) for _, g in f[f].groupby(run_id[f])]
    merged = [list(runs[0])]
    for s, e in runs[1:]:
        gap_h = (s - merged[-1][1]) / pd.Timedelta(hours=1) - 1
        if gap_h <= merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    out = []
    for s, e in merged:
        n_flagged = int(f.loc[s:e].sum())
        if n_flagged >= min_hours:
            out.append((s, e))
    return out


# ------------------------------------------------------------- Dst response
def dst_class(dmin):
    if pd.isna(dmin):
        return "no data"
    if dmin <= -250:
        return "super-intense"
    if dmin <= -100:
        return "intense"
    if dmin <= -50:
        return "moderate"
    if dmin <= -30:
        return "weak"
    return "none"


def find_storms(dst, threshold=STORM_DST, merge_gap=12):
    """Storm events: runs of Dst <= threshold, merged if closer than merge_gap h."""
    below = (dst <= threshold).fillna(False)
    ivs = find_intervals(below, merge_gap=merge_gap, min_hours=1)
    rows = []
    for s, e in ivs:
        seg = dst.loc[s:e]
        rows.append({"start": s, "end": e, "t_min": seg.idxmin(), "dst_min": seg.min()})
    return pd.DataFrame(rows, columns=["start", "end", "t_min", "dst_min"])


# ------------------------------------------------------- physical metrics
def expected_Tp(v):
    """Unified Li et al. (2021) Eq. 1 / Lopez & Freeman (1986) expected Tp (K)."""
    return expected_temperature_k(v)


def _baseline(df, start, end, col):
    """Level of `col` in the +/-13.5 day window, EXCLUDING the interval itself."""
    w = df.loc[start - pd.Timedelta(days=BASELINE_DAYS):
               end + pd.Timedelta(days=BASELINE_DAYS), col]
    w = w.drop(w.loc[start:end].index)
    return w.median() if len(w.dropna()) > 24 else np.nan


def _interval_metrics(df, start, end):
    """Compute interval-level physical summary metrics using Li et al. (2021) formulas."""
    seg = df.loc[start:end]
    ev = {}
    tex = expected_temperature_k(seg["Vsw"])
    ratio = seg["Tp"] / tex
    ev["frac_lowT"] = float((ratio <= LOW_TP_RATIO_MAX).sum() / max(ratio.notna().sum(), 1))
    beta_p = proton_plasma_beta(seg)
    ev["frac_lowbeta"] = float((beta_p <= LOW_BETA_MAX).sum() / max(beta_p.notna().sum(), 1))
    n0 = _baseline(df, start, end, "Np")
    v0 = _baseline(df, start, end, "Vsw")
    ev["Np_ratio"] = float(seg["Np"].max() / n0) if pd.notna(n0) and n0 > 0 else np.nan
    ev["V_excess"] = float(seg["Vsw"].max() - v0) if pd.notna(v0) else np.nan
    return ev


# ------------------------------------------------------------- periodicity
def tag_periodicity(cat: pd.DataFrame, tol_days: float = 1.5,
                    max_profile_dist: float = 1.0,
                    n_shuffles: int = 1000,
                    alpha: float = 0.05,
                    seed: int = 42,
                    data_span_days: float | None = None) -> pd.DataFrame:
    """Test ~27.3-day Carrington-rotation recurrence with a Monte Carlo shuffle test.

    1. Requires at least 3 Carrington rotations (~81.8 days) of data span.
    2. Counts profile-matched pairs separated by 27.2753 +/- tol_days.
    3. Compares the observed count of matched pairs against `n_shuffles` uniform
       random timestamp placements over the same span (preserving the plasma
       profile similarity matrix) to compute an empirical p-value and z-score.
    4. Only flags an interval as "Significant (~27d CR)" if it has a profile-
       matched ~27d partner AND the catalogue-level recurrence is statistically
       significant (p < alpha).
    """
    out = cat.copy()
    if out.empty:
        out["periodicity_flag"] = pd.Series(dtype="object")
        out["recurrence_matches"] = pd.Series(dtype="int64")
        out["nearest_recurrence_days"] = pd.Series(dtype="float64")
        out["recurrence_p_value"] = pd.Series(dtype="float64")
        out["recurrence_z_score"] = pd.Series(dtype="float64")
        out["needs_investigation"] = pd.Series(dtype="bool")
        return out

    starts = pd.to_datetime(out["start"])
    geo = (
        out["geoeffective"].fillna(False).astype(bool).to_numpy(copy=True)
        if "geoeffective" in out
        else np.zeros(len(out), dtype=bool)
    )
    t_days = ((starts - starts.min()) / pd.Timedelta(days=1)).to_numpy(dtype=float)
    span_days = float(data_span_days) if data_span_days is not None else float(t_days.max() - t_days.min())

    if len(out) < 3 or span_days < MIN_RECURRENCE_SPAN_DAYS:
        out["periodicity_flag"] = "Insufficient span (<3 CR)"
        out["recurrence_matches"] = 0
        out["nearest_recurrence_days"] = np.nan
        out["recurrence_p_value"] = np.nan
        out["recurrence_z_score"] = np.nan
        out["needs_investigation"] = geo
        return out

    # Build robustly scaled profile matrix for similarity gating
    prof = pd.DataFrame(index=out.index)
    prof["Vsw_max"] = pd.to_numeric(out.get("Vsw_max", np.nan), errors="coerce")
    np_vals = pd.to_numeric(out.get("Np_max", np.nan), errors="coerce")
    b_vals = pd.to_numeric(out.get("B_max", np.nan), errors="coerce")
    prof["log_Np"] = np.log10(np_vals.where(np_vals > 0))
    prof["log_B"] = np.log10(b_vals.where(b_vals > 0))

    med = prof.median()
    mad = (prof - med).abs().median() * 1.4826
    scale = mad.where(mad > 1e-6, prof.std()).replace(0, 1.0).fillna(1.0)
    z_prof = ((prof.fillna(med).fillna(0.0) - med.fillna(0.0)) / scale).to_numpy(dtype=float, copy=True)

    # Pairwise profile similarity matrix (upper triangle)
    diff_prof = z_prof[:, None, :] - z_prof[None, :, :]
    pdist = np.sqrt(np.mean(diff_prof ** 2, axis=2))
    similar_mat = pdist <= max_profile_dist
    np.fill_diagonal(similar_mat, False)

    # Observed pairwise time lags
    dt_mat = np.abs(t_days[:, None] - t_days[None, :])
    cr_mat = (np.abs(dt_mat - CARRINGTON_DAYS) <= tol_days) & similar_mat
    obs_pairs = int(np.triu(cr_mat, k=1).sum())

    # Monte Carlo shuffle test: randomize event times uniformly over [0, span_days]
    rng = np.random.default_rng(seed)
    n = len(out)
    iu, ju = np.triu_indices(n, k=1)
    sim_pairs_mask = similar_mat[iu, ju]
    if sim_pairs_mask.any():
        sim_i, sim_j = iu[sim_pairs_mask], ju[sim_pairs_mask]
        null_counts = np.empty(n_shuffles, dtype=int)
        for k in range(n_shuffles):
            rand_t = rng.uniform(0.0, span_days, size=n)
            rand_dt = np.abs(rand_t[sim_i] - rand_t[sim_j])
            null_counts[k] = int(np.sum(np.abs(rand_dt - CARRINGTON_DAYS) <= tol_days))
        p_val = float((np.sum(null_counts >= obs_pairs) + 1) / (n_shuffles + 1))
        null_mean = float(null_counts.mean())
        null_std = float(null_counts.std(ddof=1))
        z_score = float((obs_pairs - null_mean) / null_std) if null_std > 1e-9 else 0.0
    else:
        p_val, z_score = 1.0, 0.0

    is_significant = (obs_pairs > 0) and (p_val < alpha)

    flags, counts, nearest_days, needs_check = [], [], [], []
    for i in range(n):
        hits = dt_mat[i, cr_mat[i]]
        n_hits = int(len(hits))
        counts.append(n_hits)
        nearest_days.append(round(float(hits.min()), 2) if n_hits else np.nan)
        if is_significant and n_hits > 0:
            flags.append("Significant (~27d CR)")
            needs_check.append(True)
        else:
            flags.append("Not significant / Transient")
            needs_check.append(bool(geo[i]))

    out["periodicity_flag"] = flags
    out["recurrence_matches"] = counts
    out["nearest_recurrence_days"] = nearest_days
    out["recurrence_p_value"] = round(p_val, 4)
    out["recurrence_z_score"] = round(z_score, 2)
    out["needs_investigation"] = needs_check
    return out


# ------------------------------------------------------------- catalogue
def describe(df, intervals, flag_cols=("flag_z", "flag_bz")):
    """One row per interval with properties, Dst response and shuffle-tested periodicity."""
    rows = []
    for k, (s, e) in enumerate(intervals, 1):
        seg = df.loc[s:e]
        dwin = df.loc[s: e + pd.Timedelta(hours=POST_HOURS), "Dst"]
        dmin = dwin.min() if dwin.notna().any() else np.nan
        t_dmin = dwin.idxmin() if dwin.notna().any() else pd.NaT
        ev = _interval_metrics(df, s, e)
        drivers = seg["driver"].replace("", np.nan).value_counts()             if "driver" in seg else pd.Series(dtype=int)
        rows.append({
            "id": k,
            "start": s, "end": e,
            "duration_h": int((e - s) / pd.Timedelta(hours=1)) + 1,
            "n_flagged_h": int(seg["flag"].sum()) if "flag" in seg else np.nan,
            "Vsw_max": seg["Vsw"].max(), "Np_max": seg["Np"].max(),
            "Tp_max": seg["Tp"].max(), "B_max": seg["B_avg"].max(),
            "Bz_min": seg["Bz_gsm"].min(),
            "Ey_max": seg["E_field"].max() if "E_field" in seg else np.nan,
            "score_max": seg["score"].max() if "score" in seg else np.nan,
            "main_driver": drivers.index[0] if len(drivers) else "",
            "Kp_max": seg["Kp"].max() / 10 if "Kp" in seg else np.nan,
            "Dst_min": dmin, "Dst_min_time": t_dmin,
            "lag_to_Dst_min_h": ((t_dmin - s) / pd.Timedelta(hours=1)
                                 if pd.notna(t_dmin) else np.nan),
            "storm_class": dst_class(dmin),
            "geoeffective": bool(dmin <= STORM_DST) if pd.notna(dmin) else False,
            "type_guess": "Pending attribution",
            "frac_lowT": ev["frac_lowT"], "frac_lowbeta": ev["frac_lowbeta"],
            "Np_ratio": ev["Np_ratio"], "V_excess": ev["V_excess"],
        })
    cat = pd.DataFrame(rows)
    span_days = float((df.index.max() - df.index.min()) / pd.Timedelta(days=1)) if len(df) > 1 else 0.0
    return tag_periodicity(cat, data_span_days=span_days)


# ------------------------------------------------------------- evaluation
def evaluate(df, flag_col, dst_threshold=STORM_DST, lead_h=48):
    """Compare flags with Dst-defined storm hours and events (a proxy evaluation)."""
    flag = df[flag_col].fillna(False).astype(bool)
    valid = df["Dst"].notna()
    actual_storm = df.loc[valid, "Dst"] <= dst_threshold
    predicted = flag.loc[valid]
    tp = int((predicted & actual_storm).sum())
    fp = int((predicted & ~actual_storm).sum())
    fn = int((~predicted & actual_storm).sum())
    tn = int((~predicted & ~actual_storm).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    accuracy = (tp + tn) / (tp + tn + fp + fn) if tp + fp + fn + tn else np.nan
    balanced_accuracy = ((recall + specificity) / 2
                         if pd.notna(recall) and pd.notna(specificity) else np.nan)
    f1 = (2 * precision * recall / (precision + recall)
          if pd.notna(precision) and pd.notna(recall) and precision + recall else np.nan)
    storms = find_storms(df["Dst"], dst_threshold)
    hit = 0
    for _, st in storms.iterrows():
        w = flag.loc[st["start"] - pd.Timedelta(hours=lead_h): st["t_min"]]
        hit += bool(w.any())
    ivs = find_intervals(flag)
    geo = 0
    for s, e in ivs:
        d = df.loc[s: e + pd.Timedelta(hours=POST_HOURS), "Dst"]
        geo += bool(d.min() <= dst_threshold) if d.notna().any() else 0
    intense = find_storms(df["Dst"], -100)
    hit100 = sum(bool(flag.loc[st["start"] - pd.Timedelta(hours=lead_h): st["t_min"]].any())
                 for _, st in intense.iterrows())
    return {
        "flag_rate_pct": round(100 * flag.mean(), 2),
        "dst_valid_hours": int(valid.sum()),
        "dst_storm_hours": int(actual_storm.sum()),
        "dst_flagged_hours": int(predicted.sum()),
        "dst_accuracy_pct": round(100 * accuracy, 2) if pd.notna(accuracy) else np.nan,
        "dst_balanced_accuracy_pct": round(100 * balanced_accuracy, 2) if pd.notna(balanced_accuracy) else np.nan,
        "dst_precision_pct": round(100 * precision, 2) if pd.notna(precision) else np.nan,
        "dst_recall_pct": round(100 * recall, 2) if pd.notna(recall) else np.nan,
        "dst_specificity_pct": round(100 * specificity, 2) if pd.notna(specificity) else np.nan,
        "dst_f1_pct": round(100 * f1, 2) if pd.notna(f1) else np.nan,
        "n_intervals": len(ivs),
        "n_storms": len(storms),
        "storm_recall": round(hit / len(storms), 3) if len(storms) else np.nan,
        "n_intense": len(intense),
        "intense_recall": round(hit100 / len(intense), 3) if len(intense) else np.nan,
        "interval_geo_frac": round(geo / len(ivs), 3) if len(ivs) else np.nan,
        "P_storm_hr_given_flag": round(100 * (df["Dst"][flag & valid] <= dst_threshold).mean(), 1)
        if (flag & valid).any() else np.nan,
    }
