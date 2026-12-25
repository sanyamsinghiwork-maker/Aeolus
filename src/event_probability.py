"""Time-aware, calibrated solar-wind event-class probabilities and physics attribution.

Contains two complementary components that feed a single unified typing column:
  1. `fit_calibrated_probabilities()`: supervised, chronologically split,
     sigmoid-calibrated hourly event-class probability model (requires a
     user-supplied labeled catalogue + complete coverage table).
  2. `attribute_anomaly_types()`: physics-based log-likelihood attribution
     against Li et al. (2021, ApJ 923, 105) OMNI-observable signatures with
     an explicit `Background / Unknown` class, honest missing-data handling
     (`Insufficient Data` with NaN probabilities), 12-h smoothed Bx HCS
     detection, duration sensitivity, and zero circular periodicity input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from physics import (
    LOW_BETA_MAX,
    LOW_TP_RATIO_MAX,
    NRF_RATIO_MIN,
    expected_temperature_k,
    nrf_ratio,
    proton_plasma_beta,
    smoothed_bx_crossing,
)

BASE_FEATURES = ["Vsw", "Np", "Tp", "B_avg", "Bx", "Bz_gsm", "By_gsm", "Alfven_mach"]
MIN_TRAIN_EVENTS = 10
MIN_CAL_EVENTS = 5
MIN_TEST_EVENTS = 5

CLASS_COL_MAP = {
    "ICME / Magnetic Cloud": "prob_icme_mc_pct",
    "IP Shock / Sheath": "prob_shock_sheath_pct",
    "CIR / SIR (Corotating)": "prob_cir_sir_pct",
    "Nearly Radial Field (NRF)": "prob_nrf_pct",
    "HCS / Sector Boundary": "prob_hcs_pct",
    "Sub-Alfvenic Depletion": "prob_subalfvenic_pct",
    "Background / Unknown": "prob_background_pct",
}


def _features(data: pd.DataFrame) -> pd.DataFrame:
    """Create causal, trailing-window features; no future observations enter."""
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("OMNI data must have a DatetimeIndex named time.")
    data = data.sort_index()
    if data.index.tz is not None:
        data = data.tz_convert("UTC").tz_localize(None)
    if data.index.has_duplicates:
        raise ValueError("OMNI data has duplicate timestamps; resolve these before training.")
    hourly = data.reindex(pd.date_range(data.index.min(), data.index.max(), freq="h"))
    features = {}
    for col in BASE_FEATURES:
        if col not in hourly:
            continue
        values = pd.to_numeric(hourly[col], errors="coerce")
        if col in {"Np", "Tp", "Alfven_mach"}:
            values = values.where(values > 0)
            values = np.log10(values)
        features[f"{col}_now"] = values
        for hours in (3, 12, 24):
            roll = values.rolling(hours, min_periods=max(1, hours // 2))
            features[f"{col}_median_{hours}h"] = roll.median()
        features[f"{col}_change_6h"] = values - values.shift(6)

    # Proton-only plasma beta (Li et al. 2021 Eq. 2)
    if {"Np", "Tp", "B_avg"}.issubset(hourly.columns):
        beta_p = proton_plasma_beta(hourly)
        log_beta = np.log10(beta_p.where(beta_p > 0))
        features["proton_beta_now"] = log_beta
        for hours in (3, 12, 24):
            features[f"proton_beta_median_{hours}h"] = log_beta.rolling(hours, min_periods=max(1, hours // 2)).median()
        features["proton_beta_change_6h"] = log_beta - log_beta.shift(6)

    # Li et al. (2021) Eq. 1 Tp/Tex and Section 3.4 |Bx/B|
    if "Vsw" in hourly and "Tp" in hourly:
        tp = pd.to_numeric(hourly["Tp"], errors="coerce")
        tex_k = expected_temperature_k(hourly["Vsw"])
        rt = (tp / tex_k).where(tp > 0)
        features["log_tp_tex_ratio_now"] = np.log10(rt.where(rt > 0))
    if "Bx" in hourly and "B_avg" in hourly:
        features["abs_bx_over_b_now"] = nrf_ratio(hourly)

    if not features:
        raise ValueError("No supported solar-wind measurements were found.")
    return pd.DataFrame(features, index=hourly.index).replace([np.inf, -np.inf], np.nan)


def _parse_tables(events: pd.DataFrame, coverage: pd.DataFrame):
    required_events = {"start", "end", "event_type"}
    required_coverage = {"event_type", "coverage_start", "coverage_end", "coverage_complete"}
    if missing := required_events.difference(events.columns):
        raise ValueError(f"Event catalogue is missing columns: {sorted(missing)}")
    if missing := required_coverage.difference(coverage.columns):
        raise ValueError(f"Coverage table is missing columns: {sorted(missing)}")
    ev = events.copy()
    cov = coverage.copy()
    ev["start"] = pd.to_datetime(ev["start"], errors="coerce", utc=True).dt.tz_convert(None)
    ev["end"] = pd.to_datetime(ev["end"], errors="coerce", utc=True).dt.tz_convert(None)
    cov["coverage_start"] = pd.to_datetime(cov["coverage_start"], errors="coerce", utc=True).dt.tz_convert(None)
    cov["coverage_end"] = pd.to_datetime(cov["coverage_end"], errors="coerce", utc=True).dt.tz_convert(None)
    ev["event_type"] = ev["event_type"].astype(str).str.strip()
    cov["event_type"] = cov["event_type"].astype(str).str.strip()
    if ev[["start", "end", "event_type"]].isna().any().any() or ev["event_type"].eq("").any():
        raise ValueError("Event rows need valid start, end, and event_type values.")
    if (ev["end"] < ev["start"]).any():
        raise ValueError("Every event end must be at or after its start.")
    if cov[["coverage_start", "coverage_end", "event_type"]].isna().any().any():
        raise ValueError("Coverage rows need valid dates and event_type values.")
    complete = cov["coverage_complete"].astype(str).str.lower().isin({"true", "1", "yes"})
    cov = cov.loc[complete].copy()
    if cov.empty:
        raise ValueError("No complete catalog coverage was declared. Negative examples cannot be trusted.")
    if (cov["coverage_end"] < cov["coverage_start"]).any():
        raise ValueError("Catalog coverage end must be at or after its start.")
    return ev, cov


def fit_calibrated_probabilities(data: pd.DataFrame, events: pd.DataFrame,
                                 coverage: pd.DataFrame):
    """Train per-class classifiers, calibrate chronologically, return holdout scores."""
    ev, cov = _parse_tables(events, coverage)
    features = _features(data)
    probability_frames = []
    metric_rows = []
    status_rows = []
    reliability_rows = []

    for event_type in sorted(cov["event_type"].unique()):
        event_rows = ev.loc[ev["event_type"].eq(event_type)].sort_values("start")
        class_coverage = cov.loc[cov["event_type"].eq(event_type)]
        covered_event = pd.Series(False, index=event_rows.index)
        for _, window in class_coverage.iterrows():
            covered_event |= ((event_rows["end"] >= window.coverage_start)
                              & (event_rows["start"] <= window.coverage_end))
        event_rows = event_rows.loc[covered_event]
        if event_rows.empty:
            status_rows.append({"event_type": event_type, "status": "No labeled events for this type"})
            continue

        y = pd.Series(np.nan, index=features.index, dtype=float)
        for _, window in class_coverage.iterrows():
            start, end = window.coverage_start.floor("h"), window.coverage_end.floor("h")
            mask = (y.index >= start) & (y.index <= end)
            y.loc[mask] = 0.0
        for _, event in event_rows.iterrows():
            start, end = event.start.floor("h"), event.end.floor("h")
            hit = (y.index >= start) & (y.index <= end) & y.notna().to_numpy()
            if hit.any():
                y.loc[hit] = 1.0
        labeled = y.notna() & features.notna().any(axis=1)
        x, target = features.loc[labeled], y.loc[labeled].astype(int)
        if x.empty or target.nunique() < 2:
            status_rows.append({"event_type": event_type, "status": "Coverage does not contain both event and background hours"})
            continue
        first, last = x.index.min(), x.index.max()
        span = last - first
        train_end = first + span * 0.60
        cal_end = first + span * 0.80
        for boundary in (train_end, cal_end):
            crossing = event_rows.loc[(event_rows["start"] < boundary)
                                      & (event_rows["end"] >= boundary)]
            for _, event in crossing.iterrows():
                y.loc[(y.index >= event.start.floor("h"))
                      & (y.index <= event.end.floor("h"))] = np.nan
        labeled = y.notna() & features.notna().any(axis=1)
        x, target = features.loc[labeled], y.loc[labeled].astype(int)
        train = x.index < train_end
        calibration = (x.index >= train_end) & (x.index < cal_end)
        test = x.index >= cal_end

        starts = event_rows["start"]
        ends = event_rows["end"]
        n_train_events = int(((starts >= first) & (ends < train_end)).sum())
        n_cal_events = int(((starts >= train_end) & (ends < cal_end)).sum())
        n_test_events = int(((starts >= cal_end) & (starts <= last)).sum())
        if n_train_events < MIN_TRAIN_EVENTS or n_cal_events < MIN_CAL_EVENTS or n_test_events < MIN_TEST_EVENTS:
            status_rows.append({
                "event_type": event_type,
                "status": (f"Insufficient independent events across time splits "
                           f"(need >= {MIN_TRAIN_EVENTS} train, >= {MIN_CAL_EVENTS} calibration, "
                           f">= {MIN_TEST_EVENTS} test; found {n_train_events}/{n_cal_events}/{n_test_events})"),
            })
            continue
        if (target.loc[train].nunique() < 2 or target.loc[calibration].nunique() < 2
                or target.loc[test].nunique() < 2):
            status_rows.append({"event_type": event_type, "status": "A time split lacks both event and background examples"})
            continue

        model = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15,
                                           learning_rate=0.08, l2_regularization=1.0,
                                           random_state=17),
        )
        model.fit(x.loc[train], target.loc[train])
        raw_cal = np.clip(model.predict_proba(x.loc[calibration])[:, 1], 1e-6, 1 - 1e-6)
        calibrator = LogisticRegression(C=1.0, solver="lbfgs")
        calibrator.fit(np.log(raw_cal / (1 - raw_cal)).reshape(-1, 1), target.loc[calibration])

        predict_x = features.loc[(features.index >= cal_end) & features.notna().any(axis=1)]
        raw = np.clip(model.predict_proba(predict_x)[:, 1], 1e-6, 1 - 1e-6)
        calibrated = calibrator.predict_proba(np.log(raw / (1 - raw)).reshape(-1, 1))[:, 1]
        probability_frames.append(pd.DataFrame({
            "time": predict_x.index, "event_type": event_type,
            "event_probability_pct": calibrated * 100,
        }))
        from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
        test_y = target.loc[test]
        test_p = pd.Series(calibrated, index=predict_x.index).reindex(test_y.index)
        train_prevalence = float(target.loc[train].mean())
        test_prevalence = float(test_y.mean())
        brier = float(brier_score_loss(test_y, test_p))
        baseline_brier = float(brier_score_loss(test_y, np.full(len(test_y), train_prevalence)))
        bins = pd.cut(test_p, bins=np.linspace(0, 1, 11), include_lowest=True, duplicates="drop")
        bin_frame = pd.DataFrame({"p": test_p, "y": test_y, "bin": bins})
        bin_summary = bin_frame.groupby("bin", observed=True).agg(
            mean_probability=("p", "mean"), observed_frequency=("y", "mean"), samples=("y", "size"))
        for interval, row in bin_summary.iterrows():
            reliability_rows.append({"event_type": event_type,
                                     "probability_bin": str(interval),
                                     "mean_probability": row.mean_probability,
                                     "observed_frequency": row.observed_frequency,
                                     "samples": int(row.samples)})
        calibration_gap = (bin_summary["mean_probability"] - bin_summary["observed_frequency"]).abs()
        ece = float((calibration_gap * bin_summary["samples"] / len(test_y)).sum())
        metric_rows.append({
            "event_type": event_type,
            "train_events": n_train_events,
            "calibration_events": n_cal_events,
            "test_events": n_test_events,
            "test_positive_hours": int(test_y.sum()),
            "test_hours": len(test_y),
            "test_prevalence_pct": 100 * test_prevalence,
            "training_climatology_pct": 100 * train_prevalence,
            "brier_score": brier,
            "brier_skill_vs_training_climatology": (1 - brier / baseline_brier) if baseline_brier > 0 else np.nan,
            "log_loss": float(log_loss(test_y, test_p, labels=[0, 1])),
            "average_precision": float(average_precision_score(test_y, test_p)),
            "expected_calibration_error": ece,
            "calibration_end": cal_end,
        })
        status_rows.append({"event_type": event_type,
                            "status": "Scores are shown after the calibration cutoff; latest years are held out for evaluation"})

    probabilities = (pd.concat(probability_frames, ignore_index=True)
                     if probability_frames else pd.DataFrame(
                         columns=["time", "event_type", "event_probability_pct"]))
    if not probabilities.empty:
        probabilities["time"] = pd.to_datetime(probabilities["time"])
    return (probabilities,
            pd.DataFrame(metric_rows),
            pd.DataFrame(status_rows),
            pd.DataFrame(reliability_rows))


# ---------------------------------------------------------------------------
# Physics-based likelihood attribution (Li et al. 2021 + Background/Unknown)
# ---------------------------------------------------------------------------
def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))


def _sigmoid_series(x: pd.Series) -> pd.Series:
    return 1.0 / (1.0 + np.exp(-x.clip(-20.0, 20.0)))


def _safe_max_diff(series: pd.Series) -> float | None:
    """Largest 1-hour positive step, safely handling NaN and alternating gaps."""
    s = pd.to_numeric(series, errors="coerce")
    diffs = s.diff().dropna()
    if diffs.empty:
        return None
    val = float(diffs.max())
    return val if np.isfinite(val) else None


def attribute_anomaly_types(
    df: pd.DataFrame,
    intervals: pd.DataFrame,
    calibrated_hourly: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assign physics-based likelihood attribution scores to each detected interval.

    Key design properties:
      - Includes an explicit `Background / Unknown` class so quiet or weak
        excursions are not forced into ICME/CIR/Shock by softmax.
      - Uses Li et al. (2021) proton-only plasma beta (Eq. 2) and Lopez &
        Freeman (1986) Tex (Eq. 1).
      - Uses 12-hour smoothed Bx for HCS sector-boundary detection.
      - Uses interval duration_h (distinguishing short <6h low-Tp episodes
        from sustained ICMEs).
      - Does NOT use periodicity_flag as an input (avoids circularity).
      - Returns `Insufficient Data` with NaN probabilities when >50% of core
        measurements (`Vsw`, `Np`, `Tp`, `B_avg`) are missing.
      - Synchronizes `type_guess` with `most_likely_type` so only one typing
        system exists.
    """
    if intervals is None or intervals.empty:
        return pd.DataFrame() if intervals is None else intervals.copy()

    drop_cols = [c for c in intervals.columns if c.startswith("prob_") or c in {
        "most_likely_type", "top_probability_pct", "evidence_summary"}]
    base = intervals.drop(columns=drop_cols, errors="ignore").copy()

    log_rt_thresh = float(np.log10(LOW_TP_RATIO_MAX))
    log_beta_thresh = float(np.log10(LOW_BETA_MAX))

    rows = []
    for _, r in base.iterrows():
        s, e = pd.Timestamp(r["start"]), pd.Timestamp(r["end"])
        duration_h = int((e - s) / pd.Timedelta(hours=1)) + 1
        seg = df.loc[s:e]
        onset = df.loc[s - pd.Timedelta(hours=3): s + pd.Timedelta(hours=6)]
        ctx = df.loc[s - pd.Timedelta(hours=12): e + pd.Timedelta(hours=12)]

        # Honest missing-data gate on core plasma/IMF measurements
        core_cols = [c for c in ("Vsw", "Np", "Tp", "B_avg") if c in seg.columns]
        if seg.empty or not core_cols:
            valid_frac = 0.0
        else:
            core_num = seg[core_cols].apply(pd.to_numeric, errors="coerce")
            valid_frac = float(core_num.notna().mean().mean())

        if valid_frac < 0.50:
            row = {
                "id": r["id"],
                "most_likely_type": "Insufficient Data",
                "top_probability_pct": np.nan,
                "evidence_summary": f"Core data coverage {100 * valid_frac:.0f}% (<50% required)",
            }
            for col in CLASS_COL_MAP.values():
                row[col] = np.nan
            rows.append(row)
            continue

        v = pd.to_numeric(seg["Vsw"], errors="coerce")
        np_s = pd.to_numeric(seg["Np"], errors="coerce")
        tp = pd.to_numeric(seg["Tp"], errors="coerce")
        b = pd.to_numeric(seg["B_avg"], errors="coerce")
        bz = pd.to_numeric(seg["Bz_gsm"], errors="coerce") if "Bz_gsm" in seg else pd.Series(dtype=float)
        beta_p = proton_plasma_beta(seg)
        ma = pd.to_numeric(seg["Alfven_mach"], errors="coerce") if "Alfven_mach" in seg else pd.Series(dtype=float)
        na_np = pd.to_numeric(seg["Na_Np"], errors="coerce") if "Na_Np" in seg else pd.Series(dtype=float)

        # Li et al. (2021) Eq. 1: low Tp/Tex
        rt = (tp / expected_temperature_k(v)).where(lambda x: x > 0)
        if rt.notna().any():
            log_rt = np.log10(rt.dropna())
            low_tp_score = float(_sigmoid_series((log_rt_thresh - log_rt) / 0.15).mean())
            frac_low_tp = float((rt <= LOW_TP_RATIO_MAX).mean())
            min_rt = float(rt.min())
        else:
            low_tp_score, frac_low_tp, min_rt = 0.0, 0.0, np.nan

        # Li et al. (2021) Eq. 2: proton-only low beta (<= 0.1)
        beta_pos = beta_p.where(beta_p > 0).dropna()
        if not beta_pos.empty:
            log_beta = np.log10(beta_pos)
            low_beta_mean = float(_sigmoid_series((log_beta_thresh - log_beta) / 0.20).mean())
            low_beta_min = float(_sigmoid((log_beta_thresh - float(log_beta.min())) / 0.20))
            low_beta_score = 0.65 * low_beta_mean + 0.35 * low_beta_min
            frac_low_beta = float((beta_pos <= LOW_BETA_MAX).mean())
            min_beta = float(beta_pos.min())
        else:
            low_beta_score, frac_low_beta, min_beta = 0.0, 0.0, np.nan

        # Li et al. (2021) Sec. 3.4: Nearly Radial Field (|Bx/B| >= 0.9)
        nrf = nrf_ratio(seg).dropna()
        if not nrf.empty:
            nrf_score = float(_sigmoid_series((nrf - 0.88) / 0.035).mean())
            frac_nrf = float((nrf >= NRF_RATIO_MIN).mean())
        else:
            nrf_score, frac_nrf = 0.0, 0.0

        # Shock/sheath onset jumps (None if missing -> contributes 0 evidence, not imputed)
        dv_1h = _safe_max_diff(onset["Vsw"]) if "Vsw" in onset else None
        dnp_1h = _safe_max_diff(onset["Np"]) if "Np" in onset else None
        db_1h = _safe_max_diff(onset["B_avg"]) if "B_avg" in onset else None

        v_max = float(v.max()) if v.notna().any() else None
        b_max = float(b.max()) if b.notna().any() else None
        b_min = float(b.min()) if b.notna().any() else None
        bz_min = float(bz.min()) if bz.notna().any() else None
        np_max = float(np_s.max()) if np_s.notna().any() else None
        np_min = float(np_s.min()) if np_s.notna().any() else None
        ma_min = float(ma.min()) if ma.notna().any() else None
        na_np_max = float(na_np.max()) if na_np.notna().any() else None

        # Density-before-speed ordering (CIR compression)
        np_before_v = 1.0 if (np_s.notna().any() and v.notna().any() and np_s.idxmax() <= v.idxmax()) else 0.0

        # 12-hour smoothed Bx crossing (HCS)
        bx_flip = 1.0 if ("Bx" in ctx.columns and smoothed_bx_crossing(ctx["Bx"])) else 0.0

        # Duration factor: ICMEs typically last >= 6 h; brief low-Tp (<6 h) is often non-ICME
        dur_icme = _sigmoid((duration_h - 6.0) / 2.5)

        # Log-likelihood ratios relative to Background / Unknown (logit = 0.0)
        icme_llr = (
            2.6 * low_tp_score
            + 2.4 * low_beta_score
            + (1.4 * _sigmoid((b_max - 12.0) / 3.0) if b_max is not None else 0.0)
            + (1.2 * _sigmoid((-bz_min - 10.0) / 3.0) if bz_min is not None else 0.0)
            + (0.7 * _sigmoid((na_np_max - 0.08) / 0.02) if na_np_max is not None else 0.0)
            + 0.8 * dur_icme
            - 3.6
        )

        shock_llr = (
            (2.2 * _sigmoid((dv_1h - 55.0) / 15.0) if dv_1h is not None else 0.0)
            + (1.2 * _sigmoid((dnp_1h - 8.0) / 3.0) if dnp_1h is not None else 0.0)
            + (1.2 * _sigmoid((db_1h - 5.0) / 2.0) if db_1h is not None else 0.0)
            + (0.8 * _sigmoid((v_max - 520.0) / 70.0) if v_max is not None else 0.0)
            - 1.0 * low_tp_score
            - 3.2
        )

        cir_llr = (
            (1.6 * _sigmoid((np_max - 16.0) / 4.0) if np_max is not None else 0.0)
            + (1.2 * _sigmoid((b_max - 11.0) / 3.0) if b_max is not None else 0.0)
            + (1.0 * _sigmoid((v_max - 520.0) / 70.0) if v_max is not None else 0.0)
            + 0.8 * np_before_v
            - 1.8 * low_tp_score
            - 1.2 * low_beta_score
            - 3.2
        )

        nrf_llr = 4.6 * nrf_score - 2.8

        hcs_llr = (
            2.4 * bx_flip
            + (1.6 * _sigmoid((3.0 - b_min) / 0.9) if b_min is not None else 0.0)
            + (1.0 * _sigmoid((np_max - 14.0) / 4.0) if np_max is not None else 0.0)
            - 3.4
        )

        depl_llr = (
            (2.8 * _sigmoid((0.4 - np_min) / 0.12) if np_min is not None else 0.0)
            + (2.8 * _sigmoid((1.0 - ma_min) / 0.25) if ma_min is not None else 0.0)
            - 3.8
        )

        logits = {
            "ICME / Magnetic Cloud": icme_llr,
            "IP Shock / Sheath": shock_llr,
            "CIR / SIR (Corotating)": cir_llr,
            "Nearly Radial Field (NRF)": nrf_llr,
            "HCS / Sector Boundary": hcs_llr,
            "Sub-Alfvenic Depletion": depl_llr,
            "Background / Unknown": 0.0,
        }

        keys = list(logits.keys())
        vals = np.array([logits[k] for k in keys], dtype=float)
        probs = np.exp(vals - vals.max())
        probs = 100.0 * probs / probs.sum()
        best_idx = int(np.argmax(probs))

        ev_tags = []
        if frac_low_tp >= 0.20 or (pd.notna(min_rt) and min_rt <= 0.4):
            ev_tags.append(f"low Tp/Tex (min {min_rt:.2f})")
        if frac_low_beta >= 0.20 or (pd.notna(min_beta) and min_beta <= 0.10):
            ev_tags.append(f"low proton beta (min {min_beta:.2f})")
        if frac_nrf >= 0.25:
            ev_tags.append(f"radial IMF |Bx/B|>=0.9 ({100*frac_nrf:.0f}% h)")
        if dv_1h is not None and dv_1h >= 55:
            ev_tags.append(f"abrupt dV +{dv_1h:.0f} km/s/h")
        if bz_min is not None and bz_min <= -10:
            ev_tags.append(f"southward Bz {bz_min:.1f} nT")
        if (np_min is not None and np_min < 0.4) or (ma_min is not None and ma_min < 1.0):
            ev_tags.append(f"depletion Np={np_min:.2f}, Ma={ma_min:.2f}")
        if bx_flip and (b_min is not None and b_min < 3.0):
            ev_tags.append("12h-smoothed Bx flip + |B| dip")

        row = {
            "id": r["id"],
            "most_likely_type": keys[best_idx],
            "top_probability_pct": round(float(probs[best_idx]), 1),
            "evidence_summary": "; ".join(ev_tags[:3]) if ev_tags else "No strong archetype signature",
        }
        for k, p in zip(keys, probs):
            row[CLASS_COL_MAP[k]] = round(float(p), 1)

        # Optional: attach mean supervised calibrated probability if provided
        if calibrated_hourly is not None and not calibrated_hourly.empty:
            sub = calibrated_hourly.loc[
                (calibrated_hourly["time"] >= s) & (calibrated_hourly["time"] <= e)
            ]
            if not sub.empty:
                by_cls = sub.groupby("event_type")["event_probability_pct"].mean()
                best_cal = by_cls.idxmax()
                row["calibrated_class"] = str(best_cal)
                row["calibrated_prob_pct"] = round(float(by_cls.loc[best_cal]), 1)

        rows.append(row)

    merged = base.merge(pd.DataFrame(rows), on="id", how="left")
    # Unify typing system: type_guess always mirrors most_likely_type
    merged["type_guess"] = merged["most_likely_type"]
    return merged
