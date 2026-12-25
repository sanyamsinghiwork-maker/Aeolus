"""Summarize a chosen OMNI interval and compare it with supplied reference rules."""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd

from physics import proton_plasma_beta


def _day_bounds(start: date | datetime | pd.Timestamp,
                end: date | datetime | pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    first = pd.Timestamp(start).normalize()
    last = pd.Timestamp(end).normalize() + pd.Timedelta(days=1) - pd.Timedelta(hours=1)
    if last < first:
        raise ValueError("The period end must be on or after its start.")
    return first, last


def _longest_run(mask: pd.Series) -> int:
    values = mask.fillna(False).astype(bool)
    if values.empty:
        return 0
    groups = values.ne(values.shift(fill_value=False)).cumsum()
    return int(values.groupby(groups).sum().max())


def _keep_runs_at_least(mask: pd.Series, min_hours: int) -> pd.Series:
    values = mask.fillna(False).astype(bool)
    groups = values.ne(values.shift(fill_value=False)).cumsum()
    run_lengths = values.groupby(groups).transform("sum")
    return values & run_lengths.ge(min_hours)


def _target_score(value, threshold, direction: str) -> float | None:
    """Discriminative score against a one-sided threshold (steep power decay)."""
    if pd.isna(value) or pd.isna(threshold):
        return None
    value, threshold = float(value), float(threshold)
    if direction == "at_least":
        if threshold <= 0:
            return float(value >= threshold)
        if value <= 0:
            return 0.0
        ratio = np.clip(value / threshold, 0.0, 1.0)
        return float(ratio ** 2.5)
    if direction == "at_most":
        if value <= threshold:
            return 1.0
        if value <= 0 or threshold <= 0:
            return 0.0
        ratio = np.clip(threshold / value, 0.0, 1.0)
        return float(ratio ** 2.5)
    raise ValueError(f"Unknown comparison direction: {direction}")


def _range_score(value, lower, upper) -> float | None:
    """Discriminative range score anchored to the lower/upper bound, not range width.

    Previously, using span = hi - lo gave Carrington (800..1750 nT) a 950 nT
    decay scale, causing Dst = 0 nT to score 43%. Anchoring decay to 0.25 * bound
    with a quadratic exponent ensures quiet periods score near 0%.
    """
    if pd.isna(value) or (pd.isna(lower) and pd.isna(upper)):
        return None
    value = float(value)
    lo = None if pd.isna(lower) else float(lower)
    hi = None if pd.isna(upper) else float(upper)
    if (lo is None or value >= lo) and (hi is None or value <= hi):
        return 1.0
    if lo is not None and value < lo:
        scale = max(abs(lo) * 0.25, 1.0)
        gap = lo - value
    else:
        scale = max(abs(hi) * 0.25, 1.0)
        gap = value - hi
    return float(np.exp(-((gap / scale) ** 1.5)))


def _combine_scores(scores: list[float]) -> float:
    """Geometric mean so missing a defining signature cannot be masked."""
    if not scores:
        return np.nan
    arr = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    return float(np.prod(arr) ** (1.0 / len(arr)))


def _score_references(values: dict, seg: pd.DataFrame, reference_events: pd.DataFrame,
                      status_note: str) -> pd.DataFrame:
    references = []
    for _, ref in reference_events.iterrows():
        if str(ref.get("earth_omni_comparable", "")).lower() != "true":
            references.append({
                "reference_event": ref.event_name,
                "reference_period": f"{ref.start_date} to {ref.end_date}",
                "reported_summary": ref.reported_summary,
                "similarity_estimate_pct": np.nan,
                "criteria_available": 0,
                "status": "Not numerically comparable with Earth OMNI data",
            })
            continue
        scores = []
        if pd.notna(ref.get("vsw_min_kms")) or pd.notna(ref.get("vsw_max_kms")):
            sc = _range_score(values["speed_peak"], ref.get("vsw_min_kms"), ref.get("vsw_max_kms"))
            if sc is not None:
                scores.append(sc)
        if pd.notna(ref.get("vsw_target_kms")):
            sc = _range_score(values["speed_peak"], float(ref.vsw_target_kms) * 0.9, float(ref.vsw_target_kms) * 1.1)
            if sc is not None:
                scores.append(sc)
        if pd.notna(ref.get("bmag_min_nt")):
            sc = _target_score(values["bmag_peak"], ref.bmag_min_nt, "at_least")
            if sc is not None:
                scores.append(sc)
        if pd.notna(ref.get("bz_min_nt")):
            sc = _target_score(values["bz_abs_min"], abs(float(ref.bz_min_nt)), "at_least")
            if sc is not None:
                scores.append(sc)
        if pd.notna(ref.get("dst_abs_min_nt")) and pd.notna(ref.get("dst_abs_max_nt")):
            sc = _range_score(values["dst_abs_min"], ref.dst_abs_min_nt, ref.dst_abs_max_nt)
            if sc is not None:
                scores.append(sc)
        elif pd.notna(ref.get("dst_abs_min_nt")):
            sc = _target_score(values["dst_abs_min"], ref.dst_abs_min_nt, "at_least")
            if sc is not None:
                scores.append(sc)
        if pd.notna(ref.get("np_low_threshold_cm3")):
            threshold = float(ref.np_low_threshold_cm3)
            run_hours = _longest_run(pd.to_numeric(seg["Np"], errors="coerce").lt(threshold)) if "Np" in seg else 0
            needed = float(ref.get("np_low_min_hours", 1) or 1)
            scores.append(float(np.clip(run_hours / needed, 0.0, 1.0)))
        if pd.notna(ref.get("alfven_mach_max")):
            sc = _target_score(values["mach_low"], ref.alfven_mach_max, "at_most")
            if sc is not None:
                scores.append(sc)
        references.append({
            "reference_event": ref.event_name,
            "reference_period": f"{ref.start_date} to {ref.end_date}",
            "reported_summary": ref.reported_summary,
            "similarity_estimate_pct": 100.0 * _combine_scores(scores) if scores else np.nan,
            "criteria_available": len(scores),
            "status": status_note if scores else "No reported metric could be compared with these data",
        })
    return pd.DataFrame(references).sort_values("similarity_estimate_pct", ascending=False, na_position="last")


def analyze_period(data: pd.DataFrame, start, end,
                   candidate_events: pd.DataFrame | None = None,
                   paper_events: pd.DataFrame | None = None,
                   reference_events: pd.DataFrame | None = None,
                   routines: pd.DataFrame | None = None):
    """Return selected observations, coverage, routine proxies, and reference scores."""
    first, last = _day_bounds(start, end)
    selected = data.loc[(data.index >= first) & (data.index <= last)].sort_index()
    expected = pd.date_range(first, last, freq="h")
    present_times = selected.index.unique()
    missing_times = expected.difference(present_times)
    required = [c for c in ["Vsw", "Np", "Tp", "B_avg", "Bz_gsm", "Dst"] if c in selected]
    measurements = selected[required].apply(pd.to_numeric, errors="coerce") if required else selected
    quality = pd.DataFrame([
        {"quality_item": "Expected hourly records", "count": len(expected),
         "percent": 100.0 if expected.size else 0.0},
        {"quality_item": "Missing hourly timestamps", "count": len(missing_times),
         "percent": (100 * len(missing_times) / len(expected)) if len(expected) else 0.0},
        {"quality_item": "Duplicate timestamps", "count": int(selected.index.duplicated(keep=False).sum()),
         "percent": (100 * selected.index.duplicated().sum() / max(len(selected), 1))},
    ])
    missing_rows = []
    for col in required:
        n_missing = int(measurements[col].isna().sum()) + len(missing_times)
        n_expected = len(expected)
        missing_rows.append({"quality_item": f"Missing {col}", "count": min(n_missing, n_expected),
                             "percent": 100 * min(n_missing, n_expected) / n_expected if n_expected else 0.0})
    quality = pd.concat([quality, pd.DataFrame(missing_rows)], ignore_index=True)

    summary = {"period_start": first, "period_end": last,
               "expected_hours": len(expected), "observed_rows": len(selected),
               "missing_timestamps": len(missing_times),
               "coverage_pct": 100 * (len(expected) - len(missing_times)) / len(expected) if len(expected) else 0.0}
    for col, operation, key in [
        ("Vsw", "max", "peak_speed_kms"), ("Np", "min", "minimum_density_cm3"),
        ("B_avg", "max", "peak_field_nt"), ("Bz_gsm", "min", "minimum_bz_gsm_nt"),
        ("Dst", "min", "minimum_dst_nt"),
    ]:
        values = pd.to_numeric(selected[col], errors="coerce") if col in selected else pd.Series(dtype=float)
        summary[key] = getattr(values, operation)() if values.notna().any() else np.nan
    if {"Np", "Tp", "B_avg"}.issubset(selected.columns):
        bp = proton_plasma_beta(selected)
        summary["minimum_beta"] = float(bp.min()) if bp.notna().any() else np.nan
    else:
        summary["minimum_beta"] = np.nan

    if "Np" in selected:
        density = pd.to_numeric(selected["Np"], errors="coerce")
        summary["hours_density_below_0_1"] = int(density.lt(0.1).sum())
        summary["longest_density_below_0_1_h"] = _longest_run(density.lt(0.1))
    else:
        summary["hours_density_below_0_1"] = 0
        summary["longest_density_below_0_1_h"] = 0
    summary["candidate_intervals"] = 0
    if candidate_events is not None and not candidate_events.empty and {"start", "end"}.issubset(candidate_events):
        starts = pd.to_datetime(candidate_events["start"], errors="coerce")
        ends = pd.to_datetime(candidate_events["end"], errors="coerce")
        candidate_events = candidate_events.loc[(starts <= last) & (ends >= first)].copy()
        summary["candidate_intervals"] = len(candidate_events)

    routine_rows = []
    if routines is not None and not routines.empty:
        for _, routine in routines.iterrows():
            rid = str(routine.get("routine_id", ""))
            name = routine.get("routine_name", rid)
            if str(routine.get("omni_proxy_supported", "")).lower() != "true":
                routine_rows.append({"routine": name, "match_pct": np.nan, "matching_hours": 0,
                                     "status": "Not detectable with this hourly OMNI input"})
                continue
            if rid in ("slow_wind", "fast_wind"):
                if not {"Vsw", "Np"}.issubset(selected.columns):
                    routine_rows.append({"routine": name, "match_pct": np.nan, "matching_hours": 0,
                                         "status": "Required measurements unavailable"})
                    continue
                speed = pd.to_numeric(selected["Vsw"], errors="coerce")
                density = pd.to_numeric(selected["Np"], errors="coerce")
                valid = speed.notna() & density.notna()
                hit = (speed.between(float(routine.speed_min_kms), float(routine.speed_max_kms))
                       & density.between(float(routine.density_min_cm3), float(routine.density_max_cm3)))
                if rid == "fast_wind" and pd.notna(routine.get("duration_min_hours")):
                    hit = _keep_runs_at_least(hit & valid, int(float(routine.duration_min_hours)))
                score = 100 * hit[valid].mean() if valid.any() else np.nan
                routine_rows.append({"routine": name, "match_pct": score,
                                     "matching_hours": int(hit[valid].sum()),
                                     "status": ("Range and minimum 48 h duration proxy; not a source identification"
                                                if rid == "fast_wind" else
                                                "Range overlap proxy; not a source identification")})
            elif rid == "cir_sir":
                if not {"Vsw", "Np", "B_avg"}.issubset(selected.columns):
                    routine_rows.append({"routine": name, "match_pct": np.nan, "matching_hours": 0,
                                         "status": "Required measurements unavailable"})
                    continue
                speed = pd.to_numeric(selected["Vsw"], errors="coerce")
                density = pd.to_numeric(selected["Np"], errors="coerce")
                field = pd.to_numeric(selected["B_avg"], errors="coerce")
                ramp = speed - speed.shift(12)
                valid = speed.notna() & density.notna() & field.notna()
                hit = (speed.between(400, 800) & density.ge(15) & field.between(10, 25) & ramp.ge(100))
                score = 100 * hit[valid].mean() if valid.any() else np.nan
                routine_rows.append({"routine": name, "match_pct": score,
                                     "matching_hours": int(hit[valid].sum()),
                                     "status": "Screening proxy: 12 h speed rise >= 100 km/s plus compressed density and field"})
    routine_matches = pd.DataFrame(routine_rows)

    reference_matches = pd.DataFrame()
    if reference_events is not None and not reference_events.empty:
        values = {
            "speed_peak": summary.get("peak_speed_kms"),
            "bmag_peak": summary.get("peak_field_nt"),
            "bz_abs_min": abs(summary["minimum_bz_gsm_nt"]) if pd.notna(summary.get("minimum_bz_gsm_nt")) else np.nan,
            "dst_abs_min": abs(summary["minimum_dst_nt"]) if pd.notna(summary.get("minimum_dst_nt")) else np.nan,
            "density_low": summary.get("minimum_density_cm3"),
            "mach_low": (pd.to_numeric(selected["Alfven_mach"], errors="coerce").min()
                         if "Alfven_mach" in selected and pd.to_numeric(selected["Alfven_mach"], errors="coerce").notna().any()
                         else np.nan),
        }
        reference_matches = _score_references(
            values, selected, reference_events,
            "Signature resemblance only; not a probability of event identity",
        )

    if paper_events is not None and not paper_events.empty:
        starts = pd.to_datetime(paper_events["start"], errors="coerce")
        ends = pd.to_datetime(paper_events["end"], errors="coerce")
        paper_events = paper_events.loc[(starts <= last) & (ends >= first)].copy()
    return selected, summary, quality, routine_matches, reference_matches, candidate_events, paper_events


def compare_interval_to_references(data: pd.DataFrame, start, end,
                                   reference_events: pd.DataFrame | None) -> pd.DataFrame:
    """Compare ONE detected anomalous interval (plus 24h Dst window) against historical references."""
    if reference_events is None or reference_events.empty:
        return pd.DataFrame()
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    seg = data.loc[(data.index >= s) & (data.index <= e)].sort_index()
    dst_win = data.loc[(data.index >= s) & (data.index <= e + pd.Timedelta(hours=24)), "Dst"] if "Dst" in data else pd.Series(dtype=float)

    def _safe(series_name, fn):
        if series_name not in seg:
            return np.nan
        vals = pd.to_numeric(seg[series_name], errors="coerce")
        return float(getattr(vals, fn)()) if vals.notna().any() else np.nan

    dst_vals = pd.to_numeric(dst_win, errors="coerce")
    dst_min = float(dst_vals.min()) if dst_vals.notna().any() else np.nan
    bz_min = _safe("Bz_gsm", "min")

    values = {
        "speed_peak": _safe("Vsw", "max"),
        "bmag_peak": _safe("B_avg", "max"),
        "bz_abs_min": abs(bz_min) if pd.notna(bz_min) else np.nan,
        "dst_abs_min": abs(dst_min) if pd.notna(dst_min) else np.nan,
        "density_low": _safe("Np", "min"),
        "mach_low": _safe("Alfven_mach", "min"),
    }
    return _score_references(
        values, seg, reference_events,
        "Per-interval signature resemblance (not a probability of event identity)",
    )
