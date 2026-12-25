"""Evaluate fixed Aeolus settings against the Dst proxy on held-out years.

Example:
    python src/evaluate_dst_holdout.py data/raw/omni2_2020.dat ... data/raw/omni2_2026.dat

This evaluates storm detection only. It does not validate ICME/CIR/shock labels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import detect
from aeolus import load_files, run_detectors
from intervals import find_intervals, find_storms, evaluate

STORM_THRESHOLD = -50.0
LEAD_HOURS = 48
EVENT_TYPE = "Dst_storm_proxy"


def validate_catalogue(data: pd.DataFrame, events: pd.DataFrame,
                       coverage: pd.DataFrame) -> dict:
    """Check UTC hourly alignment, unique IDs, Dst rule and coverage membership."""
    required_events = {"event_id", "start", "end", "event_type", "minimum_dst_nt"}
    required_coverage = {"event_type", "coverage_start", "coverage_end", "coverage_complete"}
    if missing := required_events - set(events.columns):
        raise ValueError(f"Event labels missing columns: {sorted(missing)}")
    if missing := required_coverage - set(coverage.columns):
        raise ValueError(f"Coverage table missing columns: {sorted(missing)}")
    ev = events.copy()
    cov = coverage.copy()
    for col in ("start", "end"):
        ev[col] = pd.to_datetime(ev[col], utc=True).dt.tz_convert(None)
    for col in ("coverage_start", "coverage_end"):
        cov[col] = pd.to_datetime(cov[col], utc=True).dt.tz_convert(None)
    if ev.event_id.isna().any() or ev.event_id.duplicated().any():
        raise ValueError("Event IDs must be present and unique.")
    if (ev.end < ev.start).any():
        raise ValueError("An event ends before it starts.")
    if not ev.start.eq(ev.start.dt.floor("h")).all() or not ev.end.eq(ev.end.dt.floor("h")).all():
        raise ValueError("Event boundaries must align to OMNI hourly timestamps (UTC).")
    if not cov.coverage_complete.astype(str).str.lower().isin({"true", "1", "yes"}).all():
        raise ValueError("Every declared coverage span must be marked complete.")
    if not ev.event_type.eq(EVENT_TYPE).all() or not cov.event_type.eq(EVENT_TYPE).all():
        raise ValueError("This evaluation expects only the Dst storm proxy class.")
    valid_coverage = pd.Series(False, index=data.index)
    cov = cov.sort_values("coverage_start").reset_index(drop=True)
    if len(cov) > 1 and (cov.coverage_start.iloc[1:].reset_index(drop=True)
                         <= cov.coverage_end.iloc[:-1].reset_index(drop=True)).any():
        raise ValueError("Complete coverage spans overlap.")
    for _, row in cov.iterrows():
        valid_coverage |= (data.index >= row.coverage_start) & (data.index <= row.coverage_end)
    if not valid_coverage.equals(data.Dst.notna()):
        raise ValueError("Coverage spans must include every valid Dst hour and exclude each missing Dst hour.")
    ev = ev.sort_values("start").reset_index(drop=True)
    if len(ev) > 1 and (ev.start.iloc[1:].reset_index(drop=True)
                        <= ev.end.iloc[:-1].reset_index(drop=True)).any():
        raise ValueError("Storm label intervals overlap.")
    for _, event in ev.iterrows():
        if not ((event.start >= cov.coverage_start) & (event.end <= cov.coverage_end)).any():
            raise ValueError(f"Event {event.event_id} falls outside declared complete coverage.")
        segment = data.loc[event.start:event.end, "Dst"].dropna()
        if segment.empty or segment.min() > STORM_THRESHOLD:
            raise ValueError(f"Event {event.event_id} has no observed Dst <= {STORM_THRESHOLD:g} nT.")
        if not np.isclose(segment.min(), float(event.minimum_dst_nt)):
            raise ValueError(f"Event {event.event_id} minimum Dst does not match the OMNI readings.")
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError("OMNI timestamps must be unique and sorted.")
    return {
        "events": int(len(ev)),
        "coverage_spans": int(len(cov)),
        "covered_valid_dst_hours": int((valid_coverage & data.Dst.notna()).sum()),
        "missing_dst_hours": int(data.Dst.isna().sum()),
        "coverage_start": cov.coverage_start.min(),
        "coverage_end": cov.coverage_end.max(),
    }


def _event_match(storms: pd.DataFrame, predictions: pd.DataFrame) -> tuple[pd.DataFrame, set[int]]:
    """One-to-one minimum-distance matches; predicted start must be in [-48h, storm end]."""
    storms = storms.reset_index(drop=True).copy()
    predictions = predictions.reset_index(drop=True).copy()
    if storms.empty or predictions.empty:
        return pd.DataFrame(columns=["event_id", "storm_start", "storm_end", "dst_min",
                                     "prediction_id", "prediction_start", "prediction_end",
                                     "lead_time_hours"]), set()
    n, m = len(storms), len(predictions)
    # A large negative reward maximizes match count first, then minimizes start-time distance.
    cost = np.zeros((n, m + n), dtype=float)
    cost[:, :m] = 1e6
    for i, storm in storms.iterrows():
        lower = storm.start - pd.Timedelta(hours=LEAD_HOURS)
        upper = storm.end
        for j, pred in predictions.iterrows():
            if lower <= pred.start <= upper:
                distance = abs((pred.start - storm.start) / pd.Timedelta(hours=1))
                cost[i, j] = -1e6 + distance
    rows, cols = linear_sum_assignment(cost)
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if j < m and cost[i, j] < 0]
    records, matched_prediction_ids = [], set()
    for i, j in pairs:
        storm, pred = storms.iloc[i], predictions.iloc[j]
        records.append({
            "event_id": storm.event_id,
            "storm_start": storm.start,
            "storm_end": storm.end,
            "dst_min": storm.dst_min,
            "prediction_id": int(pred.prediction_id),
            "prediction_start": pred.start,
            "prediction_end": pred.end,
            "lead_time_hours": round((storm.start - pred.start) / pd.Timedelta(hours=1), 1),
        })
        matched_prediction_ids.add(int(pred.prediction_id))
    return pd.DataFrame(records), matched_prediction_ids


def _wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a binomial proportion, returned as percentages."""
    if trials == 0:
        return np.nan, np.nan
    p = successes / trials
    denom = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denom
    radius = z * np.sqrt((p * (1 - p) + z * z / (4 * trials)) / trials) / denom
    return 100 * (center - radius), 100 * (center + radius)


def evaluate_holdout(data: pd.DataFrame, train_years: list[int], mode: str,
                     z_threshold: float, bz_limit: float, flag_rate: float,
                     labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    scored, _ = run_detectors(
        data, mode=mode, train_years=train_years, flag_rate=flag_rate,
        z_threshold=z_threshold, bz_limit=bz_limit,
    )
    held_years = sorted(set(scored.index.year) - set(train_years))
    if not held_years:
        raise ValueError("At least one held-out year is required.")
    start = pd.Timestamp(f"{held_years[0]}-01-01 00:00")
    end = pd.Timestamp(f"{held_years[-1]}-12-31 23:00")
    test = scored.loc[(scored.index >= start) & (scored.index <= end)].copy()
    event_labels = labels.copy()
    event_labels["start"] = pd.to_datetime(event_labels.start, utc=True).dt.tz_convert(None)
    event_labels["end"] = pd.to_datetime(event_labels.end, utc=True).dt.tz_convert(None)
    test_events = event_labels.loc[(event_labels.start >= start) & (event_labels.start <= end)].copy()

    metric_rows = []
    detector_cols = [("Statistical", "flag"), ("Isolation Forest", "flag_ml"), ("Combined", "flag_any")]
    year_groups = [("Held-out total", test)] + [
        (str(year), test.loc[test.index.year == year]) for year in held_years
    ]
    for year_name, group in year_groups:
        for detector_name, flag_col in detector_cols:
            result = evaluate(group, flag_col, dst_threshold=STORM_THRESHOLD, lead_h=LEAD_HOURS)
            metric_rows.append({
                "period": year_name,
                "detector": detector_name,
                "valid_dst_hours": result["dst_valid_hours"],
                "storm_hours": result["dst_storm_hours"],
                "flagged_hours": result["dst_flagged_hours"],
                "hour_precision_pct": result["dst_precision_pct"],
                "hour_recall_pct": result["dst_recall_pct"],
                "hour_f1_pct": result["dst_f1_pct"],
                "hour_balanced_accuracy_pct": result["dst_balanced_accuracy_pct"],
                "dst_event_recall_48h_pct": round(100 * result["storm_recall"], 1),
                "dst_intense_event_recall_pct": round(100 * result["intense_recall"], 1),
                "interval_geoeffective_fraction_pct": round(100 * result["interval_geo_frac"], 1),
            })

    storm_table = test_events[["event_id", "start", "end", "minimum_dst_nt"]].copy()
    storm_table = storm_table.rename(columns={"minimum_dst_nt": "dst_min"}).reset_index(drop=True)
    predicted_intervals = find_intervals(test.flag_any)
    pred_table = pd.DataFrame([
        {"prediction_id": i + 1, "start": s, "end": e}
        for i, (s, e) in enumerate(predicted_intervals)
    ])
    matched, matched_ids = _event_match(storm_table, pred_table)
    false_alarms = pred_table.loc[~pred_table.prediction_id.isin(matched_ids)].copy()
    n_match, n_pred, n_events = len(matched), len(pred_table), len(storm_table)
    precision = n_match / n_pred if n_pred else np.nan
    recall = n_match / n_events if n_events else np.nan
    f1 = 2 * precision * recall / (precision + recall) if n_pred and n_events and precision + recall else np.nan
    precision_ci = _wilson_interval(n_match, n_pred)
    recall_ci = _wilson_interval(n_match, n_events)
    valid_months = test.Dst.notna().sum() / (24 * 365.2425 / 12)
    event_summary = {
        "heldout_years": held_years,
        "storm_events": n_events,
        "predicted_intervals": n_pred,
        "one_to_one_matches": n_match,
        "unmatched_predictions": int(len(false_alarms)),
        "unmatched_storms": int(n_events - n_match),
        "event_precision_pct": 100 * precision if pd.notna(precision) else np.nan,
        "event_precision_ci95_low_pct": precision_ci[0],
        "event_precision_ci95_high_pct": precision_ci[1],
        "event_recall_pct": 100 * recall if pd.notna(recall) else np.nan,
        "event_recall_ci95_low_pct": recall_ci[0],
        "event_recall_ci95_high_pct": recall_ci[1],
        "event_f1_pct": 100 * f1 if pd.notna(f1) else np.nan,
        "false_alarms_per_valid_month": len(false_alarms) / valid_months if valid_months else np.nan,
        "median_lead_time_hours": matched.lead_time_hours.median() if not matched.empty else np.nan,
        "lead_time_window": f"prediction interval start in [storm start - {LEAD_HOURS} h, storm end]",
        "prediction_count_rule": "one-to-one minimum start-time distance matching",
    }
    return pd.DataFrame(metric_rows), matched, {**event_summary, "false_alarm_table": false_alarms,
                                                "storm_table": storm_table,
                                                "predicted_table": pred_table,
                                                "scored": scored}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", help="annual NASA OMNI2 files")
    parser.add_argument("--train-years", nargs="+", type=int, default=[2020, 2021, 2022, 2023])
    parser.add_argument("--mode", choices=["realtime", "retrospective"], default="realtime")
    parser.add_argument("--z-threshold", type=float, default=3.5)
    parser.add_argument("--bz-limit", type=float, default=-13.0)
    parser.add_argument("--flag-rate", type=float, default=0.04)
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()

    data, _ = load_files(args.files)
    labels = pd.read_csv("data/events/event_labels_dst_proxy.csv")
    coverage = pd.read_csv("data/events/catalog_coverage_dst_proxy.csv")
    audit = validate_catalogue(data, labels, coverage)
    metrics, matches, details = evaluate_holdout(
        data, args.train_years, args.mode, args.z_threshold, args.bz_limit, args.flag_rate, labels
    )
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "dst_holdout_metrics.csv", index=False)
    pd.DataFrame([{key: value for key, value in details.items()
                   if key not in {"false_alarm_table", "storm_table", "predicted_table", "scored"}}]
                 ).to_csv(output / "dst_holdout_event_metrics.csv", index=False)
    matches.to_csv(output / "dst_holdout_event_matches.csv", index=False)
    details["false_alarm_table"].to_csv(output / "dst_holdout_false_alarms.csv", index=False)

    total = details
    report = [
        "# Aeolus 2024–2026 temporal development evaluation (NASA OMNI Dst storm proxy)",
        "",
        "## Scope and frozen settings",
        "",
        f"- Holdout years: {', '.join(map(str, total['heldout_years']))}; training years: {', '.join(map(str, args.train_years))}.",
        f"- Detector mode: {args.mode}; z threshold: {args.z_threshold}; southward Bz: {args.bz_limit} nT; Isolation Forest flag rate: {args.flag_rate}.",
        "- Why these settings differ from the defaults (`retrospective`, `Bz <= -10 nT`, `flag_rate = 0.035`): this development evaluation tests a causal `realtime` (past-only) baseline on multi-year 2020–2023 training; a stricter southward Bz limit (-13 nT) limits routine southward-IMF false alarms, while a 4% Isolation Forest flag rate compensates for the higher variance of a causal rolling baseline.",
        "- Evaluation status: **temporal development evaluation** (not a blinded final test), because earlier prototype runs inspected 2025–2026.",
        f"- Dst proxy: Dst <= {STORM_THRESHOLD:g} nT; storm intervals merge across gaps up to 12 h.",
        f"- Event match: prediction interval starts from {LEAD_HOURS} h before storm onset through the storm end; one-to-one assignment minimizes start-time distance after maximizing the number of matches.",
        "- Dst is not a detector input. This evaluates detection of Dst-defined geomagnetic storms, not all solar-wind anomaly classes.",
        "",
        "## Catalogue checks",
        "",
        f"- Events: {audit['events']}; coverage spans: {audit['coverage_spans']}.",
        f"- Valid Dst hours in declared coverage: {audit['covered_valid_dst_hours']:,}; missing Dst hours in the uploaded timeline: {audit['missing_dst_hours']:,}.",
        f"- Coverage endpoints: {audit['coverage_start']} to {audit['coverage_end']} UTC.",
        "- All labels have unique IDs, hourly UTC timestamps, valid coverage, and a minimum Dst matching the OMNI readings.",
        "",
        "## Held-out results",
        "",
        f"- Storm events: {total['storm_events']}; combined predicted intervals: {total['predicted_intervals']}.",
        f"- One-to-one event matches: {total['one_to_one_matches']}; event precision: {total['event_precision_pct']:.1f}%; event recall: {total['event_recall_pct']:.1f}%; event F1: {total['event_f1_pct']:.1f}%.",
        f"- Approximate 95% Wilson intervals: event precision {total['event_precision_ci95_low_pct']:.1f}–{total['event_precision_ci95_high_pct']:.1f}%; event recall {total['event_recall_ci95_low_pct']:.1f}–{total['event_recall_ci95_high_pct']:.1f}%.",
        f"- Unmatched predicted intervals: {total['unmatched_predictions']} ({total['false_alarms_per_valid_month']:.2f} per valid-data month); unmatched Dst storms: {total['unmatched_storms']}.",
        f"- Median lead time among matches: {total['median_lead_time_hours']:.1f} h (positive means detection started before Dst storm onset).",
        "",
        "### Hourly and annual breakdown",
        "",
        "```text",
        metrics.to_string(index=False),
        "```",
        "",
        "## Limitations and interpretation",
        "",
        "- Event labels are reproducible Dst threshold episodes from the same OMNI data source, independent of the detector inputs but not an external ICME/CIR/shock catalogue.",
        "- A Dst storm is only a proxy for geoeffectiveness. Quiet and non-geoeffective solar-wind anomalies are not represented as positive events.",
        "- The event matching window and detector settings were fixed for this run. Earlier dashboard exports and prior analyses have already exposed some later-year results, so this is a temporal held-out development evaluation, not a blinded final test.",
        "- Keep these years out of further tuning. For a genuinely untouched final test, evaluate a new future period or a separately sourced catalogue after freezing the method.",
        "- Use the event match CSV and false-alarm CSV to audit individual cases. Obtain an independent, complete event catalogue before claiming event-type accuracy.",
        "",
        "Detailed tables: `dst_holdout_metrics.csv`, `dst_holdout_event_metrics.csv`, `dst_holdout_event_matches.csv`, `dst_holdout_false_alarms.csv`.",
    ]
    report_path = output / "EVALUATION_2024-2026.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Catalogue validation: {audit}")
    print(metrics.to_string(index=False))
    print(f"\nReport saved to {report_path.resolve()}")


if __name__ == "__main__":
    main()
