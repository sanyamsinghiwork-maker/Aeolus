"""Build a reproducible Dst-storm proxy catalogue from NASA OMNI2 files.

Example:
    python src/build_dst_storm_catalogue.py data/raw/omni2_2020.dat ... data/raw/omni2_2026.dat

The output labels geomagnetic storm intervals (Dst <= -50 nT), not all solar-wind
anomaly types. Coverage is declared only for continuous hours with valid Dst.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from aeolus import load_files
from intervals import find_storms

THRESHOLD_NT = -50.0
MERGE_GAP_H = 12
EVENT_TYPE = "Dst_storm_proxy"
SOURCE = "NASA OMNI2 hourly Dst"


def _valid_coverage(dst: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    valid = dst.notna()
    if not valid.any():
        return []
    run_id = (valid != valid.shift()).cumsum()
    return [(group.index[0], group.index[-1])
            for _, group in valid[valid].groupby(run_id[valid])]


def build_catalogue(files: list[str | Path]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return event labels, complete Dst coverage windows, and run metadata."""
    missing = [str(path) for path in files if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"OMNI input file(s) not found: {missing}")

    data, _ = load_files(files)
    if "Dst" not in data:
        raise ValueError("OMNI files do not contain the Dst column.")
    dst = pd.to_numeric(data["Dst"], errors="coerce")
    valid = dst.notna()
    if not valid.any():
        raise ValueError("No valid Dst readings found in the OMNI inputs.")

    storms = find_storms(dst, threshold=THRESHOLD_NT, merge_gap=MERGE_GAP_H)
    events = []
    for number, storm in storms.reset_index(drop=True).iterrows():
        start, end = storm["start"], storm["end"]
        observed = dst.loc[start:end].dropna()
        events.append({
            "event_id": f"dst_storm_{number + 1:04d}",
            "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "event_type": EVENT_TYPE,
            "source": SOURCE,
            "confidence": "",
            "notes": (
                f"Rule-derived proxy: Dst <= {THRESHOLD_NT:g} nT; consecutive runs separated "
                f"by <= {MERGE_GAP_H} h are merged. Minimum observed Dst="
                f"{observed.min():g} nT at {storm['t_min'].strftime('%Y-%m-%dT%H:%M:%SZ')}; "
                f"{len(observed)} valid Dst hours in interval."
            ),
            "minimum_dst_nt": float(observed.min()),
            "minimum_dst_time_utc": storm["t_min"].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "valid_dst_hours_in_interval": int(len(observed)),
        })

    coverage = [{
        "event_type": EVENT_TYPE,
        "coverage_start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "coverage_end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "coverage_complete": True,
        "source": SOURCE,
    } for start, end in _valid_coverage(dst)]

    labels = pd.DataFrame(events, columns=[
        "event_id", "start", "end", "event_type", "source", "confidence", "notes",
        "minimum_dst_nt", "minimum_dst_time_utc", "valid_dst_hours_in_interval",
    ])
    coverage_frame = pd.DataFrame(coverage, columns=[
        "event_type", "coverage_start", "coverage_end", "coverage_complete", "source",
    ])
    metadata = {
        "source": SOURCE,
        "event_rule": f"Dst <= {THRESHOLD_NT:g} nT",
        "merge_gap_hours": MERGE_GAP_H,
        "start": data.index.min(),
        "end": data.index.max(),
        "total_hours": int(len(data)),
        "valid_dst_hours": int(valid.sum()),
        "missing_dst_hours": int((~valid).sum()),
        "storm_events": int(len(labels)),
        "coverage_segments": int(len(coverage_frame)),
        "input_files": [{
            "file": Path(path).name,
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        } for path in files],
    }
    return labels, coverage_frame, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", help="one or more annual NASA OMNI2 .dat files")
    parser.add_argument("--out-dir", default="data/events", help="catalogue output folder")
    args = parser.parse_args()

    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    labels, coverage, metadata = build_catalogue(args.files)
    labels.to_csv(output / "event_labels_dst_proxy.csv", index=False)
    coverage.to_csv(output / "catalog_coverage_dst_proxy.csv", index=False)
    json_metadata = dict(metadata)
    json_metadata["start"] = metadata["start"].strftime("%Y-%m-%dT%H:%M:%SZ")
    json_metadata["end"] = metadata["end"].strftime("%Y-%m-%dT%H:%M:%SZ")
    (output / "dst_storm_catalogue_metadata.json").write_text(
        json.dumps(json_metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Coverage period        : {metadata['start']} to {metadata['end']}")
    print(f"Hourly records         : {metadata['total_hours']:,}")
    print(f"Valid Dst hours        : {metadata['valid_dst_hours']:,}")
    print(f"Missing Dst hours      : {metadata['missing_dst_hours']:,}")
    print(f"Dst storm proxy events : {metadata['storm_events']:,}")
    print(f"Complete coverage spans: {metadata['coverage_segments']:,}")
    print(f"Saved catalogues to    : {output.resolve()}")


if __name__ == "__main__":
    main()
