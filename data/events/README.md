# Historical event catalogue

`literature_event_catalogue.csv` is the starter file for saved, earlier events. It currently contains only a header because no event records should be invented. Add verified or previously detected records by appending rows from a generated `*_literature_events.csv` file. Keep the original timestamps and feature values; the detector compares only records whose `end` is earlier than the event being scored.

Run Segment 8 and optionally compare against the saved catalogue:

```powershell
python src/literature_events.py data/processed/omni_2025_clean.csv data/events --history data/events/literature_event_catalogue.csv
```

The output is a new `*_literature_events.csv` file in this folder. In the dashboard, upload the same saved catalogue in the optional historical-catalogue control. The estimated percentage is a smoothed nearest-neighbor vote for a matching anomaly family. It is not a calibrated probability that two events share a cause or are the same physical event. At least three earlier examples are required before a percentage is shown.

The paper's OMNI-compatible rules are low proton temperature (`Tp/Tex <= 0.5`), low plasma beta (`beta <= 0.1`), and nearly radial field (`|Bx/B| >= 0.9`) when `Bx` is present. Electron-based anomaly families require suprathermal-electron measurements, which are not present in this OMNI input, so they are not inferred here.

## Reproducible Dst storm proxy catalogue

`src/build_dst_storm_catalogue.py` creates `event_labels_dst_proxy.csv` and `catalog_coverage_dst_proxy.csv` from annual NASA OMNI2 files. It defines a geomagnetic storm proxy as a Dst run at or below -50 nT and merges runs separated by up to 12 hours, matching the project's storm-evaluation rule. Coverage is declared only for continuous hours with valid Dst; missing Dst hours remain outside coverage.

Example for 2020-2026:

```powershell
python src/build_dst_storm_catalogue.py data/raw/omni2_2020.dat data/raw/omni2_2021.dat data/raw/omni2_2022.dat data/raw/omni2_2023.dat data/raw/omni2_2024.dat data/raw/omni2_2025.dat data/raw/omni2_2026.dat
```

This is a reproducible storm proxy catalogue derived from NASA OMNI observations. It supports evaluation of geomagnetic-storm detection; it does not identify all ICMEs, CIR/SIRs, shocks, or other solar-wind anomalies. Do not describe it as a NASA-published event catalogue. Use a separately sourced and reviewed event list with complete coverage to evaluate those event types.

The dashboard loads this proxy catalogue by default when no override files are uploaded.

## Calibrated event-class probabilities

The dashboard has an optional supervised probability model. It estimates, for each hour, the chance that its current and trailing OMNI readings fall inside a named event class. It does not claim that an hour matches the identity or cause of one particular historical event.

To replace the default proxy with another event class, prepare two CSV files using `event_labels_template.csv` and `catalog_coverage_template.csv`:

- Event labels: one row per verified interval, with `event_id`, UTC `start` and `end`, `event_type`, `source`, optional `confidence`, and notes. Use a consistent class label (for example, `ICME`) across all rows.
- Coverage: one row per continuous, explicitly reviewed time span and event class, with `coverage_start`, `coverage_end`, `coverage_complete`, and `source`. Set `coverage_complete=true` only when the source catalogue is sufficiently complete for that class over the full span. Hours outside listed events are treated as background, so an incomplete catalogue would create false negative labels.

Upload both CSVs alongside multi-year OMNI data. For each class, Aeolus trains on the earliest 60% of the covered timeline, calibrates on the next 20%, and evaluates on the latest 20%. It uses trailing-only features to avoid looking into the future. Probabilities are displayed only from the calibration cutoff onward. At least 10 training events, 5 calibration events, and 5 held-out events are required; otherwise the dashboard reports that evidence is insufficient and does not show a probability for that class.

The evaluation table reports Brier score, Brier skill against training-period event frequency, log loss, average precision, expected calibration error, and a reliability diagram. Check all metrics and the event catalogue before interpreting the number as useful. Metrics are hourly; neighboring hours are correlated. A calibrated model cannot correct incomplete or inconsistent event labels, and performance may change between solar cycles. Keep source/version details for every catalogue and update the evaluation when the model or labels change.

## Reference tables from the two supplied PDFs

- `historical_solar_wind_events.csv` contains the dated cases and reported measurements from `historical_solar_wind_events.pdf`.
- `solar_wind_routines.csv` contains regime ranges and recurrence notes from `solar_wind_routines.pdf`.

The dashboard can score only numeric signatures that overlap with available OMNI measurements. Unavailable, estimated, or non-Earth measurements are kept in the tables with source notes and are excluded from numeric scoring where appropriate. The historical similarity percentage is a transparent rule-overlap score, not a calibrated probability. Verify the original references before using these PDF summaries as published scientific ground truth.

The PDF-derived entries are already loaded in those two CSVs. Keep the original PDFs in this `data/events/` folder if you want the sources bundled with your local project; the dashboard does not parse PDF files. To add more information, open **Manage historical events and solar-wind routines** at the bottom of the dashboard. You can add rows in the editable tables and save them, or import CSV rows. The dashboard writes changes back to `historical_solar_wind_events.csv` and `solar_wind_routines.csv` in this folder. Download each current CSV from that section to use as the format for imports.
