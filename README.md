# Aeolus solar wind monitor

Aeolus analyses hourly NASA OMNI solar-wind data with a rolling robust-z detector and an Isolation Forest. Its upload dashboard flags candidate anomalous intervals and compares each interval with earlier detected intervals in the uploaded history.

## Run the dashboard

Extract the ZIP, open PowerShell in the extracted `aeolus` folder, and use Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

The version marker in `.python-version` records the supported interpreter. The dependency ranges in `requirements.txt` include the packages needed by the dashboard, scientific calculations, and evaluation scripts.

Upload one or more `.dat` or `.csv` files. The `.dat` reader uses the NASA OMNI2 fixed-width format. CSV files need a `time` column and these measurement columns: `Vsw`, `Np`, `Tp`, `B_avg`, `Bz_gsm`, and `Dst`. Use multiple years when possible: earlier detected intervals provide the comparison history, and the dashboard lets you select years used to train the Isolation Forest.

When the upload or a detector setting changes, Streamlit reruns the analysis and refreshes the chart, candidate intervals, recent-hour flag count, and past-interval comparisons. Use the graph switch to show either the full observed series or flagged anomaly hours. This is upload-driven updating; it does not poll NASA or another live data feed automatically.

## Downloading NASA OMNI2 data

Raw `.dat` files are excluded from Git via `.gitignore`. Download the hourly NASA OMNI2 ASCII files (`omni2_2020.dat` through `omni2_2026.dat`) from NASA GSFC SPDF:

- https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/

Place the downloaded `.dat` files in `data/raw/` for command-line runs (`src/aeolus.py`, `src/evaluate_dst_holdout.py`), or upload them directly in the Streamlit dashboard.

## Command-line pipeline

```powershell
python src/aeolus.py data/raw/omni2_2025.dat data/raw/omni2_2026.dat --train-years 2025
```

The pipeline writes cleaned and scored data under `data/processed/` and interval catalogues and plots under `results/`. Add `--mode realtime` for a past-only rolling baseline. The default retrospective baseline uses past and future data around each scored hour.

## Segment 8: paper-based event catalogue

The project also applies two rules from Li et al. (2021): low proton temperature (`Tp/Tex <= 0.5`) and low proton plasma beta (`beta <= 0.1`). It writes a separate `*_literature_events.csv` catalogue under `data/events/`. The optional starter history file is `data/events/literature_event_catalogue.csv`; add earlier generated or verified event rows to it to compare later uploads against saved examples. The dashboard also accepts this catalogue as an optional upload.

```powershell
python src/literature_events.py data/processed/omni_2025_clean.csv data/events --history data/events/literature_event_catalogue.csv
```

The family-match percentage uses nearest-neighbor similarity among earlier episodes and needs at least three examples. It is an exploratory similarity estimate, not a calibrated probability of a shared physical cause or event identity. Electron-based signatures are omitted because the uploaded OMNI variables do not include suprathermal-electron measurements. The nearly radial field signature is evaluated when the input includes `Bx`.

## Period reports and supplied reference PDFs

Use **Report time period** in the dashboard sidebar to select dates. The report filters the graph and event lists to that range and shows timestamp gaps, per-variable missing percentages, candidate-event counts, routine-pattern range overlap, and resemblance scores against the historical cases supplied in the PDFs. Results for a changed period reuse cached analysis while the uploaded data and detector settings stay the same.

The source summaries are transcribed into `data/events/historical_solar_wind_events.csv` and `data/events/solar_wind_routines.csv`. Historical-case percentages are rule-based signature resemblance scores, not calibrated event probabilities. Several records contain estimates, incomplete measurements, or non-Earth spacecraft observations; the source note identifies these limitations. Slow/fast wind percentages are the share of valid selected hours in the listed speed and density ranges. CIR is only a compression screening proxy. HCS, Alfvénic fluctuations, and switchbacks are listed but not automatically scored because the uploaded hourly OMNI columns do not support reliable identification.

The supplied PDF summaries are already in those two CSV files. At the bottom of the dashboard, expand **Manage historical events and solar-wind routines** to edit/add records or import rows from CSV. Changes save to `data/events/historical_solar_wind_events.csv` and `data/events/solar_wind_routines.csv`. The dashboard does not read PDF files directly; keep the originals in `data/events/` for reference, then enter new facts in the tables or import a CSV based on the downloadable formats.

## Calibrated event-class model

The dashboard includes a supervised classifier that estimates whether an **hourly reading** belongs to a catalogued class. By default it loads the included NASA OMNI Dst storm proxy labels and coverage files. That model recognizes hours inside Dst-defined storm episodes; it does not identify ICME, CIR/SIR, or shock classes. To evaluate those classes, upload both a reviewed event-label CSV and a complete-coverage CSV using `data/events/event_labels_template.csv` and `data/events/catalog_coverage_template.csv`. Do not mark coverage complete unless the source was reviewed for that class.

For each class, the model uses past-only solar-wind features, trains on the earliest 60% of covered time, calibrates on the next 20%, and reports metrics on the latest 20%. The minimum evidence is 10 events for training and 5 events each for calibration and final holdout. When the evidence is insufficient, no probability is shown. The current PDF reference list and a single-year file do not meet these requirements. The probability means “this hour belongs to the named event class,” not “this is the same event as a named historical storm.”

The held-out report includes Brier score, Brier skill against training-period event frequency, log loss, average precision, and expected calibration error. With the supplied 2020-2026 proxy catalogue, the chronological split has 71 training, 48 calibration, and 34 test storm episodes. These probability metrics concern Dst storm hours only; neighboring hours are correlated. Catalog omissions, label disagreements, and changes between solar cycles can all degrade calibration.

## What the detector reports

- Statistical flags use the largest absolute rolling robust z-score across solar-wind speed, density, temperature, and field magnitude. Sustained southward GSM Bz is flagged separately.
- Isolation Forest flags rare combinations of features. Its flag threshold is set from the selected training years.
- Past-event matches are nearest feature comparisons among earlier detected intervals in the uploaded data. The displayed similarity estimate is based on feature distance; it is not a calibrated probability or verified event identity.
- Dst is used to review geomagnetic response; it is not a detector input. `type_guess` labels are heuristic and need validation against published event lists.

The dashboard's **Validation against Dst storm proxy** table compares hourly detector flags with observed Dst <= -50 nT, separately for the Isolation Forest training years and the held-out years. It reports accuracy, balanced accuracy, precision, recall, F1, and storm-event recall with a 48-hour lead window. Raw accuracy can look high when storm hours are rare; interpret balanced accuracy and precision/recall together. Dst is only a proxy for geoeffectiveness, not ground truth for every solar-wind anomaly. Use `realtime` mode for a past-only rolling baseline; the default `retrospective` baseline is centered and uses neighboring future measurements.

## Reproducible 2024-2026 development evaluation

`src/evaluate_dst_holdout.py` validates the Dst proxy labels and coverage, runs the detectors with fixed settings, and writes a yearly metrics table, one-to-one event matches, false alarms, and a Markdown report under `reports/evaluation/`. The current run trains Isolation Forest on 2020-2023 and evaluates on 2024-2026 in `realtime` mode. It matches a predicted interval start from 48 hours before Dst storm onset through the storm end, with each prediction and storm matched at most once.

The supplied run finds 52 one-to-one matches among 82 Dst storms and 146 predicted intervals (event precision 35.6%, recall 63.4%, F1 45.6%; 2.65 unmatched intervals per valid-data month). Annual hourly and 48-hour storm-recall results are in the report. Earlier dashboard exports and analyses exposed some later-year results, so this is a temporal development evaluation, not a blinded final test. Freeze any future changes and use a new period or an independent catalogue for final validation.

## Project contents

- `src/`: fixed-width reader, cleaner, detectors, interval catalogue, and batch pipeline.
- `src/literature_events.py`: paper-based event rules and historical similarity segment.
- `src/period_report.py`: selected-period quality and event-reference comparison.
- `src/event_probability.py`: time-aware event-class classifier and probability calibration.
- `data/events/`: saved event history plus routine and historical reference tables.
- `app/streamlit_app.py`: upload-first dashboard.
- `reports/REPORT.md`: current project report (methods, MAD results, limitations, and conclusions).
- `reports/evaluation/`: newer 2024-2026 Dst-proxy development evaluation and audit tables.
- `requirements.txt`: Python packages required by the pipeline and dashboard.

Raw inputs and generated plots are not bundled in this streamlined project copy. Keep original NASA files in `data/raw/` for command-line runs; the dashboard accepts uploads directly.

## Run the synthetic checks

Install the project dependencies first, then run:

```powershell
python -m pytest -q
```

The checks cover data cleaning, event attribution, reference matching, physics calculations, file validation, and detector behavior. They use synthetic inputs and do not replace validation against an independent event catalogue.
