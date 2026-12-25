# Aeolus 2024–2026 temporal development evaluation (NASA OMNI Dst storm proxy)

## Scope and frozen settings

- Holdout years: 2024, 2025, 2026; training years: 2020, 2021, 2022, 2023.
- Detector mode: realtime; z threshold: 3.5; southward Bz: -13.0 nT; Isolation Forest flag rate: 0.04.
- Why these settings differ from the defaults (`retrospective`, `Bz <= -10 nT`, `flag_rate = 0.035`): this development evaluation tests a causal `realtime` (past-only) baseline on multi-year 2020–2023 training; a stricter southward Bz limit (-13 nT) limits routine southward-IMF false alarms, while a 4% Isolation Forest flag rate compensates for the higher variance of a causal rolling baseline.
- Evaluation status: **temporal development evaluation** (not a blinded final test), because earlier prototype runs inspected 2025–2026.
- Dst proxy: Dst <= -50 nT; storm intervals merge across gaps up to 12 h.
- Event match: prediction interval starts from 48 h before storm onset through the storm end; one-to-one assignment minimizes start-time distance after maximizing the number of matches.
- Dst is not a detector input. This evaluates detection of Dst-defined geomagnetic storms, not all solar-wind anomaly classes.

## Catalogue checks

- Events: 153; coverage spans: 1.
- Valid Dst hours in declared coverage: 60,980; missing Dst hours in the uploaded timeline: 388.
- Coverage endpoints: 2020-01-01 00:00:00 to 2026-12-15 19:00:00 UTC.
- All labels have unique IDs, hourly UTC timestamps, valid coverage, and a minimum Dst matching the OMNI readings.

## Held-out results

- Storm events: 82; combined predicted intervals: 146.
- One-to-one event matches: 52; event precision: 35.6%; event recall: 63.4%; event F1: 45.6%.
- Approximate 95% Wilson intervals: event precision 28.3–43.7%; event recall 52.6–73.0%.
- Unmatched predicted intervals: 94 (2.65 per valid-data month); unmatched Dst storms: 30.
- Median lead time among matches: 3.5 h (positive means detection started before Dst storm onset).

### Hourly and annual breakdown

```text
        period         detector  valid_dst_hours  storm_hours  flagged_hours  hour_precision_pct  hour_recall_pct  hour_f1_pct  hour_balanced_accuracy_pct  dst_event_recall_48h_pct  dst_intense_event_recall_pct  interval_geoeffective_fraction_pct
Held-out total      Statistical            25916         1495           1153               28.79            22.21        25.08                       59.42                      53.7                          83.3                                44.6
Held-out total Isolation Forest            25916         1495           1414               31.82            30.10        30.94                       63.08                      74.4                          95.8                                46.5
Held-out total         Combined            25916         1495           1893               26.57            33.65        29.69                       63.98                      76.8                         100.0                                42.5
          2024      Statistical             8784          600            433               42.96            31.00        36.01                       63.99                      55.6                          83.3                                41.9
          2024 Isolation Forest             8784          600            504               42.26            35.50        38.59                       65.97                      74.1                          91.7                                45.7
          2024         Combined             8784          600            655               36.03            39.33        37.61                       67.11                      77.8                         100.0                                40.0
          2025      Statistical             8760          551            392               21.17            15.06        17.60                       55.65                      42.9                          77.8                                44.1
          2025 Isolation Forest             8760          551            526               27.38            26.13        26.74                       60.74                      68.6                         100.0                                51.2
          2025         Combined             8760          551            689               23.37            29.22        25.97                       61.39                      68.6                         100.0                                46.9
          2026      Statistical             8372          344            328               19.21            18.31        18.75                       57.51                      70.0                         100.0                                44.4
          2026 Isolation Forest             8372          344            384               24.22            27.03        25.55                       61.71                      85.0                         100.0                                40.0
          2026         Combined             8372          344            549               19.31            30.81        23.74                       62.65                      90.0                         100.0                                38.1
```

## Limitations and interpretation

- Event labels are reproducible Dst threshold episodes from the same OMNI data source, independent of the detector inputs but not an external ICME/CIR/shock catalogue.
- A Dst storm is only a proxy for geoeffectiveness. Quiet and non-geoeffective solar-wind anomalies are not represented as positive events.
- The event matching window and detector settings were fixed for this run. Earlier dashboard exports and prior analyses have already exposed some later-year results, so this is a temporal held-out development evaluation, not a blinded final test.
- Keep these years out of further tuning. For a genuinely untouched final test, evaluate a new future period or a separately sourced catalogue after freezing the method.
- Use the event match CSV and false-alarm CSV to audit individual cases. Obtain an independent, complete event catalogue before claiming event-type accuracy.

Detailed tables: `dst_holdout_metrics.csv`, `dst_holdout_event_metrics.csv`, `dst_holdout_event_matches.csv`, `dst_holdout_false_alarms.csv`.
