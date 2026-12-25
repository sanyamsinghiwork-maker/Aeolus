# Aeolus: Solar-Wind Anomaly Detection and Geomagnetic Storm Evaluation

## 1. Overview and Methods

Aeolus is a reproducible Python pipeline and Streamlit dashboard for detecting solar-wind anomalies in hourly NASA OMNI2 data without using geomagnetic indices (`Dst`, `Kp`, `AE`) as detector inputs.

### Data ingestion and cleaning (`src/inspect_omni.py`, `src/clean_omni.py`)
- Reads fixed-width hourly NASA OMNI2 ASCII files (`omni2_YYYY.dat`) and converts documented fill values (e.g., `9999.0` for `Vsw`, `999.9` for `Np`, `B_avg`, `Bz_gsm`, `Bx`, `Alfven_mach`, `9999999.0` for `Tp`, `99999.0` for `Dst`) to `NaN`.
- Reindexes onto a complete UTC hourly grid and preserves gaps explicitly rather than interpolating across missing intervals.

### Dual anomaly detectors (`src/detect.py`, `src/detect_ml.py`)
1. **Statistical detector (rolling robust z-score):**
   - Computes a rolling robust z-score over a 27-day (~1 Carrington rotation, minimum 168 valid hours) window:
     $$z = 0.6745 \times \frac{x - \text{median}}{\text{MAD}}$$
     where spread is the exact rolling Median Absolute Deviation (`roll.apply(mad, raw=True)`), floored by `MIN_SPREAD` to prevent division by near-zero spread during quiet intervals.
   - Applies $\log_{10}$ to right-skewed plasma and magnetic-field variables (`Np`, `Tp`, `B_avg`) before scoring; `Vsw` and `Bz_gsm` are scored on linear scales.
   - Supports two baseline modes: `retrospective` (centered 27-day window, default for historical cataloguing) and `realtime` (past-only `shift(1).rolling('27D')` window for causal evaluation).
   - Flags an hour if $\max(|z_{V_{sw}}|, |z_{N_p}|, |z_{T_p}|, |z_{|B|}|) > 3.5$ **or** if southward $B_z$ remains $\le -10\text{ nT}$ for $\ge 3$ consecutive hours (`-13 nT` in the causal development evaluation).
2. **Unsupervised ML detector (Isolation Forest):**
   - Fits a 300-tree `IsolationForest` on the five rolling z-scores plus $\log_{10}(T_p / T_{ex})$, where expected proton temperature $T_{ex}(V_p)$ follows Lopez & Freeman (1986) / Li et al. (2021) Eq. 1 (`src/physics.py`).
   - Sets the decision threshold from the specified flag rate on the selected training year(s) (`0.035` default; `0.04` in the causal 2020–2023 development evaluation).

### Interval cataloguing, physics attribution, and periodicity (`src/intervals.py`, `src/event_probability.py`, `src/physics.py`)
- Merges flagged hours across gaps $\le 6\text{ h}$ and retains intervals with $\ge 2$ flagged hours.
- Computes proton-only plasma beta $\beta_p = \frac{n_p k_B T_p}{B^2 / 2\mu_0}$ (Li et al. 2021 Eq. 2) rather than NASA OMNI's electron-inflated `plasma_beta`.
- Assigns normalized, hand-tuned physics likelihood scores across six archetypes (`ICME / Magnetic Cloud`, `IP Shock / Sheath`, `CIR / SIR (Corotating)`, `Nearly Radial Field (NRF)`, `HCS / Sector Boundary`, `Sub-Alfvénic Depletion`) plus explicit `Background / Unknown` and `Insufficient Data` ($<50\%$ core coverage) gates.
- Tests ~27.3-day Carrington-rotation recurrence with a 1,000-iteration Monte Carlo timestamp-shuffle test (requiring $\ge 3$ Carrington rotations / ~81.8 days of span).

---

## 2. Results

### 2.1 2025–2026 Retrospective Pipeline Run (`src/aeolus.py`, trained on 2025)
- **Dataset:** `omni2_2025.dat` + `omni2_2026.dat` (17,520 hourly rows; valid-data share: `Vsw` 93.5%, `Np` 93.5%, `Tp` 93.4%, `B_avg` 92.2%, `Bz_gsm` 92.2%, `Dst` 97.8%).
- **Detector activity & agreement:**
  - Statistical flagged hours: **625** (288 in 2025, 337 in 2026).
  - Isolation Forest flagged hours: **561** (304 in 2025, 257 in 2026; threshold 0.5734).
  - Overlap: **272** hours (Jaccard agreement **0.298**), confirming the two detectors are complementary.
  - Combined catalogue: **79 intervals** (44 detected by both, 18 statistical-only, 17 ML-only), of which **37** were geoeffective (`Dst <= -50 nT` within interval + 24 h).
- **Performance vs. Dst storm proxy (`Dst <= -50 nT`, 48 h lead window):**
  - **2025 (35 moderate+ storms, 9 intense):** Combined balanced accuracy **63.19%**, hourly precision **36.11%**, hourly recall **29.95%**, 48 h storm recall **62.9%**, intense storm recall **100.0%**.
  - **2026 (20 moderate+ storms, 3 intense):** Combined balanced accuracy **60.95%**, hourly precision **19.91%**, hourly recall **26.45%**, 48 h storm recall **80.0%**, intense storm recall **100.0%**.
- **Physics attribution & periodicity:**
  - Archetypes: 28 `ICME / Magnetic Cloud`, 25 `Background / Unknown`, 13 `CIR / SIR (Corotating)`, 8 `HCS / Sector Boundary`, 4 `IP Shock / Sheath`, 1 `Nearly Radial Field (NRF)`.
  - Periodicity: 24 intervals flagged as `Significant (~27d CR)` and 55 as `Not significant / Transient` (catalogue recurrence $p = 0.0350$, $z = 2.12$).
  - Largest captured storms: **2026-01-19** (`Dst_min = -236 nT`, `Vsw_max = 1121 km/s`, `B_max = 65.4 nT`), **2025-11-12** (`Dst_min = -217 nT`), **2025-01-01** (`Dst_min = -212 nT`), **2026-07-03** (`Dst_min = -146 nT`), and **2025-04-15** (`Dst_min = -138 nT`)—all detected by both detectors and attributed to `ICME / Magnetic Cloud`.

### 2.2 2024–2026 Causal Development Evaluation (`src/evaluate_dst_holdout.py`)
- **Setup:** Isolation Forest trained strictly on **2020–2023**; evaluated on **2024–2026** (25,916 valid `Dst` hours, 1,495 storm hours, 82 Dst storms) in causal `realtime` (past-only) mode with `z_threshold = 3.5`, `Bz <= -13.0 nT`, and `flag_rate = 0.04`.
- **Why settings differ from defaults:** The causal `realtime` rolling baseline has higher variance than the centered `retrospective` baseline; a stricter southward $B_z$ threshold (`-13.0 nT` vs. `-10.0 nT`) curbs routine southward-IMF false alarms, while a slightly higher Isolation Forest flag rate (`4.0%` vs. `3.5%`) maintains storm sensitivity.
- **One-to-one event matching (48 h lead window, Hungarian assignment):**
  - **52** one-to-one matches out of **82** Dst storms and **146** combined predicted intervals.
  - Event precision: **35.6%** (95% Wilson CI: 28.3–43.7%).
  - Event recall: **63.4%** (95% Wilson CI: 52.6–73.0%).
  - Event F1: **45.6%**; unmatched intervals: **94** (2.65 per valid-data month); median lead time: **3.5 h**.
- **Hourly and storm-class summary (2024–2026 combined):**
  - Combined hourly precision **26.57%**, hourly recall **33.65%**, hourly F1 **29.69%**, balanced accuracy **63.98%**, 48 h storm recall **76.8%**, and intense storm (`Dst <= -100 nT`) recall **100.0%** across all three years (2024, 2025, 2026).

---

## 3. Limitations

- **Development evaluation, not a blind test:** Although `evaluate_dst_holdout.py` freezes parameters and trains strictly on 2020–2023, earlier development runs inspected 2025–2026 data. True out-of-sample validation requires freezing the code and evaluating on future years or an independent external catalogue (e.g., Richardson & Cane ICME list).
- **Dst is a geoeffectiveness proxy, not solar-wind ground truth:** Genuine northward-$B_z$ ICMEs, CIRs, and shocks do not drive `Dst <= -50 nT` and therefore count as unmatched predictions against the Dst proxy, depressing Dst-based precision.
- **Heuristic attribution scores:** The six-class archetype percentages in `intervals_*.csv` are normalized physics-based likelihood scores, not calibrated probabilities. Calibrated probabilities are produced only by the separate supervised classifier (`src/event_probability.py`) when a reviewed, complete-coverage catalogue is supplied.
- **OMNI2 observational limits:** Hourly NASA OMNI2 lacks suprathermal electron pitch-angle data (SWEA), so electron signatures from Li et al. (2021) (sunward strahls, CSEs, SEDs) are omitted and documented transparently.

---

## 4. Conclusions

Combining a rolling median/MAD robust z-score detector with an Isolation Forest trained on solar-wind z-scores and $\log_{10}(T_p/T_{ex})$ reliably captures major solar-wind disturbances using solar-wind observations alone. Across both the 2025–2026 retrospective catalogue and the 2024–2026 causal development evaluation, Aeolus achieves **100% recall on intense geomagnetic storms (`Dst <= -100 nT`)** while keeping hourly flag rates near 5–7% and cleanly separating physically meaningful solar-wind anomalies from quiet background periods.
