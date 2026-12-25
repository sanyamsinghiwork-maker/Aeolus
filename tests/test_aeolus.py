"""Automated test suite for Aeolus (covers all audit fixes)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import detect
from clean_omni import clean_dataframe
from event_probability import attribute_anomaly_types
from inspect_omni import read_omni_raw
from intervals import expected_Tp, tag_periodicity
from literature_events import detect_events
from period_report import _range_score, compare_interval_to_references
from physics import (
    expected_temperature_k,
    proton_plasma_beta,
    smoothed_bx_crossing,
)


def _make_quiet_df(hours: int = 240, start: str = "2025-03-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=hours, freq="h", name="time")
    return pd.DataFrame(
        {
            "Vsw": 400.0,
            "Np": 6.0,
            "Tp": 70000.0,
            "B_avg": 5.0,
            "Bx": 2.5,
            "By_gsm": 1.0,
            "Bz_gsm": 0.5,
            "Na_Np": 0.03,
            "P_flow": 2.0,
            "E_field": 0.0,
            "plasma_beta": 1.2,
            "Alfven_mach": 9.0,
            "sunspot_R": 60.0,
            "Kp": 10.0,
            "Dst": -5.0,
            "AE": 50.0,
        },
        index=idx,
    )


def test_proton_only_beta_ignores_omni_electron_term():
    df = _make_quiet_df(10)
    df["Np"] = 5.0
    df["Tp"] = 20000.0
    df["B_avg"] = 20.0
    # Inflated OMNI column with electron term
    df["plasma_beta"] = 0.5
    beta_p = proton_plasma_beta(df)
    expected = (2.0 * 1.25663706212e-6 * (5.0 * 1e6) * 1.380649e-23 * 20000.0) / (20.0e-9 ** 2)
    assert np.allclose(beta_p, expected)
    assert (beta_p <= 0.1).all()


def test_unified_tex_definition():
    v = pd.Series([350.0, 500.0, 700.0])
    assert np.allclose(expected_Tp(v), expected_temperature_k(v))


def test_periodicity_shuffle_rejects_random_events():
    rng = np.random.default_rng(123)
    base = pd.Timestamp("2025-01-01")
    offsets = np.sort(rng.uniform(0, 360, size=47))
    cat = pd.DataFrame(
        {
            "id": range(1, 48),
            "start": [base + pd.Timedelta(days=float(d)) for d in offsets],
            "end": [base + pd.Timedelta(days=float(d), hours=6) for d in offsets],
            "Vsw_max": rng.normal(550, 80, size=47),
            "Np_max": rng.lognormal(2.2, 0.4, size=47),
            "B_max": rng.lognormal(2.4, 0.3, size=47),
            "geoeffective": False,
        }
    )
    out = tag_periodicity(cat, n_shuffles=300, seed=7, data_span_days=365.0)
    assert (out["periodicity_flag"] == "Not significant / Transient").all()
    assert out["recurrence_p_value"].iloc[0] >= 0.05


def test_periodicity_requires_minimum_span():
    base = pd.Timestamp("2025-01-01")
    cat = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "start": [base, base + pd.Timedelta(days=27), base + pd.Timedelta(days=54)],
            "end": [base + pd.Timedelta(hours=6), base + pd.Timedelta(days=27, hours=6), base + pd.Timedelta(days=54, hours=6)],
            "Vsw_max": [600.0, 600.0, 600.0],
            "Np_max": [15.0, 15.0, 15.0],
            "B_max": [12.0, 12.0, 12.0],
            "geoeffective": [False, False, False],
        }
    )
    out = tag_periodicity(cat, data_span_days=60.0)
    assert (out["periodicity_flag"] == "Insufficient span (<3 CR)").all()
    assert out["recurrence_p_value"].isna().all()


def test_attribution_quiet_window_is_background():
    df = _make_quiet_df(72)
    ivs = pd.DataFrame([{"id": 1, "start": df.index[24], "end": df.index[36]}])
    out = attribute_anomaly_types(df, ivs)
    assert out.loc[0, "most_likely_type"] == "Background / Unknown"
    assert out.loc[0, "type_guess"] == out.loc[0, "most_likely_type"]


def test_attribution_all_nan_and_alternating_gaps():
    df = _make_quiet_df(48)
    # All-NaN interval
    df.iloc[10:20] = np.nan
    # Alternating-gap onset
    df.iloc[24:36:2, df.columns.get_loc("Vsw")] = np.nan
    ivs = pd.DataFrame(
        [
            {"id": 1, "start": df.index[10], "end": df.index[19]},
            {"id": 2, "start": df.index[26], "end": df.index[34]},
        ]
    )
    out = attribute_anomaly_types(df, ivs)
    assert out.loc[0, "most_likely_type"] == "Insufficient Data"
    assert pd.isna(out.loc[0, "top_probability_pct"])
    assert pd.notna(out.loc[1, "top_probability_pct"])


def test_smoothed_bx_rejects_single_hour_spike():
    bx = pd.Series([3.0] * 24)
    bx.iloc[12] = -2.0
    assert smoothed_bx_crossing(bx) is False


def test_historical_similarity_discriminates_quiet_vs_carrington():
    assert _range_score(20.0, 800.0, 1750.0) < 0.02
    assert _range_score(217.0, 800.0, 1750.0) < 0.05
    assert _range_score(900.0, 800.0, 1750.0) == 1.0


def test_invalid_short_dat_file_rejected(tmp_path):
    bad = tmp_path / "fake.dat"
    bad.write_text("2025   1  0  1234  1  2  3  4   5.0   5.0\n" * 24)
    with pytest.raises(ValueError, match="Invalid OMNI2 .dat format"):
        read_omni_raw(bad)


def test_detect_score_does_not_mutate_globals():
    df = _make_quiet_df(24 * 30)
    orig_z, orig_bz = detect.Z_THRESHOLD, detect.BZ_LIMIT
    _ = detect.score(df, "retrospective", z_threshold=2.2, bz_limit=-5.0)
    assert detect.Z_THRESHOLD == orig_z
    assert detect.BZ_LIMIT == orig_bz


def test_clean_dataframe_replaces_bx_and_mach_fills():
    df = _make_quiet_df(24)
    df.iloc[0, df.columns.get_loc("Bx")] = 999.9
    df.iloc[1, df.columns.get_loc("Alfven_mach")] = 999.9
    cleaned, _, _ = clean_dataframe(df)
    assert pd.isna(cleaned.iloc[0]["Bx"])
    assert pd.isna(cleaned.iloc[1]["Alfven_mach"])


def test_cli_pipeline_end_to_end(tmp_path):
    """Verify the main CLI pipeline (src/aeolus.py) runs end-to-end on synthetic OMNI2 .dat."""
    import aeolus as aeolus_cli
    from inspect_omni import COLUMNS

    def _fmt_record(year, doy, hour, vsw, n_p, tp, bmag, bz, dst):
        vals = {
            "year": year, "doy": doy, "hour": hour,
            "B_avg": bmag, "B_mag_of_avg": bmag, "Bx": 2.0,
            "By_gse": 1.0, "Bz_gse": bz, "By_gsm": 1.0, "Bz_gsm": bz,
            "Tp": tp, "Np": n_p, "Vsw": vsw, "Na_Np": 0.03,
            "P_flow": 2.0, "E_field": 0.0, "plasma_beta": 1.0,
            "Alfven_mach": 8.0, "Kp": 10, "sunspot_R": 50, "Dst": dst, "AE": 50,
            "pflux_flag": 0,
        }
        parts = []
        for name, width, fill in COLUMNS:
            v = vals.get(name, fill if fill is not None else 0)
            if isinstance(v, float):
                s = f"{v:>{width}.2f}"[:width]
            else:
                s = f"{int(v):>{width}d}"[:width]
            parts.append(s)
        return "".join(parts)

    dat_path = tmp_path / "omni2_2025.dat"
    lines = []
    for day in range(1, 31):
        for hr in range(24):
            # Inject a strong 12-hour storm on day 20
            if day == 20 and hr < 12:
                lines.append(_fmt_record(2025, day, hr, 780.0, 28.0, 20000.0, 24.0, -16.0, -110))
            else:
                lines.append(_fmt_record(2025, day, hr, 400.0 + (hr % 5), 6.0, 70000.0, 5.0, 0.5, -5))
    dat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    proc_dir = tmp_path / "processed"
    res_dir = tmp_path / "results"
    ev_dir = tmp_path / "events"
    aeolus_cli.main([
        str(dat_path),
        "--out-processed", str(proc_dir),
        "--out-results", str(res_dir),
        "--out-events", str(ev_dir),
        "--events", "1",
    ])
    assert (proc_dir / "omni_2025_clean.csv").is_file()
    assert (proc_dir / "omni_2025_scored.csv").is_file()
    assert (res_dir / "intervals_2025.csv").is_file()
    assert (res_dir / "summary_2025.txt").is_file()
    assert (ev_dir / "omni_2025_literature_events.csv").is_file()
