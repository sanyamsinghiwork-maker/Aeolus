"""Shared solar-wind physics calculations (Li et al. 2021, ApJ 923, 105).

Centralizes the OMNI-observable physical definitions so that detection,
interval characterization, literature-episode extraction, and attribution
all use identical formulas:
  - Expected proton temperature Tex(Vp): Eq. 1 (Lopez & Freeman 1986)
  - Proton-only plasma beta: Eq. 2 (p_proton / p_magnetic, no electron term)
  - Nearly radial magnetic field (NRF): |Bx / B| >= 0.9 (Section 3.4)
  - Sector boundary / HCS crossing: 12-hour smoothed Bx sign change
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K_BOLTZMANN = 1.380649e-23      # J / K
MU_0 = 1.25663706212e-6         # N / A^2

LOW_TP_RATIO_MAX = 0.5
LOW_BETA_MAX = 0.1
NRF_RATIO_MIN = 0.9


def expected_temperature_k(speed: pd.Series | np.ndarray) -> pd.Series:
    """Li et al. (2021) Eq. 1 (Lopez & Freeman 1986), converted from 10^3 K to K.

        Tex (10^3 K) = (0.031 * Vp - 5.1)^2   for Vp < 500 km/s
        Tex (10^3 K) = 0.51 * Vp - 142.0      for Vp >= 500 km/s
    """
    is_series = isinstance(speed, pd.Series)
    v = pd.to_numeric(speed if is_series else pd.Series(speed), errors="coerce")
    tex_k3 = pd.Series(np.nan, index=v.index, dtype=float)
    low = v < 500.0
    high = v >= 500.0
    tex_k3.loc[low] = (0.031 * v.loc[low] - 5.1) ** 2
    tex_k3.loc[high] = 0.51 * v.loc[high] - 142.0
    # Guard against unphysical Vp < 164.5 km/s where 0.031*Vp - 5.1 <= 0
    valid = v.notna() & (v > 165.0) & (tex_k3 > 0)
    return (tex_k3 * 1000.0).where(valid)


def proton_plasma_beta(df: pd.DataFrame) -> pd.Series:
    """Proton-only plasma beta (Li et al. 2021 Eq. 2).

        beta_p = (n_p * k_B * T_p) / (B^2 / (2 * mu_0))

    Computes beta strictly from proton density (Np, cm^-3), proton temperature
    (Tp, K), and IMF magnitude (B_avg, nT). Does NOT use NASA OMNI's built-in
    `plasma_beta` column, which adds a fixed electron/alpha thermal term.
    """
    np_cm3 = pd.to_numeric(df["Np"], errors="coerce")
    tp_k = pd.to_numeric(df["Tp"], errors="coerce")
    b_nt = pd.to_numeric(df["B_avg"], errors="coerce")

    np_m3 = np_cm3 * 1e6
    b_t = b_nt * 1e-9
    beta = (2.0 * MU_0 * np_m3 * K_BOLTZMANN * tp_k) / b_t.pow(2)
    valid = (np_cm3 > 0) & (tp_k > 0) & (b_nt > 0)
    return beta.where(valid)


def nrf_ratio(df: pd.DataFrame) -> pd.Series:
    """Return |Bx / B_avg| clipped to [0, 1], or all-NaN if Bx is absent."""
    if "Bx" not in df.columns or "B_avg" not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    bx = pd.to_numeric(df["Bx"], errors="coerce")
    bmag = pd.to_numeric(df["B_avg"], errors="coerce").where(lambda s: s > 0)
    return (bx.abs() / bmag).clip(0.0, 1.0)


def smoothed_bx_crossing(bx_series: pd.Series, window_h: int = 12,
                         min_periods: int = 6, min_abs_nt: float = 0.5) -> bool:
    """Detect a clean sector-boundary (HCS) sign change in 12-h smoothed Bx.

    Following Li et al. (2021), smoothing Br/Bx over 12 hours suppresses
    short-timescale Alfvénic fluctuations that otherwise cause ~40% of quiet
    windows to show raw Bx sign flips.
    """
    if bx_series is None or bx_series.empty:
        return False
    bx = pd.to_numeric(bx_series, errors="coerce")
    smooth = bx.rolling(window_h, center=True, min_periods=min_periods).mean().dropna()
    if len(smooth) < 2:
        return False
    return bool((smooth.min() < -min_abs_nt) and (smooth.max() > min_abs_nt))
