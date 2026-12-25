"""Segment 6: review and tune the detectors.

Protocol:
  * settings are CHOSEN on 2025 only
  * the chosen settings are then CHECKED once on 2026 (held-out year) when available
  * Dst is never an input to either detector
"""
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import detect
from clean_omni import clean
from detect_ml import MLDetector
from intervals import evaluate

RAW = {2025: "data/raw/omni2_2025.dat", 2026: "data/raw/omni2_2026.dat"}
CHOSEN_STAT = {"window": "27D", "z_threshold": 3.5, "bz_limit": -10.0}
CHOSEN_ML_RATE = 0.035


def load(year):
    df, _ = clean(RAW[year])
    return df


def sweep_stat(df):
    rows = []
    for window, z, bz in itertools.product(["13D", "27D", "54D"],
                                           [2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
                                           [-8.0, -10.0, -12.0]):
        out = detect.score(df, "retrospective", window=window, z_threshold=z, bz_limit=bz)
        rows.append({"window": window, "z_threshold": z, "bz_limit": bz,
                     **evaluate(out, "flag")})
    return pd.DataFrame(rows)


def sweep_ml(scored):
    rows = []
    for rate in [0.01, 0.02, 0.03, 0.035, 0.05, 0.07, 0.10]:
        det = MLDetector(flag_rate=rate).fit(scored)
        rows.append({"flag_rate": rate, **evaluate(det.score(scored), "flag_ml")})
    return pd.DataFrame(rows)


def check_holdout(df_train, df_holdout):
    """Evaluate the chosen 2025 settings once on the held-out 2026 year."""
    train_scored = detect.score(df_train, "retrospective", **CHOSEN_STAT)
    hold_scored = detect.score(df_holdout, "retrospective", **CHOSEN_STAT)
    det = MLDetector(flag_rate=CHOSEN_ML_RATE).fit(train_scored)
    hold_scored = det.score(hold_scored)
    hold_scored["flag_any"] = hold_scored["flag"] | hold_scored["flag_ml"]
    rows = [
        {"year": 2026, "detector": "statistical", **evaluate(hold_scored, "flag")},
        {"year": 2026, "detector": "isolation_forest", **evaluate(hold_scored, "flag_ml")},
        {"year": 2026, "detector": "either", **evaluate(hold_scored, "flag_any")},
    ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    res.mkdir(exist_ok=True)
    df25 = load(2025)

    st = sweep_stat(df25)
    st.to_csv(res / "tuning_stat.csv", index=False)
    print("Statistical detector, 2025 sweep (window 27D rows):")
    print(st[st.window == "27D"].to_string(index=False))

    base25 = detect.score(df25, "retrospective", **CHOSEN_STAT)
    ml = sweep_ml(base25)
    ml.to_csv(res / "tuning_ml.csv", index=False)
    print("\nIsolation Forest, 2025 sweep:")
    print(ml.to_string(index=False))

    if Path(RAW[2026]).is_file():
        df26 = load(2026)
        ho = check_holdout(df25, df26)
        ho.to_csv(res / "holdout_2026.csv", index=False)
        print("\nHeld-out 2026 check (chosen 2025 settings):")
        print(ho.to_string(index=False))
    else:
        print(f"\nNote: {RAW[2026]} not found; skipping held-out 2026 check.")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for (w, bz), g in st.groupby(["window", "bz_limit"]):
        if bz == -10.0:
            ax[0].plot(g.flag_rate_pct, g.storm_recall, "o-", label=f"window {w}")
    ax[0].set_xlabel("flagged hours (%)")
    ax[0].set_ylabel("storm recall (Dst <= -50)")
    ax[0].set_title("Statistical: threshold sweep (Bz -10 nT)")
    ax[0].legend()
    ax[1].plot(ml.flag_rate_pct, ml.storm_recall, "o-", color="C3")
    ax[1].set_xlabel("flagged hours (%)")
    ax[1].set_title("Isolation Forest: flag-rate sweep")
    plt.tight_layout()
    fig.savefig(res / "tuning.png", dpi=150)
