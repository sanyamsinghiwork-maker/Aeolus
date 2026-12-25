"""Segment 6b: unsupervised machine-learning detector (Isolation Forest).

WHY UNSUPERVISED
  There is no reliable hour-by-hour label for "anomalous solar wind". Event
  catalogues list only some structures (ICMEs, shocks) and say nothing about
  the many other unusual hours. An unsupervised model learns what typical
  hours look like and scores how isolated each hour is from them.

WHY ISOLATION FOREST
  * works on several parameters at once (finds unusual COMBINATIONS that a
    per-parameter threshold misses, e.g. density normal but Tp very low for
    that speed)
  * needs no distribution assumption (solar wind variables are skewed)
  * cheap and nearly parameter-free; the main knob is the flag rate

FEATURES
  The rolling robust z-scores of Vsw, Np, Tp, |B|, Bz from detect.py (so "normal"
  follows the 27-day background) plus log10(Tp / T_expected(Vsw)), the
  temperature-speed anomaly that marks ICMEs.

OUT-OF-SAMPLE USE
  fit() on one period, score() on another. The flag threshold is the quantile
  of the TRAINING scores, so a new period is judged against the old "normal".
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from intervals import expected_Tp

Z_FEATURES = ["z_Vsw", "z_Np", "z_Tp", "z_B_avg", "z_Bz_gsm"]
FLAG_RATE = 0.035           # fraction of training hours flagged (tuned in tune.py)
SEED = 0


def features(df):
    """Feature matrix (rows with any missing feature are NaN -> not scored)."""
    X = df[Z_FEATURES].copy()
    X["logTp_ratio"] = np.log10(df["Tp"].where(df["Tp"] > 0)
                                / expected_Tp(df["Vsw"]))
    return X


class MLDetector:
    def __init__(self, flag_rate=FLAG_RATE, n_estimators=300, seed=SEED):
        self.flag_rate = flag_rate
        self.model = IsolationForest(n_estimators=n_estimators, contamination="auto",
                                     random_state=seed, n_jobs=1)
        self.cols = None
        self.mu = self.sd = None
        self.threshold = None

    def fit(self, df):
        X = features(df).dropna()
        self.cols = list(X.columns)
        self.mu, self.sd = X.median(), (X - X.median()).abs().median() * 1.4826
        self.sd = self.sd.replace(0, 1.0)
        self.model.fit((X - self.mu) / self.sd)
        s = -self.model.score_samples((X - self.mu) / self.sd)
        self.threshold = float(np.quantile(s, 1 - self.flag_rate))
        return self

    def score(self, df):
        """Add ml_score (higher = more unusual) and flag_ml columns."""
        out = df.copy()
        X = features(out)
        ok = X.notna().all(axis=1)
        s = pd.Series(np.nan, index=out.index)
        s[ok] = -self.model.score_samples(((X[ok] - self.mu) / self.sd)[self.cols])
        out["ml_score"] = s
        out["flag_ml"] = (s > self.threshold).fillna(False)
        return out
