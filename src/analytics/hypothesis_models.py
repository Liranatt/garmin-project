"""Stated-hypothesis models with HAC (Newey-West) standard errors.

For each outcome y in OUTCOMES:

    y(t) ~ y(t-1) + load(t-1) + stress(t-1) + day-of-week(t) + linear trend

(the stress term is dropped when stress is the outcome).  Lags are
calendar-based: the input must be a daily DatetimeIndex frame, so ``shift(1)``
is "the previous calendar day" (gaps give NaN rows that are dropped).  Standard
errors are Newey-West (``cov_type='HAC'``, 7 lags).  ``load`` is scaled to
per-100-EPOC.

The tested hypotheses are the load and stress coefficients (one test each per
outcome); Benjamini-Hochberg FDR is applied across that whole set.  A split-half
replication (first vs second half of the window, non-overlapping) is attached
to every tested coefficient: REPLICATED means same sign and p<0.05 in both
halves.  Models need n >= MIN_N complete cases.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm

try:
    from .stats_utils import benjamini_hochberg
except ImportError:  # flat import (src/ on sys.path)
    from analytics.stats_utils import benjamini_hochberg

log = logging.getLogger("hypothesis_models")

OUTCOMES = ["hrv_last_night", "resting_hr", "sleep_score", "sleep_seconds", "stress_level"]
# units of the outcome, so a coefficient such as "+335 per 100 EPOC" is readable
OUTCOME_UNITS = {"hrv_last_night": "ms", "resting_hr": "bpm", "sleep_score": "score pts",
                 "sleep_seconds": "s of sleep", "stress_level": "stress pts"}
LOAD_COL = "train_load"
STRESS_COL = "stress_level"
MIN_N = 40
HAC_LAGS = 7
LOAD_SCALE = 100.0  # report load effect per 100 EPOC


def _design(data: pd.DataFrame, outcome: str, load_col: str, stress_col: str):
    y = data[outcome]
    cols = {"y": y, "ar1": y.shift(1), "load": data[load_col].shift(1) / LOAD_SCALE}
    include_stress = outcome != stress_col and stress_col in data.columns
    if include_stress:
        cols["stress"] = data[stress_col].shift(1)
    frame = pd.DataFrame(cols)
    frame["trend"] = np.arange(len(frame), dtype=float)
    dow = pd.Series(data.index.day_of_week, index=data.index)
    dummies = pd.get_dummies(dow, prefix="dow", drop_first=True).astype(float)
    frame = pd.concat([frame, dummies], axis=1).dropna()
    return frame, include_stress


def _fit(data: pd.DataFrame, outcome: str, load_col: str, stress_col: str,
         min_n: int, hac_lags: int) -> Optional[Dict[str, Any]]:
    if outcome not in data.columns or load_col not in data.columns:
        return None
    frame, include_stress = _design(data, outcome, load_col, stress_col)
    if len(frame) < min_n:
        return None
    X = frame.drop(columns=["y"])
    # drop constant columns (e.g. missing weekday in a short half)
    X = X.loc[:, X.std() > 1e-12]
    X = sm.add_constant(X, has_constant="add")
    for needed in ("ar1", "load"):
        if needed not in X.columns:
            return None
    try:
        res = sm.OLS(frame["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    except Exception as exc:  # singular design etc.
        log.warning("hypothesis model %s failed: %s", outcome, exc)
        return None
    ci = res.conf_int()
    out: Dict[str, Any] = {"n": int(res.nobs), "terms": {}}
    names = ["ar1", "load"] + (["stress"] if include_stress and "stress" in X.columns else [])
    for nm in names:
        out["terms"][nm] = {
            "coef": float(res.params[nm]), "ci_low": float(ci.loc[nm, 0]),
            "ci_high": float(ci.loc[nm, 1]), "p": float(res.pvalues[nm]),
        }
    return out


def fit_hypothesis_models(
    data: pd.DataFrame,
    outcomes: Optional[List[str]] = None,
    load_col: str = LOAD_COL,
    stress_col: str = STRESS_COL,
    min_n: int = MIN_N,
    hac_lags: int = HAC_LAGS,
    split_half: bool = True,
) -> Dict[str, Any]:
    """Fit the stated-hypothesis models; see module docstring.

    Returns ``{"rows": [...], "n_tests": int, "skipped": [...]}`` where each row
    is a tested coefficient (term in {"load", "stress"}) with coef, 95% CI, p,
    BH q across all rows, n, and split-half replication fields. ``ar1_coef`` is
    attached for context.
    """
    outcomes = outcomes or OUTCOMES
    data = data.copy()
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("fit_hypothesis_models requires a DatetimeIndex frame")
    data = data.asfreq("D")
    mid = data.index[0] + (data.index[-1] - data.index[0]) / 2
    halves = (data.loc[data.index <= mid.normalize()], data.loc[data.index > mid.normalize()])

    rows: List[Dict[str, Any]] = []
    skipped: List[str] = []
    for outcome in outcomes:
        full = _fit(data, outcome, load_col, stress_col, min_n, hac_lags)
        if full is None:
            skipped.append(outcome)
            continue
        h_fits = [_fit(h, outcome, load_col, stress_col, min_n, hac_lags) for h in halves] if split_half else [None, None]
        for term in ("load", "stress"):
            if term not in full["terms"]:
                continue
            t = full["terms"][term]
            scale = 1.0  # load already scaled to per-100-EPOC in the design matrix
            row: Dict[str, Any] = {
                "outcome": outcome,
                "predictor": "train_load(t-1) per 100 EPOC" if term == "load" else "stress_level(t-1) per point",
                "term": term, "coef": t["coef"], "ci_low": t["ci_low"], "ci_high": t["ci_high"],
                "p": t["p"], "n": full["n"], "ar1_coef": full["terms"]["ar1"]["coef"],
                "scale": scale,
            }
            halves_info = []
            for hf in h_fits:
                if hf is not None and term in hf["terms"]:
                    halves_info.append({"coef": hf["terms"][term]["coef"],
                                        "p": hf["terms"][term]["p"], "n": hf["n"]})
                else:
                    halves_info.append(None)
            row["half1"], row["half2"] = halves_info
            if all(halves_info):
                same_sign = np.sign(halves_info[0]["coef"]) == np.sign(halves_info[1]["coef"]) == np.sign(row["coef"])
                row["replicated"] = bool(same_sign and halves_info[0]["p"] < 0.05 and halves_info[1]["p"] < 0.05)
            else:
                row["replicated"] = None  # halves too small to assess
            rows.append(row)

    if rows:
        q = benjamini_hochberg([r["p"] for r in rows])
        for r, qi in zip(rows, q):
            r["q"] = float(qi)
    return {"rows": rows, "n_tests": len(rows), "skipped": skipped}


def format_hypothesis_section(result: Dict[str, Any], n_days: int) -> List[str]:
    """Text lines for the agent-facing summary."""
    lines = ["[STATED-HYPOTHESIS MODELS - PRIMARY EVIDENCE]",
             "  Model per outcome: y(t) ~ y(t-1) + train_load(t-1) + stress(t-1) + day-of-week + trend,",
             "  OLS with Newey-West HAC errors (7 lags), calendar-based lags, FDR (BH) across the tested set.",
             "  Load effect is per 100 EPOC of the PREVIOUS day. CI = 95%."]
    rows = result.get("rows", [])
    if not rows:
        lines.append(f"  Not enough complete days (need n>={MIN_N}) in this {n_days}-day window; no models fitted.")
        lines.append("")
        return lines
    for r in rows:
        unit = (OUTCOME_UNITS.get(r["outcome"], "units") + " "
                + ("per 100 EPOC" if r["term"] == "load" else "per stress point"))
        flag = "FDR-significant (q<0.10)" if r["q"] < 0.10 else "not significant after FDR"
        if r.get("replicated") is True:
            rep = "split-half REPLICATED"
        elif r.get("replicated") is False:
            rep = "split-half NOT replicated"
        else:
            rep = "split-half n/a"
        lines.append(
            f"  {r['outcome']} <- {'train_load(t-1)' if r['term']=='load' else 'stress(t-1)'}: "
            f"coef={r['coef']*r['scale']:+.3f} {unit} (95% CI {r['ci_low']*r['scale']:+.3f} to {r['ci_high']*r['scale']:+.3f}), "
            f"p={r['p']:.4f}, q={r['q']:.3f}, n={r['n']} -> {flag}; {rep}"
        )
    if result.get("skipped"):
        lines.append(f"  Skipped (n<{MIN_N}): {', '.join(result['skipped'])}")
    lines.append("")
    return lines
