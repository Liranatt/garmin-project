"""Markov and KL-divergence layer helpers for correlation analysis.

Changes vs the original layer (statistical review, 2026-12):

* All transitions are calendar based: input is reindexed to a full daily
  calendar, a transition exists only between consecutive days.
* The conditional-KL ranking is tested against a permutation null.  The
  conditioning series is circularly shifted (random offset) ``n_perm`` times
  (>= 200); for every target the null statistic is the *maximum* KL over all
  candidate conditioners, so the p-value already accounts for picking the best
  of ~40 candidates.  A KL finding is reported only when ``perm_p < 0.05``.
* Adequate support: both conditioning levels need ``min_transitions_kl``
  transitions AND every (level, from-state) row needs ``min_row_support``
  observations; targets whose percentile bins collapse (a bin holding < 15% of
  observations, or duplicate edges) get no KL analysis.
* ``confidence`` is derived from the standard errors of the empirical
  transition probabilities (binomial SE per row), not from n alone.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

N_PERM_DEFAULT = 200
MIN_ROW_SUPPORT = 5
MIN_BIN_FRACTION = 0.15
PERM_ALPHA = 0.05
MIN_SHIFT = 14  # circular shifts stay >= 2 weeks away from the identity


def transition_se(counts: np.ndarray) -> Dict[str, Any]:
    """Binomial standard errors of empirical transition probabilities."""
    rows = counts.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(rows[:, None] > 0, counts / rows[:, None], 0.0)
        se = np.where(rows[:, None] > 0, np.sqrt(p * (1 - p) / rows[:, None]), np.nan)
    return {"p": p, "se": se, "row_counts": rows}


def confidence_from_se(counts: np.ndarray) -> (str, float):
    """Tier from the worst-case SE of the transition probabilities.

    HIGH: max SE <= 0.05, GOOD <= 0.07, MODERATE <= 0.10, else PRELIMINARY.
    Any state row with fewer than 5 observations forces PRELIMINARY.
    Returns (tier, max_se).
    """
    info = transition_se(counts)
    rows = info["row_counts"]
    if len(rows) == 0 or rows.min() < 5:
        se_max = float(np.nanmax(info["se"])) if np.isfinite(info["se"]).any() else float("nan")
        return "PRELIMINARY", se_max
    se_max = float(np.nanmax(info["se"]))
    if se_max <= 0.05:
        tier = "HIGH"
    elif se_max <= 0.07:
        tier = "GOOD"
    elif se_max <= 0.10:
        tier = "MODERATE"
    else:
        tier = "PRELIMINARY"
    return tier, se_max


def _alpha_table(adaptive_alpha_fn, n_max: int) -> np.ndarray:
    return np.array([adaptive_alpha_fn(n) for n in range(n_max + 1)], dtype=float)


def _kl_from_counts(counts: np.ndarray, marginal_norm: np.ndarray, alpha_tab: np.ndarray,
                    min_trans: int, min_row: int) -> np.ndarray:
    """Vectorised KL stat. counts: (P, 2, B, B). Returns (P,) with NaN where unsupported."""
    P, _, B, _ = counts.shape
    n_trans = counts.sum(axis=(2, 3))                       # (P, 2)
    row_sums = counts.sum(axis=3)                           # (P, 2, B)
    ok = (n_trans.min(axis=1) >= min_trans) & (row_sums.min(axis=(1, 2)) >= min_row)
    rs = np.where(row_sums == 0, 1.0, row_sums)[..., None]
    t_c = counts / rs
    alpha = alpha_tab[np.minimum(n_trans, len(alpha_tab) - 1).astype(int)][..., None, None]  # (P,2,1,1)
    uniform = 1.0 / B
    t_c = (1 - alpha) * t_c + alpha * uniform
    t_c = t_c / t_c.sum(axis=3, keepdims=True)
    eps = 1e-12
    p = np.clip(t_c, eps, None)
    q = np.clip(marginal_norm, eps, None)[None, None]
    kl_rows = np.sum(p * np.log(p / q), axis=3)             # (P,2,B)
    kl = kl_rows.mean(axis=2).sum(axis=1) / 2.0             # mean over rows, avg over levels
    return np.where(ok, kl, np.nan)


def _counts_for_conditioner(t_bins: np.ndarray, c_vals: np.ndarray, B: int) -> np.ndarray:
    """Counts (P, 2, B, B) for conditioner series c_vals of shape (P, n) (calendar aligned).

    Transition t -> t+1 counts when target bins at t and t+1 and conditioner at t are valid.
    Conditioning level = value > median of the conditioner over the valid transition rows.
    """
    P, n = c_vals.shape
    frm, to = t_bins[:-1], t_bins[1:]
    valid_t = (frm >= 0) & (to >= 0)
    c0 = c_vals[:, :-1]
    valid = valid_t[None, :] & ~np.isnan(c0)                # (P, n-1)
    masked = np.where(valid, c0, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(masked, axis=1)                  # (P,)
    level = (c0 > med[:, None]).astype(int)
    idx = ((np.arange(P)[:, None] * 2 + level) * B + frm[None, :]) * B + to[None, :]
    idx = np.where(valid, idx, -1)
    flat = idx[idx >= 0]
    counts = np.bincount(flat, minlength=P * 2 * B * B).reshape(P, 2, B, B).astype(float)
    return counts


def compute_markov_layer(
    *,
    data: pd.DataFrame,
    metrics: Sequence[str],
    normality: Dict[str, Any],
    key_targets: Sequence[str],
    rename_map: Dict[str, str],
    n_bins: int,
    bin_labels: Sequence[str],
    acwr_edges: Sequence[float],
    acwr_labels: Sequence[str],
    min_transitions_kl: int,
    adaptive_alpha_fn,
    logger,
    n_perm: int = N_PERM_DEFAULT,
    min_row_support: int = MIN_ROW_SUPPORT,
    perm_seed: int = 20260101,
    skip_conditioners: Optional[Dict[str, set]] = None,
) -> List[Dict[str, Any]]:
    """Compute Markov transition matrices with permutation-tested conditional KL.

    ``skip_conditioners`` maps target -> set of conditioner names to exclude
    (e.g. same measurement family).
    """
    if "date" not in data.columns:
        raise ValueError("Markov layer requires a 'date' column in input data.")

    logger.info("   Layer 2e: Markov transitions + KL (permutation null, %d perms)...", n_perm)
    skip_conditioners = skip_conditioners or {}

    cal = data.copy()
    cal.index = pd.DatetimeIndex(pd.to_datetime(cal["date"]))
    cal = cal.drop(columns=["date"])
    cal = cal[~cal.index.duplicated(keep="last")].sort_index().asfreq("D")
    n_cal = len(cal)

    markov_targets = [
        m
        for m in metrics
        if normality.get(m, ("normal",))[0] == "non_normal" and m in cal.columns and cal[m].notna().sum() >= 8
    ]
    for m in key_targets:
        actual = rename_map.get(m, m)
        if actual in metrics and actual not in markov_targets and actual in cal.columns and cal[actual].notna().sum() >= 8:
            markov_targets.append(actual)

    rng = np.random.default_rng(perm_seed)
    alpha_tab = _alpha_table(adaptive_alpha_fn, max(n_cal, 10))
    results: List[Dict[str, Any]] = []

    for target in markov_targets:
        vals_all = cal[target].values.astype(float)
        valid_vals = vals_all[~np.isnan(vals_all)]
        if len(valid_vals) < 6:
            continue

        if target in ("acwr", "train_acwr"):
            edges = np.array(acwr_edges, dtype=np.float64)
            actual_labels = list(acwr_labels)
        else:
            edges = np.percentile(valid_vals, np.linspace(0, 100, n_bins + 1))
            edges[0] -= 1
            edges[-1] += 1
            actual_labels = list(bin_labels)
        n_edges_raw = len(edges)
        edges = np.unique(edges)
        actual_bins = len(edges) - 1
        if actual_bins < 2:
            continue

        t_bins = np.full(n_cal, -1, dtype=int)
        ok = ~np.isnan(vals_all)
        t_bins[ok] = np.clip(np.digitize(vals_all[ok], edges[1:-1]), 0, actual_bins - 1)

        # Marginal transitions: consecutive calendar days only.
        frm, to = t_bins[:-1], t_bins[1:]
        both = (frm >= 0) & (to >= 0)
        t_marginal = np.zeros((actual_bins, actual_bins), dtype=np.float64)
        np.add.at(t_marginal, (frm[both], to[both]), 1.0)

        n_trans = int(t_marginal.sum())
        alpha = adaptive_alpha_fn(n_trans)
        rs = t_marginal.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1
        t_marginal_norm = t_marginal / rs
        uniform = np.ones_like(t_marginal_norm) / actual_bins
        t_marginal_norm = (1 - alpha) * t_marginal_norm + alpha * uniform
        t_marginal_norm = t_marginal_norm / t_marginal_norm.sum(axis=1, keepdims=True)

        try:
            eigvals, eigvecs = np.linalg.eig(t_marginal_norm.T)
            idx = np.argmin(np.abs(eigvals - 1.0))
            stationary = np.real(eigvecs[:, idx])
            stationary = stationary / stationary.sum()
        except Exception:
            stationary = np.ones(actual_bins) / actual_bins

        conf_tier, se_max = confidence_from_se(t_marginal)
        occupancy = np.bincount(t_bins[ok], minlength=actual_bins) / max(1, ok.sum())
        collapsed = bool(actual_bins < 2 or n_edges_raw - 1 != actual_bins
                         or occupancy.min() < MIN_BIN_FRACTION)

        best_kl = 0.0
        best_cond = None
        best_cond_t = None
        perm_p = None
        n_conds_tested = 0
        null_max: Optional[np.ndarray] = None
        kl_by_cond: Dict[str, float] = {}

        if not collapsed and n_cal > 2 * MIN_SHIFT + 10:
            blocked = skip_conditioners.get(target, set())
            cond_cands = [m for m in metrics if m != target and m in cal.columns
                          and cal[m].notna().sum() >= 8 and m not in blocked]
            n_perm_eff = max(int(n_perm), 0)
            shifts = rng.integers(MIN_SHIFT, n_cal - MIN_SHIFT + 1, size=n_perm_eff) if n_perm_eff else np.array([], dtype=int)
            base_idx = np.arange(n_cal)
            null_max = np.full(n_perm_eff, -np.inf) if n_perm_eff else None
            any_null = np.zeros(n_perm_eff, dtype=bool)

            for cond in cond_cands:
                c_obs = cal[cond].values.astype(float)[None, :]
                counts_obs = _counts_for_conditioner(t_bins, c_obs, actual_bins)
                kl_obs = _kl_from_counts(counts_obs, t_marginal_norm, alpha_tab,
                                         min_transitions_kl, min_row_support)[0]
                if np.isnan(kl_obs):
                    continue
                n_conds_tested += 1
                kl_by_cond[cond] = float(kl_obs)
                if n_perm_eff:
                    c_perm = c_obs[0][(base_idx[None, :] - shifts[:, None]) % n_cal]  # circular shift
                    counts_p = _counts_for_conditioner(t_bins, c_perm, actual_bins)
                    kl_p = _kl_from_counts(counts_p, t_marginal_norm, alpha_tab,
                                           min_transitions_kl, min_row_support)
                    upd = ~np.isnan(kl_p)
                    null_max[upd] = np.maximum(null_max[upd], kl_p[upd])
                    any_null |= upd
                if kl_obs > best_kl:
                    best_kl = float(kl_obs)
                    best_cond = cond
                    # per-level conditional matrices for the winning conditioner (smoothed)
                    best_cond_t = _level_matrices(counts_obs[0], alpha_tab, actual_bins)

            if best_cond is not None and null_max is not None and any_null.any():
                nm = null_max[any_null]
                perm_p = float((1 + np.sum(nm >= best_kl)) / (1 + len(nm)))

        kl_significant = bool(best_cond is not None and perm_p is not None and perm_p < PERM_ALPHA)

        results.append(
            {
                "target": target,
                "bins": actual_bins,
                "labels": actual_labels[:actual_bins],
                "edges": edges,
                "marginal": t_marginal_norm,
                "stationary": stationary,
                "n_transitions": n_trans,
                "smooth_alpha": alpha,
                "confidence": conf_tier,
                "max_transition_se": se_max,
                "row_counts": t_marginal.sum(axis=1),
                "bin_occupancy": occupancy,
                "collapsed_bins": collapsed,
                "best_cond": best_cond,
                "best_cond_T": best_cond_t,
                "best_kl": best_kl,
                "perm_p": perm_p,
                "n_perm": int(n_perm) if perm_p is not None else 0,
                "n_conditioners_tested": n_conds_tested,
                "kl_significant": kl_significant,
                "null_max_median": float(np.median(null_max[np.isfinite(null_max)])) if null_max is not None and np.isfinite(null_max).any() else None,
                "null_max_p95": float(np.percentile(null_max[np.isfinite(null_max)], 95)) if null_max is not None and np.isfinite(null_max).any() else None,
            }
        )

    # BH across targets that have a permutation p-value (information for readers)
    tested = [r for r in results if r["perm_p"] is not None]
    if tested:
        try:
            from .stats_utils import benjamini_hochberg
        except ImportError:
            from analytics.stats_utils import benjamini_hochberg
        qs = benjamini_hochberg([r["perm_p"] for r in tested])
        for r, q in zip(tested, qs):
            r["perm_q"] = float(q)
    for r in results:
        r.setdefault("perm_q", None)

    results.sort(key=lambda x: x["best_kl"], reverse=True)
    logger.info("   OK %d Markov models (%d KL findings with perm p<%.2f)",
                len(results), sum(1 for r in results if r["kl_significant"]), PERM_ALPHA)
    return results


def _level_matrices(counts_lvl: np.ndarray, alpha_tab: np.ndarray, B: int) -> Dict[int, np.ndarray]:
    """Smoothed conditional transition matrices {0: low-level, 1: high-level}."""
    out: Dict[int, np.ndarray] = {}
    uniform = np.ones((B, B)) / B
    for lvl in (0, 1):
        c = counts_lvl[lvl]
        n = int(c.sum())
        rs = c.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1
        t = c / rs
        a = alpha_tab[min(n, len(alpha_tab) - 1)]
        t = (1 - a) * t + a * uniform
        out[lvl] = t / t.sum(axis=1, keepdims=True)
    return out
