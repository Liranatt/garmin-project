"""Tests for the Markov permutation null, split-half replication wording and SQL whitelisting.

Synthetic data only.
"""
import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from psycopg2 import sql as pg_sql

import correlation_engine as ce
from analytics.markov_layer import compute_markov_layer, confidence_from_se, transition_se
from analytics.stats_utils import to_calendar

LOG = logging.getLogger("test_markov")


def _run_markov(df, metrics, targets, **kw):
    return compute_markov_layer(
        data=df, metrics=metrics, normality={m: ("non_normal", 0.0) for m in metrics},
        key_targets=targets, rename_map={}, n_bins=3, bin_labels=["LOW", "MED", "HIGH"],
        acwr_edges=[0, 0.8, 1.3, 1.5, 999], acwr_labels=["A", "B", "C", "D"],
        min_transitions_kl=5, adaptive_alpha_fn=ce._adaptive_alpha, logger=LOG, **kw)


def _independent(n=300, k=6, seed=0):
    rng = np.random.default_rng(seed)
    cols = {f"m{i}": rng.normal(size=n) for i in range(k)}
    return pd.DataFrame({"date": pd.date_range("2026-01-01", periods=n), **cols}), list(cols)


class TestMarkovPermutationNull:
    def test_dependence_is_detected_with_small_p(self):
        rng = np.random.default_rng(1)
        n = 400
        cond = rng.normal(size=n)
        # target rises the day after cond is high -> transition structure depends on cond
        tgt = np.zeros(n)
        for t in range(1, n):
            tgt[t] = 0.0 + 2.0 * (cond[t - 1] > 0) + rng.normal(scale=0.4)
        df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=n), "tgt": tgt, "cond": cond})
        res = _run_markov(df, ["tgt", "cond"], ["tgt"], n_perm=200)
        r = next(x for x in res if x["target"] == "tgt")
        assert r["best_cond"] == "cond"
        assert r["n_perm"] == 200 and r["perm_p"] < 0.05 and r["kl_significant"]

    def test_pure_noise_rarely_significant(self):
        sig = 0
        for seed in range(6):
            df, metrics = _independent(n=300, k=6, seed=seed)
            res = _run_markov(df, metrics, metrics[:3], n_perm=200)
            sig += sum(1 for r in res if r["kl_significant"])
        # 18 target tests at alpha=0.05 -> expect <1 on average; allow slack
        assert sig <= 4

    def test_null_uses_at_least_200_permutations(self):
        df, metrics = _independent(n=200, k=4, seed=3)
        res = _run_markov(df, metrics, metrics[:1])
        tested = [r for r in res if r["perm_p"] is not None]
        assert tested and all(r["n_perm"] >= 200 for r in tested)
        # smallest attainable p reflects the permutation count
        assert all(r["perm_p"] >= 1 / 201 - 1e-12 for r in tested)

    def test_best_kl_is_not_reported_as_finding_without_significance(self):
        df, metrics = _independent(n=250, k=5, seed=11)
        res = _run_markov(df, metrics, metrics)
        for r in res:
            if r["kl_significant"]:
                assert r["perm_p"] < 0.05
            else:
                assert r["perm_p"] is None or r["perm_p"] >= 0.05 or r["best_cond"] is None

    def test_collapsed_bins_get_no_kl(self):
        rng = np.random.default_rng(5)
        n = 250
        tgt = np.where(rng.uniform(size=n) < 0.97, 10.0, 11.0)  # almost constant: bins collapse
        df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=n), "tgt": tgt,
                           "c": rng.normal(size=n)})
        res = _run_markov(df, ["tgt", "c"], ["tgt"], n_perm=200)
        for r in res:
            if r["target"] == "tgt":
                assert r["collapsed_bins"] is True
                assert r["best_cond"] is None and not r["kl_significant"]

    def test_short_series_has_no_kl_findings(self):
        df, metrics = _independent(n=45, k=4, seed=2)
        res = _run_markov(df, metrics, metrics)
        assert not any(r["kl_significant"] for r in res)

    def test_same_family_conditioners_are_skipped(self):
        rng = np.random.default_rng(8)
        n = 300
        a = rng.normal(size=n)
        df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=n), "a": a,
                           "a_copy": a * 2, "other": rng.normal(size=n)})
        res = _run_markov(df, ["a", "a_copy", "other"], ["a"], n_perm=50,
                          skip_conditioners={"a": {"a_copy"}})
        r = next(x for x in res if x["target"] == "a")
        assert r["best_cond"] != "a_copy"

    def test_transitions_calendar_based_across_gaps(self):
        df, metrics = _independent(n=100, k=2, seed=4)
        gapped = df.drop(index=range(40, 60)).reset_index(drop=True)
        res = _run_markov(gapped, metrics, metrics[:1], n_perm=0)
        r = next(x for x in res if x["target"] == "m0")
        assert r["n_transitions"] == (40 - 1) + (40 - 1)


class TestMarkovConfidenceFromSE:
    def test_se_binomial(self):
        counts = np.array([[30.0, 10.0], [10.0, 30.0]])
        info = transition_se(counts)
        assert info["se"][0, 0] == pytest.approx(np.sqrt(0.75 * 0.25 / 40))

    def test_confidence_depends_on_se_not_total_n(self):
        # same large total n, but one state row is thin -> must not be HIGH
        thin = np.array([[400.0, 400.0], [2.0, 2.0]])
        tier, _ = confidence_from_se(thin)
        assert tier == "PRELIMINARY"
        big = np.array([[300.0, 300.0], [300.0, 300.0]])
        assert confidence_from_se(big)[0] == "HIGH"
        mid = np.array([[40.0, 40.0], [40.0, 40.0]])  # SE = 0.056 -> GOOD
        assert confidence_from_se(mid)[0] == "GOOD"
        small = np.array([[10.0, 10.0], [10.0, 10.0]])  # SE = 0.11
        assert confidence_from_se(small)[0] == "PRELIMINARY"

    def test_layer_reports_se_and_tier(self):
        df, metrics = _independent(n=300, k=3, seed=6)
        res = _run_markov(df, metrics, metrics[:1], n_perm=0)
        r = res[0]
        assert "max_transition_se" in r and r["max_transition_se"] > 0
        assert r["confidence"] in {"HIGH", "GOOD", "MODERATE", "PRELIMINARY"}


class TestSplitHalfReplication:
    @staticmethod
    def _data(n=160, seed=0):
        rng = np.random.default_rng(seed)
        idx = pd.date_range("2026-01-01", periods=n)
        a = rng.normal(size=n)
        b = 0.8 * a + rng.normal(scale=0.5, size=n)          # holds in both halves
        c = rng.normal(size=n)
        d = np.where(np.arange(n) < n // 2, 0.9 * c, 0.0) + rng.normal(scale=0.5, size=n)  # first half only
        return pd.DataFrame({"a": a, "b": b, "c": c, "d": d}, index=idx)

    def test_replicates_only_when_both_halves_agree(self):
        data = self._data()
        eng = ce.CorrelationEngine.__new__(ce.CorrelationEngine)
        sig = [("a", "b", 0.8, 1e-9, 160, 1e-9, 160.0), ("c", "d", 0.45, 1e-6, 160, 1e-6, 160.0)]
        rep = eng._split_half_replication(data, sig, [])
        by_pair = {(r["m1"], r["m2"]): r for r in rep["rows"]}
        assert by_pair[("a", "b")]["replicated"] is True
        assert by_pair[("c", "d")]["replicated"] is False
        assert rep["n_checked"] == 2 and rep["n_replicated"] == 1

    def test_halves_do_not_overlap(self):
        data = self._data()
        eng = ce.CorrelationEngine.__new__(ce.CorrelationEngine)
        rep = eng._split_half_replication(data, [("a", "b", 0.8, 0.0, 1, 0.0, 1.0)], [])
        h1_end = pd.Timestamp(rep["first_half"].split("..")[1])
        h2_start = pd.Timestamp(rep["second_half"].split("..")[0])
        assert h2_start - h1_end == pd.Timedelta("1D")

    def test_opposite_sign_in_a_half_is_not_replicated(self):
        rng = np.random.default_rng(2)
        n = 200
        idx = pd.date_range("2026-01-01", periods=n)
        a = rng.normal(size=n)
        b = np.where(np.arange(n) < n // 2, 1, -1) * a + rng.normal(scale=0.3, size=n)
        data = pd.DataFrame({"a": a, "b": b}, index=idx)
        eng = ce.CorrelationEngine.__new__(ce.CorrelationEngine)
        rep = eng._split_half_replication(data, [("a", "b", 0.3, 0.0, 1, 0.0, 1.0)], [])
        assert rep["rows"][0]["replicated"] is False

    def test_short_window_returns_none(self):
        eng = ce.CorrelationEngine.__new__(ce.CorrelationEngine)
        assert eng._split_half_replication(self._data(n=40), [("a", "b", 0.8, 0, 1, 0, 1.0)], []) is None

    def test_benchmark_comparison_no_longer_calls_nested_windows_robust(self):
        eng = ce.CorrelationEngine.__new__(ce.CorrelationEngine)
        from datetime import date
        computed = [("1_month", "Last 30 Days", date(2026, 11, 5), date(2026, 12, 4)),
                    ("1_year", "Last 365 Days", date(2026, 2, 5), date(2026, 12, 4))]
        text = eng._build_benchmark_comparison({"1_month": "a", "1_year": "b"}, computed)
        assert "ROBUST: Finding appears at ALL" not in text
        assert "NESTED" in text and "NOT replication" in text and "SPLIT-HALF" in text
