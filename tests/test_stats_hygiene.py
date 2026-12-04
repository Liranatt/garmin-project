"""Tests for data hygiene, family exclusion, n_eff p-values, BH-FDR and calendar lags.

All data is synthetic.
"""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from analytics.data_hygiene import apply_data_hygiene, classify_non_wear
from analytics.stats_utils import (
    adjusted_pearson, adjusted_pearson_arrays, benjamini_hochberg, effective_n,
    lag1_autocorr, same_family, to_calendar,
)
from correlation_engine import CorrelationEngine


def _daily(n=10, start="2026-03-01"):
    d = pd.date_range(start, periods=n, freq="D")
    return pd.DataFrame({
        "date": d,
        "resting_hr": 50.0, "total_steps": 8000.0, "stress_level": 30.0,
        "bb_charged": 60.0, "bb_drained": 55.0, "sleep_score": 75.0,
        "sleep_seconds": 25000.0, "hrv_last_night": 55.0, "weight_kg": 80.0,
        "step_goal": 7000.0,
    })


class TestDataHygiene:
    def test_zero_bb_without_sleep_and_low_steps_is_full_non_wear(self):
        df = _daily()
        df.loc[3, ["bb_charged", "sleep_score", "sleep_seconds", "hrv_last_night", "total_steps"]] = \
            [0, np.nan, np.nan, np.nan, 400]
        out, rep = apply_data_hygiene(df, today=date(2026, 12, 31))
        assert out.loc[3, ["resting_hr", "total_steps", "stress_level", "bb_charged", "bb_drained"]].isna().all()
        assert rep["n_masked_full"] == 1 and rep["n_masked_total"] == 1
        # untouched days remain
        assert out.loc[4, "total_steps"] == 8000.0

    def test_day_worn_without_sleep_masks_overnight_only(self):
        # real pattern: watch off at night (no sleep, fake bb_charged 0..6) but
        # worn all day with thousands of steps and a workout -> keep daytime data
        df = _daily()
        for i, bb in ((3, 0.0), (5, 4.0)):
            df.loc[i, ["bb_charged", "sleep_score", "sleep_seconds", "hrv_last_night", "total_steps"]] = \
                [bb, np.nan, np.nan, np.nan, 9300]
        out, rep = apply_data_hygiene(df, today=date(2026, 12, 31))
        for i in (3, 5):
            assert out.loc[i, ["total_steps", "stress_level", "bb_drained"]].notna().all()
            assert out.loc[i, ["bb_charged", "resting_hr"]].isna().all()  # fake 0-6 / daytime-minimum RHR
        assert rep["n_masked_night_only"] == 2 and rep["n_masked_full"] == 0 and rep["n_masked_total"] == 2
        full, _ = classify_non_wear(df)
        assert not full.any()

    def test_low_steps_without_sleep_is_full_non_wear(self):
        df = _daily()
        df.loc[5, ["total_steps", "sleep_score", "sleep_seconds"]] = [300, np.nan, np.nan]
        out, rep = apply_data_hygiene(df, today=date(2026, 12, 31))
        assert np.isnan(out.loc[5, "resting_hr"]) and np.isnan(out.loc[5, "total_steps"])
        assert rep["n_masked_full"] == 1

    def test_low_steps_with_sleep_masks_daytime_only(self):
        df = _daily()
        df.loc[6, "total_steps"] = 200
        out, rep = apply_data_hygiene(df, today=date(2026, 12, 31))
        assert np.isnan(out.loc[6, "total_steps"]) and np.isnan(out.loc[6, "stress_level"])
        assert out.loc[6, "sleep_score"] == 75.0 and out.loc[6, "hrv_last_night"] == 55.0
        assert rep["n_masked_daytime_only"] == 1 and rep["n_masked_full"] == 0

    def test_non_wearable_columns_never_masked(self):
        df = _daily()
        df.loc[2, ["bb_charged", "sleep_score", "sleep_seconds", "total_steps"]] = [0, np.nan, np.nan, 100]
        out, _ = apply_data_hygiene(df, today=date(2026, 12, 31))
        assert out.loc[2, "weight_kg"] == 80.0 and out.loc[2, "step_goal"] == 7000.0

    def test_today_row_dropped_and_input_not_mutated(self):
        df = _daily(n=5, start="2026-12-01")  # Dec 1..5
        before = df.copy()
        out, rep = apply_data_hygiene(df, today=date(2026, 12, 5))
        assert rep["n_dropped_today"] == 1
        assert out["date"].max() == pd.Timestamp("2026-12-04")
        pd.testing.assert_frame_equal(df, before)

    def test_gap_rows_are_not_counted_as_masked(self):
        df = _daily()
        df.loc[4, df.columns != "date"] = np.nan  # already-empty gap row
        out, rep = apply_data_hygiene(df, today=date(2026, 12, 31))
        assert rep["n_masked_total"] == 0
        full, _ = classify_non_wear(df)
        assert bool(full[4])  # still recognised as non-wear

    def test_healthy_days_untouched(self):
        df = _daily()
        out, rep = apply_data_hygiene(df, today=date(2026, 12, 31))
        assert rep["n_masked_total"] == 0
        pd.testing.assert_frame_equal(out, df)


class TestFamilies:
    @pytest.mark.parametrize("a,b", [
        ("rem_sleep_sec", "rem_sleep_pct"), ("deep_sleep_sec", "deep_sleep_pct"),
        ("total_steps", "total_distance_m"), ("resting_hr", "min_hr"),
        ("hrv_last_night", "hrv_weekly_mean"), ("hrv_weekly_avg", "hrv_weekly_mean"),
        ("ln_hrv", "hrv_last_night"), ("sleep_seconds", "light_sleep_sec"),
        ("bb_charged", "body_battery_change"), ("train_load", "train_ctl"),
        ("train_tsb", "train_atl"),
    ])
    def test_definitional_pairs_excluded(self, a, b):
        assert same_family(a, b) and same_family(b, a)

    @pytest.mark.parametrize("a,b", [
        ("stress_level", "resting_hr"), ("train_load", "hrv_last_night"),
        ("sleep_score", "stress_level"), ("total_steps", "sleep_score"),
    ])
    def test_independent_measurements_not_excluded(self, a, b):
        assert not same_family(a, b)

    @pytest.mark.parametrize("a,b", [
        # top flagged 365-day pairs before the review: Garmin computes one from the other
        ("rem_sleep_sec", "sleep_score"), ("sleep_seconds", "sleep_score"),
        ("sleep_score", "bb_peak"), ("avg_sleep_stress", "bb_peak"), ("rest_stress_sec", "bb_charged"),
        ("max_hr", "vigorous_intensity_min"), ("max_hr", "train_load"),
        ("hydration_goal_ml", "moderate_intensity_min"), ("avg_sleep_stress", "ln_hrv"),
        ("bb_drained", "stress_level"),
    ])
    def test_garmin_algorithmic_couplings_excluded(self, a, b):
        assert same_family(a, b)

    @pytest.mark.parametrize("a,b", [
        ("resting_hr", "hrv_last_night"), ("resting_hr", "bb_charged"),
        ("stress_level", "sleep_score"), ("train_load", "sleep_score"),
    ])
    def test_physiological_links_still_tested(self, a, b):
        assert not same_family(a, b)

    def test_sparse_zero_inflated_series_not_tested(self):
        rng = np.random.default_rng(4)
        n = 200
        x = np.zeros(n)
        x[[50, 120]] = [60.0, 4.0]          # a sport done twice
        y = rng.normal(size=n)
        y[50] += 8                          # one coincident outlier day
        assert adjusted_pearson_arrays(x, y, 0.0, 0.0, min_n=30) is None
        x2 = np.where(rng.uniform(size=n) < 0.3, rng.uniform(10, 60, n), 0.0)  # regular sport
        assert adjusted_pearson_arrays(x2, y, 0.0, 0.0, min_n=30) is not None

    def test_layer1_never_flags_definitional_pair(self):
        rng = np.random.default_rng(0)
        n = 120
        sec = rng.normal(5000, 800, n)
        df = pd.DataFrame({
            "date": pd.date_range("2026-01-01", periods=n),
            "rem_sleep_sec": sec, "rem_sleep_pct": sec / 25000 * 100,  # perfectly collinear
            "other": rng.normal(size=n),
        })
        eng = CorrelationEngine.__new__(CorrelationEngine)
        sig, lag1 = eng._layer1_pearson(to_calendar(df), ["rem_sleep_sec", "rem_sleep_pct", "other"])
        pairs = {frozenset(p[:2]) for p in sig + lag1}
        assert frozenset({"rem_sleep_sec", "rem_sleep_pct"}) not in pairs


class TestEffectiveSampleSize:
    def test_neff_shrinks_with_positive_autocorrelation(self):
        assert effective_n(100, 0.0, 0.0) == 100
        assert effective_n(100, 0.8, 0.8) == pytest.approx(100 * (1 - 0.64) / (1 + 0.64))
        assert effective_n(100, 0.9, -0.5) == 100  # never inflated

    def test_adjusted_p_larger_than_naive_for_trending_series(self):
        rng = np.random.default_rng(3)
        n = 120
        idx = pd.date_range("2026-01-01", periods=n)
        x = pd.Series(np.cumsum(rng.normal(size=n)), index=idx)  # random walks: spurious r
        y = pd.Series(np.cumsum(rng.normal(size=n)), index=idx)
        res = adjusted_pearson(x, y)
        assert res["n_eff"] < res["n"] / 3
        assert res["p"] > res["p_naive"]

    def test_lag1_autocorr_is_calendar_based(self):
        idx = pd.date_range("2026-01-01", periods=40)
        s = pd.Series(np.arange(40, dtype=float) % 2, index=idx)  # alternating: r1 = -1
        s_gap = s.drop(idx[10:20])  # a gap; positional shift would pair day 9 with day 20
        assert lag1_autocorr(s_gap.asfreq("D")) < -0.9


class TestBenjaminiHochberg:
    def test_matches_statsmodels(self):
        from statsmodels.stats.multitest import multipletests
        rng = np.random.default_rng(1)
        p = np.concatenate([rng.uniform(0, 0.01, 10), rng.uniform(0, 1, 90)])
        np.testing.assert_allclose(benjamini_hochberg(p), multipletests(p, method="fdr_bh")[1])

    def test_null_pvalues_rarely_survive(self):
        rng = np.random.default_rng(2)
        p = rng.uniform(size=2000)
        assert (benjamini_hochberg(p) < 0.10).sum() <= 5

    def test_empty(self):
        assert len(benjamini_hochberg([])) == 0

    def test_nan_pvalue_does_not_poison_other_q_values(self):
        q = benjamini_hochberg([0.001, np.nan, 0.02, 0.5])
        assert np.isnan(q[1])
        np.testing.assert_allclose(q[[0, 2, 3]], benjamini_hochberg([0.001, 0.02, 0.5]))

    def test_layer1_pure_noise_flags_nothing_under_fdr(self):
        rng = np.random.default_rng(5)
        n = 60
        cols = [f"m{i}" for i in range(25)]
        df = pd.DataFrame(rng.normal(size=(n, 25)), columns=cols)
        df.insert(0, "date", pd.date_range("2026-01-01", periods=n))
        eng = CorrelationEngine.__new__(CorrelationEngine)
        sig, lag1 = eng._layer1_pearson(to_calendar(df), cols)
        assert len(sig) + len(lag1) == 0
        diag = eng._pair_diag
        assert diag["n_tests_same"] == 25 * 24 // 2
        # naive p<0.05 & |r|>0.3 would have flagged some pure-noise pairs
        assert diag["n_naive_flagged_same"] + diag["n_naive_flagged_lag1"] > 0


class TestCalendarLags:
    @staticmethod
    def _gapped_ar1():
        rng = np.random.default_rng(7)
        n = 60
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = 0.6 * x[t - 1] + rng.normal()
        df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=n), "sig": x})
        return df.drop(index=list(range(20, 30))).reset_index(drop=True)  # 10-day gap

    def test_ar1_does_not_pair_days_across_gap(self):
        df = self._gapped_ar1()
        eng = CorrelationEngine.__new__(CorrelationEngine)
        res = eng._layer2b_ar1(df, ["sig"])
        # valid adjacent pairs: run1 = days 0-19 (19 pairs), run2 = days 30-59 (29 pairs)
        assert res[0][4] == 19 + 29

    def test_conditioned_ar1_uses_calendar_pairs_and_min_n(self):
        rng = np.random.default_rng(11)
        n = 160
        z = rng.normal(size=n)
        y = np.zeros(n)
        for t in range(1, n):
            y[t] = 0.3 * y[t - 1] + 0.8 * z[t - 1] + rng.normal(scale=0.5)
        df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=n),
                           "hrv_last_night": y, "driver": z})
        df = df.drop(index=list(range(40, 50))).reset_index(drop=True)
        data = to_calendar(df)
        eng = CorrelationEngine.__new__(CorrelationEngine)
        res = eng._layer2d_conditioned_ar1(data, ["hrv_last_night", "driver"], {})
        assert res, "driver should improve prediction"
        target, conds, phi, beta_c, r2, improv, n_used, r2_adj, r2_adj_base = res[0]
        assert conds == ["driver"] and improv > 0.2 and r2_adj > r2_adj_base
        # 160 days - 10 gap days = 150 valid; adjacent pairs = 150 - 2 runs
        assert n_used == 150 - 2

    def test_small_sample_models_never_listed(self):
        rng = np.random.default_rng(12)
        n = 60
        y = rng.normal(size=n)
        z = np.concatenate([y[:-1] * 3 + rng.normal(scale=0.01, size=n - 1), [0.0]])  # perfect on paper
        df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=n), "hrv_last_night": y, "z": z})
        df.loc[9:, "z"] = np.nan  # only 9 usable conditioner days (like the weight series)
        eng = CorrelationEngine.__new__(CorrelationEngine)
        res = eng._layer2d_conditioned_ar1(to_calendar(df), ["hrv_last_night", "z"], {})
        assert res == []

    def test_conditioned_results_ranked_by_adjusted_r2(self):
        rng = np.random.default_rng(13)
        n = 200
        z1, z2 = rng.normal(size=n), rng.normal(size=n)
        y = np.zeros(n)
        for t in range(1, n):
            y[t] = 0.2 * y[t - 1] + 0.9 * z1[t - 1] + 0.4 * z2[t - 1] + rng.normal(scale=0.5)
        df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=n),
                           "sleep_score": y, "z1": z1, "z2": z2})
        eng = CorrelationEngine.__new__(CorrelationEngine)
        res = eng._layer2d_conditioned_ar1(to_calendar(df), ["sleep_score", "z1", "z2"], {})
        adj = [r[7] for r in res]
        assert adj == sorted(adj, reverse=True)
        assert len({r[6] for r in res if r[1] == ["z1"]}) == 1


class TestLayer0Integration:
    """_layer0_load_and_clean with the DB mocked out."""

    @staticmethod
    def _build(monkeypatch):
        import correlation_engine as ce
        from unittest.mock import MagicMock
        n = 60
        dates = pd.date_range("2026-01-01", periods=n)
        rng = np.random.default_rng(21)
        daily = pd.DataFrame({
            "date": dates.date,
            "resting_hr": 50 + rng.normal(size=n), "total_steps": 8000 + rng.normal(size=n) * 500,
            "hrv_last_night": 55 + rng.normal(size=n) * 4, "sleep_score": 75 + rng.normal(size=n),
            "sleep_seconds": 25000.0, "bb_charged": 60.0, "stress_level": 30 + rng.normal(size=n),
            "tr_hrv_weekly_avg": [None] * n,  # all-NULL column (object dtype), as in the real DB
        })
        # watch-off day stored as real zeros/tiny values (full non-wear)
        daily.loc[10, ["bb_charged", "sleep_score", "sleep_seconds", "hrv_last_night", "total_steps"]] = \
            [0, None, None, None, 300]
        # day worn only in the daytime (no night recorded) -> overnight metrics masked only
        daily.loc[12, ["bb_charged", "sleep_score", "sleep_seconds", "hrv_last_night"]] = [0, None, None, None]
        # a "today" row that must be dropped
        today_row = daily.iloc[[-1]].copy()
        today_row["date"] = date.today()
        daily = pd.concat([daily, today_row], ignore_index=True)
        acts = pd.DataFrame({
            "date": [dates[5].date(), dates[20].date()], "sport_type": ["strength_training", "running"],
            "duration_sec": [3600.0, 1800.0], "training_load": [120.0, 80.0],
        })

        def fake_read(query, conn, params=None):
            if "FROM daily_metrics" in query:
                return daily.copy()
            if "FROM activities" in query:
                return acts.copy()
            raise RuntimeError("no wellness_log")

        monkeypatch.setattr(pd, "read_sql_query", fake_read)
        monkeypatch.setattr(ce.psycopg2, "connect", lambda *a, **k: MagicMock())
        eng = ce.CorrelationEngine.__new__(ce.CorrelationEngine)
        eng.conn_str = "x"
        return eng, daily, dates

    def test_ln_hrv_uses_hrv_last_night(self, monkeypatch):
        eng, daily, dates = self._build(monkeypatch)
        df, metrics = eng._layer0_load_and_clean()
        assert "ln_hrv" in metrics
        ok = df["hrv_last_night"].notna()
        np.testing.assert_allclose(df.loc[ok, "ln_hrv"], np.log(df.loc[ok, "hrv_last_night"]))
        assert df["ln_hrv"].notna().sum() == ok.sum() > 40

    def test_hygiene_applied_and_attached(self, monkeypatch):
        eng, daily, dates = self._build(monkeypatch)
        df, _ = eng._layer0_load_and_clean()
        rep = df.attrs["hygiene"]
        assert rep["n_dropped_today"] == 1 and rep["n_masked_full"] >= 1
        assert rep["n_masked_night_only"] == 1
        assert pd.isna(df.loc[df["date"] == dates[10], "resting_hr"]).all()
        d12 = df.loc[df["date"] == dates[12]].iloc[0]
        assert pd.isna(d12["bb_charged"]) and pd.isna(d12["resting_hr"]) and d12["total_steps"] > 1000
        assert df["date"].max() == dates[-1]  # today dropped
        assert df["date"].is_monotonic_increasing and (df["date"].diff().dropna() == pd.Timedelta("1D")).all()

    def test_training_features_attached_from_activities(self, monkeypatch):
        eng, daily, dates = self._build(monkeypatch)
        df, metrics = eng._layer0_load_and_clean()
        for col in ["train_load", "train_ctl", "train_atl", "train_tsb", "active_min_strength"]:
            assert col in df.columns
        d5 = df.loc[df["date"] == dates[5]].iloc[0]
        assert d5["train_load"] == 120.0 and d5["active_min_strength"] == 60.0
        # a rest day with wearable data is a real zero, not NaN
        assert df.loc[df["date"] == dates[6], "train_load"].iloc[0] == 0.0
        # a watch-off day (steps/HR stored as zeros, masked by hygiene) is unknown, not a rest day
        assert np.isnan(df.loc[df["date"] == dates[10], "train_load"].iloc[0])
        # a day worn in the daytime only still counts as observed
        assert df.loc[df["date"] == dates[12], "train_load"].iloc[0] == 0.0
        assert "training_hard_minutes" not in df.columns


class TestWeeklyAveragesUseHygiene:
    def test_weekly_stats_mask_like_the_engine(self):
        from unittest.mock import MagicMock
        from datetime import timedelta
        from pipeline.weekly_pipeline import WeeklySyncPipeline
        d0 = date.today() - timedelta(days=4)
        # date, resting_hr, hrv, sleep_score, sleep_seconds, stress, readiness, bb_drained, steps
        rows = [
            (d0, 50.0, 60.0, 80.0, 27000.0, 30.0, None, 40.0, 8000.0),
            (d0 + timedelta(days=1), 70.0, None, None, None, 80.0, None, 0.0, 200.0),     # watch off
            (d0 + timedelta(days=2), 58.0, None, None, None, 40.0, None, 30.0, 9000.0),   # day-worn only
            (d0 + timedelta(days=3), 52.0, 62.0, 84.0, 28000.0, 20.0, None, 50.0, 300.0),  # night-worn only
            (date.today(), 49.0, 70.0, 90.0, 29000.0, 10.0, None, 5.0, 500.0),           # partial today
        ]
        cur = MagicMock()
        cur.fetchall.return_value = rows
        avg_rhr, avg_hrv, avg_sleep, avg_stress, avg_ready, bb, steps = \
            WeeklySyncPipeline._weekly_stats(cur, d0)
        assert avg_rhr == pytest.approx(50.0)         # only the fully worn day keeps RHR
        assert avg_hrv == pytest.approx(61.0) and avg_sleep == pytest.approx(82.0)
        assert avg_stress == pytest.approx(35.0)      # day 0 and day-worn day 2
        assert steps == pytest.approx(17000.0) and bb == pytest.approx(70.0)
        assert avg_ready is None
        assert "%s" in cur.execute.call_args[0][0]
