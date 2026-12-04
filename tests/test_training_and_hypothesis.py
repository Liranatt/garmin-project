"""Tests for full-history training features and the stated-hypothesis models (synthetic data)."""
import numpy as np
import pandas as pd
import pytest

from analytics.training_load import (
    GROUPS, TAU_ATL, TAU_CTL, daily_training_features, sport_group,
)
from analytics.hypothesis_models import (
    MIN_N, OUTCOMES, fit_hypothesis_models, format_hypothesis_section,
)


def _acts(rows):
    return pd.DataFrame(rows, columns=["date", "sport_type", "duration_sec", "training_load"])


class TestTrainingFeatures:
    def test_daily_sum_and_minutes_by_group(self):
        idx = pd.date_range("2026-01-01", periods=10)
        acts = _acts([
            ("2026-01-03", "strength_training", 3000, 50.0),
            ("2026-01-03", "walking", 1200, 5.0),
            ("2026-01-05", "running", 1800, 80.0),
        ])
        f = daily_training_features(acts, idx)
        assert f.loc["2026-01-03", "train_load"] == 55.0
        assert f.loc["2026-01-03", "active_min_strength"] == 50.0
        assert f.loc["2026-01-03", "active_min_walk"] == 20.0
        assert f.loc["2026-01-05", "active_min_run"] == 30.0
        assert f.loc["2026-01-04", "train_load"] == 0.0  # observed rest day

    def test_banister_recursion_and_form(self):
        idx = pd.date_range("2026-01-01", periods=60)
        acts = _acts([("2026-01-01", "running", 1800, 100.0)])
        f = daily_training_features(acts, idx)
        kc, ka = 1 - np.exp(-1 / TAU_CTL), 1 - np.exp(-1 / TAU_ATL)
        assert f["train_ctl"].iloc[0] == pytest.approx(100 * kc)
        assert f["train_atl"].iloc[0] == pytest.approx(100 * ka)
        assert f["train_ctl"].iloc[1] == pytest.approx(100 * kc * (1 - kc))
        assert f["train_atl"].iloc[10] == pytest.approx(100 * ka * (1 - ka) ** 10)
        np.testing.assert_allclose(f["train_tsb"], f["train_ctl"] - f["train_atl"])
        # fatigue decays faster than fitness -> form turns positive after a single load
        assert f["train_tsb"].iloc[30] > 0

    def test_acwr_nan_until_28_days_and_constant_load_gives_one(self):
        idx = pd.date_range("2026-01-01", periods=80)
        acts = _acts([(d.strftime("%Y-%m-%d"), "running", 1800, 50.0) for d in idx])
        f = daily_training_features(acts, idx)
        assert f["train_acwr"].iloc[:28].isna().all()
        assert f["train_acwr"].iloc[40:].between(0.99, 1.01).all()

    def test_acwr_burn_in_counts_from_first_activity_not_index_start(self):
        idx = pd.date_range("2026-01-01", periods=150)  # index starts 60 days before any activity
        acts = _acts([(d.strftime("%Y-%m-%d"), "running", 1800, 50.0) for d in idx[60:]])
        f = daily_training_features(acts, idx)
        assert f["train_acwr"].iloc[:60 + 28].isna().all()
        assert f["train_acwr"].iloc[60 + 28:].notna().all()

    def test_history_before_index_start_is_used(self):
        full = pd.date_range("2026-01-01", periods=100)
        acts = _acts([("2026-01-02", "running", 1800, 200.0), ("2026-02-10", "running", 1800, 100.0)])
        f_full = daily_training_features(acts, full)
        f_late = daily_training_features(acts, full[60:])  # window starts 60 days in
        np.testing.assert_allclose(f_late["train_ctl"], f_full["train_ctl"].iloc[60:])
        np.testing.assert_allclose(f_late["train_atl"], f_full["train_atl"].iloc[60:])

    def test_unknown_days_are_nan_not_zero(self):
        idx = pd.date_range("2026-01-01", periods=6)
        acts = _acts([("2026-01-01", "running", 600, 10.0), ("2026-01-02", "running", 600, 10.0)])
        observed = pd.Series([True, True, True, False, False, True], index=idx)
        f = daily_training_features(acts, idx, observed)
        assert f["train_load"].iloc[2] == 0.0
        assert np.isnan(f["train_load"].iloc[3]) and np.isnan(f["train_load"].iloc[4])
        assert f["train_ctl"].notna().all()  # EWMAs continue through unobserved days

    def test_empty_activities(self):
        idx = pd.date_range("2026-01-01", periods=3)
        f = daily_training_features(_acts([]), idx)
        assert f["train_load"].isna().all()

    def test_sport_groups(self):
        assert sport_group("strength_training") == "strength"
        assert sport_group("road_biking") == "bike"
        assert sport_group("something_new") == "other" and sport_group(None) == "other"
        assert set(GROUPS) >= {"strength", "run", "bike", "walk", "swim", "sport", "other"}


def _synthetic(n=260, load_effect=-1.6, seed=0, gap=None):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n)
    load = np.where(rng.uniform(size=n) < 0.4, rng.uniform(20, 200, size=n), 0.0)
    stress = 30 + rng.normal(scale=5, size=n)
    hrv = np.zeros(n)
    hrv[0] = 55
    for t in range(1, n):
        hrv[t] = 55 + 0.4 * (hrv[t - 1] - 55) + load_effect * load[t - 1] / 100 + rng.normal(scale=3)
    rhr = 50 + 0.5 * np.r_[0, load[:-1]] / 100 + rng.normal(scale=1.5, size=n)
    df = pd.DataFrame({"hrv_last_night": hrv, "resting_hr": rhr, "sleep_score": 75 + rng.normal(scale=8, size=n),
                       "sleep_seconds": 25000 + rng.normal(scale=2000, size=n),
                       "stress_level": stress, "train_load": load}, index=idx)
    if gap:
        df.iloc[gap[0]:gap[1]] = np.nan
    return df


class TestHypothesisModels:
    def test_recovers_known_load_effect_with_ci(self):
        df = _synthetic()
        res = fit_hypothesis_models(df)
        row = next(r for r in res["rows"] if r["outcome"] == "hrv_last_night" and r["term"] == "load")
        assert row["ci_low"] < -1.6 < row["ci_high"] or abs(row["coef"] + 1.6) < 0.8
        assert row["coef"] < 0 and row["ci_high"] < 0, "effect must be detected"
        assert row["q"] < 0.01 and row["n"] > 200
        assert row["replicated"] is True

    def test_covers_all_outcomes_and_predictors(self):
        res = fit_hypothesis_models(_synthetic())
        got = {(r["outcome"], r["term"]) for r in res["rows"]}
        for o in OUTCOMES:
            assert (o, "load") in got
            assert ((o, "stress") in got) == (o != "stress_level")
        assert res["n_tests"] == len(res["rows"]) == 9

    def test_fdr_q_not_smaller_than_p(self):
        res = fit_hypothesis_models(_synthetic())
        assert all(r["q"] >= r["p"] - 1e-12 for r in res["rows"])

    def test_null_data_has_no_fdr_findings(self):
        df = _synthetic(load_effect=0.0, seed=4)
        df["resting_hr"] = 50 + np.random.default_rng(9).normal(size=len(df))
        res = fit_hypothesis_models(df)
        assert not any(r["q"] < 0.05 for r in res["rows"] if r["term"] == "load")

    def test_calendar_lags_across_gap(self):
        df = _synthetic(n=200, gap=(80, 100))
        res = fit_hypothesis_models(df)
        row = next(r for r in res["rows"] if r["outcome"] == "hrv_last_night" and r["term"] == "load")
        # 180 observed days; lagged pairs lose 1 per run start (two runs) -> <= 178 complete rows
        assert row["n"] <= 178

    def test_min_n_enforced(self):
        res = fit_hypothesis_models(_synthetic(n=MIN_N + 5))  # 1 lag dropped, still < MIN_N complete after NaN
        res_small = fit_hypothesis_models(_synthetic(n=30))
        assert res_small["rows"] == [] and set(res_small["skipped"]) == set(OUTCOMES)
        assert all(r["n"] >= MIN_N for r in res["rows"])

    def test_requires_datetime_index(self):
        with pytest.raises(ValueError):
            fit_hypothesis_models(_synthetic().reset_index(drop=True))

    def test_summary_section_text(self):
        df = _synthetic()
        txt = "\n".join(format_hypothesis_section(fit_hypothesis_models(df), len(df)))
        assert "STATED-HYPOTHESIS MODELS" in txt and "95% CI" in txt and "per 100 EPOC" in txt
        assert "Newey-West" in txt and "split-half" in txt
        short = "\n".join(format_hypothesis_section({"rows": [], "skipped": []}, 20))
        assert "Not enough complete days" in short


class TestEngineEndToEnd:
    def test_summary_leads_with_hypothesis_models_and_split_half(self, monkeypatch):
        import correlation_engine as ce
        base = _synthetic(n=200, seed=3)
        df = base.reset_index().rename(columns={"index": "date"})
        metrics = [c for c in df.columns if c != "date"]
        eng = ce.CorrelationEngine.__new__(ce.CorrelationEngine)
        eng.conn_str = None
        monkeypatch.setattr(eng, "_layer0_load_and_clean", lambda date_start=None, date_end=None: (df.copy(), list(metrics)))
        out = eng._compute_raw_with_status()
        text = out["summary"]
        assert out["analysis_status"] in ("success", "degraded")
        assert text.index("[STATED-HYPOTHESIS MODELS") < text.index("[SAME-DAY CORRELATIONS")
        assert "[SPLIT-HALF REPLICATION" in text and "ROBUST" not in text.replace("never", "")
        rows = out["raw_results"]["hypothesis_models"]
        assert len(rows) == 9 and all("q" in r for r in rows)
