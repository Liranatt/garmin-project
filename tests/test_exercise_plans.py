"""Exact plans for the first test sessions: plate math, attempt and warm-up ladders, estimates from history, and a
plan for every catalogue item. Pure functions, no database (the routes are covered in test_workouts.py)."""
import datetime as dt

import pytest

from src.coach import exercise_plans as tp


def test_plates_and_labels():
    assert tp.plates_per_side(37.5) == "5 + 2.5 + 1.25"
    assert tp.plates_per_side(40) == "10"
    assert tp.plates_per_side(82.5) == "20 + 10 + 1.25"
    assert "מוט ריק" in tp.load_label("barbell", 20)
    assert tp.load_label("barbell", 40) == 'ק"ג (בכל צד: 10)'.join(["40 ", ""])
    assert tp.load_label("dumbbell", 30) == '2×15 ק"ג (סה"כ 30)'
    assert tp.load_label("added", 0) == "משקל גוף"
    assert tp.load_label("added", 7.5) == '+7.5 ק"ג בחגורה'
    assert tp.short_label("dumbbell", 35) == "2×17.5"


def test_rounding_attempts_and_ramp():
    assert tp.round_to(39.0, 2.5) == 40
    assert tp.round_to(34.0, 2.5, "floor") == 32.5
    assert tp.attempts(40, 2.5) == (37.5, 40, 42.5)
    assert tp.attempts(2.5, 2.5) == (0.0, 2.5, 5.0)
    # bar, then about 60 / 75 / 85 % of the target, all under attempt 1
    assert tp.ramp("barbell", 40, 37.5, 2.5) == [(20.0, 10), (25.0, 5), (30.0, 3), (32.5, 1)]
    assert tp.ramp("dumbbell", 35, 30, 5) == [(15.0, 8), (25.0, 3)]
    assert tp.ramp("added", 17.5, 15, 2.5) == []


def test_estimate_counts_a_rep_in_reserve_only_when_asked():
    d = dt.date(2030, 1, 1)
    fresh = [{"date": d, "weight_kg": 35, "reps": 8, "bonus": 1}]
    e, src = tp.best_estimate(fresh, None, False)
    assert e == pytest.approx(35 * (1 + 9 / 30))
    assert tp.round_to(tp.rep_max(e, 5), 2.5) == 40
    old = [{"date": d, "weight_kg": 35, "reps": 8, "bonus": 0}]
    assert tp.best_estimate(old, None, False)[0] == pytest.approx(35 * (1 + 8 / 30))
    # sets over the rep cap are ignored unless the caller allows them
    assert tp.best_estimate([{"date": d, "weight_kg": 16, "reps": 16}], None, False) is None
    assert tp.best_estimate([{"date": d, "weight_kg": 16, "reps": 16}], None, False, max_reps=20) is not None


def test_added_weight_estimate_includes_the_body():
    d = dt.date(2030, 1, 1)
    e, _ = tp.best_estimate([{"date": d, "weight_kg": 10, "reps": 8}], 90.0, True)
    assert e == pytest.approx(100 * (1 + 8 / 30))
    assert tp.best_estimate([{"date": d, "weight_kg": 10, "reps": 8}], None, True) is None  # no body weight


def test_every_catalogue_item_has_a_plan_without_history(monkeypatch):
    from src.routes.onboarding import TEST_CATALOGUE, TEST_SESSIONS

    monkeypatch.setattr(tp, "exists_here", lambda cur, name: False)  # an empty database
    out = tp.build(object(), today=dt.date(2030, 1, 1))["sessions"]
    assert set(out) == {s["key"] for s in TEST_SESSIONS}
    for s in out.values():
        assert s["intro"] and s["logging"]
    for c in TEST_CATALOGUE:
        for key in [c["key"]] + [e["key"] for e in c["extras"]]:
            p = out[c["group"]]["items"][key]
            assert p and p["log"], key
            assert all(st["kind"] in ("warmup", "attempt", "rule", "info") and st["text"] for st in p["steps"])
    ohp = out["arms"]["items"]["ohp_5rm"]
    assert ohp["summary"] is None and "אין לי נתונים" in ohp["steps"][0]["text"]
    assert out["arms"]["items"]["lateral_raise_max"]["load"] is True
    assert out["legs"]["items"]["bulgarian_max_left"]["load"] is True
    assert out["running"]["items"]["run_5k_time"]["expect"] is None
