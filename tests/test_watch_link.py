"""Logged sets matched to the watch's recording of them: the pure matcher (synthetic sets), and the truth view and
the debrief taking the watch's time, HR and rest for the owner's sets (temp schema, synthetic data only)."""
from datetime import datetime, timedelta

from src.coach.watch_link import match, same_exercise
from tests.test_workouts import D, _put, client  # noqa: F401  (client is a fixture)

T0 = datetime(2030, 5, 6, 15, 0)


def _t(minute: int) -> datetime:
    return T0 + timedelta(minutes=minute)


def _owner(rows):
    return [{"id": n, "item": item, "set_index": idx, "exercise": ex, "weight": kg, "reps": reps}
            for n, (item, idx, ex, kg, reps) in enumerate(rows)]


def test_same_exercise():
    assert same_exercise("incline_dumbbell_bench_press", "neutral_grip_dumbbell_incline_bench_press")
    assert same_exercise("push_up", "PUSH_UP")
    assert not same_exercise("body_weight_dip", "bench_dip")
    assert not same_exercise("push_up", None) and not same_exercise("unknown", "unknown")


def test_a_chest_session_with_the_watch_labels_and_one_weight_wrong():
    # what the owner logged, in the template's item order (not the order it was done in)
    owner = _owner([
        ("bench", 1, "barbell_bench_press", 82.5, 5), ("bench", 2, "barbell_bench_press", 87.5, 5),
        ("incline", 1, "incline_dumbbell_bench_press", 55, 8), ("incline", 2, "incline_dumbbell_bench_press", 60, 5),
        ("wdips", 1, "weighted_dip", 20, 8), ("wdips", 2, "weighted_dip", 25, 5),
        ("dips", 1, "body_weight_dip", None, 8), ("dips", 2, "body_weight_dip", None, 21),
        ("pushups", 1, "push_up", None, 20),
    ])
    # the watch, in time order: wrong labels, and 55 kg where the owner pressed 60
    watch = [
        {"start": _t(0), "exercise": "bench_press", "weight": 82.5, "reps": 5},
        {"start": _t(4), "exercise": "bench_press", "weight": 87.5, "reps": 5},
        {"start": _t(8), "exercise": "shoulder_press", "weight": 55, "reps": 8},
        {"start": _t(12), "exercise": "bench_press", "weight": 55, "reps": 5},
        {"start": _t(16), "exercise": "bench_dip", "weight": 0, "reps": 8},
        {"start": _t(20), "exercise": "push_up", "weight": 20, "reps": 8},
        {"start": _t(24), "exercise": "bench_dip", "weight": 25, "reps": 5},
        {"start": _t(28), "exercise": "bench_dip", "weight": None, "reps": 21},
        {"start": _t(32), "exercise": "bench_dip", "weight": None, "reps": 20},
    ]
    got = match(owner, watch)
    assert [got.get(n) for n in range(9)] == [_t(0), _t(4), _t(8), _t(12), _t(20), _t(24), _t(16), _t(28), _t(32)]


def test_no_guess_without_a_fitting_set_and_no_set_used_twice():
    # logged 30, 35, 40; the watch has 16, 25 (ramp), 30, 40, 40: 35 has nothing between its neighbours
    owner = _owner([("curl", 1, "dumbbell_hammer_curl", 30, 8), ("curl", 2, "dumbbell_hammer_curl", 35, 8),
                    ("curl", 3, "dumbbell_hammer_curl", 40, 8)])
    watch = [{"start": _t(i), "exercise": "dumbbell_hammer_curl", "weight": kg, "reps": reps}
             for i, (kg, reps) in enumerate([(16, 8), (25, 3), (30, 8), (40, 8), (40, 8)])]
    got = match(owner, watch)
    assert got == {0: _t(2), 2: _t(3)}
    assert match(owner, []) == {}
    # two identical logged sets take two different watch sets, in order
    two = _owner([("ohp", 1, "overhead_barbell_press", 40, 5), ("ohp", 2, "overhead_barbell_press", 40, 5)])
    w2 = [{"start": _t(i), "exercise": "shoulder_press", "weight": 40, "reps": 5} for i in (5, 9)]
    assert match(two, w2) == {0: _t(5), 1: _t(9)}


def test_logged_sets_take_the_watch_time_hr_and_rest(client):  # noqa: F811
    from src.coach import debriefs
    from src.nutrition import db

    watch = [(5, 80, "bench_press", 100), (5, 55, "bench_press", 110), (8, None, "bench_dip", 120)]
    with db.cursor() as cur:
        cur.execute("INSERT INTO activities (activity_id, date, start_time_local, activity_type, duration_sec, "
                    "average_hr) VALUES (31, %s, %s, 'strength_training', 1800, 110)", (D, datetime(2030, 5, 6, 18)))
        for n, (reps, kg, label, hr) in enumerate(watch):
            cur.execute("INSERT INTO strength_sets (activity_id, set_index, set_type, start_time, duration_sec, reps, "
                        "weight_kg, category_name, hr_avg) VALUES (31, %s, 'active', %s, 30, %s, %s, %s, %s)",
                        (2 * n, _t(4 * n), reps, kg, label, hr))
            cur.execute("INSERT INTO strength_sets (activity_id, set_index, set_type, start_time, duration_sec, "
                        "hr_recovery) VALUES (31, %s, 'rest', %s, %s, 20)", (2 * n + 1, _t(4 * n) + timedelta(seconds=30),
                                                                           180 + n))
    w = client.post("/api/v1/workouts", json={"date": D.isoformat(), "session_key": "chest"}).json()
    _put(client, w["id"], "dips_max_reps", 1, reps=8, done=True)  # logged first, done last
    _put(client, w["id"], "bench_3_5rm", 1, weight_kg=80, reps=5, done=True)
    _put(client, w["id"], "incline_db_8rm", 1, weight_kg=60, reps=5, done=True)

    with db.cursor() as cur:
        debriefs.scan(cur, days=100000)
        cur.execute("SELECT exercise, hr_avg, rest_sec, duration_sec, start_time FROM strength_sets_truth "
                    "WHERE activity_id = 31 ORDER BY set_index")
        rows = cur.fetchall()
        assert [(r["exercise"], r["hr_avg"], r["rest_sec"], r["duration_sec"]) for r in rows] == [
            ("barbell_bench_press", 100, 180, 30), ("incline_dumbbell_bench_press", 110, 181, 30),
            ("body_weight_dip", 120, 182, 30)]
        assert rows[0]["start_time"] == T0
        cur.execute("SELECT breakdown FROM workout_debriefs WHERE activity_id = 31")
        bd = cur.fetchone()["breakdown"]
        assert bd["totals"]["total_rest_min"] is not None
        assert {e["exercise"]: e["avg_hr"] for e in bd["exercises"]}["barbell_bench_press"] == 100

    # a set the watch has no recording of keeps no watch data, and does not move the others
    _put(client, w["id"], "bench_3_5rm", 2, weight_kg=90, reps=3, done=True)
    with db.cursor() as cur:
        cur.execute("SELECT exercise, reps, hr_avg FROM strength_sets_truth WHERE activity_id = 31 ORDER BY set_index")
        assert [(r["exercise"], r["reps"], r["hr_avg"]) for r in cur.fetchall()] == [
            ("barbell_bench_press", 5, 100), ("barbell_bench_press", 3, None),
            ("incline_dumbbell_bench_press", 5, 110), ("body_weight_dip", 8, 120)]
