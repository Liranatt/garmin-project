"""Watch sets -> the plan's exercises (synthetic sets; the watch's names are wrong on purpose)."""
from src.coach import watch_fill as wf
from src.coach.workouts import templates


def S(reps, w, cat=None):
    return {"reps": reps, "weight": float(w), "cat": cat}


def kg(kind, a=None, load=None):
    return {"kg": {"kind": kind, "attempts": a, "load": load}}


def fill(session, sets, plans):
    blocks = wf.plan_blocks(templates()[session]["items"], plans)
    got = wf.sets_for_items(sets, blocks)
    return {k: [(s["weight"], s["reps"]) for s in v] for k, v in got.items()}


def test_watch_sets_drop_the_general_warmup_and_sets_without_reps():
    rows = [{"reps": 5, "weight_kg": 0, "category": "CARDIO"},
            {"reps": 10, "weight_kg": 20, "category": "PULL_UP"},
            {"reps": None, "weight_kg": None, "category": "PLANK"},
            {"reps": 8, "weight_kg": 30, "category": None, "is_bodyweight": False},
            {"reps": 12, "weight_kg": 88, "category": "PULL_UP", "is_bodyweight": True},
            {"reps": 6, "weight_kg": 10, "category": "WARM_UP", "is_warmup": True}]
    assert wf.watch_sets(rows) == [S(10, 20, "PULL_UP"), S(8, 30), S(12, 0, "PULL_UP")]


def test_arms_session_follows_the_plan_not_the_watch_names():
    sets = [
        S(10, 20, "PULL_UP"),            # empty bar, called a pulldown by the watch
        S(5, 25, "SHOULDER_PRESS"), S(5, 30, "SHOULDER_PRESS"), S(5, 32.5),
        S(5, 35, "SHOULDER_PRESS"), S(5, 37.5, "SHOULDER_PRESS"), S(5, 40),
        S(8, 40, "LATERAL_RAISE"),       # warm-up that kept the previous weight on the watch
        S(21, 14, "LATERAL_RAISE"), S(15, 14, "LATERAL_RAISE"),
        S(8, 14, "CURL"), S(3, 20), S(8, 25, "CURL"), S(8, 30, "CURL"), S(8, 35, "CURL"),
        S(8, 12.5, "TRICEPS_EXTENSION"), S(3, 17.5), S(10, 22.5, "TRICEPS_EXTENSION"),
        S(10, 27.5, "TRICEPS_EXTENSION"), S(9, 32.5, "TRICEPS_EXTENSION"),
    ]
    plans = {"ohp_5rm": kg("barbell", [35, 37.5, 40]), "lateral_raise_max": kg("load", load=15),
             "hammer_curl_8rm": kg("dumbbell", [25, 30, 35]), "pressdown_10rm": kg("cable", [22.5, 27.5, 32.5])}
    assert fill("arms", sets, plans) == {
        "ohp_5rm": [(35, 5), (37.5, 5), (40, 5)],
        "lateral_raise_max": [(14, 21), (14, 15)],
        "hammer_curl_8rm": [(25, 8), (30, 8), (35, 8)],
        "pressdown_10rm": [(22.5, 10), (27.5, 10), (32.5, 9)],
    }


def test_back_session_splits_bodyweight_from_weighted_and_skips_an_optional_exercise():
    sets = [S(3, 0, "PULL_UP"), S(3, 0, "PULL_UP"), S(11, 0, "PULL_UP"),
            S(5, 10, "PULL_UP"), S(5, 12.5, "PULL_UP"), S(4, 15, "PULL_UP"),
            S(8, 20, "ROW"), S(5, 30, "ROW"), S(8, 40, "ROW"), S(8, 42.5, "ROW"), S(7, 45, "ROW")]
    plans = {"pullups_max": kg("bodyweight"), "weighted_pullup_5rm": kg("added", [10, 12.5, 15]),
             "row_8rm": kg("machine", [40, 42.5, 45]), "ring_row_max": kg("bodyweight")}
    assert fill("back", sets, plans) == {
        "pullups_max": [(0, 11)],
        "weighted_pullup_5rm": [(10, 5), (12.5, 5), (15, 4)],
        "row_8rm": [(40, 8), (42.5, 8), (45, 7)],
    }


def test_left_and_right_of_the_same_exercise_get_one_set_each():
    sets = [S(5, 20), S(5, 40, "SQUAT"), S(3, 55, "SQUAT"), S(1, 65, "SQUAT"),
            S(5, 70, "SQUAT"), S(5, 72.5, "SQUAT"), S(5, 75, "SQUAT"),
            S(5, 40, "DEADLIFT"), S(3, 55, "DEADLIFT"), S(5, 65, "DEADLIFT"), S(5, 67.5, "DEADLIFT"), S(4, 70),
            S(8, 10, "LUNGE"), S(17, 16, "LUNGE"), S(15, 16, "LUNGE")]
    plans = {"squat_5rm": kg("barbell", [70, 72.5, 75]), "deadlift_5rm": kg("barbell", [65, 67.5, 70]),
             "bulgarian_max_left": kg("load", load=15), "bulgarian_max_right": kg("load")}
    assert fill("legs", sets, plans) == {
        "squat_5rm": [(70, 5), (72.5, 5), (75, 5)],
        "deadlift_5rm": [(65, 5), (67.5, 5), (70, 4)],
        "bulgarian_max_left": [(16, 17)],
        "bulgarian_max_right": [(16, 15)],
    }


def test_weighted_dips_then_bodyweight_dips_with_the_same_watch_category():
    sets = [S(8, 40, "BENCH_PRESS"), S(5, 60, "BENCH_PRESS"), S(5, 75, "BENCH_PRESS"), S(5, 77.5, "BENCH_PRESS"),
            S(4, 80, "BENCH_PRESS"),
            S(8, 30), S(8, 45, "BENCH_PRESS"), S(8, 50, "BENCH_PRESS"), S(7, 55, "BENCH_PRESS"),
            S(5, 5, "TRICEPS_EXTENSION"), S(5, 7.5, "TRICEPS_EXTENSION"), S(4, 10, "TRICEPS_EXTENSION"),
            S(9, 0, "TRICEPS_EXTENSION"),
            S(24, 0, "PUSH_UP")]
    plans = {"bench_3_5rm": kg("barbell", [75, 77.5, 80]), "incline_db_8rm": kg("dumbbell", [45, 50, 55]),
             "weighted_dips_5rm": kg("added", [5, 7.5, 10]), "dips_max_reps": kg("bodyweight"),
             "pushups_max": kg("bodyweight")}
    assert fill("chest", sets, plans) == {
        "bench_3_5rm": [(75, 5), (77.5, 5), (80, 4)],
        "incline_db_8rm": [(45, 8), (50, 8), (55, 7)],
        "weighted_dips_5rm": [(5, 5), (7.5, 5), (10, 4)],
        "dips_max_reps": [(0, 9)],
        "pushups_max": [(0, 24)],
    }


def test_no_plan_numbers_still_takes_the_heavy_sets_at_the_end():
    group = [S(10, 20), S(5, 30), S(5, 40), S(5, 45), S(4, 47.5)]
    assert [(s["weight"], s["reps"]) for s in wf.pick(group, {"kind": "barbell"})] == [(40, 5), (45, 5), (47.5, 4)]
    assert wf.assign([], [{"prof": {}, "optional": False}]) == [[]]
