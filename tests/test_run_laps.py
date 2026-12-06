"""Pure lap analysis for the running debrief (synthetic laps and records, no FIT file)."""
from datetime import datetime, timedelta

from src.coach import run_laps


def _records(segments):
    """segments: [(seconds, speed_m_s)] at 1 Hz -> record dicts with cumulative distance."""
    t0, dist, rows = datetime(2030, 1, 1, 8, 0, 0), 0.0, []
    for secs, v in segments:
        for _ in range(secs):
            dist += v
            rows.append({"timestamp": t0 + timedelta(seconds=len(rows)), "distance": dist,
                         "enhanced_speed": v, "power": 250})
    return rows


def _lap(dist, secs, **kw):
    return {"total_distance": dist, "total_timer_time": secs, "enhanced_avg_speed": dist / secs,
            "total_ascent": 3, "total_descent": 5, "avg_power": 251.4, "avg_running_cadence": 84,
            "avg_fractional_cadence": 0.5, "lap_trigger": "manual", **kw}


def test_laps_table_fields_and_tiny_flag():
    laps = [_lap(1000, 250), _lap(1000, 300), _lap(60, 15)]
    res = run_laps.analyse_run(laps, [])
    l1, l2, l3 = res["laps"]
    assert l1["n"] == 1 and l1["distance_km"] == 1.0 and l1["time_str"] == "4:10" and l1["pace_str"] == "4:10"
    assert l2["pace_str"] == "5:00" and l2["time_str"] == "5:00"
    assert (l1["ascent_m"], l1["descent_m"], l1["power_w"]) == (3, 5, 251)
    assert l1["cadence_spm"] == 169  # (84 + 0.5) * 2
    assert l1["trigger"] == "manual"
    assert [l["tiny"] for l in res["laps"]] == [False, False, True]
    assert res["fastest_lap"] == 0 and res["slowest_lap"] == 1  # the tiny lap is never picked
    assert res["slowdowns"] == []  # no records


def test_tiny_by_time_and_missing_fields():
    res = run_laps.analyse_run([_lap(400, 30), {"total_distance": 2000, "total_timer_time": 600}], [])
    assert res["laps"][0]["tiny"] is True  # short in time
    second = res["laps"][1]
    assert second["tiny"] is False and second["pace_str"] == "5:00"
    assert second["cadence_spm"] is None and second["power_w"] is None and second["trigger"] is None
    assert res["fastest_lap"] is None  # only one real lap: nothing to rank


def test_time_str_over_an_hour():
    assert run_laps.time_str(3725) == "1:02:05" and run_laps.pace_str(0) is None


def test_slowdown_found_with_position_and_length():
    # lap 1: 1 km steady. lap 2: 480 m, a 12 s near-stop, then 508 m
    recs = _records([(250, 4.0), (120, 4.0), (12, 1.0), (127, 4.0)])
    laps = [_lap(1000, 250), _lap(1000, 259)]
    res = run_laps.analyse_run(laps, recs)
    assert len(res["slowdowns"]) == 1
    s = res["slowdowns"][0]
    assert 1.45 <= s["at_km"] <= 1.55
    assert 5 <= s["seconds"] <= 25
    assert s["stopped"] is False and _sec(s["pace_str"]) > _sec("5:00")  # slower than the lap's 4:19


def _sec(p):
    m, s = p.split(":")
    return int(m) * 60 + int(s)


def test_stop_is_marked_and_edges_are_ignored():
    # a stop at the start and one in the last 100 m are ignored; a mid-run stop is reported as stopped
    recs = _records([(3, 0.0), (25, 4.0), (200, 4.0), (10, 0.0), (200, 4.0), (22, 4.0), (6, 0.0)])
    total = recs[-1]["distance"]
    laps = [_lap(total, len(recs))]
    res = run_laps.analyse_run(laps, recs)
    assert len(res["slowdowns"]) == 1
    s = res["slowdowns"][0]
    assert s["stopped"] is True and s["pace_str"] is None
    assert 0.9 <= s["at_km"] < 1.0


def test_start_and_planned_pace_change_are_not_slowdowns():
    # slow first 200 m (getting going), then a pressed lap into an easy cool-down: neither is a slowdown
    recs = _records([(80, 2.5), (300, 4.0), (20, 2.0), (300, 3.0)])
    d1 = 80 * 2.5 + 300 * 4.0
    laps = [_lap(d1, 380), _lap(20 * 2.0 + 300 * 3.0, 320)]
    assert run_laps.analyse_run(laps, recs)["slowdowns"] == []


def test_at_most_three_longest_slowdowns_in_run_order():
    segs = []
    for stop in (6, 9, 12, 15):
        segs += [(120, 4.0), (stop, 0.5)]
    segs += [(120, 4.0)]
    recs = _records(segs)
    res = run_laps.analyse_run([_lap(recs[-1]["distance"], len(recs))], recs)
    s = res["slowdowns"]
    assert len(s) == 3
    assert [x["at_km"] for x in s] == sorted(x["at_km"] for x in s)
    assert min(x["seconds"] for x in s) >= 9  # the shortest stop was dropped


def test_steady_run_has_no_slowdowns_and_missing_speed_is_safe():
    recs = _records([(300, 3.5)])
    recs[50]["enhanced_speed"] = None
    res = run_laps.analyse_run([_lap(recs[-1]["distance"], 300)], recs)
    assert res["slowdowns"] == []


def test_missing_fit_returns_none(tmp_path):
    assert run_laps.run_laps_for_activity(123456, fit_dir=tmp_path) is None
    (tmp_path / "7.fit").write_bytes(b"not a fit file")
    assert run_laps.run_laps_for_activity(7, fit_dir=tmp_path) is None  # broken file never raises
