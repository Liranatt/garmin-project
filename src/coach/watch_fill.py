"""Fill a strength workout's log from the watch when nothing was logged on the site.

The owner's rule (2026-12-07): the exercises are the ones the plan gave, in the plan's order, never the names Garmin
guesses. The watch only says where one exercise ends and the next begins (Garmin's category changes, a switch
between bodyweight and a load, a drop in weight) and how many reps at what weight. Whatever was different, the owner
fixes on the site; a set the owner edits stops being "from the watch".

Pure core, tested with synthetic sets:
  ``watch_sets``  the active strength sets in order (no general warm-up, no set without reps)
  ``assign``      split them into one group per planned exercise and pick the sets that count
``fill_workout`` / ``fill_all`` read the activity's sets and write ``workout_sets``.
"""
from __future__ import annotations

import datetime as _dt
from typing import Any, Dict, List, Optional, Sequence, Tuple

# what the watch records besides the exercises: the general warm-up on the bike / rope / treadmill
NOT_EXERCISE = {"CARDIO", "WARM_UP", "RUN", "CARDIO_TRAINING", "TOTAL_BODY"}
UNKNOWN = {"", "UNKNOWN"}

CAT_CHANGE = 2.0       # Garmin's category differs between two sets: likely the next exercise
LOAD_SWITCH = 3.0      # bodyweight <-> a load: another exercise (weighted dips -> bodyweight dips)
SKIP_OPTIONAL = 1.5    # cost of leaving a planned exercise without sets
SKIP_REQUIRED = 6.0
MISFIT = 3.0           # the sets picked for an exercise do not look like its plan
KG_KINDS = ("barbell", "dumbbell", "cable", "machine", "added")


def watch_sets(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rows of ``strength_sets_effective`` (in order) -> [{reps, weight, cat}] with weight 0 for bodyweight."""
    out = []
    for r in rows:
        cat = (r.get("category") or "").upper()
        if r.get("is_warmup") or cat in NOT_EXERCISE:
            continue
        reps = r.get("reps")
        if not reps or int(reps) <= 0:
            continue
        w = r.get("weight_kg")
        w = 0.0 if w is None or r.get("is_bodyweight") else max(float(w), 0.0)
        out.append({"reps": int(reps), "weight": w, "cat": None if cat in UNKNOWN else cat})
    return out


def gap_scores(sets: Sequence[Dict[str, Any]]) -> List[float]:
    """For each gap between two sets: how much it looks like the start of the next exercise (> 0) or not (< 0)."""
    n = len(sets)
    sc = [0.0] * max(n - 1, 0)
    known = [i for i, s in enumerate(sets) if s["cat"]]
    for a, b in zip(known, known[1:]):  # sets without a category sit between their known neighbours
        v = CAT_CHANGE if sets[a]["cat"] != sets[b]["cat"] else -CAT_CHANGE
        for g in range(a, b):
            sc[g] += v
    for g in range(n - 1):
        w0, w1 = sets[g]["weight"], sets[g + 1]["weight"]
        if (w0 > 0) != (w1 > 0):
            sc[g] += LOAD_SWITCH
        elif w1 < w0:  # a test ramps up, so a drop usually starts the next exercise
            sc[g] += 1.0 + min(2.0, 3.0 * (w0 - w1) / w0)
        elif w1 > w0:
            sc[g] -= 1.0
    return sc


def _trailing_run(group: Sequence[Dict[str, Any]], ok) -> List[Dict[str, Any]]:
    """The last unbroken run of sets that pass ``ok`` (warm-ups before it and back-off sets after it drop out)."""
    end = max((i for i, s in enumerate(group) if ok(s)), default=None)
    if end is None:
        return []
    start = end
    while start > 0 and ok(group[start - 1]):
        start -= 1
    return list(group[start:end + 1])


def pick(group: Sequence[Dict[str, Any]], prof: Dict[str, Any], n_items: int = 1) -> List[Dict[str, Any]]:
    """The sets of one exercise that count. Weight tests: the heavy attempts at the end (from 95% of the planned first
    attempt, or 80% of the heaviest set without a plan). Max-reps tests: the best set and any later set at its weight; a left/right pair gets one set each."""
    if not group:
        return []
    kind = prof.get("kind")
    if kind in KG_KINDS:
        a = prof.get("attempts")
        top = max(s["weight"] for s in group)
        thr = 0.95 * a[0] if a and a[0] > 0 else 0.8 * top  # the last warm-up (85%) stays out
        if kind == "added":
            return _trailing_run(group, lambda s: s["weight"] > 0 and s["weight"] >= thr)
        return _trailing_run(group, lambda s: s["weight"] >= thr)
    if kind == "bodyweight":
        cand = [s for s in group if s["weight"] == 0]
    elif kind == "load" and prof.get("load"):
        cand = [s for s in group if s["weight"] >= 0.85 * prof["load"]]
    else:
        cand = list(group)
    if not cand:
        return []
    best = max(cand, key=lambda s: s["reps"])
    i = next(k for k, s in enumerate(group) if s is best)
    same = [s for s in group[i:] if s["weight"] == best["weight"]]
    if n_items > 1:  # left then right: the last sets at the test weight, one per side
        at_w = [s for s in group if s["weight"] == best["weight"]]
        return at_w[-n_items:]
    return same


def misfit(picked: Sequence[Dict[str, Any]], prof: Dict[str, Any]) -> float:
    """How badly the picked sets fit the plan of the exercise (0 = fine)."""
    if not picked:
        return MISFIT
    kind = prof.get("kind")
    ws = [s["weight"] for s in picked]
    if kind == "bodyweight":
        return MISFIT * sum(1 for w in ws if w > 0)
    if kind in KG_KINDS and prof.get("attempts"):
        a = prof["attempts"]
        lo, hi = 0.7 * a[0], 1.4 * a[-1] + 2.5
        return MISFIT if (max(ws) < lo or max(ws) > hi) else 0.0
    if kind == "load" and prof.get("load"):
        return MISFIT if not 0.6 * prof["load"] <= max(ws) <= 1.6 * prof["load"] + 2.5 else 0.0
    return 0.0


def assign(sets: Sequence[Dict[str, Any]], blocks: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Split the sets, in order, into one (possibly empty) group per block. A block = one planned exercise, or a run
    of planned items on the same exercise (left and right); {"prof", "optional", "n_items"}. Every set lands in some
    group; the split maximises the evidence at the cuts minus misfits and skipped exercises."""
    n, k = len(sets), len(blocks)
    if not n or not k:
        return [[] for _ in blocks]
    sc = gap_scores(sets)
    neg = float("-inf")
    # best[i][j]: sets[:i] given to blocks[:j]; back[i][j] = (previous i, taken?)
    best = [[neg] * (k + 1) for _ in range(n + 1)]
    back: List[List[Optional[Tuple[int, bool]]]] = [[None] * (k + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for j in range(k):
        b = blocks[j]
        skip = SKIP_OPTIONAL if b.get("optional") else SKIP_REQUIRED
        for i in range(n + 1):
            if best[i][j] == neg:
                continue
            if best[i][j] - skip > best[i][j + 1]:
                best[i][j + 1], back[i][j + 1] = best[i][j] - skip, (i, False)
            if i == n:
                continue
            cut = sc[i - 1] if i > 0 else 0.0
            for e in range(i + 1, n + 1):
                grp = sets[i:e]
                v = best[i][j] + cut - misfit(pick(grp, b["prof"], b.get("n_items", 1)), b["prof"])
                if v > best[e][j + 1]:
                    best[e][j + 1], back[e][j + 1] = v, (i, True)
    groups: List[List[Dict[str, Any]]] = [[] for _ in blocks]
    i = n
    for j in range(k, 0, -1):
        prev, took = back[i][j]  # type: ignore[misc]
        if took:
            groups[j - 1] = list(sets[prev:i])
        i = prev
    return groups


def plan_blocks(items: Sequence[Dict[str, Any]], plans: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Template items that the watch can record (they name an exercise), grouped into blocks of the same exercise."""
    blocks: List[Dict[str, Any]] = []
    for it in items:
        if not it.get("exercise") or it["unit"] not in ("kg", "reps"):
            continue
        prof = dict(((plans.get(it["key"]) or {}).get("kg")) or {})
        if not prof:
            prof = {"kind": "barbell" if it["unit"] == "kg" else "bodyweight", "attempts": None, "load": None}
        if blocks and blocks[-1]["exercise"] == it["exercise"]:
            blocks[-1]["items"].append(it)
            blocks[-1]["n_items"] += 1
            blocks[-1]["optional"] = blocks[-1]["optional"] and it["optional"]
            continue
        blocks.append({"exercise": it["exercise"], "items": [it], "prof": prof, "optional": it["optional"],
                       "n_items": 1})
    return blocks


def sets_for_items(sets: Sequence[Dict[str, Any]], blocks: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """item key -> the watch sets logged for it."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for b, grp in zip(blocks, assign(sets, blocks)):
        picked = pick(grp, b["prof"], b["n_items"])
        if b["n_items"] > 1:
            for it, s in zip(b["items"], picked):
                out[it["key"]] = [s]
        elif picked:
            out[b["items"][0]["key"]] = picked
    return out


# ---- database ---------------------------------------------------------------------------------------------------

def _rows(cur, activity_id: int) -> List[Dict[str, Any]]:
    cur.execute("SELECT reps, weight_kg, is_bodyweight, category, is_warmup FROM strength_sets_effective "
                "WHERE activity_id = %s ORDER BY start_time NULLS LAST, set_index", (activity_id,))
    return [dict(r) for r in cur.fetchall()]


def fill_workout(cur, w: Dict[str, Any]) -> int:
    """Log the watch's sets into a linked strength workout the owner logged nothing in. Returns sets written."""
    from . import exercise_plans
    from .workouts import STRENGTH_SESSIONS, item_spec, normalize_set, sync_test_result, templates

    if w["session_key"] not in STRENGTH_SESSIONS or not w.get("activity_id") or w.get("watch_filled_at"):
        return 0
    cur.execute("SELECT 1 FROM workout_sets WHERE workout_id = %s LIMIT 1", (w["id"],))
    if cur.fetchone():
        return 0
    t = templates().get(w["session_key"]) or {}
    day = w["date"]
    bw = exercise_plans.body_weight(cur, day)
    plans = {it["key"]: exercise_plans.item_plan(it["key"], cur, day, bw) for it in t.get("items", [])
             if it.get("exercise")}
    by_item = sets_for_items(watch_sets(_rows(cur, w["activity_id"])), plan_blocks(t.get("items", []), plans))
    written = 0
    for key, picked in by_item.items():
        spec = item_spec(w["session_key"], key)
        for idx, s in enumerate(picked[:20], start=1):
            weight = s["weight"] if s["weight"] > 0 else None
            n = normalize_set(spec, weight, s["reps"], None)
            cur.execute(
                "INSERT INTO workout_sets (workout_id, item_key, set_index, unit, exercise, weight_kg, reps, value, "
                "done, source) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,TRUE,'watch') ON CONFLICT (workout_id, item_key, "
                "set_index) DO NOTHING",
                (w["id"], key, idx, spec["unit"], spec.get("exercise"), n["weight_kg"], n["reps"], n["value"]))
            written += cur.rowcount
        sync_test_result(cur, w, spec)
    if not written:
        return 0  # no sets from the watch yet: the next scan tries again
    cur.execute("UPDATE workouts SET watch_filled_at = NOW(), updated_at = NOW(), "
                "status = CASE WHEN status = 'planned' THEN 'done' ELSE status END, "
                "completed_at = CASE WHEN status = 'planned' THEN COALESCE(completed_at, NOW()) "
                "ELSE completed_at END WHERE id = %s", (w["id"],))
    return written


def fill_all(cur) -> List[int]:
    """Fill every linked strength workout that has no logged sets yet. Returns the activity ids filled."""
    from .workouts import STRENGTH_SESSIONS

    cur.execute("SELECT * FROM workouts WHERE activity_id IS NOT NULL AND watch_filled_at IS NULL "
                "AND status <> 'skipped' AND session_key = ANY(%s) AND NOT EXISTS "
                "(SELECT 1 FROM workout_sets s WHERE s.workout_id = workouts.id)", (list(STRENGTH_SESSIONS),))
    done = []
    for w in list(cur.fetchall()):
        if fill_workout(cur, w):
            done.append(int(w["activity_id"]))
    return done
