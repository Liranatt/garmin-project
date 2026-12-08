"""'Start here' onboarding: body photos, tape measurements, coach intake, fitness-test log, status.

Photos live under ``PHOTOS_DIR/body/YYYY-MM-DD/``; everything else is plain rows (see
``ONBOARDING_SCHEMA_SQL`` in base_schema.py).  Tables are created at startup.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from datetime import date
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..nutrition import db, images

router = APIRouter(prefix="/api/v1", tags=["onboarding"])

POSES = ["front", "back", "left", "right", "front_left_45", "front_right_45", "flex_front", "flex_back"]
REQUIRED_POSES = POSES[:6]
MAX_FILE_BYTES = int(os.getenv("MAX_UPLOAD_MB", "40")) * 1024 * 1024

MEASURE_FIELDS = ["waist_navel_cm", "neck_cm", "chest_cm", "hips_cm", "arm_relaxed_cm", "arm_flexed_cm",
                  "thigh_cm", "calf_cm"]

INTAKE_KEYS = [
    "goal_look", "goal_priorities",
    "fixed_commitments", "best_time", "days_min_ideal", "locations_equipment", "busy_periods",
    "session_length", "styles_love", "styles_hate", "fav_exercises", "disliked_exercises",
    "bodyweight_role", "legs_dynamic",
    "run_triggers", "run_preference",
    "swim_context", "swim_strokes", "swim_goal",
    "pilates_flex", "ski_trip", "ski_focus", "ski_morning",
    "weak_areas", "strong_areas", "pain_limits",
    "sleep_pattern", "eating_pattern", "food_hardest",
    "past_dropouts", "missed_session_policy", "plan_delivery",
]
INTAKE_MAX_LEN = 5000
INTAKE_DONE_PCT = 80          # intake counts as "done" from this share of answered questions
# The owner's rule (2026-12-07): body photos once a week, tape measurements once every two weeks, never daily.
# Weighing (in Garmin Connect) is once a week too (2026-12-08).
PHOTOS_EVERY_DAYS = 7
MEASURE_EVERY_DAYS = 14
WEIGHT_EVERY_DAYS = 7


def next_due(last: Optional[date], every: int) -> Optional[date]:
    """When a repeating check-in is due next (None = never done, so due now)."""
    return last + _dt.timedelta(days=every) if last else None


def due_by_tomorrow(nxt: Optional[date], today: date) -> bool:
    """Pending from the evening before: the banner asks for it "tomorrow morning"."""
    return nxt is None or nxt <= today + _dt.timedelta(days=1)


def _t(key, group, label, unit, extras=None, optional=False, how="", exercise=None, better="higher"):
    """``exercise``: the exercise key the logged sets count as (progress, weekly sets); ``better``: "lower" for
    time trials."""
    return {"key": key, "group": group, "label": label, "unit": unit, "extras": extras or [], "optional": optional,
            "how": how, "exercise": exercise, "better": better}


# The first test sessions, in the order the owner asked for: back, legs, chest, arms + shoulders (shoulders are the
# weak spot in the intake), then running, swimming and mobility on days the owner picks. Within a session the
# tests are listed in the order they are done: balance/power before heavy lifts, endurance holds last.
# Strength tests are rep-max tests (no true 1RM without a spotter); Epley turns them into an estimated 1RM.
TEST_SESSIONS: List[Dict[str, Any]] = [
    {"key": "back", "label": "אימון גב ראשון", "minutes": 50,
     "equipment": "מוט מתח, חגורת משקל (או משקולת בין הרגליים), T-bar או מוט לחתירה",
     "warmup": "5 דק' חתירה או אופניים, 2×10 מתיחת גומייה לצדדים (band pull-apart), 2×8 משיכות שכמות על המוט, "
               "ואז 2 סטים קלים של מתח"},
    {"key": "legs", "label": "אימון רגליים ראשון", "minutes": 60,
     "equipment": "מתקן סקוואט ומוט, משקולות יד, קיר פנוי, סרט מדידה",
     "warmup": "5 דק' אופניים, 10 סקוואטים, 10 לאנג'ים לכל רגל, 10 נדנודי קרסול לכל צד"},
    {"key": "chest", "label": "אימון חזה ראשון", "minutes": 50,
     "equipment": "ספסל ומוט, ספסל משופע ומשקולות, מקבילים (וחגורת משקל)",
     "warmup": "5 דק' כללי, 2×10 סיבובי כתפיים עם גומייה, 10 שכיבות סמיכה קלות, ואז עלייה הדרגתית במוט"},
    {"key": "arms", "label": "אימון ידיים וכתפיים ראשון", "minutes": 50,
     "equipment": "מוט ללחיצה בעמידה, משקולות יד, כבל",
     "warmup": "5 דק' כללי, 2×10 החלקות ידיים על הקיר (wall slides), 2×10 מתיחת גומייה, "
               "ואז עלייה הדרגתית בלחיצת כתפיים"},
    {"key": "running", "label": "ריצה", "minutes": 40, "equipment": "מסלול שטוח, שעון",
     "warmup": "10 דק' ריצה קלה ו-4 האצות קצרות"},
    {"key": "swimming", "label": "שחייה", "minutes": 45, "equipment": "בריכה, שעון",
     "warmup": "200 מ' שחייה קלה בכל הסגנונות"},
    {"key": "mobility", "label": "גמישות", "minutes": 10, "equipment": "קופסה או מדרגה, סרגל",
     "warmup": "אחרי חימום קצר, לא קר"},
]

# How every strength rep-max test is run (shown above the sessions).
TEST_PROTOCOL: List[str] = [
    "משקל התחלתי: משהו שבטוח עובר ל-8 חזרות.",
    "עלייה הדרגתית: מוט ריק ×10, כ-50% ×5, כ-70% ×3, כ-85% ×1–2.",
    "ניסיונות על מספר החזרות של הבדיקה: מוסיפים 2.5–5 ק\"ג בכל פעם, עד 3 ניסיונות, 3–4 דק' מנוחה ביניהם.",
    "הסט נגמר כשהטכניקה נשברת, וזה המקסימום. בלחיצה עם מוט בלי שומר עוצרים חזרה אחת לפני כשל.",
    "רושמים משקל וחזרות של הסט הטוב, ואם יש, כמה חזרות נשארו (RPE). המערכת מחשבת 1RM משוער.",
    "משקולות יד נרשמות כסכום של שתיהן. בכל בדיקה חוזרת: אותו תרגיל, אותו מכשיר, אותו סדר.",
    "לפחות יום אחד בין החזה לידיים, ובין הגב לידיים (אותם שרירים עובדים).",
    "אחרי כל אימון ממלאים את הדיבריף באתר.",
]

# Planned battery. ``extras`` are extra readings recorded with the test (not counted as separate tests).
TEST_CATALOGUE: List[Dict[str, Any]] = [
    # back
    _t("pullups_max", "back", "מתח צמוד, מקסימום חזרות", "reps",
       how="תלייה מלאה, סנטר מעל המוט, בלי תנופה. סט אחד עד כשל טכני.", exercise="pull_up"),
    _t("weighted_pullup_5rm", "back", "מתח עם משקל, 5 חזרות", "kg",
       how="4 דק' אחרי הסט הקודם. רושמים את המשקל שנוסף לגוף.", exercise="weighted_pull_up"),
    _t("row_8rm", "back", "חתירה, 8 חזרות", "kg",
       how="T-bar או מוט, ובכל בדיקה חוזרת אותו אחד. גב ניטרלי, בלי לזרוק עם הגוף.", exercise="t_bar_row"),
    _t("ring_row_max", "back", "חתירה הפוכה בטבעות, מקסימום חזרות", "reps", optional=True,
       how="רק אם יש טבעות. גוף ישר, החזה עד הטבעות.", exercise="ring_row"),
    _t("dead_hang_max", "back", "תלייה חופשית על המוט, זמן מקסימלי", "s",
       how="בסוף האימון. אחיזה רגילה, כתפיים פעילות."),
    # legs
    _t("balance_eyes_closed_left", "legs", "עמידה על רגל שמאל בעיניים עצומות", "s",
       how="בתחילת האימון, אחרי החימום. הכי טוב מ-3 ניסיונות."),
    _t("balance_eyes_closed_right", "legs", "עמידה על רגל ימין בעיניים עצומות", "s",
       how="הכי טוב מ-3 ניסיונות."),
    _t("ankle_knee_wall_left", "legs", "קרסול, ברך לקיר, שמאל", "cm",
       how="העקב על הרצפה, הברך נוגעת בקיר: המרחק הגדול ביותר בין הבוהן לקיר."),
    _t("ankle_knee_wall_right", "legs", "קרסול, ברך לקיר, ימין", "cm"),
    _t("deep_squat_hold", "legs", "החזקת סקוואט עמוק", "s", how="עקבים על הרצפה, גב זקוף."),
    _t("lateral_bounds_30s", "legs", "קפיצות צד ב-30 שניות", "reps",
       how="קפיצה מרגל לרגל לצדדים, נחיתה יציבה. לפני ההרמות הכבדות."),
    _t("squat_5rm", "legs", "סקוואט עם מוט, 5 חזרות", "kg", how="עומק: הירך לפחות במקביל לרצפה.", exercise="barbell_back_squat"),
    _t("rdl_5rm", "legs", "דדליפט רומני, 5 חזרות", "kg", how="ברכיים רכות, המוט צמוד לרגליים, גב ניטרלי.", exercise="romanian_deadlift"),
    _t("bulgarian_max_left", "legs", "בולגרי ספליט סקוואט, שמאל, מקסימום חזרות", "reps",
       how="משקולת בכל יד, תמיד אותו משקל. את המשקל רושמים בשדה המשקל (סכום שתי המשקולות).", exercise="dumbbell_bulgarian_split_squat"),
    _t("bulgarian_max_right", "legs", "בולגרי ספליט סקוואט, ימין, מקסימום חזרות", "reps", exercise="dumbbell_bulgarian_split_squat"),
    _t("wall_sit_max", "legs", "ישיבה על הקיר, זמן מקסימלי", "s", how="בסוף האימון. ברכיים ב-90 מעלות."),
    # chest
    _t("bench_3_5rm", "chest", "לחיצת חזה במוט, 3–5 חזרות", "kg", how="עם שומר אם יש. אגן על הספסל.", exercise="barbell_bench_press"),
    _t("incline_db_8rm", "chest", "לחיצה בשיפוע עם משקולות, 8 חזרות", "kg",
       how="סכום שתי המשקולות. אותה זווית ספסל בכל בדיקה.", exercise="incline_dumbbell_bench_press"),
    _t("weighted_dips_5rm", "chest", "מקבילים עם משקל, 5 חזרות", "kg",
       extras=[{"key": "dips_max_reps", "label": "מקבילים בלי משקל, מקסימום חזרות", "unit": "reps",
               "exercise": "body_weight_dip"}],
       how="על מקבילים קבועים (לא טבעות) כדי שיהיה אפשר להשוות. בלי חגורה: מקסימום חזרות.", exercise="weighted_dip"),
    _t("pushups_max", "chest", "שכיבות סמיכה, מקסימום חזרות", "reps", how="חזה עד אגרוף מהרצפה, גוף ישר.", exercise="push_up"),
    _t("plank_max", "chest", "פלאנק, זמן מקסימלי", "s", how="בסוף האימון. נגמר כשהאגן יורד."),
    # arms + shoulders
    _t("ohp_5rm", "arms", "לחיצת כתפיים בעמידה במוט, 5 חזרות", "kg",
       how="מיליטרי פרס בעמידה, בלי דחיפה מהרגליים.", exercise="overhead_barbell_press"),
    _t("lateral_raise_max", "arms", "הרחקת כתפיים, מקסימום חזרות", "reps",
       how="עם המשקולות שאתה עושה איתן בדרך כלל 12–15 חזרות, ותמיד אותו משקל. את המשקל רושמים בשדה המשקל.", exercise="lateral_raise"),
    _t("hammer_curl_8rm", "arms", "כפיפת מרפקים פטישים, 8 חזרות", "kg", how="סכום שתי המשקולות, בלי תנופה.", exercise="dumbbell_hammer_curl"),
    _t("pressdown_10rm", "arms", "פשיטת מרפקים בכבל, 10 חזרות", "kg", how="אותו כבל ואותה ידית בכל בדיקה.", exercise="triceps_pressdown"),
    # running
    _t("run_5k_time", "running", "ריצת 5 ק\"מ על זמן", "s",
       extras=[{"key": "run_5k_avg_hr", "label": "דופק ממוצע", "unit": "bpm"},
               {"key": "run_5k_max_hr", "label": "דופק מקסימלי", "unit": "bpm"}],
       how="במישור, לא אחרי אימון רגליים.", better="lower"),
    _t("hill_sprints_peak_hr", "running", "6×30 שניות ספרינט בעלייה, דופק שיא", "bpm", optional=True),
    # swimming
    _t("swim_400_free", "swimming", "400 מ' חתירה על זמן", "s", better="lower"),
    _t("swim_50_free", "swimming", "50 מ' חתירה", "s", optional=True, better="lower"),
    _t("swim_50_back", "swimming", "50 מ' גב", "s", optional=True, better="lower"),
    _t("swim_50_breast", "swimming", "50 מ' חזה", "s", optional=True, better="lower"),
    _t("swim_50_fly", "swimming", "50 מ' פרפר", "s", optional=True, better="lower"),
    # mobility
    _t("sit_and_reach", "mobility", "ישיבה והושטה (גמישות)", "cm", how="מהבוהן: לפני = פלוס, לא מגיע = מינוס."),
]


# One demonstration video per test (YouTube; each checked to exist via YouTube oEmbed, 2026-12-06), so the owner
# sees the movement and the equipment before the session. Shown as a link under the item.
TEST_VIDEOS: Dict[str, Dict[str, str]] = {
    "pullups_max": {"url": "https://www.youtube.com/watch?v=eGo4IYlbE5g", "channel": "Calisthenicmovement"},
    "weighted_pullup_5rm": {"url": "https://www.youtube.com/watch?v=qiw24w-MQPw", "channel": "TylerPath"},
    "row_8rm": {"url": "https://www.youtube.com/watch?v=8c23NBbwLBc", "channel": "Gerardi Performance"},
    "ring_row_max": {"url": "https://www.youtube.com/watch?v=VQn3aGSUorc", "channel": "Leon Thorley"},
    "dead_hang_max": {"url": "https://www.youtube.com/watch?v=Nc-JGSZZMAQ", "channel": "Pike Fitness"},
    "balance_eyes_closed_left": {"url": "https://www.youtube.com/watch?v=zApChixB2MQ", "channel": "Rehab My Patient"},
    "balance_eyes_closed_right": {"url": "https://www.youtube.com/watch?v=zApChixB2MQ", "channel": "Rehab My Patient"},
    "ankle_knee_wall_left": {"url": "https://www.youtube.com/watch?v=kbzYML05Vac", "channel": "The Physio Channel"},
    "ankle_knee_wall_right": {"url": "https://www.youtube.com/watch?v=kbzYML05Vac", "channel": "The Physio Channel"},
    "deep_squat_hold": {"url": "https://www.youtube.com/watch?v=IHApHfNA2Ag", "channel": "Hinge Health"},
    "lateral_bounds_30s": {"url": "https://www.youtube.com/watch?v=Hc9_FQgIeeg", "channel": "Nick Brattain"},
    "squat_5rm": {"url": "https://www.youtube.com/watch?v=iZTxa8NJH2g", "channel": "Jeremy Ethier"},
    "rdl_5rm": {"url": "https://www.youtube.com/watch?v=3VXmecChYYM", "channel": "Max Euceda"},
    "bulgarian_max_left": {"url": "https://www.youtube.com/watch?v=Fmjj7wFJWRE", "channel": "The Active Life"},
    "bulgarian_max_right": {"url": "https://www.youtube.com/watch?v=Fmjj7wFJWRE", "channel": "The Active Life"},
    "wall_sit_max": {"url": "https://www.youtube.com/watch?v=cWTZ8Am1Ee0", "channel": "Medbridge"},
    "bench_3_5rm": {"url": "https://www.youtube.com/watch?v=hWbUlkb5Ms4", "channel": "Jeff Nippard"},
    "incline_db_8rm": {"url": "https://www.youtube.com/watch?v=IP4oeKh1Sd4", "channel": "Max Euceda"},
    "weighted_dips_5rm": {"url": "https://www.youtube.com/watch?v=bD8z4Jyax90", "channel": "Jacob Juul Hansen"},
    "dips_max_reps": {"url": "https://www.youtube.com/watch?v=bD8z4Jyax90", "channel": "Jacob Juul Hansen"},
    "pushups_max": {"url": "https://www.youtube.com/watch?v=IODxDxX7oi4", "channel": "Calisthenicmovement"},
    "plank_max": {"url": "https://www.youtube.com/watch?v=A2b2EmIg0dA", "channel": "E3 Rehab"},
    "ohp_5rm": {"url": "https://www.youtube.com/watch?v=KP1sYz2VICk", "channel": "Max Euceda"},
    "lateral_raise_max": {"url": "https://www.youtube.com/watch?v=pgrWjBfaFe8", "channel": "Colossus Fitness"},
    "hammer_curl_8rm": {"url": "https://www.youtube.com/watch?v=BRVDS6HVR9Q", "channel": "Buff Dudes Workouts"},
    "pressdown_10rm": {"url": "https://www.youtube.com/watch?v=_w-HpW70nSQ", "channel": "ScottHermanFitness"},
    "run_5k_time": {"url": "https://www.youtube.com/watch?v=bSzGtyqP-Qw", "channel": "Fleet Feet"},
    "hill_sprints_peak_hr": {"url": "https://www.youtube.com/watch?v=6OwwCVSeN8o", "channel": "Ben Parkes"},
    "swim_400_free": {"url": "https://www.youtube.com/watch?v=AQy_c30lNjI", "channel": "Global Triathlon Network"},
    "swim_50_free": {"url": "https://www.youtube.com/watch?v=AQy_c30lNjI", "channel": "Global Triathlon Network"},
    "swim_50_back": {"url": "https://www.youtube.com/watch?v=MrFt6JHii8w", "channel": "Global Triathlon Network"},
    "swim_50_breast": {"url": "https://www.youtube.com/watch?v=EElzlIMjk_c", "channel": "Global Triathlon Network"},
    "swim_50_fly": {"url": "https://www.youtube.com/watch?v=x-CB6aD4S2s", "channel": "Global Triathlon Network"},
    "sit_and_reach": {"url": "https://www.youtube.com/watch?v=Br6be7YEmKM", "channel": "PolyFit CP"},
}

_TEST_BY_KEY: Dict[str, Dict[str, Any]] = {}
for _c in TEST_CATALOGUE:
    _c["video"] = TEST_VIDEOS.get(_c["key"])
    for _e in _c["extras"]:
        _e["video"] = TEST_VIDEOS.get(_e["key"])
    _TEST_BY_KEY[_c["key"]] = _c
    for _e in _c["extras"]:
        _TEST_BY_KEY[_e["key"]] = {"key": _e["key"], "unit": _e["unit"], "parent": _c["key"]}
PLANNED_KEYS = [c["key"] for c in TEST_CATALOGUE if not c["optional"]]


def today_local() -> date:
    return _dt.datetime.now(images.local_tz()).date()


def _nf(what: str):
    return HTTPException(404, f"{what} not found")


def _parse_date(raw: Optional[str], default: Optional[date] = None) -> date:
    if not raw:
        return default or today_local()
    try:
        return date.fromisoformat(str(raw)[:10])
    except ValueError:
        raise HTTPException(400, "date must be YYYY-MM-DD")


# ---- body photos -----------------------------------------------------------------------------

def _photo_json(r) -> Dict[str, Any]:
    return {"id": r["id"], "session_id": r["session_id"], "pose": r["pose"],
            "taken_at": r["taken_at"].isoformat() if r.get("taken_at") else None,
            "width": r["width"], "height": r["height"]}


def _rm_files(rel: str) -> None:
    p = images.photos_root() / rel
    for f in (p, images.analysis_path(rel), p.with_name(p.stem + ".thumb.jpg")):
        try:
            f.unlink()
        except OSError:
            pass
    try:  # drop the day folder when it became empty
        p.parent.rmdir()
    except OSError:
        pass


def _store_body_photo(ing: images.Ingested, pose: str, day: date) -> str:
    rel = f"body/{day.isoformat()}/{pose}-{ing.sha256[:16]}.{ing.ext}"
    dest = images.photos_root() / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.write_bytes(ing.data)
    from PIL import Image
    import io
    ana = images.analysis_path(rel)
    if not ana.exists():
        images._jpeg(Image.open(io.BytesIO(ing.data)), images.ANALYSIS_MAX_PX, ana)
    return rel


def _ingest_photos(items, day: date, notes: Optional[str]) -> Dict[str, Any]:
    photos, skipped, stale = [], [], []
    with db.cursor() as cur:
        cur.execute("INSERT INTO body_photo_sessions (session_date) VALUES (%s) "
                    "ON CONFLICT (session_date) DO UPDATE SET session_date = EXCLUDED.session_date "
                    "RETURNING id", (day,))
        sid = cur.fetchone()["id"]
        if notes is not None and notes.strip():
            cur.execute("UPDATE body_photo_sessions SET notes = %s WHERE id = %s", (notes.strip(), sid))
        for pose, name, data in items:
            if len(data) > MAX_FILE_BYTES:
                skipped.append({"pose": pose, "file": name, "reason": "file too large"})
                continue
            try:
                ing = images.read_image(data)
            except ValueError as e:
                skipped.append({"pose": pose, "file": name, "reason": str(e)})
                continue
            cur.execute("SELECT p.*, s.session_date FROM body_photos p JOIN body_photo_sessions s "
                        "ON s.id = p.session_id WHERE p.sha256 = %s", (ing.sha256,))
            dup = cur.fetchone()
            if dup:
                if dup["session_id"] == sid and dup["pose"] == pose:
                    photos.append({**_photo_json(dup), "duplicate": True})
                else:
                    skipped.append({"pose": pose, "file": name, "reason":
                                    f"identical image already stored as {dup['pose']} on {dup['session_date']}"})
                continue
            rel = _store_body_photo(ing, pose, day)
            cur.execute("SELECT id, path FROM body_photos WHERE session_id = %s AND pose = %s", (sid, pose))
            old = cur.fetchone()
            if old:  # replace the slot
                cur.execute("DELETE FROM body_photos WHERE id = %s", (old["id"],))
                stale.append(old["path"])
            cur.execute("INSERT INTO body_photos (session_id, pose, path, sha256, taken_at, width, height) "
                        "VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING *",
                        (sid, pose, rel, ing.sha256, ing.taken_at, ing.width, ing.height))
            photos.append({**_photo_json(cur.fetchone()), "replaced": bool(old)})
    for rel in stale:
        _rm_files(rel)
    return {"session_id": sid, "session_date": day.isoformat(), "photos": photos, "skipped": skipped}


@router.post("/body/photos")
async def upload_body_photos(request: Request):
    """multipart: ``pose`` + ``file`` (repeat the pair for several; ``poses[]``/``files[]`` also accepted),
    optional ``date`` (YYYY-MM-DD, default today) and ``notes``.  Uploading to an occupied slot replaces it."""
    form = await request.form()
    poses = [str(p) for p in form.getlist("pose") + form.getlist("poses[]")]
    files = form.getlist("file") + form.getlist("files[]")
    if not files:
        raise HTTPException(400, "no file provided")
    if len(poses) != len(files):
        raise HTTPException(400, "each file needs a matching pose")
    bad = [p for p in poses if p not in POSES]
    if bad:
        raise HTTPException(400, f"unknown pose {bad[0]!r}; use one of {', '.join(POSES)}")
    if len(set(poses)) != len(poses):
        raise HTTPException(400, "duplicate pose in one request")
    day = _parse_date(form.get("date"))
    items = []
    for pose, f in zip(poses, files):
        if not hasattr(f, "read"):
            raise HTTPException(400, "file must be a file upload")
        items.append((pose, getattr(f, "filename", None) or pose, await f.read()))
    res = await run_in_threadpool(_ingest_photos, items, day, form.get("notes"))
    if not res["photos"] and res["skipped"]:
        raise HTTPException(422, res["skipped"][0]["reason"])
    return res


@router.get("/body/sessions")
def body_sessions(limit: int = Query(60, ge=1, le=500)):
    with db.cursor() as cur:
        cur.execute("SELECT id, session_date, notes FROM body_photo_sessions ORDER BY session_date DESC LIMIT %s",
                    (limit,))
        sessions = cur.fetchall()
        ids = [s["id"] for s in sessions]
        photos = []
        if ids:
            cur.execute("SELECT * FROM body_photos WHERE session_id = ANY(%s) ORDER BY id", (ids,))
            photos = cur.fetchall()
    by: Dict[int, list] = {}
    for p in photos:
        by.setdefault(p["session_id"], []).append(_photo_json(p))
    out = []
    for s in sessions:
        ps = sorted(by.get(s["id"], []), key=lambda x: POSES.index(x["pose"]))
        have = {p["pose"] for p in ps}
        out.append({"id": s["id"], "session_date": s["session_date"].isoformat(), "notes": s["notes"],
                    "photos": ps, "required_count": sum(1 for p in REQUIRED_POSES if p in have),
                    "required_total": len(REQUIRED_POSES)})
    return {"sessions": out, "poses": POSES, "required_poses": REQUIRED_POSES}


@router.get("/body/photo/{photo_id}")
def body_photo(photo_id: int, size: str = Query("thumb", pattern="^(thumb|full)$")):
    with db.cursor() as cur:
        cur.execute("SELECT path FROM body_photos WHERE id = %s", (photo_id,))
        row = cur.fetchone()
    if not row:
        raise _nf("photo")
    path = images.thumb_path(row["path"]) if size == "thumb" else images.full_path(row["path"])
    if not path.exists():
        raise _nf("photo file")
    return FileResponse(path, headers={"Cache-Control": "private, max-age=86400"})


@router.delete("/body/photo/{photo_id}")
def delete_body_photo(photo_id: int):
    with db.cursor() as cur:
        cur.execute("DELETE FROM body_photos WHERE id = %s RETURNING path, session_id", (photo_id,))
        row = cur.fetchone()
        if not row:
            raise _nf("photo")
        cur.execute("DELETE FROM body_photo_sessions s WHERE s.id = %s AND s.notes IS NULL "
                    "AND NOT EXISTS (SELECT 1 FROM body_photos p WHERE p.session_id = s.id)", (row["session_id"],))
    _rm_files(row["path"])
    return {"deleted": photo_id}


# ---- measurements ----------------------------------------------------------------------------

class MeasurementIn(BaseModel):
    date: Optional[_dt.date] = None
    waist_navel_cm: Optional[float] = Field(default=None, gt=0, le=300)
    neck_cm: Optional[float] = Field(default=None, gt=0, le=300)
    chest_cm: Optional[float] = Field(default=None, gt=0, le=300)
    hips_cm: Optional[float] = Field(default=None, gt=0, le=300)
    arm_relaxed_cm: Optional[float] = Field(default=None, gt=0, le=300)
    arm_flexed_cm: Optional[float] = Field(default=None, gt=0, le=300)
    thigh_cm: Optional[float] = Field(default=None, gt=0, le=300)
    calf_cm: Optional[float] = Field(default=None, gt=0, le=300)
    notes: Optional[str] = Field(default=None, max_length=2000)


def _meas_json(r) -> Dict[str, Any]:
    return {"date": r["date"].isoformat(), **{k: r[k] for k in MEASURE_FIELDS}, "notes": r["notes"]}


@router.get("/body/measurements")
def get_measurements(limit: int = Query(200, ge=1, le=1000)):
    with db.cursor() as cur:
        cur.execute("SELECT * FROM body_measurements ORDER BY date DESC LIMIT %s", (limit,))
        rows = [_meas_json(r) for r in cur.fetchall()]
    return {"items": rows, "latest": rows[0] if rows else None, "fields": MEASURE_FIELDS}


@router.post("/body/measurements")
def save_measurements(body: MeasurementIn):
    """Upsert by date; only the fields present in the request change (send null to clear one)."""
    day = body.date or today_local()
    sent = {k: getattr(body, k) for k in MEASURE_FIELDS + ["notes"] if k in body.model_fields_set}
    if "notes" in sent and sent["notes"] is not None:
        sent["notes"] = sent["notes"].strip() or None
    with db.cursor() as cur:
        cols = list(sent)
        sql = f"INSERT INTO body_measurements (date{''.join(', ' + c for c in cols)}) VALUES (%s{', %s' * len(cols)})"
        if cols:
            sql += " ON CONFLICT (date) DO UPDATE SET " + ", ".join(f"{c} = EXCLUDED.{c}" for c in cols)
        else:
            sql += " ON CONFLICT (date) DO NOTHING"
        cur.execute(sql, [day] + [sent[c] for c in cols])
        cur.execute("SELECT * FROM body_measurements WHERE date = %s", (day,))
        return _meas_json(cur.fetchone())


# ---- coach intake ----------------------------------------------------------------------------

class IntakeIn(BaseModel):
    answers: Dict[str, Optional[str]]


def _intake_json(answers: Dict[str, Any], updated_at) -> Dict[str, Any]:
    n = sum(1 for k in INTAKE_KEYS if str(answers.get(k) or "").strip())
    return {"answers": answers, "updated_at": updated_at.isoformat() if updated_at else None,
            "answered": n, "total": len(INTAKE_KEYS), "percent": round(100 * n / len(INTAKE_KEYS)),
            "keys": INTAKE_KEYS}


def _read_intake(cur) -> Dict[str, Any]:
    cur.execute("SELECT answers, updated_at FROM coach_intake WHERE id = 1")
    r = cur.fetchone()
    return _intake_json(dict(r["answers"]) if r else {}, r["updated_at"] if r else None)


@router.get("/coach/intake")
def get_intake():
    with db.cursor() as cur:
        return _read_intake(cur)


@router.put("/coach/intake")
def put_intake(body: IntakeIn):
    """Partial save: the given keys are merged into the stored answers; an empty/null value clears that key."""
    unknown = [k for k in body.answers if k not in INTAKE_KEYS]
    if unknown:
        raise HTTPException(400, f"unknown intake key {unknown[0]!r}")
    for k, v in body.answers.items():
        if v is not None and len(v) > INTAKE_MAX_LEN:
            raise HTTPException(413, f"answer {k!r} is too long (max {INTAKE_MAX_LEN} characters)")
    with db.cursor() as cur:
        cur.execute("INSERT INTO coach_intake (id) VALUES (1) ON CONFLICT (id) DO NOTHING")
        cur.execute("SELECT answers FROM coach_intake WHERE id = 1 FOR UPDATE")
        merged = dict(cur.fetchone()["answers"])
        for k, v in body.answers.items():
            v = (v or "").strip()
            if v:
                merged[k] = v
            else:
                merged.pop(k, None)
        cur.execute("UPDATE coach_intake SET answers = %s::jsonb, updated_at = NOW() WHERE id = 1 "
                    "RETURNING answers, updated_at", (json.dumps(merged, ensure_ascii=False),))
        r = cur.fetchone()
    return _intake_json(dict(r["answers"]), r["updated_at"])


# ---- fitness tests ---------------------------------------------------------------------------

class FitnessTestIn(BaseModel):
    date: Optional[_dt.date] = None
    test_key: str
    value: float = Field(ge=0, le=1_000_000)
    unit: Optional[str] = Field(default=None, max_length=20)
    reps: Optional[int] = Field(default=None, ge=1, le=1000)
    notes: Optional[str] = Field(default=None, max_length=2000)


def epley_1rm(weight: Optional[float], reps: Optional[int], unit: Optional[str]) -> Optional[float]:
    """Epley estimate: w * (1 + reps/30); only for kg entries with 2-12 reps (reps=1 is the 1RM itself)."""
    if weight is None or not reps or (unit or "kg") != "kg" or reps > 12:
        return None
    return round(weight * (1 + reps / 30.0), 1) if reps > 1 else round(float(weight), 1)


def _test_json(r) -> Dict[str, Any]:
    return {"id": r["id"], "date": r["date"].isoformat(), "test_key": r["test_key"], "value": r["value"],
            "unit": r["unit"], "reps": r["reps"], "notes": r["notes"],
            "est_1rm": epley_1rm(r["value"], r["reps"], r["unit"])}


def _tests_summary(cur) -> Dict[str, Any]:
    cur.execute("SELECT DISTINCT test_key FROM fitness_tests")
    done = {r["test_key"] for r in cur.fetchall()}
    recorded = [k for k in PLANNED_KEYS if k in done]
    return {"recorded": len(recorded), "planned": len(PLANNED_KEYS),
            "remaining": [k for k in PLANNED_KEYS if k not in done]}


@router.get("/fitness-tests")
def get_fitness_tests(test_key: Optional[str] = None, limit: int = Query(500, ge=1, le=2000)):
    with db.cursor() as cur:
        if test_key:
            cur.execute("SELECT * FROM fitness_tests WHERE test_key = %s ORDER BY date DESC, id DESC LIMIT %s",
                        (test_key, limit))
        else:
            cur.execute("SELECT * FROM fitness_tests ORDER BY date DESC, id DESC LIMIT %s", (limit,))
        items = [_test_json(r) for r in cur.fetchall()]
        summary = _tests_summary(cur)
    return {"items": items, "catalogue": TEST_CATALOGUE, "sessions": TEST_SESSIONS, "protocol": TEST_PROTOCOL,
            **summary}


@router.post("/fitness-tests")
def add_fitness_test(body: FitnessTestIn):
    spec = _TEST_BY_KEY.get(body.test_key)
    if not spec:
        raise HTTPException(400, f"unknown test_key {body.test_key!r}")
    day = body.date or today_local()
    unit = (body.unit or "").strip() or spec["unit"]
    with db.cursor() as cur:
        cur.execute("INSERT INTO fitness_tests (date, test_key, value, unit, reps, notes) "
                    "VALUES (%s,%s,%s,%s,%s,%s) RETURNING *",
                    (day, body.test_key, body.value, unit, body.reps, (body.notes or "").strip() or None))
        return _test_json(cur.fetchone())


@router.delete("/fitness-tests/{test_id}")
def delete_fitness_test(test_id: int):
    with db.cursor() as cur:
        cur.execute("DELETE FROM fitness_tests WHERE id = %s", (test_id,))
        if not cur.rowcount:
            raise _nf("test result")
    return {"deleted": test_id}


# ---- status ----------------------------------------------------------------------------------

@router.get("/onboarding/status")
def onboarding_status():
    today = today_local()
    with db.cursor() as cur:
        cur.execute("SELECT id, session_date FROM body_photo_sessions ORDER BY session_date DESC LIMIT 1")
        s = cur.fetchone()
        count, today_count = 0, 0
        if s:
            cur.execute("SELECT COUNT(DISTINCT pose) AS n FROM body_photos WHERE session_id = %s AND pose = ANY(%s)",
                        (s["id"], REQUIRED_POSES))
            count = int(cur.fetchone()["n"])
            if s["session_date"] == today:
                today_count = count
        cur.execute("SELECT MAX(date) AS d FROM body_measurements")
        meas = cur.fetchone()["d"]
        try:
            cur.execute("SELECT date, weight_kg FROM daily_metrics WHERE weight_kg IS NOT NULL "
                        "ORDER BY date DESC LIMIT 1")
            w = cur.fetchone()
        except Exception:  # daily_metrics missing (fresh DB): treat as "no weight yet"
            cur.connection.rollback()
            w = None
        intake = _read_intake(cur)
        tests = _tests_summary(cur)
    wdate = w["date"] if w else None
    weight_next = next_due(wdate, WEIGHT_EVERY_DAYS)
    photos_next = next_due(s["session_date"] if s and count >= len(REQUIRED_POSES) else None, PHOTOS_EVERY_DAYS)
    if s and count < len(REQUIRED_POSES):
        photos_next = s["session_date"]  # an unfinished session is still due
    meas_next = next_due(meas, MEASURE_EVERY_DAYS)
    items = {
        "photos": {"done": not due_by_tomorrow(photos_next, today), "count": count, "required": len(REQUIRED_POSES),
                   "session_date": s["session_date"].isoformat() if s else None, "today_count": today_count,
                   "next_date": photos_next.isoformat() if photos_next else None, "every_days": PHOTOS_EVERY_DAYS},
        "measurements": {"done": not due_by_tomorrow(meas_next, today),
                         "latest_date": meas.isoformat() if meas else None,
                         "next_date": meas_next.isoformat() if meas_next else None,
                         "every_days": MEASURE_EVERY_DAYS},
        "weight": {"done": not due_by_tomorrow(weight_next, today), "latest_date": wdate.isoformat() if wdate else None,
                   "weight_kg": w["weight_kg"] if w else None,
                   "next_date": weight_next.isoformat() if weight_next else None, "every_days": WEIGHT_EVERY_DAYS},
        "intake": {"done": intake["percent"] >= INTAKE_DONE_PCT, "percent": intake["percent"],
                   "answered": intake["answered"], "total": intake["total"]},
        "tests": {"done": tests["recorded"] >= tests["planned"], "recorded": tests["recorded"],
                  "planned": tests["planned"]},
    }
    pending = [k for k, v in items.items() if not v["done"]]
    return {**items, "today": today.isoformat(), "pending": pending, "all_done": not pending,
            "banner_pending": [k for k in pending if k != "tests"]}
