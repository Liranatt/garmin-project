"""Exact plans for the first test sessions: what to do set by set and what to record, so the owner never walks into
the gym without knowing the next step.

Every test item gets ``steps`` (warm-up sets, attempts, decision rules), ``log`` (what to type on the site),
and for weighted tests a personal ``summary`` / ``expect`` / ``basis`` computed from the owner's own history:
the best Epley estimate among the last few sessions of that exercise (logged sets win, see
``strength_sets_truth``), or the last result of the same test. Without history the plan falls back to the
generic rep-max protocol. Nothing personal lives in this file; the numbers come from the database at request time.

Served by ``GET /api/v1/workouts/test-plans``.
"""
from __future__ import annotations

import datetime as _dt
import math
from typing import Any, Dict, List, Optional, Tuple

from .workout_schema import exists_here, sets_view

BAR_KG = 20.0
PLATES = (20.0, 10.0, 5.0, 2.5, 1.25)  # per side, the plates every gym has
FRESH_DAYS = 90                       # sets this recent describe today's strength
HISTORY_DAYS = 180                    # older ones only when nothing is fresh, and read more cautiously
RECENT_SESSIONS = 4                   # the estimate uses the best of the latest few sessions of the exercise
# Logged working sets are rarely taken to failure: a fresh set counts as if one more rep was left in it. Older sets,
# added-weight sets (the body dominates the load) and past test results (true max efforts) get no such bonus.
RIR_BONUS = 1
KG = 'ק"ג'

# Weighted rep-max tests: target reps, how the load is made, the step between attempts and the history names.
# kind: barbell (bar + plates per side), dumbbell (two dumbbells, logged as their total), cable / machine (one
# number), added (weight added to the body: belt or dumbbell between the legs; history includes body-weight sets).
KG_TESTS: Dict[str, Dict[str, Any]] = {
    "weighted_pullup_5rm": {"reps": 5, "kind": "added", "step": 2.5,
                            "names": ["weighted_pull_up", "weighted_wide_grip_pull_up", "weighted_chin_up"],
                            "bw_names": ["pull_up", "wide_grip_pull_up", "neutral_grip_pull_up", "chin_up"]},
    "row_8rm": {"reps": 8, "kind": "machine", "step": 2.5, "names": ["t_bar_row"]},
    "squat_5rm": {"reps": 5, "kind": "barbell", "step": 2.5, "names": ["barbell_back_squat", "squat", "barbell_squat"]},
    "rdl_5rm": {"reps": 5, "kind": "barbell", "step": 2.5, "names": ["romanian_deadlift", "straight_leg_deadlift"]},
    "bench_3_5rm": {"reps": 5, "kind": "barbell", "step": 2.5, "names": ["barbell_bench_press", "bench_press"]},
    "incline_db_8rm": {"reps": 8, "kind": "dumbbell", "step": 5.0,
                       "names": ["incline_dumbbell_bench_press", "neutral_grip_dumbbell_incline_bench_press"]},
    "weighted_dips_5rm": {"reps": 5, "kind": "added", "step": 2.5, "names": ["weighted_dip"],
                          "bw_names": ["body_weight_dip", "ring_dip", "dip"]},
    "ohp_5rm": {"reps": 5, "kind": "barbell", "step": 2.5, "names": ["overhead_barbell_press"]},
    "hammer_curl_8rm": {"reps": 8, "kind": "dumbbell", "step": 5.0, "names": ["dumbbell_hammer_curl"]},
    "pressdown_10rm": {"reps": 10, "kind": "cable", "step": 5.0, "names": ["triceps_pressdown"]},
}

# Max-reps tests done with a weight the owner picks once and keeps for every retest: a weight for about 12-15 reps.
LOAD_TESTS: Dict[str, Dict[str, Any]] = {
    "lateral_raise_max": {"names": ["lateral_raise", "dumbbell_lateral_raise"], "default": 10.0,
                          "end": "הסט נגמר כשאתה כבר לא מגיע לגובה הכתף בלי תנופה או בלי להתנדנד."},
    "bulgarian_max_left": {"names": ["dumbbell_bulgarian_split_squat"], "default": 20.0,
                           "end": "הסט נגמר כשאתה לא מצליח לעלות בטכניקה טובה: ברך קדמית יציבה, בלי דחיפה "
                                  "מהרגל האחורית."},
    "bulgarian_max_right": {"names": ["dumbbell_bulgarian_split_squat"], "default": 20.0,
                            "end": "הסט נגמר כשאתה לא מצליח לעלות בטכניקה טובה: ברך קדמית יציבה, בלי דחיפה "
                                   "מהרגל האחורית."},
}

# Body-weight max-reps tests: the best working set in the history is shown as a reference.
BW_TESTS: Dict[str, List[str]] = {
    "pullups_max": ["pull_up"],
    "dips_max_reps": ["body_weight_dip", "ring_dip"],
    "pushups_max": ["push_up"],
    "ring_row_max": ["ring_row"],
}

SAFETY = {
    "ohp_5rm": "אין כאן מתקן שתופס את המוט: אם החזרה הבאה לא בטוחה, לא מנסים אותה. בלי דחיפה מהרגליים.",
    "bench_3_5rm": "עם שומר, או במתקן עם מוטות ביטחון בגובה החזה. בלי שומר: עוצרים חזרה אחת לפני כשל.",
    "squat_5rm": "במתקן סקוואט עם מוטות ביטחון קצת מתחת לעומק שלך. עומק: הירך לפחות במקביל לרצפה.",
    "rdl_5rm": "ברכיים רכות, המוט צמוד לרגליים, גב ניטרלי. יורדים עד שהגב מתחיל להתעגל, לא יותר.",
    "row_8rm": "גב ניטרלי, בלי לזרוק עם הגוף. כתוב בהערה איזה מכשיר (T-bar או מוט), ובבדיקה החוזרת אותו אחד.",
    "pressdown_10rm": "מרפקים צמודים לגוף. כתוב בהערה איזה כבל ואיזו ידית (חבל או מוט), ובבדיקה החוזרת אותם.",
    "hammer_curl_8rm": "מרפקים צמודים לגוף, בלי תנופה.",
    "incline_db_8rm": "ספסל ב-30 מעלות, ובבדיקה החוזרת אותה זווית.",
    "weighted_pullup_5rm": "תלייה מלאה בידיים ישרות, סנטר מעל המוט בכל חזרה, בלי תנופה.",
    "weighted_dips_5rm": "על מקבילים קבועים (לא טבעות). יורדים עד שהכתף בגובה המרפק.",
}

STRENGTH_LOGGING = [
    "כל ניסיון הוא סט נפרד: מרימים, מניחים, נחים. סטי חימום לא נרשמים.",
    "בכל תרגיל, בשורה \"ניסיון 1\", כותבים משקל וחזרות. לניסיון הבא לוחצים \"+ ניסיון\".",
    "משקולות יד: סכום שתיהן (2×15 = 30). במתח ובמקבילים עם משקל: רק המשקל שהוספת, בלי משקל הגוף.",
    "בהערה של הניסיון: כמה חזרות היו נשארות לך (למשל \"נשארה 1\"), ואיזה מכשיר או ידית כשזה כבל או מכונה.",
    "בבדיקות זמן ובמקסימום חזרות יש ניסיון אחד (בשיווי משקל ובקרסול עד 3, כל אחד בשורה משלו).",
    "בסוף כל תרגיל לוחצים על העיגול. האתר שומר את הניסיון הכי טוב.",
    "רשמת בשעון ולא כאן? אחרי הסנכרון הסטים מהשעון נכנסים לבד, לפי התרגילים והסדר שכאן (בלי סטי החימום). "
    "מה שהיה שונה מתקנים כאן.",
    "אחרי האימון ממלאים את הדיבריף.",
]

SESSION_INTRO: Dict[str, List[str]] = {
    "back": [
        "חימום: 5 דק' חתירה או אופניים, 2×10 band pull-apart, 2×8 משיכות שכמות על המוט, 2 סטים קלים של 3 מתח.",
        "מתח מקסימום חזרות, 4 דק' מנוחה, מתח עם משקל, חתירה, (רשות) חתירה בטבעות, ובסוף תלייה.",
        "מנוחה של 3–4 דק' בין ניסיונות כבדים.",
        "בערך 50 דק'. זה אימון מדידה: לא מוסיפים סטים כדי שירגיש אימון.",
    ],
    "legs": [
        "חימום: 5 דק' אופניים, 10 סקוואטים, 10 לאנג'ים לכל רגל, 10 נדנודי קרסול לכל צד.",
        "קודם הבדיקות הקלות: שיווי משקל, קרסול, סקוואט עמוק וקפיצות צד.",
        "אחר כך ההרמות הכבדות: סקוואט ואז דדליפט רומני. ובסוף בולגרי (שמאל ואז ימין) וישיבה על הקיר.",
        "מנוחה של 3–4 דק' בין ניסיונות בסקוואט ובדדליפט, 2–3 דק' לפני כל סט מקסימום.",
        "בערך 60 דק'. זה אימון מדידה: לא מוסיפים סטים כדי שירגיש אימון.",
    ],
    "chest": [
        "חימום: 5 דק' כללי, 2×10 סיבובי כתפיים עם גומייה, 10 שכיבות סמיכה קלות.",
        "לחיצת חזה, לחיצה בשיפוע, מקבילים עם משקל, מקבילים בלי משקל, שכיבות סמיכה, ובסוף פלאנק.",
        "מנוחה של 3–4 דק' בין ניסיונות כבדים, 3 דק' לפני כל סט מקסימום.",
        "בערך 50 דק'. זה אימון מדידה: לא מוסיפים סטים כדי שירגיש אימון.",
    ],
    "arms": [
        "חימום: 5 דק' כללי, 2×10 wall slides (גב לקיר, מחליקים ידיים למעלה ולמטה), 2×10 band pull-apart.",
        "לחיצת כתפיים, הרחקת כתפיים, פטישים, ופשיטה בכבל.",
        "מנוחה של 3–4 דק' בין ניסיונות כבדים.",
        "בערך 50 דק'. זה אימון מדידה: לא מוסיפים סטים כדי שירגיש אימון.",
    ],
    "running": [
        "חימום, 5 ק\"מ על זמן, (רשות) ספרינטים בעלייה, שחרור.",
        "בשעון: פעילות ריצה אחת. לוחצים Lap בתחילת ה-5 ק\"מ ובסופו, כדי שיהיה לו סיכום משלו.",
        "לא אחרי אימון רגליים. בערך 45 דק', עם הספרינטים בערך שעה.",
    ],
    "swimming": [
        "חימום, 400 מ' חתירה על זמן, (רשות) 50 מ' בכל סגנון, שחרור.",
        "לפני שנכנסים: בשעון, בפעילות שחייה בבריכה, לוודא שאורך הבריכה מוגדר נכון.",
        "בערך 45 דק'.",
    ],
    "mobility": [
        "אחרי חימום קצר (5 דק' הליכה או אופניים), לא בגוף קר.",
        "בערך 10 דק'.",
    ],
}

ENDURANCE_LOGGING = {
    "running": [
        "ריצת 5 ק\"מ: הזמן של ה-Lap בדקות:שניות (למשל 24:05), לא הזמן של כל הפעילות.",
        "דופק ממוצע ודופק מקסימלי: מסיכום אותו Lap.",
        "ספרינטים (רשות): הדופק הכי גבוה שהגעת אליו.",
        "בסוף לוחצים על העיגול בכל פריט, ואחרי האימון ממלאים את הדיבריף.",
    ],
    "swimming": [
        "כל זמן בדקות:שניות (למשל 7:30, או 0:42 ל-50 מ').",
        "בסוף לוחצים על העיגול בכל פריט, ואחרי האימון ממלאים את הדיבריף.",
    ],
    "mobility": [
        "3 ניסיונות, כל אחד בשורת ניסיון משלו (\"+ ניסיון\"). האתר לוקח את הטוב.",
        "לא הגעת לבוהן? רושמים במינוס, למשל -5.",
    ],
}


def _step(kind: str, text: str) -> Dict[str, str]:
    return {"kind": kind, "text": text}


def _plan(steps: List[Dict[str, str]], log: str, summary: Optional[str] = None, expect: Optional[str] = None,
          basis: Optional[str] = None, load: bool = False, kg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """``kg`` = the numbers behind the text, for code that reads the plan (``watch_fill``): {"kind": barbell |
    dumbbell | cable | machine | added | load | bodyweight, "attempts": [a1, a2, a3] or None, "load": kg or None}."""
    return {"summary": summary, "steps": steps, "log": log, "expect": expect, "basis": basis, "load": load,
            "kg": kg}


# Fixed plans for the tests that need no personal numbers.
STATIC: Dict[str, Dict[str, Any]] = {
    "dead_hang_max": _plan([
        _step("info", "בסוף האימון. אחיזה רגילה ברוחב הכתפיים, כתפיים פעילות (לא צמודות לאוזניים)."),
        _step("attempt", "ניסיון אחד: הסטופר מתחיל כשהרגליים עוזבות את הרצפה, ונעצר כשהידיים עוזבות את המוט."),
    ], "שניות."),
    "balance_eyes_closed_left": _plan([
        _step("info", "בכל בדיקה חוזרת אותו דבר: יחף או עם נעליים. כתוב בהערה מה."),
        _step("attempt", "עומדים על רגל שמאל, ידיים על המותניים, עוצמים עיניים ומתחילים סטופר."),
        _step("rule", "נגמר כשהרגל השנייה נוגעת ברצפה, כשהידיים עוזבות את המותניים או כשהרגל שעומדת זזה. "
                      "הגעת ל-60 שניות? עוצרים."),
        _step("info", "3 ניסיונות, כל אחד בשורת ניסיון משלו. האתר לוקח את הטוב."),
    ], "שניות, כל ניסיון בשורה משלו."),
    "balance_eyes_closed_right": _plan([
        _step("attempt", "כמו בשמאל, על רגל ימין."),
        _step("info", "3 ניסיונות, כל אחד בשורת ניסיון משלו."),
    ], "שניות, כל ניסיון בשורה משלו."),
    "ankle_knee_wall_left": _plan([
        _step("info", "יחף, כף רגל שמאל ישרה מול הקיר."),
        _step("attempt", "מקדמים את הברך עד שהיא נוגעת בקיר, והעקב נשאר על הרצפה. מרחיקים את כף הרגל מהקיר "
                         "עד המרחק הגדול ביותר שבו זה עדיין עובד."),
        _step("info", "מודדים בסרט מדידה את המרחק מהבוהן הגדולה לקיר. 3 ניסיונות, כל אחד בשורה משלו."),
    ], "ס\"מ, כל ניסיון בשורה משלו."),
    "ankle_knee_wall_right": _plan([
        _step("attempt", "כמו בשמאל, עם כף רגל ימין."),
        _step("info", "3 ניסיונות, כל אחד בשורה משלו."),
    ], "ס\"מ, כל ניסיון בשורה משלו."),
    "deep_squat_hold": _plan([
        _step("attempt", "רגליים ברוחב הכתפיים, יורדים לסקוואט הכי עמוק שאפשר עם עקבים על הרצפה וגב זקוף, "
                         "ומתחילים סטופר."),
        _step("rule", "נגמר כשהעקבים עולים או כשקמים. הגעת ל-2 דקות? עוצרים."),
    ], "שניות."),
    "lateral_bounds_30s": _plan([
        _step("warmup", "2–3 קפיצות היכרות לכל צד."),
        _step("attempt", "סטופר של 30 שניות: קופצים לצד מרגל לרגל, נוחתים יציב על רגל אחת. סופרים כל נחיתה."),
        _step("rule", "נחיתה לא יציבה (רגל שנייה נוגעת) לא נספרת."),
    ], "מספר הנחיתות ב-30 שניות."),
    "wall_sit_max": _plan([
        _step("info", "בסוף האימון."),
        _step("attempt", "גב צמוד לקיר, ירכיים מקבילות לרצפה, ברכיים ב-90 מעלות, ידיים לא על הרגליים. "
                         "מתחילים סטופר."),
        _step("rule", "נגמר כשקמים או כשהירכיים עולות מעל המקביל."),
    ], "שניות."),
    "plank_max": _plan([
        _step("info", "בסוף האימון."),
        _step("attempt", "על האמות, מרפקים מתחת לכתפיים, גוף ישר מהראש עד העקבים. מתחילים סטופר."),
        _step("rule", "נגמר כשהאגן יורד או עולה ולא חוזר מיד."),
    ], "שניות."),
    "run_5k_avg_hr": _plan([], "הדופק הממוצע מסיכום ה-Lap של ה-5 ק\"מ, לא של כל הפעילות."),
    "run_5k_max_hr": _plan([], "הדופק המקסימלי מסיכום ה-Lap של ה-5 ק\"מ."),
    "hill_sprints_peak_hr": _plan([
        _step("info", "רשות: רק אם יש עלייה קרובה והרגליים בסדר אחרי ה-5 ק\"מ."),
        _step("warmup", "5–8 דק' ריצה קלה אחרי ה-5 ק\"מ."),
        _step("attempt", "6 ספרינטים של 30 שניות במעלה העלייה, מהר אבל בטכניקה טובה."),
        _step("rule", "חוזרים למטה בהליכה, 1.5–2 דק' בין ספרינט לספרינט."),
        _step("info", "אחר כך 5–10 דק' שחרור."),
    ], "הדופק הכי גבוה שהגעת אליו בספרינטים, מהשעון.",
        basis="המטרה: דופק מקסימלי אמיתי, כדי שאזורי הדופק יהיו מדויקים."),
    "swim_400_free": _plan([
        _step("warmup", "200 מ' שחייה קלה בכל הסגנונות."),
        _step("warmup", "4×25 מ' חתירה, כל אחד מהיר מהקודם, 20 שניות מנוחה ביניהם. אחר כך 2–3 דק' מנוחה."),
        _step("attempt", "400 מ' חתירה על זמן, בקצב אחיד: 100 המטרים הראשונים בשליטה, לא בספרינט."),
        _step("info", "Lap בתחילה ובסוף, או עוצרים את השעון בנגיעה בקיר."),
    ], "הזמן בדקות:שניות, למשל 7:30."),
    "swim_50_free": _plan([
        _step("info", "5 דק' שחייה קלה אחרי ה-400."),
        _step("attempt", "50 מ' חתירה מהר, בדחיפה מהקיר (לא קפיצה מהמקפצה)."),
        _step("rule", "3 דק' מנוחה לפני הסגנון הבא."),
    ], "הזמן בדקות:שניות, למשל 0:38."),
    "swim_50_back": _plan([
        _step("attempt", "50 מ' גב מהר, בדחיפה מהקיר."),
        _step("rule", "3 דק' מנוחה לפני הסגנון הבא."),
    ], "הזמן בדקות:שניות."),
    "swim_50_breast": _plan([
        _step("attempt", "50 מ' חזה מהר, בדחיפה מהקיר."),
        _step("rule", "3 דק' מנוחה לפני הסגנון הבא."),
    ], "הזמן בדקות:שניות."),
    "swim_50_fly": _plan([
        _step("info", "רק אם יש לך טכניקה בפרפר. אחרת מדלגים."),
        _step("attempt", "50 מ' פרפר מהר, בדחיפה מהקיר."),
    ], "הזמן בדקות:שניות."),
    "sit_and_reach": _plan([
        _step("info", "יחף. יושבים על הרצפה, רגליים ישרות וצמודות, כפות הרגליים צמודות לקופסה או למדרגה."),
        _step("attempt", "מושיטים ידיים אחת על השנייה קדימה, לאט ובלי קפיצות, ומחזיקים 2 שניות."),
        _step("info", "מודדים מהבוהן: מעבר לבוהן זה פלוס, לא מגיע זה מינוס. 3 ניסיונות."),
    ], "ס\"מ, ובמינוס אם לא הגעת לבוהן. כל ניסיון בשורה משלו."),
}

BW_STEPS: Dict[str, Tuple[List[Dict[str, str]], str]] = {
    "pullups_max": ([
        _step("warmup", "אחרי 2 הסטים הקלים של 3 מתח מהחימום, 3 דק' מנוחה."),
        _step("attempt", "סט אחד: תלייה מלאה בידיים ישרות, סנטר מעל המוט בכל חזרה, בלי תנופה ובלי בעיטות."),
        _step("rule", "נגמר כשהסנטר כבר לא עובר את המוט. חזרה חלקית לא נספרת."),
    ], "חזרות שלמות בלבד."),
    "dips_max_reps": ([
        _step("info", "4 דק' אחרי המקבילים עם משקל."),
        _step("attempt", "סט אחד בלי משקל: יורדים עד שהכתף בגובה המרפק, עולים עד ידיים ישרות."),
        _step("rule", "נגמר כשאתה לא מצליח לעלות עד הסוף."),
    ], "חזרות שלמות בלבד."),
    "pushups_max": ([
        _step("info", "3 דק' מנוחה לפני."),
        _step("attempt", "ידיים ברוחב הכתפיים, גוף ישר. בכל חזרה החזה יורד עד גובה אגרוף מהרצפה, והידיים "
                         "מתיישרות למעלה."),
        _step("rule", "מותר לנוח למעלה בידיים ישרות, בלי לרדת על הברכיים. נגמר כשהגוף נשבר או כשאי אפשר לעלות."),
    ], "חזרות שלמות בלבד."),
    "ring_row_max": ([
        _step("info", "רשות: רק אם יש טבעות."),
        _step("attempt", "רגליים על הרצפה, גוף ישר כמו פלאנק, מושכים עד שהחזה מגיע לטבעות."),
        _step("rule", "נגמר כשהגוף נשבר או שהחזה לא מגיע לטבעות. כתוב בהערה כמה רחוק היו הרגליים, "
                      "כדי שהבדיקה החוזרת תהיה באותה זווית."),
    ], "חזרות שלמות בלבד."),
}


# ---------------------------------------------------------------------------------------------- numbers + labels

def epley(weight: float, reps: int) -> float:
    return weight * (1 + reps / 30.0) if reps > 1 else float(weight)


def rep_max(e1rm: float, reps: int) -> float:
    """The weight for exactly ``reps`` reps from an estimated 1RM (inverse Epley)."""
    return e1rm / (1 + reps / 30.0) if reps > 1 else e1rm


def round_to(x: float, step: float, mode: str = "nearest") -> float:
    q = x / step
    n = math.floor(q + 1e-9) if mode == "floor" else math.floor(q + 0.5)
    return round(n * step, 2)


def num(x: float) -> str:
    return f"{x:g}"


def plates_per_side(total: float) -> str:
    side, out = round((total - BAR_KG) / 2, 3), []
    for p in PLATES:
        while side >= p - 1e-9:
            out.append(num(p))
            side = round(side - p, 3)
    return " + ".join(out)


def load_label(kind: str, w: float) -> str:
    if kind == "barbell":
        if w <= BAR_KG:
            return f"מוט ריק ({num(BAR_KG)} {KG})"
        return f"{num(w)} {KG} (בכל צד: {plates_per_side(w)})"
    if kind == "dumbbell":
        return f"2×{num(w / 2)} {KG} (סה\"כ {num(w)})"
    if kind == "added":
        return "משקל גוף" if w <= 0 else f"+{num(w)} {KG} בחגורה"
    return f"{num(w)} {KG}"


def short_label(kind: str, w: float) -> str:
    if kind == "dumbbell":
        return f"2×{num(w / 2)}"
    if kind == "added":
        return "משקל גוף" if w <= 0 else f"+{num(w)}"
    return num(w)


def dm(d: _dt.date) -> str:
    return f"{d.day}.{d.month}"


def attempts(target: float, step: float) -> Tuple[float, float, float]:
    """Attempt 1 one step under the estimate (a set that should go), attempt 2 the estimate, attempt 3 one step
    over it."""
    return max(target - step, 0.0), target, target + step


def ramp(kind: str, target: float, first: float, step: float) -> List[Tuple[float, int]]:
    """Warm-up sets (weight, reps) climbing to attempt 1, after the rep-max protocol: bar, then about 60/75/85%."""
    if kind == "added":
        return []
    out: List[Tuple[float, int]] = []
    if kind == "barbell":
        out.append((BAR_KG, 10))
        plan = ((0.6, 5, "nearest"), (0.75, 3, "nearest"), (0.85, 1, "floor"))
    else:
        plan = ((0.5, 8, "floor"), (0.75, 3, "floor"))
    for pct, reps, mode in plan:
        w = round_to(target * pct, step, mode)
        if w <= 0 or w >= first or (out and w <= out[-1][0]):
            continue
        out.append((w, reps))
    return out


# ------------------------------------------------------------------------------------------------------- history

def _sets(cur, names: List[str], since: _dt.date, before: _dt.date) -> List[Dict[str, Any]]:
    """Working sets of these exercises from ``since`` up to the day before ``before`` (the plan of a test day
    does not change once that day's workout is in)."""
    if not exists_here(cur, "activities"):
        return []
    try:
        view = sets_view(cur)
        cur.execute(
            f"SELECT a.date AS date, s.weight_kg AS weight_kg, s.reps AS reps FROM {view} s "
            "JOIN activities a USING (activity_id) "
            "WHERE s.exercise = ANY(%s) AND NOT COALESCE(s.is_warmup, FALSE) AND s.reps BETWEEN 1 AND 30 "
            "AND a.date >= %s AND a.date < %s ORDER BY a.date DESC", (names, since, before))
        return [dict(r) for r in cur.fetchall()]
    except Exception:  # a schema without the strength views: no history, generic plan
        cur.connection.rollback()
        return []


def _recent(rows: List[Dict[str, Any]], n: int = RECENT_SESSIONS) -> List[Dict[str, Any]]:
    dates = sorted({r["date"] for r in rows}, reverse=True)[:n]
    return [r for r in rows if r["date"] in dates]


def _last_test(cur, key: str, before: _dt.date) -> Optional[Dict[str, Any]]:
    """The latest earlier result of this test (a test day's own result does not change that day's plan)."""
    if not exists_here(cur, "fitness_tests"):
        return None
    cur.execute("SELECT date, value, reps FROM fitness_tests WHERE test_key = %s AND date < %s "
                "ORDER BY date DESC, id DESC LIMIT 1", (key, before))
    r = cur.fetchone()
    return dict(r) if r else None


def body_weight(cur, today: _dt.date) -> Optional[float]:
    if not exists_here(cur, "daily_metrics"):
        return None
    cur.execute("SELECT weight_kg FROM daily_metrics WHERE weight_kg IS NOT NULL AND date >= %s "
                "ORDER BY date DESC LIMIT 1", (today - _dt.timedelta(days=90),))
    r = cur.fetchone()
    return float(r["weight_kg"]) if r else None


def history(cur, names: List[str], today: _dt.date, bonus: int = RIR_BONUS) -> List[Dict[str, Any]]:
    """The latest sessions of these exercises: from the last 90 days with the reps-in-reserve bonus, else from the
    last 180 days without it."""
    fresh = _recent(_sets(cur, names, today - _dt.timedelta(days=FRESH_DAYS), today))
    if fresh:
        return [dict(r, bonus=bonus) for r in fresh]
    return [dict(r, bonus=0) for r in _recent(_sets(cur, names, today - _dt.timedelta(days=HISTORY_DAYS), today))]


def best_estimate(candidates: List[Dict[str, Any]], bw: Optional[float], added: bool, max_reps: int = 12):
    """(e1RM of the load the muscles move, the set it came from). For added-weight tests the load includes the body."""
    best = None
    for c in candidates:
        reps = c.get("reps")
        if not reps or reps > max_reps:
            continue
        reps = int(reps) + int(c.get("bonus") or 0)
        w = float(c.get("weight_kg") or 0)
        if added:
            if bw is None:
                continue
            load = bw + w
        elif w <= 0:
            continue
        else:
            load = w
        e = epley(load, int(reps))
        if best is None or e > best[0]:
            best = (e, c)
    return best


def kg_plan(key: str, cfg: Dict[str, Any], cur, today: _dt.date, bw: Optional[float]) -> Dict[str, Any]:
    reps, kind, step = cfg["reps"], cfg["kind"], cfg["step"]
    added = kind == "added"
    cands = history(cur, cfg["names"], today, bonus=0 if added else RIR_BONUS)
    if added and not cands:
        cands = [dict(r, weight_kg=0) for r in history(cur, cfg.get("bw_names", []), today, bonus=0)]
    last = _last_test(cur, key, today)
    if last and last.get("reps"):
        cands.append({"date": last["date"], "weight_kg": last["value"], "reps": last["reps"], "test": True})
    est = best_estimate(cands, bw, added)

    if kind == "dumbbell":
        log = "בכל ניסיון: המשקל (סכום שתי המשקולות, 2×15 = 30) והחזרות. בהערה: כמה חזרות היו נשארות."
    elif added:
        log = "בכל ניסיון: המשקל שהוספת לגוף (בלי משקל הגוף, 0 אם בלי משקל) והחזרות. בהערה: כמה היו נשארות."
    else:
        log = "בכל ניסיון: משקל וחזרות. בהערה: כמה חזרות היו נשארות."
    safety = [_step("info", SAFETY[key])] if key in SAFETY else []
    range_note = ([_step("info", "בבדיקה הזאת גם 3 או 4 חזרות בניסיון הכבד הן תוצאה טובה.")]
                  if key == "bench_3_5rm" else [])

    if est is None:
        start = "משקל שאתה בטוח שעובר " + str(reps + 3) + " חזרות"
        steps = [
            _step("info", "אין לי נתונים קודמים על התרגיל הזה, אז מתחילים בזהירות."),
            _step("warmup", "2–3 סטים קלים בעלייה הדרגתית, 3–5 חזרות כל אחד."),
            _step("attempt", f"ניסיון 1: {start}, × {reps} ברצף. מנוחה 3–4 דק'."),
            _step("rule", f"קל ונשארו 2+ חזרות → מוסיפים 2.5–5 {KG} לניסיון הבא. קשה אבל יצאו {reps} → "
                          f"סיימת. עד 3 ניסיונות."),
        ] + range_note + safety
        return _plan(steps, log, kg={"kind": kind, "attempts": None, "load": None})

    e1rm, src = est
    target_load = rep_max(e1rm, reps)
    target = round_to(target_load - bw if added else target_load, step)
    a1, a2, a3 = attempts(max(target, 0.0), step)
    steps = [_step("warmup", f"{load_label(kind, w)} × {r}") for w, r in ramp(kind, a2, a1, step)]
    if added:
        steps.append(_step("warmup", "סט קל: משקל גוף × 3."))
        if a1 / 2 >= step:
            steps.append(_step("warmup", f"{load_label(kind, round_to(a1 / 2, step, 'floor'))} × 2"))
    steps += [
        _step("attempt", f"ניסיון 1: {load_label(kind, a1)} × {reps} ברצף. מנוחה 3–4 דק'."),
        _step("rule", f"קל ונשארו 2+ חזרות → ניסיון 2. קשה אבל יצאו {reps} → סיימת, זו התוצאה. "
                      f"לא יצאו {reps} → רושמים כמה יצאו וסיימת."),
        _step("attempt", f"ניסיון 2: {load_label(kind, a2)} × {reps}. מנוחה 3–4 דק'."),
        _step("rule", "קל → ניסיון 3. אחרת סיימת."),
        _step("attempt", f"ניסיון 3: {load_label(kind, a3)} × {reps}, ובזה מסיימים בכל מקרה."),
        _step("info", f"עוצרים ב-{reps} גם כשאפשר יותר: את הכוח שומרים לניסיון הבא."),
    ] + range_note + safety
    arrow = " → ".join(short_label(kind, w) for w in (a1, a2, a3))
    summary = f"{arrow} {KG} × {reps}" if kind != "added" else f"{arrow} {KG} × {reps} (משקל נוסף)"
    w_src = float(src.get("weight_kg") or 0)
    src_txt = f"{short_label(kind, w_src)} × {src['reps']}"
    basis = (f"לפי הבדיקה הקודמת: {src_txt} ב-{dm(src['date'])}" if src.get("test")
             else f"לפי {src_txt} ב-{dm(src['date'])}")
    if added and bw:
        basis += f", במשקל גוף {num(round(bw, 1))} {KG}"
    return _plan(steps, log, summary=summary, expect=f"צפי: בערך {short_label(kind, a2)} × {reps}", basis=basis,
                 kg={"kind": kind, "attempts": [a1, a2, a3], "load": None})


def load_plan(key: str, cfg: Dict[str, Any], cur, today: _dt.date) -> Dict[str, Any]:
    # high-rep sets count here: they are what this weight range looks like
    est = best_estimate(history(cur, cfg["names"], today), None, False, max_reps=20)
    last = _last_test(cur, key, today)
    if key == "bulgarian_max_right":
        w, basis = None, None
    elif est:
        # a weight for about 12-15 reps (13.5 on the Epley curve), rounded down to a real dumbbell pair
        w = max(round_to(rep_max(est[0], 14), 5.0, "floor"), 5.0)
        basis = f"לפי {short_label('dumbbell', float(est[1]['weight_kg']))} × {est[1]['reps']} ב-{dm(est[1]['date'])}"
    else:
        w, basis = cfg["default"], None
    if last:
        basis = f"בבדיקה הקודמת: {num(last['value'])} חזרות ב-{dm(last['date'])}. אותו משקל כמו אז."
    steps: List[Dict[str, str]] = []
    if key == "bulgarian_max_right":
        steps += [_step("info", "2–3 דק' מנוחה אחרי השמאלית."),
                  _step("attempt", "סט אחד עם אותו משקל כמו בשמאל: כמה שיותר חזרות.")]
    else:
        if key == "bulgarian_max_left":
            steps.append(_step("info", "רגל אחורית על ספסל בגובה הברך. יורדים עד שהברך האחורית כמעט נוגעת ברצפה."))
        if w:
            steps.append(_step("warmup", f"סט חימום: {load_label('dumbbell', round_to(w * 0.6, 5.0, 'floor') or 5.0)}"
                                         f" × 8, קל. מנוחה 2 דק'."))
            steps.append(_step("attempt", f"סט אחד בלבד עם {load_label('dumbbell', w)}: כמה שיותר חזרות."))
        else:
            steps.append(_step("attempt", "סט אחד בלבד עם משקולות שאתה עושה איתן בדרך כלל 12–15 חזרות."))
    steps.append(_step("rule", cfg["end"]))
    steps.append(_step("info", "סט שני ייתן פחות חזרות, אז לא עושים. בבדיקה החוזרת: אותו משקל."))
    summary = (f"סט אחד עם {short_label('dumbbell', w)} {KG}, מקסימום חזרות" if w
               else "סט אחד, מקסימום חזרות, אותו משקל כמו בשמאל" if key == "bulgarian_max_right" else None)
    log = "חזרות שלמות, ובשדה המשקל: סכום שתי המשקולות (2×7.5 = 15)."
    return _plan(steps, log, summary=summary, basis=basis, load=True, kg={"kind": "load", "attempts": None, "load": w})


def bw_plan(key: str, names: List[str], cur, today: _dt.date) -> Dict[str, Any]:
    steps, log = BW_STEPS[key]
    rows = history(cur, names, today, bonus=0)
    rows = [r for r in rows if not r.get("weight_kg")]
    last = _last_test(cur, key, today)
    expect = None
    if last:
        expect = f"בבדיקה הקודמת: {num(last['value'])} חזרות ב-{dm(last['date'])}"
    elif rows:
        top = max(rows, key=lambda r: r["reps"])
        expect = f"באימונים: עד {top['reps']} חזרות בסט ({dm(top['date'])})"
    return _plan(list(steps), log, summary="סט אחד, מקסימום חזרות", expect=expect,
                 kg={"kind": "bodyweight", "attempts": None, "load": None})


def best_5k(cur, today: _dt.date) -> Optional[Dict[str, Any]]:
    if not exists_here(cur, "activities"):
        return None
    cur.execute("SELECT date, duration_sec * 5000.0 / distance_m AS t5k FROM activities "
                "WHERE activity_type ILIKE '%%run%%' AND distance_m BETWEEN 4900 AND 5600 AND duration_sec > 0 "
                "AND date >= %s ORDER BY t5k LIMIT 1", (today - _dt.timedelta(days=365),))
    r = cur.fetchone()
    return {"date": r["date"], "sec": float(r["t5k"])} if r else None


def mmss(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60}:{sec % 60:02d}"


def run_plan(cur, today: _dt.date) -> Dict[str, Any]:
    best = best_5k(cur, today)
    steps = [
        _step("warmup", "10 דק' ריצה קלה, בקצב שאפשר לדבר בו."),
        _step("warmup", "4 האצות של 20 שניות (80–100 מ'): מאיצים בהדרגה עד בערך 90% מספרינט, רגוע. "
                        "אחרי כל אחת 40–60 שניות הליכה או ריצה איטית."),
        _step("warmup", "2–3 דק' ריצה קלה, ואז Lap בשעון."),
        _step("attempt", "5 ק\"מ במישור, הכי מהר שאתה יכול להחזיק עד הסוף. בסוף שוב Lap."),
    ]
    summary, expect, basis = "5 ק\"מ על זמן, במאמץ מלא", None, None
    if best:
        pace = best["sec"] / 5
        p0 = round_to(pace - 3, 5)
        steps.append(_step("rule", f"ק\"מ 1: {mmss(p0)} לק\"מ, לא מהר יותר (הטעות הכי נפוצה). ק\"מ 2–4: "
                                   f"{mmss(p0 - 5)}–{mmss(p0)}. ק\"מ 5: כל מה שנשאר, ו-400 המטרים האחרונים בכל הכוח."))
        expect = f"צפי: {mmss(best['sec'] - 60)}–{mmss(best['sec'])}"
        basis = f"השיא שלך במעקב: {mmss(best['sec'])} ב-{dm(best['date'])}"
    else:
        steps.append(_step("rule", "ק\"מ 1 בשליטה, לא מהר מדי. ק\"מ 2–4 באותו קצב. ק\"מ 5: כל מה שנשאר."))
    steps += [
        _step("info", "התחושה: ק\"מ 1 קשה אבל בשליטה, בק\"מ 3 כבר רוצים לעצור, בסוף 9 מתוך 10."),
        _step("info", "לא רצים לפי דופק: הדופק הוא מה שמודדים. רצועה מהודקת מעל עצם שורש כף היד."),
        _step("info", "אותו מסלול בכל בדיקה חוזרת."),
        _step("warmup", "בסוף: 5–10 דק' שחרור, ריצה קלה או הליכה."),
    ]
    return _plan(steps, "הזמן של ה-Lap של ה-5 ק\"מ בדקות:שניות (למשל 24:05), לא של כל הפעילות.",
                 summary=summary, expect=expect, basis=basis)


# ------------------------------------------------------------------------------------------------------- build

def build(cur, today: Optional[_dt.date] = None) -> Dict[str, Any]:
    """{sessions: {session_key: {intro, logging, items: {item_key: plan}}}} for every test session."""
    from ..routes.onboarding import TEST_CATALOGUE, TEST_SESSIONS

    today = today or _dt.date.today()
    bw = body_weight(cur, today)
    sessions: Dict[str, Any] = {}
    for s in TEST_SESSIONS:
        key = s["key"]
        logging = ENDURANCE_LOGGING.get(key, STRENGTH_LOGGING)
        sessions[key] = {"intro": SESSION_INTRO.get(key, []), "logging": logging, "items": {}}
    for c in TEST_CATALOGUE:
        items = sessions.get(c["group"], {}).get("items")
        if items is None:
            continue
        for k in [c["key"]] + [e["key"] for e in c["extras"]]:
            items[k] = item_plan(k, cur, today, bw)
    return {"sessions": sessions}


def item_plan(key: str, cur, today: _dt.date, bw: Optional[float]) -> Optional[Dict[str, Any]]:
    if key in KG_TESTS:
        return kg_plan(key, KG_TESTS[key], cur, today, bw)
    if key in LOAD_TESTS:
        return load_plan(key, LOAD_TESTS[key], cur, today)
    if key in BW_TESTS:
        return bw_plan(key, BW_TESTS[key], cur, today)
    if key == "run_5k_time":
        return run_plan(cur, today)
    return STATIC.get(key)
