"""Short routines the owner repeats, as workout templates next to the first test sessions.

Morning ski prep: five 7-10 minute routines done at home right after waking (no fixed time), rotated A -> E
for variety (legs, jumps and balance plus core, which skiing needs as much). Equipment: a balance disc (the flat
inflatable cushion) and a wall. Each routine fits the Garmin HIIT
"Custom" timer (one move time, one rest time, a number of moves and rounds), so the watch beeps every change and
records heart rate and duration; the owner follows the item list in order. Items are training, not tests
(no ``test_key``), so nothing goes to ``fitness_tests``.
"""
from __future__ import annotations

from typing import Any, Dict, List
from urllib.parse import quote_plus


def _yt(video_id: str, channel: str) -> Dict[str, str]:
    """A demo video checked to exist via YouTube oEmbed (2026-12-06)."""
    return {"url": f"https://www.youtube.com/watch?v={video_id}", "channel": channel}


def _search(query: str) -> Dict[str, str]:
    """No single checked video: a YouTube search for the exact movement."""
    return {"url": "https://www.youtube.com/results?search_query=" + quote_plus(query), "channel": "חיפוש ביוטיוב"}


def _item(key: str, label: str, unit: str, how: str, video: Dict[str, str]) -> Dict[str, Any]:
    return {"key": key, "label": label, "unit": unit, "how": how, "exercise": None, "better": "higher",
            "optional": False, "test_key": None, "parent": None, "video": video}


def _timer(move: int, rest: int, moves: int, rounds: int) -> Dict[str, int]:
    return {"move_s": move, "rest_s": rest, "moves": moves, "rounds": rounds,
            "total_s": rounds * moves * (move + rest) - rest}


def watch_text(t: Dict[str, int]) -> str:
    m, s = divmod(t["total_s"], 60)
    return (f"פעילות HIIT בשעון, טיימר מותאם אישית (Custom): תנועה {t['move_s']} שנ', מנוחה {t['rest_s']} שנ', "
            f"{t['moves']} תנועות, {t['rounds']} סבבים (כ-{m}:{s:02d} דק'). השעון מצפצף בכל מעבר; "
            "עושים את התרגילים לפי הסדר ברשימה.")


EQUIPMENT = "פיתה (דיסק שיווי משקל), קיר פנוי"
# resistance bands at home (about 5 kg each); tied to a closed door handle or a heavy table leg when anchored
EQUIPMENT_BAND = EQUIPMENT + ", גומיית התנגדות"
SKI_SESSIONS: List[Dict[str, Any]] = [
    {"key": "ski_a", "label": "סקי A · כוח ויציבות", "kind": "ski", "timer": _timer(40, 15, 5, 2),
     "equipment": EQUIPMENT, "warmup": "דקה של סקוואט אוויר איטי וסיבובי קרסול לפני שמתחילים את הטיימר",
     "items": [
         _item("ski_a_balance_r", "עמידה על רגל ימין על הפיתה", "s",
               "ברך כפופה מעט כמו בעמידת סקי, אגן ישר, מבט קדימה. קשה מדי? אצבע על הקיר.",
               _yt("zApChixB2MQ", "Rehab My Patient")),
         _item("ski_a_balance_l", "עמידה על רגל שמאל על הפיתה", "s", "כמו הימנית.",
               _yt("zApChixB2MQ", "Rehab My Patient")),
         _item("ski_a_wall_sit", "ישיבה על הקיר בתנוחת סקי", "s",
               "ירכיים מקבילות לרצפה, ברכיים מעל הקרסוליים, ידיים קדימה כמו עם מקלות. "
               "להקשות: גומייה מעל הברכיים ודוחפים אותן החוצה כל הזמן.",
               _yt("qvlf1pq9gXU", "JW Physio Rehabilitation and Fitness")),
         _item("ski_a_tempo_squat", "סקוואט איטי, 3 שניות למטה", "reps",
               "עקבים על הרצפה, ברכיים בכיוון הבהונות. רושמים כמה חזרות יצאו בסבב. "
               "להקשות: גומייה מעל הברכיים, לא לתת להן ליפול פנימה.",
               _yt("GlXqERvdTaM", "FRESH! Wellness Group")),
         _item("ski_a_reverse_lunge", "לאנג' לאחור לסירוגין", "reps",
               "ברך קדמית מעל הקרסול, ירידה מבוקרת עד שהברך האחורית כמעט נוגעת.",
               _search("reverse lunge proper form")),
     ]},
    {"key": "ski_b", "label": "סקי B · זריזות וקפיצות", "kind": "ski", "timer": _timer(30, 15, 4, 3),
     "equipment": EQUIPMENT, "warmup": "דקה של ניתורים קלים במקום וברכיים גבוהות לפני שמתחילים את הטיימר",
     "items": [
         _item("ski_b_skater", "קפיצות סקייטר מרגל לרגל", "reps",
               "נחיתה רכה על רגל אחת, ברך מעל הבוהן, עצירה של רגע בכל צד. רושמים כמה קפיצות יצאו ב-30 שניות.",
               _yt("Hc9_FQgIeeg", "Nick Brattain")),
         _item("ski_b_slalom", "קפיצות סלאלום מעל הפיתה", "reps",
               "שתי רגליים צמודות, קפיצות מצד לצד מעל הפיתה, כתפיים פונות קדימה כמו בירידה.",
               _yt("GKVovgiq0Mw", "BodySmartTV")),
         _item("ski_b_squat_jump", "סקוואט קפיצה רך", "reps",
               "נחיתה שקטה ומיד לסקוואט, בלי לנעול ברכיים.", _search("squat jump soft landing form")),
         _item("ski_b_shoulder_taps", "פלאנק על כפות הידיים עם נגיעות בכתף", "reps",
               "אגן לא זז ולא מסתובב בזמן שיד אחת באוויר: זו העבודה נגד סיבוב שיש בכל פנייה. "
               "רגליים רחבות = קל יותר.", _search("plank shoulder taps form")),
     ]},
    {"key": "ski_c", "label": "סקי C · ברכיים, ירכיים וגמישות", "kind": "ski", "timer": _timer(40, 15, 5, 2),
     "equipment": EQUIPMENT, "warmup": "דקה של מעגלי ירך ואגן לפני שמתחילים את הטיימר",
     "items": [
         _item("ski_c_cossack", "סקוואט קוזאק לסירוגין (לאנג' צידי עמוק)", "reps",
               "עקב צמוד לרצפה, הרגל השנייה ישרה, איטי ובשליטה.", _search("cossack squat how to")),
         _item("ski_c_split_squat", "ספליט סקוואט, רגל קדמית על הפיתה", "reps",
               "סבב 1 ימין קדימה, סבב 2 שמאל. ירידה איטית, הברך הקדמית יציבה מעל הבוהן.",
               _yt("hRYe24R0TAs", "SkiBro")),
         _item("ski_c_glute_bridge", "גשר ישבן ברגל אחת", "reps",
               "סבב 1 ימין, סבב 2 שמאל. אגן ישר, דוחפים דרך העקב.", _search("single leg glute bridge form")),
         _item("ski_c_side_plank", "פלאנק צד על המרפק", "s",
               "סבב 1 ימין, סבב 2 שמאל. גוף בקו ישר מהראש לעקבים, אגן גבוה. מחזיק את הצד נגד הכוחות בפנייה.",
               _search("side plank proper form")),
         _item("ski_c_mobility", "ניידות קרסול וירך", "s",
               "סבב 1: ברך לקיר, 20 שניות לכל קרסול. סבב 2: ישיבת 90/90, 20 שניות לכל ירך.",
               _yt("Mc-kAjA383Y", "Yoga With Tim")),
     ]},
    # D and E (2026-12-06): core was nearly missing. Ski sources put plank first, then side plank (the lateral,
    # anti-rotation demand of a turn), dead bug / hollow hold and rotation (with a band: Pallof press); hard leg or
    # jump work is best not done
    # every day, so the five rotate: A strength + balance, B jumps, C knees + hips, D core, E single leg + core.
    {"key": "ski_d", "label": "סקי D · ליבה לסקי", "kind": "ski", "timer": _timer(40, 15, 5, 2),
     "equipment": EQUIPMENT_BAND, "warmup": "דקה של חתול-פרה, סיבובי אגן וצעידה במקום לפני שמתחילים את הטיימר",
     "items": [
         _item("ski_d_disc_plank", "פלאנק על המרפקים, אמות על הפיתה", "s",
               "בטן ועכוז מכווצים, גב ישר, הפיתה מתנדנדת ואתה לא. קשה מדי? אמות על הרצפה.",
               _yt("A2b2EmIg0dA", "E3 Rehab")),
         _item("ski_d_side_plank_r", "פלאנק צד ימין", "s",
               "מרפק מתחת לכתף, אגן גבוה. להקשות: הרמת הרגל העליונה.", _search("side plank proper form")),
         _item("ski_d_side_plank_l", "פלאנק צד שמאל", "s", "כמו הימני.", _search("side plank proper form")),
         _item("ski_d_dead_bug", "דד באג", "reps",
               "גב תחתון צמוד לרצפה כל הזמן, יד ורגל נגדיות יורדות לאט. רושמים חזרות.",
               _search("dead bug exercise form")),
         # Pallof press: the band (anchored) pulls sideways and the trunk refuses to turn, the core demand
         # ski sources call ski-specific; it replaces the Russian twist now that there is a band
         _item("ski_d_pallof", "פאלוף עם גומייה (נגד סיבוב)", "reps",
               "הגומייה קשורה בגובה החזה לידית של דלת סגורה או לרגל של שולחן כבד, ואתה עומד בצד אליה. "
               "דוחפים את הידיים ישר קדימה ומחזיקים שנייה, בלי לתת לגוף להסתובב. סבב 1 הגומייה מימין, "
               "סבב 2 משמאל. להקשות: צעד רחוק יותר או שתי גומיות.", _search("pallof press resistance band door")),
     ]},
    {"key": "ski_e", "label": "סקי E · רגל אחת וליבה", "kind": "ski", "timer": _timer(40, 15, 5, 2),
     "equipment": EQUIPMENT_BAND, "warmup": "דקה של סקוואט אוויר ולאנג' קל לפני שמתחילים את הטיימר",
     "items": [
         _item("ski_e_sl_rdl", "דדליפט רומני על רגל אחת", "reps",
               "מחליפים רגל באמצע הזמן. גב ישר, אגן ישר לרצפה, הברך של רגל העמידה רכה. להקשות: עמידה על הפיתה.",
               _search("single leg romanian deadlift bodyweight form")),
         # lateral band walk: glute medius keeps the knee from caving in on the outside ski (US Ski Team routine)
         _item("ski_e_band_walk", "הליכה צידית עם גומייה", "reps",
               "גומייה מעל הברכיים או סביב הקרסוליים (גומייה ארוכה: עומדים עליה ומחזיקים את הקצוות). "
               "חצי סקוואט, צעדים קטנים לצד, 4 לכל כיוון וחזרה, הברכיים לא נופלות פנימה. רושמים צעדים.",
               _search("lateral band walk form")),
         _item("ski_e_calf_raise", "הרמות עקבים על רגל אחת", "reps",
               "מחליפים רגל באמצע הזמן. יד על הקיר לשיווי משקל, עלייה מלאה וירידה איטית.",
               _search("single leg calf raise form")),
         _item("ski_e_bridge_march", "גשר ישבן עם צעידה", "reps",
               "אגן גבוה ולא נופל לצדדים בזמן שרגל אחת עולה. להקשות: גומייה מעל הברכיים.",
               _search("glute bridge march form")),
         _item("ski_e_hollow", "החזקת בננה (Hollow hold)", "s",
               "גב תחתון צמוד לרצפה, ידיים ורגליים מורמות. קשה מדי? ברכיים כפופות.",
               _search("hollow body hold beginner")),
     ]},
]
SKI_KEYS = tuple(s["key"] for s in SKI_SESSIONS)

# A reformer Pilates class: the instructor sets the exercises, so the log is one item; the watch measures it.
PILATES_SESSION: Dict[str, Any] = {
    "key": "pilates", "label": "פילאטיס מכשירים", "kind": "class", "minutes": 50,
    "equipment": "סטודיו, מכשירי פילאטיס", "warmup": "",
    "watch": "פעילות Pilates בשעון: מפעילים בתחילת השיעור ועוצרים בסוף. השעון מודד דופק ומשך; "
             "את התרגילים לא צריך לרשום.",
    "items": [_item("pilates_class", "השתתפתי בשיעור", "min",
                    "מסמנים בסוף השיעור. אפשר לרשום כמה דקות היה, וכל דבר שכדאי לזכור בהערה.",
                    _search("reformer pilates class beginner"))],
}


# An easy aerobic swim (e.g. right after a strength session): no test, the watch records distance and pace.
SWIM_EASY_SESSION: Dict[str, Any] = {
    "key": "swim_easy", "label": "שחייה קלה (אירובי)", "kind": "class", "minutes": 30,
    "equipment": "בריכה", "warmup": "",
    "watch": "פעילות שחייה בבריכה (Pool Swim) בשעון: השעון מודד מרחק, קצב ודופק. מלבד הסימון אין מה לרשום.",
    "items": [_item("swim_easy_done", "שחייה קלה", "min",
                    "קצב נוח שאפשר לדבר בו, בלי מבחן זמן. אפשר לרשום כמה דקות שחית.",
                    _yt("AQy_c30lNjI", "Global Triathlon Network"))],
}


def routine_templates() -> Dict[str, Dict[str, Any]]:
    out = {}
    for p in (SWIM_EASY_SESSION, PILATES_SESSION):
        out[p["key"]] = {**p, "timer": None, "items": [dict(i) for i in p["items"]]}
    for s in SKI_SESSIONS:
        t = s["timer"]
        out[s["key"]] = {"key": s["key"], "label": s["label"], "kind": s["kind"],
                         "minutes": round((t["total_s"] + 60) / 60), "equipment": s["equipment"],
                         "warmup": s["warmup"], "timer": t, "watch": watch_text(t),
                         "items": [dict(i) for i in s["items"]]}
    return out
