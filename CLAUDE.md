@~/code/liranattar/CLAUDE.md

# בריאות (garmin-project): מאמן אישי ודיאטן

הריפו **ציבורי**: אין בו סיסמאות, מספרים אישיים, שמות שרתים או נתוני בריאות. README הוא הסקירה הציבורית.
תפקיד המאמן, המטרות וחוקי האימון נמצאים בתיקייה האישית (`שולחן העבודה\בריאות\CLAUDE.md`), לא כאן.

## החזון

- דשבורד בעברית שהוא מאמן אישי ודיאטן. המסך הראשון: התקדמות מול היעד, לוח היום (שיעורים, עבודה, האימון
  המתוכנן, ארוחות וצ'ק-אין), ואז פירוט.
- היומן והלוח: iCal מהשרת (צינור הלימודים מושך אותו, כאן רק קוראים). אימונים מונחים רק בחלונות פנויים, לפי מה
  שקרוב באותה שעה. מקומות: `building_gym`, `home_bodyweight` (משקל גוף בלבד), `big_gym`, `pool`,
  `building_pilates`, ריצה בחוץ.
- חלון אימונים 07:00-20:00. ביום עמוס סופרסטים של 25-30 דק', ביום פנוי עד 60 דק'.
- אחרי כל אימון: דיבריף (איך הרגשת, מאמץ, הנאה, כאב) ואז הערת מאמן קצרה.
- עדיין לא נבנה: פודקאסט בריאות (כמו בכסף ובלימודים), וחיבור לפורטל משותף.

## חוקי מוצר (מהבעלים)

- לא ממליצים לפי נתוני Garmin בלבד: קודם שאלון ההיכרות (`coach_intake`), שבוע מבחני הכושר (`fitness_tests`),
  הלוח וההעדפות. התמדה והנאה חשובות יותר מאופטימלי.
- **יומן האימונים של הבעלים הוא מקור האמת** לתרגילים, סטים, חזרות ומשקל. אחרי התאמה לפעילות ב-Garmin
  (`strength_sets_truth`) הוא מחליף את רשימת הסטים של Garmin. קובץ ה-FIT הוא הקלטת השעון לפני עריכה.
  משקולות יד נרשמות כסכום שתיהן.
- בלי השוואה לריצות קודמות בדיבריף ריצה. בלי הערות רפואיות.
- מודלים: Haiku לעבודה מכנית, Sonnet לפיצ'רים, Opus רק לבדיקת לוגיקה קשה.

## מפת קוד

- `src/api.py`: אפליקציית FastAPI (כ-20 נתיבי v1 ותיקים) ומחברת את `src/routes/*`; `src/routes/helpers.py` קופסת כלים.
- `src/routes/`: `home` (התקדמות), `schedule` (לוח, מקומות, פיד `/cal/<token>.ics`), `workouts`, `debriefs`,
  `meals`, `foods`, `onboarding`, `performance`, `strength`.
- `src/coach/`: יומן אימונים (`workouts`, `workout_schema`, `exercise_plans` = תוכניות לפי מבחנים), דיבריפים
  (`debriefs`, `debrief_agent` = הערת מאמן), `watch_fill`, `watch_link` (כל סט שנרשם מקושר לסט שלו בשעון ומקבל
  ממנו זמן, דופק ומנוחה), `run_laps`, `routines` (שגרת סקי).
- `src/nutrition/`: ניתוח ארוחות מתמונה (`analyzer`, `runner`, `store`, `images`, `db`), והרשימה הקבועה (`foods`):
  מזון במנה קבועה וארוחות קבועות, שנרשמים בלי מודל ותמיד עם אותם ערכים, ומוזנים גם למנתח כ"מזון מוכר".
  התוכן של הרשימה הוא נתון אישי: הוא רק ב-DB (טבלת `foods`), לא בריפו. `learn` (לילי) מוסיף לרשימה מזון חדש
  מהארוחות שנותחו: קוד מסנן קודם, Claude נקרא רק כשנשאר פריט שלא ברשימה, ובוחר שם ומנה; הערכים מחושבים בקוד.
- `src/llm/claude_cli.py`: העטיפה היחידה של `claude -p` (ללא תלויות; עתיד לעבור לקיט המשותף). משמשת
  את `analyzer` ואת `debrief_agent`.
- `src/schedule/`: קריאת הלוח של הלימודים, פיד ה-iCal שלהם, אירועים עצמיים, חלונות פנויים.
- סנכרון וסטטיסטיקה: `weekly_sync.py` -> `pipeline/`, `garmin_personal_api.py`, `enhanced_fetcher.py`,
  `correlation_engine.py`, `analytics/` (היגיינת נתונים, עומס אימון, Markov, מודלי השערות), `email_notifier.py`.
- `web/`: SPA סטטי. `index.html` (סימון בלבד), `css/health.css` (שכבת האתר: מבטא Ember ומוטיב Pulse; הבסיס מ-`/_platform/tokens.css` ו-`base.css`) ו-`css/nutrition.css`, `js/*.js` (סקריפטים קלאסיים בלי מודולים ובסקופ גלובלי אחד, אז שמות לא חוזרים בין קבצים; סדר טעינה: `core`, `home`, `performance`, `workouts`, `training`, `nutrition`, `foods`, `start`, `week-calendar`, `boot`). כרטיס "היומן שלי" בבית: `calendar.js` של הפלטפורמה, אימונים מסומנים לפי מילים ב-`data-own-words`. ה-Caddy והטאנל הם `edge/` בריפו הפלטפורמה. `ops/`: סקריפטי שרת. `scripts/`: כלי עזר ידניים.
- `docs/CORRELATION_ENGINE_DEEP_DIVE.md`, `docs/why_the_math_mathing...md`: הסבר המתמטיקה.
  `docs/pipeline_health_contract.md`: קובץ הסטטוס.

## איך העבודות רצות

- Docker Compose, פרויקט `health`: `db` (Postgres 18, volume `pgdata`, 127.0.0.1:5433), `api` (האתר וההגנה בסיסמה: `edge-caddy` של הפלטפורמה,
  מורכב ל-`web/` לקריאה בלבד ו-proxy ל-`api:8000` ברשת `health_default`). עבודות חד-פעמיות (profile `jobs`): `sync` (היחיד עם
  `GARMIN_TOKEN`), `analyze`, `meals` ו-`coach` (תמונת analyst: אפליקציה + Node + Claude CLI).
- cron של המשתמש מריץ `ops/nightly.sh <mode>` בשעון ישראל (השרת ב-UTC, זוגות שורות ו-`--gate/--between`),
  ו-`flock` מונע חפיפה: `morning` 06:30, `pulse` כל שעה 08:15-21:15, `meal-check` כל 5 דק' (מפעיל Claude רק אם יש
  ארוחה ממתינה), `meals` 22:30 (ניתוח, מזון חדש לרשימה, הערות מאמן), `weekly` יום א' 07:00.
  השורות מותקנות ב-`ops/install_cron.sh`; הפלטפורמה היא הבעלים של ה-cron. כל צעד כושל משאיר `!! step failed` ב-`logs/`.
- ה-api לא כולל Claude CLI: "נתח עכשיו" באתר מחזיר `deferred` ו-`meal-check` מנתח. Claude: `MEAL_MODEL`,
  `DEBRIEF_MODEL` (Sonnet), קריאה אחת לארוחה ולדיבריף. התחברות Claude ב-`state/claude-home` (`ops/setup.sh claude`).
- התקנה ראשונה: `ops/setup.sh init|garmin|claude|site-password|feed-token|up|cron` (סודות בהקלדה מוסתרת).
- `edge-caddy` (ריפו הפלטפורמה) פותח את `/cal/<token>.ics` בלי סיסמה (הטוקן הוא הסוד) וקורא את `secrets/web/site_auth` בנתיב מדויק: אם הקובץ חסר Caddy לא עולה במקום לפתוח את האתר.

## טסטים

`python -m pytest -q` מתוך הריפו (נתונים סינתטיים; טסטי DB מדלגים בלי מסד). venv מחוץ ל-OneDrive:
`%USERPROFILE%\.venvs\health` (`py -3.12 -m venv`, ואז `pip install -r requirements.txt pytest`). אפשר גם `.venv` בריפו
(מתעלמים ממנו ב-git). הרצת שני pytest במקביל על אותו DB גורמת לטסטי ארוחות להיות flaky (נעילת advisory).

## העלאה לשרת

`bash ~/code/liranattar/ops/deploy.sh health`: דוחף ל-`origin` ול-`server` (remote עם `receive.denyCurrentBranch
updateInstead` בעץ העבודה בשרת), ואז מריץ שם `ops/deploy.sh` (בנייה + `up -d db api web`, בלי `git pull`).
בשרת לא עורכים קוד: דחיפה שנדחתה אומרת שמישהו ערך שם. מסד הנתונים ו-`data/` לא נוגעים. עבודות לוקחות את ה-image החדש
בריצה הבאה. אחרי העלאה בודקים חי מתוך הקונטיינר (`docker compose exec -T api python -c ...` מול `127.0.0.1:8000`).

## כללים ונקודות שבירות

- **ציבורי:** סורקים כל דיף לסודות, מיילים, שמות שרתים ומספרים אישיים. ערכים אישיים רק ב-DB וב-`data/`.
- **אל תשנו שמות:** פרויקט compose `health`, volumes `pgdata`/`caddy_data`/`caddy_config` (שינוי = מסד ריק), נתיבי
  `data/` (`photos`, `raw`, `daily_metrics.csv`, `PIPELINE_STATUS_PATH`), `state/claude-home`, `secrets/*`, שורות cron
  עם התג `# health-stack`, `/tmp/health-nightly.lock`, שם השירות `api` ו-`python -m src.*` ב-`nightly.sh`, תמונות
  `health-app:latest`/`health-analyst:latest`, ניתוב הטאנל ל-`http://web:80` והפורט 8098.
- תלות חוצת-מערכות: יומן גוגל מגיע מ-mount לקריאה בלבד של `~/liranattar/state/calendar` (הפלטפורמה מושכת אותו כל 15 דק' ב-`ops/calendar.sh`; `CALENDAR_JSON`/`CALENDAR_DIR`), ופיד השיעורים והמבחנים מ-mount לקריאה בלבד של `~/study/site/cal`.
- Claude תמיד עם `--permission-mode dontAsk` ורשימת כלים מפורשת. אף פעם לא `--dangerously-skip-permissions`.
  לא מפעילים את profile `tunnel` ולא משנים הגנות אתר בלי לירן.
- `GARMIN_TOKEN` פג אחרי 30 יום עד שנה; כשנדחה, הסנכרון נכשל עד שמחדשים אותו.
- `/api/*` ללא אימות באפליקציה: הכל נשען על Caddy.
- בעיות פתוחות: Google Calendar מרענן את פיד האימונים לאט (שעות); כ-4% מסטי הכוח נשארים "unknown"; סטי הכוח
  המדויקים לאימון חדש עדיין נמשכים דרך הדפדפן (`scripts/load_exact_sets.py`); אין גיבוי Postgres אוטומטי.
- קבצים שעוברים ~500 שורות מפצלים כשנוגעים בהם. קוד כללי (הרצת Claude, עיצוב) עובר לפלטפורמה.
