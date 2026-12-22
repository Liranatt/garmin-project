"use strict";

/* ─── WORKOUTS (collapsible bookmarks with checkboxes) ─────────── */
const WK = { tpl: null, ft: null, list: [], day: [], cands: [], fresh: new Set(), px: {}, q: {}, p: null, want: null, open: {} };
try { WK.open = JSON.parse(localStorage.getItem("health-wk-open") || "{}") || {}; } catch (e) {}
const wkSaveOpen = () => { try { localStorage.setItem("health-wk-open", JSON.stringify(WK.open)); } catch (e) {} };
const wkTodayISO = () => localISO(new Date());
const wkDM = (d) => Number(d.slice(8)) + "." + Number(d.slice(5, 7));
const wkDow = (d) => CAL_DOW[new Date(d + "T00:00:00Z").getUTCDay()];
const mmss = (v) => { v = Number(v); if (!Number.isFinite(v)) return ""; const m = Math.floor(v / 60), s = Math.round((v - m * 60) * 10) / 10; return m + ":" + (s < 10 ? "0" : "") + s; };
const wkExName = (k) => exName(k);
const wkSpecX = (k) => ({ key: k, label: wkExName(k.slice(2)), unit: "kg", how: "", better: "higher", optional: true, extra: true });
const wkSess = (key) => (WK.tpl || []).find((s) => s.key === key);
function wkTpl() {
  if (WK.tpl) return Promise.resolve(WK.tpl);
  return getJson("/api/v1/workouts/templates").then((r) => { WK.tpl = r.sessions || []; return WK.tpl; });
}
/* exact plans: optional, never breaks the page (null until the backend has them) */
function wkTestPlans() {
  if (WK.tpP) return WK.tpP;
  WK.tpP = getJson("/api/v1/workouts/test-plans").then((r) => { WK.tp = r && r.sessions ? r : null; }, () => { WK.tp = null; });
  return WK.tpP;
}
async function wkLoad(force) {
  if (WK.p && !force) return WK.p;
  WK.p = (async () => {
    const t = wkTodayISO(), w0 = calWeekStart(t);
    const [tp, ls, ft, a, b] = await Promise.all([wkTpl().then((x) => wkTestPlans().then(() => x)), getJson(`/api/v1/workouts?start=${shiftDate(t, -14)}&end=${shiftDate(t, 30)}&with_latest=1`),
      WK.ft ? WK.ft : getJson("/api/v1/fitness-tests").catch(() => null),
      getJson("/api/v1/schedule/week?start=" + w0).catch(() => null), getJson("/api/v1/schedule/week?start=" + shiftDate(w0, 7)).catch(() => null)]);
    WK.list = ls.items || []; if (ft) WK.ft = ft;
    const lim = shiftDate(t, 14), seen = new Set(); WK.cands = [];
    [a, b].forEach((wkk) => ((wkk && wkk.days) || []).forEach((d) => (d.events || []).forEach((e) => {
      const k = e.id + "@" + d.date;
      // own training entries fit every session; a Google event fits the sessions its title names ("ריצה", "אימון גב")
      const mine = e.source === "mine" && e.kind === "training", fits = e.training_for && e.training_for.length ? e.training_for : null;
      if ((mine || fits) && !e.workout && d.date >= t && d.date <= lim && !seen.has(k)) { seen.add(k); WK.cands.push({ id: mine ? e.id : null, uid: mine ? null : e.uid || null, date: d.date, start: e.start, end: e.end, title: e.title, fits: mine ? null : fits, google: !mine }); }
    })));
    WK.cands.sort((x, y) => (x.start || "").localeCompare(y.start || ""));
  })().catch((e) => { WK.p = null; throw e; });
  return WK.p;
}
/* morning ski: three routines done one after another (A, B, C); each bookmark is today's run of it */
/* the ski routines come from the templates (kind "ski"), in rotation order */
const wkSkiKeys = () => { const k = (WK.tpl || []).filter((s) => s.kind === "ski").map((s) => s.key); return k.length ? k : ["ski_a", "ski_b", "ski_c", "ski_d", "ski_e"]; };
function wkSkiState() {
  const SK = wkSkiKeys(), t = wkTodayISO(), done = WK.list.filter((w) => SK.includes(w.session_key) && w.status === "done").sort((x, y) => y.date.localeCompare(x.date) || y.id - x.id);
  const last = done[0] || null, today = last && last.date === t ? last : null;
  return { today, next: last ? SK[(SK.indexOf(last.session_key) + 1) % SK.length] : SK[0], last };
}
function wkSkiChip(key) {
  const st = wkSkiState();
  if (st.today && st.today.session_key === key) return { cls: "up", text: "בוצע היום ✓" };
  if (!st.today && st.next === key) return { cls: "acc", text: "הבא בתור" };
  const prev = WK.list.filter((w) => w.session_key === key && w.status === "done").sort((x, y) => y.date.localeCompare(x.date))[0];
  return prev ? { cls: "soft", text: "לאחרונה " + wkDM(prev.date) } : { cls: "soft", text: "עוד לא" };
}
function wkFor(key) {
  if (WK.fresh.has(key)) return null;
  const t = wkTodayISO(), l = WK.list.filter((w) => w.session_key === key);
  if (wkSkiKeys().includes(key)) return l.filter((w) => w.date === t).sort((x, y) => y.id - x.id)[0] || null;
  const up = l.filter((w) => w.status === "planned" && w.date >= t).sort((x, y) => x.date.localeCompare(y.date))[0];
  return up || l.sort((x, y) => y.date.localeCompare(x.date) || y.id - x.id)[0] || null;
}
function wkPut(w) {
  const rep = (arr) => { const i = arr.findIndex((x) => x.id === w.id); if (i >= 0) arr[i] = w; else arr.push(w); };
  rep(WK.list); WK.fresh.delete(w.session_key);
  if (w.date === wkTodayISO()) rep(WK.day); else WK.day = WK.day.filter((x) => x.id !== w.id);
  strengthStale(); rendered.delete("start");
}
function wkDrop(id) { WK.list = WK.list.filter((x) => x.id !== id); WK.day = WK.day.filter((x) => x.id !== id); delete WK.px[id]; strengthStale(); rendered.delete("start"); }
function wkIsOpen(host, key, w) {
  const v = WK.open[host + ":" + key];
  if (v !== undefined) return v;
  return host === "home" && !!w && w.status === "planned";
}
function wkChip(w) {
  if (!w) return { cls: "soft", text: "לא שובץ" };
  if (w.status === "done") return { cls: "up", text: "בוצע ✓ " + wkDM(w.date) };
  if (w.status === "skipped") return { cls: "warn", text: "דולג " + wkDM(w.date) };
  return { cls: "acc", text: (w.date === wkTodayISO() ? "מתוכנן להיום" : "מתוכנן ליום " + wkDow(w.date) + " " + wkDM(w.date)) + (w.start_time ? " · " + w.start_time : "") };
}
const wkProg = (s, w) => (w ? w.progress.done + "/" + w.progress.required : "0/" + s.items.filter((i) => !i.optional).length);
/* an item a later plan dropped (the session keeps its key, the week's plan changed): its logged sets still show,
   read-only, under the exercise they were logged as */
const wkSpecOld = (k, w, sk) => { const x = w.sets.find((y) => y.item_key === k) || {}; return { key: k, label: wkExName(x.exercise || k), unit: x.unit || "kg", how: "", better: "higher", optional: true, extra: false, retired: true, sk }; };
function wkItemsOf(s, w) {
  const known = new Set(s.items.map((i) => i.key)), out = s.items.map((i) => ({ ...i, sk: s.key }));
  const add = (k) => { if (k.startsWith("x:") && !known.has(k)) { known.add(k); out.push(wkSpecX(k)); } };
  const old = (k) => { if (!k.startsWith("x:") && !known.has(k)) { known.add(k); out.push(wkSpecOld(k, w, s.key)); } };
  if (w) { w.sets.forEach((x) => { add(x.item_key); old(x.item_key); }); (WK.px[w.id] || []).forEach(add); }
  return out;
}
/* a weekly gym session (kind "training") counts sets, a test session counts attempts */
const wkIsTr = (spec) => !!(spec && spec.sk && (wkSess(spec.sk) || {}).kind === "training");
function wkSetRow(spec, n, v) {
  v = v || {};
  const fi = (f, lbl, val, attrs) => `<label class="wkf"><span>${lbl}</span><input class="inp" data-f="${f}" ${attrs} value="${esc(val)}"></label>`;
  const num = 'type="number" step="any" min="0" inputmode="decimal"';
  let f = "";
  if (spec.unit === "kg") f = fi("weight_kg", 'משקל (ק"ג)', inVal(v.weight_kg), 'type="number" step="0.5" min="0" inputmode="decimal"') + fi("reps", "חזרות", v.reps == null ? "" : v.reps, 'type="number" step="1" min="0" inputmode="numeric"');
  else if (spec.unit === "reps") f = (wkPlanItem(spec) && wkPlanItem(spec).load ? fi("weight_kg", 'משקל (ק"ג)', inVal(v.weight_kg), 'type="number" step="0.5" min="0" inputmode="decimal"') : "") + fi("reps", "חזרות", v.reps == null ? "" : v.reps, 'type="number" step="1" min="0" inputmode="numeric"');
  else if (spec.unit === "s") f = spec.better === "lower" ? fi("value", "זמן (דק':שנ')", v.value == null ? "" : mmss(v.value), 'type="text" dir="ltr" inputmode="numeric" placeholder="0:00"') : fi("value", "שניות", inVal(v.value), num);
  else if (spec.unit === "cm") f = fi("value", 'ס"מ', inVal(v.value), 'type="number" step="any" inputmode="decimal"');
  else if (spec.unit === "bpm") f = fi("value", "דופק", inVal(v.value), num);
  else f = fi("value", unitHe(spec.unit), inVal(v.value), num);
  return `<div class="wks" data-n="${n}" data-sd="${v.done ? 1 : 0}" ${v.id ? 'data-ex="1"' : ""}><span class="wks-n">${wkIsTr(spec) ? "סט" : "ניסיון"} ${n}</span>${f}<span class="wks-s" role="status"></span><button type="button" class="wks-x" data-act="wk-delset" aria-label="הסרת הניסיון">&times;</button><label class="wkf wkn"><input class="inp" type="text" dir="auto" data-f="note" placeholder="הערה, למשל: נשארה חזרה 1" aria-label="הערה" value="${esc(v.note || "")}"></label></div>`;
}
/* exact test plan (WK.tp, from /workouts/test-plans) */
const wkPlanItem = (spec) => { const s = spec && spec.sk && WK.tp && WK.tp.sessions && WK.tp.sessions[spec.sk]; return (s && s.items && s.items[spec.key]) || null; };
function wkPlanHtml(spec) {
  const p = wkPlanItem(spec); if (!p) return "";
  const steps = Array.isArray(p.steps) ? p.steps.filter((x) => x && x.text) : [];
  const lis = steps.map((x) => { const k = ["warmup", "attempt", "rule", "info"].includes(x.kind) ? x.kind : "info"; return `<li class="wkp-${k}" dir="auto">${k === "warmup" ? '<span class="wkp-tag">חימום</span>' : ""}${esc(x.text)}</li>`; }).join("");
  const body = (p.summary ? `<div class="wkp-sum" dir="auto">${esc(p.summary)}</div>` : "") + (lis ? `<ol class="wkp-steps">${lis}</ol>` : "")
    + (p.expect ? `<div class="wkp-m" dir="auto">${esc(p.expect)}</div>` : "") + (p.basis ? `<div class="wkp-m" dir="auto">${esc(p.basis)}</div>` : "")
    + (p.log ? `<div class="wkp-log" dir="auto"><b>מה רושמים: </b>${esc(p.log)}</div>` : "");
  // always open: typing the first attempt ticks the item, and attempts 2-3 still need the plan
  return body ? `<div class="wkp wkp-open">${body}</div>` : "";
}
function wkPlanSession(key) {
  const p = WK.tp && WK.tp.sessions && WK.tp.sessions[key]; if (!p) return "";
  const ls = (a) => (Array.isArray(a) ? a.filter(Boolean) : []);
  const i = ls(p.intro), l = ls(p.logging);
  return (i.length ? `<div class="wkp-h">איך האימון הולך</div><ol class="wkp-ol">${i.map((x) => `<li dir="auto">${esc(x)}</li>`).join("")}</ol>` : "")
    + (l.length ? `<div class="wkp-h">איך רושמים באתר</div><ul class="wkp-ol">${l.map((x) => `<li dir="auto">${esc(x)}</li>`).join("")}</ul>` : "");
}
function wkItem(spec, w) {
  const sets = (w ? w.sets.filter((x) => x.item_key === spec.key) : []).sort((a, b) => a.set_index - b.set_index);
  const done = sets.some((x) => x.done), rows = sets.length ? sets : [{ set_index: 1 }];
  const watch = sets.some((x) => x.source === "watch") ? '<span class="opt-tag wk-watch">מהשעון</span>' : "";
  const old = !!spec.retired, tag = old ? '<span class="opt-tag">לא בתוכנית הנוכחית</span>' : spec.optional && !spec.extra ? '<span class="opt-tag">רשות</span>' : "";
  return `<div class="wki ${done ? "on" : ""}" data-item="${esc(spec.key)}" ${old ? "inert" : ""}>
    <div class="wki-top"><button type="button" class="wki-chk" role="checkbox" aria-checked="${done}" data-act="wk-tick" aria-label="סימון: ${esc(spec.label)}">${SI.check}</button>
    <div class="wki-t"><div class="wki-n" dir="auto">${esc(spec.label)}${tag}${watch}</div>${spec.how ? `<div class="how" dir="auto">${esc(spec.how)}</div>` : ""}${wkPlanHtml(spec)}${spec.video && spec.video.url ? `<a class="wki-vid" href="${esc(spec.video.url)}" target="_blank" rel="noopener noreferrer">▶ סרטון הדגמה<span class="muted"> · ${esc(spec.video.channel || "YouTube")}</span></a>` : ""}</div>
    ${spec.extra ? `<button type="button" class="wks-x on" data-act="wk-delitem" aria-label="הסרת התרגיל">&times;</button>` : ""}</div>
    <div class="wki-sets ${rows.length > 1 ? "multi" : ""}">${rows.map((r) => wkSetRow(spec, r.set_index, r)).join("")}</div>
    ${old ? "" : `<div class="wki-foot"><button type="button" class="btn ghost wk-sm" data-act="wk-add">+ ${wkIsTr(spec) ? "סט" : "ניסיון"}</button></div>`}</div>`;
}
function wkWhen(s, w) {
  if (s.kind === "ski" && !w) return `<div class="muted">בבוקר, בבית, בלי שעה קבועה. מסמנים תרגיל והאימון של היום נפתח לבד.</div>`;
  const t = wkTodayISO(), mine = WK.cands.filter((c) => !c.fits || c.fits.includes(s.key));
  const cands = mine.length ? `<div class="wkw-c">${mine.map((c) => `<button type="button" class="wkw-b" data-act="wk-pick" data-eid="${c.id == null ? "" : c.id}" data-d="${esc(c.date)}" data-t="${esc(hhmm(c.start))}" data-uid="${c.google ? esc(c.uid || "") : ""}"><b>${wkDow(c.date)} ${wkDM(c.date)}</b> ${esc(hhmm(c.start))}–${esc(hhmm(c.end))} <span dir="auto">${esc(c.title || "אימון")}</span>${c.google ? ' <span class="muted">· יומן גוגל</span>' : ""}</button>`).join("")}</div>` : "";
  // plain 24-hour text: a type=time field in a 12-hour browser stays empty until AM/PM is picked, and saved nothing
  const time = (v) => `<input class="inp wkw-tm" type="text" inputmode="numeric" dir="ltr" maxlength="5" placeholder="שעה, למשל 18:30" data-f="wtime" value="${esc(v || "")}" aria-label="שעת התחלה, למשל 18:30">`;
  if (!w) return `<div class="wkw-t">מתי?</div>${cands || '<div class="muted">אין ביומן אימון קרוב שמתאים. אפשר לכתוב ביומן גוגל אירוע עם שם האימון (למשל &quot;ריצה&quot; או &quot;אימון גב&quot;), להוסיף כאן בלוח השנה (סוג &quot;אימון&quot;), או לבחור יום ושעה.</div>'}
    <div class="wkw-d"><input class="inp" type="date" data-f="wdate" value="${t}" aria-label="תאריך">${time("")}<button type="button" class="btn ghost" data-act="wk-plan">שבץ</button></div>`;
  const linked = w.schedule_event_id || w.calendar_uid;
  return `<div class="wkw-d"><input class="inp" type="date" data-f="wdate" value="${esc(w.date)}" aria-label="תאריך האימון">${time(w.start_time)}<button type="button" class="btn ghost" data-act="wk-move">שמירת מועד</button>${w.schedule_event_id ? `<button type="button" class="btn ghost" data-act="wk-unlink">נתק מהיומן</button>` : ""}<button type="button" class="btn ghost" data-act="wk-del">מחיקה</button></div>
    ${!linked && !w.start_time ? '<div class="muted wkw-hint">בלי שעה האימון מופיע ביומן כאירוע של כל היום. עם שעה הוא חוסם את הזמן.</div>' : ""}
    ${!linked && cands ? `<div class="wkw-t">לקשר לרשומה ביומן?</div>${cands}` : ""}`;
}
function wkBookmark(host, s, w) {
  const ski = s.kind === "ski", chip = ski && (!w || w.status !== "done") ? wkSkiChip(s.key) : wkChip(w), open = wkIsOpen(host, s.key, w);
  const info = [s.minutes ? `<div><b>משך:</b> כ-${esc(s.minutes)} דק'</div>` : "", s.equipment ? `<div><b>ציוד:</b> <span dir="auto">${esc(s.equipment)}</span></div>` : "", s.warmup ? `<div><b>חימום:</b> <span dir="auto">${esc(s.warmup)}</span></div>` : "", s.watch ? `<div><b>בשעון:</b> <span dir="auto">${esc(s.watch)}</span></div>` : ""].join("");
  const proto = s.kind === "test" && WK.ft && (WK.ft.protocol || []).length && s.items.some((i) => i.unit === "kg") ? `<details class="wkb-proto"><summary>איך מבצעים כל בדיקת חזרות מקסימליות</summary><ol>${WK.ft.protocol.map((p) => `<li dir="auto">${esc(p)}</li>`).join("")}</ol></details>` : "";
  const acts = w && w.status !== "planned" ? `<button type="button" class="btn ghost" data-act="wk-reopen">פתיחה מחדש</button><button type="button" class="btn ghost" data-act="wk-new">תכנון אימון חדש</button>`
    : `<button type="button" class="btn acc" data-act="wk-done">סיימתי את האימון</button><button type="button" class="btn ghost" data-act="wk-skip">דילגתי</button>`;
  return `<details class="wkb" data-host="${host}" data-wk="${esc(s.key)}" ${w ? `data-wid="${w.id}"` : ""} ${open ? "open" : ""}>
    <summary class="wkb-h"><span class="wkb-n" dir="auto">${esc(s.label)}</span><span class="pill ${chip.cls} wkb-chip">${esc(chip.text)}</span><span class="pill soft wkb-pr" title="תרגילי חובה שסומנו">${esc(wkProg(s, w))}</span>${CAR}</summary>
    <div class="wkb-b"><div class="wkb-when">${wkWhen(s, w)}</div>
    <div class="tinfo">${info}</div>${wkPlanSession(s.key) ? `<div class="wkp-s">${wkPlanSession(s.key)}</div>` : ""}${proto}
    ${w && w.sets.some((x) => x.source === "watch") ? `<div class="note wk-watch-note">${esc(WK_WATCH)}</div>` : ""}
    <div class="wki-list">${wkItemsOf(s, w).map((i) => wkItem(i, w)).join("")}</div>
    <div class="wkx"><button type="button" class="btn ghost" data-act="wk-xopen">+ תרגיל נוסף</button>
      <div class="wkx-f" hidden><input class="inp" list="wkExList" data-f="xname" dir="auto" placeholder="חיפוש תרגיל (או מפתח באנגלית)" aria-label="תרגיל נוסף" autocomplete="off"><button type="button" class="btn acc" data-act="wk-xadd">הוספה</button></div></div>
    <div class="wkb-act">${acts}</div></div></details>`;
}
const WK_SRC = "מה שתרשום כאן הוא הקובע: התרגיל, הסטים, החזרות והמשקל. מגרמין נלקחים דופק ומשך. אם לא רשמת כאן כלום, אחרי הסנכרון נכנסים הסטים מהשעון לפי התרגילים והסדר של התוכנית, ואתה מתקן מה שהיה שונה.";
const WK_WATCH = "הסטים נכנסו מהשעון, לפי התרגילים והסדר של התוכנית (בלי סטי החימום). עשית משהו אחר? מתקנים כאן, ומה שתיקנת כבר שלך.";
function wkPaintPlan() {
  const box = $("p-workouts"); if (!box) return;
  const head = `<div class="head"><h2>אימונים</h2><span class="muted">פתחו אימון, סמנו תרגילים ורשמו משקל, חזרות וזמן</span></div><p class="muted wk-src">${esc(WK_SRC)}</p>`;
  if (!WK.tpl) { box.innerHTML = head + '<div class="skeleton" style="height:140px"></div>'; return; }
  wkPaintWeek();
  const tests = WK.tpl.filter((s) => s.kind !== "ski" && s.kind !== "training"), ski = WK.tpl.filter((s) => s.kind === "ski");
  const tr = WK.tpl.filter((s) => s.kind === "training"), trWeek = tr.length && tr[0].week_start ? ` · משבוע ${wkDM(tr[0].week_start)}` : "";
  const pm = $("pPlanMeta"); if (pm) { pm.textContent = tr.length ? `תוכנית פעילה${trWeek}` : "אין תוכנית שבועית כרגע"; pm.hidden = false; }
  box.innerHTML = head + (tr.length ? `<h3 class="wk-sub">תוכנית השבוע${esc(trWeek)}</h3><p class="muted wk-src">אימוני חדר הכושר של השבוע, עד חצי שעה כל אחד. סופרסט = שני תרגילים לסירוגין, והמנוחה רק אחרי שניהם. בהערה של כל סט כבד: כמה חזרות נשארו.</p><div class="wk-list">${tr.map((s) => wkBookmark("plan", s, wkFor(s.key))).join("")}</div><h3 class="wk-sub">בדיקות ופעילויות</h3>` : "")
    + `<div class="wk-list">${tests.map((s) => wkBookmark("plan", s, wkFor(s.key))).join("")}</div>`
    + (ski.length ? `<h3 class="wk-sub">סקי בוקר</h3><p class="muted wk-src">7–10 דקות בבית מיד כשקמים, בלי שעה קבועה. כל בוקר האימון הבא בתור: A עד E וחוזר חלילה. ב-B, C ו-E יש תרגיל ליבה, ו-D כולו ליבה. סימון של תרגיל פותח את האימון של היום.</p><div class="wk-list">${ski.map((s) => wkBookmark("plan", s, wkFor(s.key))).join("")}</div>` : "");
  wkGoto();
}
/* "השבוע": the workouts planned or done this week (Sunday to Saturday), from the workout log */
function wkPaintWeek() {
  const box = $("pWeek"); if (!box) return;
  const t = wkTodayISO(), w0 = calWeekStart(t);
  const days = Array.from({ length: 7 }, (_, i) => shiftDate(w0, i));
  const by = {}; WK.list.filter((w) => w.date >= days[0] && w.date <= days[6] && w.status !== "skipped").forEach((w) => { (by[w.date] = by[w.date] || []).push(w); });
  const n = Object.values(by).reduce((a, l) => a + l.length, 0), done = Object.values(by).flat().filter((w) => w.status === "done").length;
  box.innerHTML = days.map((d, i) => {
    const ws = (by[d] || []).sort((a, b) => (a.start_time || "99").localeCompare(b.start_time || "99"));
    const items = ws.map((w) => `<a class="wd-i ${w.status === "done" ? "done" : ""}" href="#plan?w=${esc(w.session_key)}" dir="auto">${esc(w.label)}${w.status === "done" ? " ✓" : ""}<small>${w.start_time ? esc(w.start_time + (w.end_time ? "–" + w.end_time : "")) : "בלי שעה"}</small></a>`).join("");
    return `<div class="day ${d === t ? "today" : ""}"><b>${CAL_DOWF[i]} ${wkDM(d)}</b>${items || "<span>אין אימון</span>"}</div>`;
  }).join("");
  $("pWeekMeta").textContent = n ? `${n} ${plr(n, "אימון", "אימונים")} השבוע${done ? `, ${done} בוצעו` : ""}` : "עוד לא שובצו אימונים השבוע";
}
function wkSkiLine() {
  const ski = (WK.tpl || []).filter((s) => s.kind === "ski"); if (!ski.length) return "";
  const st = wkSkiState(), lbl = (k) => (wkSess(k) || {}).label || k;
  return st.today ? `<div class="finding">סקי בוקר: ${esc(lbl(st.today.session_key))} בוצע היום ✓</div>`
    : `<div class="finding">סקי בוקר: היום תורו של <a href="#plan?w=${esc(st.next)}">${esc(lbl(st.next))}</a> (7–10 דק').</div>`;
}
function wkPaintHome() {
  const box = $("hWorkouts"); if (!box) return;
  if (!WK.tpl) return;
  const SK = wkSkiKeys(), main = WK.day.filter((w) => !SK.includes(w.session_key));
  box.innerHTML = (main.length ? `<div class="wk-list">${main.map((w) => { const s = wkSess(w.session_key); return s ? wkBookmark("home", s, w) : ""; }).join("")}</div><p class="muted wk-src">${esc(WK_SRC)}</p>`
    : `<div class="finding">אין אימון מתוכנן להיום. <a href="#plan?w=1">לתכנון אימון</a></div>`) + wkSkiLine();
  wkGoto();
}
async function wkPlanLoad() {
  wkPaintPlan();
  try { await wkLoad(true); } catch (e) { const b = $("p-workouts"); if (b) b.innerHTML = `<div class="head"><h2>אימונים</h2></div>` + retryBlock("לא ניתן לטעון את האימונים", errTxt(e), "wk-reload"); return; }
  wkPaintPlan();
}
async function homeWorkouts() {
  const box = $("hWorkouts"); if (!box) return;
  try { await wkLoad(true); const r = await getJson("/api/v1/workouts/day"); WK.day = r.items || []; }
  catch (e) { box.innerHTML = '<div class="muted">לא ניתן לקרוא את האימונים של היום.</div>'; return; }
  wkPaintHome();
}
function wkPaintAll() { if ($("p-workouts") && WK.tpl && !$("v-plan").hidden) wkPaintPlan(); if ($("hWorkouts")) wkPaintHome(); }
function wkGoto() {
  const k = WK.want; if (!k) return;
  const host = current === "home" ? "home" : "plan";
  const det = document.querySelector(`.wkb[data-host="${host}"][data-wk="${CSS.escape(k)}"]`);
  const el = det || (!wkSess(k) && host === "plan" ? $("p-workouts") : null);
  if (!el) { if (host === "plan" && WK.tpl) WK.want = null; return; }
  WK.want = null; if (det) det.open = true;
  setTimeout(() => el.scrollIntoView({ behavior: "smooth", block: "start" }), 60);
}
/* saving */
function wkFlush() {
  document.querySelectorAll(".wks").forEach((r) => { if (r._t) { clearTimeout(r._t); r._t = null; } });
  const ps = []; document.querySelectorAll(".wks").forEach((r) => { if (r.dataset.dirty) ps.push(wkSaveRow(r)); });
  return Promise.all(ps.concat(Object.values(WK.q)));
}
function wkQueue(key, fn) { const p = (WK.q[key] || Promise.resolve()).catch(() => {}).then(fn); WK.q[key] = p; p.catch(() => {}).then(() => { if (WK.q[key] === p) delete WK.q[key]; }); return p; }
async function wkEnsure(det) {
  if (det.dataset.wid) return Number(det.dataset.wid);
  if (!det._mk) {
    det._mk = (async () => {
      const w = await send("POST", "/api/v1/workouts", { date: wkTodayISO(), session_key: det.dataset.wk });
      wkPut(w); wkPatch(w); return w.id;
    })();
    det._mk.then(() => { det._mk = null; }, () => { det._mk = null; });
  }
  return det._mk;
}
function wkPatch(w) {
  const s = wkSess(w.session_key); if (!s) return;
  const chip = wkChip(w);
  document.querySelectorAll(`.wkb[data-wk="${CSS.escape(w.session_key)}"]`).forEach((d) => {
    if (!d.dataset.wid) { d.dataset.wid = w.id; const wh = d.querySelector(".wkb-when"); if (wh) wh.innerHTML = wkWhen(s, w); }
    if (Number(d.dataset.wid) !== w.id) return;
    const c = d.querySelector(".wkb-chip"); c.className = "pill " + chip.cls + " wkb-chip"; c.textContent = chip.text;
    d.querySelector(".wkb-pr").textContent = wkProg(s, w);
  });
}
const wkSpec = (det, item) => { const s = wkSess(det.dataset.wk), k = item.dataset.item; const f = s.items.find((i) => i.key === k); return f ? { ...f, sk: s.key } : wkSpecX(k); };
const wkUrl = (wid, key, n) => `/api/v1/workouts/${wid}/items/${encodeURIComponent(key)}/sets/${n}`;
function wkStat(row, txt, bad) { const e = row.querySelector(".wks-s"); if (!e) return; e.textContent = txt; e.className = "wks-s" + (bad ? " bad" : txt ? " ok" : ""); clearTimeout(e._t); if (txt === "נשמר") e._t = setTimeout(() => { e.textContent = ""; e.className = "wks-s"; }, 2200); }
async function wkSaveRow(row) {
  if (row._t) { clearTimeout(row._t); row._t = null; }
  const det = row.closest(".wkb"), item = row.closest(".wki"); if (!det || !item) return;
  const spec = wkSpec(det, item), fields = (row.dataset.dirty || "").split(",").filter(Boolean); row.dataset.dirty = "";
  const body = {}; let bad = false;
  fields.forEach((f) => {
    const inp = row.querySelector(`[data-f="${f}"]`); if (!inp) return; const raw = inp.value.trim(); let v;
    if (f === "note") { body.note = raw || null; return; }
    if (raw === "") v = null;
    else if (f === "value" && spec.unit === "cm") v = Number(raw);
    else if (f === "value" && spec.unit === "s" && spec.better === "lower") v = parseTime(raw);
    else v = Number(raw);
    if (v !== null && !(Number.isFinite(v) && (v >= 0 || (f === "value" && spec.unit === "cm")))) { inp.classList.add("bad"); bad = true; return; }
    inp.classList.remove("bad"); body[f] = f === "reps" && v !== null ? Math.round(v) : v;
  });
  if (bad) { wkStat(row, "ערך לא תקין", true); if (!Object.keys(body).length) return; }
  const dn = item.classList.contains("on") ? 1 : 0;
  if (String(dn) !== row.dataset.sd) { body.done = !!dn; row.dataset.sd = String(dn); }
  if (!Object.keys(body).length) return;
  wkStat(row, "שומר…");
  const n = row.dataset.n, key = item.dataset.item;
  try {
    const wid = await wkEnsure(det);
    const w = await wkQueue(wid + ":" + key, () => send("PUT", wkUrl(wid, key, n), body));
    row.dataset.ex = "1"; wkPut(w); wkPatch(w); wkStat(row, "נשמר");
  } catch (e) { row.dataset.sd = String(dn ? 0 : 1); wkStat(row, "לא נשמר", true); toastErr("השמירה נכשלה", e); }
}
function wkSetTick(item, on) { item.classList.toggle("on", on); item.querySelector(".wki-chk").setAttribute("aria-checked", String(on)); }
function wkInput(e) {
  const inp = e.target.closest(".wks [data-f]"); if (!inp) return;
  const row = inp.closest(".wks"), item = row.closest(".wki");
  row.dataset.dirty = Array.from(new Set((row.dataset.dirty || "").split(",").filter(Boolean).concat(inp.dataset.f))).join(",");
  if (e.type === "input" && inp.dataset.f !== "note" && !item.classList.contains("on") && inp.value.trim() !== "") wkSetTick(item, true);
  wkStat(row, e.type === "input" ? "…" : "");
  clearTimeout(row._t);
  if (e.type === "change") wkSaveRow(row); else row._t = setTimeout(() => wkSaveRow(row), 600);
}
async function wkTick(btn) {
  const item = btn.closest(".wki"), on = !item.classList.contains("on"); wkSetTick(item, on);
  for (const row of item.querySelectorAll(".wks")) await wkSaveRow(row);
}
function wkRelabel(item) { item.querySelector(".wki-sets").classList.toggle("multi", item.querySelectorAll(".wks").length > 1); }
function wkAddAttempt(btn) {
  const item = btn.closest(".wki"), det = btn.closest(".wkb"), rows = item.querySelectorAll(".wks");
  const n = Math.max(...Array.from(rows, (r) => Number(r.dataset.n))) + 1; if (n > 20) { toast("אפשר עד 20 ניסיונות.", true); return; }
  item.querySelector(".wki-sets").insertAdjacentHTML("beforeend", wkSetRow(wkSpec(det, item), n, { done: false })); wkRelabel(item);
  const last = item.querySelector(".wks:last-child input"); if (last) last.focus();
}
async function wkDelSet(btn) {
  const row = btn.closest(".wks"), item = row.closest(".wki"), det = row.closest(".wkb"), key = item.dataset.item;
  if (row._t) { clearTimeout(row._t); row._t = null; }
  if (row.dataset.ex) {
    try { const wid = await wkEnsure(det); const w = await wkQueue(wid + ":" + key, () => send("DELETE", wkUrl(wid, key, row.dataset.n))); wkPut(w); wkPatch(w); }
    catch (e) { toastErr("המחיקה נכשלה", e); return; }
  }
  row.remove(); wkRelabel(item);
  if (!Array.from(item.querySelectorAll(".wks")).some((r) => r.dataset.sd === "1")) wkSetTick(item, false);
}
async function wkDelItem(btn) {
  const item = btn.closest(".wki"), det = btn.closest(".wkb"), key = item.dataset.item, wid = Number(det.dataset.wid || 0);
  try {
    for (const r of item.querySelectorAll(".wks[data-ex]")) { const w = await wkQueue(wid + ":" + key, () => send("DELETE", wkUrl(wid, key, r.dataset.n))); wkPut(w); wkPatch(w); }
  } catch (e) { toastErr("המחיקה נכשלה", e); return; }
  if (wid) WK.px[wid] = (WK.px[wid] || []).filter((k) => k !== key);
  item.remove();
}
const wkExMap = () => { if (!WK.exm) { WK.exm = {}; Object.keys(EX_HE).forEach((k) => { const n = EX_HE[k]; if (!(n in WK.exm)) WK.exm[n] = k; }); } return WK.exm; };
function wkFillDatalist() {
  const dl = $("wkExList"); if (!dl || dl.children.length) return;
  dl.innerHTML = Object.keys(wkExMap()).sort((a, b) => a.localeCompare(b, "he")).map((n) => `<option value="${esc(n)}"></option>`).join("");
}
async function wkAddExtra(btn) {
  const det = btn.closest(".wkb"), inp = det.querySelector('[data-f="xname"]'), raw = inp.value.trim();
  if (!raw) { toast("יש לבחור תרגיל.", true); return; }
  let key = wkExMap()[raw];
  if (!key) { const k = raw.toLowerCase().replace(/[\s-]+/g, "_"); if (/^[a-z0-9_]+$/.test(k)) key = k; }
  if (!key) { toast("בחרו תרגיל מהרשימה, או הקלידו מפתח באנגלית.", true); return; }
  const full = "x:" + key;
  if (det.querySelector(`.wki[data-item="${CSS.escape(full)}"]`) || wkSess(det.dataset.wk).items.some((i) => i.key === full)) { toast("התרגיל כבר באימון.", true); return; }
  btn.disabled = true;
  try {
    const wid = await wkEnsure(det); (WK.px[wid] = WK.px[wid] || []).push(full);
    det.querySelector(".wki-list").insertAdjacentHTML("beforeend", wkItem(wkSpecX(full), null));
    inp.value = ""; det.querySelector(".wkx-f").hidden = true;
    const w = det.querySelector(".wki-list .wki:last-child"); if (w) w.scrollIntoView({ block: "nearest", behavior: "smooth" });
  } catch (e) { toastErr("ההוספה נכשלה", e); }
  btn.disabled = false;
}
/* structural actions */
async function wkStructural(fn, okMsg) {
  try { await wkFlush(); await fn(); await wkLoad(true).catch(() => {}); try { const r = await getJson("/api/v1/workouts/day"); WK.day = r.items || []; } catch (e) {} rendered.delete("calendar"); rendered.delete("home"); wkPaintAll(); if (okMsg) toast(okMsg); }
  catch (e) { toastErr("הפעולה נכשלה", e); }
}
const wkRoot = (b) => b.closest(".wkb");
function wkAct(b) {
  const act = b.dataset.act, det = wkRoot(b), key = det && det.dataset.wk, wid = det && Number(det.dataset.wid || 0);
  const dateVal = () => { const i = det.querySelector('[data-f="wdate"]'); return i && i.value; };
  // "" = no time; undefined = typed but not a time (the caller says so instead of saving)
  const timeVal = () => { const i = det.querySelector('[data-f="wtime"]'), raw = ((i && i.value) || "").trim(); if (!raw) return ""; const v = parseHM(raw); return v === null ? undefined : v; };
  const badTime = () => { toast("השעה לא תקינה. כותבים למשל 18:30 או 1830.", true); const i = det.querySelector('[data-f="wtime"]'); if (i) i.focus(); };
  if (act === "wk-tick") wkTick(b);
  else if (act === "wk-add") wkAddAttempt(b);
  else if (act === "wk-delset") wkDelSet(b);
  else if (act === "wk-delitem") wkDelItem(b);
  else if (act === "wk-xopen") { const f = det.querySelector(".wkx-f"); f.hidden = !f.hidden; if (!f.hidden) { wkFillDatalist(); f.querySelector("input").focus(); } }
  else if (act === "wk-xadd") wkAddExtra(b);
  else if (act === "wk-reload") { WK.p = null; wkPlanLoad(); }
  else if (act === "wk-plan") { const d = dateVal(), tm = timeVal(); if (!d) { toast("יש לבחור תאריך.", true); return; } if (tm === undefined) { badTime(); return; } wkStructural(async () => { const body = { date: d, session_key: key }; if (tm) body.start_time = tm; wkPut(await send("POST", "/api/v1/workouts", body)); }, tm ? "האימון שובץ ונכנס ללוח השנה" : "האימון שובץ. אפשר להוסיף שעה כדי שיחסום זמן ביומן"); }
  else if (act === "wk-pick") wkStructural(async () => {
    // own entry: link by id; a Google event has no row here, so the workout just takes its date
    const eid = b.dataset.eid ? Number(b.dataset.eid) : null, body = { date: b.dataset.d, session_key: key };
    if (eid) body.schedule_event_id = eid;
    if (b.dataset.t) body.start_time = b.dataset.t;
    if (b.dataset.uid) body.calendar_uid = b.dataset.uid;
    wkPut(wid ? await send("PATCH", "/api/v1/workouts/" + wid, { date: body.date, schedule_event_id: eid, start_time: body.start_time || null, calendar_uid: body.calendar_uid || null }) : await send("POST", "/api/v1/workouts", body));
  }, "האימון שובץ");
  else if (act === "wk-move") { const d = dateVal(), tm = timeVal(); if (!d) { toast("יש לבחור תאריך.", true); return; } if (tm === undefined) { badTime(); return; } const w = WK.list.find((x) => x.id === wid); wkStructural(async () => { const body = { date: d, start_time: tm || null }; if (w && w.schedule_event_id && w.date !== d) body.schedule_event_id = null; if (w && w.calendar_uid && (w.date !== d || (w.start_time || "") !== (tm || ""))) body.calendar_uid = null; wkPut(await send("PATCH", "/api/v1/workouts/" + wid, body)); }, "המועד עודכן"); }
  else if (act === "wk-unlink") wkStructural(async () => { wkPut(await send("PATCH", "/api/v1/workouts/" + wid, { schedule_event_id: null })); }, "נותק מהיומן");
  else if (act === "wk-del") {
    if (!b.classList.contains("sure")) { const t = b.textContent; b.classList.add("sure"); b.textContent = "למחוק עם כל הנתונים?"; setTimeout(() => { if (b.isConnected) { b.classList.remove("sure"); b.textContent = t; } }, 3500); return; }
    wkStructural(async () => { await send("DELETE", "/api/v1/workouts/" + wid); wkDrop(wid); }, "האימון נמחק");
  }
  else if (act === "wk-done" || act === "wk-skip" || act === "wk-reopen") {
    const st = act === "wk-done" ? "done" : act === "wk-skip" ? "skipped" : "planned";
    wkStructural(async () => { const id = await wkEnsure(det); wkPut(await send("PATCH", "/api/v1/workouts/" + id, { status: st })); }, st === "done" ? "האימון נרשם כבוצע" : st === "skipped" ? "סומן כדילוג" : "האימון נפתח מחדש");
  }
  else if (act === "wk-new") { WK.fresh.add(key); wkPaintAll(); }
}
function wkBind(root) {
  root.addEventListener("click", (e) => { const b = e.target.closest("[data-act^='wk-']"); if (b) wkAct(b); });
  root.addEventListener("input", wkInput); root.addEventListener("change", (e) => { if (e.target.closest(".wks [data-f]")) wkInput(e); });
  root.addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.matches('[data-f="xname"]')) { e.preventDefault(); const b = e.target.parentElement.querySelector("[data-act='wk-xadd']"); if (b) b.click(); } });
  root.addEventListener("toggle", (e) => { const d = e.target; if (d.matches && d.matches("details.wkb")) { WK.open[d.dataset.host + ":" + d.dataset.wk] = d.open; wkSaveOpen(); } }, true);
}
