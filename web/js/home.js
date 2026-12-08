"use strict";

/* ─── HOME (coach home) ─────────────────────── */
const FRIENDLY_LOC = { building_gym: "חדר כושר בבניין", home_bodyweight: "בבית, משקל גוף", big_gym: "חדר כושר גדול", pool: "בריכה", building_pilates: "פילאטיס בבניין", outdoor_run: "ריצה בחוץ" };
const LOC_KEYS = ["building_gym", "home_bodyweight", "big_gym", "pool", "building_pilates", "outdoor_run"];
const locLabel = (k) => FRIENDLY_LOC[k] || String(k).replace(/_/g, " ");
const KIND_LABEL = { focused: "סופרסטים של 25–30 דק'", full: "עד 60 דק'" };
const hm = { debs: [], ans: {}, places: null, prog: null, ci: null, nutP: null, sched: null, nday: null, hday: null, panel: null, sq: null, pollT: null, dayH0: null };
const hhmm = (iso) => String(iso || "").slice(11, 16);
const signed = (v, d = 1) => { if (v == null || !Number.isFinite(v)) return ""; const a = Math.round(Math.abs(v) * 10 ** d) / 10 ** d; return "\u2066" + (a === 0 ? "±" : v > 0 ? "+" : "−") + a + "\u2069"; };
// delta pill: dir "up" = increase is good, "down" = decrease is good, null = neutral
const dpill = (v, text, dir) => { if (v == null || !Number.isFinite(v)) return ""; const z = Math.abs(v) < 1e-9; const cls = z || !dir ? "soft" : ((v > 0) === (dir === "up") ? "up" : "down"); return `<span class="pill ${cls}">${esc(text)}</span>`; };
const ar = (k, v, i) => `<div class="ar"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div>${i ? `<div class="i">${esc(i)}</div>` : ""}</div>`;
const sectionHead = (t, sub) => `<div class="head"><h2>${esc(t)}</h2>${sub || ""}</div>`;
const sectionErr = (t, e, act) => `${sectionHead(t)}${retryBlock("לא ניתן לטעון: " + t, e ? errTxt(e) : "ה-API לא הגיב.", act)}`;

/* debriefs */
function strengthBody(b) {
  const ex = b.exercises || [];
  const lines = ex.map((e) => {
    const top = e.top_set ? `סט שיא ${fmt(e.top_set.weight_kg)} ק"ג × ${e.top_set.reps}` : `${e.total_reps} חזרות בסך הכל`;
    const v = e.vs_previous; let d = "";
    if (v) {
      const parts = [];
      if (e.top_set && v.top_weight_delta_kg != null) parts.push(dpill(v.top_weight_delta_kg, `שיא ${signed(v.top_weight_delta_kg)} ק"ג`, "up"));
      if (v.est_1rm_delta_kg != null) parts.push(dpill(v.est_1rm_delta_kg, `1RM משוער ${signed(v.est_1rm_delta_kg)} ק"ג`, "up"));
      if (!parts.length && v.reps_delta != null) parts.push(dpill(v.reps_delta, `חזרות ${signed(v.reps_delta, 0)}`, "up"));
      d = parts.join("") + `<span class="muted">לעומת ${esc(v.date ? shortDate(dateStr(v.date)) : "הפעם הקודמת")}</span>`;
    } else d = `<span class="pill soft">פעם ראשונה</span>`;
    return `<div class="exl"><div class="t" dir="auto">${esc(exLabel(e))}</div><div class="d"><span>${esc(e.sets)} ${plr(e.sets, "סט", "סטים")} · ${esc(top)}${e.best_est_1rm_kg ? ` · 1RM משוער ${esc(fmt(e.best_est_1rm_kg))} ק"ג` : ""}</span></div><div class="d">${d}</div></div>`;
  }).join("");
  const t = b.totals || {};
  const warn = b.exact_sets_pending ? `<div class="finding warn"><b>מספרי השעון, לפני עריכה.</b> הם יתעדכנו אחרי המשיכה מ-Garmin Connect.</div>` : "";
  return `${warn}${lines || emptyBlock("לא נרשמו סטים", "באימון הזה אין סטים עובדים רשומים.", "dumbbell")}<div class="sumline"><span class="pill soft">${esc(t.working_sets != null ? t.working_sets : 0)} סטים עובדים</span>${t.volume_kg ? `<span class="pill soft">${esc(Math.round(t.volume_kg).toLocaleString("he-IL"))} ק"ג נפח</span>` : ""}${t.avg_hr ? `<span class="pill soft">${esc(fmt(t.avg_hr, 0))} פעימות לדקה בממוצע</span>` : ""}</div>${b.weights_note ? `<div class="hint">${esc(heText(b.weights_note))}</div>` : ""}`;
}
function runBody(b) {
  const lp = b.laps || [], sd = b.slowdowns || [];
  const head = `<div class="ar-grid">${ar("מרחק", b.distance_km != null ? fmt(b.distance_km, 2) + ' ק"מ' : "—", "")}${ar("קצב", b.pace_str ? b.pace_str + ' /ק"מ' : "—", "")}${ar("דופק ממוצע", b.avg_hr != null ? fmt(b.avg_hr, 0) + " פעימות לדקה" : "—", "")}</div>`;
  if (!lp.length) return head;
  const dash = (v, suf) => v == null ? "—" : esc(v) + (suf || "");
  const rows = lp.map((l, i) => {
    const mark = i === b.fastest_lap ? ' <span class="pill up">מהירה</span>' : i === b.slowest_lap ? ' <span class="pill down">איטית</span>' : "";
    return `<tr${l.tiny ? ' class="muted"' : ""}><td>${esc(l.n)}${mark}</td><td class="n">${esc(fmt(l.distance_km, 2))}</td><td class="n">${dash(l.time_str)}</td><td class="n">${dash(l.pace_str)}</td><td class="n">${dash(l.ascent_m)}</td><td class="n">${dash(l.descent_m)}</td><td class="n">${dash(l.power_w)}</td></tr>`;
  }).join("");
  const table = `<div class="scroll" style="margin-top:10px"><table class="pf-t"><thead><tr><th>הקפה</th><th class="n">מרחק</th><th class="n">זמן</th><th class="n">קצב</th><th class="n">עלייה</th><th class="n">ירידה</th><th class="n">הספק</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  const slow = sd.length ? `<div class="hint" style="margin-top:8px">האטות: ${sd.map((x) => `בק"מ ${esc(fmt(x.at_km, 2))} כ-${esc(x.seconds)} שנ'${x.stopped ? " (עצירה)" : x.pace_str ? ", הקצב ירד עד " + esc(x.pace_str) : ""}`).join(" · ")}</div>` : "";
  return head + table + slow;
}
function swimBody(b) {
  const v = b.vs_previous;
  const pd = v && v.pace_delta_sec_per_100m != null ? ` (${Math.abs(v.pace_delta_sec_per_100m)} שנ' ${v.pace_delta_sec_per_100m < 0 ? "מהר יותר" : v.pace_delta_sec_per_100m > 0 ? "לאט יותר" : "זהה"})` : "";
  return `<div class="ar-grid">${ar("מרחק", b.distance_m != null ? fmt(b.distance_m, 0) + " מ'" : "—", v && v.median_distance_m != null ? "חציון " + fmt(v.median_distance_m, 0) + " מ'" : "")}${ar("קצב", b.pace_per_100m_str ? b.pace_per_100m_str + " /100 מ'" : "—", v && v.median_pace_per_100m_str ? "חציון " + v.median_pace_per_100m_str + pd : "")}${ar("דופק ממוצע", b.avg_hr != null ? fmt(b.avg_hr, 0) + " פעימות לדקה" : "—", "")}</div>`;
}
function otherBody(b) {
  return `<div class="ar-grid">${ar("משך", b.duration_min != null ? fmt(b.duration_min, 0) + " דק'" : "—", "")}${ar("דופק ממוצע", b.avg_hr != null ? fmt(b.avg_hr, 0) + " פעימות לדקה" : "—", b.max_hr != null ? "מקסימלי " + fmt(b.max_hr, 0) : "")}${ar("קלוריות", b.calories != null ? fmt(b.calories, 0) + ' קק"ל' : "—", "")}</div>`;
}
const STROKES = [["freestyle", "חתירה"], ["breaststroke", "חזה"], ["backstroke", "גב"], ["butterfly", "פרפר"]];
const isSwim = (d) => /swim/.test(String(d.activity_type || (d.breakdown || {}).activity_type || "").toLowerCase()) || (d.breakdown || {}).kind === "swim";
function scaleHtml(key, n, label, cls) {
  return `<div class="scale ${cls || ""}" data-sc="${key}" role="group" aria-label="${esc(label)}">${Array.from({ length: n }, (_, i) => `<button type="button" data-v="${i + 1}" aria-pressed="false" aria-label="${esc(label)} ${i + 1} מתוך ${n}">${i + 1}</button>`).join("")}</div>`;
}
function debriefCard(d) {
  const b = d.breakdown || {}, kind = b.kind || "other";
  const name = d.activity_name || b.activity_name || sportLabel(d.activity_type || "workout");
  const date = dateStr(d.activity_date || b.date); const tm = (String(d.start_time_local || b.start_time || "").match(/T(\d\d:\d\d)/) || [])[1];
  const sub = [date ? longDate(date) : "", tm || "", b.duration_min != null ? fmt(b.duration_min, 0) + " דק'" : ""].filter(Boolean).join(" · ");
  const body = kind === "strength" ? strengthBody(b) : kind === "running" ? runBody(b) : kind === "swim" ? swimBody(b) : otherBody(b);
  const strokes = isSwim(d) ? `<div class="q" style="margin-top:14px"><span class="lbl">חלוקת סגנונות (% מהשחייה, חייב להסתכם ב-100)</span><div class="strokes">${STROKES.map((s) => `<label>${s[1]}<input class="inp" type="number" min="0" max="100" step="1" inputmode="numeric" data-stroke="${s[0]}" value="25" /></label>`).join("")}</div><div><span class="pill up" data-total>סה"כ 100</span></div></div>` : "";
  return `<div class="card dbc" data-deb="${d.id}">
    <div class="dh"><div><span class="eyebrow">דיבריף</span><h2 dir="auto" style="margin-top:8px">${esc(name)}</h2></div><span class="muted">${esc(sub)}</span></div>
    <div class="dbbody">${body}${strokes}
      <div class="q" style="margin-top:14px"><span class="lbl">איך הרגשת? <span class="hint">1 מותש, 5 מצוין</span></span>${scaleHtml("feeling", 5, "תחושה", "wrapx")}</div>
      <div class="q" style="margin-top:12px"><span class="lbl">כמה קשה היה (RPE)? <span class="hint">1 קל מאוד, 10 מקסימלי</span></span>${scaleHtml("rpe", 10, "קושי", "rpe")}</div>
      <div class="q" style="margin-top:12px"><span class="lbl">נהנית? <span class="hint">1 בכלל לא, 5 אהבתי מאוד</span></span>${scaleHtml("enjoyment", 5, "הנאה", "wrapx")}</div>
      <div class="q" style="margin-top:12px"><label class="lbl" for="pn${d.id}">כאבים או אי-נוחות</label><textarea class="inp" id="pn${d.id}" dir="auto" rows="2" data-f="pain" placeholder="אופציונלי"></textarea></div>
      <div class="q" style="margin-top:12px"><label class="lbl" for="nt${d.id}">הערות</label><textarea class="inp" id="nt${d.id}" dir="auto" rows="2" data-f="notes" placeholder="אופציונלי"></textarea></div>
      <div class="chat-actions" style="margin-top:14px"><button class="btn acc" type="button" data-act="d-save">שמירה</button><button class="btn ghost" type="button" data-act="d-skip">דילוג</button></div>
    </div></div>`;
}
function coachNotesCard(list) {
  return `<div class="card">${sectionHead("הערות המאמן", '<span class="muted">הדיבריפים האחרונים שנענו</span>')}${list.map((d) => {
    const b = d.breakdown || {}; const name = d.activity_name || b.activity_name || sportLabel(d.activity_type || "workout"); const date = dateStr(d.activity_date || b.date);
    return `<details class="insight" style="margin-top:8px"><summary><span dir="auto">${esc(name)}</span> <span class="muted">${esc(date ? shortDate(date) : "")}</span></summary><div class="body" dir="auto">${esc(d.coach_note)}</div></details>`;
  }).join("")}</div>`;
}
async function homeDebriefs() {
  const box = $("hDebriefs"); let pend = [], ans = [];
  try { pend = (await getJson("/api/v1/debriefs?status=pending&limit=20")).debriefs || []; }
  catch (e) { box.innerHTML = `<div class="card">${sectionErr("דיבריפים", e, "h-deb")}</div>`; return; }
  try { ans = ((await getJson("/api/v1/debriefs?status=answered&limit=30")).debriefs || []).filter((d) => d.coach_note).slice(0, 3); } catch (e) {}
  hm.debs = pend; hm.ans = {}; pend.forEach((d) => { hm.ans[d.id] = {}; });
  box.innerHTML = (pend.length ? pend.map(debriefCard).join("") : `<div class="card">${sectionHead("דיבריפים")}${emptyBlock("אין דיבריף ממתין", "אחרי שאימון מסתנכרן מ-Garmin, הפירוט שלו וכמה שאלות קצרות יופיעו כאן.", "dumbbell")}</div>`) + (ans.length ? coachNotesCard(ans) : "");
}
async function saveDebrief(card) {
  const id = Number(card.dataset.deb), a = hm.ans[id] || {}, d = hm.debs.find((x) => x.id === id);
  if (!a.feeling || !a.rpe || !a.enjoyment) { toast("יש לענות קודם על תחושה, קושי והנאה.", true); return; }
  const body = { feeling: a.feeling, rpe: a.rpe, enjoyment: a.enjoyment, pain_notes: card.querySelector('[data-f="pain"]').value.trim() || null, notes: card.querySelector('[data-f="notes"]').value.trim() || null };
  const inputs = card.querySelectorAll("[data-stroke]");
  if (inputs.length && d && isSwim(d)) {
    const sp = {}; let tot = 0; inputs.forEach((i) => { const v = Number(i.value) || 0; sp[i.dataset.stroke] = v; tot += v; });
    if (Math.abs(tot - 100) > 1) { toast("חלוקת הסגנונות חייבת להסתכם ב-100 (כרגע " + tot + ").", true); return; }
    body.swim_strokes = sp;
  }
  const btn = card.querySelector('[data-act="d-save"]'); btn.disabled = true;
  try { await send("POST", `/api/v1/debriefs/${id}/answer`, body); card.querySelector(".dbbody").innerHTML = `<div class="note"><b>נשמר.</b> הערת המאמן תגיע בתוך שעה.</div>`; }
  catch (e) { btn.disabled = false; toastErr("לא ניתן לשמור", e); }
}
async function skipDebrief(card, btn) {
  if (!btn.classList.contains("sure")) { const t = btn.textContent; btn.classList.add("sure"); btn.textContent = "לחצו שוב לדילוג"; setTimeout(() => { if (btn.isConnected) { btn.classList.remove("sure"); btn.textContent = t; } }, 3000); return; }
  try { await send("POST", `/api/v1/debriefs/${Number(card.dataset.deb)}/skip`); card.remove(); toast("דולג"); } catch (e) { toastErr("לא ניתן לדלג", e); }
}

/* today: one day as a calendar, with what was eaten and how the night went */
const agoTxt = (iso) => { const h = (Date.now() - Date.parse(iso)) / 36e5; return h < 48 ? "לפני " + Math.max(1, Math.round(h)) + " שעות" : "לפני " + Math.round(h / 24) + " ימים"; };
function calendarNotice(cal) {
  const out = []; const feed = " היומן מגיע מפיד היומן של שרת הבית.";
  const btn = ` <button class="btn ghost" type="button" data-act="h-refresh" style="padding:5px 12px;font-size:12.5px">רענון יומן</button>`;
  if (cal && cal.error) out.push(`<div class="finding warn"><b>בעיה ביומן:</b> <small dir="auto">${esc(cal.error)}</small>.${esc(feed)}${btn}</div>`);
  else if (cal && !cal.pulled_at) out.push(`<div class="finding warn"><b>היומן מעולם לא סונכרן.</b>${esc(feed)}${btn}</div>`);
  else if (cal && cal.stale) out.push(`<div class="finding warn"><b>היומן ישן</b> (סונכרן לאחרונה ${esc(agoTxt(cal.pulled_at))}).${esc(feed)}${btn}</div>`);
  return out.join("");
}
const DAY_HP = 46, DAY_PX = DAY_HP / 60; // 46px per hour
const MEAL_C = "#e8912d";
const SLEEP_Q = { EXCELLENT: "מצוינת", GOOD: "טובה", FAIR: "סבירה", POOR: "חלשה" };
const HI = {
  meal: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 3v18M4 3v5a3 3 0 0 0 6 0V3M17 21V3c-2.2 1.2-3.5 3.8-3.5 7v3H17"/></svg>',
  egg: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3c3.5 0 6 4.6 6 9a6 6 0 0 1-12 0c0-4.4 2.5-9 6-9z"/></svg>',
  moon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/></svg>',
  cam: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/></svg>',
};
const hmMin = (s) => { const m = /^(\d{2}):(\d{2})/.exec(s || ""); return m ? Number(m[1]) * 60 + Number(m[2]) : null; };
const hrsTxt = (h) => { let a = Math.floor(h), b = Math.round((h - a) * 60); if (b === 60) { a++; b = 0; } return a + ":" + String(b).padStart(2, "0"); };
/* "7:30" or "7.5" or "7" -> hours; null when empty or not a number */
const parseHours = (s) => { const t = String(s).trim(); const m = t.match(/^(\d{1,2}):(\d{2})$/); if (m) return Number(m[1]) + Number(m[2]) / 60; const n = Number(t.replace(",", ".")); return t && Number.isFinite(n) ? n : null; };
const nowHM = () => { const n = new Date(); return String(n.getHours()).padStart(2, "0") + ":" + String(n.getMinutes()).padStart(2, "0"); };
const mealTime = (m) => String(m.eaten_at).slice(11, 16);
function todayHtml(day) {
  return `${sectionHead("היום", `<button class="btn acc dadd-btn" type="button" data-act="h-add">${NI.plus}הוספת אוכל</button>`)}
    ${calendarNotice(day.calendar)}
    <div class="dstats" id="hDayStats"></div>
    <div id="hDayPanel"></div>
    <div id="hDayLine"></div>
    <div style="margin-top:8px"><a href="#calendar">פתיחת לוח השנה &larr;</a></div>
    <div class="sub">אימון להיום</div><div id="hWorkouts"><div class="skeleton" style="height:48px"></div></div>`;
}
async function homeToday() {
  const box = $("hToday"); let day, nd = null, hd = null;
  clearTimeout(hm.pollT);
  try { [day, { day: nd }, hd] = await Promise.all([getJson("/api/v1/schedule/today"), loadNutriToday(), getJson("/api/v1/home/day").catch(() => null)]); }
  catch (e) { box.innerHTML = sectionErr("היום", e, "h-today"); return; }
  hm.sched = day; hm.nday = nd; hm.hday = hd; hm.panel = null;
  box.innerHTML = todayHtml(day); paintDayStats(); paintDayLine(false); homeWorkouts(); dayPoll();
}
function loadNutriToday() {
  if (!hm.nutP) { const t = localISO(new Date()); hm.nutP = Promise.all([getJson("/api/v1/nutrition/day?date=" + t).catch(() => null), getJson("/api/v1/checkin?date=" + t).catch(() => null)]).then(([day, ci]) => { hm.ci = ci; return { day, ci }; }); }
  return hm.nutP;
}
function paintDayStats() {
  const box = $("hDayStats"); if (!box) return;
  const nd = hm.nday, hd = hm.hday || {}, tg = hd.targets || {}, t = (nd && nd.totals) || {}, sl = hd.sleep || {};
  const meals = nd ? (nd.meals || []).length : 0, pend = nd ? nd.pending_meals || 0 : 0, oq = nd ? (nd.open_questions || []).length : 0;
  const n0 = (v) => Math.round(v).toLocaleString("he-IL");
  const bar = (v, goal, c) => goal ? `<span class="bar"><i style="width:${Math.min(100, ((v || 0) / goal) * 100)}%;background:${c}"></i></span>` : "";
  const kc = meals ? t.kcal || 0 : null, pr = meals ? t.protein_g || 0 : null;
  const nutCap = !nd ? "לא ניתן לקרוא את התזונה" : (meals ? `<a href="#nutrition" data-act="h-nut">${meals === 1 ? "ארוחה אחת" : meals + " ארוחות"}</a>` : "עוד לא נרשם אוכל")
    + (pend ? ` <span class="pill warn">${pend} בניתוח</span>` : "") + (oq ? ` <a class="pill warn" href="#nutrition" data-act="h-nut">${oq} ${plr(oq, "שאלה", "שאלות")}</a>` : "");
  const left = tg.protein_target_g && pr != null ? tg.protein_target_g - pr : null;
  const kcal = `<div class="ds"><span class="lbl" style="color:${MEAL_C}">${HI.meal}<span>אכלתי היום</span></span><span class="v">${kc == null ? "—" : n0(kc)}<small>${tg.kcal_target ? "מתוך " + n0(tg.kcal_target) + ' קק"ל' : 'קק"ל'}</small></span>${bar(kc, tg.kcal_target, MEAL_C)}<span class="cap">${nutCap}</span></div>`;
  const prot = `<div class="ds"><span class="lbl" style="color:var(--accent)">${HI.egg}<span>חלבון</span></span><span class="v">${pr == null ? "—" : n0(pr)}<small>${tg.protein_target_g ? "מתוך " + n0(tg.protein_target_g) + " גרם" : "גרם"}</small></span>${bar(pr, tg.protein_target_g, "var(--accent)")}<span class="cap">${left == null ? (tg.protein_target_g ? "" : "לא הוגדר יעד") : left > 0 ? "נשארו " + n0(left) + " גרם" : "היעד הושג"}</span></div>`;
  const w = sl.watch && sl.watch.measured !== false ? sl.watch : null, ci = sl.checkin || {}, q = ci.quality;
  let big = null, cap = [];
  if (ci.hours != null && !w) { big = hrsTxt(Number(ci.hours)); cap.push(sl.watch ? "לפי מה שהזנת (השעון לא מדד)" : "לפי מה שהזנת"); }
  else if (w && w.hours) {
    big = hrsTxt(w.hours);
    if (w.score != null) cap.push(`<span class="pill soft">ציון ${esc(w.score)}${SLEEP_Q[w.qualifier] ? " · " + SLEEP_Q[w.qualifier] : ""}</span>`);
    if (w.start && w.end) cap.push(`<span class="num">${esc(String(w.start).slice(11, 16))}–${esc(String(w.end).slice(11, 16))}</span>`);
  } else cap.push(sl.watch ? "השעון לא מדד את הלילה" : hd.sleep ? "השעון עוד לא סנכרן את הלילה" : "אין נתוני שינה");
  if (q) cap.push(`<span>הרגשה ${esc(q)}/5</span>`);
  cap.push(`<button type="button" class="linkbtn" data-act="h-sleep">${big == null ? "הזנה ידנית" : q ? "עריכה" : "איך הרגשת?"}</button>`);
  const sleep = `<div class="ds ds-sleep"><span class="lbl" style="color:#6b6bd6">${HI.moon}<span>שינה בלילה</span></span><span class="v">${big == null ? "—" : esc(big)}<small>שעות</small></span><span class="cap">${cap.join(" ")}</span></div>`;
  const bn = hd.burn || null, bal = hd.balance_kcal;
  const fire = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3s5 4 5 9a5 5 0 0 1-10 0c0-2 1-3 2-4 0 2 1 3 2 3 0-3-1-5 1-8z"/></svg>';
  let burn = "";
  if (bn) {
    const sgn = bal == null ? "" : (bal > 0 ? "+" : bal < 0 ? "−" : "") + n0(Math.abs(bal));
    const why = bn.complete ? "" : bn.reason === "today" ? "היום עוד לא נגמר" : "השעון לא נענד";
    burn = `<div class="ds ds-burn"><div><span class="lbl" style="color:#d9622b">${fire}<span>נשרף</span></span><span class="v">${bn.total == null ? "—" : n0(bn.total)}<small>קק"ל</small></span></div>`
      + `<div><span class="lbl"><span>מאזן</span></span><span class="v">${bal == null ? "—" : `<span dir="ltr">${sgn}</span>`}<small>${bal == null ? "" : 'קק"ל'}</small></span></div>`
      + `<span class="cap">${why || (bn.resting != null && bn.active != null ? `מנוחה ${n0(bn.resting)} · פעילות ${n0(bn.active)}` : "")}${bn.complete && bal == null ? " · לא נרשם אוכל" : ""}</span></div>`;
  }
  box.innerHTML = kcal + prot + sleep + burn;
}
function paintDayPanel() {
  const box = $("hDayPanel"); if (!box) return;
  if (hm.panel === "add") {
    box.innerHTML = `<div class="dpanel"><label class="lbl" for="hAddCap">מה אכלת?</label>
      <textarea class="inp" id="hAddCap" dir="auto" rows="2" maxlength="500" placeholder="למשל: 2 פרוסות לחם, חביתה מ-2 ביצים, כפית שמן זית"></textarea>
      <div class="dprow"><label class="dpf"><span>שעה</span><input class="inp" id="hAddTime" type="text" inputmode="numeric" value="${nowHM()}" aria-label="שעת האכילה" /></label>
      <label class="btn ghost dcam">${HI.cam}<span id="hAddFileTx">תמונה (לא חובה)</span><input type="file" id="hAddFile" accept="image/*" multiple hidden /></label></div>
      <p class="hint">תיאור לבד מספיק. התיאור קובע מה אכלת, והתמונה רק עוזרת להעריך כמויות. כשיש תמונה, השעה נלקחת ממנה. הניתוח רץ לבד תוך כמה דקות.</p>
      <p class="hint">אוכל קבוע? <a href="#nutrition" data-act="h-nut">בחירה מהרשימה הקבועה</a>: בלי ניתוח, ועם אותם ערכים בכל פעם.</p>
      <div class="chat-actions"><button class="btn acc" type="button" data-act="h-add-save">שמירה</button><button class="btn ghost" type="button" data-act="h-panel-close">ביטול</button></div></div>`;
    $("hAddCap").focus();
  } else if (hm.panel === "sleep") {
    const sl = (hm.hday && hm.hday.sleep) || {}, ci = sl.checkin || {}, w = sl.watch && sl.watch.measured !== false ? sl.watch : null; hm.sq = ci.quality || null;
    box.innerHTML = `<div class="dpanel"><div class="dprow"><label class="dpf"><span>כמה ישנת?</span><input class="inp" id="hSlH" type="text" inputmode="decimal" placeholder="${w && w.hours ? "השעון: " + hrsTxt(w.hours) : "למשל 7:30"}" value="${ci.hours != null ? hrsTxt(Number(ci.hours)) : ""}" aria-label="שעות שינה" /></label></div>
      <div class="q" style="margin-top:10px"><span class="lbl">איך ישנת? <span class="hint">1 גרוע, 5 מצוין</span></span><div class="scale wrapx" id="hSlQ">${[1, 2, 3, 4, 5].map((v) => `<button type="button" data-sq="${v}" aria-pressed="${v === hm.sq}">${v}</button>`).join("")}</div></div>
      ${w && w.hours ? `<p class="hint">השעון כבר מדד ${hrsTxt(w.hours)} שעות, אז אפשר להשאיר את השעות ריקות ולדרג רק איך הרגשת.</p>` : ""}
      <div class="chat-actions"><button class="btn acc" type="button" data-act="h-sleep-save">שמירה</button><button class="btn ghost" type="button" data-act="h-panel-close">ביטול</button></div></div>`;
  } else box.innerHTML = "";
}
function dayChip(e, i) {
  return `<button type="button" class="aev ${calCls(e)} ${isDeadline(e) ? "dl" : ""}" data-act="h-ev" data-i="${i}" title="${esc(calName(e) + " · " + calTime(e))}">${e.all_day ? "" : `<span class="tm">${esc(hhmm(e.start))}</span>`}<span class="tx" dir="auto">${esc(calName(e))}</span>${e.workout ? `<span class="tm">${esc(e.workout.progress.done + "/" + e.workout.progress.required)}${e.workout.status === "done" ? " ✓" : ""}</span>` : ""}</button>`;
}
function paintDayLine(keep) {
  const box = $("hDayLine"), day = hm.sched; if (!box || !day) return;
  const d = day.date, today = localISO(new Date()), evs = day.events || [], PX = DAY_PX, H1 = 1440;
  const prev = $("hDl"), st = keep && prev ? prev.scrollTop : null;
  const chips = [], boxes = [];
  evs.forEach((e, i) => {
    if (e.all_day || isDeadline(e)) { chips.push(dayChip(e, i)); return; }
    const a0 = calMin(e.start, d), b0 = e.end ? calMin(e.end, d) : a0 + 30; boxes.push({ a0, b0, e, i });
  });
  const meals = ((hm.nday && hm.nday.meals) || []).filter((m) => dateStr(m.eaten_at) === d).map((m) => ({ m, t: hmMin(mealTime(m)) })).filter((x) => x.t != null).sort((a, b) => a.t - b.t);
  let H0 = 420; // 07:00, earlier only when something starts before it
  boxes.forEach((x) => { if (x.a0 >= 0 && x.a0 < H0) H0 = Math.floor(x.a0 / 60) * 60; });
  meals.forEach((x) => { if (x.t < H0) H0 = Math.floor(x.t / 60) * 60; });
  const lay = calLanes(boxes.map((x) => { const a = Math.max(x.a0, H0), b = Math.min(Math.max(x.b0, x.a0 + 15), H1), bb = b > a ? b : a + 15; return { a, b: Math.max(bb, a + 30), src: { e: x.e, i: x.i, a, b: bb } }; }));
  const blocks = lay.map((x) => {
    const e = x.src.e, h = Math.max((x.src.b - x.src.a) * PX, 22) - 2, w = 100 / x.n, short = h < 36, t = calTime(e);
    return `<button type="button" class="wev ${calCls(e)}${short ? " short" : ""}" data-act="h-ev" data-i="${x.src.i}" title="${esc(calName(e) + " · " + t + (e.workout ? " · " + e.workout.label : ""))}" style="top:${(x.src.a - H0) * PX}px;height:${h}px;inset-inline-start:calc(${x.lane * w}% + 1px);width:calc(${w}% - 2px);--ln:${h >= 62 ? 2 : 1}"><span class="en" dir="auto">${esc(calName(e))}</span><span class="et">${esc(short ? hhmm(e.start) : t)}${!short && isTraining(e) ? " " + calTag : ""}</span>${e.workout && !short ? `<span class="ew" dir="auto">${esc(e.workout.label)} · ${esc(e.workout.progress.done + "/" + e.workout.progress.required)}${e.workout.status === "done" ? " ✓" : ""}</span>` : ""}</button>`;
  }).join("");
  let last = -1e9;
  const marks = meals.map((x) => {
    let top = (x.t - H0) * PX - 12; if (top < last + 2) top = last + 2; last = top + 24;
    const m = x.m, pend = m.status === "pending", kc = m.totals && m.totals.kcal;
    const tip = (MEAL_HE[m.meal_type] || "ארוחה") + " · " + mealTime(m) + (pend ? " · ממתינה לניתוח" : kc != null ? " · " + Math.round(kc) + ' קק"ל' : "") + (m.caption ? " · " + m.caption : "");
    return `<button type="button" class="dmeal${pend ? " pend" : ""}" data-act="h-nut" style="top:${top}px" title="${esc(tip)}" aria-label="${esc(tip)}">${HI.meal}<span class="num">${esc(mealTime(m))}</span>${!pend && kc != null ? `<b class="num">${esc(Math.round(kc))}</b>` : ""}</button>`;
  }).join("");
  let gut = ""; for (let m = Math.ceil(H0 / 60) * 60, k = 0; m < H1; m += 60, k++) gut += `<span class="${k ? "" : "f"}" style="top:${(m - H0) * PX}px">${calHM(m)}</span>`;
  const nm = new Date().getHours() * 60 + new Date().getMinutes(), H = (H1 - H0) * PX;
  const now = d === today && nm >= H0 ? `<div class="wk-now" style="top:${(nm - H0) * PX}px"></div>` : "";
  box.innerHTML = (chips.length ? `<div class="dl-ad">${chips.join("")}</div>` : "") + (!boxes.length && !chips.length ? '<p class="muted" style="margin:12px 0 0">אין אירועים ביומן היום.</p>' : "")
    + `<div class="dl" id="hDl" style="--hp:${DAY_HP}px"><div class="dl-gut" style="height:${H}px">${gut}</div><div class="dl-col" style="height:${H}px;--ml:${meals.length ? "112px" : "0px"}"><div class="dl-evs">${blocks}</div>${marks}${now}</div></div>`;
  hm.dayH0 = H0;
  const dl = $("hDl"); dl.scrollTop = st != null ? st : d === today ? Math.max(0, (nm - 90 - H0) * PX) : 0;
  dl.querySelectorAll(".wev").forEach((el) => el.classList.toggle("narrow", el.offsetWidth < 74));
}
function dayTick() {
  if (current !== "home" || hm.dayH0 == null) return; const col = document.querySelector("#hDl .dl-col"); if (!col) return;
  const old = col.querySelector(".wk-now"); if (old) old.remove();
  const nm = new Date().getHours() * 60 + new Date().getMinutes();
  if (hm.sched && hm.sched.date === localISO(new Date()) && nm >= hm.dayH0) col.insertAdjacentHTML("beforeend", `<div class="wk-now" style="top:${(nm - hm.dayH0) * DAY_PX}px"></div>`);
}
/* a meal waiting for analysis is checked again every minute while the home page is open */
function dayPoll() {
  clearTimeout(hm.pollT); if (!(hm.nday && hm.nday.pending_meals)) return;
  hm.pollT = setTimeout(() => { if (current === "home" && $("hDayLine")) refreshDayNut(); }, 60000);
}
async function refreshDayNut() {
  hm.nutP = null; const { day } = await loadNutriToday(); hm.nday = day;
  paintDayStats(); paintDayLine(true); renderKpis(); dayPoll();
}
function homeEvent(i) {
  const e = hm.sched && (hm.sched.events || [])[i]; if (!e) return;
  if (e.workout) {
    const k = e.workout.session_key;
    if (document.querySelector(`.wkb[data-host="home"][data-wk="${CSS.escape(k)}"]`)) { WK.want = k; wkGoto(); } else location.hash = "#plan?w=" + encodeURIComponent(k);
    return;
  }
  location.hash = "#calendar";
}
async function homeAddFood(btn) {
  const cap = $("hAddCap").value.trim(), files = Array.from($("hAddFile").files || []);
  if (!cap && !files.length) { toast("כתבו מה אכלתם, או צרפו תמונה.", true); return; }
  const t = parseHM($("hAddTime").value);
  if (!files.length && !t) { toast("השעה לא ברורה. כתבו למשל 13:30.", true); return; }
  btn.disabled = true; btn.textContent = "שומר…";
  try {
    if (files.length) {
      const fd = new FormData(); files.forEach((f, i) => { fd.append("files[]", f, f.name); fd.append("captions[]", i ? "" : cap); });
      const res = await fetch(API_BASE + "/api/v1/meals/upload", { method: "POST", body: fd, mode: "cors" });
      if (!res.ok) { let d = null; try { d = (await res.json()).detail; } catch (e) {} throw new Error(typeof d === "string" ? d : "HTTP " + res.status); }
    } else await send("POST", "/api/v1/meals/text", { caption: cap, eaten_at: localISO(new Date()) + "T" + t });
    hm.panel = null; paintDayPanel(); rendered.delete("nutrition");
    toast("נשמר. הניתוח ירוץ לבד תוך כמה דקות."); refreshDayNut();
  } catch (e) { btn.disabled = false; btn.textContent = "שמירה"; toastErr("השמירה נכשלה", e); }
}
async function homeSaveSleep(btn) {
  const raw = $("hSlH").value, h = parseHours(raw), body = { date: localISO(new Date()) };
  if (raw.trim() && (h == null || h < 0 || h > 24)) { toast("שעות השינה צריכות להיות בין 0 ל-24, למשל 7:30.", true); return; }
  if (h != null) body.sleep_hours = Math.round(h * 100) / 100;
  if (hm.sq) body.sleep_quality = hm.sq;
  if (body.sleep_hours == null && body.sleep_quality == null) { toast("הזינו שעות שינה או דרגו איך ישנתם.", true); return; }
  btn.disabled = true;
  try {
    await send("POST", "/api/v1/checkin", body); hm.panel = null; paintDayPanel(); toast("נשמר");
    hm.hday = await getJson("/api/v1/home/day").catch(() => hm.hday); hm.nutP = null; await loadNutriToday(); paintDayStats(); renderKpis();
  } catch (e) { btn.disabled = false; toastErr("השמירה נכשלה", e); }
}

/* progress */
const cap2 = (t) => `<span>${esc(t)}</span>`;
const tile = (label, big, unit, cap, cls) => `<div class="kpi ${big == null ? "miss" : ""}"><div class="lbl">${esc(label)}</div><div class="big num ${cls || ""}">${big == null ? "—" : esc(big)}${unit ? `<small>${esc(unit)}</small>` : ""}</div><div class="cap">${cap || ""}</div></div>`;
const dayNum = (iso) => Math.floor(Date.parse(iso + "T00:00:00Z") / 864e5);
const numDate = (n) => new Date(n * 864e5).toISOString().slice(0, 10);
function progressHtml(p) {
  const w = p.weight || {}, wa = p.waist || {}, ss = p.sessions || {}, g = w.goal;
  const hasW = (w.series || []).length > 0;
  let tiles = "";
  const vg = w.vs_goal_line_kg;
  tiles += tile("מגמה", w.trend_kg != null ? fmt(w.trend_kg) : null, KG, w.latest ? cap2(`אחרון ${fmt(w.latest.weight_kg)} ק"ג, ${shortDate(w.latest.date)}`) : cap2("אין שקילות עדיין"));
  tiles += tile("מול קו היעד", vg != null ? signed(vg) : null, KG, vg == null ? cap2(g ? "דרושה שקילה" : "לא הוגדר יעד") : `<span class="pill ${vg <= 0 ? "up" : "warn"}">${vg <= 0 ? "מתחת לקו" : "מעל לקו"}</span>${w.expected_today_kg != null ? cap2("קו: " + fmt(w.expected_today_kg) + ' ק"ג') : ""}`, vg == null ? "" : vg <= 0 ? "up" : "down");
  tiles += tile("קצב", w.rate_kg_per_week != null ? signed(w.rate_kg_per_week, 2) : null, 'ק"ג/שבוע', (w.rate_kg_per_week == null ? cap2("דרושות 4+ שקילות ב-3 שבועות") : "") + (w.needed_kg_per_week != null ? cap2("נדרש " + signed(w.needed_kg_per_week, 2) + ' ק"ג/שבוע') : "") + (w.needed_rate_above_safe ? `<span class="pill warn">הקצב הנדרש גבוה מהקצב הבטוח</span>` : ""));
  const dl = w.days_left;
  tiles += tile("נשאר", w.to_go_kg != null ? fmt(w.to_go_kg) : null, KG, dl != null ? cap2(dl > 0 ? "נותרו " + dl + " ימים" : "הגעת לתאריך היעד") : cap2(g ? "" : "לא הוגדר יעד"));
  tiles += tile("מותניים", wa.latest_cm != null ? fmt(wa.latest_cm) : null, CM, wa.latest_cm == null ? cap2("אין מדידה עדיין") : wa.change_cm != null ? dpill(wa.change_cm, signed(wa.change_cm) + ' ס"מ מאז הראשונה', "down") : cap2("מדידה אחת עד כה"));
  const lifts = (p.lifts || []).map((l) => {
    const unit = l.metric === "max_reps" ? "חזרות" : 'ק"ג (1RM משוער)'; const ch = l.sessions && l.sessions.length > 1 && l.latest != null && l.first != null ? l.latest - l.first : null;
    return `<div class="lrow"><span><b>${esc(LIFT_HE[l.key] || l.label)}</b></span><span class="v">${l.latest != null ? esc(fmt(l.latest)) + ` <small class="muted">${unit}</small>` : "—"}</span><span>${ch != null ? dpill(ch, signed(ch) + " מאז הראשון", "up") : '<span class="pill soft">אימון ראשון</span>'}</span></div>`;
  }).join("");
  const tgt = ss.target_per_week || 1;
  const bars = (ss.weeks || []).map((k) => `<div class="wb ${k.met ? "met" : ""} ${k.current ? "cur" : ""}" title="שבוע ${esc(shortDate(k.week_start))}: ${esc(k.sessions)} מתוך ${esc(tgt)}"><b><i style="height:${Math.min(100, (k.sessions / tgt) * 100)}%"></i></b><span>${esc(k.sessions)}</span></div>`).join("");
  const chart = hasW || g ? `<div class="ch sm"><canvas id="hwChart"></canvas></div>${hasW ? "" : `<p class="muted" style="margin:8px 0 0">אין שקילות עדיין. המשקל מגיע לבד מ-Garmin Connect; הקו המקווקו הוא קו היעד.</p>`}` : emptyBlock("אין נתוני משקל עדיין", "כשהשקילות יגיעו מ-Garmin Connect ויוגדר יעד, המגמה וקו היעד יופיעו כאן.");
  return `${sectionHead("התקדמות", '<span class="muted">משקל, הרמות, עקביות</span>')}${chart}
    <div class="kpis tiles" style="margin-top:14px">${tiles}</div>
    <div class="sub">הרמות מפתח</div>${lifts || '<div class="muted">עדיין אין הרמות מפתח רשומות. סקוואט, לחיצת חזה, דדליפט, דדליפט רומני, לחיצת כתפיים ומתח יופיעו אחרי אימון.</div>'}
    <div class="sub">אימונים</div>
    <div class="head" style="margin-bottom:8px"><span><b class="num" style="font-size:22px">${esc(ss.this_week != null ? ss.this_week : 0)} / ${esc(tgt)}</b> <span class="muted">השבוע</span></span><span class="pill ${ss.streak_weeks ? "up" : "soft"}">${esc(ss.streak_weeks || 0)} ${plr(ss.streak_weeks, "שבוע", "שבועות")} ברצף</span></div>
    ${bars ? `<div class="wbars">${bars}</div><div class="hint" style="margin-top:6px">8 השבועות האחרונים, ירוק = היעד הושג, מסומן במסגרת = השבוע.</div>` : ""}`;
}
function drawWeightChart(p) {
  const w = p.weight || {}, g = w.goal, ser = w.series || []; if (!$("hwChart")) return;
  const ds = [];
  if (ser.length) {
    ds.push({ label: "שקילות", data: ser.map((r) => ({ x: dayNum(r.date), y: r.weight_kg })), showLine: false, pointRadius: 3, pointHoverRadius: 5, backgroundColor: cssv("--s6"), borderColor: cssv("--s6"), order: 2 });
    ds.push({ label: "מגמה", data: ser.map((r) => ({ x: dayNum(r.date), y: r.trend_kg })), borderColor: cssv("--accent-2"), backgroundColor: cssv("--accent-2"), borderWidth: 2.5, pointRadius: 0, tension: .25, order: 1 });
  }
  if (g) ds.push({ label: "קו היעד", data: [{ x: dayNum(g.start_date), y: g.start_kg }, { x: dayNum(g.goal_date), y: g.goal_kg }], borderColor: cssv("--s2"), backgroundColor: cssv("--s2"), borderDash: [6, 4], borderWidth: 2, pointRadius: 3, order: 3 });
  const ax = axes({ x: { type: "linear", ticks: { callback: (v) => shortDate(numDate(v)), color: cssv("--ink-3"), font: { size: 11 }, maxTicksLimit: 6, maxRotation: 0 } }, y: { title: { display: true, text: KG, color: cssv("--ink-3") }, grace: "8%" } });
  mk("home", "hwChart", { type: "line", data: { datasets: ds }, options: chartBase({ interaction: { mode: "nearest", intersect: false }, plugins: { legend: legendOpts(), tooltip: tooltipOpts({ title: (it) => shortDate(numDate(it[0].parsed.x)), label: (it) => ` ${it.dataset.label}: ${fmt(it.parsed.y, 1)} ק"ג` }) }, scales: ax }) });
}
async function homeProgress() {
  const box = $("hProgress"); destroyView("home");
  try { hm.prog = await getJson("/api/v1/home/progress"); } catch (e) { hm.prog = null; box.innerHTML = sectionErr("התקדמות", e, "h-prog"); renderKpis(); return; }
  box.innerHTML = progressHtml(hm.prog); drawWeightChart(hm.prog); renderKpis();
}

/* compact KPIs + workouts */
function renderKpis() {
  const h = state.history, snap = state.snap || {}; const box = $("kpis"); if (!box) return;
  const lastOf = (k, snapKeys) => { const sv = num(first(snap, snapKeys)); if (sv != null) return { v: sv, d: dateStr(first(snap, ["date", "as_of"])) }; for (let i = h.length - 1; i >= 0 && i > h.length - 22; i--) if (h[i][k] != null) return { v: h[i][k], d: h[i].date }; return null; };
  const rhr = lastOf("restingHr", ["resting_hr", "rhr"]), stp = lastOf("steps", ["total_steps", "steps"]);
  const c = (r, empty) => r ? cap2(r.d ? shortDate(r.d) : "אחרון") : cap2(empty);
  const wt = hm.prog && hm.prog.weight; // sleep has moved into the day card
  box.innerHTML = tile("דופק מנוחה", rhr ? fmt(rhr.v, 0) : null, BPM, c(rhr, "אין קריאה עדיין"))
    + tile("צעדים", stp ? Math.round(stp.v).toLocaleString("he-IL") : null, "", c(stp, "אין נתוני צעדים"))
    + tile("מגמת משקל", wt && wt.trend_kg != null ? fmt(wt.trend_kg) : null, KG, cap2(wt && wt.latest ? "אחרון " + shortDate(wt.latest.date) : "אין שקילות עדיין"));
}
function renderRecent() {
  const w = state.workouts.slice(-6).reverse();
  $("recentWorkouts").innerHTML = w.length ? w.map((r) => `<div class="row"><div class="badge" style="background:${sportColor(r.type)}">${esc(sportLabel(r.type).charAt(0))}</div><div><div class="n" dir="auto">${esc(r.name)}</div><div class="s">${esc(shortDate(r.date))} &middot; ${esc(sportLabel(r.type))}</div></div><div><div class="v">${r.durMin != null ? esc(fmt(r.durMin, 0)) + " דק'" : "—"}</div><div class="c">${r.avgHr != null ? esc(fmt(r.avgHr, 0)) + " פעימות לדקה" : r.distKm ? esc(fmt(r.distKm)) + ' ק"מ' : ""}</div></div></div>`).join("")
    : emptyBlock("אין אימונים עדיין", "פעילויות Garmin שסונכרנו יופיעו כאן.", "dumbbell");
}
function renderHome() {
  paintBanner();
  const today = localISO(new Date());
  $("homeTitle").textContent = new Date(today + "T00:00:00Z").toLocaleDateString("he-IL", { weekday: "long", month: "long", day: "numeric", timeZone: "UTC" });
  const h = state.history, latest = h.length ? h[h.length - 1].date : "", age = latest ? Math.round((Date.parse(today) - Date.parse(latest)) / 864e5) : null;
  $("homeMeta").innerHTML = age != null && age > 2 ? `<span class="pill warn">סנכרון Garmin אחרון לפני ${age} ימים</span>` : "";
  hm.nutP = null; hm.ci = null;
  if (!state.apiOk) { $("hDebriefs").innerHTML = ""; $("hToday").innerHTML = emptyBlock("ה-API של הבריאות לא מחובר", "דף הבית צריך את ה-API בשביל דיבריפים, לוח היום והתקדמות. נסו שוב כשהוא יחזור.", "cloud", false); $("hProgress").innerHTML = ""; renderKpis(); renderRecent(); return; }
  homeDebriefs(); homeToday(); homeProgress(); renderRecent(); renderKpis(); loadNutriToday().then(renderKpis);
}
async function homeRefreshCal(btn) {
  btn.disabled = true; btn.textContent = "מרענן…";
  try { await send("POST", "/api/v1/schedule/refresh"); toast("היומן רוענן"); } catch (e) { toastErr("הרענון נכשל", e); }
  homeToday();
}

/* places editor (Plan view) */
const pl = { items: null, err: null, edit: null };
async function loadPlaces() {
  try { const r = await getJson("/api/v1/places"); pl.items = r.items || []; pl.err = null; hm.places = r; } catch (e) { pl.err = e; pl.items = pl.items || []; }
}
function placeForm(p) {
  p = p || {}; const locs = new Set(p.locations || []);
  return `<div class="pform" data-pf="${p.id != null ? p.id : "new"}">
    <label class="f"><span class="lbl">שם</span><input class="inp" data-pf-f="name" dir="auto" maxlength="120" value="${esc(p.name || "")}" /></label>
    <label class="f"><span class="lbl">דקות נסיעה</span><input class="inp" data-pf-f="travel" type="number" min="0" max="180" inputmode="numeric" value="${esc(p.travel_min != null ? p.travel_min : 0)}" /></label>
    <label class="f wide"><span class="lbl">מילות התאמה, מופרדות בפסיקים</span><input class="inp" data-pf-f="terms" dir="auto" value="${esc((p.match_terms || []).join(", "))}" /><span class="hint">מילים שמופיעות בכותרות או במיקומים של אירועים ביומן. אירוע שמכיל אחת מהן נחשב כנמצא במקום הזה.</span></label>
    <div class="f wide"><span class="lbl">מקומות אימון כאן</span><div class="chips">${LOC_KEYS.map((k) => `<button type="button" class="chip" data-loc="${k}" aria-pressed="${locs.has(k)}">${esc(locLabel(k))}</button>`).join("")}</div></div>
    <label class="f"><span class="lbl">בית</span><span class="inline"><input type="checkbox" data-pf-f="home" ${p.is_home ? "checked" : ""} style="width:20px;height:20px;accent-color:var(--accent)" /><span class="muted">המקום שבו היום מתחיל ונגמר</span></span></label>
    <label class="f wide"><span class="lbl">הערות</span><textarea class="inp" data-pf-f="notes" dir="auto" rows="2" maxlength="2000">${esc(p.notes || "")}</textarea></label>
    <div class="chat-actions wide"><button class="btn acc" type="button" data-act="pl-save">שמירת מקום</button><button class="btn ghost" type="button" data-act="pl-cancel">ביטול</button></div></div>`;
}
function renderPlaces() {
  const box = $("placesCard"); if (!box) return;
  if (pl.items === null) { box.innerHTML = `${sectionHead("איפה אני מתאמן")}<div class="skeleton" style="height:80px"></div>`; loadPlaces().then(renderPlaces); return; }
  const rows = pl.items.map((p) => pl.edit === p.id ? placeForm(p) : `<div class="plc"><div class="head" style="margin:0"><b dir="auto">${esc(p.name)}</b><span class="chat-actions"><button class="btn ghost" type="button" data-act="pl-edit" data-id="${p.id}" style="padding:6px 14px">עריכה</button><button class="btn ghost" type="button" data-act="pl-del" data-id="${p.id}" style="padding:6px 14px">מחיקה</button></span></div>
      <div class="chips">${p.is_home ? '<span class="pill acc">בית</span>' : ""}<span class="pill soft">${esc(p.travel_min)} דק' נסיעה</span>${(p.locations || []).map((l) => `<span class="pill soft">${esc(locLabel(l))}</span>`).join("")}</div>
      ${(p.match_terms || []).length ? `<div class="chips">${p.match_terms.map((t) => `<span class="xchip" dir="auto">${esc(t)}</span>`).join("")}</div>` : '<div class="muted">אין מילות התאמה, ולכן אף אירוע ביומן לא מתאים למקום הזה.</div>'}
      ${p.notes ? `<div class="muted" dir="auto">${esc(p.notes)}</div>` : ""}</div>`).join("");
  box.innerHTML = `${sectionHead("איפה אני מתאמן", '<button class="btn ghost" type="button" data-act="pl-add" style="padding:6px 14px">הוספת מקום</button>')}
    <p class="muted" style="margin:-6px 0 10px">מקומות הופכים אירועים ביומן לידיעה איפה אתם נמצאים, ולכן לחלונות הפנויים יש אפשרויות מציאותיות. מילות התאמה הן מילים שמופיעות בכותרות או במיקומים של אירועים ביומן.</p>
    ${pl.err ? retryBlock("לא ניתן לטעון מקומות", errTxt(pl.err), "pl-reload") : ""}${pl.edit === "new" ? placeForm(null) : ""}${rows || (pl.edit === "new" || pl.err ? "" : '<div class="muted">אין מקומות עדיין. הוסיפו מקום כדי לקבל אפשרויות מיקום בחלונות הפנויים.</div>')}`;
}
async function savePlace(form) {
  const f = (k) => form.querySelector(`[data-pf-f="${k}"]`); const id = form.dataset.pf;
  const body = { name: f("name").value.trim(), match_terms: f("terms").value.split(",").map((t) => t.trim()).filter(Boolean), locations: Array.from(form.querySelectorAll("[data-loc]")).filter((b) => b.getAttribute("aria-pressed") === "true").map((b) => b.dataset.loc), travel_min: Number(f("travel").value) || 0, is_home: f("home").checked, notes: f("notes").value.trim() || null };
  if (!body.name) { toast("למקום חייב להיות שם.", true); return; }
  const btn = form.querySelector('[data-act="pl-save"]'); btn.disabled = true;
  try { await send(id === "new" ? "POST" : "PUT", id === "new" ? "/api/v1/places" : "/api/v1/places/" + id, body); pl.edit = null; await loadPlaces(); rendered.delete("home"); renderPlaces(); toast("המקום נשמר"); }
  catch (e) { btn.disabled = false; toastErr("השמירה נכשלה", e); }
}
async function deletePlace(id, btn) {
  if (!btn.classList.contains("sure")) { const t = btn.textContent; btn.classList.add("sure"); btn.textContent = "למחוק?"; setTimeout(() => { if (btn.isConnected) { btn.classList.remove("sure"); btn.textContent = t; } }, 3000); return; }
  try { await send("DELETE", "/api/v1/places/" + id); await loadPlaces(); rendered.delete("home"); renderPlaces(); toast("המקום נמחק"); } catch (e) { toastErr("המחיקה נכשלה", e); }
}
function initHome() {
  $("v-home").addEventListener("click", (e) => {
    const sc = e.target.closest(".scale[data-sc] button");
    if (sc) { const card = sc.closest("[data-deb]"), grp = sc.parentElement; const a = hm.ans[Number(card.dataset.deb)] = hm.ans[Number(card.dataset.deb)] || {}; a[grp.dataset.sc] = Number(sc.dataset.v); grp.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === sc))); return; }
    const sq = e.target.closest("#hSlQ [data-sq]");
    if (sq) { const v = Number(sq.dataset.sq); hm.sq = hm.sq === v ? null : v; sq.parentElement.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(Number(x.dataset.sq) === hm.sq))); return; }
    const b = e.target.closest("[data-act]"); if (!b) return; const act = b.dataset.act, card = b.closest("[data-deb]");
    if (act === "d-save") saveDebrief(card); else if (act === "d-skip") skipDebrief(card, b);
    else if (act === "h-refresh") homeRefreshCal(b);
    else if (act === "h-add" || act === "h-sleep") { const p = act === "h-add" ? "add" : "sleep"; hm.panel = hm.panel === p ? null : p; paintDayPanel(); }
    else if (act === "h-panel-close") { hm.panel = null; paintDayPanel(); }
    else if (act === "h-add-save") homeAddFood(b); else if (act === "h-sleep-save") homeSaveSleep(b);
    else if (act === "h-ev") homeEvent(Number(b.dataset.i));
    else if (act === "h-nut") { nut.date = localISO(new Date()); rendered.delete("nutrition"); if (b.tagName !== "A") location.hash = "#nutrition"; }
    else if (act === "h-deb") homeDebriefs(); else if (act === "h-today") homeToday(); else if (act === "h-prog") homeProgress();
  });
  $("v-home").addEventListener("change", (e) => {
    if (e.target.id !== "hAddFile") return; const n = e.target.files.length;
    $("hAddFileTx").textContent = n ? (n === 1 ? "תמונה אחת" : n + " תמונות") : "תמונה (לא חובה)";
  });
  $("v-home").addEventListener("input", (e) => {
    if (!e.target.matches("[data-stroke]")) return; const card = e.target.closest("[data-deb]"); let t = 0; card.querySelectorAll("[data-stroke]").forEach((i) => { t += Number(i.value) || 0; });
    const pill = card.querySelector("[data-total]"); pill.textContent = "סה\"כ " + Math.round(t * 10) / 10; pill.className = "pill " + (Math.abs(t - 100) <= 1 ? "up" : "warn");
  });
  $("placesCard").addEventListener("click", (e) => {
    const chip = e.target.closest("[data-loc]"); if (chip) { chip.setAttribute("aria-pressed", String(chip.getAttribute("aria-pressed") !== "true")); return; }
    const b = e.target.closest("[data-act]"); if (!b) return; const act = b.dataset.act;
    if (act === "pl-add") { pl.edit = "new"; renderPlaces(); } else if (act === "pl-edit") { pl.edit = Number(b.dataset.id); renderPlaces(); }
    else if (act === "pl-cancel") { pl.edit = null; renderPlaces(); } else if (act === "pl-save") savePlace(b.closest("[data-pf]"));
    else if (act === "pl-del") deletePlace(Number(b.dataset.id), b); else if (act === "pl-reload") { pl.items = null; renderPlaces(); }
  });
}
