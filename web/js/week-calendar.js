"use strict";

/* ─── CALENDAR (week) ────────────────────────── */
const CAL_DOW = ["א׳", "ב׳", "ג׳", "ד׳", "ה׳", "ו׳", "ש׳"];
const CAL_DOWF = ["ראשון", "שני", "שלישי", "רביעי", "חמישי", "שישי", "שבת"];
const CAL_KINDS = ["work", "study", "personal", "social", "training", "other"];
const KIND_HE = { work: "עבודה", study: "לימודים", personal: "אישי", social: "חברתי", training: "אימון", other: "אחר" };
const CAT_HE = { class: "שיעור", exam: "מבחן", deadline: "הגשה", calendar: "לוח שנה", event: "אירוע" };
const CAL_HP = 52, CAL_PX = CAL_HP / 60; // 52px per hour
const cal = { start: null, sel: null, data: null, mine: {}, err: null, tok: 0, form: null, free: false, h0: 420 };
try { cal.free = localStorage.getItem("health-cal-free") === "1"; } catch (e) {}
const calDow = (iso) => new Date(iso + "T00:00:00Z").getUTCDay();
const calWeekStart = (iso) => shiftDate(iso, -calDow(iso));
const calMin = (iso, day) => (dayNum(String(iso).slice(0, 10)) - dayNum(day)) * 1440 + Number(String(iso).slice(11, 13)) * 60 + Number(String(iso).slice(14, 16));
const calHM = (m) => String(Math.floor(m / 60) % 24).padStart(2, "0") + ":" + String(m % 60).padStart(2, "0");
const isDeadline = (e) => !e.all_day && (e.category === "deadline" || e.blocks === false);
const isTraining = (e) => (e.source === "mine" && e.kind === "training") || e.source === "workout" || !!(e.training_for && e.training_for.length);
const calCls = (e) => e.source === "workout" ? "cc-training" : e.source === "mine" ? "cc-" + (CAL_KINDS.includes(e.kind) ? e.kind : "other") : e.source === "study" ? (["class", "exam", "deadline"].includes(e.category) ? "cc-" + e.category : e.category === "calendar" ? "cc-calendar" : "cc-feed") : "cc-google";
const calLabel = (e) => e.source === "workout" ? "אימון מתוכנן" : e.source === "mine" ? KIND_HE[CAL_KINDS.includes(e.kind) ? e.kind : "other"] : e.source === "study" ? (CAT_HE[e.category] || "אירוע") : "יומן גוגל";
const calPill = (e) => `<span class="pill soft cpill ${calCls(e)}"><i class="dot"></i>${esc(calLabel(e))}</span>`;
const calTime = (e) => e.all_day ? "כל היום" : hhmm(e.start) + (e.end ? "–" + hhmm(e.end) : "");
const calName = (e) => e.title || "ללא כותרת";
const calDayEvs = (d) => { const day = cal.data && cal.data.days.find((x) => x.date === d); return day ? day.events || [] : []; };
const wkTagCal = (e) => (e.workout ? `<span class="wtag" dir="auto">${esc(e.workout.label)} · ${esc(e.workout.progress.done + "/" + e.workout.progress.required)}${e.workout.status === "done" ? " ✓" : ""}</span>` : "");
const calTag = '<span class="ctag">התחייבות</span>';
function calTitle() {
  const a = cal.start, b = shiftDate(a, 6);
  const f = (d, o) => new Date(d + "T00:00:00Z").toLocaleDateString("he-IL", Object.assign({ timeZone: "UTC" }, o));
  if (a.slice(0, 7) === b.slice(0, 7)) return f(a, { month: "long", year: "numeric" });
  if (a.slice(0, 4) === b.slice(0, 4)) return f(a, { month: "long" }) + " – " + f(b, { month: "long", year: "numeric" });
  return f(a, { month: "short", year: "numeric" }) + " – " + f(b, { month: "short", year: "numeric" });
}
function calLegend() {
  const it = (cls, t, k) => `<span class="${cls}"><i class="sw ${k || ""}"></i>${esc(t)}</span>`;
  $("calLegend").innerHTML = ["work", "study", "personal", "social", "other"].map((k) => it("cc-" + k, KIND_HE[k])).join("")
    + it("cc-training", "אימון (התחייבות)") + it("cc-class", "שיעור") + it("cc-exam", "מבחן") + it("cc-deadline", "הגשה או בוחן (לא חוסמים)", "out") + it("cc-google", "יומן גוגל") + `<span><i class="sw free"></i>זמן פנוי</span>`;
}
function calNotices() {
  const c = cal.data && cal.data.calendar; if (!c) { $("calNotes").innerHTML = ""; return; }
  const out = [];
  if (c.error || c.stale) out.push(esc("יומן גוגל לא מסונכרן") + (c.error ? `<small dir="auto">${esc(c.error)}</small>` : ""));
  if (!(c.study_feed && c.study_feed.found)) out.push(esc("פיד השיעורים והמבחנים לא נמצא"));
  $("calNotes").innerHTML = out.map((t) => `<div class="cal-note">${t}</div>`).join("");
}
function calAgendaItem(e, i, d) {
  const dl = isDeadline(e);
  return `<button type="button" class="cev ${calCls(e)} ${dl ? "dl" : ""}" data-act="cal-open" data-d="${d}" data-i="${i}"><span class="ct">${esc(calTime(e))}</span><span class="cn" dir="auto">${esc(calName(e))}</span><span class="cm">${calPill(e)}${isTraining(e) ? calTag : ""}${wkTagCal(e)}${dl ? "<span>לא חוסם זמן פנוי</span>" : ""}${e.location ? `<span dir="auto">${esc(e.location)}</span>` : ""}</span></button>`;
}
function calChip(e, i, d) {
  const dl = isDeadline(e);
  return `<button type="button" class="aev ${calCls(e)} ${dl ? "dl" : ""}" data-act="cal-open" data-d="${d}" data-i="${i}" title="${esc(calName(e) + " · " + calTime(e))}">${e.all_day ? "" : `<span class="tm">${esc(hhmm(e.start))}</span>`}<span class="tx" dir="auto">${esc(calName(e))}</span></button>`;
}
function calPhone(days) {
  const today = localISO(new Date());
  const chips = days.map((d) => `<button type="button" class="cday ${d.date === today ? "today" : ""}" data-act="cal-day" data-d="${d.date}" aria-pressed="${d.date === cal.sel}" aria-label="${esc(longDate(d.date))}"><span>${CAL_DOW[calDow(d.date)]}</span><b>${Number(d.date.slice(8))}</b>${(d.events || []).length ? "<i></i>" : ""}</button>`).join("");
  const day = days.find((d) => d.date === cal.sel) || days[0], evs = day.events || [];
  const top = evs.map((e, i) => [e, i]).filter((x) => x[0].all_day || isDeadline(x[0])).map((x) => calChip(x[0], x[1], day.date));
  const items = evs.map((e, i) => ({ t: calMin(e.start, day.date), e, i })).filter((x) => !x.e.all_day && !isDeadline(x.e))
    .concat(cal.free ? (day.slots || []).map((s) => ({ t: calMin(s.start, day.date), s })) : []).sort((a, b) => a.t - b.t || (a.s ? -1 : 1));
  const rows = items.map((x) => x.s ? `<button type="button" class="cfree" data-act="cal-add" data-d="${day.date}" data-t="${hhmm(x.s.start)}">פנוי ${hhmm(x.s.start)}–${hhmm(x.s.end)} · ${esc(x.s.minutes)} דק'</button>` : calAgendaItem(x.e, x.i, day.date));
  return `<div class="cal-phone"><div class="cdays">${chips}</div><div class="cdaylabel">${esc(longDate(day.date))}${day.date === today ? " · היום" : ""}</div>
    ${top.length ? `<div class="cad-top">${top.join("")}</div>` : ""}<div class="cagenda">${rows.join("") || (top.length ? "" : '<div class="muted">אין אירועים ביום הזה.</div>')}</div>
    <button class="btn acc cadd" type="button" data-act="cal-add" data-d="${day.date}">+ הוסף</button></div>`;
}
function calLanes(items) {
  items.sort((x, y) => x.a - y.a || y.b - x.b);
  let cl = [], cEnd = -1, ends = [];
  const flush = () => { const n = Math.max(...cl.map((x) => x.lane)) + 1; cl.forEach((x) => { x.n = n; }); cl = []; ends = []; cEnd = -1; };
  items.forEach((it) => { if (cl.length && it.a >= cEnd) flush(); let l = ends.findIndex((en) => en <= it.a); if (l < 0) l = ends.length; ends[l] = it.b; it.lane = l; cl.push(it); cEnd = Math.max(cEnd, it.b); });
  if (cl.length) flush();
  return items;
}
function calNowLine(h0) {
  const n = new Date(), m = n.getHours() * 60 + n.getMinutes();
  return m >= h0 && m < 1440 ? `<div class="wk-now" style="top:${(m - h0) * CAL_PX}px"></div>` : "";
}
function calWide(days) {
  const today = localISO(new Date()), H1 = 1440;
  let H0 = 420; // 07:00, earlier only when an entry starts before it
  days.forEach((d) => (d.events || []).forEach((e) => { if (e.all_day || isDeadline(e)) return; const a = calMin(e.start, d.date); if (a >= 0 && a < H0) H0 = Math.floor(a / 60) * 60; }));
  cal.h0 = H0;
  const head = days.map((d) => `<div class="wk-hc ${d.date === today ? "today" : ""}" aria-label="${esc("יום " + CAL_DOWF[calDow(d.date)] + ", " + longDate(d.date))}"><span class="dn">${CAL_DOW[calDow(d.date)]}</span><b class="dd">${Number(d.date.slice(8))}</b></div>`).join("");
  const strips = [], cols = [];
  days.forEach((d) => {
    const evs = d.events || [], strip = [], boxes = [];
    evs.forEach((e, i) => {
      if (e.all_day || isDeadline(e)) { strip.push(calChip(e, i, d.date)); return; }
      const a0 = calMin(e.start, d.date), b0 = e.end ? calMin(e.end, d.date) : a0 + 30;
      const a = Math.max(a0, H0), b = Math.min(Math.max(b0, a0 + 15), H1);
      boxes.push({ a, b: b > a ? b : a + 15, e, i });
    });
    const lay = calLanes(boxes.map((x) => ({ a: x.a, b: Math.max(x.b, x.a + 30), src: x })));
    const blocks = lay.map((x) => {
      const e = x.src.e, h = Math.max((x.src.b - x.src.a) * CAL_PX, 22) - 2, w = 100 / x.n, t = calTime(e);
      const short = h < 40, lines = h >= 84 ? 3 : h >= 54 ? 2 : 1, loc = !short && e.location && h >= 8 + lines * 15 + 30;
      return `<button type="button" class="wev ${calCls(e)}${short ? " short" : ""}" data-act="cal-open" data-d="${d.date}" data-i="${x.src.i}" title="${esc(calName(e) + " · " + t + (e.location ? " · " + e.location : "") + (isTraining(e) ? " · התחייבות" : "") + (e.workout ? " · " + e.workout.label + " " + e.workout.progress.done + "/" + e.workout.progress.required : ""))}" style="top:${(x.src.a - H0) * CAL_PX}px;height:${h}px;inset-inline-start:calc(${x.lane * w}% + 1px);width:calc(${w}% - 2px);--ln:${lines}"><span class="en" dir="auto">${esc(calName(e))}</span>${short ? `<span class="et">${esc(hhmm(e.start))}</span>` : `<span class="et">${esc(t)}${isTraining(e) ? " " + calTag : ""}</span>`}${e.workout && !short ? `<span class="ew" dir="auto">${esc(e.workout.label)} · ${esc(e.workout.progress.done + "/" + e.workout.progress.required)}${e.workout.status === "done" ? " ✓" : ""}</span>` : ""}${loc ? `<span class="el" dir="auto">${esc(e.location)}</span>` : ""}</button>`;
    }).join("");
    const slots = cal.free ? (d.slots || []).map((s) => { const a = Math.max(calMin(s.start, d.date), H0), b = Math.min(calMin(s.end, d.date), H1); return b > a ? `<div class="wfs" title="${esc(s.minutes + " דק' פנויות · " + hhmm(s.start) + "–" + hhmm(s.end))}" style="top:${(a - H0) * CAL_PX}px;height:${(b - a) * CAL_PX}px"></div>` : ""; }).join("") : "";
    strips.push(`<div class="wk-ac">${strip.join("")}</div>`);
    cols.push(`<div class="wk-col ${d.date === today ? "today" : ""}" data-d="${d.date}" style="height:${(H1 - H0) * CAL_PX}px">${slots}${blocks}${d.date === today ? calNowLine(H0) : ""}</div>`);
  });
  let gut = ""; for (let m = Math.ceil(H0 / 60) * 60, k = 0; m < H1; m += 60, k++) gut += `<span class="${k ? "" : "f"}" style="top:${(m - H0) * CAL_PX}px">${calHM(m)}</span>`;
  return `<div class="cal-wide"><div class="wk" id="calWk" style="--hp:${CAL_HP}px"><div class="wk-row wk-head"><div class="wk-hc"></div>${head}</div><div class="wk-row wk-ad"><div class="wk-gl">כל היום</div>${strips.join("")}</div><div class="wk-row wk-body"><div class="wk-gut" style="height:${(H1 - H0) * CAL_PX}px">${gut}</div>${cols.join("")}</div></div></div>`;
}
function calFit() { document.querySelectorAll("#calBody .wev").forEach((el) => { el.classList.toggle("narrow", el.offsetWidth < 74); }); }
function calTick() { if (current !== "calendar" || !cal.data) return; const col = document.querySelector("#calBody .wk-col.today"); if (!col) return; const old = col.querySelector(".wk-now"); if (old) old.remove(); col.insertAdjacentHTML("beforeend", calNowLine(cal.h0)); }
function calPaint(keepScroll) {
  $("calTitle").textContent = calTitle(); $("calFreeBtn").setAttribute("aria-pressed", String(cal.free));
  const body = $("calBody");
  if (cal.err || !cal.data) { $("calNotes").innerHTML = ""; body.innerHTML = retryBlock("לא ניתן לטעון את לוח השנה", cal.err ? errTxt(cal.err) : "ה-API לא הגיב.", "cal-reload"); return; }
  calNotices();
  const days = cal.data.days; if (!days.some((d) => d.date === cal.sel)) cal.sel = days[0].date;
  const prev = $("calWk"), st = keepScroll && prev ? prev.scrollTop : 0;
  body.innerHTML = calPhone(days) + calWide(days);
  const wk = $("calWk"); if (wk) { wk.scrollTop = keepScroll ? st : (420 - cal.h0) * CAL_PX; calFit(); }
}
async function calLoad() {
  const tok = ++cal.tok, start = cal.start;
  $("calTitle").textContent = calTitle(); $("calBody").innerHTML = '<div class="skeleton" style="height:260px"></div>';
  wkTpl().catch(() => {});
  if (!hm.places) getJson("/api/v1/places").then((r) => { hm.places = r; }).catch(() => {});
  try {
    const [w, ev] = await Promise.all([getJson("/api/v1/schedule/week?start=" + start), getJson(`/api/v1/schedule/events?start=${start}&end=${shiftDate(start, 6)}`).catch(() => null)]);
    if (tok !== cal.tok) return;
    cal.data = w; cal.err = null; cal.mine = {}; ((ev && ev.items) || []).forEach((r) => { cal.mine[r.id] = r; });
  } catch (e) { if (tok !== cal.tok) return; cal.data = null; cal.err = e; }
  calPaint(false);
}
function renderCalendar() {
  const today = localISO(new Date());
  if (!cal.start) { cal.start = calWeekStart(today); cal.sel = today; }
  calLegend();
  if (!state.apiOk) { $("calBody").innerHTML = emptyBlock("ה-API של הבריאות לא מחובר", "לוח השנה צריך את ה-API. נסו שוב כשהוא יחזור.", "cloud", false); return; }
  calLoad(); calFeedLoad();
}
/* the subscribable workout calendar: Google reads it from the address (one-way; Google refreshes it every few hours) */
async function calFeedLoad() {
  const box = $("calFeedB"); if (!box) return;
  let url = null; try { url = (await getJson("/api/v1/schedule/feed-url")).url; } catch (e) { box.textContent = "לא ניתן לקרוא את הכתובת כרגע."; return; }
  if (!url) { box.innerHTML = "הכתובת עוד לא הוגדרה בשרת (ops/setup.sh feed-token)."; return; }
  box.innerHTML = `<div class="daybar" style="gap:8px;flex-wrap:wrap"><input class="inp" id="calFeedU" dir="ltr" readonly value="${esc(url)}" style="flex:1 1 320px;font-size:12.5px"><button class="btn acc" type="button" data-act="cal-feed-copy">העתקה</button></div>
    <ol style="margin:10px 0 0;padding-inline-start:20px;display:grid;gap:4px;color:var(--ink-2)"><li>ביומן גוגל במחשב: ליד &quot;יומנים אחרים&quot; לוחצים + ואז &quot;מכתובת URL&quot; (From URL).</li><li>מדביקים את הכתובת ולוחצים &quot;הוספת יומן&quot;. יופיע יומן בשם &quot;אימונים&quot;.</li><li>כל אימון ששובץ כאן עם יום (ועדיף גם שעה) נכנס אליו. גוגל מרענן יומנים כאלה בעצמו, בדרך כלל כל כמה שעות, כך שאימון חדש מופיע שם באיחור.</li></ol>
    <p style="margin:8px 0 0">הכתובת היא המפתח: מי שמחזיק בה רואה את מועדי האימונים, ולכן לא משתפים אותה. אימון שתכננת מתוך אירוע בגוגל לא נכנס שוב, כדי שלא יופיע פעמיים.</p>`;
}
function calGo(start, sel) { cal.start = start; cal.sel = sel; calLoad(); }
async function calRefresh(btn) {
  const t = btn.textContent; btn.disabled = true; btn.textContent = "מרענן…";
  try { await send("POST", "/api/v1/schedule/refresh"); toast("היומן רוענן"); rendered.delete("home"); } catch (e) { toastErr("הרענון נכשל", e); }
  btn.disabled = false; btn.textContent = t; calLoad();
}
/* sheets */
function calOpenSheet(html, focusId) {
  $("calSheet").innerHTML = html; $("calOv").hidden = false; document.body.classList.add("cal-lock"); $("calSheet").scrollTop = 0;
  const f = focusId && $(focusId); if (f && matchMedia("(min-width: 900px)").matches) f.focus();
}
function calClose() { $("calOv").hidden = true; document.body.classList.remove("cal-lock"); cal.form = null; }
function calDetails(e) {
  const src = e.source === "google" ? "יומן גוגל" : "מערכת הלימודים";
  const row = (k, v) => v ? `<dt>${esc(k)}</dt><dd dir="auto">${v}</dd>` : "";
  const when = e.all_day ? esc(longDate(e.start.slice(0, 10))) + " · כל היום" : esc(longDate(e.start.slice(0, 10)) + ", " + calTime(e));
  calOpenSheet(`<div class="head" style="margin:0"><h2 id="calSheetT" dir="auto">${esc(calName(e))}</h2>${calPill(e)}</div>
    <dl class="cal-dl">${row("מקור", esc(src))}${e.source === "study" ? row("קטגוריה", esc(CAT_HE[e.category] || "אירוע") + (isDeadline(e) ? " (לא חוסם זמן פנוי)" : "")) : ""}${row("מתי", when)}${row("מיקום", e.location ? esc(e.location) : "")}${row("מקום", e.place ? esc(e.place) : "")}</dl>
    <p class="muted" style="margin:14px 0 0">לקריאה בלבד: האירוע מגיע מ${esc(src)}.</p>
    <div class="chat-actions" style="margin-top:14px"><button class="btn ghost" type="button" data-act="cal-cancel">סגירה</button></div>`);
}
function calForm(opts) {
  const o = Object.assign({ id: null, title: "", date: cal.sel, start: "09:00", end: "10:00", allDay: false, kind: "personal", place: "", notes: "", until: "", span: 0, repeating: false, wk: "", wkId: null, occ: null }, opts);
  cal.form = o;
  const places = ((hm.places && hm.places.items) || []).map((p) => `<option value="${esc(p.name)}"></option>`).join("");
  const kinds = CAL_KINDS.map((k) => `<button type="button" class="chip cc-${k}" data-kind="${k}" aria-pressed="${k === o.kind}"><span class="dot" style="background:var(--c)"></span>${esc(KIND_HE[k])}</button>`).join("");
  calOpenSheet(`<div class="head" style="margin:0"><h2 id="calSheetT">${o.id ? "עריכת רשומה" : "רשומה חדשה"}</h2></div>
    <div class="cal-f">
      <label class="f"><span class="lbl">כותרת</span><input class="inp" id="cf-title" dir="auto" maxlength="200" value="${esc(o.title)}" /></label>
      <div class="cal-r2"><label class="f"><span class="lbl">תאריך</span><input class="inp" id="cf-date" type="date" value="${esc(o.date)}" /></label>
        <label class="f"><span class="lbl">כל היום</span><span class="inline" style="min-height:40px"><input type="checkbox" id="cf-all" ${o.allDay ? "checked" : ""} style="width:22px;height:22px;accent-color:var(--accent)" /></span></label></div>
      <div class="cal-r2" id="cf-times" ${o.allDay ? "hidden" : ""}><label class="f"><span class="lbl">התחלה</span><input class="inp" id="cf-start" type="time" step="300" value="${esc(o.start)}" /></label>
        <label class="f"><span class="lbl">סיום</span><input class="inp" id="cf-end" type="time" step="300" value="${esc(o.end)}" /></label></div>
      <div class="f"><span class="lbl">סוג</span><div class="chips" id="cf-kinds">${kinds}</div><span class="hint">אימון מסומן ביומן בתג &quot;התחייבות&quot;: הזמן שאתם מתחייבים להתאמן.</span></div>
      <div class="f" id="cf-wkw" ${o.kind === "training" ? "" : "hidden"}><span class="lbl">איזה אימון?</span><select class="inp" id="cf-wk" aria-label="איזה אימון"><option value="">ללא</option>${(WK.tpl || []).map((s) => `<option value="${esc(s.key)}" ${s.key === o.wk ? "selected" : ""}>${esc(s.label)}</option>`).join("")}</select>${o.wkId ? `<button type="button" class="btn ghost" data-act="cal-wk" data-k="${esc(o.wk)}" data-d="${esc(o.occ || o.date)}" style="justify-self:start;margin-top:6px">פתח את האימון</button>` : ""}</div>
      <label class="f"><span class="lbl">מקום</span><input class="inp" id="cf-place" list="calPlaces" dir="auto" maxlength="120" value="${esc(o.place)}" /><datalist id="calPlaces">${places}</datalist></label>
      <label class="f"><span class="lbl">הערות</span><textarea class="inp" id="cf-notes" dir="auto" rows="2" maxlength="2000">${esc(o.notes)}</textarea></label>
      <label class="f"><span class="lbl">חוזר כל שבוע עד (אופציונלי)</span><input class="inp" id="cf-until" type="date" value="${esc(o.until)}" />
        <span class="hint">${o.repeating ? "הרשומה הזו חוזרת כל שבוע: שמירה או מחיקה משנות את כל השבועות." : "אפשר להשאיר ריק לרשומה חד-פעמית. עריכה או מחיקה של רשומה חוזרת משנות את כל השבועות יחד."}</span></label>
    </div>
    <div class="chat-actions" style="margin-top:18px"><button class="btn acc" type="button" data-act="cal-save">שמירה</button><button class="btn ghost" type="button" data-act="cal-cancel">ביטול</button>${o.id ? `<button class="btn ghost" type="button" data-act="cal-delete" style="margin-inline-start:auto">מחיקה</button>` : ""}</div>`, "cf-title");
  if (!WK.tpl) wkTpl().then(() => { const s = $("cf-wk"); if (s && s.options.length < 2) { s.innerHTML = '<option value="">ללא</option>' + WK.tpl.map((x) => `<option value="${esc(x.key)}" ${x.key === o.wk ? "selected" : ""}>${esc(x.label)}</option>`).join(""); } }).catch(() => {});
}
function calGoWorkout(key, d) {
  calClose(); WK.want = key; WK.p = null; rendered.delete("plan"); rendered.delete("home");
  const h = (d === localISO(new Date()) ? "#home" : "#plan") + "?w=" + encodeURIComponent(key);
  if (location.hash === h) route(); else location.hash = h;
}
function calOpenEntry(e, day) {
  if (e.source === "workout" && e.workout) { calGoWorkout(e.workout.session_key, day || String(e.start).slice(0, 10)); return; }
  if (e.source !== "mine") { calDetails(e); return; }
  const r = cal.mine[e.id] || { start: e.start, end: e.end, all_day: e.all_day, repeat_weekly_until: e.repeat_weekly_until };
  const sd = String(r.start).slice(0, 10), ed = String(r.end).slice(0, 10);
  calForm({ id: e.id, title: e.title || "", date: sd, start: r.all_day ? "09:00" : String(r.start).slice(11, 16), end: r.all_day ? "10:00" : String(r.end).slice(11, 16), allDay: !!r.all_day, kind: CAL_KINDS.includes(e.kind) ? e.kind : "other", place: r.place || e.location || "", notes: r.notes != null ? r.notes : e.notes || "", until: r.repeat_weekly_until || "", span: dayNum(ed) - dayNum(sd), wasAll: !!r.all_day, repeating: !!r.repeat_weekly_until, wk: e.workout ? e.workout.session_key : "", wkId: e.workout ? e.workout.id : null, occ: day || sd });
}
async function calSave(btn) {
  const o = cal.form; if (!o) return; const v = (id) => $(id).value;
  const title = v("cf-title").trim(), date = v("cf-date"), all = $("cf-all").checked, st = v("cf-start"), en = v("cf-end"), until = v("cf-until");
  if (!title) { toast("יש למלא כותרת.", true); return; }
  if (!date) { toast("יש לבחור תאריך.", true); return; }
  let s, e;
  if (all) { s = date + "T00:00"; e = shiftDate(date, Math.max(1, o.span)) + "T00:00"; }
  else {
    if (!st || !en) { toast("יש להגדיר שעת התחלה ושעת סיום.", true); return; }
    s = date + "T" + st; e = shiftDate(date, o.wasAll ? Math.max(0, o.span - 1) : o.span) + "T" + en;
    if (e <= s) { toast("שעת הסיום חייבת להיות אחרי שעת ההתחלה.", true); return; }
  }
  if (until && until < date) { toast("תאריך סיום החזרה קודם לתאריך הרשומה.", true); return; }
  const kindBtn = document.querySelector("#cf-kinds [aria-pressed='true']");
  const body = { title, start: s, end: e, all_day: all, kind: kindBtn ? kindBtn.dataset.kind : "personal", place: v("cf-place").trim() || null, notes: v("cf-notes").trim() || null, repeat_weekly_until: until || null };
  btn.disabled = true;
  const wkSel = $("cf-wk"), wkKey = body.kind === "training" && wkSel ? wkSel.value : "";
  try {
    if (o.wkId && o.wk !== wkKey) {
      const old = await getJson("/api/v1/workouts/" + o.wkId).catch(() => null);
      if (old && old.sets && old.sets.length) { btn.disabled = false; toast("באימון כבר נרשמו נתונים. מחקו או שנו אותו מכרטיס האימונים בתוכנית.", true); return; }
    }
    const saved = await send(o.id ? "PUT" : "POST", o.id ? "/api/v1/schedule/events/" + o.id : "/api/v1/schedule/events", body);
    try {
      const wDate = o.id ? (o.repeating ? o.occ : date) : date;
      if (o.wkId && o.wk !== wkKey) await send("DELETE", "/api/v1/workouts/" + o.wkId);
      if (wkKey) {
        if (o.wkId && o.wk === wkKey) { if (o.occ && o.occ !== wDate) await send("PATCH", "/api/v1/workouts/" + o.wkId, { date: wDate }); }
        else await send("POST", "/api/v1/workouts", { date: wDate, session_key: wkKey, schedule_event_id: saved.id != null ? saved.id : o.id });
      }
      if (o.wkId || wkKey) { WK.p = null; perf.p = null; rendered.delete("plan"); rendered.delete("performance"); }
    } catch (we) { toastErr("הרשומה נשמרה, אבל שיוך האימון נכשל", we); }
    calClose(); toast("נשמר"); rendered.delete("home");
    if (o.id && date === o.date) calLoad(); else calGo(calWeekStart(date), date);
  } catch (err) { btn.disabled = false; toastErr("השמירה נכשלה", err); }
}
async function calDelete(btn) {
  const o = cal.form; if (!o) return;
  if (!btn.classList.contains("sure")) { const t = btn.textContent; btn.classList.add("sure"); btn.textContent = o.repeating ? "למחוק את כל השבועות?" : "למחוק?"; setTimeout(() => { if (btn.isConnected) { btn.classList.remove("sure"); btn.textContent = t; } }, 3000); return; }
  btn.disabled = true;
  try { await send("DELETE", "/api/v1/schedule/events/" + o.id); calClose(); toast("נמחק"); rendered.delete("home"); calLoad(); }
  catch (err) { btn.disabled = false; toastErr("המחיקה נכשלה", err); }
}
function initCalendar() {
  const v = $("v-calendar");
  v.addEventListener("click", (ev) => {
    const b = ev.target.closest("[data-act]");
    if (!b) { const col = ev.target.closest(".wk-col"); if (col) { const y = ev.clientY - col.getBoundingClientRect().top, m = Math.min(1380, cal.h0 + Math.floor(y / CAL_PX / 30) * 30); cal.sel = col.dataset.d; calForm({ date: col.dataset.d, start: calHM(m), end: calHM(Math.min(m + 60, 1439)) }); } return; }
    const act = b.dataset.act;
    if (act === "cal-prev") calGo(shiftDate(cal.start, -7), shiftDate(cal.sel, -7));
    else if (act === "cal-next") calGo(shiftDate(cal.start, 7), shiftDate(cal.sel, 7));
    else if (act === "cal-today") { const t = localISO(new Date()); calGo(calWeekStart(t), t); }
    else if (act === "cal-day") { cal.sel = b.dataset.d; calPaint(true); }
    else if (act === "cal-reload") calLoad();
    else if (act === "cal-free") { cal.free = !cal.free; try { localStorage.setItem("health-cal-free", cal.free ? "1" : "0"); } catch (e) {} calPaint(true); }
    else if (act === "cal-refresh") calRefresh(b);
    else if (act === "cal-feed-copy") { const i = $("calFeedU"); if (i) { i.select(); (navigator.clipboard ? navigator.clipboard.writeText(i.value) : Promise.reject()).then(() => toast("הכתובת הועתקה"), () => { document.execCommand("copy"); toast("הכתובת הועתקה"); }); } }
    else if (act === "cal-add") calForm(Object.assign({ date: b.dataset.d || cal.sel }, b.dataset.t ? { start: b.dataset.t, end: calHM(Number(b.dataset.t.slice(0, 2)) * 60 + Number(b.dataset.t.slice(3)) + 60) } : {}));
    else if (act === "cal-open") { const e = calDayEvs(b.dataset.d)[Number(b.dataset.i)]; if (e) calOpenEntry(e, b.dataset.d); }
  });
  const ov = $("calOv");
  ov.addEventListener("click", (ev) => {
    if (ev.target === ov) { calClose(); return; }
    const k = ev.target.closest("[data-kind]"); if (k) { document.querySelectorAll("#cf-kinds .chip").forEach((x) => x.setAttribute("aria-pressed", String(x === k))); const w = $("cf-wkw"); if (w) w.hidden = k.dataset.kind !== "training"; return; }
    const b = ev.target.closest("[data-act]"); if (!b) return;
    if (b.dataset.act === "cal-wk") calGoWorkout(b.dataset.k, b.dataset.d);
    else if (b.dataset.act === "cal-cancel") calClose(); else if (b.dataset.act === "cal-save") calSave(b); else if (b.dataset.act === "cal-delete") calDelete(b);
  });
  ov.addEventListener("change", (ev) => { if (ev.target.id === "cf-all") $("cf-times").hidden = ev.target.checked; });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && !ov.hidden) calClose(); });
  setInterval(calTick, 60000); setInterval(dayTick, 60000);
  let rt; window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => { if (current === "calendar") calFit(); }, 120); });
}
