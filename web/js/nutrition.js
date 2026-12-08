"use strict";

/* ─── NUTRITION ──────────────────────────────── */
const MEAL_TYPES = ["breakfast", "lunch", "dinner", "snack", "drink", "other"];
const MEAL_HE = { breakfast: "ארוחת בוקר", lunch: "ארוחת צהריים", dinner: "ארוחת ערב", snack: "נשנוש", drink: "שתייה", other: "אחר" };
const STATUS_HE = { pending: "ממתינה", estimated: "הוערכה", confirmed: "אושרה", failed: "נכשלה" };
const STATUS_PILL = { pending: "warn", estimated: "acc", confirmed: "up", failed: "down" };
const NI = {
  lock: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="11" width="16" height="10" rx="2.5"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>',
  trash: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14"/></svg>',
  plus: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>',
  x: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>',
  star: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l2.8 5.7 6.2.9-4.5 4.4 1.1 6.2L12 17.3 6.4 20.2l1.1-6.2L3 9.6l6.2-.9z"/></svg>',
};
const localISO = (d) => new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
const shiftDate = (s, n) => { const d = new Date(s + "T00:00:00Z"); d.setUTCDate(d.getUTCDate() + n); return d.toISOString().slice(0, 10); };
const inVal = (v) => (v == null || !Number.isFinite(Number(v)) ? "" : String(Math.round(Number(v) * 10) / 10));
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
/* "18:30", "1830", "930", "9", "18.30" -> "HH:MM" (24-hour); null when it is not a time of day */
const parseHM = (s) => { const m = String(s).trim().replace(/[.\s]/g, ":").match(/^(\d{1,2})(?::?(\d{2}))?$/); if (!m) return null; const h = Number(m[1]), mi = m[2] ? Number(m[2]) : 0; return h > 23 || mi > 59 ? null : String(h).padStart(2, "0") + ":" + String(mi).padStart(2, "0"); };
const nut = { date: localISO(new Date()), day: null, dayErr: null, profile: null, summary: null, files: [], fid: 0, uploading: false, result: null, analyzing: false, astat: null, inited: false, tok: 0, ciQ: null };

async function send(method, path, body) {
  const opt = { method, headers: { Accept: "application/json" }, mode: "cors" };
  if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
  const res = await fetch(API_BASE + path, opt); const txt = await res.text(); let j = null; try { j = txt ? JSON.parse(txt) : null; } catch (e) {}
  if (!res.ok) { const d = j && j.detail; const er = new Error(typeof d === "string" ? d : (Array.isArray(d) && d[0] && d[0].msg) || "HTTP " + res.status); er.status = res.status; throw er; }
  return j || {};
}
let toastT;
function toast(msg, bad, detail) {
  const el = $("toast"); el.textContent = msg;
  if (detail) { const s = document.createElement("small"); s.dir = "auto"; s.textContent = detail; el.appendChild(s); }
  el.className = "toast" + (bad ? " bad" : ""); el.hidden = false; clearTimeout(toastT); toastT = setTimeout(() => { el.hidden = true; }, bad ? 7000 : 2600);
}
// API errors: a Hebrew sentence for the person, the server's own detail kept in small text
const API_HE = [
  [/end must be after start/i, "שעת הסיום חייבת להיות אחרי שעת ההתחלה."],
  [/at most 14 days/i, "רשומה יכולה להימשך עד 14 ימים."],
  [/repeat_weekly_until is before/i, "תאריך סיום החזרה קודם ליום הראשון של הרשומה."],
  [/repeat at most/i, "אפשר לחזור קדימה עד 366 ימים לכל היותר."],
  [/entry not found/i, "הרשומה לא נמצאה (ייתכן שכבר נמחקה)."],
  [/title must not be empty/i, "חובה למלא כותרת."],
  [/name must not be empty/i, "חובה למלא שם."],
  [/kind must be one of/i, "סוג הרשומה אינו תקין."],
  [/date must be YYYY-MM-DD/i, "התאריך חייב להיות בפורמט YYYY-MM-DD."],
  [/place not found/i, "המקום לא נמצא."],
  [/already exists/i, "מקום בשם הזה כבר קיים."],
  [/unknown location/i, "מיקום אימון לא מוכר."],
  [/field required/i, "חסר שדה חובה."],
  [/valid datetime|datetime/i, "תאריך או שעה לא תקינים."],
  [/calendar file not found/i, "קובץ היומן לא נמצא בשרת."],
  [/already planned on that day/i, "האימון הזה כבר מתוכנן ביום הזה."],
  [/workout not found/i, "האימון לא נמצא (ייתכן שנמחק)."],
  [/unknown session/i, "סוג אימון לא מוכר."],
  [/calendar entry not found/i, "רשומת היומן לא נמצאה."],
  [/set not found/i, "הניסיון לא נמצא."],
  [/no item .* in this session/i, "התרגיל אינו חלק מהאימון הזה."],
  [/status must be one of/i, "סטטוס לא תקין."],
  [/food with this name already exists/i, "כבר יש ברשימה מזון בשם הזה."],
  [/unknown food|food not found/i, "המזון לא נמצא ברשימה (ייתכן שנמחק)."],
  [/combo needs at least one part/i, "ארוחה קבועה צריכה לפחות פריט אחד."],
  [/not found/i, "הפריט לא נמצא."],
  [/HTTP 422|Input should|String should|Value error|value_error/i, "הנתונים שנשלחו אינם תקינים."],
  [/HTTP 5\d\d/, "שגיאת שרת. נסו שוב בעוד רגע."],
  [/HTTP 4\d\d/, "הבקשה נדחתה."],
  [/Failed to fetch|NetworkError|network|can't reach/i, "אין חיבור לשרת."],
  [/abort|timed out/i, "השרת לא הגיב בזמן."],
];
function herr(e) {
  const m = String((e && e.message) || e || "").trim();
  if (/[֐-׿]/.test(m)) return { he: m, raw: "" };
  const hit = API_HE.find((r) => r[0].test(m));
  return { he: hit ? hit[1] : "משהו השתבש.", raw: m };
}
const errTxt = (e) => { const h = herr(e); return h.he + (h.raw ? " (" + h.raw + ")" : ""); };
function toastErr(prefix, e) { const h = herr(e); toast(prefix + ": " + h.he, true, h.raw); }
function retryBlock(title, text, act) { return emptyBlock(title, text, "cloud") + `<div style="text-align:center;margin-top:10px"><button class="btn ghost" type="button" data-act="${act}">נסה שוב</button></div>`; }

/* upload */
function renderPreviews() {
  const box = $("nPreviews");
  box.innerHTML = nut.files.map((f) => `<div class="pv" data-fid="${f.id}"><img src="${esc(f.url)}" alt="" onerror="this.outerHTML='<div class=&quot;ph&quot;>אין תצוגה</div>'" /><div><div class="fn">${esc(f.file.name)}</div><input class="inp" type="text" data-cap maxlength="300" value="${esc(f.caption)}" placeholder="${esc(CAP_HINTS[f.id % CAP_HINTS.length])}" aria-label="כיתוב עבור ${esc(f.file.name)}" /></div><button class="iconbtn" type="button" data-rm="${f.id}" aria-label="הסרת ${esc(f.file.name)}">${NI.x}</button></div>`).join("");
  $("nUpActions").hidden = !nut.files.length;
  $("nUploadBtn").textContent = nut.files.length ? `העלאת ${nut.files.length} ${plr(nut.files.length, "תמונה", "תמונות")}` : "העלאה";
  $("nUploadBtn").disabled = nut.uploading;
}
const CAP_HINTS = ["2 כפות שמן זית", "200 גרם אורז", "חצי מנה"];
function addFiles(list) {
  const room = 60 - nut.files.length; const arr = Array.from(list).filter((f) => !f.type || f.type.startsWith("image/") || /\.(heic|heif)$/i.test(f.name)).slice(0, Math.max(0, room));
  arr.forEach((file) => nut.files.push({ id: nut.fid++, file, url: URL.createObjectURL(file), caption: "" }));
  if (Array.from(list).length > arr.length) toast("מתווספים רק קובצי תמונה (עד 60 בהעלאה).", true);
  renderPreviews();
}
function clearFiles() { nut.files.forEach((f) => URL.revokeObjectURL(f.url)); nut.files = []; renderPreviews(); }
function uploadFiles() {
  if (nut.uploading || !nut.files.length) return;
  const fd = new FormData(); nut.files.forEach((f) => { fd.append("files[]", f.file, f.file.name); fd.append("captions[]", f.caption.trim()); });
  nut.uploading = true; renderPreviews(); $("nUpBar").hidden = false; $("nProg").style.width = "0"; $("nProgTxt").textContent = "מעלה…";
  const xhr = new XMLHttpRequest(); xhr.open("POST", API_BASE + "/api/v1/meals/upload");
  const fail = (m) => { nut.uploading = false; renderPreviews(); $("nUpBar").hidden = true; toastErr("ההעלאה נכשלה", { message: m }); };
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) { const p = Math.round((e.loaded / e.total) * 100); $("nProg").style.width = p + "%"; $("nProgTxt").textContent = p < 100 ? `מעלה… ${p}%` : "מעבד תמונות…"; } };
  xhr.onerror = () => fail("אין חיבור לשרת"); xhr.ontimeout = () => fail("תם הזמן"); xhr.timeout = 180000;
  xhr.onload = () => {
    let j = null; try { j = JSON.parse(xhr.responseText); } catch (e) {}
    if (xhr.status < 200 || xhr.status >= 300) { const d = j && j.detail; return fail(typeof d === "string" ? d : "HTTP " + xhr.status); }
    nut.uploading = false; $("nUpBar").hidden = true; nut.result = j; clearFiles(); renderResult();
    const ms = (j.meals || []).slice().sort((a, b) => String(a.eaten_at).localeCompare(String(b.eaten_at)));
    if (ms.length) nut.date = dateStr(ms[ms.length - 1].eaten_at) || nut.date;
    loadDay(); loadSummary(); if (nut.deferred) watchPending();
  };
  xhr.send(fd);
}
function renderResult() {
  const r = nut.result, box = $("nResult"); if (!r) { box.innerHTML = ""; return; }
  const meals = r.meals || [], pend = meals.filter((m) => m.status === "pending").length, skipped = r.skipped || [];
  box.innerHTML = `<div class="note" style="margin-top:14px"><b>${r.added_photos} ${plr(r.added_photos, "תמונה נוספה", "תמונות נוספו")}</b> ב-${meals.length} ${plr(meals.length, "ארוחה", "ארוחות")}${r.duplicates ? ` &middot; ${r.duplicates} ${plr(r.duplicates, "כפילות", "כפילויות")} התעלמו` : ""}${skipped.length ? ` &middot; ${skipped.length} דולגו (${esc(skipped.map((s) => s.file + ": " + s.reason).join("; "))})` : ""}.
    <div class="sumline"><button class="btn acc" type="button" data-analyze ${pend ? "" : "hidden"}>ניתוח עכשיו</button><span class="muted" data-anstat></span></div></div>`;
  setAnalyzeUI();
}

/* analysis */
function setAnalyzeUI() {
  const st = nut.astat || {}; let msg = "";
  if (nut.deferred) msg = "הניתוח רץ אוטומטית בשרת, תוך כ-5 דקות מההעלאה. העמוד יתעדכן לבד.";
  else if (nut.analyzing) msg = st.pending ? `מנתח ${st.pending} ${plr(st.pending, "ארוחה", "ארוחות")}, כ-10 שניות לכל אחת…` : "מנתח…";
  else if (st.finished_at) {
    if (st.skipped) msg = "ריצת ניתוח אחרת כבר פעילה; נסו שוב בעוד דקה.";
    else if (st.last_error) msg = "שגיאת ניתוח: " + st.last_error;
    else msg = `בוצע: ${st.estimated} הוערכו${st.failed ? `, ${st.failed} נכשלו` : ""}.`;
  }
  document.querySelectorAll("[data-analyze]").forEach((b) => { if (nut.deferred) { b.hidden = true; return; } b.disabled = nut.analyzing; b.textContent = nut.analyzing ? "מנתח…" : "ניתוח עכשיו"; });
  document.querySelectorAll("[data-anstat]").forEach((s) => { s.textContent = msg; });
}
async function startAnalyze() {
  if (nut.analyzing) return; nut.analyzing = true; nut.astat = { pending: (nut.day && nut.day.pending_meals) || (nut.result && (nut.result.meals || []).length) || 0 }; setAnalyzeUI();
  let r; try { r = await send("POST", "/api/v1/meals/analyze-pending"); } catch (e) { nut.analyzing = false; setAnalyzeUI(); toastErr("לא ניתן להתחיל ניתוח", e); return; }
  if (r.deferred) { nut.analyzing = false; nut.deferred = true; setAnalyzeUI(); toast("הארוחה בתור. הניתוח רץ בשרת תוך כ-5 דקות."); watchPending(); return; }
  pollAnalyze();
}
/* server mode: the meal-check job analyzes pending meals every few minutes; re-render only when the count changes,
   so a field being edited elsewhere on the page is not thrown away */
async function watchPending() {
  if (nut.watching) return; nut.watching = true;
  try {
    for (let i = 0; i < 40; i++) {
      await wait(30000);
      if (!nut.day) continue;
      let d; try { d = await getJson(dayUrl()); } catch (e) { continue; }
      if (d.date !== nut.day.date) continue;
      if ((d.pending_meals || 0) !== (nut.day.pending_meals || 0)) { await loadDay(); loadSummary(); if (!d.pending_meals) toast("הניתוח הסתיים. הארוחות עודכנו."); }
      if (!d.pending_meals) break;
    }
  } finally { nut.watching = false; }
}
async function pollAnalyze() {
  let errs = 0;
  for (;;) {
    await wait(2000);
    try { nut.astat = await getJson("/api/v1/meals/analyze-status"); errs = 0; } catch (e) { if (++errs >= 5) { nut.analyzing = false; setAnalyzeUI(); toast("אבד הקשר עם ה-API במהלך הניתוח.", true); return; } continue; }
    if (!nut.astat.running) break; setAnalyzeUI();
  }
  nut.analyzing = false; setAnalyzeUI();
  await loadDay(); loadSummary();
  toast(nut.astat.last_error ? "שגיאת ניתוח: " + nut.astat.last_error : `הניתוח הסתיים: ${nut.astat.estimated} הוערכו${nut.astat.failed ? ", " + nut.astat.failed + " נכשלו" : ""}`, !!nut.astat.last_error);
}
async function resumeAnalyze() {
  try { const st = await getJson("/api/v1/meals/analyze-status"); nut.astat = st; nut.deferred = !!st.deferred; setAnalyzeUI(); if (st.deferred) { watchPending(); return; } if (st.running && !nut.analyzing) { nut.analyzing = true; setAnalyzeUI(); pollAnalyze(); } } catch (e) {}
}

/* profile */
async function loadProfile() {
  try { nut.profile = await getJson("/api/v1/profile"); } catch (e) { nut.profile = null; }
  const p = nut.profile; const box = $("nProfile"); if (!p) { box.innerHTML = ""; return; }
  const pills = [];
  if (p.goal_weight_kg != null) pills.push(`<span class="pill acc">יעד ${esc(fmt(Number(p.goal_weight_kg)))} ק"ג${p.goal_date ? " עד " + esc(shortDate(dateStr(p.goal_date)) + " " + dateStr(p.goal_date).slice(0, 4)) : ""}</span>`);
  pills.push(`<span class="pill soft">חלבון ${p.protein_target_g != null ? esc(fmt(Number(p.protein_target_g), 0)) + " גרם" : "יעד לא הוגדר"}</span>`);
  pills.push(`<span class="pill soft">${p.kcal_target != null ? esc(fmt(Number(p.kcal_target), 0)) + ' קק"ל' : "קלוריות: אחרי תקופת הבסיס"}</span>`);
  box.innerHTML = pills.join("");
  if (nut.day) renderTotals();
}

/* day */
const dayUrl = () => "/api/v1/nutrition/day?date=" + nut.date;
function renderDayBar() {
  const today = localISO(new Date()); $("nDate").value = nut.date; $("nDate").max = today; $("nNext").disabled = nut.date >= today; $("nToday").hidden = nut.date === today;
  $("nDayLbl").textContent = (nut.date === today ? "היום · " : "") + longDate(nut.date); $("nCiDate").textContent = "עבור " + longDate(nut.date);
  paintLogBtn();
}
async function loadDay() {
  const tok = ++nut.tok; renderDayBar();
  if (!nut.day || nut.day.date !== nut.date) { $("nTotals").innerHTML = '<div class="skeleton" style="height:130px"></div>'; $("nMeals").innerHTML = ""; }
  try { const d = await getJson(dayUrl()); if (tok !== nut.tok) return; nut.day = d; nut.dayErr = null; } catch (e) { if (tok !== nut.tok) return; nut.dayErr = e; }
  renderTotals(); renderMeals(); loadCheckin(tok);
}
async function softDay() {
  try { const d = await getJson(dayUrl()); if (!nut.day || d.date !== nut.day.date) return; Object.assign(nut.day, { totals: d.totals, locked_kcal_share: d.locked_kcal_share, open_questions: d.open_questions, pending_meals: d.pending_meals, checkin: d.checkin }); renderTotals(); } catch (e) {}
  loadSummary();
}
function ringHtml(label, val, target, unit) {
  const C = 2 * Math.PI * 46, p = target > 0 ? val / target : 0, over = p > 1;
  return `<div class="ringc live"><svg viewBox="0 0 112 112" role="img" aria-label="${esc(label)} ${Math.round(p * 100)} אחוז מהיעד"><circle class="t" cx="56" cy="56" r="46" fill="none" stroke-width="10"/><circle class="a ${over ? "over" : ""}" cx="56" cy="56" r="46" fill="none" stroke-width="10" stroke-linecap="round" stroke-dasharray="${(C * Math.min(p, 1)).toFixed(1)} ${C.toFixed(1)}" transform="rotate(-90 56 56)"/><text class="v" x="56" y="63" text-anchor="middle">${Math.round(p * 100)}%</text></svg><div class="k">${esc(label)}</div><div class="u"><b>${esc(fmt(val, 0))}</b> מתוך ${esc(fmt(target, 0))} ${unit}</div></div>`;
}
function renderTotals() {
  const box = $("nTotals"), d = nut.day, p = nut.profile || {};
  if (nut.dayErr) { box.innerHTML = retryBlock("לא ניתן לטעון את היום הזה", "נקודת הקצה של התזונה לא הגיבה (" + errTxt(nut.dayErr) + ").", "reload"); return; }
  if (!d) return;
  if (!d.meals.length) { box.innerHTML = emptyBlock("לא נרשם כלום ב-" + longDate(nut.date), "בחרו מהרשימה הקבועה, או העלו תמונות ארוחה והן יופיעו כאן כארוחות ממתינות.", "utensils"); return; }
  const t = d.totals, ci = d.checkin || {}; const water = ci.water_ml != null ? Number(ci.water_ml) : t.water_ml;
  const kcal = p.kcal_target != null ? ringHtml("קלוריות", t.kcal, Number(p.kcal_target), 'קק"ל') : `<div class="ringc"><div class="kpi" style="width:100%"><div class="lbl">קלוריות</div><div class="big num">${esc(fmt(t.kcal, 0))}<small>קק"ל</small></div><div class="cap">תקופת בסיס — עדיין אין יעד קלוריות</div></div></div>`;
  const prot = p.protein_target_g != null && Number(p.protein_target_g) > 0 ? ringHtml("חלבון", t.protein_g, Number(p.protein_target_g), "גרם") : `<div class="ringc"><div class="kpi" style="width:100%"><div class="lbl">חלבון</div><div class="big num">${esc(fmt(t.protein_g, 0))}<small>גרם</small></div><div class="cap">לא הוגדר יעד חלבון</div></div></div>`;
  const small = [["פחמימות", t.carbs_g, "גרם"], ["שומן", t.fat_g, "גרם"], ["סיבים", t.fiber_g, "גרם"], ["מים", water, 'מ"ל']].map((k) => `<div class="kpi"><div class="lbl">${k[0]}${k[0] === "מים" ? `<span class="muted"> · ${ci.water_ml != null ? "צ'ק-אין" : "מהארוחות"}</span>` : ""}</div><div class="big num">${esc(fmt(Number(k[1] || 0), 0))}<small>${k[2]}</small></div></div>`).join("");
  const share = d.locked_kcal_share, pend = d.pending_meals || 0, oq = (d.open_questions || []).length;
  box.innerHTML = `<div class="rings">${kcal}${prot}</div><div class="kpis sm" style="margin-top:12px;grid-template-columns:repeat(auto-fit,minmax(130px,1fr))">${small}</div>
    <div class="sumline">${share != null ? `<span class="pill acc">${Math.round(share * 100)}% מהקלוריות אומתו על ידיך</span>` : `<span class="pill soft">עדיין אין קלוריות מאומתות</span>`}${oq ? `<span class="pill warn">${oq} ${plr(oq, "שאלה", "שאלות")} לענות</span>` : ""}</div>
    ${share != null ? `<div class="bar" aria-hidden="true"><i style="width:${Math.round(share * 100)}%"></i></div>` : ""}
    ${pend ? `<div class="note" style="margin-top:14px"><b>${pend} ${plr(pend, "ארוחה ממתינה", "ארוחות ממתינות")} לניתוח</b> — הסיכומים לא כוללים אותן עד אז. <div class="sumline"><button class="btn acc" type="button" data-analyze>ניתוח עכשיו</button><span class="muted" data-anstat></span></div></div>` : ""}`;
  setAnalyzeUI();
}

/* meals */
function itemRow(it) {
  const n = (f, l) => `<label><span>${l}</span><input class="inp num-in" type="number" step="any" min="0" inputmode="decimal" data-f="${f}" value="${esc(inVal(it[f]))}" aria-label="${esc(it.name)} ${l}" /></label>`;
  return `<div class="it ${it.locked ? "locked" : ""}" data-id="${it.id}"><input class="inp nm" type="text" data-f="name" value="${esc(it.name)}" aria-label="שם פריט"${it.confidence != null ? ` title="ביטחון המודל ${Math.round(it.confidence * 100)}%"` : ""} />${n("grams", "גרם")}${n("kcal", 'קק"ל')}${n("protein_g", "חלבון")}${n("carbs_g", "פחמימות")}${n("fat_g", "שומן")}<div class="act"><span class="lock" title="נערך על ידיך, ולכן נעול והמנתח לא ידרוס אותו" role="img" aria-label="נעול, נערך על ידיך">${NI.lock}</span>${/^מהרשימה/.test(it.notes || "") ? "" : `<button class="iconbtn sv" type="button" data-act="save" data-item="${it.id}" title="שמירה לרשימה הקבועה" aria-label="שמירת ${esc(it.name)} לרשימה הקבועה">${NI.star}</button>`}<button class="iconbtn del" type="button" data-act="del" data-item="${it.id}" aria-label="מחיקת ${esc(it.name)}">${NI.trash}</button></div></div>`;
}
function newRow() {
  const n = (f, l) => `<label><span>${l}</span><input class="inp num-in" type="number" step="any" min="0" inputmode="decimal" data-n="${f}" placeholder="${l}" aria-label="פריט חדש ${l}" /></label>`;
  return `<div class="it new"><input class="inp nm" type="text" data-n="name" placeholder="הוספת פריט…" maxlength="120" list="nFoodNames" autocomplete="off" aria-label="שם פריט חדש" />${n("grams", "גרם")}${n("kcal", 'קק"ל')}${n("protein_g", "חלבון")}${n("carbs_g", "פחמימות")}${n("fat_g", "שומן")}<div class="act"><button class="iconbtn" type="button" data-act="add" aria-label="הוספת פריט">${NI.plus}</button></div></div>`;
}
const totLine = (t) => `${esc(fmt(t.kcal, 0))} קק"ל · חלבון ${esc(fmt(t.protein_g, 0))} · פחמימות ${esc(fmt(t.carbs_g, 0))} · שומן ${esc(fmt(t.fat_g, 0))}`;
function mealCard(m) {
  const photos = (m.photos || []).map((p, i) => `<button type="button" data-thumb="${esc(API_BASE + p.full_url)}" aria-label="צפייה בתמונה ${i + 1} במסך מלא"><img src="${esc(API_BASE + p.thumb_url)}" alt="תמונת ארוחה ${i + 1}" loading="lazy" /></button>`).join("");
  const types = (m.meal_type ? "" : '<option value="" selected disabled>סוג…</option>') + MEAL_TYPES.map((t) => `<option value="${t}"${m.meal_type === t ? " selected" : ""}>${MEAL_HE[t]}</option>`).join("");
  let q = "";
  if (m.clarifying_question) q = m.answer ? `<div class="qbox done"><b>שאלה</b><p>${esc(m.clarifying_question)}</p><p class="muted">התשובה שלך: ${esc(m.answer)}</p></div>`
    : `<div class="qbox"><b>המנתח שואל</b><p>${esc(m.clarifying_question)}</p><div class="qrow"><input class="inp" type="text" data-q maxlength="2000" placeholder="התשובה שלך" aria-label="תשובה לשאלה" /><button class="btn acc" type="button" data-act="answer">מענה</button></div></div>`;
  const state = m.status === "pending" ? `<p class="muted" style="margin:0">ממתינה לניתוח. עריכות שתבצעו עכשיו נשמרות כפריטים נעולים.</p>` : m.status === "failed" ? `<div class="finding warn">הניתוח נכשל${m.error ? ": " + esc(m.error) : ""}. נתחו מחדש כדי לנסות שוב.</div>` : "";
  const items = (m.items || []);
  return `<article class="card meal" data-meal="${m.id}"><div class="mh"><input class="inp" type="time" data-mf="time" value="${esc(String(m.eaten_at).slice(11, 16))}" aria-label="שעת אכילה" /><select class="inp" data-mf="meal_type" aria-label="סוג ארוחה">${types}</select><span class="pill ${STATUS_PILL[m.status] || "soft"} st">${esc(STATUS_HE[m.status] || m.status)}</span><span class="mtot">${totLine(m.totals || {})}</span></div>
    ${photos ? `<div class="thumbs">${photos}</div>` : ""}
    <input class="inp" type="text" data-mf="caption" maxlength="300" value="${esc(m.caption || "")}" placeholder="כיתוב, למשל 200 גרם אורז" aria-label="כיתוב" dir="auto" />
    ${state}
    <div class="items"><div class="ith"><span style="text-align:start">פריט</span><span>גרם</span><span>קק"ל</span><span>חלבון</span><span>פחמימות</span><span>שומן</span><span></span></div>${items.map(itemRow).join("")}${newRow()}</div>
    ${q}
    <div class="mact"><button class="btn acc" type="button" data-act="confirm" ${m.status === "estimated" ? "" : "disabled"}>${m.status === "confirmed" ? "אושרה" : "אישור"}</button><button class="btn ghost" type="button" data-act="reanalyze" ${m.status === "pending" ? "disabled" : ""}>ניתוח מחדש</button></div></article>`;
}
function renderMeals() { const d = nut.day; $("nMeals").innerHTML = d && !nut.dayErr ? d.meals.map(mealCard).join("") : ""; }
function paintMeal(m, force) {
  const card = document.querySelector(`#nMeals .meal[data-meal="${m.id}"]`); if (!card) return;
  const ae = document.activeElement, focused = card.contains(ae) && ae.matches("input,select,textarea");
  const rows = card.querySelectorAll(".it:not(.new)"); const same = rows.length === m.items.length && m.items.every((it) => card.querySelector(`.it[data-id="${it.id}"]`));
  if (force || !focused || !same) { card.outerHTML = mealCard(m); return; }
  m.items.forEach((it) => { const row = card.querySelector(`.it[data-id="${it.id}"]`); row.classList.toggle("locked", !!it.locked); row.querySelectorAll("[data-f]").forEach((i) => { if (i !== ae) i.value = i.dataset.f === "name" ? it.name : inVal(it[i.dataset.f]); }); });
  const st = card.querySelector(".st"); st.textContent = STATUS_HE[m.status] || m.status; st.className = "pill " + (STATUS_PILL[m.status] || "soft") + " st";
  card.querySelector(".mtot").innerHTML = totLine(m.totals || {});
  const cf = card.querySelector('[data-act="confirm"]'); cf.disabled = m.status !== "estimated"; cf.textContent = m.status === "confirmed" ? "אושרה" : "אישור";
}
function setMeal(m, force) { const i = nut.day.meals.findIndex((x) => x.id === m.id); if (i >= 0) nut.day.meals[i] = m; paintMeal(m, force); softDay(); }
async function refreshMeal(id, force) { try { setMeal(await getJson("/api/v1/meals/" + id), force); } catch (e) { toastErr("לא ניתן לרענן את הארוחה", e); } }
const mealOf = (id) => (nut.day && nut.day.meals.find((m) => m.id === id)) || null;

async function patchItem(mid, row, input) {
  const f = input.dataset.f, raw = input.value.trim(), iid = Number(row.dataset.id), m = mealOf(mid), it = m && m.items.find((x) => x.id === iid);
  const revert = () => { if (it) input.value = f === "name" ? it.name : inVal(it[f]); };
  let v = raw; if (f !== "name") { v = Number(raw); if (raw === "" || !Number.isFinite(v) || v < 0) { toast("יש להזין מספר 0 או יותר.", true); revert(); return; } } else if (!raw) { toast("לפריט חייב להיות שם.", true); revert(); return; }
  if (it && String(f === "name" ? it.name : inVal(it[f])) === String(f === "name" ? v : inVal(v))) return;
  try { await send("PATCH", `/api/v1/meals/${mid}/items/${iid}`, { [f]: v }); await refreshMeal(mid); } catch (e) { toastErr("לא ניתן לשמור", e); revert(); }
}
async function addItem(row) {
  const card = row.closest(".meal"), mid = Number(card.dataset.meal), body = {};
  const name = row.querySelector('[data-n="name"]').value.trim(); if (!name) { toast("תנו לפריט שם קודם.", true); row.querySelector('[data-n="name"]').focus(); return; }
  body.name = name; row.querySelectorAll("[data-n]:not([data-n=name])").forEach((i) => { if (i.value.trim() !== "") body[i.dataset.n] = Number(i.value); });
  try { await send("POST", `/api/v1/meals/${mid}/items`, body); await refreshMeal(mid, true); toast("הפריט נוסף"); } catch (e) { toastErr("לא ניתן להוסיף", e); }
}
async function mealAction(btn) {
  const card = btn.closest(".meal"), mid = Number(card.dataset.meal), act = btn.dataset.act;
  try {
    if (act === "confirm") { setMeal(await send("POST", `/api/v1/meals/${mid}/confirm`), true); toast("הארוחה אושרה"); }
    else if (act === "reanalyze") { setMeal(await send("POST", `/api/v1/meals/${mid}/reanalyze`), true); startAnalyze(); }
    else if (act === "answer") { const i = card.querySelector("[data-q]"), a = i.value.trim(); if (!a) { i.focus(); return; } setMeal(await send("POST", `/api/v1/meals/${mid}/answer`, { answer: a }), true); toast("התשובה נשמרה. הארוחה תוערך מחדש."); startAnalyze(); }
    else if (act === "add") await addItem(btn.closest(".it"));
    else if (act === "save") await saveItemAsFood(mid, Number(btn.dataset.item));
    else if (act === "del") {
      if (!btn.classList.contains("sure")) { btn.classList.add("sure"); btn.textContent = "בטוח?"; setTimeout(() => { if (btn.isConnected) { btn.classList.remove("sure"); btn.innerHTML = NI.trash; } }, 3000); return; }
      await send("DELETE", `/api/v1/meals/${mid}/items/${btn.dataset.item}`); await refreshMeal(mid, true);
    }
  } catch (e) { toastErr("לא ניתן לבצע", e); }
}
async function patchMeal(mid, input) {
  const m = mealOf(mid), f = input.dataset.mf; let body;
  if (f === "time") { if (!input.value) return; body = { eaten_at: `${dateStr(m.eaten_at)}T${input.value}:00` }; } else body = { [f]: input.value };
  try { const r = await send("PATCH", `/api/v1/meals/${mid}`, body); if (f === "time" && dateStr(r.eaten_at) !== nut.date) { toast("הועבר ל-" + longDate(dateStr(r.eaten_at))); loadDay(); return; } setMeal(r); } catch (e) { toastErr("לא ניתן לשמור", e); }
}
function openPhoto(url) { $("lbImg").src = url; $("lb").hidden = false; }
function closePhoto() { $("lb").hidden = true; $("lbImg").removeAttribute("src"); }

/* check-in */
function paintQ() { $("ciQ").innerHTML = [1, 2, 3, 4, 5].map((n) => `<button type="button" data-q="${n}" aria-pressed="${nut.ciQ === n}" aria-label="איכות שינה ${n} מתוך 5">${n}</button>`).join(""); }
async function loadCheckin(tok) {
  let c = null; try { c = await getJson("/api/v1/checkin?date=" + nut.date); } catch (e) { toastErr("לא ניתן לטעון את הצ'ק-אין", e); }
  if (tok !== undefined && tok !== nut.tok) return; c = c || {};
  $("ciSleep").value = inVal(c.sleep_hours); $("ciWater").value = inVal(c.water_ml); $("ciNotes").value = c.notes || "";
  nut.ciQ = c.sleep_quality != null ? Number(c.sleep_quality) : null; paintQ();
}
async function saveCheckin() {
  const nv = (id) => { const s = $(id).value.trim(); return s === "" ? null : Number(s); };
  const body = { date: nut.date, sleep_hours: nv("ciSleep"), sleep_quality: nut.ciQ, water_ml: nv("ciWater"), notes: $("ciNotes").value.trim() || null };
  if (body.sleep_hours != null && (body.sleep_hours < 0 || body.sleep_hours > 24)) { toast("שעות השינה חייבות להיות בין 0 ל-24.", true); return; }
  const b = $("ciSave"); b.disabled = true;
  try { await send("POST", "/api/v1/checkin", body); toast("הצ'ק-אין נשמר"); softDay(); } catch (e) { toastErr("לא ניתן לשמור את הצ'ק-אין", e); } finally { b.disabled = false; }
}

/* 14-day chart */
async function loadSummary() {
  try { nut.summary = await getJson("/api/v1/nutrition/summary?days=14"); } catch (e) { nut.summary = null; $("nSumTxt").textContent = ""; destroyView("nutrition"); $("nChartWrap").style.display = "none"; $("nChartEmpty").innerHTML = retryBlock("לא ניתן לטעון את סיכום 14 הימים", errTxt(e), "reloadsum"); return; }
  const s = nut.summary, days = s.days || []; destroyView("nutrition");
  const a = s.averages || {};
  $("nSumTxt").textContent = s.days_logged ? `${s.days_logged} ${plr(s.days_logged, "יום נרשם", "ימים נרשמו")} · ממוצע ${fmt(a.kcal, 0)} קק"ל, ${fmt(a.protein_g, 0)} גרם חלבון` : "";
  if (!s.days_logged) { $("nChartWrap").style.display = "none"; $("nChartEmpty").innerHTML = emptyBlock("עדיין אין ימים רשומים", "קלוריות וחלבון לכל יום יופיעו כאן אחרי הארוחה הראשונה שנותחה.", "chart"); return; }
  $("nChartWrap").style.display = ""; $("nChartEmpty").innerHTML = "";
  const labels = days.map((d) => d.date), tg = s.targets || {};
  const wmap = {}; state.history.forEach((r) => { if (r.weight != null) wmap[r.date] = r.weight; });
  const weights = labels.map((d) => (wmap[d] != null ? wmap[d] : null)), hasW = weights.some((v) => v != null);
  const ds = [
    { type: "bar", label: 'קלוריות (קק"ל)', data: days.map((d) => d.kcal), backgroundColor: cssv("--s1") + "cc", borderRadius: 5, yAxisID: "y", order: 3 },
    { type: "line", label: "חלבון (גרם)", data: days.map((d) => d.protein_g), borderColor: cssv("--s2"), backgroundColor: cssv("--s2"), borderWidth: 2.5, pointRadius: 3, tension: .3, spanGaps: true, yAxisID: "y1", order: 1 },
  ];
  if (tg.kcal_target != null) ds.push({ type: "line", label: "יעד קלוריות", data: labels.map(() => Number(tg.kcal_target)), borderColor: cssv("--s1"), borderDash: [5, 4], borderWidth: 1.5, pointRadius: 0, yAxisID: "y", order: 2 });
  if (tg.protein_target_g != null) ds.push({ type: "line", label: "יעד חלבון", data: labels.map(() => Number(tg.protein_target_g)), borderColor: cssv("--s2"), borderDash: [5, 4], borderWidth: 1.5, pointRadius: 0, yAxisID: "y1", order: 2 });
  if (hasW) ds.push({ type: "line", label: 'משקל (ק"ג)', data: weights, borderColor: cssv("--s6"), backgroundColor: cssv("--s6"), borderWidth: 2, borderDash: [2, 3], pointRadius: 3, spanGaps: true, yAxisID: "y2", order: 0 });
  const ax = axes({ x: { ticks: { callback: function (v) { return shortDate(labels[v]); }, color: cssv("--ink-3"), font: { size: 11 }, maxTicksLimit: 7, maxRotation: 0 } }, y: { beginAtZero: true, title: { display: true, text: 'קק"ל', color: cssv("--ink-3") } } });
  ax.y1 = { position: "right", beginAtZero: true, grid: { display: false }, border: { display: false }, ticks: { color: cssv("--ink-3"), font: { size: 11 } }, title: { display: true, text: "חלבון (גרם)", color: cssv("--ink-3") } };
  if (hasW) ax.y2 = { position: "right", display: false, grid: { display: false } };
  mk("nutrition", "nChart", { data: { labels, datasets: ds }, options: chartBase({ interaction: { mode: "index", intersect: false }, plugins: { legend: legendOpts(), tooltip: tooltipOpts({ title: (it) => longDate(it[0].label), label: (it) => it.raw == null ? null : ` ${it.dataset.label}: ${fmt(it.raw, 0)}` }) }, scales: ax }) });
}

/* init + render */
function initNutrition() {
  if (nut.inited) return; nut.inited = true;
  initFoods();
  const v = $("v-nutrition");
  $("nFile").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
  const dz = $("nDz"); ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("over"); })); ["dragleave", "drop"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.remove("over"); })); dz.addEventListener("drop", (e) => { if (e.dataTransfer && e.dataTransfer.files) addFiles(e.dataTransfer.files); });
  $("nPreviews").addEventListener("input", (e) => { if (e.target.matches("[data-cap]")) { const f = nut.files.find((x) => x.id === Number(e.target.closest(".pv").dataset.fid)); if (f) f.caption = e.target.value; } });
  $("nPreviews").addEventListener("click", (e) => { const b = e.target.closest("[data-rm]"); if (!b) return; const i = nut.files.findIndex((x) => x.id === Number(b.dataset.rm)); if (i >= 0) { URL.revokeObjectURL(nut.files[i].url); nut.files.splice(i, 1); renderPreviews(); } });
  $("nUploadBtn").addEventListener("click", uploadFiles); $("nClearBtn").addEventListener("click", clearFiles);
  const go = (d) => { nut.date = d; loadDay(); };
  $("nPrev").addEventListener("click", () => go(shiftDate(nut.date, -1))); $("nNext").addEventListener("click", () => go(shiftDate(nut.date, 1))); $("nToday").addEventListener("click", () => go(localISO(new Date())));
  $("nDate").addEventListener("change", (e) => { if (/^\d{4}-\d{2}-\d{2}$/.test(e.target.value)) go(e.target.value); });
  v.addEventListener("click", (e) => {
    if (e.target.closest("[data-analyze]")) startAnalyze();
    const r = e.target.closest("[data-act]"); if (r && r.dataset.act === "reload") loadDay(); else if (r && r.dataset.act === "reloadsum") loadSummary();
  });
  const meals = $("nMeals");
  meals.addEventListener("click", (e) => { const t = e.target.closest("[data-thumb]"); if (t) { openPhoto(t.dataset.thumb); return; } const b = e.target.closest("[data-act]"); if (b && b.closest(".meal")) mealAction(b); });
  meals.addEventListener("change", (e) => {
    const t = e.target, card = t.closest(".meal"); if (!card) return; const mid = Number(card.dataset.meal);
    if (t.dataset.mf) patchMeal(mid, t); else if (t.dataset.f) { const row = t.closest(".it"); if (row && !row.classList.contains("new")) patchItem(mid, row, t); }
  });
  meals.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || !e.target.matches("input.inp")) return; e.preventDefault();
    const row = e.target.closest(".it.new"); if (row) addItem(row); else if (e.target.matches("[data-q]")) e.target.closest(".meal").querySelector('[data-act="answer"]').click(); else e.target.blur();
  });
  $("ciQ").addEventListener("click", (e) => { const b = e.target.closest("[data-q]"); if (!b) return; const n = Number(b.dataset.q); nut.ciQ = nut.ciQ === n ? null : n; paintQ(); });
  v.addEventListener("click", (e) => { const b = e.target.closest("[data-water]"); if (b) { $("ciWater").value = String((Number($("ciWater").value) || 0) + Number(b.dataset.water)); } });
  $("ciSave").addEventListener("click", saveCheckin);
  $("lb").addEventListener("click", closePhoto); document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("lb").hidden) closePhoto(); });
}
function renderNutrition() {
  initNutrition();
  const off = $("nOffline"), main = $("nMain");
  if (!state.apiOk) { main.hidden = true; off.hidden = false; off.innerHTML = emptyBlock("התזונה צריכה את ה-API של הבריאות", "ה-API לא זמין כרגע, ולכן אי אפשר להעלות או לטעון ארוחות. נסו שוב כשהוא יחזור.", "cloud", false) + '<div style="text-align:center;margin-top:12px"><button class="btn acc" type="button" id="nRetry">נסה שוב</button></div>'; $("nRetry").addEventListener("click", () => $("retryBtn").click()); return; }
  off.hidden = true; main.hidden = false;
  renderPreviews(); renderResult(); paintQ(); renderDayBar();
  loadProfile(); loadFoods(); loadDay(); loadSummary(); resumeAnalyze();
}
