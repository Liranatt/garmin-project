"use strict";

/* ─── PLAN ───────────────────────────────────── */
function renderPlan() {
  renderPlanLast(); renderPlaces(); wkPlanLoad();
  const n = state.workouts.filter((r) => r.type === "strength training").length;
  $("planHist").textContent = n ? `${n} אימוני כוח כבר נרשמו מ-Garmin (ראו אימונים). הטבלה למעלה נבנית מהם. תוכנית עם יעדים תופיע כאן אחרי שתחובר.` : "אימונים יופיעו כאן אחרי שתתווסף תוכנית.";
}

/* ─── START HERE (onboarding) ────────────────── */
const POSE_LABEL = { front: "מלפנים", back: "מאחור", left: "צד שמאל", right: "צד ימין", front_left_45: "45° קדימה-שמאל", front_right_45: "45° קדימה-ימין", flex_front: "מתוח מלפנים", flex_back: "מתוח מאחור" };
const POSE_REQ = ["front", "back", "left", "right", "front_left_45", "front_right_45"], POSE_OPT = ["flex_front", "flex_back"];
const MEAS = [
  ["waist_navel_cm", "מותניים", "בגובה הטבור, בטן רפויה, בסוף נשיפה רגילה. לא להכניס בטן."], ["neck_cm", "צוואר", "ממש מתחת לגרוגרת, מבט ישר. הסרט נוטה מעט למטה לכיוון הקדמי."],
  ["chest_cm", "חזה", "בקו הפטמות, ידיים למטה, בסוף נשיפה רגילה."], ["hips_cm", "אגן (ישבן)", "בנקודה הרחבה ביותר של הישבן, רגליים צמודות."],
  ["arm_relaxed_cm", "זרוע ימין, רפויה", "באמצע בין קצה הכתף למרפק, הזרוע תלויה."], ["arm_flexed_cm", "זרוע ימין, מתוחה", "זרוע בגובה הכתף, אגרוף קפוץ, דו-ראשי מכווץ. בנקודה הרחבה ביותר."],
  ["thigh_cm", "ירך ימין", "באמצע בין קפל המפשעה לקצה העליון של הברך, משקל על שתי הרגליים."], ["calf_cm", "שוק ימין", "בנקודה הרחבה ביותר, משקל על שתי הרגליים."],
];
const INTAKE = [
  ["מטרות", [["goal_look", "איך אתה רוצה להיראות ולהרגיש בסוף פברואר?"], ["goal_priorities", "מה הכי חשוב לך לשמור או לשפר: כוח, מראה, כושר אירובי, גמישות, הסקי? דרג."]]],
  ["לו\"ז וחיים", [["fixed_commitments", "מה הקבועים שאי אפשר להזיז (לימודים, עבודה, בת זוג, חברים)?"], ["best_time", "באיזו שעה ביום יש לך הכי הרבה אנרגיה לאימון?"], ["days_min_ideal", "כמה ימים בשבוע אתה יכול להתחייב — מינימום ואידיאלי?"], ["locations_equipment", "איפה אתה מתאמן ואיזה ציוד יש בכל מקום (חדר כושר, בית, פארק, בריכה)?"], ["busy_periods", "תקופות עומס צפויות עד פברואר (מבחנים, הגשות, נסיעות)?"]]],
  ["העדפות אימון", [["session_length", "אורך אימון: 25–30 דק' ממוקד בימים עמוסים ועד שעה בימים פנויים — נכון? משהו להוסיף?"], ["styles_love", "סגנונות שאתה אוהב (סופרסטים, מעגלים, משקל גוף, דינמי, כבד...)"], ["styles_hate", "מה אתה לא סובל?"], ["fav_exercises", "תרגילים אהובים"], ["disliked_exercises", "תרגילים שנואים"], ["bodyweight_role", "כמה חשוב לך משקל גוף בתוכנית ואיזה תרגילים?"], ["legs_dynamic", "אילו תרגילי רגליים דינמיים אתה עושה ונהנה מהם?"]]],
  ["ריצה", [["run_triggers", "מה גורם לך לצאת לרוץ ומה מונע ממך (אחרי אימון, עייפות, שעה, מסלול, חברים, מוזיקה)?"], ["run_preference", "ריצות קלות / אינטרוולים / ספרינטים / ארוכות — מה אתה אוהב?"]]],
  ["שחייה", [["swim_context", "עם מי ומתי אתם שוחים בד\"כ, ולכמה זמן?"], ["swim_strokes", "חלוקת הסגנונות באימון טיפוסי (חתירה/גב/חזה/פרפר)"], ["swim_goal", "מה תרצה מהשחייה (כיף, טכניקה, כושר)?"]]],
  ["גיוון וסקי", [["pilates_flex", "פילאטיס / גמישות / יוגה — איפה (סטודיו, בית, יוטיוב) וכמה פעמים?"], ["ski_trip", "תאריכי חופשת הסקי ורמת הסקי שלך"], ["ski_focus", "מה תרצה לחזק לקראת הסקי (רגליים, סיבולת, ברכיים, יציבות, גמישות)?"], ["ski_morning", "אימון סקי בוקר 5–10 דק' — באיזו שעה ואיפה?"]]],
  ["גוף", [["weak_areas", "אזורים שתרצה לחזק או לשפר (למשל חזה תחתון)"], ["strong_areas", "אזורים חזקים במיוחד"], ["pain_limits", "כאבים או מגבלות זמניות?"]]],
  ["התאוששות ותזונה", [["sleep_pattern", "שעות שינה טיפוסיות, השכמה, מה מפריע לישון"], ["eating_pattern", "מתי אתה אוכל בד\"כ, דילוגים, אלכוהול?"], ["food_hardest", "מה הכי קשה לך באוכל?"]]],
  ["התמדה", [["past_dropouts", "מה גרם לך לעזוב תוכניות בעבר?"], ["missed_session_policy", "איך לנהוג כשמפספסים אימון (להחליף, לקצר, לוותר)?"], ["plan_delivery", "איך תרצה לקבל את התוכנית (אתר, יומן, הודעה)?"]]],
];
const INTAKE_N = INTAKE.reduce((n, s) => n + s[1].length, 0);

const SI = {
  check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
  cam: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>',
  swap: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 15-6.7L21 8M21 3v5h-5M21 12a9 9 0 0 1-15 6.7L3 16M3 21v-5h5"/></svg>',
};
const SS = { loaded: false, loading: false, sessions: [], meas: [], intake: null, ft: null, onb: null, pdate: localISO(new Date()), mdate: localISO(new Date()), cmpA: null, cmpB: null, busy: new Set(), ftErr: null, dirty: {}, saveT: null, saving: false, want: null };
const pimg = (id, size) => API_BASE + "/api/v1/body/photo/" + id + "?size=" + size;
const fmtSecs = (v) => { v = Number(v); if (!(v >= 60)) return fmt(v, 1) + " שנ'"; const m = Math.floor(v / 60), s = Math.round(v - m * 60); return m + ":" + String(s).padStart(2, "0"); };
const fmtVal = (v, u) => (u === "s" ? fmtSecs(v) : fmt(Number(v), 1) + (u ? " " + unitHe(u) : ""));
const isRM = (c) => c.unit === "kg" && /RM/.test(c.label);
async function apiForm(path, fd) {
  const res = await fetch(API_BASE + path, { method: "POST", body: fd, mode: "cors" }); const txt = await res.text(); let j = null; try { j = txt ? JSON.parse(txt) : null; } catch (e) {}
  if (!res.ok) { const d = j && j.detail; throw new Error(typeof d === "string" ? d : (Array.isArray(d) && d[0] && d[0].msg) || "HTTP " + res.status); }
  return j || {};
}

/* banner + nav badge (Today view) */
const BANNER_ITEMS = { photos: (o) => o.photos.today_count ? `תמונות גוף (${o.photos.today_count}/${o.photos.required})` : "תמונות גוף שבועיות", measurements: () => "מדידות (פעם בשבועיים)", weight: () => "שקילה שבועית ב-Garmin Connect", intake: () => "שאלון היכרות" };
const BANNER_TO = { photos: "photos", measurements: "meas", weight: "weight", intake: "intake" };
function paintBanner() {
  const b = $("startBanner"), o = SS.onb, left = o ? (o.banner_pending || []).filter((k) => BANNER_ITEMS[k]) : [];
  const nb = $("navBadge"); if (nb) { nb.hidden = !left.length; nb.textContent = left.length; }
  const ns = $("navStart"); if (ns) ns.hidden = !(o && !o.all_done);
  if (!b) return;
  if (!left.length) { b.hidden = true; return; }
  b.innerHTML = `<div><b>ממתינים למחר בבוקר:</b> ` + left.map((k) => `<a href="#start?s=${BANNER_TO[k]}">${esc(BANNER_ITEMS[k](o))}</a>`).join(", ") + `</div>`;
  b.hidden = false;
}
async function loadOnb() {
  try { SS.onb = await getJson("/api/v1/onboarding/status"); } catch (e) { SS.onb = null; }
  paintBanner(); if (SS.loaded) paintStatus();
}

/* status checklist */
function photosSub(p) {  // body photos repeat once a week (the owner's rule), never daily
  if (!p.session_date) return "שש תנוחות חובה, פעם בשבוע בבוקר";
  if (p.count < p.required) return `מפגש ${longDate(p.session_date)} לא הושלם (${p.count}/${p.required})`;
  return `אחרון ${longDate(p.session_date)} · הבא ${longDate(p.next_date)} (פעם בשבוע)`;
}
function paintStatus() {
  const o = SS.onb, box = $("sStatus"); if (!box) return;
  if (!o) { box.innerHTML = emptyBlock("המצב לא זמין", "לא ניתן לקרוא את מצב ההתחלה.", "cloud"); return; }
  const row = (done, to, name, sub, pill) => `<a class="srow" href="#start?s=${to}"><span class="tick ${done ? "on" : ""}">${SI.check}</span><span><b>${esc(name)}</b><div class="s">${esc(sub)}</div></span><span class="pill ${done ? "up" : "soft"}">${esc(pill)}</span></a>`;
  box.innerHTML =
    row(o.photos.done, "photos", "תמונות גוף", photosSub(o.photos), o.photos.done ? "בוצע" : o.photos.today_count ? `${o.photos.today_count}/${o.photos.required}` : "ממתין") +
    row(o.measurements.done, "meas", "מדידות", o.measurements.latest_date ? `אחרונה ${longDate(o.measurements.latest_date)} · הבאה ${longDate(o.measurements.next_date)} (פעם בשבועיים)` : "מדידות סרט, פעם בשבועיים בבוקר", o.measurements.done ? "בוצע" : "ממתין") +
    row(o.weight.done, "weight", "שקילה", o.weight.latest_date ? `אחרונה ${longDate(o.weight.latest_date)}${o.weight.weight_kg != null ? " · " + fmt(Number(o.weight.weight_kg), 1) + ' ק"ג' : ""} · הבאה ${longDate(o.weight.next_date)} (פעם בשבוע, ב-Garmin Connect)` : "פעם בשבוע בבוקר, ב-Garmin Connect; היא מגיעה לבד", o.weight.done ? "בוצע" : "ממתין") +
    row(o.intake.done, "intake", "שאלון המאמן", `${o.intake.answered} מתוך ${o.intake.total} נענו`, o.intake.percent + "%") +
    row(o.tests.done, "tests", "שבוע בדיקות כושר", `${o.tests.recorded} מתוך ${o.tests.planned} בדיקות נרשמו`, `${o.tests.recorded}/${o.tests.planned}`);
  $("sMeta").innerHTML = o.all_done ? `<span class="pill up">הכול מוכן</span>` : `<span class="pill warn">${o.pending.length} משימות נותרו</span>`;
}

/* body photos */
function sessionOn(d) { return SS.sessions.find((s) => s.session_date === d) || null; }
function slotHtml(pose, req, ph) {
  const busy = SS.busy.has(pose), name = POSE_LABEL[pose];
  const inp = `<input type="file" class="sr" accept="image/*" data-pose="${pose}" aria-label="${esc(name)} photo" ${busy ? "disabled" : ""}>`;
  if (!ph) return `<div class="pslot ${busy ? "busy" : ""}"><label class="tile">${inp}${SI.cam}<span>${busy ? "מעלה…" : "לחצו להוספה"}</span></label><div class="pn"><span>${esc(name)}${req ? "" : ' <span class="muted">(אופציונלי)</span>'}</span></div></div>`;
  return `<div class="pslot has ${busy ? "busy" : ""}"><button class="tile" type="button" data-act="p-view" data-id="${ph.id}" aria-label="צפייה בתמונה: ${esc(name)}"><img src="${esc(pimg(ph.id, "thumb"))}" alt="${esc(name)}" loading="lazy"></button>
    <div class="pn"><span>${esc(name)}</span><span class="acts"><label class="iconbtn" title="החלפה" aria-label="החלפת תמונה: ${esc(name)}">${inp}${SI.swap}</label><button class="iconbtn" type="button" data-act="p-del" data-id="${ph.id}" aria-label="מחיקת תמונה: ${esc(name)}">${NI.trash}</button></span></div></div>`;
}
function paintPhotos() {
  const box = $("s-photos"); if (!box) return;
  const ses = sessionOn(SS.pdate), by = {}; (ses ? ses.photos : []).forEach((p) => { by[p.pose] = p; });
  const cnt = POSE_REQ.filter((p) => by[p]).length;
  const dates = SS.sessions.map((s) => s.session_date);
  const opt = (sel) => dates.map((d) => `<option value="${d}" ${d === sel ? "selected" : ""}>${esc(shortDate(d))} ${d.slice(0, 4)} (${sessionOn(d).required_count}/6)</option>`).join("");
  const A = sessionOn(SS.cmpA), B = sessionOn(SS.cmpB);
  const cell = (s, pose) => { const p = s && s.photos.find((x) => x.pose === pose); return p ? `<button type="button" data-act="p-view" data-id="${p.id}" aria-label="${esc(POSE_LABEL[pose])}, ${esc(s.session_date)}"><img src="${esc(pimg(p.id, "thumb"))}" alt="${esc(POSE_LABEL[pose])} ${esc(s.session_date)}" loading="lazy"></button>` : `<div class="ph">אין תמונה</div>`; };
  const cmpPoses = POSE_REQ.concat(POSE_OPT).filter((p) => (A && A.photos.some((x) => x.pose === p)) || (B && B.photos.some((x) => x.pose === p)));
  const cmp = dates.length < 2 ? `<p class="muted" style="margin:8px 0 0">השוואה זו לצד זו נפתחת אחרי שיהיו שני מפגשי צילום.</p>` :
    `<div class="daybar" style="margin-top:8px"><select class="sel" data-cmp="A" aria-label="תאריך ראשון">${opt(SS.cmpA)}</select><span class="muted">מול</span><select class="sel" data-cmp="B" aria-label="תאריך שני">${opt(SS.cmpB)}</select></div>
     <div class="cmp">${cmpPoses.map((p) => `<div class="cl">${esc(POSE_LABEL[p])}</div>${cell(A, p)}${cell(B, p)}`).join("") || '<div class="cl">באף אחד מהתאריכים אין תמונות.</div>'}</div>`;
  const past = SS.sessions.map((s) => `<div class="sess"><div class="h"><b>${esc(longDate(s.session_date))} ${esc(s.session_date.slice(0, 4))}</b><span><span class="pill ${s.required_count >= 6 ? "up" : "soft"}">${s.required_count}/6</span> <button class="btn ghost" type="button" data-act="p-open" data-d="${s.session_date}" style="padding:4px 12px;font-size:12.5px">פתיחה</button></span></div>
    <div class="thumbs">${s.photos.map((p) => `<button type="button" data-act="p-view" data-id="${p.id}" aria-label="${esc(POSE_LABEL[p.pose])}"><img src="${esc(pimg(p.id, "thumb"))}" alt="${esc(POSE_LABEL[p.pose])}" loading="lazy"></button>`).join("")}</div></div>`).join("");
  box.innerHTML = `<div class="head"><h2>תמונות גוף</h2><span class="pill ${cnt >= 6 ? "up" : "soft"}">${cnt}/6 חובה</span></div>
    <p class="protocol"><b>פרוטוקול.</b> בבוקר, אחרי השירותים ולפני האוכל. מכנסיים קצרים או תחתונים, עמידה רפויה, זרועות מעט רחוקות מהגוף. הטלפון בגובה החזה, במרחק 2 עד 3 מטר, כל הגוף בפריים, תאורה אחידה, רקע פשוט.</p>
    <div class="daybar" style="margin-bottom:12px"><label class="lbl" for="pDate">תאריך המפגש</label><input class="inp dt" type="date" id="pDate" value="${esc(SS.pdate)}"></div>
    <div class="pgrid">${POSE_REQ.map((p) => slotHtml(p, true, by[p])).join("")}</div>
    <h3>אופציונלי</h3><div class="pgrid">${POSE_OPT.map((p) => slotHtml(p, false, by[p])).join("")}</div>
    <details class="subfold"><summary>השוואה בין שני תאריכים</summary>${cmp}</details>
    ${SS.sessions.length ? `<details class="subfold"><summary>מפגשים קודמים (${SS.sessions.length})</summary>${past}</details>` : ""}`;
  foldCard("s-photos");
}
/* Start-here cards fold like folders (closed by default; the head toggles); the state lasts while the page is open */
const SFOLD = {};
function foldCard(id) {
  const box = $(id); if (!box) return;
  const head = box.querySelector(":scope > .head"); if (!head || head.dataset.fold) return;
  const body = document.createElement("div"); body.className = "fold-b";
  while (head.nextSibling) body.appendChild(head.nextSibling);
  box.appendChild(body); box.classList.add("fold");
  head.classList.add("fold-h"); head.dataset.fold = id; head.setAttribute("role", "button"); head.tabIndex = 0;
  head.insertAdjacentHTML("beforeend", CAR);
  foldSet(id, !!SFOLD[id]);
}
function foldSet(id, open) {
  SFOLD[id] = open; const box = $(id); if (!box) return;
  box.classList.toggle("open", open); const h = box.querySelector(":scope > .head"); if (h) h.setAttribute("aria-expanded", String(open));
}
async function reloadSessions() {
  const j = await getJson("/api/v1/body/sessions"); SS.sessions = j.sessions || [];
  const d = SS.sessions.map((s) => s.session_date);
  if (!d.includes(SS.cmpA)) SS.cmpA = d.length > 1 ? d[d.length - 1] : d[0] || null;
  if (!d.includes(SS.cmpB)) SS.cmpB = d[0] || null;
}
async function uploadPose(pose, file) {
  if (!file) return;
  if (!/^image\//.test(file.type) && !/\.(heic|heif)$/i.test(file.name)) { toast("יש לבחור קובץ תמונה.", true); paintPhotos(); return; }
  SS.busy.add(pose); paintPhotos();
  try {
    const fd = new FormData(); fd.append("pose", pose); fd.append("file", file, file.name); fd.append("date", SS.pdate);
    const r = await apiForm("/api/v1/body/photos", fd);
    const dup = r.photos.some((p) => p.duplicate); toast(dup ? "התמונה הזו כבר שמורה כאן." : POSE_LABEL[pose] + " נשמרה");
    await reloadSessions();
  } catch (e) { toastErr("ההעלאה נכשלה", e); }
  finally { SS.busy.delete(pose); paintPhotos(); loadOnb(); }
}
async function deletePhoto(id) {
  try { await send("DELETE", "/api/v1/body/photo/" + id); await reloadSessions(); toast("התמונה נמחקה"); } catch (e) { toastErr("לא ניתן למחוק", e); }
  paintPhotos(); loadOnb();
}

/* measurements */
function paintMeas() {
  const box = $("s-meas"); if (!box) return;
  const cur = SS.meas.find((m) => m.date === SS.mdate) || {};
  const f = MEAS.map(([k, n, h]) => `<div class="f"><label class="lbl" for="m_${k}">${esc(n)} (ס"מ)</label><input class="inp" id="m_${k}" data-m="${k}" type="number" step="0.1" min="0" inputmode="decimal" value="${esc(inVal(cur[k]))}"><span class="hint">${esc(h)}</span></div>`).join("");
  const hist = SS.meas.length ? `<div class="scroll" style="margin-top:16px"><table class="hist"><thead><tr><th>תאריך</th>${MEAS.map((m) => `<th class="n">${esc(m[1])}</th>`).join("")}</tr></thead><tbody>${SS.meas.map((r) => `<tr><td>${esc(shortDate(r.date))} ${esc(r.date.slice(0, 4))}</td>${MEAS.map((m) => `<td class="n">${r[m[0]] == null ? "—" : esc(fmt(r[m[0]], 1))}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` : `<div style="margin-top:14px">${emptyBlock("אין מדידות עדיין", "מודדים מחר בבוקר, ברפיון, באותו סרט ובאותם מקומות בכל פעם.", "chart")}</div>`;
  box.innerHTML = `<div class="head"><h2>מדידות</h2><span class="muted">סרט, בס"מ, בצעדים של 0.1</span></div>
    <div class="daybar" style="margin-bottom:12px"><label class="lbl" for="mDate">תאריך</label><input class="inp dt" type="date" id="mDate" value="${esc(SS.mdate)}"></div>
    <div class="ci">${f}<div class="f wide"><label class="lbl" for="m_notes">הערות</label><input class="inp" id="m_notes" dir="auto" type="text" maxlength="500" value="${esc(cur.notes || "")}"></div></div>
    <div class="chat-actions" style="margin-top:14px"><button class="btn acc" type="button" data-act="m-save">שמירת מדידות</button></div>${hist}`;
  foldCard("s-meas");
}
async function saveMeas() {
  const body = { date: SS.mdate };
  for (const [k, n] of MEAS) { const raw = $("m_" + k).value.trim(); if (raw === "") body[k] = null; else { const v = Number(raw); if (!Number.isFinite(v) || v <= 0 || v > 300) { toast(n + ": יש להזין מספר בין 1 ל-300.", true); return; } body[k] = v; } }
  body.notes = $("m_notes").value;
  try { const r = await send("POST", "/api/v1/body/measurements", body); const i = SS.meas.findIndex((m) => m.date === r.date); if (i >= 0) SS.meas[i] = r; else SS.meas.push(r); SS.meas.sort((a, b) => b.date.localeCompare(a.date)); toast("המדידות נשמרו"); paintMeas(); loadOnb(); }
  catch (e) { toastErr("לא ניתן לשמור", e); }
}

/* coach intake (Hebrew, RTL) */
function intakeCount() { return Array.from(document.querySelectorAll("#s-intake textarea[data-iq]")).filter((t) => t.value.trim()).length; }
function paintIntakeMeta() { const n = intakeCount(), p = Math.round((100 * n) / INTAKE_N), pe = $("iqPct"); if (pe) { pe.textContent = `הושלם ${p}% (${n} מתוך ${INTAKE_N})`; $("iqBar").style.width = p + "%"; } }
function setISave(t, bad) { const e = $("iqSave"); if (e) { e.textContent = t; e.style.color = bad ? "var(--down)" : ""; } }
function paintIntake() {
  const box = $("s-intake"); if (!box) return; const a = (SS.intake && SS.intake.answers) || {};
  box.innerHTML = `<div class="head"><h2>שאלון היכרות למאמן</h2><span class="muted" id="iqSave" role="status" aria-live="polite"></span></div>
    <p class="muted" style="margin:0 0 6px">אפשר לענות בחופשיות ובקצרה. התשובות נשמרות אוטומטית תוך כדי כתיבה.</p>
    <div id="iqPct" class="lbl"></div><div class="prog" aria-hidden="true" style="margin-top:6px"><i id="iqBar"></i></div>` +
    INTAKE.map(([sec, qs]) => `<h3>${esc(sec)}</h3>` + qs.map(([k, q]) => `<div class="iq"><label for="iq_${k}">${esc(q)}</label><textarea class="inp" id="iq_${k}" data-iq="${k}" dir="auto" rows="2" maxlength="5000">${esc(a[k] || "")}</textarea></div>`).join("")).join("");
  foldCard("s-intake");
  paintIntakeMeta();
}
function queueSave(k, v) { SS.dirty[k] = v; setISave("שומר…"); clearTimeout(SS.saveT); SS.saveT = setTimeout(flushIntake, 900); }
async function flushIntake() {
  clearTimeout(SS.saveT); const keys = Object.keys(SS.dirty); if (!keys.length) return;
  if (SS.saving) { SS.saveT = setTimeout(flushIntake, 400); return; }
  const payload = SS.dirty; SS.dirty = {}; SS.saving = true;
  try { SS.intake = await send("PUT", "/api/v1/coach/intake", { answers: payload }); setISave(Object.keys(SS.dirty).length ? "שומר…" : "נשמר ✓"); loadOnb(); }
  catch (e) { Object.keys(payload).forEach((k) => { if (!(k in SS.dirty)) SS.dirty[k] = payload[k]; }); setISave("השמירה נכשלה, ננסה שוב", true); SS.saveT = setTimeout(flushIntake, 5000); }
  finally { SS.saving = false; }
}

/* fitness tests: read-only results on Start-here; logging happens in the Plan workouts card */
function testsBy() { const m = {}; ((SS.ft && SS.ft.items) || []).forEach((r) => { (m[r.test_key] = m[r.test_key] || []).push(r); }); return m; }
function resSummary(r) { return fmtVal(r.value, r.unit) + (r.reps ? ` × ${r.reps}` : "") + (r.reps > 1 && r.est_1rm ? ` · 1RM משוער ${fmt(r.est_1rm, 1)} ק"ג` : "") + " · " + shortDate(r.date); }
function testsHtml() {
  const ft = SS.ft, by = testsBy(), cat = ft.catalogue || [];
  const blocks = (ft.sessions || []).map((s) => {
    const tests = cat.filter((c) => c.group === s.key); if (!tests.length) return "";
    return `<div class="sub">${esc(s.label)}</div>` + tests.map((c) => { const last = (by[c.key] || [])[0];
      return `<div class="trow"><div class="trh" style="grid-template-columns:26px minmax(0,1fr)"><span class="tick ${last ? "on" : ""}">${SI.check}</span><span><div class="n" dir="auto">${esc(c.label)}${c.optional ? '<span class="opt-tag">רשות</span>' : ""}</div><div class="s">${last ? esc(resSummary(last)) : "עוד לא נרשם"}</div></span></div></div>`; }).join("");
  }).join("");
  return `<div class="head"><h2>שבוע בדיקות כושר</h2><span class="pill ${ft.recorded >= ft.planned ? "up" : "soft"}">${ft.recorded} מתוך ${ft.planned} נרשמו · ${ft.planned - ft.recorded} נותרו</span></div>
    <p class="muted" style="margin:0 0 6px">התוצאות האחרונות לכל בדיקה. הרישום נעשה בכרטיס האימונים: מתכננים אימון, מסמנים תרגילים ורושמים משקל, חזרות וזמן.</p>
    <a class="btn acc" href="#plan?w=1" style="margin:6px 0 4px">לרישום באימון &larr;</a>${blocks}`;
}
function paintTests() {
  const box = $("s-tests"); if (!box) return;
  if (!SS.ft) { box.innerHTML = `<div class="head"><h2>שבוע בדיקות כושר</h2></div>` + (SS.ftErr ? retryBlock("לא ניתן לטעון את הבדיקות", errTxt(SS.ftErr), "t-reload") : '<div class="skeleton" style="height:120px"></div>'); foldCard("s-tests"); return; }
  box.innerHTML = testsHtml();
  foldCard("s-tests");
}
async function loadFt() {
  if (SS.ft) { paintTests(); return; }
  SS.ftErr = null; paintTests();
  try { SS.ft = await getJson("/api/v1/fitness-tests"); } catch (e) { SS.ftErr = e; }
  paintTests();
}
function parseTime(s) { s = String(s).trim().replace(",", "."); const m = s.match(/^(\d+):(\d{1,2}(?:\.\d+)?)$/); if (m) return Number(m[1]) * 60 + Number(m[2]); const n = Number(s); return s !== "" && Number.isFinite(n) ? n : NaN; }
function testAct(b) { if (b.dataset.act === "t-reload") { SS.ft = null; loadFt(); } }

/* view */
function scrollWant() { if (!SS.want) return; const el = $("s-" + SS.want); if (el) { if (el.classList.contains("fold")) foldSet(el.id, true); el.scrollIntoView({ behavior: "smooth", block: "start" }); } }
async function renderStart() {
  if (SS.loading) return; SS.loading = true; SS.loaded = false; $("sOffline").hidden = true; $("sMain").hidden = false;
  try {
    const [ses, me, it, ft] = await Promise.all([getJson("/api/v1/body/sessions"), getJson("/api/v1/body/measurements"), getJson("/api/v1/coach/intake"), getJson("/api/v1/fitness-tests")]);
    SS.sessions = ses.sessions || []; SS.meas = me.items || []; SS.intake = it; SS.ft = ft;
    const d = SS.sessions.map((s) => s.session_date); SS.cmpA = d.length > 1 ? d[d.length - 1] : d[0] || null; SS.cmpB = d[0] || null;
    SS.loaded = true; paintPhotos(); paintMeas(); paintIntake(); paintTests(); await loadOnb(); paintStatus();
    setTimeout(scrollWant, 60);
  } catch (e) {
    $("sMain").hidden = true; $("sOffline").hidden = false; $("sOffline").innerHTML = retryBlock("לא ניתן לטעון את ההתחלה", "נקודות הקצה של ההתחלה לא ענו (" + errTxt(e) + "). בדקו שהשרת פועל ומעודכן.", "s-retry");
    rendered.delete("start");
  } finally { SS.loading = false; }
}
function initStart() {
  const v = $("v-start");
  wkBind($("v-home")); wkBind($("p-workouts"));
  v.addEventListener("click", (e) => {
    const fh = e.target.closest("[data-fold]"); if (fh) { foldSet(fh.dataset.fold, !SFOLD[fh.dataset.fold]); return; }
    const b = e.target.closest("[data-act]"); if (!b) return; const act = b.dataset.act;
    if (act === "s-retry") { rendered.add("start"); renderStart(); }
    else if (act === "p-view") openPhoto(pimg(b.dataset.id, "full"));
    else if (act === "p-open") { SS.pdate = b.dataset.d; paintPhotos(); $("s-photos").scrollIntoView({ behavior: "smooth", block: "start" }); }
    else if (act === "p-del") { if (b.classList.contains("sure")) { deletePhoto(Number(b.dataset.id)); } else { b.classList.add("sure"); b.textContent = "למחוק?"; setTimeout(() => { if (b.isConnected) { b.classList.remove("sure"); b.innerHTML = NI.trash; } }, 3000); } }
    else if (act === "m-save") saveMeas();
    else if (act.startsWith("t-")) testAct(b);
  });
  v.addEventListener("change", (e) => {
    const t = e.target;
    if (t.matches("input[data-pose]")) { const f = t.files && t.files[0]; uploadPose(t.dataset.pose, f); t.value = ""; }
    else if (t.id === "pDate") { if (t.value) { SS.pdate = t.value; paintPhotos(); } }
    else if (t.id === "mDate") { if (t.value) { SS.mdate = t.value; paintMeas(); } }
    else if (t.dataset.cmp) { SS["cmp" + t.dataset.cmp] = t.value; paintPhotos(); }
  });
  v.addEventListener("keydown", (e) => { const fh = e.target.closest && e.target.closest("[data-fold]"); if (fh && e.target === fh && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); foldSet(fh.dataset.fold, !SFOLD[fh.dataset.fold]); } });
  v.addEventListener("input", (e) => { const t = e.target; if (t.matches("textarea[data-iq]")) { queueSave(t.dataset.iq, t.value); paintIntakeMeta(); } });
  v.addEventListener("focusout", (e) => { if (e.target.matches("textarea[data-iq]")) flushIntake(); });
  window.addEventListener("pagehide", () => {
    if (!Object.keys(SS.dirty).length) return;
    try { fetch(API_BASE + "/api/v1/coach/intake", { method: "PUT", keepalive: true, headers: { "Content-Type": "application/json" }, body: JSON.stringify({ answers: SS.dirty }), mode: "cors" }); } catch (err) {}
  });
}
