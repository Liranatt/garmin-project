"use strict";

/* ─── TRAINING ───────────────────────────────── */
function weekKey(d) { const t = new Date(d + "T00:00:00Z"); const day = (t.getUTCDay() + 6) % 7; t.setUTCDate(t.getUTCDate() - day); return t.toISOString().slice(0, 10); }
function renderTraining() {
  destroyView("training"); stChart = null; const w = workWin(); renderStrength();
  const hrs = w.reduce((s, r) => s + (r.durMin || 0), 0) / 60, km = w.reduce((s, r) => s + (r.distKm || 0), 0);
  const hrs_ = w.filter((r) => r.avgHr != null);
  $("trainKpis").innerHTML = [["אימונים", String(w.length), ""], ["זמן אימון", fmt(hrs), "שעות"], ["מרחק", fmt(km), KM], ["דופק ממוצע", fmt(avg(hrs_.map((r) => r.avgHr)), 0), BPM]]
    .map((k) => `<div class="kpi"><div class="lbl">${k[0]}</div><div class="big num">${esc(k[1])}<small>${k[2]}</small></div></div>`).join("");
  const sm = state.wsummary || {}; const notes = [sm.strength_proxy_trend && sm.strength_proxy_trend.note, sm.running_trend && sm.running_trend.note].filter(Boolean);
  $("trainNotes").innerHTML = notes.length ? `<div class="note">${notes.map((n) => `<div>${esc(heNote(n))}</div>`).join("")}</div>` : "";
  const blank = (id, t, x) => { const el = $(id); if (el) el.parentElement.innerHTML = emptyBlock(t, x, "dumbbell"); };
  if (!w.length) { ["weeklyChart", "activityChart", "scatterChart"].forEach((id) => { const el = $(id); if (el) { el.parentElement.style.display = "none"; if (!el.parentElement.nextElementSibling) el.parentElement.insertAdjacentHTML("afterend", emptyBlock("אין אימונים בטווח הזה", "בחרו טווח ארוך יותר.", "dumbbell")); } }); $("sportFilter").innerHTML = ""; $("workoutTableWrap").innerHTML = emptyBlock("לא נמצאו אימונים", "אין כלום בטווח הזה.", "dumbbell"); return; }
  ["weeklyChart", "activityChart", "scatterChart"].forEach((id) => { const p = $(id).parentElement; p.style.display = ""; if (p.nextElementSibling && p.nextElementSibling.classList.contains("empty")) p.nextElementSibling.remove(); });
  // weekly stacked volume
  const counts = {}; w.forEach((r) => { counts[r.type] = (counts[r.type] || 0) + 1; }); const types = Object.entries(counts).sort((a, b) => b[1] - a[1]).map((t) => t[0]);
  const top = types.slice(0, 5), hasOther = types.length > 5;
  const weeks = []; const wk = {}; const c0 = new Date(weekKey(w[0].date) + "T00:00:00Z"), c1 = new Date(weekKey(w[w.length - 1].date) + "T00:00:00Z");
  for (let t = new Date(c0); t <= c1; t.setUTCDate(t.getUTCDate() + 7)) { const k = t.toISOString().slice(0, 10); weeks.push(k); wk[k] = {}; }
  w.forEach((r) => { const k = weekKey(r.date); const t = top.includes(r.type) ? r.type : "other"; wk[k][t] = (wk[k][t] || 0) + (r.durMin || 0) / 60; });
  const stackTypes = top.concat(hasOther ? ["other"] : []);
  mk("training", "weeklyChart", { type: "bar", data: { labels: weeks, datasets: stackTypes.map((t) => ({ label: sportLabel(t), data: weeks.map((k) => +(wk[k][t] || 0).toFixed(2)), backgroundColor: sportColor(t), borderRadius: 3, borderSkipped: false })) },
    options: chartBase({ plugins: { legend: legendOpts(), tooltip: tooltipOpts({ title: (it) => "שבוע " + shortDate(it[0].label), label: (it) => ` ${it.dataset.label}: ${it.raw.toFixed(1)} שעות` }) },
      scales: axes({ x: { stacked: true, ticks: { callback: function (v) { return shortDate(weeks[v]); }, color: cssv("--ink-3"), font: { size: 11 }, maxTicksLimit: 12, maxRotation: 0 } }, y: { stacked: true, title: { display: true, text: "שעות", color: cssv("--ink-3") } } }) }) });
  mk("training", "activityChart", { type: "doughnut", data: { labels: types.map(sportLabel), datasets: [{ data: types.map((t) => counts[t]), backgroundColor: types.map(sportColor), borderColor: cssv("--card"), borderWidth: 2, hoverOffset: 6 }] },
    options: chartBase({ cutout: "62%", plugins: { legend: Object.assign(legendOpts(), { position: "right" }), tooltip: tooltipOpts() } }) });
  const sc = w.filter((r) => r.durMin != null && r.distKm != null && r.distKm > 0);
  if (sc.length) mk("training", "scatterChart", { type: "scatter", data: { datasets: [{ data: sc.map((r) => ({ x: r.durMin, y: r.distKm, r })), backgroundColor: sc.map((r) => sportColor(r.type) + "cc"), pointRadius: 5, pointHoverRadius: 8 }] },
    options: chartBase({ plugins: { legend: { display: false }, tooltip: tooltipOpts({ label: (it) => { const r = it.raw.r; return ` ${r.name} · ${shortDate(r.date)}: ${fmt(r.durMin, 0)} דק', ${fmt(r.distKm)} ק"מ`; } }) },
      scales: axes({ x: { title: { display: true, text: "דקות", color: cssv("--ink-3") }, grid: { color: cssv("--line") } }, y: { title: { display: true, text: KM, color: cssv("--ink-3") } } }) }) });
  else blank("scatterChart", "אין נתוני מרחק", "באף אחד מהאימונים האלה לא נרשם מרחק GPS.");
  // sport filter + table
  const sf = $("sportFilter"); sf.innerHTML = ["all"].concat(types).map((t) => `<button type="button" class="chip" data-s="${esc(t)}" aria-pressed="${state.sport === t}">${t !== "all" ? `<span class="dot" style="background:${sportColor(t)}"></span>` : ""}${esc(t === "all" ? "הכל" : sportLabel(t))}</button>`).join("");
  if (state.sport !== "all" && !types.includes(state.sport)) { state.sport = "all"; sf.querySelector('[data-s="all"]').setAttribute("aria-pressed", "true"); }
  sf.querySelectorAll(".chip").forEach((b) => b.addEventListener("click", () => { state.sport = b.dataset.s; sf.querySelectorAll(".chip").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.s === state.sport))); renderWorkoutTable(); }));
  renderWorkoutTable();
}
function renderWorkoutTable() {
  let w = [...workWin()].reverse(); if (state.sport !== "all") w = w.filter((r) => r.type === state.sport);
  const total = w.length; const shown = state.showAllWorkouts ? w : w.slice(0, 20);
  const rows = shown.map((r) => `<tr><td class="n">${esc(r.date)}</td><td>${esc(r.name)}</td><td><span class="tag" style="background:${sportColor(r.type)}22;color:${sportColor(r.type)}">${esc(sportLabel(r.type))}</span></td><td class="n">${esc(fmt(r.durMin, 0))}</td><td class="n">${r.distKm ? esc(fmt(r.distKm)) : "—"}</td><td class="n">${esc(fmt(r.avgHr, 0))}</td><td class="n">${esc(fmt(r.load, 0))}</td></tr>`).join("");
  $("workoutTableWrap").innerHTML = total ? `<table><thead><tr><th class="n">תאריך</th><th>פעילות</th><th>סוג</th><th class="n">דק'</th><th class="n">ק"מ</th><th class="n">דופק ממוצע</th><th class="n">עומס</th></tr></thead><tbody>${rows}</tbody></table>${total > 20 ? `<div style="margin-top:12px"><button class="btn ghost" id="moreW" type="button">${state.showAllWorkouts ? "הצג פחות" : "הצג את כל " + total}</button></div>` : ""}` : emptyBlock("אין אימונים לענף הזה", "נסו מסנן אחר.");
  const mb = $("moreW"); if (mb) mb.addEventListener("click", () => { state.showAllWorkouts = !state.showAllWorkouts; renderWorkoutTable(); });
}


/* ─── STRENGTH ───────────────────────────────── */
const st = { rows: null, err: false, p: null, sets: {}, prog: {}, open: new Set(), ex: null, shown: 8 };
let stChart = null;
const CAR = '<svg class="car" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M9 6l6 6-6 6"/></svg>';
const EX_HE = {
  barbell_bench_press: "לחיצת חזה במוט", bench_press: "לחיצת חזה במוט", incline_barbell_bench_press: "לחיצת חזה בשיפוע במוט", decline_barbell_bench_press: "לחיצת חזה בשיפוע שלילי במוט",
  dumbbell_bench_press: "לחיצת חזה עם משקולות", incline_dumbbell_bench_press: "לחיצה בשיפוע עם משקולות", decline_dumbbell_bench_press: "לחיצת חזה בשיפוע שלילי עם משקולות",
  dumbbell_fly: "פרפר עם משקולות", incline_dumbbell_fly: "פרפר בשיפוע עם משקולות", cable_crossover: "קרוסאובר בכבל", cable_fly: "פרפר בכבל", chest_press: "לחיצת חזה במכונה", pec_deck: "פרפר במכונה",
  push_up: "שכיבות סמיכה", incline_push_up: "שכיבות סמיכה בשיפוע", decline_push_up: "שכיבות סמיכה בשיפוע שלילי", diamond_push_up: "שכיבות סמיכה יהלום",
  pull_up: "מתח", wide_grip_pull_up: "מתח אחיזה רחבה", chin_up: "מתח אחיזה הפוכה", weighted_pull_up: "מתח עם משקל", assisted_pull_up: "מתח בסיוע",
  lat_pulldown: "משיכה עליונה", wide_grip_lat_pulldown: "משיכה עליונה אחיזה רחבה", close_grip_lat_pulldown: "משיכה עליונה אחיזה צרה", straight_arm_pulldown: "משיכה ביד ישרה",
  barbell_back_squat: "סקוואט", back_squat: "סקוואט", squat: "סקוואט", barbell_squat: "סקוואט", front_squat: "סקוואט קדמי", barbell_front_squat: "סקוואט קדמי", goblet_squat: "סקוואט גביע", dumbbell_squat: "סקוואט עם משקולות", body_weight_squat: "סקוואט משקל גוף", box_squat: "סקוואט לקופסה",
  barbell_deadlift: "דדליפט", deadlift: "דדליפט", sumo_deadlift: "דדליפט סומו", romanian_deadlift: "דדליפט רומני", barbell_romanian_deadlift: "דדליפט רומני", dumbbell_romanian_deadlift: "דדליפט רומני עם משקולות", single_leg_deadlift: "דדליפט ברגל אחת", stiff_leg_deadlift: "דדליפט רגליים ישרות", trap_bar_deadlift: "דדליפט במוט משושה",
  overhead_barbell_press: "לחיצת כתפיים במוט", barbell_shoulder_press: "לחיצת כתפיים במוט", overhead_press: "לחיצת כתפיים במוט", military_press: "לחיצת כתפיים בעמידה", dumbbell_shoulder_press: "לחיצת כתפיים עם משקולות", overhead_dumbbell_press: "לחיצת כתפיים עם משקולות", arnold_press: "לחיצת ארנולד", seated_dumbbell_shoulder_press: "לחיצת כתפיים בישיבה עם משקולות",
  t_bar_row: "חתירת T", barbell_row: "חתירה במוט", bent_over_row: "חתירה בהטיה", bent_over_barbell_row: "חתירה במוט בהטיה", one_arm_dumbbell_row: "חתירה בזרוע אחת עם משקולת", dumbbell_row: "חתירה עם משקולת", seated_cable_row: "חתירה בכבל בישיבה", cable_row: "חתירה בכבל", inverted_row: "חתירה הפוכה", ring_row: "חתירה בטבעות", inverse_row: "חתירה הפוכה",
  lateral_raise: "הרחקת כתפיים", dumbbell_lateral_raise: "הרחקת כתפיים", cable_lateral_raise: "הרחקת כתפיים בכבל", front_raise: "הרמה קדמית", dumbbell_front_raise: "הרמה קדמית עם משקולות", rear_delt_fly: "פרפר אחורי", reverse_fly: "פרפר הפוך", dumbbell_reverse_fly: "פרפר הפוך עם משקולות", face_pull: "משיכה לפנים", upright_row: "חתירה זקופה", shrug: "שרוגס", dumbbell_shrug: "שרוגס עם משקולות", barbell_shrug: "שרוגס במוט",
  dumbbell_hammer_curl: "פטישים", hammer_curl: "פטישים", barbell_biceps_curl: "כפיפת מרפקים במוט", barbell_curl: "כפיפת מרפקים במוט", biceps_curl: "כפיפת מרפקים", dumbbell_biceps_curl: "כפיפת מרפקים עם משקולות", ez_bar_curl: "כפיפת מרפקים במוט W", preacher_curl: "כפיפת מרפקים על ספסל סקוט", cable_biceps_curl: "כפיפת מרפקים בכבל", concentration_curl: "כפיפת ריכוז", incline_dumbbell_curl: "כפיפת מרפקים בשיפוע",
  triceps_pressdown: "פשיטת מרפקים בכבל", cable_triceps_pressdown: "פשיטת מרפקים בכבל", triceps_extension: "פשיטת מרפקים", overhead_triceps_extension: "פשיטת מרפקים מעל הראש", dumbbell_overhead_triceps_extension: "פשיטת מרפקים מעל הראש עם משקולת", lying_triceps_extension: "פשיטת מרפקים בשכיבה", skull_crusher: "פשיטת מרפקים בשכיבה", close_grip_bench_press: "לחיצת חזה אחיזה צרה", triceps_kickback: "בעיטת מרפק",
  ring_dip: "מקבילים", body_weight_dip: "מקבילים", dip: "מקבילים", weighted_dip: "מקבילים עם משקל", bench_dip: "מקבילים על ספסל", assisted_dip: "מקבילים בסיוע", triceps_dip: "מקבילים",
  lunge: "לאנג'", walking_lunge: "לאנג'ים בהליכה", reverse_lunge: "לאנג' אחורי", dumbbell_lunge: "לאנג' עם משקולות", barbell_lunge: "לאנג' עם מוט", lateral_lunge: "לאנג' צידי", bulgarian_split_squat: "בולגרי ספליט סקוואט", split_squat: "ספליט סקוואט", step_up: "עליות למדרגה",
  leg_press: "לחיצת רגליים", leg_extension: "פשיטת ברכיים", leg_curl: "כפיפת ברכיים", lying_leg_curl: "כפיפת ברכיים בשכיבה", seated_leg_curl: "כפיפת ברכיים בישיבה", calf_raise: "הרמות תפוח", standing_calf_raise: "הרמות תפוח בעמידה", seated_calf_raise: "הרמות תפוח בישיבה", hip_thrust: "הרמות אגן", barbell_hip_thrust: "הרמות אגן עם מוט", glute_bridge: "גשר ישבן", good_morning: "בוקר טוב", hip_abduction: "הרחקת ירך", hip_adduction: "הצמדת ירך",
  plank: "פלאנק", side_plank: "פלאנק צידי", crunch: "כפיפות בטן", sit_up: "בטן", leg_raise: "הרמות רגליים", hanging_leg_raise: "הרמות רגליים בתלייה", hanging_knee_raise: "הרמות ברכיים בתלייה", cable_crunch: "כפיפות בטן בכבל", russian_twist: "סיבוב רוסי", mountain_climber: "מטפס הרים", bicycle_crunch: "בטן אופניים", ab_wheel: "גלגל בטן", dead_bug: "חרק מת", bird_dog: "ציפור-כלב", flutter_kicks: "בעיטות מספריים",
  kettlebell_swing: "נדנוד קטלבל", kettlebell_goblet_squat: "סקוואט גביע עם קטלבל", farmers_walk: "הליכת איכר", farmer_carry: "הליכת איכר", burpee: "ברפי", jump_squat: "סקוואט קפיצה", box_jump: "קפיצה לקופסה", jumping_jack: "קפיצות כוכב", battle_ropes: "חבלי קרב", rowing_machine: "מכונת חתירה", clean: "קלין", power_clean: "פאוור קלין", snatch: "סנאץ'", push_press: "פוש פרס", thruster: "ת'ראסטר",
  alternating_dumbbell_chest_press: "לחיצת חזה עם משקולות לסירוגין", alternating_dumbbell_shoulder_press: "לחיצת כתפיים עם משקולות לסירוגין", back_squat_with_body_bar: "סקוואט עם מוט קל (בודי בר)",
  barbell_bulgarian_split_squat: "סקוואט בולגרי עם מוט", barbell_hack_squat: "האק סקוואט עם מוט", barbell_jump_squat: "סקוואט קפיצה עם מוט", barbell_squat_with_heels_raised: "סקוואט עם עקבים מורמים",
  bent_over_row_with_dumbell: "חתירה בהטיה עם משקולת", cable_overhead_triceps_extension: "פשיטת מרפקים מעל הראש בכבל", cable_pull_through: "משיכה בין הרגליים בכבל", chest_fly: "פרפר לחזה",
  close_grip_ez_bar_biceps_curl: "כפיפת מרפקים במוט W באחיזה צרה", curl: "כפיפת מרפקים", dumbbell_bulgarian_split_squat: "סקוואט בולגרי עם משקולות", flye: "פרפר",
  ghd_back_extensions: "פשיטת גב במכשיר GHD", hamstring_curl: "כפיפת ברכיים (המסטרינג)", incline_dumbbell_flye: "פרפר בשיפוע עם משקולות", incline_reverse_flye: "פרפר הפוך בשיפוע",
  incline_smith_machine_bench_press: "לחיצת חזה בשיפוע במכונת סמית'", jump_rope: "קפיצות חבל", kneeling_ab_wheel: "גלגל בטן על ברכיים", l_pull_up: "מתח L", modified_front_lever: "פרונט לבר מותאם",
  neutral_grip_dumbbell_incline_bench_press: "לחיצה בשיפוע עם משקולות באחיזה ניטרלית", neutral_grip_pull_up: "מתח באחיזה ניטרלית", one_arm_cable_lateral_raise: "הרחקת כתף בכבל ביד אחת",
  overhead_barbell_squat: "סקוואט מעל הראש עם מוט", pike_push_up: "שכיבות סמיכה פייק", push_up_with_feet_on_swiss_ball: "שכיבות סמיכה עם רגליים על כדור פיזיו", ring_l_sit: "L-סיט על טבעות",
  seated_barbell_shoulder_press: "לחיצת כתפיים במוט בישיבה", shoulder_flexion_to_90_degrees: "הרמת זרוע קדימה עד 90 מעלות", shoulder_press: "לחיצת כתפיים",
  single_arm_cable_chest_press: "לחיצת חזה בכבל ביד אחת", single_arm_cable_row_and_rotation: "חתירה בכבל ביד אחת עם סיבוב", single_arm_standing_cable_reverse_flye: "פרפר הפוך בכבל ביד אחת בעמידה",
  spine_stretch_forward: "מתיחת עמוד שדרה קדימה", standing_alternating_dumbbell_curls: "כפיפת מרפקים עם משקולות לסירוגין בעמידה", standing_cable_pullover: "פולאובר בכבל בעמידה",
  straight_leg_deadlift: "דדליפט ברגליים ישרות", weighted_ghd_back_extensions: "פשיטת גב GHD עם משקל", weighted_jump_squat: "סקוואט קפיצה עם משקל", weighted_leg_extensions: "פשיטת ברכיים עם משקל",
  weighted_row: "חתירה עם משקל", weighted_seated_calf_raise: "הרמות תאומים בישיבה עם משקל", weighted_side_lunge_jump_off: "לאנג' צידי עם קפיצה ומשקל", weighted_squat: "סקוואט עם משקל",
  weighted_wide_grip_pull_up: "מתח באחיזה רחבה עם משקל",
  air_squat: "סקוואט בלי משקל", jumping_jacks: "קפיצות פיסוק", alternating_dumbbell_biceps_curl: "כפיפת מרפקים עם משקולות לסירוגין",
  warm_up: "חימום", cool_down: "שחרור", stretch: "מתיחה", run: "ריצה", row: "חתירה", cardio: "אירובי", unknown: "לא ידוע",
};
const LIFT_HE = { squat: "סקוואט", bench: "לחיצת חזה", deadlift: "דדליפט", rdl: "דדליפט רומני", ohp: "לחיצת כתפיים", pullup: "מתח" };
const exName = (k) => { const key = String(k || "unknown").toLowerCase(); return EX_HE[key] || key.split("_").filter(Boolean).map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" "); };
const exLabel = (e) => EX_HE[String(e.exercise || "").toLowerCase()] || e.label || exName(e.exercise);
function loadStrength() {
  if (!st.p) st.p = getJson("/api/v1/strength/sessions?days=3650").then((r) => { st.rows = (Array.isArray(r) ? r : (r.data || [])).map((x) => Object.assign({}, x, { date: dateStr(x.date) })).sort((a, b) => b.date.localeCompare(a.date)); st.err = false; })
    .catch(() => { st.err = true; st.rows = []; });
  return st.p;
}
/* a set was logged or the watch synced: the training and performance pages load their numbers again when opened */
function strengthStale() { st.rows = null; st.p = null; st.sets = {}; st.prog = {}; perf.p = null; rendered.delete("training"); rendered.delete("performance"); }
function strengthRefresh() { if (current === "training") renderStrength(); if (current === "plan") renderPlanLast(); }
function exerciseList() {
  const c = {}; (st.rows || []).forEach((s) => (s.exercises || []).forEach((e) => { c[e.exercise] = (c[e.exercise] || 0) + 1; }));
  return Object.entries(c).sort((a, b) => (a[0] === "unknown") - (b[0] === "unknown") || b[1] - a[1] || a[0].localeCompare(b[0]));
}
function strengthEmpty(title, text) { return emptyBlock(title, text, "dumbbell"); }
function dropStChart() { if (stChart) { try { stChart.destroy(); } catch (e) {} if (charts.training) charts.training = charts.training.filter((c) => c !== stChart); stChart = null; } }
function renderStrength() {
  const box = $("strengthWrap"); if (!box) return;
  dropStChart();
  const head = (sub) => `<div class="head"><h2>כוח</h2><span class="muted">${sub}</span></div>`;
  if (!state.apiOk) { box.innerHTML = `<div class="card">${head("אימונים, סטים ודופק")}${strengthEmpty("פירוט הכוח לא זמין", "ה-API של הבריאות לא מחובר, ולכן אי אפשר לטעון תרגילים וסטים. נסו שוב כשהוא יחזור.")}</div>`; return; }
  if (st.rows === null) { box.innerHTML = `<div class="card">${head("טוען…")}<div class="skm"><div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div></div></div>`; loadStrength().then(strengthRefresh); return; }
  if (st.err) { box.innerHTML = `<div class="card">${head("אימונים, סטים ודופק")}${strengthEmpty("לא ניתן לטעון נתוני כוח", "נקודות הקצה של הכוח לא הגיבו. נסו שוב בעוד רגע.")}<div style="text-align:center;margin-top:12px"><button class="btn ghost" id="stRetry" type="button">נסה שוב</button></div></div>`; $("stRetry").addEventListener("click", () => { st.p = null; st.rows = null; renderStrength(); }); return; }
  if (!st.rows.length) { box.innerHTML = `<div class="card">${head("אימונים, סטים ודופק")}${strengthEmpty("אין אימוני כוח עדיין", "אחרי שאימון כוח עם סטים רשומים יסתנכרן מ-Garmin, התרגילים, הסטים והדופק שלו יופיעו כאן.")}</div>`; return; }
  const c = cutoff(); const all = st.rows.filter((s) => s.date >= c);
  const shown = all.slice(0, st.shown);
  const sess = shown.map((s) => {
    const ex = (s.exercises || []).slice().sort((a, b) => (b.volume_kg || 0) - (a.volume_kg || 0) || b.sets - a.sets);
    const chips = ex.slice(0, 4).map((e) => `<span class="xchip">${esc(exName(e.exercise))}</span>`).join("") + (ex.length > 4 ? `<span class="xchip">+${ex.length - 4}</span>` : "");
    const open = st.open.has(s.activity_id);
    return `<div class="ss" data-id="${s.activity_id}"><button type="button" class="ss-h" aria-expanded="${open}"><span class="ss-d">${esc(longDate(s.date))}</span><span class="ss-m">${esc(fmt(s.duration_min, 0))}<small>דק'</small></span><span class="ss-m">${esc(fmt(s.total_sets, 0))}<small>סטים</small></span><span class="ss-m">${s.total_volume_kg ? esc(Math.round(s.total_volume_kg).toLocaleString("he-IL")) : "—"}<small>ק"ג נפח</small></span><span class="ss-m">${esc(fmt(s.avg_hr || s.session_avg_hr, 0))}<small>דופק ממוצע</small></span><span class="ss-c">${chips}</span>${CAR}</button><div class="ss-b" ${open ? "" : "hidden"}></div></div>`;
  }).join("");
  const list = all.length ? `<div>${sess}</div>${all.length > st.shown ? `<div style="margin-top:12px"><button class="btn ghost" id="stMore" type="button">הצג עוד (${all.length - st.shown} ישנים יותר)</button></div>` : ""}` : strengthEmpty("אין אימוני כוח בטווח הזה", "בחרו טווח ארוך יותר.");
  const exs = exerciseList(); if (!st.ex || !exs.some((e) => e[0] === st.ex)) st.ex = exs.length ? exs[0][0] : null;
  box.innerHTML = `<div class="card">${head(`${all.length} ${plr(all.length, "אימון", "אימונים")} · לחצו על אימון לראות את הסטים`)}${list}</div>
  <div class="card"><div class="head"><h2>התקדמות בתרגיל</h2><select class="sel" id="exPick" aria-label="תרגיל">${exs.map((e) => `<option value="${esc(e[0])}" ${e[0] === st.ex ? "selected" : ""}>${esc(exName(e[0]))} (${e[1]})</option>`).join("")}</select></div><div id="exProg"></div></div>`;
  box.querySelectorAll(".ss").forEach((el) => { el.querySelector(".ss-h").addEventListener("click", () => toggleSession(el)); if (st.open.has(Number(el.dataset.id))) fillSession(el); });
  const mb = $("stMore"); if (mb) mb.addEventListener("click", () => { st.shown += 20; renderStrength(); });
  $("exPick").addEventListener("change", (e) => { st.ex = e.target.value; renderProgress(); });
  renderProgress();
}
function toggleSession(el) {
  const id = Number(el.dataset.id), btn = el.querySelector(".ss-h"), body = el.querySelector(".ss-b");
  if (st.open.has(id)) { st.open.delete(id); btn.setAttribute("aria-expanded", "false"); body.hidden = true; return; }
  st.open.add(id); btn.setAttribute("aria-expanded", "true"); body.hidden = false; fillSession(el);
}
async function fillSession(el) {
  const id = Number(el.dataset.id), body = el.querySelector(".ss-b");
  if (!st.sets[id]) {
    body.innerHTML = `<div class="skm"><div class="skeleton"></div><div class="skeleton"></div></div>`;
    try { const r = await getJson("/api/v1/strength/sets?activity_id=" + id); st.sets[id] = Array.isArray(r) ? r : (r.data || []); }
    catch (e) { body.innerHTML = strengthEmpty("לא ניתן לטעון סטים", "הסטים של האימון הזה לא נטענו. סגרו ופתחו שוב כדי לנסות שוב."); return; }
  }
  body.innerHTML = setsHtml(st.sets[id]);
}
function setsHtml(sets) {
  const act = sets.filter((s) => s.set_type === "active"); if (!act.length) return strengthEmpty("לא נרשמו סטים", "באימון הזה אין סטים עובדים רשומים.");
  const hrs = sets.map((s) => s.hr_avg).filter((v) => v != null); const lo = hrs.length ? Math.min(...hrs) - 5 : 0, hi = hrs.length ? Math.max(...hrs, lo + 1) : 1;
  const groups = new Map();
  sets.forEach((s) => { if (s.set_type !== "active") return; const k = s.exercise || "unknown"; if (!groups.has(k)) groups.set(k, []); groups.get(k).push({ s, rest: s.rest_sec != null ? { duration_sec: s.rest_sec, hr_recovery: s.hr_recovery } : null }); });
  return Array.from(groups.entries()).map(([k, rows]) => {
    const vol = rows.reduce((a, r) => a + (r.s.volume_kg || 0), 0);
    const trs = rows.map((r, i) => { const s = r.s, w = num(s.weight_kg);
      const load = s.reps == null ? "—" : (w ? `${s.reps} × ${fmt(w)} ק"ג` : (s.is_bodyweight ? `${s.reps} חזרות · משקל גוף` : `${s.reps} חזרות`));
      const hb = s.hr_avg == null ? "" : `<span class="hrb" title="דופק ממוצע ${fmt(s.hr_avg, 0)}"><i style="width:${Math.max(6, Math.min(100, ((s.hr_avg - lo) / (hi - lo)) * 100)).toFixed(0)}%"></i></span>`;
      const rest = r.rest ? `${fmt(r.rest.duration_sec, 0)} שנ'${r.rest.hr_recovery != null ? ` <span class="rec">−${fmt(r.rest.hr_recovery, 0)}</span>` : ""}` : "—";
      return `<tr><td class="n">${i + 1}</td><td class="n">${esc(load)}</td><td class="n">${esc(fmt(s.duration_sec, 0))} שנ'</td><td class="n">${hb}${esc(fmt(s.hr_avg, 0))}</td><td class="n">${esc(fmt(s.hr_max, 0))}</td><td class="n">${rest}</td></tr>`; }).join("");
    return `<div class="exg"><h4>${esc(exName(k))}<span>${rows.length} ${plr(rows.length, "סט", "סטים")}${vol ? " · " + Math.round(vol).toLocaleString("he-IL") + ' ק"ג נפח' : ""}</span></h4><div class="scroll"><table><thead><tr><th class="n">סט</th><th class="n">חזרות × משקל</th><th class="n">זמן</th><th class="n">דופק ממוצע</th><th class="n">דופק מקסימלי</th><th class="n">מנוחה · התאוששות דופק</th></tr></thead><tbody>${trs}</tbody></table></div></div>`;
  }).join("");
}
function getProgress(ex) {
  if (!st.prog[ex]) st.prog[ex] = getJson("/api/v1/strength/progress?days=3650&exercise=" + encodeURIComponent(ex)).then((r) => (Array.isArray(r) ? r : (r.data || [])).map((x) => Object.assign({}, x, { date: dateStr(x.date) })).sort((a, b) => a.date.localeCompare(b.date))).catch(() => { delete st.prog[ex]; return null; });
  return st.prog[ex];
}
const isBW = (rows) => !rows.some((r) => r.top_weight_kg > 0);
async function renderProgress() {
  const el = $("exProg"); if (!el || !st.ex) return; const ex = st.ex;
  dropStChart();
  el.innerHTML = `<div class="skeleton" style="height:260px"></div>`;
  const rows = await getProgress(ex); if (st.ex !== ex || $("exProg") !== el) return;
  if (!rows) { el.innerHTML = strengthEmpty("לא ניתן לטעון התקדמות", "בחרו שוב את התרגיל כדי לנסות שוב."); return; }
  if (!rows.length) { el.innerHTML = strengthEmpty("אין היסטוריה לתרגיל הזה", "עדיין לא נרשם כלום."); return; }
  const bw = isBW(rows), labels = rows.map((r) => r.date);
  const best = bw ? Math.max(...rows.map((r) => r.top_set_reps || 0)) : Math.max(...rows.map((r) => r.top_weight_kg || 0)), e1 = Math.max(0, ...rows.map((r) => r.best_est_1rm_kg || 0));
  const kp = bw ? [["אימונים", rows.length, ""], ["הסט הטוב ביותר", best, "חזרות"], ["סך חזרות", rows.reduce((a, r) => a + (r.reps || 0), 0), ""]] : [["אימונים", rows.length, ""], ["הסט הכבד ביותר", fmt(best), KG], ["1RM משוער מרבי", e1 ? fmt(e1) : "—", e1 ? KG : ""]];
  el.innerHTML = `<div class="kpis sm" style="margin-bottom:14px">${kp.map((k) => `<div class="kpi"><div class="lbl">${k[0]}</div><div class="big num">${esc(k[1])}<small>${k[2]}</small></div></div>`).join("")}</div>${rows.length < 2 ? `<p class="muted">עד כה רק אימון אחד. מגמה תופיע אחרי הבא.</p>` : ""}<div class="ch"><canvas id="exChart"></canvas></div>${bw ? `<p class="muted" style="margin:10px 0 0">תרגיל משקל גוף: מוצגות חזרות במקום משקל.</p>` : ""}`;
  const tick = { callback: function (v) { return shortDate(labels[v]); }, color: cssv("--ink-3"), font: { size: 11 }, maxTicksLimit: 10, maxRotation: 0 };
  const ds = bw
    ? [{ type: "line", label: "סט שיא (חזרות)", data: rows.map((r) => r.top_set_reps), borderColor: cssv("--accent-2"), backgroundColor: cssv("--accent-2"), borderWidth: 2.5, pointRadius: 3, tension: .25, yAxisID: "y", order: 1 },
       { type: "bar", label: "סך חזרות", data: rows.map((r) => r.reps), backgroundColor: cssv("--s6") + "55", borderRadius: 4, yAxisID: "y1", order: 2 }]
    : [{ type: "line", label: 'משקל סט שיא (ק"ג)', data: rows.map((r) => r.top_weight_kg), borderColor: cssv("--accent-2"), backgroundColor: cssv("--accent-2"), borderWidth: 2.5, pointRadius: 3, tension: .25, yAxisID: "y", order: 1 },
       { type: "line", label: '1RM משוער (ק"ג)', data: rows.map((r) => r.best_est_1rm_kg), borderColor: cssv("--s1"), backgroundColor: cssv("--s1"), borderWidth: 2, borderDash: [6, 3], pointRadius: 2, tension: .25, spanGaps: true, yAxisID: "y", order: 1 },
       { type: "bar", label: 'נפח (ק"ג)', data: rows.map((r) => r.volume_kg), backgroundColor: cssv("--s6") + "55", borderRadius: 4, yAxisID: "y1", order: 2 }];
  const ax = axes({ x: { ticks: tick }, y: { beginAtZero: true, title: { display: true, text: bw ? "חזרות" : KG, color: cssv("--ink-3") } } });
  ax.y1 = { position: "right", beginAtZero: true, grid: { drawOnChartArea: false }, ticks: { color: cssv("--ink-3"), font: { size: 11 } }, border: { display: false }, title: { display: true, text: bw ? "סך חזרות" : 'נפח ק"ג', color: cssv("--ink-3") } };
  stChart = mk("training", "exChart", { type: "bar", data: { labels, datasets: ds }, options: chartBase({ interaction: { mode: "index", intersect: false }, plugins: { legend: legendOpts(), tooltip: tooltipOpts({ title: (it) => shortDate(it[0].label), label: (it) => ` ${it.dataset.label}: ${fmt(it.raw)}` }) }, scales: ax }) });
}
async function renderPlanLast() {
  const el = $("planLast"); if (!el) return;
  if (!state.apiOk) { el.innerHTML = strengthEmpty("היסטוריית הכוח לא זמינה", "ה-API של הבריאות לא מחובר. נסו שוב כשהוא יחזור."); return; }
  if (st.rows === null) { el.innerHTML = `<div class="skm"><div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div></div>`; loadStrength().then(strengthRefresh); return; }
  if (st.err || !st.rows.length) { el.innerHTML = strengthEmpty(st.err ? "לא ניתן לטעון נתוני כוח" : "אין היסטוריית כוח עדיין", st.err ? "נקודות הקצה של הכוח לא הגיבו." : "תרגילים יופיעו כאן אחרי שאימון כוח יסתנכרן מ-Garmin."); return; }
  const exs = exerciseList().map((e) => e[0]);
  el.innerHTML = `<div class="skm"><div class="skeleton"></div><div class="skeleton"></div><div class="skeleton"></div></div>`;
  const progs = await Promise.all(exs.map(getProgress)); if ($("planLast") !== el || current !== "plan") return;
  try {
  const tr = exs.map((k, i) => { const r = progs[i]; if (!r || !r.length) return ""; const l = r[r.length - 1], bw = isBW(r), e1 = Math.max(0, ...r.map((x) => x.best_est_1rm_kg || 0));
    return `<tr><td>${esc(exName(k))}</td><td class="n">${esc(shortDate(l.date))}</td><td class="n">${!(l.top_weight_kg > 0) ? esc("משקל גוף × " + (l.top_set_reps || "—")) : esc(fmt(l.top_weight_kg) + ' ק"ג × ' + (l.top_set_reps || "—"))}</td><td class="n">${esc(l.sets)}</td><td class="n">${e1 ? esc(fmt(e1) + ' ק"ג') : "—"}</td><td class="n">${r.length}</td></tr>`; }).join("");
  el.innerHTML = `<table><thead><tr><th>תרגיל</th><th class="n">בוצע לאחרונה</th><th class="n">סט שיא אחרון</th><th class="n">סטים</th><th class="n">1RM משוער מרבי</th><th class="n">אימונים</th></tr></thead><tbody>${tr}</tbody></table>`;
  } catch (e) {  // never leave the skeleton spinning: show what went wrong
    console.error("plan table", e);
    el.innerHTML = strengthEmpty("לא ניתן לבנות את הטבלה", String((e && e.message) || e));
  }
}
