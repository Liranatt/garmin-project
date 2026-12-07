"use strict";

/* ─── PERFORMANCE ────────────────────────────── */
const perf = { p: null };
const MG_HE = { back: "גב", chest: "חזה", legs: "רגליים", shoulders: "כתפיים", arms: "ידיים", core: "בטן", other: "אחר" };
function getPerf() { if (!perf.p) perf.p = getJson("/api/v1/performance", 30000).catch((e) => { perf.p = null; throw e; }); return perf.p; }
const pfCard = (title, sub, body) => `<div class="card">${sectionHead(title, sub ? `<span class="muted">${esc(sub)}</span>` : "")}${body}</div>`;
const pfTile = (label, v, unit, cap) => tile(label, v == null ? null : fmt(Number(v), 1), unit, cap ? cap2(cap) : "");
const pfTick = (labels) => ({ callback: function (v) { return shortDate(labels[v]); }, color: cssv("--ink-3"), font: { size: 11 }, maxTicksLimit: 6, maxRotation: 0 });
function pfChart(id, type, labels, datasets, o = {}) {
  const ax = axes({ x: { ticks: pfTick(labels) }, y: Object.assign({ beginAtZero: !!o.zero }, o.y || {}) });
  if (o.y1) ax.y1 = Object.assign({ position: "right", grid: { drawOnChartArea: false }, ticks: { color: cssv("--ink-3"), font: { size: 11 } }, border: { display: false }, beginAtZero: true }, o.y1);
  return mk("performance", id, { type, data: { labels, datasets }, options: chartBase({ interaction: { mode: "index", intersect: false }, plugins: { legend: legendOpts(!!o.legend), tooltip: tooltipOpts({ title: (it) => shortDate(it[0].label) }) }, scales: ax }) });
}
const pfLn = (label, data, color, o = {}) => Object.assign({ type: "line", label, data, borderColor: color, backgroundColor: color, borderWidth: 2.2, pointRadius: data.length > 40 ? 0 : 3, tension: .25, spanGaps: true }, o);
const secHe = (v) => (v == null ? "—" : v >= 60 ? mmss(Math.round(v)) : fmt(Number(v), 1) + " שנ'");
function pfLifts(p) {
  const L = p.lifts || [];
  if (!L.length) return { html: pfCard("כוח", "", emptyBlock("יתמלא אחרי האימונים הראשונים", "אחרי אימוני כוח עם משקל וחזרות יופיעו כאן השיאים וההתקדמות של תרגילי המפתח.", "dumbbell")) };
  const html = L.map((l, i) => {
    const u = l.metric === "max_reps" ? "חזרות" : 'ק"ג', d = l.latest != null && l.first != null ? l.latest - l.first : null;
    return `<div class="pf-lift"><div class="head"><h3 dir="auto">${esc(LIFT_HE[l.key] || l.label)}</h3>${d != null && l.sessions.length > 1 ? dpill(d, signed(d) + " " + u + " מההתחלה", "up") : ""}</div>
      <div class="kpis tiles">${pfTile("אחרון", l.latest, u)}${pfTile("שיא", l.best, u)}${pfTile("ראשון", l.first, u)}</div>
      ${l.sessions.length > 1 ? `<div class="ch xs"><canvas id="pf_lift_${i}"></canvas></div>` : '<p class="muted" style="margin:8px 0 0">נדרשים לפחות שני אימונים לגרף.</p>'}
      <div class="muted">${l.metric === "max_reps" ? "מקסימום חזרות בסט" : "1RM משוער לפי אימון"}</div></div>`;
  }).join("");
  return { html: pfCard("כוח", "תרגילי מפתח", `<div class="pf-lifts">${html}</div>`), draw() { L.forEach((l, i) => { if (l.sessions.length > 1) pfChart("pf_lift_" + i, "line", l.sessions.map((s) => s.date), [pfLn(l.metric === "max_reps" ? "חזרות" : 'ק"ג', l.sessions.map((s) => s[l.metric]), cssv("--accent-2"))]); }); } };
}
function pfSets(p) {
  const ws = p.weekly_sets || { weeks: [] }, band = ws.target_range || [10, 20], lo = band[0], hi = band[1];
  if (!ws.weeks.some((w) => w.total > 0)) return { html: pfCard("סטים שבועיים לקבוצת שריר", `יעד ${lo}–${hi}`, emptyBlock("יתמלא אחרי האימונים הראשונים", "אחרי אימוני כוח עם סטים רשומים תראו כאן כמה סטים קשים עשיתם לכל קבוצת שריר בשבוע.", "dumbbell")) };
  const gs = (ws.groups || Object.keys(MG_HE)).filter((g) => g !== "other" || ws.weeks.some((w) => w.sets[g] > 0));
  const cl = (v) => (v === 0 ? "z" : v < lo ? "u" : v <= hi ? "o" : "x");
  const cur = ws.weeks[ws.weeks.length - 1];
  const now = `<div class="pf-now">${gs.map((g) => `<div class="pf-g ${cl(cur.sets[g] || 0)}"><b class="num">${cur.sets[g] || 0}</b><span>${MG_HE[g] || esc(g)}</span></div>`).join("")}</div>`;
  const rows = ws.weeks.slice().reverse().map((w) => `<tr><th>${esc(shortDate(w.week_start))}${w === cur ? ' <span class="muted">(השבוע)</span>' : ""}</th>${gs.map((g) => `<td class="pf-c ${cl(w.sets[g] || 0)}">${w.sets[g] || 0}</td>`).join("")}<td class="n">${w.total}</td></tr>`).join("");
  return { html: pfCard("סטים שבועיים לקבוצת שריר", `סטים קשים לשבוע, יעד ${lo}–${hi}`, `<div class="sub" style="margin-top:0">השבוע</div>${now}
    <div class="pf-leg"><span class="pf-k u">מתחת ל-${lo}</span><span class="pf-k o">${lo}–${hi} (בטווח)</span><span class="pf-k x">מעל ${hi}</span></div>
    <div class="scroll"><table class="pf-t"><thead><tr><th>שבוע</th>${gs.map((g) => `<th class="n">${MG_HE[g] || esc(g)}</th>`).join("")}<th class="n">סה"כ</th></tr></thead><tbody>${rows}</tbody></table></div>`) };
}
function pfAdh(p) {
  const a = p.adherence || { weeks: [] };
  if (!a.weeks.some((w) => w.committed > 0 || w.done > 0)) return { html: pfCard("עמידה בהתחייבות", "", emptyBlock("יתמלא אחרי האימונים הראשונים", "סמנו ביומן רשומות מסוג אימון (התחייבות), ובכל שבוע נשווה כמה תכננתם למה שבוצע.", "chart")) };
  const L = a.weeks.map((w) => w.week_start);
  return { html: pfCard("עמידה בהתחייבות", "אימונים שתוכננו מול בוצעו", `<div class="sumline" style="margin:0 0 8px"><span class="pill ${a.streak_weeks > 0 ? "up" : "soft"}">רצף: ${a.streak_weeks} ${plr(a.streak_weeks, "שבוע", "שבועות")} ברצף</span></div><div class="ch sm"><canvas id="pf_adh"></canvas></div>`),
    draw() { pfChart("pf_adh", "bar", L, [{ label: "תוכננו", data: a.weeks.map((w) => w.committed), backgroundColor: cssv("--s6") + "88", borderRadius: 5 }, { label: "בוצעו", data: a.weeks.map((w) => w.done), backgroundColor: cssv("--accent-2"), borderRadius: 5 }], { legend: true, zero: true, y: { ticks: { stepSize: 1, color: cssv("--ink-3") } } }); } };
}
function pfLoad(p) {
  const l = p.load || { weeks: [] };
  if (!l.weeks.some((w) => w.minutes > 0 || w.srpe > 0)) return { html: pfCard("עומס", "", emptyBlock("יתמלא אחרי האימונים הראשונים", "דקות אימון ועומס (דקות × מאמץ מורגש) יופיעו אחרי אימונים ודיבריפים.", "chart")) };
  const L = l.weeks.map((w) => w.week_start), jumps = l.weeks.filter((w) => w.jump);
  return { html: pfCard("עומס", "דקות ו-RPE × דקות לשבוע", `${jumps.map((w) => `<div class="finding warn"><b>שבוע ${esc(shortDate(w.week_start))}:</b> קפיצה של יותר מ-${esc(l.jump_threshold_pct || 30)}% בעומס (${esc(signed(w.change_pct, 0))}%).</div>`).join("")}<div class="ch sm" style="margin-top:10px"><canvas id="pf_load"></canvas></div>`),
    draw() { pfChart("pf_load", "bar", L, [{ label: "דקות", data: l.weeks.map((w) => w.minutes), backgroundColor: cssv("--s1") + "aa", borderRadius: 5, yAxisID: "y" }, { label: "RPE × דקות", data: l.weeks.map((w) => w.srpe), backgroundColor: l.weeks.map((w) => (w.jump ? cssv("--down") : cssv("--accent-2"))), borderRadius: 5, yAxisID: "y1" }], { legend: true, zero: true, y1: {} }); } };
}
function pfRun(p) {
  const runs = (p.running && p.running.runs) || [], swims = (p.swimming && p.swimming.swims) || [];
  if (!runs.length && !swims.length) return { html: pfCard("ריצה ושחייה", "", emptyBlock("יתמלא אחרי האימונים הראשונים", "אחרי ריצות ושחיות עם מרחק יופיעו כאן יעילות, קצב ומגמה.", "chart")) };
  let h = "", draws = [];
  if (runs.length) {
    const t = p.running.efficiency_trend_per_30d;
    const txt = t == null ? "אין עדיין מספיק ריצות עם דופק למגמה (נדרשות 4)." : Math.abs(t) < 0.0005 ? "היעילות יציבה." : t > 0 ? `היעילות משתפרת: ${fmt(t, 3)} מ׳/דק׳ לפעימה בכל 30 יום.` : `היעילות יורדת: ${fmt(Math.abs(t), 3)} מ׳/דק׳ לפעימה בכל 30 יום.`;
    const eff = runs.filter((r) => r.efficiency != null);
    h += `<div class="sub" style="margin-top:0">ריצה</div><div class="finding ${t != null && t < -0.0005 ? "warn" : ""}">${esc(txt)}</div>`;
    if (eff.length > 1) { h += `<div class="ch sm" style="margin-top:10px"><canvas id="pf_eff"></canvas></div><p class="muted" style="margin:6px 0 0">יעילות = מטרים בדקה לכל פעימת דופק (גבוה יותר טוב).</p>`; draws.push(() => pfChart("pf_eff", "line", eff.map((r) => r.date), [pfLn("יעילות", eff.map((r) => r.efficiency), cssv("--accent-2"))])); }
    h += `<div class="scroll" style="margin-top:10px"><table class="pf-t"><thead><tr><th>תאריך</th><th class="n">ק"מ</th><th class="n">קצב לק"מ</th><th class="n">דופק</th></tr></thead><tbody>${runs.slice(-8).reverse().map((r) => `<tr><td>${esc(shortDate(r.date))}</td><td class="n">${esc(fmt(r.distance_km, 2))}</td><td class="n">${esc(secHe(r.pace_s_per_km))}</td><td class="n">${r.avg_hr != null ? esc(fmt(r.avg_hr, 0)) : "—"}</td></tr>`).join("")}</tbody></table></div>`;
  }
  if (swims.length) {
    h += `<div class="sub">שחייה</div>`;
    if (swims.length > 1) { h += `<div class="ch xs"><canvas id="pf_swim"></canvas></div><p class="muted" style="margin:6px 0 0">קצב ל-100 מ' (נמוך יותר טוב).</p>`; draws.push(() => pfChart("pf_swim", "line", swims.map((r) => r.date), [pfLn("שנ' ל-100 מ'", swims.map((r) => r.pace_s_per_100m), cssv("--s1"))])); }
    h += `<div class="scroll" style="margin-top:10px"><table class="pf-t"><thead><tr><th>תאריך</th><th class="n">מרחק (מ')</th><th class="n">קצב ל-100 מ'</th></tr></thead><tbody>${swims.slice(-8).reverse().map((r) => `<tr><td>${esc(shortDate(r.date))}</td><td class="n">${esc(fmt(r.distance_m, 0))}</td><td class="n">${esc(secHe(r.pace_s_per_100m))}</td></tr>`).join("")}</tbody></table></div>`;
  }
  return { html: pfCard("ריצה ושחייה", "180 הימים האחרונים", h), draw() { draws.forEach((f) => f()); } };
}
function pfRecovery(p) {
  const r = p.recovery || {}, h = r.resting_hr || { series: [] }, ci = r.checkin || [], db = r.debriefs || [];
  if (!h.series.length && !ci.length && !db.length) return { html: pfCard("התאוששות", "", emptyBlock("יתמלא אחרי האימונים הראשונים", "דופק מנוחה, שינה מהצ'ק-אין והרגשה אחרי אימון יופיעו כאן.", "chart")) };
  let s = "", draws = [];
  if (h.series.length) {
    s += `<div class="sub" style="margin-top:0">דופק מנוחה</div><div class="sumline" style="margin:0 0 8px"><span class="pill soft">ממוצע 7 ימים ${h.avg7 != null ? esc(fmt(h.avg7, 0)) : "—"}</span><span class="pill soft">בסיס 28 ימים ${h.baseline28 != null ? esc(fmt(h.baseline28, 0)) : "—"}</span>${h.flag ? `<span class="pill warn">דופק המנוחה גבוה ב-${esc(fmt(h.delta, 1))} מהבסיס: כדאי להקל</span>` : ""}</div><div class="ch sm"><canvas id="pf_rhr"></canvas></div>`;
    draws.push(() => pfChart("pf_rhr", "line", h.series.map((x) => x.date), [pfLn("דופק מנוחה", h.series.map((x) => x.resting_hr), cssv("--s2"), { borderWidth: 1.5, pointRadius: 2 }), pfLn("ממוצע 7 ימים", h.series.map((x) => x.avg7), cssv("--s2"), { pointRadius: 0, borderWidth: 2.6 }), pfLn("בסיס 28 ימים", h.series.map((x) => x.baseline28), cssv("--ink-3"), { pointRadius: 0, borderDash: [6, 4], borderWidth: 1.5 })], { legend: true, y: { beginAtZero: false } }));
  }
  if (ci.length) { s += `<div class="sub">שינה בצ'ק-אין (14 ימים)</div><div class="ch xs"><canvas id="pf_sleep"></canvas></div>`; draws.push(() => pfChart("pf_sleep", "bar", ci.map((x) => x.date), [{ label: "שעות שינה", data: ci.map((x) => x.sleep_hours), backgroundColor: cssv("--s5") + "bb", borderRadius: 5 }], { zero: true })); }
  if (db.length) s += `<div class="sub">אחרי אימון</div><div class="scroll"><table class="pf-t"><thead><tr><th>תאריך</th><th class="n">הרגשה</th><th class="n">RPE</th><th class="n">הנאה</th></tr></thead><tbody>${db.slice().reverse().map((x) => `<tr><td>${x.date ? esc(shortDate(x.date)) : "—"}</td><td class="n">${x.feeling != null ? esc(x.feeling) : "—"}</td><td class="n">${x.rpe != null ? esc(x.rpe) : "—"}</td><td class="n">${x.enjoyment != null ? esc(x.enjoyment) : "—"}</td></tr>`).join("")}</tbody></table></div>`;
  return { html: pfCard("התאוששות", "", s), draw() { draws.forEach((f) => f()); } };
}
function pfBody(p) {
  const b = p.body || {}, w = b.weight || {}, wa = b.waist || {}, pr = b.protein || {}, hasW = w.series && w.series.length;
  if (!hasW && !(wa.series && wa.series.length) && !pr.days_logged) return { html: pfCard("גוף ותזונה", "", emptyBlock("יתמלא אחרי האימונים הראשונים", "שקילות מ-Garmin, היקף מותניים וארוחות יופיעו כאן.", "chart")) };
  const g = w.goal, tiles = [pfTile("מגמת משקל", w.trend_kg, 'ק"ג', w.latest ? "אחרון " + fmt(w.latest.weight_kg, 1) : ""), pfTile("יעד", g ? g.goal_kg : null, 'ק"ג', g ? "עד " + shortDate(g.goal_date) : "לא הוגדר"), pfTile("מול קו היעד", w.vs_goal_line_kg, 'ק"ג', w.vs_goal_line_kg == null ? "" : w.vs_goal_line_kg > 0 ? "מעל הקו" : "מתחת לקו"), pfTile("קצב", w.rate_kg_per_week, 'ק"ג בשבוע', w.needed_kg_per_week != null ? "נדרש " + fmt(w.needed_kg_per_week, 2) : ""), pfTile("היקף מותניים", wa.latest_cm, 'ס"מ', wa.change_cm != null ? "שינוי " + signed(wa.change_cm) : ""), tile("חלבון ביעד", pr.days_at_target != null ? pr.days_at_target + "/" + pr.days_logged : null, "ימים", cap2(pr.target_g ? `יעד ${pr.target_g} ג׳ · ${pr.window_days} ימים אחרונים` : "אין יעד חלבון"))].join("");
  return { html: pfCard("גוף ותזונה", "", `<div class="kpis tiles">${tiles}</div>${w.needed_rate_above_safe ? `<div class="finding warn">הקצב הנדרש ליעד גבוה מהקצב הבטוח.</div>` : ""}${hasW && w.series.length > 1 ? `<div class="ch sm" style="margin-top:12px"><canvas id="pf_wt"></canvas></div>` : ""}`),
    draw() {
      if (!(hasW && w.series.length > 1)) return;
      const L = w.series.map((x) => x.date), ds = [pfLn("משקל", w.series.map((x) => x.weight_kg), cssv("--s6"), { showLine: false, pointRadius: 2.5 }), pfLn("מגמה", w.series.map((x) => x.trend_kg), cssv("--accent-2"), { pointRadius: 0, borderWidth: 2.8 })];
      if (g) { const a = dayNum(g.start_date), z = dayNum(g.goal_date); ds.push(pfLn("קו יעד", L.map((d) => { const n = dayNum(d); return n < a || n > z || z === a ? null : g.start_kg + (g.goal_kg - g.start_kg) * ((n - a) / (z - a)); }), cssv("--s4"), { pointRadius: 0, borderDash: [6, 4], borderWidth: 1.8 })); }
      pfChart("pf_wt", "line", L, ds, { legend: true, y: { beginAtZero: false } });
    } };
}
function pfTestLabels(ft) { const m = {}; ((ft && ft.catalogue) || []).forEach((c) => { m[c.key] = c.label; (c.extras || []).forEach((e) => { m[e.key] = e.label; }); }); return m; }
function pfVal(v, u, reps) { return (u === "s" ? secHe(v) : fmt(Number(v), 1) + " " + unitHe(u)) + (reps ? ` × ${reps}` : ""); }
function pfTests(p, ft) {
  const T = p.tests || [];
  if (!T.length) return { html: pfCard("מבחנים", "", emptyBlock("יתמלא אחרי האימונים הראשונים", "אחרי מבחן ראשון ומבחן חוזר תראו כאן את השינוי בכל מבחן.", "dumbbell")) };
  const lab = pfTestLabels(ft);
  const rows = T.map((t) => {
    const ch = t.change, cls = t.improved == null ? "soft" : t.improved ? "up" : "down", arrow = ch == null || ch === 0 ? "•" : ch > 0 ? "▲" : "▼";
    const chTxt = ch == null ? "מבחן חוזר חסר" : t.unit === "s" ? (ch < 0 ? "−" : "+") + secHe(Math.abs(ch)) : signed(ch) + " " + unitHe(t.unit);
    return `<tr><td dir="auto">${esc(lab[t.key] || t.key)}</td><td class="n">${esc(pfVal(t.first.value, t.unit, t.first.reps))}</td><td class="n">${esc(pfVal(t.latest.value, t.unit, t.latest.reps))}</td><td class="n"><span class="pill ${cls}">${arrow} ${esc(chTxt)}</span></td></tr>`;
  }).join("");
  return { html: pfCard("מבחנים", "ראשון מול אחרון", `<div class="scroll"><table class="pf-t"><thead><tr><th>מבחן</th><th class="n">ראשון</th><th class="n">אחרון</th><th class="n">שינוי</th></tr></thead><tbody>${rows}</tbody></table></div>`) };
}
async function renderPerformance() {
  destroyView("performance"); const box = $("perfBody");
  if (!state.apiOk) { box.innerHTML = `<div class="card">${emptyBlock("ה-API של הבריאות לא מחובר", "מסך הביצועים צריך את ה-API. נסו שוב כשהוא יחזור.", "cloud", false)}</div>`; return; }
  box.innerHTML = '<div class="card"><div class="skeleton" style="height:200px"></div></div>';
  let p, ft;
  try { [p, ft] = await Promise.all([getPerf(), WK.ft ? WK.ft : getJson("/api/v1/fitness-tests").then((x) => { WK.ft = x; return x; }).catch(() => null)]); }
  catch (e) { box.innerHTML = `<div class="card">${retryBlock("לא ניתן לטעון את הביצועים", errTxt(e), "pf-retry")}</div>`; rendered.delete("performance"); return; }
  if (current !== "performance") { rendered.delete("performance"); return; }
  destroyView("performance");
  const blocks = [pfLifts, pfSets, pfAdh, pfLoad, pfRun, pfRecovery, pfBody, pfTests].map((fn) => { try { return fn(p, ft); } catch (e) { console.warn("performance block", e); return { html: `<div class="card">${emptyBlock("לא ניתן להציג את הבלוק הזה", "אין מספיק נתונים נקיים.")}</div>` }; } });
  box.innerHTML = blocks.map((b) => b.html).join("");
  blocks.forEach((b) => { if (b.draw) { try { b.draw(); } catch (e) { console.warn("performance chart", e); } } });
}

/* ─── TRENDS ─────────────────────────────────── */
async function renderTrends() {
  destroyView("trends"); const rows = histWin(), box = $("trendsBody");
  const mets = METRICS.filter((m) => rows.some((r) => r[m.key] != null));
  $("trendsSpan").textContent = rows.length ? `${shortDate(rows[0].date)} עד ${shortDate(rows[rows.length - 1].date)} · ${rows.length} ימים` : "";
  let ci = []; try { const p = await getPerf(); ci = (p.recovery && p.recovery.checkin) || []; } catch (e) {}
  if (current !== "trends") { rendered.delete("trends"); return; }
  destroyView("trends");
  const sl = ci.filter((x) => x.sleep_hours != null);
  if (!mets.length && !sl.length) { $("trendKpis").innerHTML = ""; box.innerHTML = `<div class="card">${emptyBlock("אין נתונים בטווח הזה", "בחרו טווח ארוך יותר או בדקו את החיבור ל-API.")}</div>`; return; }
  const k = mets.map((m) => { const v = avg(rows.map((r) => r[m.key])); return `<div class="kpi"><div class="lbl">ממוצע ${esc(m.label)}</div><div class="big num">${esc(m.int ? Math.round(v).toLocaleString("he-IL") : fmt(v))}<small>${esc(m.unit)}</small></div></div>`; });
  if (sl.length) k.push(`<div class="kpi"><div class="lbl">ממוצע שינה (צ'ק-אין)</div><div class="big num">${esc(fmt(avg(sl.map((x) => x.sleep_hours))))}<small>שעות</small></div></div>`);
  $("trendKpis").innerHTML = k.join("");
  box.innerHTML = mets.map((m) => `<div class="card"><div class="head"><h2>${esc(m.label)}</h2><span class="muted">${esc(m.unit)}${m.roll ? " · קו מקווקו: ממוצע 7 ימים" : ""}</span></div><div class="ch sm"><canvas id="tr_${m.key}"></canvas></div></div>`).join("")
    + (sl.length ? `<div class="card"><div class="head"><h2>שינה (צ'ק-אין)</h2><span class="muted">14 הימים האחרונים, שעות</span></div><div class="ch sm"><canvas id="tr_sleep"></canvas></div></div>` : "");
  mets.forEach((m) => {
    const vals = rows.map((r) => r[m.key]), labels = rows.map((r) => r.date), ds = [{ label: m.label, data: vals, borderColor: m.color, backgroundColor: m.color + "22", borderWidth: 2, pointRadius: rows.length > 120 ? 0 : 2, tension: .3, spanGaps: true }];
    if (m.roll) ds.push({ label: m.label + " (ממוצע 7 ימים)", data: rolling(vals), borderColor: m.color + "99", borderWidth: 1.5, borderDash: [6, 3], pointRadius: 0, tension: .4, spanGaps: true });
    mk("trends", "tr_" + m.key, { type: "line", data: { labels, datasets: ds }, options: chartBase({ interaction: { mode: "index", intersect: false }, plugins: { legend: { display: false }, tooltip: tooltipOpts({ title: (it) => shortDate(it[0].label), label: (it) => ` ${it.dataset.label}: ${fmt(it.raw)}` }) }, scales: axes({ x: { ticks: { callback: function (v) { return shortDate(labels[v]); }, color: cssv("--ink-3"), font: { size: 11 }, maxTicksLimit: 8, maxRotation: 0 } }, y: { beginAtZero: false } }) }) });
  });
  if (sl.length) {
    const labels = sl.map((x) => x.date);
    mk("trends", "tr_sleep", { type: "bar", data: { labels, datasets: [{ label: "שעות שינה", data: sl.map((x) => x.sleep_hours), backgroundColor: "#7c5cffbb", borderRadius: 5 }] }, options: chartBase({ plugins: { legend: { display: false }, tooltip: tooltipOpts({ title: (it) => shortDate(it[0].label), label: (it) => { const q = sl[it.dataIndex].sleep_quality; return ` ${fmt(it.raw)} שעות` + (q != null ? ` · איכות ${q}/5` : ""); } }) }, scales: axes({ x: { ticks: { callback: function (v) { return shortDate(labels[v]); }, color: cssv("--ink-3"), font: { size: 11 }, maxRotation: 0 } }, y: { beginAtZero: true } }) }) });
  }
}
