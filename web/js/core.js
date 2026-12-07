"use strict";

/* ─── API base ───────────────────────────────── */
// Served by the home-server Caddy (docker compose, 127.0.0.1:8098 or the Cloudflare Tunnel): the API is same-origin
// under /api/*, so the default base is ''. Only a dev server on another localhost port (e.g. :5500) or file:// uses :8000.
const isLocalHost = ["localhost", "127.0.0.1", "[::1]", "::1"].includes(location.hostname) || location.protocol === "file:";
const isOwnServer = location.port === "8098";
function resolveApiBase() {
  let o = null;
  try { o = new URLSearchParams(location.search).get("api"); } catch (e) {}
  if (o) { try { const u = new URL(o); if (u.protocol === "http:" || u.protocol === "https:") return u.origin + u.pathname.replace(/\/+$/, ""); } catch (e) {} }
  return isLocalHost && !isOwnServer ? "http://localhost:8000" : "";
}
const API_BASE = resolveApiBase();

/* ─── constants ──────────────────────────────── */
const METRICS = [
  { key: "restingHr", label: "דופק מנוחה", unit: "פעימות לדקה", color: "#eb6834", roll: true },
  { key: "steps",     label: "צעדים",      unit: "צעדים ליום", color: "#2a78d6", roll: true, int: true },
  { key: "weight",    label: "משקל",       unit: 'ק"ג',        color: "#0fa77a", roll: false },
];
const SPORT_COLORS = { running: "#0fa77a", cycling: "#2a78d6", "road biking": "#2a78d6", "indoor cycling": "#5aa0ec", walking: "#e0a100", "strength training": "#eb6834", basketball: "#7c5cff", "lap swimming": "#19b6d9", swimming: "#19b6d9", hiking: "#6aa84f", pilates: "#c77dba", yoga: "#c77dba", mobility: "#c77dba", "indoor cardio": "#ff7eb3", other: "#64748b" };
const KG = 'ק"ג', KM = 'ק"מ', CM = 'ס"מ', MIN = "דק'", SEC = "שנ'", BPM = "פעימות לדקה";

const state = { snap: null, history: [], workouts: [], wsummary: null, range: 90, sport: "all", showAllWorkouts: false, apiOk: null };

/* ─── helpers ────────────────────────────────── */
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
const num = (v) => { if (v === null || v === undefined || v === "") return null; const n = Number(v); return Number.isFinite(n) ? n : null; };
const first = (o, keys) => { for (const k of keys) { const v = o && o[k]; if (v !== undefined && v !== null && v !== "") return v; } return null; };
const fmt = (v, d = 1, fb = "—") => { if (v == null || !Number.isFinite(v)) return fb; return Number.isInteger(v) ? String(v) : v.toFixed(d); };
const avg = (a) => { const c = a.filter((v) => v != null); return c.length ? c.reduce((x, y) => x + y, 0) / c.length : null; };
const median = (a) => { const s = a.filter((v) => v != null).sort((x, y) => x - y); if (!s.length) return null; const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const sd = (a) => { const c = a.filter((v) => v != null); if (c.length < 2) return null; const m = avg(c); return Math.sqrt(c.reduce((s, v) => s + (v - m) ** 2, 0) / (c.length - 1)); };
const pct = (a, p) => { const s = a.filter((v) => v != null).sort((x, y) => x - y); if (!s.length) return null; const i = (p / 100) * (s.length - 1), lo = Math.floor(i), hi = Math.ceil(i); return lo === hi ? s[lo] : s[lo] + (s[hi] - s[lo]) * (i - lo); };
const dateStr = (v) => { if (!v) return ""; const s = String(v); const m = s.match(/^\d{4}-\d{2}-\d{2}/); if (m) return m[0]; const t = Date.parse(s); return Number.isFinite(t) ? new Date(t).toISOString().slice(0, 10) : ""; };
const shortDate = (d) => new Date(d + "T00:00:00Z").toLocaleDateString("he-IL", { month: "short", day: "numeric", timeZone: "UTC" });
const longDate = (d) => new Date(d + "T00:00:00Z").toLocaleDateString("he-IL", { weekday: "short", month: "short", day: "numeric", timeZone: "UTC" });
const rolling = (vals, w = 7) => vals.map((_, i) => { const sl = vals.slice(Math.max(0, i - w + 1), i + 1).filter((v) => v != null); return sl.length ? sl.reduce((a, b) => a + b, 0) / sl.length : null; });
const cssv = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const prettySport = (t) => String(t || "other").replace(/_/g, " ");
const sportColor = (t) => SPORT_COLORS[prettySport(t).toLowerCase()] || SPORT_COLORS.other;
const SPORT_HE = { running: "ריצה", cycling: "רכיבה", "road biking": "רכיבת כביש", "indoor cycling": "רכיבה במקום", walking: "הליכה", "strength training": "אימון כוח", basketball: "כדורסל", "lap swimming": "שחייה", swimming: "שחייה", hiking: "טיול רגלי", pilates: "פילאטיס", yoga: "יוגה", mobility: "גמישות", stretching: "מתיחות", "indoor cardio": "אירובי במקום", elliptical: "אליפטיקל", rowing: "חתירה", skiing: "סקי", other: "אחר" };
const sportLabel = (t) => SPORT_HE[String(t || "other").toLowerCase()] || prettySport(t);
const UNIT_HE = { kg: 'ק"ג', reps: "חזרות", s: "שנ'", cm: 'ס"מ', bpm: "פעימות לדקה", min: "דק'", m: "מ'", km: 'ק"מ' };
const unitHe = (u) => UNIT_HE[u] || u || "";
const plr = (n, one, many) => (n === 1 ? one : many);
const BACKEND_HE = { "Dumbbell weights are logged as the TOTAL of both dumbbells.": "משקלי משקולות היד נרשמים כסכום של שתי המשקולות." };
const NOTE_SUB = { "Strength load": "עומס כוח", "Strength duration": "משך אימוני כוח", "Running speed": "מהירות ריצה", "Running cadence": "קדנס ריצה" };
const NOTE_FIX = [["Not enough running data points yet.", "אין עדיין מספיק נתוני ריצה."], ["Not enough data points yet.", "אין עדיין מספיק נקודות נתונים."], ["No strength-specific signal found in available columns.", "לא נמצא אות ייחודי לאימוני כוח בנתונים הזמינים."], ["No activities date column found.", "לא נמצאה עמודת תאריך בפעילויות."]];
function heNote(s) {
  let x = String(s == null ? "" : s);
  x = x.replace(/(Strength load|Strength duration|Running speed|Running cadence) (improved|declined) ([\d.]+)% between early and recent window\./g, (m, a, d, n) => `${NOTE_SUB[a]} ${d === "improved" ? "השתפר" : "ירד"} ב-${n}% בין התקופה המוקדמת לאחרונה.`);
  NOTE_FIX.forEach((f) => { x = x.split(f[0]).join(f[1]); });
  Object.keys(NOTE_SUB).forEach((k) => { x = x.split(k).join(NOTE_SUB[k]); });
  return x;
}
const heText = (s) => { const t = String(s == null ? "" : s); if (BACKEND_HE[t]) return BACKEND_HE[t]; if (/TOTAL of both dumbbells/i.test(t)) return BACKEND_HE["Dumbbell weights are logged as the TOTAL of both dumbbells."]; return t; };
const ICONS = {
  utensils: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 2v7c0 1.1.9 2 2 2h4a2 2 0 0 0 2-2V2M7 2v20M21 15V2a5 5 0 0 0-5 5v6c0 1.1.9 2 2 2h3zm0 0v7"/></svg>',
  chart: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18M7 15l4-4 3 3 5-6"/></svg>',
  cloud: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17.5 19H9a7 7 0 1 1 6.7-9h1.8a4.5 4.5 0 0 1 0 9zM2 2l20 20"/></svg>',
  dumbbell: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M6.5 6.5v11M17.5 6.5v11M3 9v6M21 9v6M6.5 12h11"/></svg>',
};
function emptyBlock(title, text, icon = "chart", tight = true) {
  return `<div class="empty ${tight ? "tight" : ""}"><div class="ico">${ICONS[icon] || ICONS.chart}</div><b>${esc(title)}</b><p>${esc(text)}</p></div>`;
}

/* ─── fetch ──────────────────────────────────── */
async function getJson(path, ms = 20000) {
  const ctl = new AbortController(); const t = setTimeout(() => ctl.abort(), ms);
  try {
    const res = await fetch(API_BASE + path, { headers: { Accept: "application/json" }, mode: "cors", signal: ctl.signal });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const txt = await res.text(); return txt ? JSON.parse(txt) : {};
  } finally { clearTimeout(t); }
}
async function postJson(path, body) {
  const res = await fetch(API_BASE + path, { method: "POST", headers: { Accept: "application/json", "Content-Type": "application/json" }, body: JSON.stringify(body), mode: "cors" });
  if (!res.ok) throw new Error("HTTP " + res.status);
  const txt = await res.text(); return txt ? JSON.parse(txt) : {};
}

/* ─── normalizers ────────────────────────────── */
function normalizeHistory(p) {
  const rows = Array.isArray(p) ? p : Array.isArray(p && p.data) ? p.data : Array.isArray(p && p.history) ? p.history : [];
  return rows.map((r) => ({
    date: dateStr(first(r, ["date", "timestamp", "as_of"])),
    restingHr: num(first(r, ["resting_hr", "restingHr", "rhr"])), steps: num(first(r, ["total_steps", "steps"])),
    weight: num(first(r, ["weight_kg", "weight", "body_weight_kg"])),
  })).filter((r) => r.date && [r.restingHr, r.steps, r.weight].some((v) => v !== null)).sort((a, b) => a.date.localeCompare(b.date));
}
function normalizeWorkouts(p) {
  const rows = Array.isArray(p && p.data) ? p.data : Array.isArray(p) ? p : [];
  return rows.map((r) => {
    const s = num(first(r, ["duration_sec", "durationSec"])), m = num(first(r, ["distance_m", "distanceM"]));
    return { date: dateStr(first(r, ["date", "timestamp"])), name: first(r, ["activity_name", "activityName"]) || "Workout",
      type: prettySport(first(r, ["activity_type", "activityType", "sport_type", "sportType"]) || "other").toLowerCase(),
      durMin: num(first(r, ["duration_min", "durationMin"])) ?? (s ? s / 60 : null), distKm: num(first(r, ["distance_km", "distanceKm"])) ?? (m ? m / 1000 : null),
      avgHr: num(first(r, ["average_hr", "avg_hr", "avgHr"])), load: num(first(r, ["training_load", "trainingLoad"])) };
  }).filter((r) => r.date).sort((a, b) => a.date.localeCompare(b.date));
}
/* ─── windows ────────────────────────────────── */
function lastDataDate() { const h = state.history; return h.length ? h[h.length - 1].date : new Date().toISOString().slice(0, 10); }
function cutoff() { if (!isFinite(state.range)) return "0000-00-00"; const d = new Date(lastDataDate() + "T00:00:00Z"); d.setUTCDate(d.getUTCDate() - state.range + 1); return d.toISOString().slice(0, 10); }
const histWin = () => { const c = cutoff(); return state.history.filter((r) => r.date >= c); };
const workWin = () => { const c = cutoff(); return state.workouts.filter((r) => r.date >= c); };

/* ─── charts ─────────────────────────────────── */
const charts = {};
function destroyView(v) { (charts[v] || []).forEach((c) => { try { c.destroy(); } catch (e) {} }); charts[v] = []; }
function mk(view, id, cfg) {
  const cv = $(id); if (!cv) return null;
  if (typeof Chart === "undefined") { cv.parentElement.innerHTML = emptyBlock("התרשימים לא זמינים", "לא ניתן היה לטעון את ספריית התרשימים. בדקו את החיבור ורעננו את הדף.", "chart"); return null; }
  const c = new Chart(cv.getContext("2d"), cfg); (charts[view] = charts[view] || []).push(c); return c;
}
function chartBase(extra = {}) {
  return Object.assign({ responsive: true, maintainAspectRatio: false, animation: { duration: 350 } }, extra);
}
function axes(o = {}) {
  const tick = cssv("--ink-3"), grid = cssv("--line");
  return { x: Object.assign({ ticks: { color: tick, font: { size: 11 }, maxTicksLimit: 10, maxRotation: 0 }, grid: { display: false }, border: { color: grid } }, o.x),
           y: Object.assign({ ticks: { color: tick, font: { size: 11 } }, grid: { color: grid }, border: { display: false } }, o.y) };
}
function tooltipOpts(cb = {}) { return { backgroundColor: "rgba(10,12,13,.94)", titleColor: "#fff", bodyColor: "#e8eeee", borderColor: "rgba(255,255,255,.1)", borderWidth: 1, rtl: true, textDirection: "rtl", padding: 10, cornerRadius: 12, boxPadding: 4, callbacks: cb }; }
function legendOpts(show = true) { return { display: show, rtl: true, textDirection: "rtl", labels: { color: cssv("--ink-2"), font: { size: 12 }, usePointStyle: true, boxWidth: 8, boxHeight: 8, padding: 14 } }; }
function titleOpts(t) { return { display: !!t, text: t, color: cssv("--ink-3"), font: { size: 12, weight: "600" }, padding: { bottom: 8 } }; }
