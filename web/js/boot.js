"use strict";

/* ─── router ─────────────────────────────────── */
const VIEW_HE = { home: "בית", calendar: "לוח שנה", trends: "מגמות", training: "אימונים", performance: "ביצועים", nutrition: "תזונה", plan: "תוכנית", start: "התחלה" };
const VIEWS = { home: renderHome, calendar: renderCalendar, trends: renderTrends, training: renderTraining, performance: renderPerformance, nutrition: renderNutrition, plan: renderPlan, start: renderStart };
const ALIAS = { today: "home", patterns: "performance", lab: "performance", schedule: "calendar" };
const RANGE_VIEWS = ["trends", "training"];
const rendered = new Set(); let current = "home"; let loaded = false;
function show(name) {
  name = ALIAS[name] || name; if (!VIEWS[name]) name = "home"; current = name;
  Object.keys(VIEWS).forEach((v) => { $("v-" + v).hidden = v !== name; });
  document.querySelectorAll(".nav a").forEach((a) => { if (a.dataset.v === name) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  const a = document.querySelector('.nav a[aria-current="page"]'); if (a && a.scrollIntoView) { try { a.scrollIntoView({ block: "nearest", inline: "center" }); } catch (e) {} }
  if (loaded && !rendered.has(name)) { rendered.add(name); VIEWS[name](); }
  else (charts[name] || []).forEach((c) => { try { c.resize(); } catch (e) {} });
  document.title = (name === "home" ? "הבריאות שלי" : VIEW_HE[name] + " · הבריאות שלי") + " — Liran Attar";
  window.scrollTo(0, 0);
}
function route() { const [name, q] = (location.hash || "#home").slice(1).split("?"); const qp = new URLSearchParams(q || ""); if ((ALIAS[name] || name) === "plan") rendered.delete("plan"); if (qp.get("w")) WK.want = qp.get("w"); show(name); if (WK.want) setTimeout(wkGoto, 150); SS.want = qp.get("s"); if (SS.want) setTimeout(scrollWant, 90); }
function invalidate(views) { views.forEach((v) => { rendered.delete(v); destroyView(v); }); if (loaded && !rendered.has(current)) { rendered.add(current); VIEWS[current](); } }
function initRange() {
  const opts = [["30 ימים", 30], ["90 ימים", 90], ["180 ימים", 180], ["הכל", Infinity]];
  document.querySelectorAll("[data-range]").forEach((seg) => {
    seg.innerHTML = opts.map((o) => `<button type="button" data-r="${o[1]}" aria-pressed="${o[1] === state.range}">${o[0]}</button>`).join("");
    seg.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => { state.range = Number(b.dataset.r); document.querySelectorAll("[data-range] button").forEach((x) => x.setAttribute("aria-pressed", String(Number(x.dataset.r) === state.range))); invalidate(RANGE_VIEWS); }));
  });
}

/* ─── theme ──────────────────────────────────── */
const SUN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>';
const MOON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>';
function isDark() { const t = document.documentElement.dataset.theme; return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches; }
function paintTheme() { $("theme").innerHTML = isDark() ? SUN : MOON; }
function rerenderAll() { if (typeof Chart !== "undefined") Chart.defaults.color = cssv("--ink-3"); const cur = current; Object.keys(VIEWS).forEach((v) => { destroyView(v); rendered.delete(v); }); if (loaded) { rendered.add(cur); VIEWS[cur](); } }
function initTheme() {
  try { const s = localStorage.getItem("health-theme"); if (s) document.documentElement.dataset.theme = s; } catch (e) {}
  paintTheme();
  $("theme").addEventListener("click", () => { const next = isDark() ? "light" : "dark"; document.documentElement.dataset.theme = next; try { localStorage.setItem("health-theme", next); } catch (e) {} paintTheme(); rerenderAll(); });
  try { matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (!document.documentElement.dataset.theme) { paintTheme(); rerenderAll(); } }); } catch (e) {}
}

/* The page stays open for days on the phone and the watch syncs every hour: when it comes back into view, the
   read-only pages (training, performance, trends) load fresh numbers. Pages with forms are left as they are. */
const STALE_MS = 10 * 60000; let loadedAt = 0;
async function refreshStale() {
  if (document.hidden || !loaded || !state.apiOk || Date.now() - loadedAt < STALE_MS) return;
  loadedAt = Date.now();
  const [histR, workR] = await Promise.allSettled([getJson("/api/v1/metrics/history?days=3650"), getJson("/api/v1/workouts/progress?days=3650&sport=all")]);
  if (histR.status === "fulfilled") state.history = normalizeHistory(histR.value);
  if (workR.status === "fulfilled") { state.workouts = normalizeWorkouts(workR.value); state.wsummary = workR.value.summary || null; }
  strengthStale(); invalidate(["training", "performance", "trends"]);
  if (current === "home") renderRecent();
}

/* ─── boot ───────────────────────────────────── */
function setApi(kind, text) { const el = $("apiStat"); el.className = "api " + kind; el.querySelector("span").textContent = text; el.title = "API: " + (API_BASE || location.origin); }
async function boot() {
  $("apiBaseLabel").textContent = API_BASE || location.origin; setApi("", "בודק");
  let status = null; try { status = await getJson("/health-check", 12000); } catch (e) {}
  const stxt = status ? String(status.status || status.message || "") : "";
  const reachable = !!status;
  const [snapR, histR, workR] = await Promise.allSettled(reachable ? [getJson("/api/v1/snapshot/latest"), getJson("/api/v1/metrics/history?days=3650"), getJson("/api/v1/workouts/progress?days=3650&sport=all")] : [Promise.reject(), Promise.reject(), Promise.reject()]);
  state.snap = snapR.status === "fulfilled" ? (snapR.value.snapshot || snapR.value.data || snapR.value) : null;
  state.history = histR.status === "fulfilled" ? normalizeHistory(histR.value) : [];
  if (workR.status === "fulfilled") { state.workouts = normalizeWorkouts(workR.value); state.wsummary = workR.value.summary || null; }
  const dataOk = histR.status === "fulfilled" || workR.status === "fulfilled";
  state.apiOk = reachable && dataOk;
  if (!reachable) setApi("off", "לא מחובר"); else if (/wak|boot|start/i.test(stxt) && !dataOk) setApi("wait", "מתעורר"); else if (!dataOk) setApi("off", "שגיאת נתונים"); else setApi("on", "מחובר");
  const ban = $("offlineBanner");
  if (!state.apiOk) { ban.hidden = false; $("offlineMsg").innerHTML = `ניסיתי להתחבר אל <code dir="ltr">${esc(API_BASE || location.origin)}</code>. ${isLocalHost ? "הפעילו את השרת (uvicorn על פורט 8000), או כוונו את הדף לשרת אחר עם <code dir=\"ltr\">?api=https://…</code>." : "ייתכן שהשרת ישן או למטה. נסו שוב בעוד רגע, או השתמשו ב-<code dir=\"ltr\">?api=</code> כדי להצביע על שרת אחר."}`; }
  else ban.hidden = true;
  strengthStale(); st.err = false; loadedAt = Date.now();
  loaded = true; rendered.clear(); rendered.add(current); VIEWS[current]();
  if (current !== "start") loadOnb();
}

document.addEventListener("DOMContentLoaded", () => {
  initTheme(); initRange(); initStart(); initHome(); initCalendar(); wkFillDatalist();
  if (typeof Chart !== "undefined") { Chart.defaults.font.family = '"Inter","Segoe UI",system-ui,sans-serif'; Chart.defaults.color = cssv("--ink-3"); }
  $("brand").addEventListener("click", () => { location.hash = "#home"; });
  $("retryBtn").addEventListener("click", () => { $("retryBtn").disabled = true; boot().finally(() => { $("retryBtn").disabled = false; }); });
  const top = $("top"); const onScroll = () => top.classList.toggle("scrolled", window.scrollY > 6); window.addEventListener("scroll", onScroll, { passive: true }); onScroll();
  window.addEventListener("hashchange", route); document.addEventListener("visibilitychange", refreshStale);
  route(); boot();
});
