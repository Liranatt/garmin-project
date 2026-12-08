"use strict";

/* ─── FOOD LIST: log a usual food with fixed values, no photo and no model ─── */
const FOOD_CATS = ["לחם ומאפים", "חלב, גבינות וביצים", "בשר, עוף ודגים", "ירקות ופירות", "דגנים ותוספות", "שתייה", "מסעדות"];
const COMBO_CAT = "ארוחות קבועות", OTHER_CAT = "עוד";
const FOOD_NUMS = [["grams", "גרם"], ["kcal", 'קק"ל'], ["protein_g", "חלבון"], ["carbs_g", "פחמימות"], ["fat_g", "שומן"]];
const fl = { foods: [], err: null, q: "", basket: [], time: "", type: "", comboName: "", editing: false, busy: false, inited: false };
const foodById = (id) => fl.foods.find((f) => f.id === id);
const qtyTxt = (q) => String(Math.round(q * 100) / 100);
const guessType = () => { const h = new Date().getHours(); return h < 11 ? "breakfast" : h < 17 ? "lunch" : "dinner"; };
const partsTxt = (f) => (f.parts || []).map((p) => p.name + (p.qty !== 1 ? " ×" + qtyTxt(p.qty) : "")).join(" · ");

async function loadFoods() {
  try { fl.foods = (await getJson("/api/v1/foods")).foods || []; fl.err = null; } catch (e) { fl.err = e; }
  fl.basket = fl.basket.filter((b) => foodById(b.id));
  renderFoods(); renderBasket(); if (fl.editing) renderFoodEdit();
  $("nFoodNames").innerHTML = fl.foods.filter((f) => !f.parts).map((f) => `<option value="${esc(f.name)}"></option>`).join("");
}

/* picker */
function foodChip(f) {
  const b = fl.basket.find((x) => x.id === f.id);
  return `<button type="button" class="fchip" data-food="${f.id}" aria-pressed="${!!b}"${f.parts ? ` title="${esc(partsTxt(f))}"` : ""}><b>${esc(f.name)}</b><small>${esc(f.parts ? f.parts.length + " פריטים" : f.portion || "מנה")} · ${esc(fmt(Number(f.kcal) || 0, 0))} קק"ל</small>${b ? `<i>×${esc(qtyTxt(b.qty))}</i>` : ""}</button>`;
}
function renderFoods() {
  const box = $("nFoodList");
  if (fl.err) { box.innerHTML = retryBlock("לא ניתן לטעון את הרשימה", errTxt(fl.err), "reloadfoods"); return; }
  if (!fl.foods.length) { box.innerHTML = emptyBlock("הרשימה עוד ריקה", "הוסיפו מזון ב\"עריכת הרשימה\", או שמרו פריט מארוחה שנותחה בכפתור הכוכב שלו.", "utensils"); return; }
  const q = fl.q.trim().toLowerCase();
  const hits = fl.foods.filter((f) => !q || f.name.toLowerCase().includes(q) || (f.parts || []).some((p) => p.name.toLowerCase().includes(q)));
  if (!hits.length) { box.innerHTML = `<p class="muted" style="margin:8px 0 0">אין ברשימה מזון שמתאים ל"${esc(fl.q)}".</p>`; return; }
  const groups = new Map();
  hits.forEach((f) => { const c = f.parts ? COMBO_CAT : FOOD_CATS.includes(f.category) ? f.category : OTHER_CAT; if (!groups.has(c)) groups.set(c, []); groups.get(c).push(f); });
  const order = [COMBO_CAT, ...FOOD_CATS, OTHER_CAT];
  box.innerHTML = order.filter((c) => groups.has(c)).map((c) => `<div class="fgroup"><div class="fgh">${esc(c)}</div><div class="fchips">${groups.get(c).map(foodChip).join("")}</div></div>`).join("");
}
function pickFood(id) {
  const b = fl.basket.find((x) => x.id === id);
  if (b) b.qty = Math.min(20, b.qty + 1); else fl.basket.push({ id, qty: 1 });
  renderFoods(); renderBasket();
}

/* basket */
function basketTotals() {
  const t = { kcal: 0, protein_g: 0, carbs_g: 0, fat_g: 0 };
  fl.basket.forEach((b) => { const f = foodById(b.id); if (f) Object.keys(t).forEach((k) => { t[k] += (Number(f[k]) || 0) * b.qty; }); });
  return t;
}
function paintLogBtn() {
  const b = $("nQLog"); if (!b) return;
  const today = localISO(new Date());
  b.textContent = nut.date === today ? "רישום להיום" : "רישום ל-" + longDate(nut.date);
  b.disabled = fl.busy;
}
function renderBasket() {
  const box = $("nBasket");
  if (!fl.basket.length) { box.hidden = true; box.innerHTML = ""; return; }
  box.hidden = false;
  const rows = fl.basket.map((b) => {
    const f = foodById(b.id);
    return `<div class="brow" data-b="${b.id}"><div class="bn"><b>${esc(f.name)}</b><small class="muted">${esc(f.parts ? partsTxt(f) : f.portion || "מנה")}</small></div>
      <div class="qty" role="group" aria-label="כמות ${esc(f.name)}"><button class="iconbtn" type="button" data-bq="-0.5" aria-label="חצי מנה פחות">−</button><input class="inp num-in" type="number" step="0.5" min="0.5" max="20" inputmode="decimal" value="${esc(qtyTxt(b.qty))}" data-bqi aria-label="מספר מנות" /><button class="iconbtn" type="button" data-bq="0.5" aria-label="חצי מנה יותר">+</button></div>
      <span class="bk num">${esc(fmt(Math.round((Number(f.kcal) || 0) * b.qty), 0))} קק"ל</span><button class="iconbtn" type="button" data-brm aria-label="הסרת ${esc(f.name)}">${NI.x}</button></div>`;
  }).join("");
  const t = basketTotals();
  const types = MEAL_TYPES.map((x) => `<option value="${x}"${(fl.type || guessType()) === x ? " selected" : ""}>${MEAL_HE[x]}</option>`).join("");
  box.innerHTML = `${rows}
    <div class="btot">סה"כ <b class="num">${esc(fmt(Math.round(t.kcal), 0))} קק"ל</b> · חלבון ${esc(fmt(Math.round(t.protein_g), 0))} · פחמימות ${esc(fmt(Math.round(t.carbs_g), 0))} · שומן ${esc(fmt(Math.round(t.fat_g), 0))}</div>
    <div class="bctl"><input class="inp" type="time" id="nQTime" value="${esc(fl.time || nowHM())}" aria-label="שעת אכילה" /><select class="inp" id="nQType" aria-label="סוג ארוחה">${types}</select><button class="btn acc" type="button" id="nQLog"></button><button class="btn ghost" type="button" id="nQClear">ניקוי</button></div>
    ${fl.basket.length > 1 || (fl.basket.length === 1 && fl.basket[0].qty !== 1) ? `<div class="bsave"><input class="inp" type="text" id="nQName" maxlength="120" value="${esc(fl.comboName)}" placeholder="שם, למשל בוקר קבוע" aria-label="שם לארוחה הקבועה" /><button class="btn ghost" type="button" id="nQSave">שמירה כארוחה קבועה</button></div>` : ""}`;
  paintLogBtn();
}
function setQty(id, q) {
  const b = fl.basket.find((x) => x.id === id); if (!b) return;
  if (!Number.isFinite(q) || q <= 0) { fl.basket = fl.basket.filter((x) => x !== b); } else b.qty = Math.min(20, Math.round(q * 100) / 100);
  renderFoods(); renderBasket();
}
async function logBasket() {
  if (fl.busy || !fl.basket.length) return;
  const time = /^\d{2}:\d{2}$/.test($("nQTime").value) ? $("nQTime").value : nowHM();
  const body = { items: fl.basket.map((b) => ({ food_id: b.id, qty: b.qty })), eaten_at: `${nut.date}T${time}:00`, meal_type: $("nQType").value || null };
  const kcal = Math.round(basketTotals().kcal);
  fl.busy = true; paintLogBtn();
  try {
    await send("POST", "/api/v1/meals/quick", body);
    toast(`נרשם: ${kcal} קק"ל`);
    fl.basket = []; fl.time = ""; fl.type = ""; fl.comboName = "";
    loadDay(); loadSummary(); await loadFoods();
  } catch (e) { toastErr("לא ניתן לרשום", e); } finally { fl.busy = false; paintLogBtn(); }
}
async function saveCombo() {
  const name = ($("nQName").value || "").trim();
  if (!name) { toast("תנו שם לארוחה הקבועה.", true); $("nQName").focus(); return; }
  const parts = [];
  fl.basket.forEach((b) => {
    const f = foodById(b.id);
    (f.parts ? f.parts.map((p) => ({ food_id: p.food_id, qty: p.qty * b.qty })) : [{ food_id: f.id, qty: b.qty }])
      .forEach((p) => { const ex = parts.find((x) => x.food_id === p.food_id); if (ex) ex.qty += p.qty; else parts.push(p); });
  });
  try { await send("POST", "/api/v1/foods", { name, parts }); fl.comboName = ""; toast("נשמר כארוחה קבועה: " + name); await loadFoods(); } catch (e) { toastErr("לא ניתן לשמור", e); }
}

/* editing the list */
function catSelect(f) {
  const cur = FOOD_CATS.includes(f.category) ? f.category : "";
  return `<select class="inp ct" data-ff="category" aria-label="קטגוריה">${FOOD_CATS.map((c) => `<option value="${esc(c)}"${cur === c ? " selected" : ""}>${esc(c)}</option>`).join("")}<option value=""${cur ? "" : " selected"}>${OTHER_CAT}</option></select>`;
}
function foodRow(f) {
  const del = `<div class="act"><button class="iconbtn del" type="button" data-fdel="${f.id}" aria-label="מחיקת ${esc(f.name)}">${NI.trash}</button></div>`;
  const name = `<input class="inp nm" type="text" data-ff="name" maxlength="120" value="${esc(f.name)}" aria-label="שם" />`;
  if (f.parts) return `<div class="it fe combo" data-fid="${f.id}">${name}<span class="cparts muted">${esc(partsTxt(f))} · <b>${esc(fmt(Math.round(Number(f.kcal) || 0), 0))} קק"ל</b></span>${del}</div>`;
  const n = ([k, l]) => `<label><span>${l}</span><input class="inp num-in" type="number" step="any" min="0" inputmode="decimal" data-ff="${k}" value="${esc(inVal(f[k]))}" aria-label="${esc(f.name)} ${l}" /></label>`;
  return `<div class="it fe" data-fid="${f.id}">${name}${catSelect(f)}<input class="inp pt" type="text" data-ff="portion" maxlength="80" value="${esc(f.portion || "")}" placeholder="מנה" aria-label="גודל מנה" />${FOOD_NUMS.map(n).join("")}${del}</div>`;
}
function renderFoodEdit() {
  const box = $("nFoodsEdit"); box.hidden = !fl.editing; $("nFoodsManage").textContent = fl.editing ? "סיום עריכה" : "עריכת הרשימה";
  $("nFoodsManage").setAttribute("aria-expanded", String(fl.editing));
  if (!fl.editing) { box.innerHTML = ""; return; }
  const n = ([k, l]) => `<label><span>${l}</span><input class="inp num-in" type="number" step="any" min="0" inputmode="decimal" data-fn="${k}" placeholder="${l}" aria-label="מזון חדש ${l}" /></label>`;
  const add = `<div class="it fe new"><input class="inp nm" type="text" data-fn="name" maxlength="120" placeholder="מזון חדש…" aria-label="שם מזון חדש" />${catSelect({}).replace('data-ff="category"', 'data-fn="category"')}<input class="inp pt" type="text" data-fn="portion" maxlength="80" placeholder="מנה, למשל פרוסה" aria-label="גודל מנה" />${FOOD_NUMS.map(n).join("")}<div class="act"><button class="iconbtn" type="button" data-fadd aria-label="הוספה לרשימה">${NI.plus}</button></div></div>`;
  box.innerHTML = `<p class="muted" style="margin:0 0 10px">כל הערכים הם למנה אחת. שינוי כאן חל על רישומים מעכשיו, ולא משנה ארוחות שכבר נרשמו.</p>
    <div class="items"><div class="ith fe"><span style="text-align:start">שם</span><span>קטגוריה</span><span>מנה</span>${FOOD_NUMS.map(([, l]) => `<span>${l}</span>`).join("")}<span></span></div>${fl.foods.map(foodRow).join("")}${add}</div>`;
}
async function patchFood(input) {
  const row = input.closest("[data-fid]"), id = Number(row.dataset.fid), f = foodById(id), k = input.dataset.ff, raw = input.value.trim();
  const revert = () => { input.value = k === "name" || k === "portion" ? f[k] || "" : k === "category" ? (FOOD_CATS.includes(f.category) ? f.category : "") : inVal(f[k]); };
  let v = raw;
  if (k === "name" && !raw) { toast("לפריט חייב להיות שם.", true); revert(); return; }
  if (k === "category" || k === "portion") v = raw || null;
  else if (k !== "name") { if (raw === "") v = null; else { v = Number(raw); if (!Number.isFinite(v) || v < 0) { toast("יש להזין מספר 0 או יותר.", true); revert(); return; } } }
  try { const r = await send("PATCH", "/api/v1/foods/" + id, { [k]: v }); Object.assign(f, r); renderFoods(); renderBasket(); } catch (e) { toastErr("לא ניתן לשמור", e); revert(); }
}
async function addFood(row) {
  const val = (k) => (row.querySelector(`[data-fn="${k}"]`).value || "").trim();
  const name = val("name"); if (!name) { toast("תנו למזון שם קודם.", true); row.querySelector('[data-fn="name"]').focus(); return; }
  const body = { name, category: val("category") || null, portion: val("portion") || null };
  FOOD_NUMS.forEach(([k]) => { const s = val(k); if (s !== "") body[k] = Number(s); });
  try { await send("POST", "/api/v1/foods", body); toast("נוסף לרשימה: " + name); await loadFoods(); } catch (e) { toastErr("לא ניתן להוסיף", e); }
}
async function delFood(btn) {
  if (!btn.classList.contains("sure")) { btn.classList.add("sure"); btn.textContent = "בטוח?"; setTimeout(() => { if (btn.isConnected) { btn.classList.remove("sure"); btn.innerHTML = NI.trash; } }, 3000); return; }
  try { await send("DELETE", "/api/v1/foods/" + btn.dataset.fdel); await loadFoods(); } catch (e) { toastErr("לא ניתן למחוק", e); }
}

/* a meal item -> the list (the star on an item row) */
async function saveItemAsFood(mid, iid) {
  const m = mealOf(mid), it = m && m.items.find((x) => x.id === iid); if (!it) return;
  const body = { name: it.name.replace(/\s*×\s*[\d.]+$/, ""), portion: it.grams ? Math.round(it.grams) + " גרם" : "מנה" };
  ["grams", "kcal", "protein_g", "carbs_g", "fat_g", "fiber_g", "water_ml"].forEach((k) => { if (it[k] != null) body[k] = Number(it[k]); });
  try { await send("POST", "/api/v1/foods", body); toast("נשמר לרשימה: " + body.name); await loadFoods(); }
  catch (e) { if (e.status === 409) toast("כבר יש ברשימה מזון בשם הזה."); else toastErr("לא ניתן לשמור", e); }
}

function initFoods() {
  if (fl.inited) return; fl.inited = true;
  $("nFoodQ").addEventListener("input", (e) => { fl.q = e.target.value; renderFoods(); });
  $("nFoodList").addEventListener("click", (e) => { const c = e.target.closest("[data-food]"); if (c) pickFood(Number(c.dataset.food)); const r = e.target.closest('[data-act="reloadfoods"]'); if (r) loadFoods(); });
  const bk = $("nBasket");
  bk.addEventListener("click", (e) => {
    const row = e.target.closest("[data-b]"), id = row && Number(row.dataset.b);
    const q = e.target.closest("[data-bq]"); if (q) { const b = fl.basket.find((x) => x.id === id); setQty(id, Math.max(0.5, b.qty + Number(q.dataset.bq))); return; }
    if (e.target.closest("[data-brm]")) { setQty(id, 0); return; }
    if (e.target.closest("#nQLog")) logBasket(); else if (e.target.closest("#nQSave")) saveCombo();
    else if (e.target.closest("#nQClear")) { fl.basket = []; fl.comboName = ""; renderFoods(); renderBasket(); }
  });
  bk.addEventListener("change", (e) => {
    if (e.target.matches("[data-bqi]")) setQty(Number(e.target.closest("[data-b]").dataset.b), Number(e.target.value));
    else if (e.target.id === "nQTime") fl.time = e.target.value; else if (e.target.id === "nQType") fl.type = e.target.value;
  });
  bk.addEventListener("input", (e) => { if (e.target.id === "nQName") fl.comboName = e.target.value; });
  bk.addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.id === "nQName") { e.preventDefault(); saveCombo(); } });
  $("nFoodsManage").addEventListener("click", () => { fl.editing = !fl.editing; renderFoodEdit(); });
  const ed = $("nFoodsEdit");
  ed.addEventListener("change", (e) => { if (e.target.dataset.ff) patchFood(e.target); });
  ed.addEventListener("click", (e) => { const d = e.target.closest("[data-fdel]"); if (d) delFood(d); else if (e.target.closest("[data-fadd]")) addFood(e.target.closest(".it")); });
  ed.addEventListener("keydown", (e) => { if (e.key !== "Enter" || !e.target.matches("input.inp")) return; e.preventDefault(); const row = e.target.closest(".it.new"); if (row) addFood(row); else e.target.blur(); });
  // a meal's "add item" row: picking a name from the list fills one portion of it
  $("nMeals").addEventListener("input", (e) => {
    if (!e.target.matches('[data-n="name"]')) return;
    const f = fl.foods.find((x) => !x.parts && x.name === e.target.value.trim()); if (!f) return;
    const row = e.target.closest(".it");
    FOOD_NUMS.forEach(([k]) => { const i = row.querySelector(`[data-n="${k}"]`); if (i && f[k] != null) i.value = inVal(f[k]); });
  });
}
