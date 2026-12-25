"use strict";
const $ = (s, r = document) => r.querySelector(s);
const el = (tag, props = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids.filter(k => k !== null && k !== undefined && k !== false));
  return n;
};
const mmss = s => {
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60, x = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${x}` : `${m}:${x}`;
};
const toSec = t => {
  const p = String(t).trim().replace(",", ".").split(":").map(Number);
  return p.some(Number.isNaN) ? NaN : p.reduce((a, b) => a * 60 + b, 0);
};
async function api(path, method = "GET", data) {
  const o = { method, headers: { "X-Clipper": "1" } };
  if (data instanceof FormData) o.body = data;
  else if (data !== undefined) { o.headers["Content-Type"] = "application/json"; o.body = JSON.stringify(data); }
  let r;
  try { r = await (await fetch(path, o)).json(); }
  catch { throw new Error("Server tidak menjawab. Cek jendela app.py masih jalan."); }
  if (!r.ok) throw Object.assign(new Error(r.error || "Gagal."), { code: r.code });
  return r.data;
}
let toastTimer;
function toast(t) { const n = $("#toast"); n.textContent = t; n.hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => n.hidden = true, 4000); }

/* ---- pages ---- */
let S = {}, plan = null, now = null, planId = null, order = [], pollTimer;
function route() {
  const [page, id] = (location.hash.slice(1) || "baru").split("/");
  const v = ["baru", "momen", "hasil"].includes(page) ? page : "baru";
  document.querySelectorAll(".view").forEach(s => s.hidden = s.id !== v);
  document.querySelectorAll("nav a").forEach(a => a.getAttribute("href") === "#" + v ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  if (v === "momen") openPlan(id ? +id : planId);
  if (v === "hasil") loadClips();
  poll();
}
addEventListener("hashchange", route);

/* ---- jobs ---- */
const seen = new Set();
async function poll() {
  clearTimeout(pollTimer);
  try {
    const { jobs } = await api("/api/jobs");
    const active = jobs.filter(j => ["running", "queued"].includes(j.status));
    active.forEach(j => seen.add(j.id));
    drawJobs(jobs.filter(j => j.kind === "plan" && (active.includes(j) || (seen.has(j.id) && j.status === "error"))));
    for (const j of jobs) if (seen.has(j.id) && !active.includes(j)) {
      if (j.status !== "error" || j.kind !== "plan") seen.delete(j.id);
      if (j.kind === "plan" && j.status === "done" && j.result?.plan_id) location.hash = "momen/" + j.result.plan_id;
      if (j.kind === "plan_render" && plan && !document.querySelector("#momen").hidden) openPlan(plan.id, true);
    }
    if (plan && !$("#momen").hidden) drawRender(active.filter(j => j.kind === "plan_render" && j.args.plan_id === plan.id));
    pollTimer = setTimeout(poll, active.length ? 1500 : 6000);
  } catch { pollTimer = setTimeout(poll, 6000); }
}
function jobBox(j, title) {
  const bad = j.status === "error";
  return el("div", { className: "job" },
    el("div", { className: "jobhead" }, el("b", { textContent: bad ? "Berhenti" : title }),
      bad ? null : el("button", { type: "button", textContent: "Batalkan", onclick: () => api(`/api/jobs/${j.id}/cancel`, "POST", {}).then(poll, e => toast(e.message)) })),
    el("div", { className: "tape" }, Object.assign(el("i"), { style: `width:${Math.max(1, j.progress)}%` })),
    el("p", { textContent: bad ? j.error : j.queue_pos ? `Menunggu giliran ke-${j.queue_pos}` : j.message || "Menyiapkan…" }));
}
function drawJobs(list) {
  $("#running").replaceChildren(...list.map(j => jobBox(j, `Mencari momen, ${j.progress}%`)));
  if (!$("#baru").hidden && !list.length) loadPlans();
}
async function loadPlans() {
  const { plans } = await api("/api/plans?limit=8");
  $("#plans").replaceChildren(plans.length ? el("div", { className: "planlist" }, el("h2", { textContent: "Video sebelumnya" }),
    ...plans.map(p => el("a", { href: "#momen/" + p.id }, el("b", { textContent: p.source_title || p.source_id }),
      el("span", { textContent: { awaiting_choice: "Pilih momen", rendering: "Sedang dirender", done: "Selesai", expired: "Pilih momen", cancelled: "Dibatalkan" }[p.status] || p.status })))) : "");
}

/* ---- new video ---- */
$("#file").onchange = e => { const f = e.target.files[0]; if (f) $("#source").value = f.name; };
$("#source").oninput = () => { $("#file").value = ""; };
$("#newForm").onsubmit = async e => {
  e.preventDefault();
  const b = $("#newForm .primary"), er = $("#newError"), f = $("#file").files[0];
  er.hidden = true; b.disabled = true;
  try {
    if (!S.ready) { openSettings(); throw new Error("Isi pengaturan AI dulu, lalu klik Cari momen lagi."); }
    let source = $("#source").value.trim();
    if (f) { b.textContent = "Menyalin file…"; const d = new FormData(); d.append("file", f); source = (await api("/api/upload", "POST", d)).source; }
    const r = await api("/api/generate", "POST", { source, n: +$("#n").value, template: $("#template").value, hint: $("#hint").value });
    seen.add(r.job_id);
    poll();
  } catch (x) { er.textContent = x.message; er.hidden = false; }
  b.disabled = false; b.textContent = "Cari momen";
};

/* ---- moments ---- */
async function openPlan(id, keep) {
  const box = $("#plan");
  if (!id) {
    const { plans } = await api("/api/plans?limit=1");
    if (!plans.length) return box.replaceChildren(el("h1", { textContent: "Belum ada momen" }), el("p", { className: "empty", textContent: "Tempel link video di halaman Video baru. Momen pilihan AI akan muncul di sini." }));
    id = plans[0].id;
  }
  try { plan = await api("/api/plans/" + id); } catch (x) { return box.replaceChildren(el("p", { className: "empty", textContent: x.message })); }
  if (planId !== id || !keep) order = plan.candidates.sort((a, b) => b.selected - a.selected || (b.score || 0) - (a.score || 0)).map(c => c.id);
  plan.candidates.sort((a, b) => order.indexOf(a.id) - order.indexOf(b.id));      // ticking a box does not move the row
  if (planId !== id || !keep) now = (plan.candidates.find(c => c.selected) || plan.candidates[0])?.id;
  planId = id;
  drawPlan();
  if (!keep) poll();
}
const editable = () => ["awaiting_choice", "expired"].includes(plan.status);
function drawPlan() {
  const dur = plan.source_duration_s || Math.max(...plan.candidates.map(c => c.eff_end)), top = Math.max(1, ...plan.candidates.map(c => c.score || 0));
  const picked = plan.candidates.filter(c => c.selected).length;
  const go = el("button", { className: "primary", type: "button", textContent: `Render ${picked} clip`, disabled: !picked || !editable(), onclick: render });
  const reel = el("div", { className: "tape reel" },
    ...plan.candidates.map(c => Object.assign(el("button", { type: "button", className: (c.selected ? "on " : "") + (c.id === now ? "now" : ""), title: `${mmss(c.eff_start)} sampai ${mmss(c.eff_end)}`, ariaLabel: `Momen ${mmss(c.eff_start)}`, onclick: () => pick(c.id) }),
      { style: `left:${c.eff_start / dur * 100}%;width:${(c.eff_end - c.eff_start) / dur * 100}%;height:${20 + 75 * (c.score || 0) / top}%` })),
    el("time", { textContent: "0:00" }), el("time", { textContent: mmss(dur) }));
  $("#plan").replaceChildren(
    el("div", { className: "phead" }, el("div", {}, el("h1", { textContent: plan.source_title || plan.source_id }),
      el("p", { textContent: `AI menilai ${plan.candidates.length} momen dari video ${mmss(dur)}. Balok lebih tinggi berarti nilainya lebih tinggi.` })), go),
    reel, el("div", { id: "renders" }),
    el("div", { className: "desk" }, el("ul", { className: "cands" }, ...plan.candidates.map(row)), el("aside", { className: "insp", id: "insp" })));
  drawInspector();
}
function row(c) {
  const st = { done: "Clip sudah jadi", rendering: "Sedang dirender", queued: "Menunggu giliran", error: "Gagal: " + (c.render_error || "") }[c.render_status] || (c.render_status ? "Belum selesai" : "");
  const box = el("input", { type: "checkbox", checked: c.selected, disabled: !editable(), ariaLabel: "Render momen ini", onclick: e => { e.stopPropagation(); save(c.id, { selected: e.target.checked }); } });
  return el("li", { className: c.id === now ? "now" : "", onclick: () => pick(c.id) }, box, el("span", { className: "score", textContent: Math.round(c.score || 0) }),
    el("div", {}, el("h3", { textContent: c.title_text || c.title_hint }), el("p", { textContent: `${mmss(c.eff_start)} sampai ${mmss(c.eff_end)}, ${c.eff_end - c.eff_start - c.duration > 2 ? "dipadatkan jadi " : ""}${Math.round(c.duration)} detik` }),
      st && el("p", { className: "state" + (c.render_status === "error" ? " bad" : ""), textContent: st })));
}
function pick(id) { now = id; drawPlan(); }
function drawInspector() {
  const c = plan.candidates.find(x => x.id === now), box = $("#insp");
  if (!c) return box.replaceChildren("AI tidak menemukan momen.");
  const lock = !editable(), v = el("video", { controls: true, preload: "metadata", src: c.proxy.url });
  const a = c.eff_start - c.proxy.start, b = c.eff_end - c.proxy.start;
  v.onloadedmetadata = () => { v.currentTime = a; };
  v.ontimeupdate = () => { if (v.currentTime >= b && v.currentTime < b + .6) v.pause(); };
  const own = el("input", { type: "text", maxLength: 90, placeholder: "tulis judul sendiri", disabled: lock });
  own.onchange = () => own.value.trim() && save(c.id, { hook_text: own.value });
  const s = el("input", { type: "text", value: mmss(c.eff_start), disabled: lock }), e = el("input", { type: "text", value: mmss(c.eff_end), disabled: lock });
  const range = () => { const x = toSec(s.value), y = toSec(e.value); if (Number.isNaN(x) || Number.isNaN(y)) return toast("Tulis waktu seperti 5:50"); save(c.id, { user_start_s: x, user_end_s: y }); };
  s.onchange = e.onchange = range;
  box.replaceChildren(v,
    el("div", { className: "why" }, el("b", { textContent: "Alasan AI" }), el("p", { textContent: (c.reason || c.excerpt || "").split(" | ")[0] })),
    el("fieldset", { className: "hooks", disabled: lock }, el("legend", { textContent: "Judul di awal clip" }),
      ...c.hooks.map(h => el("label", {}, el("input", { type: "radio", name: "hook", checked: h.id === c.hook_choice_id, onchange: () => save(c.id, { hook_choice_id: h.id }) }), h.text)), own),
    el("div", { className: "range" }, el("label", {}, "Mulai", s), el("label", {}, "Selesai", e)),
    ...c.warnings.slice(0, 2).map(w => el("p", { className: "warn", textContent: w.text })));
}
async function save(id, patch) {
  try { await api(`/api/plans/${plan.id}/candidates/${id}`, "PATCH", patch); now = id; await openPlan(plan.id, true); }
  catch (x) { toast(x.message); openPlan(plan.id, true); }
}
async function render() {
  try { const r = await api(`/api/plans/${plan.id}/render`, "POST", {}); r.job_ids.forEach(i => seen.add(i)); await openPlan(plan.id, true); poll(); }
  catch (x) { toast(x.message); }
}
async function reopen() {
  try { await api(`/api/plans/${plan.id}/resume`, "POST", {}); await openPlan(plan.id); drawRender([]); }
  catch (x) { toast(x.message); }
}
function drawRender(list) {
  const box = $("#renders"); if (!box) return;
  const done = plan.candidates.some(c => c.render_status === "done");
  box.replaceChildren(...list.map(j => jobBox(j, j.status === "queued" ? "Menunggu giliran" : `Merender "${j.args.title}", ${j.progress}%`)),
    ...(!list.length && !editable() ? [el("p", {}, el("button", { type: "button", textContent: "Pilih momen lagi", onclick: reopen }))] : []),
    ...(!list.length && done ? [el("p", {}, el("a", { href: "#hasil", textContent: "Lihat clip yang sudah jadi" }))] : []));
}

/* ---- results ---- */
async function loadClips() {
  const { clips } = await api("/api/clips");
  $("#clips").replaceChildren(...(clips.length ? clips.map(c => el("article", {}, el("video", { controls: true, preload: "metadata", src: c.video + "#t=1" }), el("h3", { textContent: c.title }),
    el("p", { textContent: c.source ? "Dari " + c.source : "" }), c.check && el("p", { className: "note", textContent: "Pemeriksaan otomatis menemukan sesuatu, misalnya kata caption yang meragukan. Tonton sekali lagi sebelum diupload." }), el("a", { href: c.video + "?download=1", textContent: "Unduh MP4" })))
    : [el("p", { className: "empty", textContent: "Belum ada clip. Pilih momen lalu klik Render, hasilnya muncul di sini." })]));
}

/* ---- AI settings ---- */
function showAI() { $("#aiButton").classList.toggle("ready", S.ready); $("#aiName").textContent = S.ready ? S.model : "AI belum diatur"; }
function marks() { document.querySelectorAll("#presets button").forEach(b => b.setAttribute("aria-pressed", String(!!b.dataset.url && b.dataset.url === $("#baseUrl").value.trim()))); }
function openSettings() {
  $("#baseUrl").value = S.base_url || ""; $("#apiKey").value = ""; $("#apiKey").placeholder = S.has_key ? "sudah tersimpan, isi untuk mengganti" : "kosongkan untuk server lokal";
  $("#model").value = S.model || ""; $("#videoModel").value = S.video_model || ""; $("#backupModel").value = S.backup_model || ""; $("#language").value = S.language || "id";
  $("#setResult").hidden = true;
  $("#presets").replaceChildren(...S.presets.map(p => { const b = el("button", { type: "button", textContent: p.name, onclick: () => { $("#baseUrl").value = p.base_url; $("#model").value = ""; marks(); $(p.base_url ? "#apiKey" : "#baseUrl").focus(); } }); b.dataset.url = p.base_url; return b; }));
  marks();
  $("#settings").showModal();
}
const say = (t, bad) => { const r = $("#setResult"); r.textContent = t; r.className = "result" + (bad ? " bad" : ""); r.hidden = false; };
async function saveSettings() {
  S = await api("/api/settings", "POST", { base_url: $("#baseUrl").value, api_key: $("#apiKey").value, model: $("#model").value, video_model: $("#videoModel").value, backup_model: $("#backupModel").value, language: $("#language").value });
  $("#apiKey").value = ""; $("#apiKey").placeholder = "sudah tersimpan, isi untuk mengganti"; showAI();
}
$("#baseUrl").oninput = marks;
$("#aiButton").onclick = openSettings;
$("#setClose").onclick = () => $("#settings").close();
$("#loadModels").onclick = async e => {
  e.target.disabled = true;
  try { await saveSettings(); const { models } = await api("/api/models"); $("#modelList").replaceChildren(...models.map(m => el("option", { value: m }))); say(`${models.length} model ditemukan. Ketik di kolom Model untuk mencari.`); $("#model").focus(); }
  catch (x) { say(x.message, true); }
  e.target.disabled = false;
};
$("#setForm").onsubmit = async e => {
  e.preventDefault();
  const b = $("#setForm .primary"); b.disabled = true; b.textContent = "Mengetes…";
  try {
    await saveSettings();
    const r = await api("/api/settings/test", "POST", {});
    say(`${r.model} siap. ` + { video: `${r.video_model} bisa menonton video langsung.`, frames: `${r.video_model} menilai lewat potongan gambar dan transkrip.`, none: `${r.video_model} tidak bisa melihat gambar, jadi momen dinilai dari transkrip saja.` }[r.video_mode]);
  } catch (x) { say(x.message, true); }
  b.disabled = false; b.textContent = "Simpan dan tes";
};

api("/api/settings").then(s => { S = s; showAI(); route(); }, e => toast(e.message));
