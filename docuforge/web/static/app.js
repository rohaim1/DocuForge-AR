/* DocuForge-AR dashboard: vanilla JS single page (no build step besides Tailwind). */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (t) => String(t ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtT = (s) => (s == null ? "–" : `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`);
const db = (v) => (v == null ? "–" : `${v > 0 ? "+" : ""}${Number(v).toFixed(1)} dB`);

const state = { status: null, project: null, data: null, step: 1, poll: null, jobId: null };

async function api(path, opts = {}) {
  const init = { ...opts, headers: { ...(opts.headers || {}) } };
  if (opts.json !== undefined) {
    init.method = init.method || "POST";
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(opts.json);
  }
  const res = await fetch(path, init);
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = { detail: text }; }
  if (!res.ok) throw new Error((data && data.detail) || `HTTP ${res.status}`);
  return data;
}

function toast(msg, kind = "ok") {
  const el = $("#toast");
  el.textContent = msg;
  el.className = `pointer-events-none fixed inset-x-4 top-4 z-40 mx-auto max-w-md rounded-xl px-4 py-3 text-sm shadow-xl ${kind === "error" ? "bg-red-600 text-white" : "bg-lime text-ink"}`;
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add("hidden"), kind === "error" ? 6000 : 3000);
}

function busy(btn, on, label) {
  if (!btn) return;
  if (on) { btn._label = btn.textContent; btn.textContent = label || "جارٍ…"; btn.disabled = true; }
  else { btn.textContent = btn._label || btn.textContent; btn.disabled = false; }
}

/* ------------------------------------------------------------------ steps */
function showStep(n) {
  state.step = n;
  for (const i of [1, 2, 3]) $(`#step${i}`).classList.toggle("hidden", i !== n);
  $$("#steps .step").forEach((b) => b.classList.toggle("step-on", Number(b.dataset.step) === n));
  if (n === 3) updateRenderGate();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

/* ------------------------------------------------------------------ status, keys, projects */
async function loadStatus() {
  state.status = await api("/api/status");
  const sel = $("#voiceSelect");
  sel.innerHTML = Object.entries(state.status.voices).map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`).join("");
  const k = state.status.keys;
  const set = ["GEMINI_API_KEY", "PEXELS_API_KEY"].filter((x) => k[x]);
  $("#keysSummary").textContent = set.length ? `محفوظ: ${set.map((x) => x.split("_")[0]).join("، ")}` : "غير محفوظة";
  $("#geminiKey").placeholder = k.GEMINI_API_KEY ? `محفوظ ${k.GEMINI_API_KEY}` : "AIza...";
  $("#pexelsKey").placeholder = k.PEXELS_API_KEY ? `محفوظ ${k.PEXELS_API_KEY}` : "";
  $("#imagesInfo").textContent = `مصدر الصور: ${state.status.images}`;
  if (state.status.busy) watchJob(state.status.busy);
}

async function saveKeys() {
  const body = {};
  if ($("#geminiKey").value.trim()) body.GEMINI_API_KEY = $("#geminiKey").value.trim();
  if ($("#pexelsKey").value.trim()) body.PEXELS_API_KEY = $("#pexelsKey").value.trim();
  if (!Object.keys(body).length) return toast("أدخل مفتاحًا واحدًا على الأقل", "error");
  const btn = $("#saveKeys");
  busy(btn, true, "جارٍ الحفظ…");
  try {
    await api("/api/keys", { json: body });
    $("#geminiKey").value = ""; $("#pexelsKey").value = "";
    await loadStatus();
    toast("حُفظت المفاتيح محليًا");
  } catch (e) { toast(e.message, "error"); } finally { busy(btn, false); }
}

async function loadProjects(select) {
  const { projects } = await api("/api/projects");
  const sel = $("#projectSelect");
  sel.innerHTML = `<option value="">+ مشروع جديد</option>` + projects.map((p) => `<option value="${esc(p.name)}">${esc(p.name)}${p.has_video ? " ✓" : ""}</option>`).join("");
  const want = select ?? localStorage.getItem("docuforge.project") ?? "";
  if (want && projects.some((p) => p.name === want)) { sel.value = want; await openProject(want); }
}

async function openProject(name) {
  if (!name) { state.project = null; state.data = null; localStorage.removeItem("docuforge.project"); $("#projectName").value = ""; $("#scriptInput").value = ""; showStep(1); return; }
  state.project = name;
  localStorage.setItem("docuforge.project", name);
  await refresh();
  $("#projectName").value = name;
  const d = state.data;
  $(`input[name=narration][value=${d.settings.narration}]`).checked = true;
  $("#voiceSelect").value = d.settings.voice;
  $$("input[name=fmt]").forEach((c) => (c.checked = d.settings.formats.includes(c.value)));
  if (d.job && ["running", "queued"].includes(d.job.status)) watchJob(d.job);
  else if (d.job && ["error", "interrupted"].includes(d.job.status)) showJob(d.job);
  showStep(d.videos && Object.keys(d.videos).length ? 3 : 2);
}

async function refresh() {
  if (!state.project) return;
  state.data = await api(`/api/projects/${state.project}`);
  renderScenes();
  renderDownloads();
}

/* ------------------------------------------------------------------ step 1 */
async function analyze() {
  const script = $("#scriptInput").value.trim();
  if (!script) return toast("الصق نص السكريبت أولًا", "error");
  const narration = $("input[name=narration]:checked").value;
  const file = $("#voiceFile").files[0];
  if (narration === "voiceover" && !file && !(state.data && state.data.settings.voiceover)) return toast("اختر ملف التعليق الصوتي", "error");
  const btn = $("#analyze");
  busy(btn, true, "جارٍ التحليل والتقسيم…");
  try {
    const res = await api("/api/projects", { json: { name: $("#projectName").value.trim(), script, narration, voice: $("#voiceSelect").value } });
    state.project = res.name;
    if (narration === "voiceover" && file) {
      busy(btn, true, "جارٍ رفع التعليق الصوتي…");
      const form = new FormData();
      form.append("file", file);
      await api(`/api/projects/${res.name}/voiceover`, { method: "POST", body: form });
    } else {
      await api(`/api/projects/${res.name}/settings`, { json: { narration, voice: $("#voiceSelect").value } });
    }
    const src = res.director.source === "gemini" ? "بواسطة Gemini" : res.director.source === "json" ? "من JSON" : "بالتقسيم المحلي";
    toast(`تم: ${res.scenes.length} مشهد ${src}`);
    if (res.director.note) setTimeout(() => toast(res.director.note, "error"), 3200);
    await loadProjects(res.name);
  } catch (e) { toast(e.message, "error"); } finally { busy(btn, false); }
}

/* ------------------------------------------------------------------ step 2: scenes */
const MOOD_AR = { neutral: "محايد", informative: "معلوماتي", calm: "هادئ", mysterious: "غامض", dramatic: "درامي", tense: "متوتر", epic: "ملحمي", sad: "حزين", hopeful: "متفائل", inspiring: "ملهم" };

const SOUND_AR = { whoosh: "مرور هواء", whoosh_soft: "مرور ناعم", whoosh_fast: "مرور سريع", sweep: "مسح", riser: "تصاعد",
  reverse_impact: "صوت معكوس", falling: "سقوط", swell: "تضخم", footsteps: "خطوات", water_drip: "قطرات ماء", door: "باب",
  machine: "آلات", fire: "نار", heartbeat: "نبض قلب", drone_low: "طنين منخفض", pulse: "نبض توتر", metallic: "توتر معدني",
  tension: "توتر قاتم", pad: "وسادة عاطفية", piano: "بيانو" };

function selectHtml(key, label, choices, current, { none = true } = {}) {
  const opts = [`<option value="">تلقائي</option>`]
    .concat(choices.map(([v, l]) => `<option value="${esc(v)}"${String(current) === String(v) ? " selected" : ""}>${esc(l)}</option>`));
  if (none) opts.push(`<option value="none"${current === "none" ? " selected" : ""}>بدون</option>`);
  return `<label class="space-y-1"><span class="label">${esc(label)}</span><select class="field !py-2 text-sm" data-k="${esc(key)}">${opts.join("")}</select></label>`;
}

function editHtml(s, o) {
  if (!o) return "";
  const snd = s.sound || {};
  const pairs = (obj) => Object.entries(obj || {});
  const named = (list) => (list || []).map((n) => [n, SOUND_AR[n] || n]);
  const bed = Array.isArray(snd.beds) ? (snd.beds.length ? snd.beds[0] : "none") : "";
  const intensity = snd.intensity != null ? String(snd.intensity) : "";
  return `
  <details class="sd-edit">
    <summary>تعديل الإعدادات الصوتية للمشهد</summary>
    <div class="mt-3 grid grid-cols-2 gap-2">
      ${selectHtml("mood", "المزاج", (o.moods || []).map((m) => [m, MOOD_AR[m] || m]), s.mood, { none: false }).replace('<option value="">تلقائي</option>', "")}
      <label class="space-y-1"><span class="label">الوقفة بعد المشهد (ث)</span><input class="field !py-2 text-sm" data-k="pause_after" type="number" min="0" max="10" step="0.1" value="${esc(s.pause_after)}" dir="ltr"></label>
      ${selectHtml("profile", "الهوية الصوتية", pairs(o.profiles), snd.profile || "", { none: false })}
      ${selectHtml("beat", "الموضع الدرامي", pairs(o.beats), snd.beat || "", { none: false })}
      ${selectHtml("music", "الموسيقى", pairs(o.music), snd.music || "")}
      ${selectHtml("ambience", "الأجواء", pairs(o.ambience), snd.ambience || "")}
      ${selectHtml("transition", "الانتقال إلى المشهد", named(o.transitions), snd.transition || "")}
      ${selectHtml("micro", "تفصيلة صوتية", named(o.micro), snd.micro || "")}
      ${selectHtml("beds", "طبقة توتر/عاطفة", named(o.beds), bed)}
      ${selectHtml("intensity", "الشدة", [["0.25", "هادئة 25%"], ["0.5", "متوسطة 50%"], ["0.75", "قوية 75%"], ["1", "قصوى 100%"]], intensity, { none: false })}
    </div>
    <button class="btn-primary mt-3 w-full !py-2.5 text-sm" data-act="save-sound">حفظ وتحديث التصميم</button>
    <p class="hint mt-1">بعد الحفظ أعد «مكساج الصوت للمعاينة» لتسمع النتيجة.</p>
  </details>`;
}

async function saveSound(card, btn) {
  const id = card.dataset.scene;
  const val = (k) => { const el = $(`[data-k="${k}"]`, card); return el ? el.value : ""; };
  const sound = {};
  for (const k of ["profile", "beat", "music", "ambience", "transition", "micro"]) if (val(k)) sound[k] = val(k);
  if (val("beds")) sound.beds = val("beds") === "none" ? [] : [val("beds")];
  if (val("intensity")) sound.intensity = parseFloat(val("intensity"));
  const body = { mood: val("mood"), pause_after: parseFloat(val("pause_after")), sound };
  busy(btn, true, "جارٍ الحفظ…");
  try {
    state.data = await api(`/api/projects/${state.project}/scenes/${id}`, { method: "PUT", json: body });
    renderScenes();
    toast(`تم تحديث صوت المشهد ${id}`);
  } catch (e) { toast(e.message, "error"); busy(btn, false); }
}

function soundChip(name, kind = "sfx", label) {
  return `<button class="chip" data-sound="${esc(kind)}/${esc(name)}" title="استمع">▶ ${esc(label || name)}</button>`;
}

function designHtml(sd, labels) {
  if (!sd) return `<p class="hint">لا يوجد تصميم صوتي لهذا المشهد.</p>`;
  const m = sd.music;
  const evs = (sd.events || []).filter((e) => e.category !== "music");
  const rows = evs.map((e) => {
    const kind = e.category === "ambience" ? "ambience" : "sfx";
    const end = e.end != null ? e.end : e.start + (e.duration || 0);
    return `<tr><td>${soundChip(e.name, kind)}</td><td>${esc(labels[e.category] || e.category)}</td><td class="tabular-nums" dir="ltr">${fmtT(e.start)} → ${fmtT(end)}</td><td class="tabular-nums" dir="ltr">${db(e.gain_db)}</td></tr>`;
  }).join("");
  const trans = sd.transition_in ? sd.transition_in.names.map((n) => soundChip(n)).join(" ") : `<span class="text-sand/50">بلا مؤثر (قطع هادئ)</span>`;
  return `
  <div class="sd">
    <div class="sd-head"><span>CINEMATIC SOUND DESIGN</span><span class="badge">${esc(sd.beat_label)} · ${Math.round((sd.intensity || 0) * 100)}%</span></div>
    <div class="h-1.5 overflow-hidden rounded bg-white/10"><div class="h-full bg-lime" style="width:${Math.round((sd.intensity || 0) * 100)}%"></div></div>
    <dl class="sd-grid">
      <dt>الهوية</dt><dd>${esc(sd.profile_label)}</dd>
      <dt>الموسيقى</dt><dd>${m ? `${soundChip(m.track, "music", m.label)} <span class="text-sand/70">في الوقفات <b class="tabular-nums" dir="ltr">${db(m.pause_db)}</b>، تحت التعليق <b class="tabular-nums" dir="ltr">${db(m.speech_db)}</b></span>` : "بلا موسيقى"}</dd>
      <dt>الأجواء</dt><dd>${sd.ambience ? soundChip(sd.ambience, "ambience") : "—"}</dd>
      <dt>الطبقات</dt><dd>${(sd.beds || []).map((b) => soundChip(b)).join(" ") || "—"}</dd>
      <dt>الانتقال</dt><dd>${trans}</dd>
      <dt>تفصيلة</dt><dd>${sd.micro ? soundChip(sd.micro) : "—"}</dd>
    </dl>
    ${rows ? `<div class="overflow-x-auto"><table class="sd-table"><thead><tr><th>الصوت</th><th>النوع</th><th>البداية → النهاية</th><th>المستوى</th></tr></thead><tbody>${rows}</tbody></table></div>` : ""}
  </div>`;
}

function renderScenes() {
  const d = state.data;
  if (!d) return;
  $("#designBadge").textContent = d.sound_design_estimated ? "التصميم الصوتي: تقديري (قبل المكساج)" : "التصميم الصوتي: فعلي";
  $("#mixBox").classList.toggle("hidden", !d.mix_url);
  if (d.mix_url && $("#mixPlayer").dataset.src !== d.mix_url) { $("#mixPlayer").src = d.mix_url; $("#mixPlayer").dataset.src = d.mix_url; }
  const labels = d.category_labels || {};
  $("#scenes").innerHTML = d.scenes.map((s) => {
    const img = s.images[0];
    const prompt = Array.isArray(s.visual_prompt) ? s.visual_prompt[0] : (s.visual_prompt || "");
    return `
    <article class="card space-y-3" data-scene="${esc(s.id)}">
      <div class="flex items-center justify-between gap-2">
        <h3 class="font-title font-bold text-lime">${esc(s.id)}</h3>
        <span class="badge">${esc(MOOD_AR[s.mood] || s.mood)} · وقفة ${s.pause_after}ث</span>
      </div>
      <div class="relative aspect-video overflow-hidden rounded-xl bg-black/30">
        ${img ? `<img src="${esc(img.url)}" alt="صورة المشهد ${esc(s.id)}" class="h-full w-full object-cover" loading="lazy"><span class="absolute bottom-1 left-1 rounded bg-black/60 px-1.5 py-0.5 text-[10px]" dir="ltr">${esc(img.backend)}</span>`
              : `<div class="flex h-full items-center justify-center text-sm text-sand/50">لا توجد صورة بعد</div>`}
      </div>
      <p class="leading-relaxed">${esc(s.text)}</p>
      <label class="label">وصف الصورة (بالإنجليزية)</label>
      <textarea class="field prompt text-sm" rows="3" dir="ltr">${esc(prompt)}</textarea>
      <div class="grid grid-cols-2 gap-2">
        <button class="btn-ghost !py-2 text-sm" data-act="regen">توليد بالوصف المعدّل</button>
        <button class="btn-ghost !py-2 text-sm" data-act="new">صورة جديدة بنفس الوصف</button>
      </div>
      ${designHtml(s.sound_design, labels)}
      ${editHtml(s, d.sound_options)}
    </article>`;
  }).join("");
}

async function sceneAction(card, act) {
  const id = card.dataset.scene;
  const prompt = $(".prompt", card).value.trim();
  try {
    const job = await api(`/api/projects/${state.project}/scenes/${id}/image`, { json: act === "new" ? { new: true } : { prompt } });
    watchJob(job);
  } catch (e) { toast(e.message, "error"); }
}

function playSound(spec) {
  const p = $("#sfxPlayer");
  const src = `/api/sound/${spec}`;
  if (p.dataset.src === src && !p.paused) { p.pause(); return; }
  p.src = src; p.dataset.src = src;
  p.play().catch((e) => toast(`تعذّر التشغيل: ${e.message}`, "error"));
}

/* ------------------------------------------------------------------ jobs */
async function startJob(path, body) {
  try { watchJob(await api(path, { json: body || {} })); }
  catch (e) { toast(e.message, "error"); }
}

function showJob(job) {
  const panel = $("#jobPanel");
  panel.classList.remove("hidden");
  $("#jobLabel").textContent = job.label;
  $("#jobPct").textContent = `${Math.round(job.progress)}%`;
  $("#jobBar").style.width = `${job.progress}%`;
  $("#jobStage").textContent = job.stage;
  $("#jobTime").textContent = `${Math.round(job.elapsed || 0)} ث`;
  $("#jobLog").textContent = (job.log || []).join("\n");
  const failed = ["error", "interrupted"].includes(job.status);
  $("#jobError").classList.toggle("hidden", !failed);
  $("#jobError").textContent = job.error || job.stage;
  $("#jobRetry").classList.toggle("hidden", !failed || !["render", "audio", "images"].includes(job.kind));
  $("#jobRetry").dataset.kind = job.kind;
  $("#jobClose").classList.toggle("hidden", job.status === "running" || job.status === "queued");
  $("#jobBar").classList.toggle("bg-red-400", failed);
}

function watchJob(job) {
  state.jobId = job.id;
  showJob(job);
  clearTimeout(state.poll);
  const tick = async () => {
    try {
      const j = state.project ? (await api(`/api/projects/${state.project}/job`)).job : await api(`/api/jobs/${state.jobId}`);
      if (!j) return;
      showJob(j);
      if (["running", "queued"].includes(j.status)) { state.poll = setTimeout(tick, 1500); return; }
      if (j.status === "done") {
        toast(`اكتمل: ${j.label}`);
        await refresh();
        if (j.kind === "render") showStep(3);
        setTimeout(() => $("#jobPanel").classList.add("hidden"), 4000);
      }
    } catch (e) {
      $("#jobStage").textContent = `انقطع الاتصال… إعادة المحاولة (${e.message})`;
      state.poll = setTimeout(tick, 4000);      // keep trying: the job runs on the server
    }
  };
  state.poll = setTimeout(tick, 1200);
}

/* ------------------------------------------------------------------ step 3 */
function updateRenderGate() {
  const ok = $("#approve").checked;
  $("#approveHint").classList.toggle("hidden", ok);
  $("#render").disabled = !ok || !state.project;
}

function renderDownloads() {
  const d = state.data;
  const box = $("#downloads");
  const vids = d ? d.videos || {} : {};
  box.classList.toggle("hidden", !Object.keys(vids).length);
  box.innerHTML = `<h2 class="title">التحميل</h2>` + Object.entries(vids).map(([fmt, url]) =>
    `<a class="btn-primary block text-center" href="${esc(url)}" download>${fmt === "vertical" ? "تحميل Shorts العمودي" : "تحميل الفيديو 1080p"}</a>`).join("");
}

/* ------------------------------------------------------------------ wiring */
document.addEventListener("click", (ev) => {
  const t = ev.target.closest("button");
  if (!t) return;
  if (t.dataset.step) { showStep(Number(t.dataset.step)); return; }
  if (t.dataset.sound) { playSound(t.dataset.sound); return; }
  if (t.dataset.act === "save-sound") { saveSound(t.closest("[data-scene]"), t); return; }
  if (t.dataset.act) { sceneAction(t.closest("[data-scene]"), t.dataset.act); }
});
$("#projectSelect").addEventListener("change", (e) => openProject(e.target.value).catch((x) => toast(x.message, "error")));
$("#analyze").addEventListener("click", analyze);
$("#saveKeys").addEventListener("click", saveKeys);
$("#genImages").addEventListener("click", () => state.project && startJob(`/api/projects/${state.project}/images`));
$("#buildMix").addEventListener("click", () => state.project && startJob(`/api/projects/${state.project}/audio`));
$("#approve").addEventListener("change", updateRenderGate);
$("#render").addEventListener("click", () => {
  const formats = $$("input[name=fmt]:checked").map((c) => c.value);
  if (!formats.length) return toast("اختر صيغة واحدة على الأقل", "error");
  startJob(`/api/projects/${state.project}/render`, { formats });
});
$("#jobRetry").addEventListener("click", (e) => {
  const kind = e.target.dataset.kind;
  const path = { render: "render", audio: "audio", images: "images" }[kind];
  if (path) startJob(`/api/projects/${state.project}/${path}`, kind === "render" ? { formats: $$("input[name=fmt]:checked").map((c) => c.value) } : {});
});
$("#jobLogBtn").addEventListener("click", () => $("#jobLog").classList.toggle("hidden"));
$("#jobClose").addEventListener("click", () => $("#jobPanel").classList.add("hidden"));

(async () => {
  showStep(1);
  try { await loadStatus(); await loadProjects(); }
  catch (e) { toast(e.message, "error"); }
})();
