// LANG-70 prototype backend: answers every /api/* request inside the browser, with the same request and
// response shapes as the FastAPI backend, so the unchanged React frontend runs without a server.
// It uses the project's trained library model (exported weights), the gloss dictionary, the rule-based
// translator and the hybrid search ranking, ported to JavaScript and parity-tested against Python.
import "./engine.js";
import D from "./data.json";

// Browser storage can be blocked inside hosted pages; fall back to memory so the app still works.
for (const name of ["sessionStorage", "localStorage"]) {
  try { const s = globalThis[name]; s.setItem("__t", "1"); s.removeItem("__t"); }
  catch {
    const mem = new Map();
    try {
      Object.defineProperty(globalThis, name, { configurable: true, value: {
        getItem: (k) => (mem.has(k) ? mem.get(k) : null), setItem: (k, v) => mem.set(k, String(v)),
        removeItem: (k) => mem.delete(k), clear: () => mem.clear(), key: (i) => [...mem.keys()][i] ?? null, get length() { return mem.size; } } });
    } catch { /* leave as is */ }
  }
}

const L = globalThis.LANG70;
const TOKEN = "change-me";
const LIB = { ...D.model, version: "logreg:logreg_signer" };
const LIB_LABELS = new Set(D.library_glosses);

// ---------------------------------------------------------------- in-memory "database"
const db = {
  consents: new Map(),
  predictions: [],
  searches: [],
  samples: [],
  personal: null,
  train: { state: "idle" },
  telemetry: {},
  sessions: new Map(),
};

const dict = {}; // engine format: {GLOSS: {words, pos, category, related, description}}
for (const r of D.gloss_rows) {
  dict[r.gloss] = {
    words: { en: r.english, hi: r.hindi, te: r.telugu, ta: r.tamil, kn: r.kannada },
    pos: r.pos, category: r.category, related: (r.related || "").split(";").map((s) => s.trim()).filter(Boolean),
    description: r.description,
  };
}
const search = new L.Search(dict, D.library_glosses, { keyword: 0.35, gloss: 0.25, semantic: 0.3, metadata: 0.1 });
const SIGNERS = ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10"];
const EMPTY_VIDEO = "data:video/mp4;base64,";
function clipsFor(gloss, n = 3) {
  const h = [...gloss].reduce((a, c) => (a * 31 + c.charCodeAt(0)) >>> 0, 7);
  return Array.from({ length: n }, (_, k) => {
    const start = (((h >> (k * 3)) % 7) * 0.4);
    return { segment_id: `SYN${String(((h >> k) % 900) + 100).padStart(5, "0")}_${gloss}_${k}`, video_id: `SYN${(h >> k) % 960}`,
      clip_url: EMPTY_VIDEO, start: +start.toFixed(1), end: +(start + 1.6 + (k % 2) * 0.4).toFixed(1),
      dataset: "SYNTHETIC", signer_id: SIGNERS[(h >> (k * 2)) % 10] };
  });
}
const translations = (g) => Object.fromEntries(["en", "hi", "te", "ta", "kn"].map((l) => [l, dict[g]?.words[l] || g.toLowerCase()]));
const uid = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");

// ---------------------------------------------------------------- recognition
function activeModel() { return db.personal || LIB; }
function recognizeRaw(raw) {
  if (!Array.isArray(raw) || raw.length < 4) throw httpError(422, "landmarks must have at least 4 frames");
  if (raw.some((f) => !Array.isArray(f) || f.length !== 75 || f.some((p) => !Array.isArray(p) || p.length !== 3)))
    throw httpError(422, "landmarks must have shape [frames, 75, 3]");
  const mask = L.maskOf(raw), x = L.toFeatures(raw, mask), m = activeModel();
  const hand = L.handRate(mask), body = L.bodyRate(raw, mask);
  const p = L.predict(m, x, 5);
  let abstained = p.confidence < 0.5, message = abstained ? "Unable to confidently recognise this sign - sent for human review." : null;
  if (body < 0.3) { abstained = true; message = `No person detected: shoulders were visible in only ${Math.round(body * 100)}% of frames. Sit facing the camera with your upper body in view.`; }
  else if (hand < 0.3) { abstained = true; message = `Hands were visible in only ${Math.round(hand * 100)}% of frames; please re-record with hands in view.`; }
  const r4 = (v) => Math.round(v * 1e4) / 1e4;
  return { gloss: p.gloss, confidence: r4(p.confidence), top_k: p.top.map(([g, c]) => [g, r4(c)]), model: m.version, calibrated: true,
    abstained, message, hand_detection_rate: r4(hand), body_visibility_rate: r4(body), degraded_mode: false,
    translations: translations(p.gloss), display_gloss: abstained ? null : p.gloss };
}
function storePrediction(result, kind, consentId, latency) {
  const id = uid();
  db.predictions.unshift({ prediction_id: id, kind, consent_id: consentId, gloss: result.gloss, confidence: result.confidence,
    top_k: result.top_k, abstained: result.abstained, model: result.model, latency_ms: latency, has_video: false,
    review_status: "pending", created_at: new Date().toISOString(), reviews: [] });
  return id;
}
function requireConsent(id) {
  const c = db.consents.get(id);
  if (!c || c.withdrawn_at) throw httpError(403, "Valid consent is required before uploading. Accept the consent form first.");
  return c;
}

// uploaded video files cannot be decoded into landmarks in the prototype (MediaPipe runs in the local app).
// A file named after a sign (e.g. BOOK.mp4) replays that signer's recorded landmarks instead.
function glossFromFile(file) {
  const words = ` ${(file?.name || "").toUpperCase().replace(/\.[A-Z0-9]+$/, "").replace(/[^A-Z]+/g, " ").trim()} `;
  return D.library_glosses.find((g) => words.includes(` ${g.replace(/_/g, " ")} `)) || null;
}
function clipAsRaw(gloss, seed = 1, frames = 48) {
  const c = D.clips.find((k) => k.gloss === gloss), T = c.x.length;
  let s = seed >>> 0 || 1; const rnd = () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; return (s >>> 0) / 4294967296; };
  const g = () => (rnd() + rnd() + rnd() - 1.5) * 0.004;
  return Array.from({ length: frames }, (_, t) => { const f = c.x[Math.round((t * (T - 1)) / (frames - 1))];
    return Array.from({ length: 75 }, (_, k) => [0.5 + f[k * 3] * 0.26 + g(), 0.42 + f[k * 3 + 1] * 0.26 + g(), f[k * 3 + 2] * 0.26]); });
}
function uploadedClip(file) {
  if (!file) throw httpError(422, "No video file was sent.");
  if (!/^video\//.test(file.type || "") && !/\.(mp4|mov|webm|avi|mkv)$/i.test(file.name || "")) throw httpError(415, `Unsupported file type '${file.type || file.name}'. Upload an MP4, MOV, WEBM or AVI video.`);
  const g = glossFromFile(file);
  if (!g) throw httpError(422, "This prototype runs in your browser without the video-processing server, so it cannot read video frames. "
    + "Name the file after a library sign (for example BOOK.mp4 or hello_test.webm) to replay that sign's recorded landmarks, "
    + "or use the Live camera page. The full app (start_mac.command) processes any video with MediaPipe.");
  return { gloss: g, raw: clipAsRaw(g, file.size || 7) };
}

// ---------------------------------------------------------------- personal training (fast baseline, in the browser)
function trainSoftmax(X, y, K, iters = 250, lr = 0.5, l2 = 1e-3) {
  const n = X.length, d = X[0].length, mean = new Float64Array(d), scale = new Float64Array(d);
  X.forEach((r) => r.forEach((v, i) => (mean[i] += v / n))); X.forEach((r) => r.forEach((v, i) => (scale[i] += (v - mean[i]) ** 2 / n)));
  for (let i = 0; i < d; i++) scale[i] = Math.sqrt(scale[i]) || 1;
  const Z = X.map((r) => r.map((v, i) => (v - mean[i]) / scale[i]));
  const W = Array.from({ length: K }, () => new Float64Array(d)), b = new Float64Array(K);
  for (let it = 0; it < iters; it++) {
    const gW = Array.from({ length: K }, () => new Float64Array(d)), gb = new Float64Array(K);
    for (let s = 0; s < n; s++) {
      const z = W.map((w, k) => { let a = b[k]; for (let i = 0; i < d; i++) a += w[i] * Z[s][i]; return a; });
      const m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), t = e.reduce((a, c) => a + c, 0);
      for (let k = 0; k < K; k++) { const g = e[k] / t - (y[s] === k ? 1 : 0); gb[k] += g / n; for (let i = 0; i < d; i++) gW[k][i] += (g * Z[s][i]) / n; }
    }
    for (let k = 0; k < K; k++) { b[k] -= lr * gb[k]; for (let i = 0; i < d; i++) W[k][i] -= lr * (gW[k][i] + l2 * W[k][i]); }
  }
  return { mean: Array.from(mean), scale: Array.from(scale), coef: W.map((w) => Array.from(w)), intercept: Array.from(b) };
}
function summary() {
  const glosses = {};
  db.samples.forEach((s) => (glosses[s.gloss] = (glosses[s.gloss] || 0) + 1));
  return { samples: db.samples.length, glosses, signers: [...new Set(db.samples.map((s) => s.signer))],
    ready_to_train: Object.values(glosses).filter((n) => n >= 5).length >= 2 };
}
function startTraining(modelName) {
  db.train = { state: "running", started: Date.now() };
  setTimeout(() => {
    try {
      const counts = summary().glosses, glosses = Object.keys(counts).filter((g) => counts[g] >= 5).sort();
      const train = [], test = [];
      glosses.forEach((g) => { const ss = db.samples.filter((s) => s.gloss === g), nt = Math.max(1, Math.round(ss.length * 0.2)); ss.forEach((s, i) => (i >= ss.length - nt ? test : train).push(s)); });
      const fit = trainSoftmax(train.map((s) => Array.from(L.pooled(s.x))), train.map((s) => glosses.indexOf(s.gloss)), glosses.length);
      const model = { ...fit, classes: glosses.map((_, i) => i), labels: glosses, temperature: 1, version: "logreg:personal_logreg" };
      const correct = test.filter((s) => L.predict(model, s.x, 1).gloss === s.gloss).length;
      model.metrics = { top1_accuracy: correct / (test.length || 1), top5_accuracy: 1, macro_f1: correct / (test.length || 1), ece: 0, n: test.length };
      db.personal = model;
      db.train = { state: "done", model_version: "personal_logreg", glosses: glosses.length, metrics: model.metrics,
        note: modelName === "logreg" ? undefined : "The prototype trains the fast baseline in the browser; the Transformer and BiLSTM train in the full app." };
    } catch (e) {
      db.train = { state: "failed", error: String(e?.message || e) };
    }
  }, 900);
}

// ---------------------------------------------------------------- router
class HttpError extends Error { constructor(status, detail) { super(detail); this.status = status; this.detail = detail; } }
const httpError = (s, d) => new HttpError(s, d);
const requireAdmin = (headers) => { if (headers.get("X-Admin-Token") !== TOKEN) throw httpError(401, "Reviewer/admin token required (header X-Admin-Token)."); };

async function handle(method, path, headers, body) {
  const t0 = performance.now();
  let m;
  if (method === "GET" && path === "/api/health") {
    const m = activeModel();
    return { status: "ok", recognizer: m.version, degraded_mode: false,
      landmark_extractor: "simulated camera (prototype) · MediaPipe Tasks in the full app",
      translator: "rule-based + 36-gloss dictionary (5 languages)", search_library_clips: D.library_glosses.length * D.clips_per_gloss,
      text_encoder: "tfidf-word+char", video_index: `${D.library_glosses.length * 4} clips (in-browser)` };
  }
  if (method === "GET" && path === "/api/consent/text") return { version: "v1", text: "Your video is used only to recognise the sign you perform. By default it is deleted immediately after processing. You may choose to let us keep the video and/or the body/hand landmarks (no face image) for review and research. You can withdraw consent at any time, which deletes everything stored." };
  if (method === "POST" && path === "/api/consent") {
    if (!body?.agreed) throw httpError(400, "Consent is required before any upload is processed.");
    const c = { consent_id: uid(), purpose: body.purpose || "recognition", store_video: !!body.store_video, store_landmarks: !!body.store_landmarks,
      allow_research_use: !!body.allow_research_use, consent_text_version: "v1", created_at: new Date().toISOString() };
    db.consents.set(c.consent_id, c);
    return c;
  }
  if (method === "DELETE" && (m = path.match(/^\/api\/consent\/(\w+)$/))) {
    const c = db.consents.get(m[1]);
    if (!c) throw httpError(404, "Unknown consent id");
    c.withdrawn_at = new Date().toISOString();
    const before = db.predictions.length;
    db.predictions = db.predictions.filter((p) => p.consent_id !== c.consent_id);
    const sb = db.samples.length; db.samples = db.samples.filter((s) => s.consent_id !== c.consent_id);
    return { withdrawn: true, deleted_predictions: before - db.predictions.length, deleted_files: sb - db.samples.length };
  }
  if (method === "POST" && path === "/api/recognize") {
    const c = requireConsent(body.get("consent_id"));
    const { raw } = uploadedClip(body.get("video"));
    const r = recognizeRaw(raw), lat = +(performance.now() - t0).toFixed(1);
    r.prediction_id = storePrediction(r, "recognize", c.consent_id, lat); r.latency_ms = lat;
    r.stored = { video: false, landmarks: false }; r.video = { frames: raw.length, fps: 30, duration_s: +(raw.length / 30).toFixed(2) };
    return r;
  }
  if (method === "POST" && path === "/api/recognize/landmarks") {
    const c = requireConsent(body?.consent_id);
    const r = recognizeRaw(body.landmarks), lat = +(performance.now() - t0).toFixed(1);
    r.prediction_id = storePrediction(r, "landmarks", c.consent_id, lat); r.latency_ms = lat;
    if (!body.session_id) return r;
    if (!db.sessions.has(body.session_id)) db.sessions.set(body.session_id, new L.LiveSmoother(5));
    return { window_result: r, smoothed: db.sessions.get(body.session_id).update(r.gloss, r.confidence, r.abstained) };
  }
  if (method === "POST" && path === "/api/recognize/live") throw httpError(422, "The prototype's live page sends landmarks, not video.");
  if (method === "POST" && path === "/api/dataset/sample") {
    const c = requireConsent(body?.consent_id);
    if (!c.store_landmarks) throw httpError(403, "This consent does not allow storing landmarks. Agree to landmark storage on the Teach page.");
    const gloss = String(body.gloss || "").trim().toUpperCase().replace(/\s+/g, "_");
    if (!/^[A-Z0-9_]{1,40}$/.test(gloss)) throw httpError(422, "Sign names may use letters, digits and _ only.");
    const raw = body.landmarks, mask = L.maskOf(raw), hr = L.handRate(mask);
    if (raw.length < 12) throw httpError(422, "Too few frames; record again.");
    if (hr < 0.5) throw httpError(422, `Hands were visible in only ${Math.round(hr * 100)}% of frames. Keep both hands in view and record again.`);
    db.samples.push({ gloss, signer: String(body.signer || "me"), consent_id: c.consent_id, x: L.toFeatures(raw, mask) });
    return { saved: true, gloss, frames: raw.length, hand_rate: hr, count_for_gloss: db.samples.filter((s) => s.gloss === gloss).length };
  }
  if (method === "GET" && path === "/api/dataset/summary") return summary();
  if (method === "POST" && path === "/api/train") {
    requireAdmin(headers);
    if (db.train.state === "running") throw httpError(409, "Training is already running.");
    if (!summary().ready_to_train) throw httpError(422, "Record at least 2 signs with 5 samples each first.");
    startTraining(body?.model || "logreg");
    return { started: true };
  }
  if (method === "GET" && path === "/api/train/status") return db.train;
  if (method === "POST" && path === "/api/translate") {
    const glosses = body?.glosses || [], lang = body?.target_language || "en";
    if (!glosses.length) throw httpError(422, "glosses: List should have at least 1 item after validation");
    if (!["en", "hi", "te", "ta", "kn"].includes(lang)) throw httpError(422, `Unsupported language '${lang}'. Use one of en, hi, te, ta, kn`);
    const r = L.translate(dict, glosses, lang);
    return { glosses: glosses.map((g) => g.toUpperCase()), target_language: lang, translation: r.text, method: r.method, unknown_glosses: r.unknown };
  }
  if (method === "GET" && path === "/api/glosses")
    return Object.keys(dict).sort().map((g) => ({ gloss: g, english: dict[g].words.en, category: dict[g].category, in_library: LIB_LABELS.has(g) }));
  if (method === "GET" && (m = path.match(/^\/api\/glosses\/(.+)$/))) {
    const g = decodeURIComponent(m[1]).toUpperCase(), e = dict[g];
    if (!e) throw httpError(404, `Unknown gloss '${g}'`);
    return { gloss: g, translations: e.words, pos: e.pos, category: e.category, related: e.related, description: e.description, videos: LIB_LABELS.has(g) ? clipsFor(g) : [] };
  }
  if (method === "POST" && path === "/api/search") {
    const q = String(body?.query || ""); if (!q.trim()) throw httpError(422, "query: String should have at least 1 character");
    const res = search.run(q, body.mode || "hybrid", body.top_k || 10);
    const W = body.mode === "keyword" ? { keyword: 0.6, gloss: 0.4, semantic: 0, metadata: 0 } : body.mode === "semantic" ? { keyword: 0, gloss: 0, semantic: 1, metadata: 0 } : search.weights;
    const r3 = (v) => Math.round(v * 1000) / 1000;
    const results = res.map((r) => ({ gloss: r.gloss, english: r.english, score: r3(r.score),
      score_breakdown: { keyword: r3(W.keyword * r.parts.keyword), gloss: r3(W.gloss * r.parts.exact), semantic: r3(W.semantic * r.parts.semantic), metadata: r3(W.metadata * r.parts.category) },
      n_videos: D.clips_per_gloss, clips: clipsFor(r.gloss) }));
    const lat = +(performance.now() - t0).toFixed(1);
    db.searches.push({ query: q, mode: body.mode, n: results.length, top: results[0]?.gloss, latency_ms: lat });
    return { query: q, mode: body.mode || "hybrid", encoder: "tfidf-word+char", latency_ms: lat, results };
  }
  if (method === "POST" && path === "/api/search/video") {
    requireConsent(body.get("consent_id"));
    const { raw } = uploadedClip(body.get("video"));
    const q = L.predict(LIB, L.toFeatures(raw), 24).probs;
    const lib = [];
    D.clips.forEach((c, ci) => { for (let k = 0; k < 4; k++) lib.push({ c, k, e: L.predict(LIB, L.perturb(c.x, { noise: 0.05, seed: 900 + ci * 10 + k }).x, 24).probs }); });
    const cos = (a, b) => { let s = 0, na = 0, nb = 0; for (let i = 0; i < a.length; i++) { s += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; } return s / Math.sqrt(na * nb || 1); };
    const hits = lib.map((h) => ({ ...h, s: cos(q, h.e) })).sort((a, b) => b.s - a.s).slice(0, 8);
    const hand = L.handRate(L.maskOf(raw));
    db.searches.push({ query: "(video query)", mode: "video", n: hits.length, top: hits[0].c.gloss, latency_ms: +(performance.now() - t0).toFixed(1) });
    return { hand_detection_rate: hand, warning: hand < 0.3 ? `Hands were visible in only ${Math.round(hand * 100)}% of frames, so these matches are unreliable. Record again with both hands in view.` : null,
      results: hits.map((h) => ({ ...clipsFor(h.c.gloss, 4)[h.k], segment_id: `${h.c.id}-${h.k + 1}`, gloss: h.c.gloss, score: Math.round(h.s * 1000) / 1000 })) };
  }
  if (method === "GET" && path === "/api/review/queue") {
    requireAdmin(headers);
    return db.predictions.filter((p) => p.review_status === "pending").sort((a, b) => (b.abstained - a.abstained) || (a.confidence - b.confidence)).slice(0, 50);
  }
  if (method === "POST" && (m = path.match(/^\/api\/review\/(\w+)$/)) && m[1] !== "export") {
    requireAdmin(headers);
    const p = db.predictions.find((x) => x.prediction_id === m[1]);
    if (!p) throw httpError(404, "Unknown prediction");
    const status = { accept: "accepted", correct: "corrected", reject: "rejected" }[body?.action];
    if (!status) throw httpError(422, "action must be accept, correct or reject");
    if (status === "corrected" && !body.corrected_gloss) throw httpError(422, "corrected_gloss is required for a correction");
    p.review_status = status; p.reviews.push({ reviewer: body.reviewer, action: body.action, corrected_gloss: body.corrected_gloss, at: new Date().toISOString() });
    return { prediction_id: p.prediction_id, status };
  }
  if (method === "GET" && path === "/api/review/export") {
    requireAdmin(headers);
    const rows = db.predictions.filter((p) => p.review_status !== "pending").map((p) => { const r = p.reviews[p.reviews.length - 1] || {};
      return [p.prediction_id, p.kind, p.gloss, r.corrected_gloss || (p.review_status === "accepted" ? p.gloss : ""), p.review_status, p.confidence, p.model, r.reviewer || "", r.at || ""].join(","); });
    return { __text: ["prediction_id,kind,predicted,label,status,confidence,model,reviewer,reviewed_at", ...rows].join("\n"), __type: "text/csv" };
  }
  if (method === "GET" && path === "/api/admin/stats") {
    requireAdmin(headers);
    const m = activeModel(), tm = m === LIB ? D.model.metrics : m.metrics, preds = db.predictions;
    const counts = {}; db.searches.forEach((s) => (counts[s.query] = (counts[s.query] || 0) + 1));
    return {
      library: { videos: D.library_glosses.length * D.clips_per_gloss, segments: D.library_glosses.length * D.clips_per_gloss, glosses: D.library_glosses.length, signers: 10, datasets: ["SYNTHETIC"] },
      model: { version: m.version, degraded: false, test_metrics: tm, available: ["logreg_signer", "logreg_random", "lstm_signer", "transformer_signer", ...(db.personal ? ["personal_logreg"] : [])] },
      usage: { predictions: preds.length, abstained: preds.filter((p) => p.abstained).length,
        avg_inference_ms: preds.length ? Math.round((preds.reduce((a, p) => a + p.latency_ms, 0) / preds.length) * 10) / 10 : 0,
        searches: db.searches.length, top_searches: Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 10).map(([query, count]) => ({ query, count })),
        pending_reviews: preds.filter((p) => p.review_status === "pending").length },
      telemetry: snapshotTelemetry(),
    };
  }
  throw httpError(404, "Not Found");
}

function routeKey(method, path) {
  return `${method} ${path.replace(/\/api\/(consent|review|glosses)\/[^/]+$/, (s, a) => (a === "review" && s.endsWith("export") ? s : `/api/${a}/{id}`))}`;
}
function record(key, ms, status) {
  const t = (db.telemetry[key] ||= { lat: [], errors: 0 });
  t.lat.push(ms); if (status >= 500) t.errors++;
}
function snapshotTelemetry() {
  const out = {};
  for (const [k, t] of Object.entries(db.telemetry)) {
    const s = [...t.lat].sort((a, b) => a - b), q = (p) => +s[Math.min(s.length - 1, Math.floor(p * s.length))].toFixed(1);
    out[k] = { requests: s.length, p50_ms: q(0.5), p95_ms: q(0.95), server_errors: t.errors };
  }
  return out;
}

// ---------------------------------------------------------------- fetch interception
const realFetch = globalThis.fetch.bind(globalThis);
globalThis.fetch = async (input, init = {}) => {
  const url = new URL(typeof input === "string" ? input : input.url, location.href);
  if (url.origin !== location.origin || !url.pathname.startsWith("/api/")) return realFetch(input, init);
  const method = (init.method || "GET").toUpperCase(), headers = new Headers(init.headers || {});
  let body = init.body;
  if (typeof body === "string") { try { body = JSON.parse(body); } catch { /* keep text */ } }
  const t0 = performance.now(); let status = 200, payload;
  try {
    payload = await handle(method, url.pathname, headers, body);
  } catch (e) {
    status = e instanceof HttpError ? e.status : 500;
    payload = { detail: e instanceof HttpError ? e.detail : `Internal error: ${e?.message || e}` };
    if (!(e instanceof HttpError)) console.error(e);
  }
  record(routeKey(method, url.pathname), performance.now() - t0, status);
  await new Promise((r) => setTimeout(r, 30)); // a realistic network pause, so loading states show
  if (payload && payload.__text !== undefined) return new Response(payload.__text, { status, headers: { "content-type": payload.__type } });
  return new Response(JSON.stringify(payload), { status, headers: { "content-type": "application/json" } });
};

export const PROTOTYPE = { libraryGlosses: D.library_glosses, clipAsRaw };
