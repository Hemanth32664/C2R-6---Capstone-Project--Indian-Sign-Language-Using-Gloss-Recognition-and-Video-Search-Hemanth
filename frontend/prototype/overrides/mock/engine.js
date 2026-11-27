// LANG-70 in-browser engine: a faithful JavaScript port of the project's Python inference,
// translation rules and hybrid search, so the simulator runs the real trained model.
(function (root) {
  const N_POSE = 33, N_HAND = 21, NK = 75, FD = 225;
  const LH = [N_POSE, N_POSE + N_HAND], RH = [N_POSE + N_HAND, NK];

  // ---------------------------------------------------------------- recognition
  function pooled(x) { // [T][225] -> mean, std, min, max, mean |velocity|  (= ml/models/sklearn_baseline.py)
    const T = x.length, D = x[0].length, out = new Float64Array(5 * D);
    for (let d = 0; d < D; d++) {
      let s = 0, mn = Infinity, mx = -Infinity, v = 0;
      for (let t = 0; t < T; t++) { const a = x[t][d]; s += a; if (a < mn) mn = a; if (a > mx) mx = a; if (t) v += Math.abs(a - x[t - 1][d]); }
      const mean = s / T; let q = 0;
      for (let t = 0; t < T; t++) q += (x[t][d] - mean) ** 2;
      out[d] = mean; out[D + d] = Math.sqrt(q / T); out[2 * D + d] = mn; out[3 * D + d] = mx; out[4 * D + d] = v / (T - 1);
    }
    return out;
  }

  function predict(model, x, topK = 5) {
    const f = pooled(x), K = model.coef.length, logits = new Float64Array(K);
    for (let k = 0; k < K; k++) {
      let z = model.intercept[k];
      const w = model.coef[k];
      for (let i = 0; i < f.length; i++) z += w[i] * ((f[i] - model.mean[i]) / model.scale[i]);
      logits[model.classes[k]] = z;
    }
    let mx = -Infinity;
    for (const l of logits) mx = Math.max(mx, l / model.temperature);
    const e = Array.from(logits, (l) => Math.exp(l / model.temperature - mx)), sum = e.reduce((a, b) => a + b, 0);
    const probs = e.map((v) => v / sum);
    const order = probs.map((p, i) => i).sort((a, b) => probs[b] - probs[a]).slice(0, topK);
    return { probs, top: order.map((i) => [model.labels[i], probs[i]]), gloss: model.labels[order[0]], confidence: probs[order[0]] };
  }

  // seeded noise so a given setting always gives the same result
  function rng(seed) { let s = seed >>> 0 || 1; return () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; return ((s >>> 0) / 4294967296); }; }
  function gauss(r) { let u = 0, v = 0; while (!u) u = r(); while (!v) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  // Simulate capture problems: landmark jitter and hands hidden in a fraction of frames.
  // Hidden frames are filled by linear interpolation, exactly as ml/preprocessing/normalization.py does.
  function perturb(x, { noise = 0, occlusion = 0, seed = 7 }) {
    const r = rng(seed), T = x.length;
    const y = x.map((row) => row.map((v) => v + (noise ? noise * gauss(r) : 0)));
    const hidden = Array.from({ length: T }, () => r() < occlusion);
    const seen = hidden.map((h) => !h);
    const handRate = seen.filter(Boolean).length / T;
    for (const [a, b] of [LH, RH]) {
      for (let j = a; j < b; j++) for (let c = 0; c < 3; c++) {
        const d = j * 3 + c;
        const idx = seen.map((s, t) => (s ? t : -1)).filter((t) => t >= 0);
        for (let t = 0; t < T; t++) {
          if (!hidden[t]) continue;
          if (!idx.length) { y[t][d] = 0; continue; }
          let lo = -1, hi = -1;
          for (const k of idx) { if (k < t) lo = k; if (k > t && hi < 0) hi = k; }
          if (lo < 0) y[t][d] = y[hi][d]; else if (hi < 0) y[t][d] = y[lo][d];
          else y[t][d] = y[lo][d] + (y[hi][d] - y[lo][d]) * (t - lo) / (hi - lo);
        }
      }
    }
    return { x: y, handRate };
  }

  function recognize(model, x, { threshold = 0.5, minHandRate = 0.3, handRate = 1 } = {}) {
    const p = predict(model, x);
    let abstained = p.confidence < threshold, message = abstained ? "Unable to confidently recognise this sign - sent for human review." : null;
    if (handRate < minHandRate) { abstained = true; message = `Hands were visible in only ${Math.round(handRate * 100)}% of frames; please re-record with hands in view.`; }
    return { ...p, abstained, message, handRate };
  }

  class LiveSmoother { // = ml/inference/predict.py LiveSmoother: "not sure" windows take an empty slot
    constructor(size = 5) { this.size = size; this.h = []; }
    update(gloss, conf, abstained) {
      this.h.push(abstained ? [null, 0] : [gloss, conf]); if (this.h.length > this.size) this.h.shift();
      const w = {}, c = {};
      for (const [g, p] of this.h) if (g !== null) { w[g] = (w[g] || 0) + p; c[g] = (c[g] || 0) + 1; }
      const keys = Object.keys(w);
      if (!keys.length) return { gloss: null, confidence: 0, votes: 0, window: this.h.length, stable: false };
      const best = keys.sort((a, b) => w[b] - w[a])[0];
      return { gloss: best, votes: c[best], window: this.h.length, stable: c[best] > this.h.length / 2, confidence: w[best] / c[best] };
    }
  }

  // ---------------------------------------------------------------- translation (= translation/gloss_dictionary.py)
  const POSSESSIVE = { I: "my", YOU: "your" };
  const UNCOUNTABLE = new Set(["water", "food", "education"]), KINSHIP = new Set(["MOTHER", "FATHER"]);
  const ANIMATE = new Set([...KINSHIP, "TEACHER", "STUDENT", "DOCTOR", "FRIEND", "DOG", "CAT"]);
  const BARE_PLACES = { SCHOOL: ["to", "school"], HOUSE: ["home"] }, FUTURE_TIMES = new Set(["TOMORROW"]);
  function word(dict, g, lang = "en") { const e = dict[g.toUpperCase()]; return e && e.words[lang] ? e.words[lang] : g.replace(/_/g, " ").toLowerCase(); }
  function article(w) { if (UNCOUNTABLE.has(w)) return ""; return "aeiou".includes(w[0]?.toLowerCase()) ? "an" : "a"; }
  function sentence(words, end) { words = words.filter(Boolean); if (!words.length) return ""; const s = words.join(" "); return s[0].toUpperCase() + s.slice(1) + end; }
  function third(v) { if (v === "go" || v === "do") return v + "es"; if (/(s|sh|ch|x)$/.test(v)) return v + "es"; return v + "s"; }
  // = translation/gloss_dictionary.py english_from_tagged (kept line-for-line equivalent; parity-tested)
  function englishFromTagged(tagged) {
    if (!tagged.length) return "";
    const greet = tagged.filter(([, p]) => p === "greeting").map(([, , w]) => w);
    const yes = tagged.some(([g]) => g === "YES"), neg = tagged.some(([g]) => g === "NO");
    const content = tagged.filter(([, p]) => p !== "greeting" && p !== "particle");
    const prefix = [...greet, ...(yes ? ["yes"] : [])];
    if (!content.length) { if (neg && !prefix.length) return "No."; return sentence([prefix.join(", ")], "."); }
    const times = content.filter(([, p]) => p === "time").map(([g, , w]) => [g, w]);
    const wh = content.filter(([, p]) => p === "wh").map(([g, , w]) => [g, w]);
    const verbs = content.filter(([, p]) => p === "verb").map(([g, , w]) => [g, w]);
    const core = content.filter(([, p]) => !["time", "wh", "verb"].includes(p));
    const future = times.some(([g]) => FUTURE_TIMES.has(g));
    let nps = [], pendingAdj = [];
    for (const [g, p, w] of core) {
      if (p === "adj") { const last = nps[nps.length - 1]; if (last && last.kind === "noun" && !last.adj.length) last.adj.push(w); else pendingAdj.push(w); }
      else nps.push({ g, w, kind: p === "pronoun" ? "pronoun" : "noun", adj: [] });
    }
    if (!verbs.length && !wh.length) for (const n of nps) { pendingAdj.push(...n.adj); n.adj = []; }
    let subj = nps.find((n) => n.kind === "pronoun") || null;
    if (!subj && (verbs.length || wh.length) && nps.length && ANIMATE.has(nps[0].g)) subj = nps[0];
    if (!subj && !verbs.length && pendingAdj.length && nps.length) subj = nps[0];
    let objects = nps.filter((n) => n !== subj);
    const merged = [];
    for (let n of objects) {
      const last = merged[merged.length - 1];
      if (last && ANIMATE.has(last.g) && n.kind === "noun" && !ANIMATE.has(n.g) && !last.of) n = { ...n, of: merged.pop() };
      merged.push(n);
    }
    objects = merged;
    const subjWords = () => (!subj ? [] : subj.kind === "pronoun" ? [subj.w] : KINSHIP.has(subj.g) ? [subj.w] : ["the", subj.w]);
    const objWords = (n, action) => {
      if (n.kind === "pronoun") return ({ I: ["me"], YOU: ["you"] })[n.g] || [n.w];
      if (n.of) return [...(action === "GO" ? ["to"] : []), KINSHIP.has(n.of.g) || n.of.g === "FRIEND" ? "my" : "the", n.of.w + "'s", ...n.adj, n.w];
      if (action === "GO") return BARE_PLACES[n.g] ? [...BARE_PLACES[n.g]] : ["to", "the", n.w];
      const head = [...n.adj, n.w];
      if (KINSHIP.has(n.g)) return ["my", ...head];
      if (UNCOUNTABLE.has(n.w)) return head;
      return [article(head[0]), ...head];
    };
    const isThird = subj !== null && subj.g !== "I" && subj.g !== "YOU";
    const be = subj && subj.g === "I" ? "am" : subj && subj.g === "YOU" ? "are" : "is";
    if (wh.length) {
      const q = wh[0][1]; let words;
      if (!verbs.length) {
        if (subj && subj.kind === "pronoun" && objects.length) words = [q, "is", POSSESSIVE[subj.g] || subj.w, objects[0].w];
        else if (subj && subj.kind === "pronoun") words = [q, be, subj.w];
        else if (nps.length) { const n = nps[0]; words = [q, "is", ...(KINSHIP.has(n.g) ? [n.w] : ["the", ...n.adj, n.w])]; }
        else words = [q];
        words.push(...pendingAdj);
      } else {
        const aux = future ? "will" : isThird ? "does" : "do", main = verbs[verbs.length - 1];
        const objs = q !== "where" ? objects.flatMap((n) => objWords(n, null)) : [];
        const sw = subjWords(); words = [q, aux, ...(sw.length ? sw : ["you"]), main[1], ...objs];
      }
      if (times.length) words.push(...times.map(([, w]) => w));
      return sentence([...(prefix.length ? [prefix.join(", ") + ","] : []), ...words], "?");
    }
    const words = [];
    if (prefix.length) words.push(prefix.join(", ") + ",");
    if (times.length) { words.push(...times.map(([, w]) => w)); words[words.length - 1] += ","; }
    if (verbs.length) {
      const names = verbs.map(([g]) => g); let main, extra;
      if (names.includes("WANT") && verbs.length > 1) { main = ["WANT", "want"]; extra = verbs.filter(([g]) => g !== "WANT"); }
      else { main = verbs[verbs.length - 1]; extra = verbs.slice(0, -1); }
      const action = extra.length ? extra[extra.length - 1][0] : main[0];
      let vp = future ? (neg ? ["will", "not", main[1]] : ["will", main[1]]) : neg ? [isThird ? "does" : "do", "not", main[1]] : [isThird ? third(main[1]) : main[1]];
      if (extra.length) vp = [...vp, "to", ...extra.map(([, w]) => w)];
      const objs = []; objects.forEach((n, i) => { if (i) objs.push("and"); objs.push(...objWords(n, action)); });
      words.push(...subjWords(), ...vp, ...objs, ...pendingAdj);
    } else if (pendingAdj.length) {
      words.push(...subjWords(), subj ? (neg ? "is not" : be) : "is", ...pendingAdj);
    } else {
      nps.forEach((n, i) => { if (i) words.push("and"); words.push(...n.adj, n.w); });
      if (neg) words.push("no");
    }
    return sentence(words, ".");
  }
  function toEnglish(dict, glosses) {
    const toks = glosses.map((g) => g.toUpperCase()).filter(Boolean);
    return englishFromTagged(toks.map((g) => [g, dict[g] ? dict[g].pos : "noun", word(dict, g)]));
  }
  function translate(dict, glosses, lang) {
    const unknown = glosses.filter((g) => !dict[g.toUpperCase()]);
    if (lang === "en") return { text: toEnglish(dict, glosses), method: "rule-based gloss-to-English (baseline)", unknown };
    return { text: glosses.map((g) => word(dict, g, lang)).join(" "), method: "word-by-word dictionary translation (not a grammatical sentence)", unknown };
  }

  // ---------------------------------------------------------------- search (= search/search.py + search/embeddings.py)
  const STOP = new Set(["sign", "signs", "related", "to", "for", "the", "a", "an", "of", "video", "videos", "show", "me", "find", "about", "in", "isl", "how", "do", "you", "say", "is", "word", "words", "please", "with"]);
  function tokenize(text) {
    const out = [];
    for (const t of text.toLowerCase().split(/[\s.,;:!?"'()\[\]{}\/_-]+/)) {
      if (!t || STOP.has(t)) continue;
      out.push(t);
      if (/^[\x00-\x7f]+$/.test(t) && t.length > 3 && t.endsWith("s") && !t.endsWith("ss")) out.push(t.slice(0, -1));
    }
    return out;
  }
  const WORD_RE = /[\p{L}\p{N}_]{2,}/gu;
  function wordGrams(doc) { const toks = doc.toLowerCase().match(WORD_RE) || []; const g = [...toks]; for (let i = 0; i + 1 < toks.length; i++) g.push(toks[i] + " " + toks[i + 1]); return g; }
  function charGrams(doc) {
    const g = [];
    for (let w of doc.toLowerCase().split(/\s+/).filter(Boolean)) {
      w = " " + w + " ";
      for (let n = 3; n <= 5; n++) {
        let off = 0; g.push(w.slice(off, off + n));
        while (off + n < w.length) { off++; g.push(w.slice(off, off + n)); }
        if (off === 0) break;
      }
    }
    return g;
  }
  class Tfidf {
    constructor(docs, gramFn) {
      this.f = gramFn; this.vocab = new Map(); const df = new Map();
      for (const d of docs) for (const t of new Set(gramFn(d))) df.set(t, (df.get(t) || 0) + 1);
      [...df.keys()].sort().forEach((t, i) => this.vocab.set(t, i));
      const n = docs.length; this.idf = new Float64Array(this.vocab.size);
      for (const [t, i] of this.vocab) this.idf[i] = Math.log((1 + n) / (1 + df.get(t))) + 1;
    }
    vec(doc) {
      const tf = new Map();
      for (const t of this.f(doc)) if (this.vocab.has(t)) tf.set(t, (tf.get(t) || 0) + 1);
      const v = new Map(); let norm = 0;
      for (const [t, c] of tf) { const x = (1 + Math.log(c)) * this.idf[this.vocab.get(t)]; v.set(t, x); norm += x * x; }
      norm = Math.sqrt(norm) || 1; for (const [t, x] of v) v.set(t, x / norm);
      return v;
    }
  }
  function dot(a, b) { let s = 0; for (const [t, x] of a) if (b.has(t)) s += x * b.get(t); return s; }

  class Search {
    constructor(dict, glosses, weights) {
      this.dict = dict; this.glosses = glosses; this.weights = weights;
      const docs = glosses.map((g) => { const e = dict[g]; return e ? [g.replace(/_/g, " ").toLowerCase(), Object.values(e.words).filter(Boolean).join(" "), e.category.replace(/_/g, " "), e.related.join(" "), e.description].join(" ") : g.toLowerCase(); });
      this.w = new Tfidf(docs, wordGrams); this.c = new Tfidf(docs, charGrams);
      this.docV = docs.map((d) => [this.w.vec(d), this.c.vec(d)]);
    }
    sem(q) {
      const qw = this.w.vec(q), qc = this.c.vec(q);
      const qn = Math.sqrt([...qw.values()].reduce((s, x) => s + x * x, 0) + 0.25 * [...qc.values()].reduce((s, x) => s + x * x, 0)) || 1;
      return this.docV.map(([dw, dc]) => {
        const dn = Math.sqrt([...dw.values()].reduce((s, x) => s + x * x, 0) + 0.25 * [...dc.values()].reduce((s, x) => s + x * x, 0)) || 1;
        const cos = (dot(qw, dw) + 0.25 * dot(qc, dc)) / (qn * dn);
        return Math.min(1, Math.max(0, cos) / 0.5);
      });
    }
    run(query, mode = "hybrid", topK = 10) {
      if (!query.trim()) return [];
      const W = mode === "keyword" ? { keyword: 0.6, gloss: 0.4, semantic: 0, metadata: 0 } : mode === "semantic" ? { keyword: 0, gloss: 0, semantic: 1, metadata: 0 } : this.weights;
      const qt = new Set(tokenize(query)), qn = query.trim().toLowerCase().replace(/_/g, " "), sem = this.sem(query);
      let rows = this.glosses.map((g, i) => {
        const e = this.dict[g];
        const names = new Set([g.toLowerCase().replace(/_/g, " ")]); if (e) Object.values(e.words).forEach((w) => w && names.add(w.toLowerCase()));
        const nameT = new Set([...names].flatMap(tokenize)), rel = new Set((e ? e.related : []).flatMap(tokenize));
        let kw = 0; if (qt.size) { let a = 0, b = 0; for (const t of qt) { if (nameT.has(t)) a++; if (rel.has(t)) b++; } kw = Math.min(1, (a + 0.5 * b) / qt.size); }
        const exact = names.has(qn) ? 1 : 0;
        const cat = e ? e.category.replace(/_/g, " ") : ""; const meta = cat && tokenize(cat).some((t) => qt.has(t)) ? 1 : 0;
        const score = W.keyword * kw + W.gloss * exact + W.semantic * sem[i] + W.metadata * meta;
        return { gloss: g, english: e ? e.words.en : g.toLowerCase(), score, parts: { keyword: kw, exact, semantic: sem[i], category: meta } };
      }).filter((r) => r.score >= 0.03).sort((a, b) => b.score - a.score);
      if (rows.length) rows = rows.filter((r) => r.score >= 0.3 * rows[0].score);
      return rows.slice(0, topK);
    }
  }

  root.LANG70 = { pooled, predict, perturb, recognize, LiveSmoother, translate, toEnglish, tokenize, Search, LH, RH, N_POSE };
})(typeof window !== "undefined" ? window : globalThis);

// ---------------------------------------------------------------- extra metrics used by the requirements check
(function (root) {
  // chrF (Popović 2015, as in sacreBLEU): character n-grams 1..6 without spaces, corpus statistics, beta = 2
  function chrF(hyps, refs, N = 6, beta = 2) {
    const grams = (s, n) => { s = s.replace(/\s+/g, ""); const m = new Map(); for (let i = 0; i + n <= s.length; i++) { const g = s.slice(i, i + n); m.set(g, (m.get(g) || 0) + 1); } return m; };
    let P = 0, R = 0, used = 0;
    for (let n = 1; n <= N; n++) {
      let match = 0, hypT = 0, refT = 0;
      hyps.forEach((h, i) => {
        const a = grams(h, n), b = grams(refs[i], n);
        for (const [g, c] of a) { hypT += c; if (b.has(g)) match += Math.min(c, b.get(g)); }
        for (const c of b.values()) refT += c;
      });
      if (hypT && refT) { P += match / hypT; R += match / refT; used++; }
    }
    if (!used) return 0;
    P /= used; R /= used;
    const b2 = beta * beta;
    return P + R ? (100 * (1 + b2) * P * R) / (b2 * P + R) : 0;
  }
  function ece(conf, correct, bins = 10) {
    let e = 0; const n = conf.length;
    for (let b = 0; b < bins; b++) {
      const lo = b / bins, hi = (b + 1) / bins, idx = conf.map((c, i) => (c > lo && c <= hi ? i : -1)).filter((i) => i >= 0);
      if (!idx.length) continue;
      const acc = idx.reduce((s, i) => s + correct[i], 0) / idx.length, cf = idx.reduce((s, i) => s + conf[i], 0) / idx.length;
      e += (idx.length / n) * Math.abs(acc - cf);
    }
    return e;
  }
  Object.assign(root.LANG70, { chrF, ece });
})(typeof window !== "undefined" ? window : globalThis);

// ---------------------------------------------------------------- raw landmark preprocessing (= ml/preprocessing/normalization.py + quality gates)
(function (root) {
  const NK = 75, LS = 11, RS = 12, POSE = 33, HAND = 21;
  const median = (a) => { const s = [...a].sort((x, y) => x - y), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
  function maskOf(kp) { return kp.map((fr) => fr.map((p) => Math.abs(p[0]) + Math.abs(p[1]) + Math.abs(p[2]) > 0)); }
  function interpolateMissing(kp, mask) {
    const T = kp.length, out = kp.map((fr) => fr.map((p) => [...p]));
    for (let j = 0; j < NK; j++) {
      const pres = []; for (let t = 0; t < T; t++) if (mask[t][j]) pres.push(t);
      if (pres.length === T) continue;
      if (!pres.length) { for (let t = 0; t < T; t++) out[t][j] = [0, 0, 0]; continue; }
      for (let t = 0; t < T; t++) {
        if (mask[t][j]) continue;
        for (let c = 0; c < 3; c++) {          // np.interp: clamp outside, linear inside
          if (t <= pres[0]) out[t][j][c] = kp[pres[0]][j][c];
          else if (t >= pres[pres.length - 1]) out[t][j][c] = kp[pres[pres.length - 1]][j][c];
          else { let k = 0; while (pres[k + 1] < t) k++; const a = pres[k], b = pres[k + 1]; out[t][j][c] = kp[a][j][c] + (kp[b][j][c] - kp[a][j][c]) * (t - a) / (b - a); }
        }
      }
    }
    return out;
  }
  function bodyReference(kp, mask) {
    const ok = []; for (let t = 0; t < kp.length; t++) if (mask[t][LS] && mask[t][RS]) ok.push(t);
    let centre, scale;
    if (ok.length) {
      centre = [0, 1, 2].map((c) => median(ok.map((t) => (kp[t][LS][c] + kp[t][RS][c]) / 2)));
      scale = median(ok.map((t) => Math.hypot(kp[t][LS][0] - kp[t][RS][0], kp[t][LS][1] - kp[t][RS][1])));
    } else {
      let pts = []; kp.forEach((fr, t) => fr.forEach((p, j) => { if (mask[t][j]) pts.push(p); }));
      if (!pts.length) pts = kp.flat();
      centre = [0, 1, 2].map((c) => pts.reduce((s, p) => s + p[c], 0) / pts.length);
      const xy = pts.flatMap((p) => [p[0], p[1]]), m = xy.reduce((s, v) => s + v, 0) / xy.length;
      scale = pts.length > 1 ? Math.sqrt(xy.reduce((s, v) => s + (v - m) ** 2, 0) / xy.length) * 2 : 1;
    }
    if (!isFinite(scale) || scale < 1e-6) scale = 1;
    return [centre, scale];
  }
  function resampleSeq(seq, n = 32) {
    const T = seq.length; if (T === n) return seq;
    return Array.from({ length: n }, (_, i) => { const s = (i * (T - 1)) / (n - 1), lo = Math.floor(s), hi = Math.min(lo + 1, T - 1), w = s - lo; return seq[lo].map((v, d) => (1 - w) * v + w * seq[hi][d]); });
  }
  function toFeatures(kp, mask = maskOf(kp), n = 32) {
    const filled = interpolateMissing(kp, mask), [c, s] = bodyReference(filled, mask);
    const seen = Array.from({ length: NK }, (_, j) => mask.some((fr) => fr[j]));
    const flat = filled.map((fr) => fr.flatMap((p, j) => (seen[j] ? p.map((v, k) => (v - c[k]) / s) : [0, 0, 0])));
    return resampleSeq(flat, n);
  }
  function handRate(mask) { return mask.filter((fr) => fr.slice(POSE, NK).some(Boolean)).length / (mask.length || 1); }
  function bodyRate(kp, mask) { return kp.filter((fr, t) => mask[t][LS] && mask[t][RS] && Math.hypot(fr[LS][0] - fr[RS][0], fr[LS][1] - fr[RS][1]) >= 0.02).length / (kp.length || 1); }
  Object.assign(root.LANG70, { toFeatures, maskOf, handRate, bodyRate, HAND });
})(typeof window !== "undefined" ? window : globalThis);
