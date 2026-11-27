import { useCallback, useEffect, useRef, useState } from "react";
import { api, LANGUAGES } from "../api.js";
import { RequireLogin, useAuth } from "../auth.jsx";
import Camera from "../components/Camera.jsx";
import ConsentGate, { saveConsent } from "../components/ConsentGate.jsx";
import Icon from "../components/Icon.jsx";
import { SignCard } from "../components/SignGuide.jsx";
import { FEATURED_SIGNS, featuredByGloss } from "../signGuides.js";

const RECORD_MS = 2500; // same length as a Live camera window
const MIN_SAMPLES = 5;

export default function Teach() {
  return (
    <>
      <div className="page-head">
        <h1>Teach &amp; custom words</h1>
        <p className="muted">Add your own words, record examples with the webcam, then train a model. Only body and hand
          points are stored — never video or your face.</p>
      </div>
      <RequireLogin feature="recording and custom words">
        <TeachInner />
      </RequireLogin>
    </>
  );
}

function TeachInner() {
  const [custom, setCustom] = useState([]);
  const [summary, setSummary] = useState(null);
  const [gloss, setGloss] = useState("HELLO");
  const refresh = useCallback(() => {
    api.customSigns().then(setCustom).catch(() => {});
    api.datasetSummary().then(setSummary).catch(() => {});
  }, []);
  useEffect(() => { refresh(); }, [refresh]);

  return (
    <>
      <ConsentGate>{(consent) => (
        <Recorder consent={consent} custom={custom} gloss={gloss} setGloss={setGloss} onSaved={refresh} />
      )}</ConsentGate>
      <div className="grid-2">
        <AddWord onAdded={(w) => { refresh(); setGloss(w.gloss); }}
          onRecord={(g) => { setGloss(g); window.scrollTo({ top: 0, behavior: "smooth" }); }} />
        <CustomList custom={custom} onChange={refresh} onRecord={(g) => { setGloss(g); window.scrollTo({ top: 0, behavior: "smooth" }); }} />
      </div>
      <Dataset summary={summary} custom={custom} onChange={refresh} />
      <Trainer summary={summary} />
    </>
  );
}

// ------------------------------------------------------------------------------------------ recording
function Recorder({ consent: initial, custom, gloss, setGloss, onSaved }) {
  const { user } = useAuth();
  const [consent, setConsent] = useState(initial);
  const [running, setRunning] = useState(false);
  const [phase, setPhase] = useState("idle"); // idle | countdown | recording
  const [count, setCount] = useState(0);
  const [msg, setMsg] = useState("");
  const [error, setError] = useState("");
  const frames = useRef(null);

  if (!consent.store_landmarks) {
    return (
      <section className="card">
        <h2>Allow storing body and hand points</h2>
        <p>Recording training examples needs your permission to <b>store body and hand landmarks</b> (no video, no face image).</p>
        <button onClick={async () => {
          try {
            const c = await api.createConsent({ purpose: "research", agreed: true, store_video: false, store_landmarks: true, allow_research_use: false });
            saveConsent(c); setConsent(c);
          } catch (e) { setError(e.message); }
        }}>I agree: store landmarks only</button>
        {error && <p className="error" role="alert">{error}</p>}
      </section>
    );
  }

  const onFrame = (kp) => { if (frames.current) frames.current.push(kp); };
  const customWord = custom.find((c) => c.gloss === gloss);
  const title = featuredByGloss[gloss]?.title || customWord?.english || gloss;

  async function record() {
    setError(""); setMsg("");
    setPhase("countdown");
    for (let i = 3; i > 0; i--) { setCount(i); await new Promise((r) => setTimeout(r, 700)); }
    frames.current = [];
    setPhase("recording");
    await new Promise((r) => setTimeout(r, RECORD_MS));
    const captured = frames.current;
    frames.current = null;
    setPhase("idle");
    if (captured.length < 12) { setError(`Only ${captured.length} frames captured; the camera may be too slow. Try again.`); return; }
    try {
      const r = await api.addSample({ consent_id: consent.consent_id, gloss, landmarks: captured.slice(0, 300) });
      setMsg(`Saved example ${r.count_for_gloss} of “${title}” (hands visible ${Math.round(r.hand_rate * 100)}%).`);
      onSaved();
    } catch (e) {
      setError(e.message);
    }
  }

  return (
    <section className="card live">
      <div className="section-head">
        <h2>Record examples</h2>
        <span className="muted small">Recording as <b>{user.username}</b></span>
      </div>
      <div className="live-grid">
        <div>
          <Camera running={running} onFrame={onFrame} />
          {phase === "countdown" && <p className="countdown" aria-live="assertive">Get ready… {count}</p>}
          {phase === "recording" && <p className="countdown rec" aria-live="assertive">● Recording — sign now</p>}
        </div>
        <div>
          <label htmlFor="gloss">Sign to record</label>
          <select id="gloss" value={gloss} onChange={(e) => setGloss(e.target.value)}>
            <optgroup label="Sign guide">
              {FEATURED_SIGNS.map((s) => <option key={s.gloss} value={s.gloss}>{s.title}</option>)}
            </optgroup>
            {custom.length > 0 && (
              <optgroup label="Custom words">
                {custom.map((c) => <option key={c.gloss} value={c.gloss}>{c.english} (custom)</option>)}
              </optgroup>
            )}
          </select>
          <p className="label">Quick pick</p>
          <div className="chips" role="group" aria-label="Signs">
            {FEATURED_SIGNS.slice(0, 8).map((s) => (
              <button key={s.gloss} type="button" className={gloss === s.gloss ? "chip active" : "chip"}
                aria-pressed={gloss === s.gloss} onClick={() => setGloss(s.gloss)}>{s.title}</button>
            ))}
            {custom.map((c) => (
              <button key={c.gloss} type="button" className={gloss === c.gloss ? "chip active custom" : "chip custom"}
                aria-pressed={gloss === c.gloss} onClick={() => setGloss(c.gloss)}>{c.english}</button>
            ))}
          </div>
          <div className="row">
            {!running ? <button onClick={() => setRunning(true)}><Icon name="camera" size={18} />Start camera</button>
              : <button onClick={record} disabled={phase !== "idle"}><span className="rec-dot" aria-hidden="true" />Record “{title}”</button>}
            {running && <button className="secondary" onClick={() => setRunning(false)}>Stop camera</button>}
          </div>
          {msg && <p className="ok" role="status">{msg}</p>}
          {error && <p className="error" role="alert">{error}</p>}
          <p className="note">Record each sign 10–15 times. Vary your position a little, keep both hands in view, and
            sign the same way every time. More people recording makes the model work for more signers.</p>
        </div>
      </div>
      {featuredByGloss[gloss] ? (
        <div className="teach-guide"><p className="label">How to sign it</p><SignCard sign={featuredByGloss[gloss]} compact /></div>
      ) : customWord && (
        <div className="teach-guide">
          <p className="label">Custom word</p>
          <p><b>{customWord.english}</b>{customWord.description && <> — {customWord.description}</>}</p>
          <p className="muted small">Added by {customWord.created_by}. Use the same movement every time you record it.</p>
        </div>
      )}
    </section>
  );
}

// ------------------------------------------------------------------------------------------ custom words
const POS = { noun: "Word / thing", verb: "Action", adj: "Description", greeting: "Phrase / greeting" };

function AddWord({ onAdded, onRecord }) {
  const empty = { english: "", pos: "noun", description: "", show_demo: false, hi: "", te: "", ta: "", kn: "" };
  const [form, setForm] = useState(empty);
  const [more, setMore] = useState(false);
  const [error, setError] = useState("");
  const [msg, setMsg] = useState("");
  const [existing, setExisting] = useState(null);
  const set = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.type === "checkbox" ? e.target.checked : e.target.value }));

  async function submit(e) {
    e.preventDefault();
    setError(""); setMsg(""); setExisting(null);
    try {
      const w = await api.addCustomSign({
        english: form.english, pos: form.pos, description: form.description, show_demo: form.show_demo,
        translations: { hi: form.hi, te: form.te, ta: form.ta, kn: form.kn },
      });
      setMsg(`“${w.english}” added. Now record it at least ${MIN_SAMPLES} times (10–15 is better).`);
      setForm(empty);
      onAdded(w);
    } catch (err) {
      const m = /'([A-Z0-9_]+)' is already a sign/.exec(err.message);
      if (m) setExisting(m[1]);   // the word exists: offer to record it instead of a misspelt copy
      else setError(err.message);
    }
  }

  return (
    <section className="card">
      <h2><Icon name="plus" size={18} /> Add a new word</h2>
      {existing && (
        <div className="warn-box" role="status">
          <b>{featuredByGloss[existing]?.title || existing}</b> is already a sign in the app — no need to add it.
          Record it directly so it trains under the same name.
          <div className="row"><button type="button" className="btn-sm" onClick={() => { onRecord(existing); setExisting(null); setForm(empty); }}>
            Record {featuredByGloss[existing]?.title || existing}</button></div>
        </div>
      )}
      <form className="form" onSubmit={submit}>
        <label htmlFor="w-en">Word or short phrase (English)</label>
        <input id="w-en" value={form.english} onChange={set("english")} placeholder="e.g. Teacher, See you later" required maxLength={60} />
        <label htmlFor="w-pos">Type</label>
        <select id="w-pos" value={form.pos} onChange={set("pos")}>
          {Object.entries(POS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
        <label htmlFor="w-desc">How it is signed <span className="muted">(optional)</span></label>
        <input id="w-desc" value={form.description} onChange={set("description")} maxLength={300} placeholder="e.g. Flat hand taps the chest twice" />
        <button type="button" className="link" onClick={() => setMore(!more)} aria-expanded={more}>
          {more ? "Hide translations" : "Add translations (Hindi, Telugu, Tamil, Kannada)"}
        </button>
        {more && (
          <div className="grid-2 tight">
            {Object.entries(LANGUAGES).filter(([c]) => c !== "en").map(([c, name]) => (
              <div key={c}><label htmlFor={`w-${c}`}>{name}</label><input id={`w-${c}`} lang={c} value={form[c]} onChange={set(c)} /></div>
            ))}
          </div>
        )}
        <label className="check">
          <input type="checkbox" checked={form.show_demo} onChange={set("show_demo")} />
          <span>Show my first recording as a stick-figure demo in Search (body and hand points only, no face)</span>
        </label>
        {error && <p className="error" role="alert">{error}</p>}
        {msg && <p className="ok" role="status">{msg}</p>}
        <button type="submit">Add word</button>
      </form>
    </section>
  );
}

function CustomList({ custom, onChange, onRecord }) {
  const { user, isAdmin } = useAuth();
  const [error, setError] = useState("");
  async function remove(c) {
    if (!window.confirm(`Remove the custom word “${c.english}”? Its recordings are kept but no longer used.`)) return;
    try { await api.deleteCustomSign(c.gloss); onChange(); } catch (e) { setError(e.message); }
  }
  return (
    <section className="card">
      <h2>Custom words <span className="count">{custom.length}</span></h2>
      {error && <p className="error" role="alert">{error}</p>}
      {custom.length === 0 ? (
        <p className="muted">No custom words yet. Add one on the left — it appears in Search, Translate and here.</p>
      ) : (
        <ul className="word-list">
          {custom.map((c) => (
            <li key={c.gloss}>
              <div>
                <b>{c.english}</b> <span className="muted small">{POS[c.pos] || c.pos} · by {c.created_by}</span>
                <div className="progress" aria-label={`${c.samples} of ${MIN_SAMPLES} examples`}>
                  <span style={{ width: `${Math.min(100, (c.samples / MIN_SAMPLES) * 100)}%` }} />
                </div>
                <span className="muted small">{c.samples} example{c.samples === 1 ? "" : "s"}{c.samples >= MIN_SAMPLES ? " · ready to train" : ` · ${MIN_SAMPLES - c.samples} more needed`}</span>
              </div>
              <div className="actions">
                <button className="btn-sm" onClick={() => onRecord(c.gloss)}>Record</button>
                {(isAdmin || c.created_by === user.username) && (
                  <button className="icon-btn danger" title="Remove word" aria-label={`Remove ${c.english}`} onClick={() => remove(c)}><Icon name="trash" size={18} /></button>
                )}
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

// ------------------------------------------------------------------------------------------ dataset + training
function Dataset({ summary, custom, onChange }) {
  const { isAdmin } = useAuth();
  if (!summary) return null;
  const entries = Object.entries(summary.glosses);
  const name = (g) => featuredByGloss[g]?.title || custom.find((c) => c.gloss === g)?.english || g;
  async function clear(g) {
    if (!window.confirm(`Delete all recorded examples of “${name(g)}”? This cannot be undone.`)) return;
    await api.deleteSamples(g).catch(() => {});
    onChange();
  }
  return (
    <section className="card table-card">
      <div className="section-head">
        <h2>Recorded examples</h2>
        <span className="muted small">{summary.samples} examples · {entries.length} signs · {summary.signers.length} signer(s)</span>
      </div>
      {entries.length === 0 ? <p className="muted">Nothing recorded yet.</p> : (
        <div className="table-scroll">
          <table>
            <thead><tr><th>Sign</th><th>Examples</th><th>Status</th>{isAdmin && <th aria-label="Actions" />}</tr></thead>
            <tbody>
              {entries.map(([g, n]) => (
                <tr key={g}>
                  <td>{name(g)} {custom.some((c) => c.gloss === g) && <span className="pill">custom</span>}</td>
                  <td>{n}</td>
                  <td>{n >= MIN_SAMPLES ? <span className="pill ok-pill">ready</span> : <span className="pill warn-pill">{MIN_SAMPLES - n} more</span>}</td>
                  {isAdmin && <td className="actions"><button className="btn-sm secondary" onClick={() => clear(g)}>Delete examples</button></td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

function Trainer({ summary }) {
  const { isAdmin } = useAuth();
  const canFinetune = summary?.finetune_available;
  const [model, setModel] = useState("finetune");
  const [status, setStatus] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => { if (summary && !summary.finetune_available) setModel("transformer"); }, [summary]);
  useEffect(() => { api.trainStatus().then(setStatus).catch(() => {}); }, []);
  useEffect(() => {
    if (status?.state !== "running") return undefined;
    const t = setInterval(() => api.trainStatus().then(setStatus).catch(() => {}), 1500);
    return () => clearInterval(t);
  }, [status?.state]);

  async function train() {
    setError("");
    try {
      await api.train({ model, epochs: model === "logreg" ? 1 : 80 });
      setStatus({ state: "running", progress: { stage: "Starting", pct: 0 } });
    } catch (e) {
      setError(e.message);
    }
  }

  const ready = model === "finetune" ? summary?.ready_to_finetune : summary?.ready_to_train;
  const pct = (v) => `${Math.round(v * 100)}%`;
  return (
    <section className="card">
      <h2>Train the model</h2>
      {!isAdmin ? (
        <p className="muted">An administrator trains the model once enough examples are recorded. Ask an admin to press Train.</p>
      ) : (
        <>
          <p className="muted">
            {model === "finetune"
              ? <>Starts from the webcam model trained on 1,764 INCLUDE videos and teaches it your recordings. It keeps
                  recognising the INCLUDE signs, and each recording is expanded into many varied copies (off-centre,
                  hands briefly lost, faster/slower). Takes a few minutes.</>
              : <>Trains only on your recordings. The new model replaces the current one, so record every sign you want
                  recognised.</>}
          </p>
          <div className="row">
            <label htmlFor="model" className="inline-label">Model</label>
            <select id="model" value={model} onChange={(e) => setModel(e.target.value)}>
              {canFinetune && <option value="finetune">Best accuracy — fine-tune on INCLUDE + your recordings (recommended)</option>}
              <option value="transformer">Your recordings only — Pose Transformer</option>
              <option value="logreg">Your recordings only — fast baseline (seconds)</option>
            </select>
            <button onClick={train} disabled={!ready || status?.state === "running"}>
              {status?.state === "running" ? "Training…" : "Train"}
            </button>
          </div>
          {!ready && <p className="meta">{model === "finetune"
            ? `Record at least one sign ${MIN_SAMPLES} times (10–15 is better) to enable training.`
            : `Record at least 2 signs with ${MIN_SAMPLES} examples each to enable training.`}</p>}
        </>
      )}
      {error && <p className="error" role="alert">{error}</p>}
      {status?.state === "running" && (
        <div role="status" className="train-progress">
          <p className="meta">{status.progress?.stage || `Training ${status.model}`}…</p>
          <div className="progress wide"><span style={{ width: `${status.progress?.pct ?? 5}%` }} /></div>
        </div>
      )}
      {status?.state === "done" && status.metrics && (
        <div className="ok-box" role="status">
          <p><b>Training finished — the new model is active.</b> Try it on <a href="#/live">Live camera</a>.</p>
          <p>Accuracy on your recordings held out from training: <b>{pct(status.metrics.top1_accuracy)}</b>
            {" "}({status.metrics.n} recordings, same signer)
            {status.include_top1 !== undefined && <> · INCLUDE test videos: <b>{pct(status.include_top1)}</b></>}</p>
          {status.per_sign && (
            <div className="chips">{Object.entries(status.per_sign).map(([g, a]) => (
              <span key={g} className={`chip static${a < 0.67 ? " low" : ""}`}>{g}: {pct(a)}</span>
            ))}</div>
          )}
          {status.left_out && Object.keys(status.left_out).length > 0 && (
            <p className="muted small">Left out INCLUDE signs that look like yours (so they cannot block them):{" "}
              {Object.entries(status.left_out).map(([c, why]) => `${c} ≈ ${why}`).join(", ")}.</p>
          )}
          {status.per_sign && Object.values(status.per_sign).some((a) => a < 0.67) && (
            <p className="muted small">Signs below 67%: record 5–10 more examples of them, signing the same way each time, then train again.</p>
          )}
        </div>
      )}
      {status?.state === "failed" && <p className="error" role="alert">Training failed: {status.error}</p>}
    </section>
  );
}
