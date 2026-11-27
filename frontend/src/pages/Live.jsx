import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import Camera from "../components/Camera.jsx";
import { RequireLogin } from "../auth.jsx";
import { handsVisible } from "../mediapipe.js";
import ConsentGate from "../components/ConsentGate.jsx";
import SignGuide from "../components/SignGuide.jsx";
import { FEATURED_SIGNS } from "../signGuides.js";

// Each recognition window covers the last 2.5 s. Measured on INCLUDE test videos: 1.5 s windows recognised
// 27/30 signs (73% of windows right), 2.5 s windows 30/30 (95%). Time-based, so it works at any camera fps.
const WINDOW_MS = 2500;
const MIN_WINDOW_MS = 1500;
const MAX_FRAMES = 300;   // server limit per window
const HANDS_MIN = 0.3;    // share of frames with a hand in view before a window is worth recognising
const EVERY_MS = 700;   // how often a window is sent

export default function Live() {
  return (
    <>
      <div className="page-head">
        <h1>Live camera</h1>
        <p className="muted">Sign in front of your webcam. Hand tracking runs in your browser; only body and hand points are sent.</p>
      </div>
      <RequireLogin feature="the live camera">
        <ConsentGate>{(consent) => <LiveRecognizer consent={consent} />}</ConsentGate>
      </RequireLogin>
      <details className="card">
        <summary><b>Signs to try</b> — animated guides for Yes, No, Thank you, Hello, Namaste, How are you? and more</summary>
        <p className="meta">Full instructions on the <a href="#/signs">Sign guide</a> page.</p>
        <SignGuide compact />
      </details>
    </>
  );
}

function LiveRecognizer({ consent }) {
  const [running, setRunning] = useState(false);
  const [smoothed, setSmoothed] = useState(null);
  const [last, setLast] = useState(null);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState("");
  const [idle, setIdle] = useState(false);
  const lastAdded = useRef(null);
  const idleRef = useRef(false);
  const buffer = useRef([]);
  const busy = useRef(false);
  const sessionId = useRef(crypto.randomUUID?.() || String(Date.now()));
  const [model, setModel] = useState(null);
  const [trainedOn, setTrainedOn] = useState([]);
  useEffect(() => {
    api.health().then((h) => { setModel(h.recognizer || ""); setTrainedOn(h.trained_on || []); }).catch(() => setModel(""));
  }, []);
  const personal = model && model.includes("personal");
  const practice = !model || trainedOn.length === 0 || trainedOn.some((d) => d.toUpperCase() === "SYNTHETIC");

  useEffect(() => {
    if (!running) return undefined;
    buffer.current = [];
    const timer = setInterval(async () => {
      const now = performance.now();
      buffer.current = buffer.current.filter((f) => now - f.t <= WINDOW_MS);
      const win = buffer.current;
      if (busy.current || win.length < 12 || now - win[0].t < MIN_WINDOW_MS) return;
      // hands down / out of view: nothing to recognise. Don't send it, and start a fresh smoothing session so
      // the next sign (even the same word again) is judged on its own.
      if (win.filter((f) => handsVisible(f.kp)).length / win.length < HANDS_MIN) {
        if (!idleRef.current) {
          sessionId.current = crypto.randomUUID?.() || String(Date.now());
          lastAdded.current = null;
          setSmoothed(null);
          setLast(null);
        }
        idleRef.current = true;
        setIdle(true);
        return;
      }
      idleRef.current = false;
      setIdle(false);
      busy.current = true;
      try {
        const r = await api.recognizeLandmarks(consent.consent_id, win.slice(-MAX_FRAMES).map((f) => f.kp), sessionId.current);
        setLast(r.window_result);
        setSmoothed(r.smoothed);
        setError("");
        if (r.smoothed.stable && r.smoothed.gloss && r.smoothed.gloss !== lastAdded.current) {
          lastAdded.current = r.smoothed.gloss;
          setHistory((h) => [...h, r.smoothed.gloss].slice(-12));
        }
      } catch (e) {
        setError(e.message);
      } finally {
        busy.current = false;
      }
    }, EVERY_MS);
    return () => clearInterval(timer);
  }, [running, consent.consent_id]);

  const onFrame = (kp) => {
    buffer.current.push({ t: performance.now(), kp });
    if (buffer.current.length > MAX_FRAMES * 2) buffer.current.splice(0, buffer.current.length - MAX_FRAMES * 2);
  };

  return (
    <section className="card live">
      {model !== null && !personal && !practice && (
        <p className="meta" role="status">
          Model: {model}, trained on {trainedOn.join(", ")}. <b>Works now without training:</b>{" "}
          {FEATURED_SIGNS.filter((s) => s.inBaseModel).map((s) => s.title).join(", ")}. It was trained on other
          signers: stand back so your head, shoulders and both hands are in view. For the other Sign-guide signs, record
          them on <a href="#/teach">Teach signs</a> and train.
        </p>
      )}
      {model !== null && !personal && practice && (
        <p className="warn-box" role="status">
          The active model ({model || "none"}) was trained on practice data, not on real signers, so it will not
          recognise your real signs. Go to <a href="#/teach">Teach signs</a>, record 8–15 samples of at least 2 signs,
          press Train, then come back here.
        </p>
      )}
      {personal && <p className="meta">Using your personal model: {model}</p>}
      <div className="live-grid">
        <div>
          <Camera running={running} onFrame={onFrame} />
          <p className="row">
            {!running ? <button onClick={() => setRunning(true)}>Start camera</button>
              : <button onClick={() => setRunning(false)}>Stop</button>}
            {history.length > 0 && <button className="secondary" onClick={() => setHistory([])}>Clear sentence</button>}
          </p>
        </div>
        <div aria-live="polite" className="live-out">
          <p className="gloss"><span className="label">Recognised sign</span>
            <strong>{smoothed?.gloss && smoothed.stable ? smoothed.gloss : "…"}</strong></p>
          {smoothed?.gloss && <p className="meta">{smoothed.votes}/{smoothed.window} recent windows agree{smoothed.stable ? "" : " — not enough to show a sign"}</p>}
          {running && idle && <p className="meta waiting" role="status">✋ Waiting for you to sign — raise your hands into view.</p>}
          {!idle && smoothed && !smoothed.gloss && <p className="meta">Watching… sign clearly with both hands and shoulders in view.</p>}
          {last && <p className="meta">Last window: {last.abstained ? (last.message || "not confident") : `${last.gloss} (${Math.round(last.confidence * 100)}%)`}</p>}
          {last && <WindowChecks r={last} />}
          {history.length > 0 && (
            <>
              <p className="label">Signed so far</p>
              <p className="translation">{history.join(" ")}</p>
              <TranslateLine glosses={history} />
            </>
          )}
          {error && <p className="error" role="alert">{error}</p>}
        </div>
      </div>
      <p className="note">Hand and body tracking runs in your browser; only the 75 landmark points per frame are sent to
        the server, never the video. Each window is classified and the answer is smoothed over the last 5 windows.</p>
    </section>
  );
}

// Why a window was (not) accepted: the three checks the server applies, so the signer can fix the cause.
function WindowChecks({ r }) {
  const pct = (v) => (v === undefined || v === null ? "–" : `${Math.round(v * 100)}%`);
  const checks = [
    ["Hands visible", r.hand_detection_rate, 0.3],
    ["Shoulders visible", r.body_visibility_rate, 0.3],
    ["Looks like a guide sign", r.active_mass, 0.3],
    ["Confidence", r.confidence, 0.5],
  ].filter(([, v]) => v !== undefined && v !== null);
  return (
    <ul className="checks" aria-label="Checks for the last window">
      {checks.map(([name, v, min]) => (
        <li key={name} className={v >= min ? "ok" : "warn"}>{v >= min ? "✓" : "✗"} {name}: {pct(v)} <span className="muted">(needs {pct(min)})</span></li>
      ))}
    </ul>
  );
}

function TranslateLine({ glosses }) {
  const [text, setText] = useState("");
  useEffect(() => {
    api.translate(glosses, "en").then((r) => setText(r.translation)).catch(() => setText(""));
  }, [glosses]);
  return text ? <p className="meta">English: <b>{text}</b></p> : null;
}
