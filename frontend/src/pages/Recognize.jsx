import { useState } from "react";
import { api } from "../api.js";
import { RequireLogin } from "../auth.jsx";
import ConsentGate from "../components/ConsentGate.jsx";
import ResultCard from "../components/ResultCard.jsx";

export default function Recognize() {
  return (
    <>
      <div className="page-head">
        <h1>Upload a video</h1>
        <p className="muted">Upload a short clip of one sign and get the recognised sign with translations.</p>
      </div>
      <RequireLogin feature="video recognition">
        <ConsentGate>{(consent) => <Uploader consent={consent} />}</ConsentGate>
      </RequireLogin>
    </>
  );
}

function Uploader({ consent }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  function choose(e) {
    const f = e.target.files?.[0];
    setResult(null);
    setError("");
    setFile(f || null);
    setPreview(f ? URL.createObjectURL(f) : "");
  }

  async function run() {
    if (!file) return;
    setBusy(true);
    setError("");
    try {
      setResult(await api.recognize(file, consent.consent_id));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <section className="card">
        <label htmlFor="video-file" className="file-drop">
          <span className="big-label">Choose a video of one sign</span>
          <span className="muted small">MP4, MOV, WebM · up to 20 seconds</span>
          <input id="video-file" type="file" accept="video/*" onChange={choose} />
        </label>
        {preview && <video className="preview" src={preview} controls muted aria-label="Preview of your video" />}
        <p>
          <button onClick={run} disabled={!file || busy}>{busy ? "Recognizing…" : "Recognize"}</button>
        </p>
        <p className="muted">Tips: keep both hands and upper body in view, good light, plain background.</p>
        {error && <p className="error" role="alert">{error}</p>}
      </section>
      <ResultCard result={result} />
    </>
  );
}
