import { useEffect, useState } from "react";
import { api } from "../api.js";

const KEY = "lang70.consent";

export function loadConsent() {
  try {
    return JSON.parse(sessionStorage.getItem(KEY) || "null");
  } catch {
    return null;
  }
}

export function saveConsent(c) {
  try {
    sessionStorage.setItem(KEY, JSON.stringify(c));
  } catch {
    /* storage unavailable: consent stays in memory for this page */
  }
}

// Nothing is uploaded until the user has explicitly agreed (negative test NT-3).
export default function ConsentGate({ children }) {
  const [consent, setConsent] = useState(loadConsent);
  const [text, setText] = useState("");
  const [form, setForm] = useState({ store_video: false, store_landmarks: false, allow_research_use: false });
  const [agreed, setAgreed] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.consentText().then((t) => setText(t.text)).catch(() => setText(""));
  }, []);

  async function submit(e) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      const c = await api.createConsent({ purpose: "recognition", agreed, ...form });
      saveConsent(c);
      setConsent(c);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function withdraw() {
    if (!consent) return;
    try {
      const r = await api.withdrawConsent(consent.consent_id);
      alertLive(`Consent withdrawn. Deleted ${r.deleted_files} file(s) and ${r.deleted_predictions} result(s).`);
    } catch (err) {
      alertLive(err.message);
    }
    sessionStorage.removeItem(KEY);
    setConsent(null);
  }

  if (consent) {
    return (
      <>
        <p className="consent-bar">
          Consent given · video stored: <b>{consent.store_video ? "yes" : "no"}</b> · landmarks stored:{" "}
          <b>{consent.store_landmarks ? "yes" : "no"}</b>{" "}
          <button className="link" onClick={withdraw}>Withdraw consent and delete my data</button>
        </p>
        {children(consent)}
      </>
    );
  }

  const toggle = (k) => setForm((f) => ({ ...f, [k]: !f[k] }));
  return (
    <form className="card consent" onSubmit={submit} aria-labelledby="consent-title">
      <h2 id="consent-title">Before you upload</h2>
      <p>{text || "Your video is processed only to recognise signs and is deleted afterwards unless you choose otherwise."}</p>
      <fieldset>
        <legend>Optional storage (all off by default)</legend>
        <label><input type="checkbox" checked={form.store_video} onChange={() => toggle("store_video")} /> Keep my video for reviewer checking</label>
        <label><input type="checkbox" checked={form.store_landmarks} onChange={() => toggle("store_landmarks")} /> Keep only body/hand landmarks (no face image)</label>
        <label><input type="checkbox" checked={form.allow_research_use} onChange={() => toggle("allow_research_use")} /> Allow anonymised research use</label>
      </fieldset>
      <label className="agree">
        <input type="checkbox" checked={agreed} onChange={() => setAgreed(!agreed)} required /> I have read this and agree
      </label>
      {error && <p role="alert" className="error">{error}</p>}
      <button type="submit" disabled={!agreed || busy}>{busy ? "Saving…" : "Continue"}</button>
    </form>
  );
}

function alertLive(msg) {
  const el = document.getElementById("live-region");
  if (el) el.textContent = msg;
}
