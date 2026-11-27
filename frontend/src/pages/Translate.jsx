import { useEffect, useState } from "react";
import { api, LANGUAGES } from "../api.js";

export default function Translate() {
  const [text, setText] = useState("HELLO HOW_ARE_YOU");
  const [lang, setLang] = useState("en");
  const [result, setResult] = useState(null);
  const [glosses, setGlosses] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => {
    api.glosses().then(setGlosses).catch(() => setGlosses([]));
  }, []);

  async function run(e) {
    e?.preventDefault();
    setError("");
    try {
      const seq = text.trim().split(/[\s,]+/).filter(Boolean);
      setResult(await api.translate(seq, lang));
    } catch (err) {
      setError(err.message);
      setResult(null);
    }
  }

  return (
    <>
      <div className="page-head"><h1>Translate</h1><p className="muted">Turn a sequence of signs into an English sentence or words in four Indian languages.</p></div>
      <form className="card" onSubmit={run}>
        <label htmlFor="gloss-input" className="big-label">Gloss sequence (ISL word order)</label>
        <input id="gloss-input" value={text} onChange={(e) => setText(e.target.value.toUpperCase())} list="gloss-list" />
        <datalist id="gloss-list">{glosses.map((g) => <option key={g.gloss} value={g.gloss} />)}</datalist>
        <p className="label">Add a sign</p>
        <div className="chips" role="group" aria-label="Sign-guide signs">
          {glosses.map((g) => (
            <button key={g.gloss} type="button" className="chip"
              onClick={() => setText((t) => `${t.trim()} ${g.gloss}`.trim())}>{g.english}</button>
          ))}
          <button type="button" className="chip" onClick={() => setText("")}>Clear</button>
        </div>
        <label htmlFor="lang">Target language</label>
        <select id="lang" value={lang} onChange={(e) => setLang(e.target.value)}>
          {Object.entries(LANGUAGES).map(([c, n]) => <option key={c} value={c}>{n}</option>)}
        </select>
        <button type="submit">Translate</button>
        <p className="muted">Examples: HELLO HOW_ARE_YOU · NAMASTE WHAT_ARE_YOU_DOING · SORRY THANK_YOU · GOOD_MORNING WHAT_ARE_YOU_DOING</p>
      </form>
      {error && <p className="error" role="alert">{error}</p>}
      {result && (
        <section className="card" aria-live="polite">
          <h2>Translation</h2>
          <p className="translation" lang={result.target_language}>{result.translation}</p>
          <p className="meta">Method: {result.method}</p>
          {result.not_in_guide?.length > 0 && (
            <p className="warning">Left out (not in the Sign guide): {result.not_in_guide.join(", ")}</p>
          )}
          {result.unknown_glosses?.length > 0 && (
            <p className="warning">Not in dictionary (shown as-is): {result.unknown_glosses.join(", ")}</p>
          )}
          <p className="note">ISL has its own grammar; a gloss sequence is not an English sentence. This baseline
            reorders words with simple rules. A trained sequence-to-sequence model is used when available.</p>
        </section>
      )}
    </>
  );
}
