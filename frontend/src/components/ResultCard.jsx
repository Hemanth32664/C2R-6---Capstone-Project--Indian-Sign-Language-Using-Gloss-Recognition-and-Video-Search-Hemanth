import { LANGUAGES, confidenceLevel } from "../api.js";

// Shows a recognition result. An abstained result is never shown as the answer.
export default function ResultCard({ result }) {
  if (!result) return null;
  const pct = Math.round(result.confidence * 100);
  return (
    <section className="card result" aria-live="polite" aria-labelledby="result-title">
      <h2 id="result-title">Result</h2>
      {result.abstained ? (
        <p className="warning" role="status">
          {result.message || "Not confident enough to give an answer."} Best guess was{" "}
          <b>{result.gloss}</b> ({pct}%), shown only for review.
        </p>
      ) : (
        <p className="gloss">
          <span className="label">Gloss</span> <strong>{result.display_gloss}</strong>
        </p>
      )}
      <div className="confidence" aria-label={result.abstained ? `Raw model score ${pct} percent, not trusted` : `Confidence ${pct} percent, ${confidenceLevel(result.confidence)}`}>
        <span>{result.abstained ? `Raw model score: ${pct}% (not trusted for this input)` : `Confidence: ${pct}% (${confidenceLevel(result.confidence)})`}</span>
        <div className="bar" aria-hidden="true"><div style={{ width: `${pct}%` }} /></div>
      </div>
      {!result.abstained && result.translations && (
        <table className="translations">
          <caption>Translations</caption>
          <tbody>
            {Object.entries(LANGUAGES).map(([code, name]) => (
              <tr key={code}><th scope="row">{name}</th><td lang={code}>{result.translations[code]}</td></tr>
            ))}
          </tbody>
        </table>
      )}
      <details>
        <summary>Top-{result.top_k.length} candidates</summary>
        <ol>
          {result.top_k.map(([g, p]) => (
            <li key={g}>{g} — {(p * 100).toFixed(1)}%</li>
          ))}
        </ol>
      </details>
      <p className="meta">
        Model {result.model}
        {result.hand_detection_rate !== undefined && <> · hands visible in {Math.round(result.hand_detection_rate * 100)}% of frames</>}
        {result.latency_ms !== undefined && <> · {result.latency_ms} ms</>}
        {result.degraded_mode && <span className="badge warn"> degraded mode (fallback model)</span>}
      </p>
    </section>
  );
}
