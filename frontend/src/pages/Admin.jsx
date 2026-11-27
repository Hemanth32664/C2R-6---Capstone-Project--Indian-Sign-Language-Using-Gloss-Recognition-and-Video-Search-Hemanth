import { useEffect, useState } from "react";
import { api } from "../api.js";
import { RequireLogin, useAuth } from "../auth.jsx";

export function Review() {
  return (
    <>
      <div className="page-head">
        <h1>Review</h1>
        <p className="muted">Uploaded videos the model was unsure about. Accept, correct or reject each prediction.</p>
      </div>
      <RequireLogin admin feature="reviewing"><ReviewQueue /></RequireLogin>
    </>
  );
}

function ReviewQueue() {
  const { user } = useAuth();
  const [queue, setQueue] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => { api.reviewQueue().then(setQueue).catch((e) => setError(e.message)); }, []);

  async function act(p, action, corrected) {
    try {
      await api.submitReview(p.prediction_id, { action, reviewer: user.username, corrected_gloss: corrected || null });
      setQueue((q) => q.filter((x) => x.prediction_id !== p.prediction_id));
    } catch (e) {
      setError(e.message);
    }
  }

  async function exportCsv() {
    try {
      const url = URL.createObjectURL(await api.exportReviews());
      const a = Object.assign(document.createElement("a"), { href: url, download: "reviews.csv" });
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setError(e.message);
    }
  }

  return (
    <>
      <div className="toolbar">
        <span className="muted">Reviewing as <b>{user.username}</b> · {queue ? queue.length : "…"} waiting</span>
        <button className="secondary btn-sm" onClick={exportCsv}>Export corrections (CSV)</button>
      </div>
      {error && <p className="error" role="alert">{error}</p>}
      {queue && queue.length === 0 && (
        <section className="card empty"><h2>All caught up</h2><p className="muted">No predictions are waiting for review.</p></section>
      )}
      {queue?.map((p) => <ReviewItem key={p.prediction_id} p={p} onAct={act} />)}
    </>
  );
}

function ReviewItem({ p, onAct }) {
  const [corrected, setCorrected] = useState("");
  return (
    <article className="card">
      <div className="item-head">
        <h2>{p.gloss}</h2>
        <span className="pill">{Math.round(p.confidence * 100)}%{p.abstained ? " · unsure" : ""}</span>
      </div>
      <p className="meta">{new Date(p.created_at).toLocaleString()} · {p.model} · video stored: {p.has_video ? "yes" : "no"}</p>
      <p className="meta">Candidates: {p.top_k.map(([g, c]) => `${g} ${(c * 100).toFixed(0)}%`).join(", ")}</p>
      <div className="row">
        <button onClick={() => onAct(p, "accept")}>Accept</button>
        <input aria-label="Correct sign" placeholder="Correct sign" value={corrected} onChange={(e) => setCorrected(e.target.value.toUpperCase())} />
        <button onClick={() => onAct(p, "correct", corrected)} disabled={!corrected}>Save correction</button>
        <button className="secondary" onClick={() => onAct(p, "reject")}>Reject (not a sign)</button>
      </div>
    </article>
  );
}

export default function Admin() {
  return (
    <>
      <div className="page-head">
        <h1>Dashboard</h1>
        <p className="muted">Library, model quality, usage and API performance.</p>
      </div>
      <RequireLogin admin feature="the dashboard"><Dashboard /></RequireLogin>
    </>
  );
}

function Dashboard() {
  const [stats, setStats] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => { api.stats().then(setStats).catch((e) => setError(e.message)); }, []);
  if (error) return <p className="error" role="alert">{error}</p>;
  if (!stats) return <div className="card skeleton" aria-busy="true">Loading…</div>;
  const m = stats.model.test_metrics;
  return (
    <>
      <div className="stats">
        <Stat label="Library videos" value={stats.library.videos} />
        <Stat label="Signs in library" value={stats.library.glosses} />
        <Stat label="Predictions" value={stats.usage.predictions} sub={`${stats.usage.abstained} unsure`} />
        <Stat label="Avg inference" value={`${stats.usage.avg_inference_ms} ms`} />
        <Stat label="Searches" value={stats.usage.searches} />
        <Stat label="Pending reviews" value={stats.usage.pending_reviews} />
      </div>
      <div className="grid-2">
        <section className="card">
          <h2>Active model</h2>
          <p className="model-name">{stats.model.version} {stats.model.degraded && <span className="badge warn">fallback</span>}</p>
          {m?.top1_accuracy !== undefined && (
            <div className="metric-row">
              <Metric label="Top-1" value={`${(m.top1_accuracy * 100).toFixed(1)}%`} />
              <Metric label="Top-5" value={`${(m.top5_accuracy * 100).toFixed(1)}%`} />
              <Metric label="Macro-F1" value={m.macro_f1.toFixed(3)} />
              <Metric label="ECE" value={m.ece.toFixed(3)} />
            </div>
          )}
          <p className="meta">Available: {stats.model.available.join(", ")}</p>
          <p className="meta">Datasets: {stats.library.datasets.join(", ") || "–"}</p>
        </section>
        <section className="card">
          <h2>Most searched</h2>
          {stats.usage.top_searches.length === 0 ? <p className="muted">No searches yet.</p> : (
            <ol className="ranked">{stats.usage.top_searches.map((s) => <li key={s.query}><span>{s.query}</span><b>{s.count}</b></li>)}</ol>
          )}
        </section>
      </div>
      <section className="card table-card">
        <h2>API latency</h2>
        <div className="table-scroll">
          <table>
            <thead><tr><th>Endpoint</th><th>Requests</th><th>p50 ms</th><th>p95 ms</th><th>5xx</th></tr></thead>
            <tbody>
              {Object.entries(stats.telemetry).map(([route, t]) => (
                <tr key={route}><td><code>{route}</code></td><td>{t.requests}</td><td>{t.p50_ms}</td><td>{t.p95_ms}</td><td>{t.server_errors}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}

function Stat({ label, value, sub }) {
  return (
    <div className="card stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
      {sub && <div className="muted small">{sub}</div>}
    </div>
  );
}

function Metric({ label, value }) {
  return <div className="metric"><span>{label}</span><b>{value}</b></div>;
}
