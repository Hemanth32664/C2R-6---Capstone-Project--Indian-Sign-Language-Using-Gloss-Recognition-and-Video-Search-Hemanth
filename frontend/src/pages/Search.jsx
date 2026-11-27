import { useEffect, useState } from "react";
import { api } from "../api.js";
import { useAuth } from "../auth.jsx";
import ClipPlayer from "../components/ClipPlayer.jsx";
import { loadConsent } from "../components/ConsentGate.jsx";
import Icon from "../components/Icon.jsx";
import SkeletonPlayer from "../components/SkeletonPlayer.jsx";
import { featuredByGloss } from "../signGuides.js";

const SUGGESTIONS = ["hello", "thank you", "water", "good morning", "sorry", "how are you"];

export default function Search() {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("hybrid");
  const [data, setData] = useState(null);
  const [custom, setCustom] = useState({});
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    api.customSigns().then((list) => setCustom(Object.fromEntries(list.map((c) => [c.gloss, c])))).catch(() => {});
  }, []);

  async function run(e, q = query) {
    e?.preventDefault();
    if (!q.trim()) return;
    setQuery(q);
    setBusy(true);
    setError("");
    try {
      setData(await api.search(q, mode));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <div className="page-head">
        <h1>Search ISL videos</h1>
        <p className="muted">Find a sign by English, Hindi, Telugu, Tamil or Kannada words and watch how it is signed.</p>
      </div>
      <form className="card search-form" onSubmit={run} role="search">
        <div className="search-bar">
          <Icon name="search" />
          <input id="q" aria-label="Search for a sign" value={query} onChange={(e) => setQuery(e.target.value)}
            placeholder="Search a word or phrase…" />
          <select aria-label="Search mode" value={mode} onChange={(e) => setMode(e.target.value)}>
            <option value="hybrid">Best match</option>
            <option value="keyword">Exact words</option>
            <option value="semantic">Similar meaning</option>
          </select>
          <button type="submit" disabled={busy}>{busy ? "Searching…" : "Search"}</button>
        </div>
        <div className="chips">
          <span className="muted small">Try:</span>
          {SUGGESTIONS.map((s) => <button key={s} type="button" className="chip" onClick={() => run(null, s)}>{s}</button>)}
        </div>
      </form>
      {error && <p className="error" role="alert">{error}</p>}
      {data && (
        <section aria-live="polite">
          <p className="meta">{data.results.length} sign{data.results.length === 1 ? "" : "s"} found · {data.latency_ms} ms</p>
          {data.results.length === 0 && (
            <section className="card empty"><h2>No matching signs</h2><p className="muted">Try another word, or see all signs in the <a href="#/signs">Sign guide</a>.</p></section>
          )}
          {data.results.map((r) => <Result key={r.gloss} r={r} custom={custom[r.gloss]} />)}
        </section>
      )}
      <VideoQuery />
    </>
  );
}

function Result({ r, custom }) {
  const guide = featuredByGloss[r.gloss];
  const title = guide?.title || custom?.english || r.english;
  const media = [];
  if (guide) media.push(<GuideAnimation key="guide" guide={guide} />);
  r.clips.forEach((c) => media.push(<ClipPlayer key={c.segment_id} clip={c} label={title} />));
  if (!r.clips.length && custom?.show_demo) media.push(<SkeletonPlayer key="demo" gloss={r.gloss} label={title} />);
  return (
    <article className="card hit">
      <div className="item-head">
        <div>
          <h2>{title}</h2>
          <p className="muted small">
            {r.gloss}{custom && <> · custom word by {custom.created_by}</>}{r.n_videos > 0 && <> · {r.n_videos} library video{r.n_videos === 1 ? "" : "s"}</>}
          </p>
        </div>
        <span className="pill" title="Match score">{Math.round(r.score * 100)}% match</span>
      </div>
      {media.length > 0 ? <div className="media-grid">{media}</div> : (
        <p className="muted">No video for this sign yet{custom ? " — the creator has not shared a demonstration." : "."}</p>
      )}
      {(guide || custom?.description) && (
        <details className="how">
          <summary>How to sign it</summary>
          {guide ? <ol>{guide.steps.map((s) => <li key={s}>{s}</li>)}</ol> : <p>{custom.description}</p>}
        </details>
      )}
    </article>
  );
}

function GuideAnimation({ guide }) {
  return (
    <figure className="clip">
      <video src={guide.video} autoPlay loop muted playsInline aria-label={`Animated guide: ${guide.title}`} />
      <figcaption><span>{guide.inBaseModel ? "Sign guide (real video)" : "Sign guide (animation)"}</span><a href="#/signs">Guide</a></figcaption>
    </figure>
  );
}

function VideoQuery() {
  const { user } = useAuth();
  const [results, setResults] = useState(null);
  const [warning, setWarning] = useState("");
  const [error, setError] = useState("");
  const consent = loadConsent();

  async function choose(e) {
    const f = e.target.files?.[0];
    if (!f) return;
    setError("");
    try {
      const data = await api.searchVideo(f, consent.consent_id);
      setWarning(data.warning || "");
      setResults(data.results);
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <section className="card">
      <h2>Search by video</h2>
      <p className="muted">Upload a short clip of a sign to find library videos that look similar.</p>
      {!user ? (
        <p className="muted"><a href="#/login?next=/search">Sign in</a> to search with a video.</p>
      ) : !consent ? (
        <p className="muted">Give consent on the <a href="#/recognize">Upload a video</a> page first.</p>
      ) : (
        <label className="file-drop">
          <Icon name="upload" />
          <span>Choose a video file</span>
          <input id="qvid" type="file" accept="video/*" onChange={choose} />
        </label>
      )}
      {error && <p className="error" role="alert">{error}</p>}
      {warning && <p className="warning" role="status">{warning}</p>}
      {results && (
        <div className="media-grid">
          {results.map((r) => (
            <div key={r.segment_id}>
              <ClipPlayer clip={r} label={r.gloss} />
              <p className="small"><b>{featuredByGloss[r.gloss]?.title || r.gloss}</b> · similarity {Math.round(r.score * 100)}%</p>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
