import { useEffect, useState } from "react";
import { api } from "../api.js";
import { useAuth } from "../auth.jsx";
import Icon from "../components/Icon.jsx";
import { FEATURED_SIGNS } from "../signGuides.js";

const FEATURES = [
  ["#/live", "camera", "Live camera", "Sign in front of your webcam and see the recognised signs and sentence in real time.", true],
  ["#/search", "search", "Search videos", "Find any sign by word in five languages and watch how it is signed.", false],
  ["#/signs", "book", "Sign guide", "Animated step-by-step guides for everyday signs.", false],
  ["#/teach", "hand", "Teach & custom words", "Add your own words, record examples and train your model.", true],
  ["#/translate", "translate", "Translate", "Turn a sequence of signs into English, Hindi, Telugu, Tamil or Kannada.", false],
  ["#/recognize", "upload", "Upload a video", "Recognise the sign in a short video clip.", true],
];

export default function Home() {
  const { user } = useAuth();
  const [health, setHealth] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => { api.health().then(setHealth).catch((e) => setError(e.message)); }, []);
  const ready = FEATURED_SIGNS.filter((s) => s.inBaseModel).map((s) => s.title);

  return (
    <>
      <section className="hero">
        <div className="hero-text">
          <span className="eyebrow">Indian Sign Language · AI</span>
          <h1>Recognise, translate and search Indian Sign Language</h1>
          <p>Hand tracking runs in your browser, signs are recognised in real time, and every sign comes with a video
            guide. Add your own words and train the model on your signing.</p>
          <div className="row">
            <a className="button" href="#/live"><Icon name="camera" size={18} />Start live camera</a>
            {!user && <a className="button secondary" href="#/login">Create a free account</a>}
            {user && <a className="button secondary" href="#/signs">Open the sign guide</a>}
          </div>
        </div>
        <video className="hero-video" src={FEATURED_SIGNS.find((s) => s.gloss === "HELLO")?.video} autoPlay loop muted playsInline
          aria-label="Example: the sign for Hello" />
      </section>

      <div className="feature-grid">
        {FEATURES.map(([href, icon, title, text, login]) => (
          <a key={href} href={href} className="card feature">
            <span className="feature-icon"><Icon name={icon} size={22} /></span>
            <h2>{title}</h2>
            <p>{text}</p>
            {login && !user && <span className="muted small"><Icon name="shield" size={13} /> Sign in required</span>}
          </a>
        ))}
      </div>

      <div className="grid-2">
        <section className="card">
          <h2>Works without training</h2>
          <p className="muted">The built-in model already recognises these signs:</p>
          <div className="chips">{ready.map((t) => <span key={t} className="chip static">{t}</span>)}</div>
          <p className="muted small">Other guide signs and your own words become recognisable after you record them on Teach & custom words.</p>
        </section>
        <section className="card" aria-labelledby="status-title">
          <h2 id="status-title">System status</h2>
          {error && <p className="error" role="alert">Server not reachable: {error}</p>}
          {health && (
            <dl className="kv">
              <dt>Status</dt><dd><span className={`pill ${health.status === "ok" ? "ok-pill" : "warn-pill"}`}>{health.status}</span></dd>
              <dt>Model</dt><dd>{health.recognizer || "none — train a model first"}</dd>
              <dt>Signs in use</dt><dd>{health.active_signs}</dd>
              <dt>Video library</dt><dd>{health.search_library_clips} clips</dd>
              <dt>Translator</dt><dd>{health.translator}</dd>
            </dl>
          )}
        </section>
      </div>
      <p className="note">Trained and evaluated on the INCLUDE dataset and your own recordings. Indian Sign Language varies
        by region, so results represent the signers and signs in those datasets, not every ISL variety.</p>
    </>
  );
}
