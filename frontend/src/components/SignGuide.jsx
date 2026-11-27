import { FEATURED_SIGNS, SIGN_GROUPS } from "../signGuides.js";

// Looping, muted animation. Respects "reduce motion": then it shows the first frame with controls instead.
function SignAnimation({ sign }) {
  const reduce = typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  return (
    <video className="sign-anim" src={sign.video} autoPlay={!reduce} loop muted playsInline controls={reduce}
      preload="metadata" aria-label={`Animation of the sign ${sign.title}: ${sign.steps.join(" ")}`} />
  );
}

// One sign: animation + numbered steps (+ 3-step pictures when available).
export function SignCard({ sign, compact = false }) {
  return (
    <article className={`sign-card${compact ? " compact" : ""}`}>
      <h3>
        {sign.title} <span className="meta">({sign.gloss})</span>
        {sign.inBaseModel && <span className="badge" title="Recognised by the INCLUDE model without training">works now</span>}
      </h3>
      <SignAnimation sign={sign} />
      <ol>
        {sign.steps.map((s) => <li key={s}>{s}</li>)}
      </ol>
      {sign.image && !compact && (
        <details>
          <summary>Step pictures</summary>
          <img src={sign.image} alt={`${sign.title} in three steps`} loading="lazy" />
        </details>
      )}
      {!compact && (
        <p className="meta">
          {sign.source} ·{" "}
          {sign.inBaseModel
            ? "already known by the INCLUDE model"
            : "record it on Teach signs to make it recognisable"}
        </p>
      )}
    </article>
  );
}

// All featured signs, grouped (simple ones first).
export default function SignGuide({ compact = false }) {
  return SIGN_GROUPS.map((g) => (
    <section key={g.id} aria-labelledby={`grp-${g.id}`}>
      <h2 id={`grp-${g.id}`} className="sign-group">{g.title}</h2>
      <div className="sign-grid">
        {FEATURED_SIGNS.filter((s) => s.group === g.id).map((s) => <SignCard key={s.gloss} sign={s} compact={compact} />)}
      </div>
    </section>
  ));
}
