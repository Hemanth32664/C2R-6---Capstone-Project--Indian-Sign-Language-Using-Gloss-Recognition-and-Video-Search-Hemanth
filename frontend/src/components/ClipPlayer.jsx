import { useEffect, useRef, useState } from "react";

// A library clip as a small looping preview that plays only while it is on screen.
// The preview (≈0.3 MB) is made by the server from the original (≈20 MB); "Full quality" opens the original.
export default function ClipPlayer({ clip, label }) {
  const ref = useRef(null);
  const [failed, setFailed] = useState(false);
  const src = clip.preview_url || clip.clip_url;

  useEffect(() => {
    const v = ref.current;
    if (!v || typeof IntersectionObserver === "undefined") return undefined;
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const io = new IntersectionObserver(([e]) => {
      if (e.isIntersecting && !reduce) v.play().catch(() => {});
      else v.pause();
    }, { threshold: 0.25 });
    io.observe(v);
    return () => io.disconnect();
  }, [src]);

  return (
    <figure className="clip">
      {failed ? (
        <div className="clip-missing">No playable video for this entry</div>
      ) : (
        <video ref={ref} src={src} muted loop playsInline preload="metadata" onError={() => setFailed(true)}
          aria-label={`Sign video: ${label}`} />
      )}
      <figcaption>
        <span>{clip.dataset || "Library"}{clip.signer_id ? ` · signer ${clip.signer_id}` : ""}</span>
        {!failed && <a href={clip.clip_url} target="_blank" rel="noreferrer">Full quality</a>}
      </figcaption>
    </figure>
  );
}
