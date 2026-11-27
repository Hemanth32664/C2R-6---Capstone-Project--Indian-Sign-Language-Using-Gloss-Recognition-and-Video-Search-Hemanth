import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { drawSkeleton } from "../mediapipe.js";

// Replays a recorded custom word as a stick figure (body + hand points only, no image, no face).
export default function SkeletonPlayer({ gloss, label }) {
  const canvas = useRef(null);
  const [demo, setDemo] = useState(null);
  const [missing, setMissing] = useState(false);

  useEffect(() => {
    let alive = true;
    api.customSignDemo(gloss).then((d) => alive && setDemo(d)).catch(() => alive && setMissing(true));
    return () => { alive = false; };
  }, [gloss]);

  useEffect(() => {
    if (!demo || !canvas.current) return undefined;
    const c = canvas.current;
    c.width = 480; c.height = 360;
    // fit all frames into the canvas with one uniform scale (recordings are stored in 16:9 training geometry)
    const pts = demo.frames.flat().filter(([x, y]) => x || y);
    if (!pts.length) return undefined;
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const u = 0.86 * Math.min(c.width / Math.max(x1 - x0, 1e-3), c.height / Math.max(y1 - y0, 1e-3));
    const ox = (c.width - (x1 - x0) * u) / 2, oy = (c.height - (y1 - y0) * u) / 2;
    const fit = demo.frames.map((f) => f.map(([x, y, z]) => (x || y
      ? [1 - (ox + (x - x0) * u) / c.width, (oy + (y - y0) * u) / c.height, z] : [0, 0, 0])));
    let i = 0;
    const t = setInterval(() => {
      const ctx = c.getContext("2d");
      drawSkeleton(c, fit[i % fit.length]);
      ctx.globalCompositeOperation = "destination-over";
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, c.width, c.height);
      ctx.globalCompositeOperation = "source-over";
      i += 1;
    }, 1000 / (demo.fps || 30));
    return () => clearInterval(t);
  }, [demo]);

  if (missing) return <div className="clip-missing">Not recorded yet, or the creator did not share a demo</div>;
  return (
    <figure className="clip">
      <canvas ref={canvas} className="skeleton-canvas" role="img" aria-label={`Stick-figure demonstration of ${label}`} />
      <figcaption><span>Recorded demonstration (stick figure)</span></figcaption>
    </figure>
  );
}
