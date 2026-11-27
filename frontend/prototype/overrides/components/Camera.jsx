import { useEffect, useRef, useState } from "react";
import { drawSkeleton, handsVisible } from "../mediapipe.js";
import { PROTOTYPE } from "../mock/server.js";

// PROTOTYPE camera. Hosted pages cannot open a webcam, so this replays a recorded signer as the same
// 75 x [x, y, z] frames MediaPipe produces from a real camera (30 fps, with small jitter). Everything
// downstream (Live, Teach, the API) is the unchanged project code. The full app uses the real webcam.
const FPS = 30, FRAMES_PER_SIGN = 48;
const EMPTY = () => Array.from({ length: 75 }, () => [0, 0, 0]);

export default function Camera({ running, onFrame }) {
  const canvasRef = useRef(null);
  const frameCb = useRef(onFrame);
  const [choice, setChoice] = useState("auto");
  const choiceRef = useRef(choice);
  const [hands, setHands] = useState(false);
  const [showing, setShowing] = useState("");
  frameCb.current = onFrame;
  choiceRef.current = choice;

  useEffect(() => {
    if (!running) return undefined;
    let t = 0, cycle = 0, timer = 0, raw = null, current = "";
    const pick = () => {
      const c = choiceRef.current;
      if (c !== "auto") return c;
      const typed = document.getElementById("gloss")?.value?.toUpperCase(); // follows "Sign to record" on Teach
      return PROTOTYPE.libraryGlosses.includes(typed) ? typed : "HELLO";
    };
    const tick = () => {
      if (t % FRAMES_PER_SIGN === 0) {
        current = pick();
        cycle++;
        raw = current === "NOBODY" || current === "HANDS_DOWN" ? null : PROTOTYPE.clipAsRaw(current, cycle * 7919 + Date.now() % 1000, FRAMES_PER_SIGN);
        setShowing(current);
      }
      let kp;
      if (current === "NOBODY") kp = EMPTY();
      else if (current === "HANDS_DOWN") { kp = PROTOTYPE.clipAsRaw("I", 1, FRAMES_PER_SIGN)[0].map((p, i) => (i >= 33 ? [0, 0, 0] : p)); }
      else kp = raw[t % FRAMES_PER_SIGN];
      t++;
      const c = canvasRef.current;
      if (c) {
        const ctx = c.getContext("2d");
        drawSkeleton(c, kp);
        ctx.fillStyle = "rgba(255,255,255,0.75)";
        ctx.font = "13px system-ui, sans-serif";
        ctx.fillText(current === "NOBODY" ? "empty room" : current === "HANDS_DOWN" ? "hands out of view" : `signing ${current.replace("_", " ")}`, 10, 20);
      }
      setHands(handsVisible(kp));
      frameCb.current?.(kp);
    };
    timer = setInterval(tick, 1000 / FPS);
    return () => { clearInterval(timer); const c = canvasRef.current; c?.getContext("2d").clearRect(0, 0, c.width, c.height); };
  }, [running]);

  return (
    <div className="camera">
      <div className="camera-stage proto-stage">
        <canvas ref={canvasRef} width={640} height={480} className="overlay" aria-label="Simulated camera: replayed body and hand landmarks" />
        {!running && <p className="proto-idle">Camera off — press Start camera</p>}
      </div>
      <p className="row proto-pick">
        <label htmlFor="proto-sign">Simulated signer performs</label>
        <select id="proto-sign" value={choice} onChange={(e) => setChoice(e.target.value)}>
          <option value="auto">Auto (Teach: the sign you are recording · otherwise HELLO)</option>
          {PROTOTYPE.libraryGlosses.map((g) => <option key={g} value={g}>{g}</option>)}
          <option value="HANDS_DOWN">Hands out of view</option>
          <option value="NOBODY">Nobody in front of the camera</option>
        </select>
      </p>
      {running && (
        <p className="meta">
          Simulated camera at {FPS} fps{showing ? ` · ${showing}` : ""} ·{" "}
          {hands ? <span className="ok">hands visible</span> : <span className="warn">hands not visible — raise your hands into view</span>}
        </p>
      )}
    </div>
  );
}
