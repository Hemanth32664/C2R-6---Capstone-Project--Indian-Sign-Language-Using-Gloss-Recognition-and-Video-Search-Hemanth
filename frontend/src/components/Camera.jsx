import { useEffect, useRef, useState } from "react";
import { detect, drawSkeleton, handsVisible, loadLandmarkers, toTrainingAspect } from "../mediapipe.js";

// Webcam + in-browser MediaPipe. Calls onFrame(kp) for every processed frame (kp: 75 x 3).
// The video itself never leaves the browser.
// Ask for a 16:9 HD picture (matches the training videos); if the camera refuses those settings, fall back to
// whatever it offers - landmarks are rescaled to 16:9 anyway (toTrainingAspect).
async function openCamera() {
  const preferred = { width: { ideal: 1280 }, height: { ideal: 720 }, aspectRatio: { ideal: 16 / 9 }, facingMode: "user" };
  try {
    return await navigator.mediaDevices.getUserMedia({ video: preferred, audio: false });
  } catch (e) {
    if (e?.name === "NotAllowedError" || e?.name === "SecurityError") throw e;
    console.warn("Preferred camera settings failed, retrying with defaults:", e);
    return navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  }
}

function cameraErrorMessage(e) {
  switch (e?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Camera permission is blocked. Click the camera icon in Chrome's address bar and choose Allow, and check macOS System Settings → Privacy & Security → Camera → Google Chrome is on. Then press Start camera again.";
    case "NotReadableError":
    case "AbortError":
      return "The camera is busy or could not be opened. Close other apps or tabs using it (Zoom, FaceTime, Photo Booth, another LANG-70 tab), then press Start camera again.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No usable camera was found. Connect a webcam (or check that it is enabled) and press Start camera again.";
    default:
      if (/fetch|import|network|load/i.test(String(e?.message || e))) {
        return "Could not download the hand-tracking library (needs internet the first time: cdn.jsdelivr.net). Check your connection and reload the page.";
      }
      return `Could not start the camera: ${e?.message || e}. Reload the page and try again.`;
  }
}

export default function Camera({ running, onFrame }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const frameCb = useRef(onFrame);
  const [status, setStatus] = useState("idle");
  const [hands, setHands] = useState(false);
  const [fps, setFps] = useState(0);
  frameCb.current = onFrame;

  useEffect(() => {
    if (!running) return undefined;
    let stream = null, raf = 0, stopped = false;
    (async () => {
      try {
        setStatus("Asking for camera permission…");
        if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser cannot use the camera here. Open the app at http://localhost:8000 in Chrome, Edge or Safari.");
        stream = await openCamera();
        const v = videoRef.current;
        v.srcObject = stream;
        await v.play();
        setStatus("Loading hand and body tracking (first time takes a few seconds)…");
        const models = await loadLandmarkers();
        if (stopped) return;
        setStatus("ready");
        let n = 0, t0 = performance.now(), lastTime = -1, failures = 0;
        const loop = () => {
          if (stopped) return;
          try {
            if (v.readyState >= 2 && v.currentTime !== lastTime) {
              lastTime = v.currentTime;
              const kp = detect(models, v);
              const c = canvasRef.current;
              if (c) { c.width = v.videoWidth; c.height = v.videoHeight; drawSkeleton(c, kp); }
              setHands(handsVisible(kp));
              frameCb.current?.(toTrainingAspect(kp, v)); // drawing above uses the raw (screen) coordinates
              n++;
              failures = 0;
              if (performance.now() - t0 > 1000) { setFps(n); n = 0; t0 = performance.now(); }
            }
          } catch (err) {
            // one bad frame must not stop tracking for good (the loop used to die silently: frozen picture,
            // nothing sent). Skip it; only give up after many failures in a row.
            failures += 1;
            console.warn("Tracking failed on a frame:", err);
            if (failures > 60) {
              setStatus(`error:Hand tracking stopped working (${err?.message || err}). Press Stop, then Start camera again, or reload the page.`);
              return;
            }
          }
          raf = requestAnimationFrame(loop);
        };
        loop();
      } catch (e) {
        console.error("Camera / tracking start failed:", e);
        setStatus("error:" + cameraErrorMessage(e));
      }
    })();
    return () => {
      stopped = true;
      cancelAnimationFrame(raf);
      stream?.getTracks().forEach((t) => t.stop());
      setStatus("idle");
    };
  }, [running]);

  const error = status.startsWith("error:") ? status.slice(6) : "";
  return (
    <div className="camera">
      <div className="camera-stage">
        <video ref={videoRef} muted playsInline className="mirror" aria-label="Your camera" />
        <canvas ref={canvasRef} className="overlay" aria-hidden="true" />
      </div>
      {running && status === "ready" && (
        <p className="meta">
          Tracking at {fps} fps ·{" "}
          {hands ? <span className="ok">hands visible</span> : <span className="warn">hands not visible — raise your hands into view</span>}
        </p>
      )}
      {running && status !== "ready" && !error && <p className="meta" role="status">{status}</p>}
      {error && <p className="error" role="alert">{error}</p>}
    </div>
  );
}
