// In-browser MediaPipe (Tasks Vision): webcam frame -> 75 landmarks x (x, y, z) in the SAME layout the
// Python pipeline uses (33 pose + 21 left hand + 21 right hand). Only these numbers are sent to the server.
const VERSION = "0.10.14";
const CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSION}`;
export const N_POSE = 33, N_HAND = 21, NK = 75;

let loading = null;

export function loadLandmarkers() {
  if (loading) return loading;
  loading = (async () => {
    const url = `${CDN}/vision_bundle.mjs`;
    const vision = await import(/* @vite-ignore */ url);
    const { FilesetResolver, PoseLandmarker, HandLandmarker } = vision;
    const fileset = await FilesetResolver.forVisionTasks(`${CDN}/wasm`);
    const make = async (Cls, path, extra) => {
      for (const delegate of ["GPU", "CPU"]) {
        try {
          return await Cls.createFromOptions(fileset, { baseOptions: { modelAssetPath: path, delegate }, runningMode: "VIDEO", ...extra });
        } catch (e) {
          if (delegate === "CPU") throw e;
        }
      }
    };
    // Lower thresholds than MediaPipe's 0.5 defaults keep hands tracked through fast or blurred movement:
    // live windows had lost the hands in 20-84% of frames.
    const pose = await make(PoseLandmarker, "/mediapipe/pose_landmarker_full.task",
      { numPoses: 1, minPoseDetectionConfidence: 0.4, minPosePresenceConfidence: 0.4, minTrackingConfidence: 0.4 });
    const hands = await make(HandLandmarker, "/mediapipe/hand_landmarker.task",
      { numHands: 2, minHandDetectionConfidence: 0.3, minHandPresenceConfidence: 0.3, minTrackingConfidence: 0.3 });
    return { pose, hands };
  })();
  loading.catch(() => { loading = null; });
  return loading;
}

let lastTs = 0;
// Returns a 75x3 array (zeros where nothing was detected) for the current video frame.
export function detect(models, video) {
  const ts = Math.max(performance.now(), lastTs + 1);
  lastTs = ts;
  const kp = Array.from({ length: NK }, () => [0, 0, 0]);
  const pr = models.pose.detectForVideo(video, ts);
  if (pr.landmarks?.length) pr.landmarks[0].slice(0, N_POSE).forEach((p, i) => (kp[i] = [p.x, p.y, p.z]));
  const hr = models.hands.detectForVideo(video, ts);
  const handed = hr.handedness || hr.handednesses || [];
  (hr.landmarks || []).forEach((lms, h) => {
    const label = (handed[h]?.[0]?.categoryName || "Right").toLowerCase();
    const off = label === "left" ? N_POSE : N_POSE + N_HAND;
    lms.slice(0, N_HAND).forEach((p, i) => (kp[off + i] = [p.x, p.y, p.z]));
  });
  return kp;
}

// MediaPipe returns x and y as fractions of the image width and height, so the same movement gives different
// numbers on a 4:3 webcam and on the 16:9 videos the INCLUDE models were trained on (measured on 60 INCLUDE test
// videos: 53/60 correct at 16:9, 40/60 on a simulated 4:3 camera, 53/60 again after this correction).
// Rescale y to the 16:9 training geometry. x and z are already in image-width units and need no change.
export const TRAINING_ASPECT = 1080 / 1920;
export function toTrainingAspect(kp, video) {
  const w = video?.videoWidth, h = video?.videoHeight;
  if (!w || !h) return kp;
  const k = (h / w) / TRAINING_ASPECT;
  if (Math.abs(k - 1) < 1e-3) return kp;
  return kp.map(([x, y, z]) => (x || y ? [x, y * k, z] : [0, 0, 0]));
}

export function handsVisible(kp) {
  const seen = (off) => kp.slice(off, off + N_HAND).some(([x, y]) => x || y);
  return seen(N_POSE) || seen(N_POSE + N_HAND);
}

const HAND = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
const BODY = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24]];

// Draws the landmarks over the (mirrored) video so the user sees what the model sees.
export function drawSkeleton(canvas, kp) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const P = (i) => [(1 - kp[i][0]) * W, kp[i][1] * H]; // mirror x to match the mirrored preview
  const ok = (i) => kp[i][0] || kp[i][1];
  const seg = (a, b, color, width) => {
    if (!ok(a) || !ok(b)) return;
    const [ax, ay] = P(a), [bx, by] = P(b);
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
  };
  BODY.forEach(([a, b]) => seg(a, b, "#9ca3af", 4));
  [[N_POSE, "#f97316"], [N_POSE + N_HAND, "#3b82f6"]].forEach(([off, c]) => HAND.forEach(([a, b]) => seg(off + a, off + b, c, 3)));
}
