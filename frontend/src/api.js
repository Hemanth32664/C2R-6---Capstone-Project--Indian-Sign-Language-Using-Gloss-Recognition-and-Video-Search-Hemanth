// Thin client for the FastAPI backend. All calls go to /api (proxied to :8000 in development).

async function request(path, options = {}) {
  const res = await fetch(path, options);
  const type = res.headers.get("content-type") || "";
  const body = type.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    // a 401 from a feature means the session ended; /api/auth/* answers 401 by design (e.g. "not logged in"),
    // so it must not trigger this event - the listener would otherwise loop.
    if (res.status === 401 && !path.startsWith("/api/auth/")) window.dispatchEvent(new Event("lang70:unauthorized"));
    const detail = typeof body === "object" && body?.detail ? body.detail : body;
    const message = Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : String(detail);
    throw new Error(message || `Request failed (${res.status})`);
  }
  return body;
}

const json = (method, data) => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(data),
});

export const api = {
  // ---- accounts (session cookie; admin endpoints accept an admin login)
  me: () => request("/api/auth/me"),
  login: (username, password) => request("/api/auth/login", json("POST", { username, password })),
  register: (data) => request("/api/auth/register", json("POST", data)),
  logout: () => request("/api/auth/logout", { method: "POST" }),
  changePassword: (current_password, new_password) =>
    request("/api/auth/password", json("POST", { current_password, new_password })),
  users: () => request("/api/auth/users"),
  updateUser: (id, data) => request(`/api/auth/users/${id}`, json("PATCH", data)),

  health: () => request("/api/health"),
  consentText: () => request("/api/consent/text"),
  createConsent: (data) => request("/api/consent", json("POST", data)),
  withdrawConsent: (id) => request(`/api/consent/${id}`, { method: "DELETE" }),

  recognize: (file, consentId) => {
    const form = new FormData();
    form.append("video", file);
    form.append("consent_id", consentId);
    return request("/api/recognize", { method: "POST", body: form });
  },
  recognizeLandmarks: (consentId, landmarks, sessionId) =>
    request("/api/recognize/landmarks", json("POST", { consent_id: consentId, landmarks, session_id: sessionId })),

  // ---- recording, custom words, training
  addSample: (data) => request("/api/dataset/sample", json("POST", data)),
  datasetSummary: () => request("/api/dataset/summary"),
  deleteSamples: (gloss) => request(`/api/dataset/gloss/${encodeURIComponent(gloss)}`, { method: "DELETE" }),
  customSigns: () => request("/api/custom-signs"),
  addCustomSign: (data) => request("/api/custom-signs", json("POST", data)),
  deleteCustomSign: (gloss) => request(`/api/custom-signs/${encodeURIComponent(gloss)}`, { method: "DELETE" }),
  customSignDemo: (gloss) => request(`/api/custom-signs/${encodeURIComponent(gloss)}/demo`),
  train: (data) => request("/api/train", json("POST", data)),
  trainStatus: () => request("/api/train/status"),

  translate: (glosses, targetLanguage) =>
    request("/api/translate", json("POST", { glosses, target_language: targetLanguage })),
  glosses: () => request("/api/glosses"),
  gloss: (g) => request(`/api/glosses/${encodeURIComponent(g)}`),

  search: (query, mode = "hybrid", topK = 10) => request("/api/search", json("POST", { query, mode, top_k: topK })),
  searchVideo: (file, consentId) => {
    const form = new FormData();
    form.append("video", file);
    form.append("consent_id", consentId);
    return request("/api/search/video", { method: "POST", body: form });
  },

  reviewQueue: () => request("/api/review/queue"),
  submitReview: (predictionId, data) => request(`/api/review/${predictionId}`, json("POST", data)),
  exportReviews: () => fetch("/api/review/export").then((r) => { if (!r.ok) throw new Error("Export failed"); return r.blob(); }),
  stats: () => request("/api/admin/stats"),
};

export const LANGUAGES = { en: "English", hi: "Hindi", te: "Telugu", ta: "Tamil", kn: "Kannada" };

export function confidenceLevel(c) {
  if (c >= 0.8) return "High";
  if (c >= 0.5) return "Medium";
  return "Low";
}
