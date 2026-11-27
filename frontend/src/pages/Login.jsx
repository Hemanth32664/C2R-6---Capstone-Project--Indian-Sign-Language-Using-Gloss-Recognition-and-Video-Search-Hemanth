import { useState } from "react";
import { useAuth } from "../auth.jsx";
import Icon from "../components/Icon.jsx";

function nextRoute() {
  const q = new URLSearchParams(window.location.hash.split("?")[1] || "");
  const next = q.get("next") || "/";
  return next.startsWith("/") && !next.startsWith("/login") ? next : "/";
}

export default function Login() {
  const { user, login, register } = useAuth();
  const [mode, setMode] = useState("login");
  const [form, setForm] = useState({ username: "", password: "", display_name: "", confirm: "" });
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.value }));

  if (user) {
    return (
      <section className="auth-card card">
        <h1>You are signed in</h1>
        <p>Signed in as <b>{user.username}</b> ({user.role}).</p>
        <a className="button" href={`#${nextRoute()}`}>Continue</a>
      </section>
    );
  }

  async function submit(e) {
    e.preventDefault();
    setError("");
    if (mode === "register" && form.password !== form.confirm) { setError("The passwords do not match."); return; }
    setBusy(true);
    try {
      if (mode === "login") await login(form.username, form.password);
      else await register({ username: form.username, password: form.password, display_name: form.display_name || null });
      window.location.hash = `#${nextRoute()}`;
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="auth-wrap">
      <section className="auth-card card">
        <div className="auth-head">
          <span className="brand-mark big" aria-hidden="true"><Icon name="hand" size={26} /></span>
          <h1>{mode === "login" ? "Sign in to LANG-70" : "Create your account"}</h1>
          <p className="muted">{mode === "login" ? "Use your username and password." : "Free account to recognise, record and add your own signs."}</p>
        </div>
        <div className="tabs" role="tablist">
          <button role="tab" aria-selected={mode === "login"} className={mode === "login" ? "tab active" : "tab"}
            onClick={() => { setMode("login"); setError(""); }}>Sign in</button>
          <button role="tab" aria-selected={mode === "register"} className={mode === "register" ? "tab active" : "tab"}
            onClick={() => { setMode("register"); setError(""); }}>Create account</button>
        </div>
        <form onSubmit={submit} className="form">
          <label htmlFor="u">Username</label>
          <input id="u" value={form.username} onChange={set("username")} autoComplete="username" required autoFocus />
          {mode === "register" && (
            <>
              <label htmlFor="dn">Display name <span className="muted">(optional)</span></label>
              <input id="dn" value={form.display_name} onChange={set("display_name")} autoComplete="name" />
            </>
          )}
          <label htmlFor="p">Password</label>
          <input id="p" type="password" value={form.password} onChange={set("password")} required
            autoComplete={mode === "login" ? "current-password" : "new-password"} minLength={mode === "register" ? 8 : undefined} />
          {mode === "register" && (
            <>
              <label htmlFor="p2">Confirm password</label>
              <input id="p2" type="password" value={form.confirm} onChange={set("confirm")} required autoComplete="new-password" />
              <p className="hint">At least 8 characters.</p>
            </>
          )}
          {error && <p className="error" role="alert">{error}</p>}
          <button type="submit" className="wide" disabled={busy}>
            {busy ? "Please wait…" : mode === "login" ? "Sign in" : "Create account"}
          </button>
        </form>
        <p className="hint center">Administrators sign in here too. New accounts are ordinary users; an admin can grant admin access.</p>
      </section>
    </div>
  );
}
