import { useState } from "react";
import { api } from "../api.js";
import { RequireLogin, useAuth } from "../auth.jsx";

export default function Account() {
  return (
    <>
      <div className="page-head"><h1>My account</h1></div>
      <RequireLogin feature="your account"><AccountInner /></RequireLogin>
    </>
  );
}

function AccountInner() {
  const { user, setUser, logout } = useAuth();
  const [form, setForm] = useState({ current: "", next: "", confirm: "" });
  const [msg, setMsg] = useState("");
  const [error, setError] = useState("");
  const set = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.value }));

  async function change(e) {
    e.preventDefault();
    setMsg(""); setError("");
    if (form.next !== form.confirm) { setError("The new passwords do not match."); return; }
    try {
      setUser(await api.changePassword(form.current, form.next));
      setForm({ current: "", next: "", confirm: "" });
      setMsg("Password changed.");
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div className="grid-2">
      <section className="card">
        <h2>Profile</h2>
        <dl className="kv">
          <dt>Username</dt><dd>{user.username}</dd>
          <dt>Display name</dt><dd>{user.display_name}</dd>
          <dt>Role</dt><dd><span className={`role role-${user.role}`}>{user.role}</span></dd>
          <dt>Member since</dt><dd>{user.created_at ? new Date(user.created_at).toLocaleDateString() : "–"}</dd>
        </dl>
        <p className="muted">{user.role === "admin"
          ? "As an admin you can train models, review predictions, see the dashboard and manage users."
          : "You can use the live camera, upload videos, record signs and add your own words."}</p>
        <button className="secondary" onClick={logout}>Sign out</button>
      </section>
      <section className="card">
        <h2>Change password</h2>
        {user.must_change_password && <p className="warn-box">Please replace the default password.</p>}
        <form onSubmit={change} className="form">
          <label htmlFor="cur">Current password</label>
          <input id="cur" type="password" value={form.current} onChange={set("current")} autoComplete="current-password" required />
          <label htmlFor="new">New password</label>
          <input id="new" type="password" value={form.next} onChange={set("next")} autoComplete="new-password" minLength={8} required />
          <label htmlFor="conf">Confirm new password</label>
          <input id="conf" type="password" value={form.confirm} onChange={set("confirm")} autoComplete="new-password" required />
          {error && <p className="error" role="alert">{error}</p>}
          {msg && <p className="ok" role="status">{msg}</p>}
          <button type="submit">Change password</button>
        </form>
      </section>
    </div>
  );
}
