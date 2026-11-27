import { useEffect, useState } from "react";
import { api } from "../api.js";
import { RequireLogin, useAuth } from "../auth.jsx";

export default function Users() {
  return (
    <>
      <div className="page-head">
        <h1>Users</h1>
        <p className="muted">Give or remove admin access, disable accounts and reset passwords.</p>
      </div>
      <RequireLogin admin feature="user management"><UserTable /></RequireLogin>
    </>
  );
}

function UserTable() {
  const { user: me } = useAuth();
  const [users, setUsers] = useState([]);
  const [error, setError] = useState("");
  const [msg, setMsg] = useState("");
  const load = () => api.users().then(setUsers).catch((e) => setError(e.message));
  useEffect(() => { load(); }, []);

  async function update(u, data, done) {
    setError(""); setMsg("");
    try {
      const nu = await api.updateUser(u.id, data);
      setUsers((list) => list.map((x) => (x.id === u.id ? nu : x)));
      setMsg(done);
    } catch (e) {
      setError(e.message);
    }
  }

  function resetPassword(u) {
    const pwd = window.prompt(`New temporary password for ${u.username} (at least 8 characters).\nThey will be asked to change it.`);
    if (pwd) update(u, { new_password: pwd }, `Password for ${u.username} reset.`);
  }

  return (
    <section className="card table-card">
      {error && <p className="error" role="alert">{error}</p>}
      {msg && <p className="ok" role="status">{msg}</p>}
      <div className="table-scroll">
        <table>
          <thead><tr><th>User</th><th>Role</th><th>Status</th><th>Last sign-in</th><th aria-label="Actions" /></tr></thead>
          <tbody>
            {users.map((u) => (
              <tr key={u.id}>
                <td><b>{u.username}</b>{u.display_name !== u.username && <div className="muted small">{u.display_name}</div>}</td>
                <td><span className={`role role-${u.role}`}>{u.role}</span></td>
                <td>{u.active ? <span className="pill ok-pill">active</span> : <span className="pill off-pill">disabled</span>}</td>
                <td className="muted small">{u.last_login_at ? new Date(u.last_login_at).toLocaleString() : "never"}</td>
                <td className="actions">
                  {u.id !== me.id && (
                    <>
                      <button className="btn-sm secondary" onClick={() => update(u, { role: u.role === "admin" ? "user" : "admin" },
                        `${u.username} is now ${u.role === "admin" ? "a user" : "an admin"}.`)}>
                        {u.role === "admin" ? "Make user" : "Make admin"}</button>
                      <button className="btn-sm secondary" onClick={() => update(u, { active: !u.active },
                        `${u.username} ${u.active ? "disabled" : "enabled"}.`)}>{u.active ? "Disable" : "Enable"}</button>
                    </>
                  )}
                  <button className="btn-sm secondary" onClick={() => resetPassword(u)}>Reset password</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
