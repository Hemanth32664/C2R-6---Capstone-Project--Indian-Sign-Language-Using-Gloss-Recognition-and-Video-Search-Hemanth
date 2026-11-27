import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api } from "./api.js";

// Who is logged in. The session itself is an HttpOnly cookie set by the server; nothing secret is kept in JS.
const AuthContext = createContext({ user: null, ready: false });

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [ready, setReady] = useState(false);

  const refresh = useCallback(() => api.me().then(setUser).catch(() => setUser(null)).finally(() => setReady(true)), []);
  useEffect(() => { refresh(); }, [refresh]);
  useEffect(() => {
    // a 401 from a feature means the session ended (expired, logged out elsewhere, account disabled)
    const onUnauthorized = () => setUser(null);
    window.addEventListener("lang70:unauthorized", onUnauthorized);
    return () => window.removeEventListener("lang70:unauthorized", onUnauthorized);
  }, []);

  const value = {
    user,
    ready,
    isAdmin: user?.role === "admin",
    login: async (username, password) => { const u = await api.login(username, password); setUser(u); return u; },
    register: async (data) => { const u = await api.register(data); setUser(u); return u; },
    logout: async () => { await api.logout().catch(() => {}); setUser(null); },
    setUser,
    refresh,
  };
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export const useAuth = () => useContext(AuthContext);

export function goToLogin() {
  const back = window.location.hash.replace(/^#/, "") || "/";
  window.location.hash = `#/login?next=${encodeURIComponent(back)}`;
}

// Shows its children only to a logged-in user (or an admin when admin is set); otherwise a sign-in prompt.
export function RequireLogin({ admin = false, children, feature = "this feature" }) {
  const { user, ready, isAdmin } = useAuth();
  if (!ready) return <div className="card skeleton" aria-busy="true">Checking your login…</div>;
  if (!user) {
    return (
      <section className="card gate">
        <div className="gate-icon" aria-hidden="true">🔒</div>
        <h2>Sign in to use {feature}</h2>
        <p className="muted">Create a free account or sign in. Sign guide, Search and Translate work without an account.</p>
        <button onClick={goToLogin}>Sign in or create account</button>
      </section>
    );
  }
  if (admin && !isAdmin) {
    return (
      <section className="card gate">
        <div className="gate-icon" aria-hidden="true">🛡️</div>
        <h2>Admin access required</h2>
        <p className="muted">You are signed in as <b>{user.username}</b>. Ask an administrator to give your account admin access.</p>
      </section>
    );
  }
  return children;
}
