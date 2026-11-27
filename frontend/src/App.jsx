import { useEffect, useState } from "react";
import { AuthProvider, goToLogin, useAuth } from "./auth.jsx";
import Icon from "./components/Icon.jsx";
import Account from "./pages/Account.jsx";
import Admin, { Review } from "./pages/Admin.jsx";
import Home from "./pages/Home.jsx";
import Live from "./pages/Live.jsx";
import Login from "./pages/Login.jsx";
import Recognize from "./pages/Recognize.jsx";
import Search from "./pages/Search.jsx";
import Signs from "./pages/Signs.jsx";
import Teach from "./pages/Teach.jsx";
import Translate from "./pages/Translate.jsx";
import Users from "./pages/Users.jsx";

// path -> [title, component, icon, nav group, access]; access: "" public, "user" login, "admin" admin
const ROUTES = {
  "/": ["Home", Home, "home", "", ""],
  "/signs": ["Sign guide", Signs, "book", "Learn", ""],
  "/search": ["Search videos", Search, "search", "Learn", ""],
  "/translate": ["Translate", Translate, "translate", "Learn", ""],
  "/live": ["Live camera", Live, "camera", "Recognise", "user"],
  "/recognize": ["Upload a video", Recognize, "upload", "Recognise", "user"],
  "/teach": ["Teach & custom words", Teach, "hand", "Train", "user"],
  "/review": ["Review", Review, "check", "Administration", "admin"],
  "/admin": ["Dashboard", Admin, "chart", "Administration", "admin"],
  "/users": ["Users", Users, "users", "Administration", "admin"],
  "/login": ["Sign in", Login, "login", null, ""],
  "/account": ["My account", Account, "user", null, "user"],
};
const GROUPS = ["Learn", "Recognise", "Train", "Administration"];

function useRoute() {
  const get = () => (window.location.hash.replace(/^#/, "") || "/").split("?")[0];
  const [route, setRoute] = useState(get);
  useEffect(() => {
    const on = () => setRoute(get());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return ROUTES[route] ? route : "/";
}

function usePref(key, initial) {
  const [value, setValue] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem(key)) ?? initial;
    } catch {
      return initial;
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      /* storage unavailable: keep the preference in memory only */
    }
  }, [key, value]);
  return [value, setValue];
}

export default function App() {
  return (
    <AuthProvider>
      <Shell />
    </AuthProvider>
  );
}

function Shell() {
  const route = useRoute();
  const { user, isAdmin, logout } = useAuth();
  const [contrast, setContrast] = usePref("lang70.contrast", false);
  const [large, setLarge] = usePref("lang70.large", false);
  const [navOpen, setNavOpen] = useState(false);
  const [title, Page] = ROUTES[route];

  useEffect(() => {
    document.documentElement.dataset.contrast = contrast ? "high" : "normal";
    document.documentElement.dataset.size = large ? "large" : "normal";
  }, [contrast, large]);
  useEffect(() => {
    document.title = `${title} · LANG-70 ISL`;
    setNavOpen(false);
    document.getElementById("main")?.focus();
  }, [title]);

  const visible = ([, , , , access]) => access !== "admin" || isAdmin;
  return (
    <div className={`shell${navOpen ? " nav-open" : ""}`}>
      <a href="#main" className="skip" onClick={(e) => { e.preventDefault(); document.getElementById("main")?.focus(); }}>
        Skip to content
      </a>
      <aside className="sidebar" aria-label="Main navigation">
        <a href="#/" className="brand">
          <span className="brand-mark" aria-hidden="true"><Icon name="hand" size={20} /></span>
          <span><b>LANG-70</b><small>Indian Sign Language</small></span>
        </a>
        <nav>
          <a href="#/" aria-current={route === "/" ? "page" : undefined}><Icon name="home" />Home</a>
          {GROUPS.map((g) => {
            const items = Object.entries(ROUTES).filter(([, r]) => r[3] === g && visible(r));
            if (!items.length) return null;
            return (
              <div key={g} className="nav-group">
                <p className="nav-label">{g}</p>
                {items.map(([path, [name, , icon, , access]]) => (
                  <a key={path} href={`#${path}`} aria-current={route === path ? "page" : undefined}>
                    <Icon name={icon} />{name}
                    {access === "user" && !user && <Icon name="shield" size={14} className="lock" />}
                  </a>
                ))}
              </div>
            );
          })}
        </nav>
        <div className="sidebar-foot" role="group" aria-label="Display settings">
          <label className="toggle"><input type="checkbox" checked={contrast} onChange={() => setContrast(!contrast)} />
            <span>High contrast</span></label>
          <label className="toggle"><input type="checkbox" checked={large} onChange={() => setLarge(!large)} />
            <span>Large text</span></label>
        </div>
      </aside>
      <div className="backdrop" onClick={() => setNavOpen(false)} aria-hidden="true" />
      <div className="main-col">
        <header className="topbar">
          <button className="icon-btn menu-btn" onClick={() => setNavOpen(!navOpen)} aria-label="Open menu"
            aria-expanded={navOpen}><Icon name={navOpen ? "close" : "menu"} /></button>
          <p className="crumb">{ROUTES[route][3] && <span>{ROUTES[route][3]} / </span>}<b>{title}</b></p>
          <div className="topbar-right">
            {user ? (
              <>
                <a href="#/account" className="user-chip" title="My account">
                  <span className="avatar" aria-hidden="true">{(user.display_name || user.username).slice(0, 1).toUpperCase()}</span>
                  <span className="user-name">{user.display_name || user.username}</span>
                  <span className={`role role-${user.role}`}>{user.role}</span>
                </a>
                <button className="icon-btn" onClick={logout} title="Sign out" aria-label="Sign out"><Icon name="logout" /></button>
              </>
            ) : (
              route !== "/login" && <button className="btn-sm" onClick={goToLogin}><Icon name="login" size={16} />Sign in</button>
            )}
          </div>
        </header>
        {user?.must_change_password && route !== "/account" && (
          <div className="banner warn-box" role="alert">
            You are using the default password. <a href="#/account">Change it now</a> to keep the admin account safe.
          </div>
        )}
        <main id="main" tabIndex={-1}>
          <Page />
        </main>
        <div id="live-region" className="sr-only" aria-live="polite" />
        <footer>LANG-70 · Indian Sign Language recognition, translation and search · results apply only to the datasets used</footer>
      </div>
    </div>
  );
}
