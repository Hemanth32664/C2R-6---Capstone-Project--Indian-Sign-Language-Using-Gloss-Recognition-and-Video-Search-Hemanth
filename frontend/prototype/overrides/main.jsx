import "./mock/server.js"; // PROTOTYPE: in-browser backend for every /api route (must load first)
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App.jsx";
import "./styles.css";

function PrototypeBar() {
  return (
    <div className="proto-bar" role="note">
      <b>Prototype</b> · the real LANG-70 interface with an in-browser backend: the same trained model, translator and
      search. The camera replays recorded signers; the real webcam and video processing run in the full app
      (<code>start_mac.command</code>). Admin token: <code>change-me</code>.
    </div>
  );
}

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <PrototypeBar />
    <App />
  </StrictMode>
);
