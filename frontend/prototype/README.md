# LANG-70 frontend prototype

`LANG70_prototype.html` is a single file you can open in any browser (double-click it): the real
LANG-70 React frontend from `../src`, unchanged except for a few overrides, running against an
in-browser backend. No Python, server or internet is needed.

| Part | In the prototype | In the full app |
| --- | --- | --- |
| Pages, components, styles, accessibility | the real ones from `../src` | same |
| Backend (`/api/*`) | `overrides/mock/server.js` intercepts `fetch` and answers every route with the same request and response shapes as FastAPI | FastAPI + database |
| Recognition | the trained library model (exported weights of `logreg_signer`), the same preprocessing, quality gates and live smoothing, ported to JavaScript and parity-tested against Python | Python models incl. Pose Transformer |
| Translation and search | the same rules, dictionary and hybrid ranking (parity-tested) | same in Python |
| Camera | `overrides/components/Camera.jsx` replays recorded signers as MediaPipe-format frames; choose what the "signer" performs | real webcam + MediaPipe |
| Uploaded videos | not decoded; a file named after a sign (e.g. `BOOK.mp4`) replays that sign | any video, processed with MediaPipe |
| Teach + Train | records from the simulated camera and trains the fast baseline in the browser | real webcam; baseline, BiLSTM or Transformer |
| Data | kept in memory for the open page | SQLite / PostgreSQL |

Admin token: `change-me`. Rebuild after changing `../src`: `bash build_prototype.sh`.
All numbers come from the synthetic practice dataset: they show the interface works, not real ISL accuracy.
