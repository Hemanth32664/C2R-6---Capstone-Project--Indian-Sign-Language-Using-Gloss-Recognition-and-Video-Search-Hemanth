# LANG-70 frontend

React 18 single-page app for the LANG-70 Indian Sign Language platform. It talks to the FastAPI
backend (`backend/`) over `/api/*` and runs MediaPipe hand and body tracking in the browser, so for
live camera and Teach mode only landmark numbers leave the device, never video.

## Run it

| Goal | Command | Opens |
| --- | --- | --- |
| Use the app (no Node needed) | start the backend (`start_mac.command`, `start_windows.bat`, `bash start_linux.sh`, or `uvicorn backend.main:app --port 8000`) | http://localhost:8000 — the backend serves the prebuilt `dist/` |
| Develop with hot reload | `cd frontend && npm install && npm run dev` (backend running on :8000) | http://localhost:5173 — `/api` and `/mediapipe` are proxied to :8000 |
| Production build | `npm run build` | writes `dist/`; the backend serves it automatically |
| Docker | `docker compose up --build` from the project root | http://localhost:8080 (nginx, proxies `/api` and `/mediapipe` to the backend) |

Requirements: Node.js 18+ for development and building only. Browser: Chrome, Edge or Safari (camera +
WebAssembly). The camera works on `localhost` or HTTPS only, which is a browser rule.

## Structure

```
frontend/
  index.html               Vite entry
  vite.config.js           dev server :5173, proxies /api and /mediapipe to :8000
  package.json             react, react-dom; vite + @vitejs/plugin-react (dev)
  Dockerfile, nginx.conf   production container
  dist/                    prebuilt app (index.html, assets/app.js, assets/app.css)
  src/
    main.jsx               mounts <App/>
    App.jsx                hash router, top navigation, skip link, high-contrast and large-text toggles
    api.js                 one function per backend route (fetch wrapper with error messages)
    mediapipe.js           loads MediaPipe Tasks Vision 0.10.14; webcam frame -> 75 x [x, y, z] landmarks
    styles.css             all styles; [data-contrast=high] and [data-size=large] themes
    components/
      ConsentGate.jsx      consent form shown before any upload or camera use; withdraw = delete data
      Camera.jsx           webcam + landmark overlay, calls onFrame(landmarks) for every frame
      ResultCard.jsx       gloss, calibrated confidence, top-5 bars, translations, "not sure" state
      ClipPlayer.jsx       plays a library clip between its start and end time
    pages/
      Home.jsx             overview and live system status (/api/health)
      Recognize.jsx        upload a short video of one sign -> /api/recognize
      Translate.jsx        build a gloss sequence -> /api/translate (English sentence, HI/TE/TA/KN words)
      Search.jsx           text search in 5 languages (/api/search) and search by video (/api/search/video)
      Live.jsx             webcam -> 45-frame windows every 700 ms -> /api/recognize/landmarks ->
                           smoothed sign, running sentence and English translation
      Teach.jsx            record 2-second samples per sign (/api/dataset/sample), train a personal
                           model (/api/train, polls /api/train/status)
      Admin.jsx            Admin dashboard (/api/admin/stats) and Review queue (/api/review/*), token login
```

## Routes

| Hash | Page | Backend calls |
| --- | --- | --- |
| `#/` | Home | `GET /api/health` |
| `#/recognize` | Recognize | `POST /api/consent`, `POST /api/recognize` |
| `#/translate` | Translate | `GET /api/glosses`, `POST /api/translate` |
| `#/search` | Search | `POST /api/search`, `POST /api/search/video`, `GET /api/videos/{id}/clip` |
| `#/live` | Live camera | `POST /api/recognize/landmarks`, `POST /api/translate` |
| `#/teach` | Teach signs | `POST /api/dataset/sample`, `GET /api/dataset/summary`, `POST /api/train`, `GET /api/train/status` |
| `#/review` | Review | `GET /api/review/queue`, `POST /api/review/{id}`, `GET /api/review/export` |
| `#/admin` | Admin | `GET /api/admin/stats` |

Reviewer and admin requests send the header `X-Admin-Token` (default `lang@admin`; set
`LANG70_ADMIN_TOKEN` on the backend before sharing the app).

## How live recognition works in the browser

1. `Camera.jsx` reads webcam frames; `mediapipe.js` runs the pose and hand landmarkers (GPU, falling
   back to CPU) and returns 33 body + 21 left-hand + 21 right-hand points per frame, with missing
   hands as zeros — the same layout as the Python pipeline.
2. `Live.jsx` keeps the last 90 frames and every 700 ms sends the newest 45 to
   `/api/recognize/landmarks` with a session id.
3. The backend normalises, recognises, and votes over the last 5 windows; a sign is shown and added
   to the sentence only when the vote is stable. Low confidence, no visible person, or hands seen in
   under 30% of frames give "not sure" instead of a guess.
4. If the active model is not a personal one, the page says so and points to Teach signs, because a
   model trained on practice data will not recognise real signing.

## Accessibility

Skip link, keyboard navigation, visible focus, `aria-live` result regions, labelled form controls,
high-contrast and large-text modes (remembered per browser), labelled video players, and every
answer shown as text.

## Rebuilding without npm

If npm is not available, the app can be bundled with esbuild alone (this is how `dist/` was built):

```
esbuild src/main.jsx --bundle --format=esm --minify --jsx=automatic --loader:.js=jsx \
  --define:process.env.NODE_ENV='"production"' --outfile=dist/assets/app.js
```
(`react` and `react-dom` must be resolvable, e.g. via `NODE_PATH`). `dist/index.html` loads
`/assets/app.js` as a module and `/assets/app.css`.
