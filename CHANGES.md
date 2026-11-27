# LANG-70 — changes in this version

## Fixes
| Problem | Cause | Fix |
| --- | --- | --- |
| Live camera never recognised anything | The app was opened in a browser pane that blocks the camera | Use the app in Chrome / Safari / Edge at http://localhost:8000 |
| Live camera answered BIRD, FAMILY, OFFICE… for every sign | Webcam frames are 4:3, the models were trained on 16:9 INCLUDE videos; landmark y-values were squashed | Browser rescales landmarks to the 16:9 training geometry and asks the camera for 16:9 (`frontend/src/mediapipe.js`). On 60 INCLUDE test videos: 40/60 → 53/60 |
| Signs often missed in live mode | 1.5 s windows cut signs that take 2.5–4.7 s | Time-based 2.5 s windows (`Live.jsx`); Teach recordings are 2.5 s too. 27/30 → 30/30 signs found |
| Answers outside the Sign guide | The INCLUDE model chooses among 94 signs | App limited to the Sign-guide signs (`data/metadata/active_signs.txt`); the model answers only when the movement really looks like a guide sign. Wrong labels on other signs: 57/60 → 1/60 |
| Search found nothing for guide signs without INCLUDE videos | Search only covered the video library | Search covers all guide signs and shows their animation |
| Review queue flooded (~1.4 items per second of live signing) | Every live window was queued for review | Live windows are stored as `live`, not `pending` |
| No way to tell why a live window was rejected | Reasons were not shown | Live page shows hands / shoulders / guide-match / confidence checks for each window; the server log records the same numbers (no images or landmarks) |
| Live camera: hands and shoulders 100% visible, yet every window "not a guide sign" (0.1–1.7%) | INCLUDE signers stand in full view; at a desk webcam the legs are off-screen and the view is tighter. Measured on real waist-up / chest-up crops of the test videos: the original model recognised only 4–5 of 11 guide signs | New model `transformer_webcam` (`scripts/train_webcam_model.py`): lower body removed, trained on full + simulated webcam views. Real crops: waist-up 4:3 5/11 → 10/11, chest-up 4:3 4/11 → 9/11, chest-up 16:9 4/11 → 10/11, full view 10/11 → 11/11; other signs wrongly labelled 0/30 for both. Served automatically (best validation score); video search keeps the model its index was built with |
| Live windows not explained in the log | — | The log also records the model's own top guess (`model_top`) |
| Landmark extraction could hang forever if a worker died | `multiprocessing.Pool` | `ProcessPoolExecutor` + resumable re-runs |
| Tests wrote into the real `data/` folder | Test isolation depended on test-file order | Isolation moved to `tests/conftest.py` |
| "GOOD" alone translated as "Is good." | Grammar rule | Lone adjective → "Good." |

## New in this release
- **High-accuracy training ("Best accuracy — fine-tune", now the default on Train).** Starts from the webcam model
  (1,764 INCLUDE videos) and continues on INCLUDE + your recordings; each recording becomes 25 varied copies (sign
  off-centre in the window, hands lost for a stretch, faster/slower). Keeps all INCLUDE signs; works with one recorded
  sign. Measured on the first real recordings (HELLO ×14, SEE YOU LATER ×15, GOOD ×5): held-out recordings 9/9,
  live-style variants 89/90, other INCLUDE signs wrongly accepted 0/80, INCLUDE test accuracy kept at 95.8%;
  ~3 minutes on a laptop CPU. Progress bar and per-sign accuracy on the Teach page (`ml/training/finetune.py`).
- **More reliable hand tracking in the browser.** Lower MediaPipe confidence thresholds (hands 0.3, pose 0.4) keep
  hands tracked through fast movement; live windows had lost the hands in 20–84% of frames.
- **User and admin login.** Accounts with hashed passwords (PBKDF2-SHA256, 310k rounds) and HttpOnly session
  cookies (7 days); 5 wrong passwords lock a username for 60 s. Anyone can create a *user* account. A first *admin*
  (username `lang`, password `lang@123`, or `LANG70_ADMIN_USER` / `LANG70_ADMIN_PASSWORD`) is created on first
  start. **Users** page: make admin / make user, disable, reset password.
  - Public: Home, Sign guide, Search, Translate.
  - User login: Live camera, Upload a video, Search by video, recording, custom words.
  - Admin: Train, Review, Dashboard, Users, deleting recordings. The `X-Admin-Token` header still works for scripts.
- **Custom words.** On *Teach & custom words*, any user can add a word or phrase (type, how it is signed,
  translations in Hindi/Telugu/Tamil/Kannada), record it, and an admin trains it. Custom words join recognition,
  translation and search at once (`data/metadata/custom_signs.csv`); the creator may share a stick-figure demo of
  their recording in Search (body and hand points only, never the face). Creators and admins can remove words.
- **Videos in search.** Every result plays inline: the sign-guide animation plus real INCLUDE clips as small looping
  previews (centred 4:3, 480 px, no sound, ~50 KB instead of ~20 MB; made by ffmpeg on first view and cached in
  `data/previews/`, original still one click away), or the custom word's demo.
- **New interface.** Sidebar navigation grouped Learn / Recognise / Train / Administration, top bar with account
  menu, redesigned Home, sign-in page, cards, tables and forms; works on phones (slide-out menu); High contrast and
  Large text kept.

## Earlier additions
- **Sign guide** page: 14 signs with looping animations and step-by-step instructions —
  Yes, No, Good, Bye, Stop, Water, Sorry, Thank you, Hello, Namaste, Good morning, Good night, How are you?, What are you doing?
  Hello, How are you?, Thank you, Good morning and Good night use real INCLUDE video and work without training.
- Quick-pick buttons and a sign dropdown on **Teach signs**; sign buttons on **Translate**; "Signs to try" on **Live camera**.
- `scripts/make_sign_animations.py` (animations: MP4 for the app, GIF in `docs/sign_animations/`) and
  `scripts/make_sign_guides.py` (step pictures).

## Settings
- `data/metadata/active_signs.txt` — the signs the app uses. Nothing else was deleted.
- `LANG70_ALL_SIGNS=1` — use the full vocabulary again.
- `LANG70_MIN_ACTIVE_MASS` (default 0.3) — how strongly a movement must look like a guide sign.

## Run
macOS: double-click `start_mac.command`, then open http://localhost:8000 in Chrome. Admin token: `lang@admin`.
Tests: `python -m pytest -q tests` (48 pass).
