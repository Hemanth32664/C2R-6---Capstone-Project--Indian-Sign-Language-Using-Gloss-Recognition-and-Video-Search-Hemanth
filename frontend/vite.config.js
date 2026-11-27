import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the React app runs on :5173 and forwards API calls and the MediaPipe model files
// (/mediapipe/*.task, served by FastAPI) to the backend on :8000.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": "http://localhost:8000",
      "/mediapipe": "http://localhost:8000",
    },
  },
  build: { outDir: "dist", sourcemap: false },
});
