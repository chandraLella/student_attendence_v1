import fs from "node:fs";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In dev the browser talks only to Vite (port 5173). Vite forwards API and image calls to FastAPI,
// so the session cookie is same-origin and no CORS setup is needed.
const BACKEND = process.env.VITE_BACKEND ?? "http://127.0.0.1:8000";

// Phones only allow camera access over HTTPS. To test on a phone on the same Wi-Fi, make a
// certificate (e.g. `mkcert 192.168.1.20 localhost`) and start with
//   VITE_HTTPS_CERT=./192.168.1.20+1.pem VITE_HTTPS_KEY=./192.168.1.20+1-key.pem npm run dev
const cert = process.env.VITE_HTTPS_CERT, key = process.env.VITE_HTTPS_KEY;
const https = cert && key ? { cert: fs.readFileSync(cert), key: fs.readFileSync(key) } : undefined;

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    host: true,          // reachable from other devices on the network (phones)
    https,
    proxy: {
      "/api": { target: BACKEND, changeOrigin: true },
      "/media": { target: BACKEND, changeOrigin: true },
    },
  },
  build: { outDir: "dist", sourcemap: false },
});
