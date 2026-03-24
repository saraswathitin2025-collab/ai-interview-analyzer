import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

/**
 * Dev server proxies /api to FastAPI so the browser can call same-origin /api/analyze.
 */
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
      "/health": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});
