import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

export default defineConfig(({ mode }) => {
  // Read the project-root .env. These values stay in the dev server process:
  // only the proxy uses the key, it is never bundled into browser code.
  const env = loadEnv(mode, "..", "NPL_RAG_");
  const apiKey = env.NPL_RAG_API_KEY;

  return {
    plugins: [react()],
    server: {
      port: 5173,
      proxy: {
        "/api": {
          target: env.NPL_RAG_UI_API_URL || "http://localhost:8000",
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/api/, ""),
          headers: apiKey ? { "X-API-Key": apiKey } : {},
        },
      },
    },
  };
});
