import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { copyFileSync, mkdirSync, existsSync } from "node:fs";
import { resolve } from "node:path";

export default defineConfig({
  plugins: [
    react(),
    {
      name: "copy-public-icon",
      closeBundle() {
        const src = resolve(__dirname, "public");
        const dest = resolve(__dirname, "../app/static");
        mkdirSync(dest, { recursive: true });
        for (const file of ["icon.svg"]) {
          if (existsSync(resolve(src, file))) {
            copyFileSync(resolve(src, file), resolve(dest, file));
          }
        }
      },
    },
  ],
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/static": "http://127.0.0.1:8000",
    },
  },
  build: {
    outDir: "../app/static",
    emptyOutDir: true,
    assetsDir: "assets",
  },
});
