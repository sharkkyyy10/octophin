import { resolve } from "node:path";
import { defineConfig } from "vite";

export default defineConfig({
  server: { fs: { allow: [".."] } },
  worker: { format: "es" },
  build: {
    target: "es2022",
    sourcemap: false,
    rollupOptions: {
      input: { main: resolve(__dirname, "index.html"), gpu: resolve(__dirname, "gpu-check.html") },
    },
  },
});
