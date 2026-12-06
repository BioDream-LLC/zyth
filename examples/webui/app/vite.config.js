import { defineConfig } from "vite";

// the Zyth package waits for its WebAssembly half with top-level await
export default defineConfig({ build: { target: "es2022" } });
