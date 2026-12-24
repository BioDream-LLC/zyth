// The team notes app in SvelteKit: every page prerendered into build/ (adapter-static), served
// by the same server.zyth as the other versions (its API, sessions and live list).
import { sveltekit } from "@sveltejs/kit/vite";
import adapter from "@sveltejs/adapter-static";
import { defineConfig } from "vite";

export default defineConfig({ plugins: [sveltekit({ adapter: adapter({ pages: "build", assets: "build" }) })] });
