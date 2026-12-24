#!/bin/bash
# Build the team notes app in Zyth, React, Next.js and SvelteKit, run measure.mjs on each (RUNS
# times in Chromium, throttled; once in Firefox and WebKit, unthrottled) against a fresh
# server.zyth, and print a table of the medians. Needs: ZYTH (default ../../target/release/zyth),
# NODE_MODULES (react, react-dom, esbuild: npm install react@19 react-dom@19 esbuild),
# PLAYWRIGHT_DIR (a node_modules with playwright-core; Playwright's browsers in
# ~/.cache/ms-playwright), CHROME, PLAYWRIGHT_DIR_OTHER (a playwright-core matching the Firefox
# and WebKit downloaded), and npm with the registry for next/ and sveltekit/ (their package.json
# pins the versions; APPS="zyth react" leaves them out). Next.js and SvelteKit pages start with
# inline scripts, so their server runs with a CSP that allows them (CSP_INLINE below).
# Usage: examples/webapp/compare.sh [OUT]   (OUT: a scratch folder, default /tmp/zyth-webapp)
set -euo pipefail
cd "$(dirname "$0")"
ZYTH=${ZYTH:-../../target/release/zyth}
OUT=${1:-/tmp/zyth-webapp}
RUNS=${RUNS:-3}
rm -rf "$OUT" && mkdir -p "$OUT"
APPS=${APPS:-zyth react next sveltekit}
CSP_INLINE="default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:"
"$ZYTH" build --target page --minify app.zyth -o "$OUT/zyth" 2>/dev/null
react/build.sh "$OUT/react"
# Next.js (static export) and SvelteKit (adapter-static): built in a copy with their own install
for fw in next sveltekit; do
  case " $APPS " in *" $fw "*) ;; *) continue ;; esac
  rm -rf "$OUT/src-$fw" && cp -r "$fw" "$OUT/src-$fw"
  (cd "$OUT/src-$fw" && npm install --no-audit --no-fund --loglevel=error >/dev/null && NEXT_TELEMETRY_DISABLED=1 npm run --silent build >/dev/null)
  if [ "$fw" = next ]; then cp -r "$OUT/src-next/out" "$OUT/next"; else cp -r "$OUT/src-sveltekit/build" "$OUT/sveltekit"; fi
done
free_port() { python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
one() { # app browser
  local port; port=$(free_port)
  local csp=""
  case "$1" in next|sveltekit) csp=$CSP_INLINE ;; esac
  if [ -n "$csp" ]; then export CSP="$csp"; else unset CSP; fi
  PORT=$port DIST="$OUT/$1" setsid "$ZYTH" run server.zyth > "$OUT/server.log" 2>&1 &
  local pid=$!
  for _ in $(seq 50); do grep -q "^port" "$OUT/server.log" && break; sleep 0.1; done
  node measure.mjs "http://127.0.0.1:$port/" "$2" | tail -1
  kill -- -"$pid" 2>/dev/null || kill "$pid"
  wait "$pid" 2>/dev/null || true
}
for app in $APPS; do
  for i in $(seq "$RUNS"); do one "$app" chromium >> "$OUT/$app-chromium.jsonl"; done
  for b in firefox webkit; do one "$app" "$b" >> "$OUT/$app-$b.jsonl" || echo "{\"browser\": \"$b\", \"error\": true}" >> "$OUT/$app-$b.jsonl"; done
done
# (lines that are not blank or comments; Svelte files' <!-- --> lines too)
lines() { cat "$@" | grep -cvE '^\s*(//|<!--|$)'; }
node - "$OUT" "$APPS" "$(lines app.zyth)" "$(lines react/app.jsx)" "$(lines next/app/*.jsx next/app/*/page.jsx)" "$(lines sveltekit/src/lib/* sveltekit/src/routes/*.svelte sveltekit/src/routes/*.js sveltekit/src/routes/*/*.svelte)" <<'JS'
const fs = require("fs"), zlib = require("zlib"), path = require("path");
const [out, appList, ...counts] = process.argv.slice(2);
const apps = appList.split(" ").filter(Boolean);
const LINES = { zyth: counts[0], react: counts[1], next: counts[2], sveltekit: counts[3] };
const NAMES = { zyth: "Zyth (zyth.web.ui)", react: "React 19", next: "Next.js 16", sveltekit: "SvelteKit 3 (Svelte 5)" };
const med = (xs) => { const s = xs.filter((x) => typeof x === "number").sort((a, b) => a - b); return s.length ? s[Math.floor(s.length / 2)] : "-"; };
const read = (f) => fs.existsSync(f) ? fs.readFileSync(f, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l)) : [];
const gz = (f) => zlib.gzipSync(fs.readFileSync(f), { level: 9 }).length;
const kb = (n) => (n / 1024).toFixed(1);
const rows = [["", ...apps.map((a) => NAMES[a])]];
rows.push(["page code, lines (not counting blank and comment lines)", ...apps.map((a) => LINES[a])]);
// the JavaScript the first page loads (the files of a Chromium run), as built and gzip -9
const js = (a) => {
  // (files of the build only: Zyth's sign-in may also load the server's /auth/passkey.js after the form shows)
  const run = read(`${out}/${a}-chromium.jsonl`).find((x) => x.first_load?.js_files);
  const files = (run ? run.first_load.js_files : []).filter((f) => fs.existsSync(path.join(out, a, f)));
  const bytes = files.map((f) => fs.readFileSync(path.join(out, a, f)));
  return `${kb(bytes.reduce((n, b) => n + b.length, 0))} (${kb(bytes.reduce((n, b) => n + zlib.gzipSync(b, { level: 9 }).length, 0))}), ${files.length} file${files.length === 1 ? "" : "s"}`;
};
rows.push(["JavaScript of the first page, KB (gzip -9), files", ...apps.map(js)]);
for (const b of ["chromium", "firefox", "webkit"]) {
  const runs = Object.fromEntries(apps.map((a) => [a, read(`${out}/${a}-${b}.jsonl`)]));
  const t = b === "chromium" ? " (throttled)" : " (not throttled)";
  const row = (label, f) => rows.push([`${b}${t}: ${label}`, ...apps.map((a) => med(runs[a].map(f)))]);
  row("sign-in form on screen, ms", (x) => x.first_load?.ready_ms);
  row("first contentful paint, ms", (x) => x.first_load?.fcp_ms);
  if (b === "chromium") row("main thread blocked over 50 ms, ms", (x) => x.first_load?.blocking_ms);
  row("filter 301 notes as you type, ms", (x) => x.filter_update_ms);
  row("another user's 300 notes all shown, ms", (x) => x.live_300_rows_ms);
  if (b === "chromium") row("JavaScript heap at the end, MB", (x) => x.js_heap_mb);
  const bad = (x) => x.error || (x.checks || []).some((c) => c.startsWith("FAILED")) || (x.errors || []).length;
  if (apps.some((a) => runs[a].some(bad))) rows.push([`${b}: runs with a failed check or error`, ...apps.map((a) => String(runs[a].filter(bad).length))]);
}
const sep = "|" + "---|".repeat(apps.length + 1);
console.log(rows.filter((r) => r.slice(1).some((x) => x !== "-")).map((r) => `| ${r.join(" | ")} |`).map((l, i) => (i === 1 ? sep + "\n" + l : l)).join("\n"));
JS
