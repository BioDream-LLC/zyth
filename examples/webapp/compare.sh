#!/bin/bash
# Build the team notes app in Zyth and in React, run measure.mjs on each (RUNS times in
# Chromium, throttled; once in Firefox and WebKit, unthrottled) against a fresh server.zyth, and
# print a table of the medians. Needs: ZYTH (default ../../target/release/zyth), NODE_MODULES
# (react, react-dom, esbuild: npm install react@19 react-dom@19 esbuild), PLAYWRIGHT_DIR (a
# node_modules with playwright-core; Playwright's browsers in ~/.cache/ms-playwright), CHROME,
# and PLAYWRIGHT_DIR_OTHER (a playwright-core matching the Firefox and WebKit downloaded).
# Usage: examples/webapp/compare.sh [OUT]   (OUT: a scratch folder, default /tmp/zyth-webapp)
set -euo pipefail
cd "$(dirname "$0")"
ZYTH=${ZYTH:-../../target/release/zyth}
OUT=${1:-/tmp/zyth-webapp}
RUNS=${RUNS:-3}
rm -rf "$OUT" && mkdir -p "$OUT"
"$ZYTH" build --target page --minify app.zyth -o "$OUT/zyth" 2>/dev/null
react/build.sh "$OUT/react"
free_port() { python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
one() { # app browser
  local port; port=$(free_port)
  PORT=$port DIST="$OUT/$1" setsid "$ZYTH" run server.zyth > "$OUT/server.log" 2>&1 &
  local pid=$!
  for _ in $(seq 50); do grep -q "^port" "$OUT/server.log" && break; sleep 0.1; done
  node measure.mjs "http://127.0.0.1:$port/" "$2" | tail -1
  kill -- -"$pid" 2>/dev/null || kill "$pid"
  wait "$pid" 2>/dev/null || true
}
for app in zyth react; do
  for i in $(seq "$RUNS"); do one "$app" chromium >> "$OUT/$app-chromium.jsonl"; done
  for b in firefox webkit; do one "$app" "$b" >> "$OUT/$app-$b.jsonl" || echo "{\"browser\": \"$b\", \"error\": true}" >> "$OUT/$app-$b.jsonl"; done
done
lines() { grep -cvE '^\s*(//|$)' "$1"; }
node - "$OUT" "$(lines app.zyth)" "$(lines react/app.jsx)" <<'JS'
const fs = require("fs"), zlib = require("zlib");
const [out, zl, rl] = process.argv.slice(2);
const med = (xs) => { const s = xs.filter((x) => typeof x === "number").sort((a, b) => a - b); return s.length ? s[Math.floor(s.length / 2)] : "-"; };
const read = (f) => fs.existsSync(f) ? fs.readFileSync(f, "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l)) : [];
const gz = (f) => zlib.gzipSync(fs.readFileSync(f), { level: 9 }).length;
const kb = (n) => (n / 1024).toFixed(1);
const rows = [["", "Zyth (zyth.web.ui)", "React 19"]];
rows.push(["page code, lines (not counting blank and comment lines)", zl, rl]);
rows.push(["JavaScript, KB (gzip -9)", `${kb(fs.statSync(`${out}/zyth/app.js`).size)} (${kb(gz(`${out}/zyth/app.js`))})`, `${kb(fs.statSync(`${out}/react/app.js`).size)} (${kb(gz(`${out}/react/app.js`))})`]);
for (const b of ["chromium", "firefox", "webkit"]) {
  const z = read(`${out}/zyth-${b}.jsonl`), r = read(`${out}/react-${b}.jsonl`);
  const t = b === "chromium" ? " (throttled)" : " (not throttled)";
  const m = (l, f) => med(l.map(f));
  rows.push([`${b}${t}: sign-in form on screen, ms`, m(z, (x) => x.first_load?.ready_ms), m(r, (x) => x.first_load?.ready_ms)]);
  rows.push([`${b}${t}: first contentful paint, ms`, m(z, (x) => x.first_load?.fcp_ms), m(r, (x) => x.first_load?.fcp_ms)]);
  if (b === "chromium") rows.push([`${b}${t}: main thread blocked over 50 ms, ms`, m(z, (x) => x.first_load?.blocking_ms), m(r, (x) => x.first_load?.blocking_ms)]);
  rows.push([`${b}${t}: filter 301 notes as you type, ms`, m(z, (x) => x.filter_update_ms), m(r, (x) => x.filter_update_ms)]);
  rows.push([`${b}${t}: another user's 300 notes all shown, ms`, m(z, (x) => x.live_300_rows_ms), m(r, (x) => x.live_300_rows_ms)]);
  if (b === "chromium") rows.push([`${b}${t}: JavaScript heap at the end, MB`, m(z, (x) => x.js_heap_mb), m(r, (x) => x.js_heap_mb)]);
  const bad = [...z, ...r].filter((x) => x.error || (x.checks || []).some((c) => c.startsWith("FAILED")) || (x.errors || []).length);
  if (bad.length) rows.push([`${b}: runs with a failed check or error`, String(z.filter((x) => bad.includes(x)).length), String(r.filter((x) => bad.includes(x)).length)]);
}
console.log(rows.filter((r) => !(r[1] === "-" && r[2] === "-")).map((r) => `| ${r.join(" | ")} |`).map((l, i) => (i === 1 ? "|---|---|---|\n" + l : l)).join("\n"));
JS
