#!/bin/bash
# Build the example's Zyth package and the shared runtime into app/, then the Vite app.
# Usage: examples/webui/build.sh   (then: cd examples/webui/app && npx vite preview, or npm run dev)
set -euo pipefail
cd "$(dirname "$0")"
ZYTH=${ZYTH:-../../target/release/zyth}
rm -rf app/zyth-app app/zyth-runtime app/node_modules/app app/node_modules/@biodream-llc
"$ZYTH" build --target npm-jsx app.zyth -o app/zyth-app
"$ZYTH" build --target npm-runtime -o app/zyth-runtime
cd app
npm install --no-audit --no-fund --silent
npm run build --silent
