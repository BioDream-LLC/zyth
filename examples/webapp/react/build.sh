#!/bin/bash
# Build the React version of the team notes app into OUT (default dist-react): React 19 and
# react-dom from NODE_MODULES (an npm install of react, react-dom and esbuild), minified by
# esbuild for production. Usage: NODE_MODULES=/path/to/node_modules examples/webapp/react/build.sh [OUT]
set -euo pipefail
cd "$(dirname "$0")"
OUT=${1:-dist-react}
NM=${NODE_MODULES:?set NODE_MODULES to a node_modules with react, react-dom and esbuild}
mkdir -p "$OUT"
NODE_PATH="$NM" "$NM/.bin/esbuild" app.jsx --bundle --minify --format=esm --jsx=automatic --define:process.env.NODE_ENV='"production"' --outfile="$OUT/app.js" --log-level=warning
cp index.html "$OUT/index.html"
