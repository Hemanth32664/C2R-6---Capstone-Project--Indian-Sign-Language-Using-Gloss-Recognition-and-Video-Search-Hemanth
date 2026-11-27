#!/bin/bash
# Builds prototype/LANG70_prototype.html: the real frontend (../src) with the prototype overrides on top.
# Needs Node.js; uses `npx esbuild`. Run from anywhere: bash frontend/prototype/build_prototype.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; FE="$(dirname "$HERE")"; TMP="$(mktemp -d)"
cp -r "$FE/src" "$TMP/src" && cp -r "$HERE/overrides/." "$TMP/src/"
cat "$TMP/src/prototype.css" >> "$TMP/src/styles.css"
cd "$FE" && [ -d node_modules/react ] || npm install --no-audit --no-fund
NODE_PATH="$FE/node_modules" npx --yes esbuild "$TMP/src/main.jsx" --bundle --format=iife --minify --jsx=automatic \
  --loader:.js=jsx --define:process.env.NODE_ENV='"production"' --outfile="$TMP/app.js" --log-level=warning
python3 - "$TMP" "$HERE/LANG70_prototype.html" <<'P'
import sys
tmp, out = sys.argv[1], sys.argv[2]
js = open(f"{tmp}/app.js").read().replace("</script", "<\\/script")
css = open(f"{tmp}/app.css").read()
open(out, "w").write('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    f'<title>LANG-70 Frontend Prototype</title><style>{css}</style></head><body><div id="root"></div><script>{js}</script></body></html>')
print("Wrote", out)
P
