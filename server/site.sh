#!/bin/sh
# Collect the files that visitors may see in site/, which Cloudflare serves. Everything else in the repository stays out.
set -e
cd "$(dirname "$0")/.."
rm -rf site
for from in . dev; do
  [ -f "$from/index.html" ] || continue
  mkdir -p "site/$from"
  cp -r "$from/index.html" "$from/engine.js" "$from/manifest.json" "$from/data" "$from/brand" "site/$from/"
done
