#!/bin/sh
# Build feature_reference.pdf from feature_reference.tex into ../../docs/.
# LaTeX aux files are kept in a temp dir so the folder stays clean.
set -e
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$here"
for i in 1 2; do
  pdflatex -interaction=nonstopmode -halt-on-error \
           -output-directory="$tmp" feature_reference.tex >"$tmp/pass$i.log" 2>&1 \
    || { tail -40 "$tmp/pass$i.log"; exit 1; }
done
out="$here/../../docs"
cp "$tmp/feature_reference.pdf" "$out/"
echo "wrote $(cd "$out" && pwd)/feature_reference.pdf"
