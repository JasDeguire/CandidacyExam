#!/usr/bin/env bash
# Build both versions of the presentation:
#   slides.pdf        - audience version (share this one)
#   slides_notes.pdf  - presenter version, slide + speaker notes side by side
set -euo pipefail
cd "$(dirname "$0")"
latexmk -pdf -interaction=nonstopmode slides.tex
latexmk -pdf -interaction=nonstopmode slides_notes.tex
echo "Built slides.pdf and slides_notes.pdf"
