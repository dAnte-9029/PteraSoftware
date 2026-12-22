#!/usr/bin/env bash
set -euo pipefail
# Run from research/A1 after activating the isolated Python environment.
source env.sh
cfg=${1:-example.json}
out=${2:-/tmp/fsi-demo}
mkdir -p "$out"
python probe.py >"$out/probe.log"
python run.py "$cfg" "$out" "${3:-}" | tee "$out/cases.log"
python dynamic.py "$out" | tee "$out/transient.log"
python sample.py "$out"
python verify.py "$out" >"$out/check.json"
python summary.py "$out"
python view.py "$out"
if [[ ${BROWSER:-0} == 1 ]]; then python browser.py "$out"; fi
