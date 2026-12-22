#!/usr/bin/env bash
set -euo pipefail
source ../A1/env.sh
dir=${1:-/tmp/frame-demo}
python example.py "$dir/input"
python validate.py "$dir/input/W4.json" >"$dir/check.txt"
python run.py "$dir/input" "$dir" demo
python analysis.py "$dir"
python view.py "$dir" "Demo*_*"
if [[ ${BROWSER:-0} = 1 ]]; then python browser.py "$dir"; fi
