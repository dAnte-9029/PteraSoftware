#!/usr/bin/env bash
set -eu
source ../A1/env.sh
for batch in mass base extra; do
 python -u run.py "$1" "$2" "$batch" 10 || echo "Review $batch failures"
done
