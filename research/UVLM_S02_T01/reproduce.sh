#!/bin/bash
# Run in the repository root with a verified, authorized archive.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
pkg=research.UVLM_S02_T01
config=${1:?expected local configuration}
out=${2:?expected new output directory}
mkdir "$out"
python -m unittest -v "$pkg.test_work"
python -m "$pkg.work" "$config" "$out/series"
python -m "$pkg.report" "$config" "$out/series" "$out/summary"
python -m "$pkg.evidence" "$config" "$out/series" "$out/summary"
