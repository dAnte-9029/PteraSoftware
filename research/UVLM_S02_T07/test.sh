#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p private
source ../UVLM_S02_T04/env.sh
export PYTHONPATH="$PWD/../UVLM_S02_T06:$PWD/../UVLM_S02_T04:$PYTHONPATH"
export NUMBA_NUM_THREADS=1
python -m unittest -v test_stepper test_inflow
