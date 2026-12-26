#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p private
source ../UVLM_S02_T04/env.sh
export PYTHONPATH="$PWD/../UVLM_S02_T04:$PYTHONPATH"
python -m unittest -v test_inflow
