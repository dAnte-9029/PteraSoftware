set -eu
source ../UVLM_S02_T04/env.sh
export PYTHONPATH="$PWD/../UVLM_S02_T04:$PYTHONPATH"
export WAKE_THREADS=2
python -B ../A2_5/test_geometry.py
python -B ../A3_1a/test_replay.py
python -B ../A3_1b/test_continuous.py
python -B -m unittest -v research.UVLM_S02_T01.test_work test_feedback test_study test_incidence test_memory
