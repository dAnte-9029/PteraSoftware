#!/usr/bin/env bash
set -euo pipefail
source research/env.sh
python research/environment.py >research/results/environment.txt
d=$(mktemp -d)
echo "Official work directory $d"
bash research/official.sh "$d"
taskset -c 12 python research/run.py P
taskset -c 14 python research/run.py F
python research/bench.py
for experiment in neighbors ports drift probes; do
    NUMBA_NUM_THREADS=3 taskset -c 12,14 python "research/$experiment.py"
done
NUMBA_NUM_THREADS=3 taskset -c 12,14 python research/ports.py check
for experiment in sensitivity static structure observation analyze view figures; do
    python "research/$experiment.py"
done
python research/cache_audit.py "$d"
python research/verify.py
for family in free_flight aeroelastic; do
    python -m unittest discover -s tests/integration -p "test_${family}_unsteady_ring_vortex_lattice_method.py" -v
done
