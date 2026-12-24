# Source from this directory with the structural environment active.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 NUMBA_NUM_THREADS=2
export NUMBA_CACHE_DIR=$PWD/private/cache MPLCONFIGDIR=$PWD/private/mpl
export PYTHONPATH="$PWD:$PWD/../A2:$PWD/../A1:$PWD/../A2_5:$PWD/../A3_1a:$PWD/../UVLM_S02_T01:$PWD/../..:$PWD/../../.venv-a0/lib/python3.11/site-packages"
