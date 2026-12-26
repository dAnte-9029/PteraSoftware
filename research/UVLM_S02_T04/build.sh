set -eu
mkdir -p private
test ! -e private/tiled.so
g++ -O3 -fno-math-errno -fno-trapping-math -ffp-contract=off -march=native \
  -fPIC -shared -fopenmp ../UVLM_S02_T03/tiled.cpp -o private/tiled.so
