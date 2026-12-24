set -eu
g++ -O3 -fno-math-errno -fno-trapping-math -ffp-contract=off -march=native -fPIC -shared -fopenmp -fopt-info-vec-optimized tiled.cpp -o private/tiled.so
