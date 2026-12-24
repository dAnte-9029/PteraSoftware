set -eu
mkdir -p private
g++ -O3 -fno-math-errno -fno-trapping-math -ffp-contract=off -march=native -fPIC -shared -fopenmp -fopt-info-vec-optimized kernel.cpp -o private/wake.so
