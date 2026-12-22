#!/usr/bin/env bash
set -eu
export PYTHONPATH="${VIRTUAL_ENV}/a2build:${PYTHONPATH:-}"
g++ -O3 -ffast-math -fno-finite-math-only -fPIC -shared -fopenmp -DNDEBUG -DEIGEN_DONT_PARALLELIZE -std=c++17 -I"${EIGEN:-/usr/include/eigen3}" $(python -m pybind11 --includes) kernel.cpp -o "$VIRTUAL_ENV/$(python -c 'import sysconfig;print(sysconfig.get_path("platlib").split(sysconfig.get_path("data")+"/")[-1])')/frame2.so"
