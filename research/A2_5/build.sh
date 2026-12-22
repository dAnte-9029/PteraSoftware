set -eu
export PYTHONPATH="$VIRTUAL_ENV/a2build:${PYTHONPATH:-}"
g++ -O3 -DNDEBUG -std=c++17 -shared -fPIC -I"${EIGEN:-/usr/include/eigen3}" $(python -m pybind11 --includes) contact.cpp -o contact.so
