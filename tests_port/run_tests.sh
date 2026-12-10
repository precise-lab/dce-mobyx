#!/usr/bin/env bash
# Verify the mobyx port against the legacy moby stack, then exercise the
# pipeline scripts end to end.
#
# Needs both conda environments:
#   dolfin   -- FEniCS 2019.1 + hIPPYlib + moby   (reference)
#   dolfinx  -- FEniCSx 0.10 + mobyx              (port under test)
#
# Usage:  ./run_tests.sh [max_ranks]      (default 4)

set -e
cd "$(dirname "$0")"

MAX_RANKS="${1:-4}"
LEGACY_ENV="${LEGACY_ENV:-dolfin}"
PORT_ENV="${PORT_ENV:-dolfinx}"

run_legacy() { conda run --no-capture-output -n "$LEGACY_ENV" "$@"; }
run_port()   { conda run --no-capture-output -n "$PORT_ENV" "$@"; }

echo "=============================================================="
echo " 1. fixtures"
echo "=============================================================="
run_port python make_fixtures.py -o fixtures
run_port python make_mesh.py -f fixtures/phantom_anatomy_0.h5 -o fixtures/mesh.npz

echo
echo "=============================================================="
echo " 2. legacy reference (env: $LEGACY_ENV)"
echo "=============================================================="
run_legacy python legacy_reference.py 2>&1 | grep -v "JIT\|Ignoring precision"

echo
echo "=============================================================="
echo " 3. port vs legacy (env: $PORT_ENV), 1..$MAX_RANKS ranks"
echo "=============================================================="
for np in $(seq 1 "$MAX_RANKS"); do
    echo "--- $np rank(s) ---"
    run_port mpirun -n "$np" python compare_to_legacy.py | tail -4
done

echo
echo "=============================================================="
echo " 4. pipeline scripts end to end"
echo "=============================================================="
rm -rf run && mkdir -p run/p0 run/indicator
cp fixtures/phantom_anatomy_0.h5 fixtures/motion_vectors.h5 run/
cd run

run_port python ../../pipeline2/generate_mesh_structured.py \
    -f phantom_anatomy_0.h5 -o moby_mesh.xdmf --zmin 2 --zmax 38

SMALL=(--fov 0 19.2 0 19.2 3 21 -N 24 24 30 --start-time 0 --end-time 0.5)

for np in 1 2; do
    echo "--- run_optical_model.py, $np rank(s) ---"
    rm -rf p0 indicator && mkdir -p p0 indicator
    run_port mpirun -n "$np" python ../../pipeline2/run_optical_model.py \
        -m moby_mesh.xdmf -d motion_vectors.h5 -p 1 "${SMALL[@]}" | grep -E "^Index"
    cp p0/p0_00001.h5 "p0_np${np}.h5"
done

echo "--- parallel vs serial agreement ---"
run_port python -c "
import h5py, numpy as np
a = h5py.File('p0_np1.h5')['p0'][:]
b = h5py.File('p0_np2.h5')['p0'][:]
e = np.max(np.abs(a-b))/max(np.max(np.abs(a)), 1e-300)
print(f'p0 relerr (2 ranks vs serial) = {e:.3e}')
assert e < 1e-6, e
print('OK')
"

echo
echo "=============================================================="
echo " all tests completed"
echo "=============================================================="
