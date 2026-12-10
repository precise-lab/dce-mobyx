#!/usr/bin/env bash
# Run the MPI unit tests on 1, 2, ..., MAX_RANKS ranks (default 4).
#
# Usage:
#   conda activate dolfinx
#   ./unit_test/run_tests.sh [max_ranks]

cd "$(dirname "$0")"

MAX_RANKS="${1:-4}"
status=0
for np in $(seq 1 "$MAX_RANKS"); do
    echo "=============== $np rank(s) ==============="
    mpirun -n "$np" python -u test_cartesian_grid_resampler.py || status=1
done
exit $status
