#!/usr/bin/env bash
# Full MCX vs diffusion-approximation validation.
#
# Runs the Monte Carlo reference once and three DA source models against it:
# the boundary influx the pipeline uses, an internal source deposited one
# transport mean free path inside the tissue, and the δ-Eddington model, whose
# collimated beam is solved for with DG1.
#
#   ./run_all.sh [downsample] [nphoton] [mpi_ranks]
#
# Needs the `dolfinx` conda environment (dolfinx + mobyx + pmcx) and a CUDA GPU.

set -e
cd "$(dirname "$0")"

DS="${1:-2}"          # phantom coarsening factor (1 = native 0.15 mm)
NPHOTON="${2:-5e8}"
RANKS="${3:-16}"
OUT="${OUT:-out}"
ENV_NAME="${ENV_NAME:-dolfinx}"

run() { conda run --no-capture-output -n "$ENV_NAME" "$@"; }

mkdir -p "$OUT"

echo "=============================================================="
echo " 1. shared problem definition (geometry + optical properties)"
echo "=============================================================="
run mpirun -n "$RANKS" python prepare.py --downsample "$DS" --out "$OUT/setup"

echo
echo "=============================================================="
echo " 2. Monte Carlo reference (MCX)"
echo "=============================================================="
run python run_mcx.py --setup "$OUT/setup" --nphoton "$NPHOTON"

echo
echo "=============================================================="
echo " 3a. diffusion approximation, diffuse influx at the surface"
echo "=============================================================="
run mpirun -n "$RANKS" python run_da.py --setup "$OUT/setup" --source robin

echo
echo "=============================================================="
echo " 3b. diffusion approximation, internal source one mfp deep"
echo "=============================================================="
run mpirun -n "$RANKS" python run_da.py --setup "$OUT/setup" --source internal

echo
echo "=============================================================="
echo " 3c. δ-Eddington: DG1 collimated beam + P1 diffusion"
echo "=============================================================="
run mpirun -n "$RANKS" python run_dEdd.py --setup "$OUT/setup"

echo
echo "=============================================================="
echo " 4. comparison"
echo "=============================================================="
run python compare.py --setup "$OUT/setup" --figdir figures
