#!/bin/bash
#SBATCH -J hfi1-counters
#SBATCH -o hfi1-counters-%j.out
#SBATCH --partition=general
#SBATCH --time=0-00:10:00
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --account=pn72pu
#SBATCH --switches=1
#SBATCH --ear=off

# Does flat async SRS (n=2^22/rank) overflow the Omni-Path receive queues or drop/resend packets?
# Reads every hfi1 sysfs counter on every node before and after each run (nodes are exclusive, so the
# difference is this run). Same command lines as sparse-ruling-set-flat-async-nic (sync c0, async c1).
# Submit from the kascade root: sbatch --nodes=64 experiments/hfi1-counters.sh   (p=3072)
#                               sbatch --nodes=128 experiments/hfi1-counters.sh  (p=6144)

module restore kascade
module load slurm_setup

ROOT=$(pwd)
RANKS=$((SLURM_JOB_NUM_NODES * 48))
OUT=$ROOT/experiment_data/hfi1-counters/p${RANKS}-${SLURM_JOB_ID}
mkdir -p "$OUT"
echo "[LOG] JobID=${SLURM_JOB_ID} Nodes=${SLURM_JOB_NODELIST} Ranks=${RANKS} Out=${OUT}"

snapshot() {  # $1 = tag; one file per node: path<TAB>value
  srun --ntasks-per-node=1 --ntasks="$SLURM_JOB_NUM_NODES" bash -c '
    for f in /sys/class/infiniband/hfi1_0/ports/1/counters/* /sys/class/infiniband/hfi1_0/ports/1/hw_counters/* /sys/class/infiniband/hfi1_0/hw_counters/*; do
      v=$(cat "$f" 2>/dev/null) && printf "%s\t%s\n" "${f#/sys/class/infiniband/hfi1_0/}" "$v"
    done > '"$OUT"'/$(hostname)-'"$1"'.tsv'
}

COMMON=(--kagen_option_string "type=path;permute;n=$((RANKS * 4194304))" --statistics-level "extensive-reduced-output"
  --input-processing "none" --verify-level "0" --iterations "5" --algorithm "SparseRulingSet"
  --sparse-ruling-set-sync-locality-aware --sparse-ruling-set-reverse-list-locality-aware --sparse-ruling-set-post-invert
  --sparse-ruling-set-base-algorithm "SparseRulingSet" --sparse-ruling-set-cache-owners --sparse-ruling-set-use-local-contraction
  --pointer-doubling-fallback-allgather-size-ratio "3" --sparse-ruling-set-ruler-selection "ultimate-sanders"
  --sparse-ruling-set-ultimate-sanders-factor "2.0" --sparse-ruling-set-spawn)

for arm in sync async; do
  extra=(); [ "$arm" = async ] && extra=(--sparse-ruling-set-async)
  snapshot "$arm-before"
  echo "[LOG] Starting $arm"
  I_MPI_PIN_CELL=core I_MPI_PIN_DOMAIN=1:compact I_MPI_JOB_TIMEOUT=240 mpiexec -n "$RANKS" --perhost 48 \
    "$ROOT/build/bench/kascade" "${COMMON[@]}" "${extra[@]}" --output-file "$OUT/$arm"
  echo "[LOG] Finished $arm"
  snapshot "$arm-after"
done
