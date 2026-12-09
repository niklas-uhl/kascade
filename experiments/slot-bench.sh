#!/bin/bash
#SBATCH -J slot-bench
#SBATCH -o slot-bench-%j.out
#SBATCH --nodes=128
#SBATCH --partition=general
#SBATCH --time=0-00:40:00
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --account=pn72pu
#SBATCH --switches=1
#SBATCH --ear=off

# How many sends in flight per rank can MPI on SuperMUC-NG use? Message rate against S (BriefKAsten's
# num_request_slots) at p=6144, with S receives kept posted as BriefKAsten's PersistentReceiver does.
# Reading key (kmsg_per_s per rank):
#  - the knee, where more slots stop paying, is the machine's slot count; compare it with the kascade and KaCCv2 sweeps
#  - the same knee for all and grid peers and both sizes -> a property of the machine, not of the traffic
#  - poll_us_max growing with S -> testing more requests costs (why 128 slots was slower in kascade)
# K=7 (112 B) is kascade's flat async message at n=2^22, K=128 (2 KiB) a full aggregation buffer.
# Window 4096 ~ kascade's ~2.9k active rulers per rank; window 64 + probe/8 slots repeats peer-cache-bench (log2n=-1).
# Submit from the kascade root: sbatch experiments/slot-bench.sh   (~30-85 node-hours)

module restore kascade
module load slurm_setup

ROOT=$(pwd)
OUT=$ROOT/experiment_data/slot-bench
mkdir -p "$OUT"
BIN=$OUT/slot-bench-$SLURM_JOB_ID
mpicxx -O3 -std=c++17 -march=native -o "$BIN" "$ROOT/experiments/slot-bench.cpp" || exit 1
echo "[LOG] JobID=${SLURM_JOB_ID} Nodes=${SLURM_JOB_NODELIST}"

P=6144
run() {
  I_MPI_PIN_CELL=core I_MPI_PIN_DOMAIN=1:compact I_MPI_JOB_TIMEOUT=120 mpiexec -n $P --perhost 48 \
    "$BIN" "$@" | grep RESULT | tee -a "$OUT/results-$SLURM_JOB_ID.txt"
}

# controls first: peer-cache-bench's setup, then the same window with posted receives
run 200000 7 all 8 probe 64
run 200000 7 all 8 persistent 64
run 200000 7 all 32 persistent 64
# the sweep
for K in 7 128; do
  for peers in all grid; do
    for S in 4 8 16 32 64 128; do
      run 200000 $K $peers $S persistent 4096
    done
  done
done
