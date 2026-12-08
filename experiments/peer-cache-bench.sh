#!/bin/bash
#SBATCH -J peer-cache-bench
#SBATCH -o peer-cache-bench-%j.out
#SBATCH --nodes=128
#SBATCH --partition=general
#SBATCH --time=0-00:20:00
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --account=pn72pu
#SBATCH --switches=1
#SBATCH --ear=off

# Cache hypothesis for flat async SRS at n=2^22, p=6144: per-destination state (~p peers) only gets expensive
# when the local data evicts it. Reading key (us_per_msg, K=7 records/message as in kascade n22 p6144):
#  - all-peers cost jumps from p=3072 to 6144 only with log2n=22 (not -1/16)  -> cache pressure x peers (hypothesis)
#  - jumps already without data (log2n=-1)                                    -> pure MPI/psm2 cost at scale
#  - grid peers stay cheap at the same message size                           -> per-peer state, not message size
# touch_us_per_msg is the local data access alone; subtract it to get the communication part.
# Submit from the kascade root: sbatch experiments/peer-cache-bench.sh   (~20 node-hours)

module restore kascade
module load slurm_setup

ROOT=$(pwd)
OUT=$ROOT/experiment_data/peer-cache-bench
mkdir -p "$OUT"
BIN=$OUT/peer-cache-bench-$SLURM_JOB_ID
mpicxx -O3 -std=c++17 -march=native -o "$BIN" "$ROOT/experiments/peer-cache-bench.cpp" || exit 1
echo "[LOG] JobID=${SLURM_JOB_ID} Nodes=${SLURM_JOB_NODELIST}"

for p in 3072 6144; do
  for peers in all grid; do
    for log2n in -1 16 20 22; do
      I_MPI_PIN_CELL=core I_MPI_PIN_DOMAIN=1:compact I_MPI_JOB_TIMEOUT=120 mpiexec -n $p --perhost 48 \
        "$BIN" 200000 $log2n 7 $peers | grep RESULT | tee -a "$OUT/results-$SLURM_JOB_ID.txt"
    done
  done
done
