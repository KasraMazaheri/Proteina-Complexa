#!/bin/bash
#SBATCH --job-name=ted_gen
#SBATCH --partition=xeon-g6-volta
#SBATCH --array=0-7
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:volta:1
#SBATCH --mem=64G
#SBATCH --time=4-00:00:00
#SBATCH --output=/home/gridsan/mmorsy/proteins_project/Proteina-Complexa/logs/ted_gen_%A_%a.log
#SBATCH --error=/home/gridsan/mmorsy/proteins_project/Proteina-Complexa/logs/ted_gen_%A_%a.log

set -euo pipefail
cd /home/gridsan/mmorsy/proteins_project/Proteina-Complexa

source env.sh

CHUNK=$SLURM_ARRAY_TASK_ID

echo "=== Teddymer binder generation ==="
echo "Node  : $(hostname)"
echo "Chunk : ${CHUNK}"
echo "Start : $(date)"
echo

.venv/bin/python generate_teddymer_binders.py \
    data.chunk=${CHUNK} \
    generation.batch_size=8

echo
echo "=== Done : $(date) ==="
