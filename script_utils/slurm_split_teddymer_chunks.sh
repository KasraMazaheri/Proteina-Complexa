#!/bin/bash
#SBATCH --job-name=ted_split
#SBATCH --partition=xeon-p8
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --output=/home/gridsan/mmorsy/proteins_project/Proteina-Complexa/logs/ted_split_%j.log
#SBATCH --error=/home/gridsan/mmorsy/proteins_project/Proteina-Complexa/logs/ted_split_%j.log

set -euo pipefail
cd /home/gridsan/mmorsy/proteins_project/Proteina-Complexa

source env.sh

echo "=== Teddymer chunk split ==="
echo "Node  : $(hostname)"
echo "Start : $(date)"
echo

.venv/bin/python script_utils/split_teddymer_chunks.py --n-chunks 40

echo
echo "=== Done : $(date) ==="
