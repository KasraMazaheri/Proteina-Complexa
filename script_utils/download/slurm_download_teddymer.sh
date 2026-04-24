#!/bin/bash
#SBATCH --job-name=teddymer_dl
#SBATCH --partition=download
#SBATCH --nodelist=dtn-1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/home/gridsan/mmorsy/proteins_project/Proteina-Complexa/logs/teddymer_dl_%j.log
#SBATCH --error=/home/gridsan/mmorsy/proteins_project/Proteina-Complexa/logs/teddymer_dl_%j.log

set -euo pipefail
cd /home/gridsan/mmorsy/proteins_project/Proteina-Complexa

source env.sh

echo "=== Teddymer download ==="
echo "Node  : $(hostname)"
echo "Start : $(date)"
echo

.venv/bin/python script_utils/download/download_teddymer.py \
  --concurrency 50 \
  --retries 5 \
  --timeout 60

echo
echo "=== Done : $(date) ==="
