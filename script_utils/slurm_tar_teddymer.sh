#!/bin/bash
#SBATCH --job-name=ted_tar
#SBATCH --partition=xeon-p8
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --output=/home/gridsan/mmorsy/proteins_project/Proteina-Complexa/logs/ted_tar_%j.log
#SBATCH --error=/home/gridsan/mmorsy/proteins_project/Proteina-Complexa/logs/ted_tar_%j.log

set -euo pipefail

STRUCTS=/home/gridsan/mmorsy/proteins_project/Proteina-Complexa/assets/target_data/latent_train_parquet_files/teddymer_structures
OUT=/home/gridsan/mmorsy/proteins_project/Proteina-Complexa/assets/target_data/latent_train_parquet_files/teddymer_structures.tar.gz

echo "=== Teddymer tar.gz ==="
echo "Node  : $(hostname)"
echo "Start : $(date)"
echo "Files : $(ls "$STRUCTS" | wc -l)"
echo

tar -czf "$OUT" -C "$(dirname "$STRUCTS")" "$(basename "$STRUCTS")"

echo
echo "Size  : $(du -sh "$OUT" | cut -f1)"
echo "=== Done : $(date) ==="
