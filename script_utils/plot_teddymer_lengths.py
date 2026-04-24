#!/usr/bin/env python3
"""
Sample 500 Teddymer dimers and plot the per-chain length distribution
(number of Cα atoms per chain).
"""

import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# ── Locate downloaded structures ──────────────────────────────────────────────

data_path      = os.environ.get("DATA_PATH", "assets/target_data")
structures_dir = Path(data_path) / "latent_train_parquet_files" / "teddymer_structures"

pdbs = sorted(structures_dir.glob("*.pdb"))
print(f"Found {len(pdbs):,} structures in {structures_dir}")

random.seed(42)
sample = random.sample(pdbs, min(500, len(pdbs)))

# ── Count Cα per chain ────────────────────────────────────────────────────────

chain_lengths: list[int] = []

for pdb in sample:
    counts: dict[str, int] = {}
    with open(pdb) as fh:
        for line in fh:
            if line[:6] in ("ATOM  ", "HETATM") and line[12:16].strip() == "CA":
                chain = line[21]
                counts[chain] = counts.get(chain, 0) + 1
    chain_lengths.extend(counts.values())

chain_lengths = np.array(chain_lengths)
print(f"Chains measured : {len(chain_lengths):,}")
print(f"  mean  : {chain_lengths.mean():.1f}")
print(f"  median: {np.median(chain_lengths):.1f}")
print(f"  p25   : {np.percentile(chain_lengths, 25):.1f}")
print(f"  p75   : {np.percentile(chain_lengths, 75):.1f}")
print(f"  min   : {chain_lengths.min()}")
print(f"  max   : {chain_lengths.max()}")

# ── Plot ──────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(8, 5))

ax.hist(chain_lengths, bins=50, color="steelblue", edgecolor="white", linewidth=0.4)
ax.axvline(chain_lengths.mean(),   color="crimson",  linestyle="--", linewidth=1.5,
           label=f"mean = {chain_lengths.mean():.0f}")
ax.axvline(np.median(chain_lengths), color="orange", linestyle=":",  linewidth=1.5,
           label=f"median = {np.median(chain_lengths):.0f}")

ax.set_xlabel("Chain length (# Cα atoms)", fontsize=13)
ax.set_ylabel("Count", fontsize=13)
ax.set_title("Per-chain length distribution — 500 sampled Teddymer dimers", fontsize=13)
ax.legend(fontsize=11)
ax.spines[["top", "right"]].set_visible(False)

out = Path("teddymer_chain_lengths.png")
fig.tight_layout()
fig.savefig(out, dpi=150)
print(f"\nSaved plot → {out.resolve()}")
plt.show()
