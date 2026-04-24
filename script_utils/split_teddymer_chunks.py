#!/usr/bin/env python3
"""
Split the Teddymer structures directory into N equally-sized parquet chunks.

Writes:
  ${DATA_PATH}/latent_train_parquet_files/ted_dimers_chunk_{00..N-1}.parquet
  ${DATA_PATH}/latent_train_parquet_files/ted_dimers.parquet   (full index)

Each parquet has columns: example_id, path
"""

import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from loguru import logger

load_dotenv()


def main() -> None:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--n-chunks", type=int, default=24)
    p.add_argument("--structures-dir", default=None,
                   help="Defaults to ${DATA_PATH}/latent_train_parquet_files/teddymer_structures")
    p.add_argument("--output-dir", default=None,
                   help="Defaults to ${DATA_PATH}/latent_train_parquet_files")
    args = p.parse_args()

    data_path     = os.environ.get("DATA_PATH", "assets/target_data")
    parquet_dir   = Path(args.output_dir or os.path.join(data_path, "latent_train_parquet_files"))
    structures_dir = Path(args.structures_dir or parquet_dir / "teddymer_structures")

    logger.info(f"Scanning {structures_dir} …")
    # os.scandir is fast — no per-file stat() call
    entries = sorted(
        (e.name, e.path)
        for e in os.scandir(structures_dir)
        if e.name.endswith(".pdb")
    )
    logger.info(f"Found {len(entries):,} PDB files")

    df = pd.DataFrame(
        [{"example_id": name[:-4], "path": os.path.abspath(path)} for name, path in entries]
    )

    # Write full index
    full_out = parquet_dir / "ted_dimers.parquet"
    df.to_parquet(full_out, index=False)
    logger.info(f"Wrote full index → {full_out} ({len(df):,} entries)")

    # Write per-chunk parquets
    n = args.n_chunks
    chunk_size = (len(df) + n - 1) // n   # ceiling division → equal or last slightly smaller
    for i in range(n):
        chunk = df.iloc[i * chunk_size : (i + 1) * chunk_size]
        out   = parquet_dir / f"ted_dimers_chunk_{i:02d}.parquet"
        chunk.to_parquet(out, index=False)
        logger.info(f"  chunk {i:02d}: {len(chunk):,} entries → {out.name}")

    logger.info(f"Done — {n} chunks of ~{chunk_size:,} structures each")


if __name__ == "__main__":
    main()
