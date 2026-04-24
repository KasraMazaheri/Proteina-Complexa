#!/usr/bin/env python3
"""
Download Teddymer dimer structures from the TED CATH API.

Each dimer is built from two TED domain PDB files for the same AlphaFold v4
protein (TED01 → chain A, TED02 → chain B).  Uses async I/O so thousands of
requests are in-flight simultaneously.

Output layout
-------------
  ${DATA_PATH}/latent_train_parquet_files/
      ted_dimers.parquet
      teddymer_structures/
          DI655_AF-A0A009ESU5-F1-model_v4.pdb
          ...

Usage
-----
  python script_utils/download/download_teddymer.py
  python script_utils/download/download_teddymer.py --max-ids 1000
  python script_utils/download/download_teddymer.py --concurrency 50
"""

import argparse
import asyncio
import os
import random
import sys
from pathlib import Path

import aiohttp
import pandas as pd
from dotenv import load_dotenv
from loguru import logger
from tqdm import tqdm

# ── Constants ──────────────────────────────────────────────────────────────────

TED_URL = "https://ted.cathdb.info/api/v1/files/{af_id}_TED{nn:02d}.pdb"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


# ── PDB manipulation ───────────────────────────────────────────────────────────

def relabel_chain(pdb_text: str, new_chain: str) -> str:
    lines = []
    for line in pdb_text.splitlines(keepends=True):
        if line.startswith(("ATOM  ", "HETATM")):
            line = line[:21] + new_chain + line[22:]
        lines.append(line)
    return "".join(lines)


def renumber_residues(pdb_text: str, start: int = 1) -> str:
    lines = []
    res_map: dict[tuple, int] = {}
    counter = start - 1
    for line in pdb_text.splitlines(keepends=True):
        if line.startswith(("ATOM  ", "HETATM")):
            key = (line[22:26].strip(), line[26].strip())
            if key not in res_map:
                counter += 1
                res_map[key] = counter
            line = line[:22] + f"{res_map[key]:4d}" + " " + line[27:]
        lines.append(line)
    return "".join(lines)


def renumber_atoms(pdb_text: str) -> str:
    """Renumber ATOM/HETATM serial numbers sequentially from 1."""
    lines = []
    counter = 0
    for line in pdb_text.splitlines(keepends=True):
        if line.startswith(("ATOM  ", "HETATM")):
            counter += 1
            line = line[:6] + f"{counter:5d}" + line[11:]
        lines.append(line)
    return "".join(lines)


def build_dimer(chain_a_pdb: str, chain_b_pdb: str) -> str:
    a = renumber_residues(relabel_chain(chain_a_pdb, "A"), start=1)
    last_a = max(
        (int(l[22:26]) for l in a.splitlines() if l.startswith(("ATOM  ", "HETATM"))),
        default=0,
    )
    b = renumber_residues(relabel_chain(chain_b_pdb, "B"), start=last_a + 1)

    def strip_end(t: str) -> str:
        return "\n".join(l for l in t.splitlines()
                         if l.rstrip() not in ("END", "ENDMDL") and not l.startswith("MODEL"))

    return renumber_atoms(strip_end(a) + "\nTER\n" + strip_end(b) + "\nTER\nEND\n")


# ── Async download ─────────────────────────────────────────────────────────────

async def fetch_domain(
    session: aiohttp.ClientSession,
    af_id: str,
    domain_num: int,
    retries: int,
    timeout: int,
) -> str | None:
    url = TED_URL.format(af_id=af_id, nn=domain_num)
    attempt = 0          # counts non-429 failures
    rate_limit_hits = 0  # counts consecutive 429s (capped separately)
    while attempt < retries:
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                # Permanent failures — return immediately, no retry
                if r.status in (404, 500, 503):
                    return None
                if r.status == 429:
                    rate_limit_hits += 1
                    if rate_limit_hits > 10:
                        logger.debug(f"Too many 429s for {af_id} TED{domain_num:02d}, giving up")
                        return None
                    retry_after = r.headers.get("Retry-After")
                    wait = float(retry_after) if retry_after else (2 * rate_limit_hits)
                    wait += random.uniform(0, 1)
                    await asyncio.sleep(wait)
                    continue
                r.raise_for_status()
                return await r.text()
        except aiohttp.ClientResponseError as e:
            if e.status == 429:
                rate_limit_hits += 1
                if rate_limit_hits > 10:
                    logger.debug(f"Too many 429s for {af_id} TED{domain_num:02d}, giving up")
                    return None
                wait = 2 * rate_limit_hits + random.uniform(0, 1)
                await asyncio.sleep(wait)
                continue
            attempt += 1
            if attempt == retries:
                logger.debug(f"Failed {af_id} TED{domain_num:02d}: {type(e).__name__}: {e}")
                return None
            await asyncio.sleep(2 ** attempt + random.uniform(0, 1))
        except Exception as e:
            attempt += 1
            if attempt == retries:
                logger.debug(f"Failed {af_id} TED{domain_num:02d}: {type(e).__name__}: {e}")
                return None
            await asyncio.sleep(2 ** attempt + random.uniform(0, 1))
    return None


async def process_one(
    example_id: str,
    af_id: str,
    out_path: Path,
    session: aiohttp.ClientSession,
    retries: int,
    timeout: int,
    pbar: tqdm,
) -> tuple[str, str | None]:
    """Download TED01+TED02 concurrently and write the combined dimer PDB."""
    ted01, ted02 = await asyncio.gather(
        fetch_domain(session, af_id, 1, retries, timeout),
        fetch_domain(session, af_id, 2, retries, timeout),
    )

    if ted01 is None:
        pbar.update(1)
        return example_id, None

    try:
        pdb_text = build_dimer(ted01, ted02) if ted02 else (
            renumber_residues(relabel_chain(ted01, "A"), start=1)
        )
        out_path.write_text(pdb_text)
    except Exception as e:
        logger.debug(f"Failed to build/write dimer for {example_id}: {e}")
        pbar.update(1)
        return example_id, None

    pbar.update(1)
    return example_id, str(out_path)


async def run(
    tasks: list[tuple[str, str, Path]],
    concurrency: int,
    retries: int,
    timeout: int,
) -> list[tuple[str, str]]:
    """
    Download dimers using a fixed-size worker pool.

    Instead of launching all N tasks as coroutines simultaneously (which would
    do N synchronous filesystem/stat calls and create N coroutine objects before
    any I/O happens), we keep exactly `concurrency` workers alive, each pulling
    the next task from a queue.  This keeps event-loop overhead constant
    regardless of dataset size.

    Peak open connections = 2 × concurrency (TED01 + TED02 fetched in parallel
    per worker).
    """
    queue: asyncio.Queue = asyncio.Queue()
    for task in tasks:
        queue.put_nowait(task)

    results: list[tuple[str, str]] = []
    connector = aiohttp.TCPConnector(limit=concurrency * 2, limit_per_host=concurrency * 2)

    with tqdm(total=len(tasks), desc="Downloading dimers", unit="dimer") as pbar:
        async with aiohttp.ClientSession(headers=HEADERS, connector=connector) as session:

            async def worker() -> None:
                while True:
                    try:
                        eid, af_id, out_path = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    try:
                        result = await process_one(
                            eid, af_id, out_path, session, retries, timeout, pbar
                        )
                        if result[1] is not None:
                            results.append(result)
                    except Exception as e:
                        logger.debug(f"Unhandled exception for {eid}: {e}")
                        pbar.update(1)

            n_workers = min(concurrency, len(tasks))
            await asyncio.gather(*[asyncio.create_task(worker()) for _ in range(n_workers)])

    return results


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    load_dotenv()

    p = argparse.ArgumentParser(
        description="Download full-atom Teddymer dimer structures from TED CATH API",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--ids-file", default="assets/data/teddymer_valid_ids.txt")
    p.add_argument("--output-dir", default=None,
                   help="Defaults to ${DATA_PATH}/latent_train_parquet_files/teddymer_structures/")
    p.add_argument("--parquet-path", default=None,
                   help="Defaults to ${DATA_PATH}/latent_train_parquet_files/ted_dimers.parquet")
    p.add_argument("--max-ids", type=int, default=None, help="Process only first N IDs (for testing)")
    p.add_argument("--chunk", type=int, default=None,
                   help="0-indexed chunk to process (use with --n-chunks to split across nodes)")
    p.add_argument("--n-chunks", type=int, default=None,
                   help="Total number of chunks; splits the ID list evenly across parallel jobs")
    p.add_argument("--concurrency", type=int, default=50,
                   help="Number of parallel worker coroutines (2 HTTP requests each)")
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--timeout", type=int, default=60, help="Per-request timeout in seconds")
    args = p.parse_args()

    data_path = os.environ.get("DATA_PATH", "assets/target_data")
    parquet_dir = os.path.join(data_path, "latent_train_parquet_files")
    structures_dir = Path(args.output_dir or os.path.join(parquet_dir, "teddymer_structures"))
    # When running chunked, each job writes its own parquet; they're merged at the end.
    _default_parquet = (
        os.path.join(parquet_dir, f"ted_dimers_chunk{args.chunk}.parquet")
        if args.chunk is not None and args.n_chunks is not None
        else os.path.join(parquet_dir, "ted_dimers.parquet")
    )
    parquet_path = Path(args.parquet_path or _default_parquet)

    structures_dir.mkdir(parents=True, exist_ok=True)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Structures → {structures_dir}")
    logger.info(f"Parquet    → {parquet_path}")

    with open(args.ids_file) as fh:
        all_ids = [l.strip() for l in fh if l.strip()]
    if args.max_ids:
        all_ids = all_ids[: args.max_ids]

    # Slice to this node's chunk if running in a multi-node split
    if args.n_chunks is not None and args.chunk is not None:
        chunk_size = (len(all_ids) + args.n_chunks - 1) // args.n_chunks
        start = args.chunk * chunk_size
        all_ids = all_ids[start: start + chunk_size]
        logger.info(f"Chunk {args.chunk}/{args.n_chunks}: IDs [{start}, {start + len(all_ids)})")

    # Build full task list, then pre-filter already-done entries (single pass,
    # no repeated stat calls inside the event loop).
    all_tasks = []
    for eid in all_ids:
        parts = eid.split("_", 1)
        if len(parts) != 2 or not parts[1].startswith("AF-"):
            logger.warning(f"Cannot parse AF ID from {eid!r} — skipping")
            continue
        all_tasks.append((eid, parts[1], structures_dir / f"{eid}.pdb"))

    tasks_todo = [(eid, af_id, p) for eid, af_id, p in all_tasks
                  if not (p.exists() and p.stat().st_size > 0)]
    already_done = len(all_tasks) - len(tasks_todo)
    logger.info(
        f"IDs: {len(all_ids):,} | parseable: {len(all_tasks):,} | "
        f"already done: {already_done:,} | to download: {len(tasks_todo):,}"
    )

    if not tasks_todo:
        logger.info("Nothing to do — all structures already downloaded.")
        # Still write/update the parquet from existing files
        existing = [(eid, str(p)) for eid, _, p in all_tasks if p.exists() and p.stat().st_size > 0]
        if existing:
            df = pd.DataFrame(existing, columns=["example_id", "path"])
            df["path"] = df["path"].apply(os.path.abspath)
            df.to_parquet(parquet_path, index=False)
            logger.info(f"Wrote parquet → {parquet_path}")
        return

    results = asyncio.run(run(tasks_todo, args.concurrency, args.retries, args.timeout))

    logger.info(f"\nDone — newly downloaded: {len(results):,} | failed: {len(tasks_todo) - len(results):,}")

    # Parquet covers everything: newly downloaded + previously done
    all_succeeded = results + [
        (eid, str(p)) for eid, _, p in all_tasks
        if p.exists() and p.stat().st_size > 0 and eid not in {r[0] for r in results}
    ]
    if not all_succeeded:
        logger.error("No structures available.")
        sys.exit(1)

    df = pd.DataFrame(all_succeeded, columns=["example_id", "path"])
    df["path"] = df["path"].apply(os.path.abspath)
    df.to_parquet(parquet_path, index=False)
    logger.info(f"Wrote parquet → {parquet_path} ({len(df):,} entries)")


if __name__ == "__main__":
    main()
