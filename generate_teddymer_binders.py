#!/usr/bin/env python3
"""
Generate a synthetic protein-binder dataset using Proteina-Complexa.

For each Teddymer dimer, randomly picks one chain as the conditioning target
and generates a new binder with the same length as the other (held-out) chain.
The output is a full-dimer PDB (target chain A + generated binder chain B)
named identically to the source Teddymer file, plus a parquet index file in
the same format as the training ted_dimers.parquet.

Output
------
{output_dir}/
    {example_id}.pdb      one dimer PDB per input structure
    synthetic.parquet     training-ready index (columns: example_id, path)

Config
------
  python generate_teddymer_binders.py \\
      data.metadata_file=/data/latent_train_parquet_files/ted_dimers.parquet

  python generate_teddymer_binders.py \\
      generation.n_targets=500 \\
      generation.n_binders_per_target=1 \\
      generation.batch_size=16
"""

# ── Atomworks patches must come first ────────────────────────────────────────
import proteinfoundation.patches.atomworks_patches  # noqa: F401
from proteinfoundation.cli.startup import quiet_startup

quiet_startup()
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
from pathlib import Path

import biotite.structure.io as strucio
import hydra
import numpy as np
import pandas as pd
import torch
import lightning as L
from dotenv import load_dotenv
from loguru import logger
from omegaconf import DictConfig
from torch.utils.data import Dataset, DataLoader

from atomworks.io.utils.io_utils import load_any
from atomworks.ml.encoding_definitions import AF2_ATOM37_ENCODING
from atomworks.ml.transforms.encoding import atom_array_to_encoding
from openfold.np import residue_constants

from proteinfoundation.proteina import Proteina
from proteinfoundation.utils.pdb_utils import write_prot_to_pdb
from proteinfoundation.utils.coors_utils import ang_to_nm


# ── Amino acid utilities ──────────────────────────────────────────────────────

_RESTYPES = residue_constants.restypes + ["X"]


def aatype_to_sequence(aatype: np.ndarray) -> str:
    return "".join(_RESTYPES[min(int(i), 20)] for i in aatype)


# ── Structure loading helpers ─────────────────────────────────────────────────

def load_structure_file(path: str):
    atom_array = load_any(path, model=1)
    if not hasattr(atom_array, "occupancy") or atom_array.occupancy is None:
        atom_array.set_annotation(
            "occupancy", np.ones(len(atom_array), dtype=np.float32)
        )
    return atom_array


def count_chain_ca(atom_array, chain_id: str) -> int:
    """Count Cα atoms in a given chain."""
    return int(((atom_array.chain_id == chain_id) & (atom_array.atom_name == "CA")).sum())


def extract_target_tensors(atom_array, chain_id: str):
    """
    Convert one chain of a biotite AtomArray to atom37 tensors.

    Returns
    -------
    target_mask        : [n_res, 37] bool
    target_structure   : [n_res, 37, 3] float (nm)
    target_residue_type: [n_res] long
    target_chain       : [n_res] long
    """
    chain_mask = atom_array.chain_id == chain_id
    target_atoms = atom_array[chain_mask]
    if len(target_atoms) == 0:
        raise ValueError(f"No atoms found for chain '{chain_id}'.")

    d = atom_array_to_encoding(
        target_atoms,
        encoding=AF2_ATOM37_ENCODING,
        default_coord=0.0,
    )

    target_mask         = torch.from_numpy(d["mask"]).bool()        # [n_res, 37]
    target_structure    = ang_to_nm(torch.from_numpy(d["xyz"]))     # [n_res, 37, 3]
    target_residue_type = torch.from_numpy(d["seq"]).long()         # [n_res]
    target_chain        = torch.from_numpy(d["chain_id"]).long()    # [n_res]

    return target_mask, target_structure, target_residue_type, target_chain


def center_target(
    target_structure: torch.Tensor,
    target_mask: torch.Tensor,
) -> torch.Tensor:
    """Subtract the Cα centroid from all target coordinates."""
    ca_coords = target_structure[:, 1, :]
    ca_valid  = target_mask[:, 1]
    centroid  = ca_coords[ca_valid].mean(dim=0) if ca_valid.any() else torch.zeros(3)
    return target_structure - centroid.view(1, 1, 3)


# ── Sample construction ───────────────────────────────────────────────────────

def build_sample(
    target_mask: torch.Tensor,
    target_structure: torch.Tensor,
    target_residue_type: torch.Tensor,
    target_chain: torch.Tensor,
    binder_length: int,
) -> dict:
    target_structure_centered = center_target(target_structure, target_mask)
    n_chains = int(target_chain.max().item()) + 1
    n_target = target_mask.shape[0]

    return {
        "nres": binder_length,
        "mask": torch.ones(binder_length, dtype=torch.bool),
        "x_target": target_structure_centered,
        "target_mask": target_mask,
        "seq_target_mask": target_mask.sum(dim=-1).bool(),
        "seq_target": target_residue_type,
        "target_chains": target_chain,
        "target_hotspot_mask": torch.zeros(n_target, dtype=torch.bool),
        "chains": torch.full((binder_length,), n_chains, dtype=torch.long),
        "prepend_target": True,
        "atomistic_target": False,
    }


# ── Dataset / DataLoader ──────────────────────────────────────────────────────

class TeddymerTargetDataset(Dataset):
    def __init__(self, samples: list[dict], sample_ids: list[str]):
        assert len(samples) == len(sample_ids)
        self.samples    = samples
        self.sample_ids = sample_ids

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def collate_generation_batch(batch: list[dict]) -> dict:
    result = {
        "nsamples": len(batch),
        "nres": max(s["nres"] for s in batch),
    }
    for key in [k for k in batch[0] if k != "nres"]:
        vals = [s[key] for s in batch]
        if isinstance(vals[0], torch.Tensor):
            if vals[0].dim() == 0:
                result[key] = torch.stack(vals)
            else:
                result[key] = torch.nn.utils.rnn.pad_sequence(
                    vals, batch_first=True, padding_value=0
                )
        else:
            result[key] = vals
    return result


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(cfg: DictConfig) -> Proteina:
    checkpoint_path = os.path.join(cfg.ckpt_path, cfg.ckpt_name)
    logger.info(f"Loading checkpoint: {checkpoint_path}")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = Proteina.load_from_checkpoint(
        checkpoint_path,
        strict=False,
        autoencoder_ckpt_path=cfg.autoencoder_ckpt_path,
    )
    model.configure_inference(cfg, nn_ag=None)
    logger.info("Model loaded and configured for inference.")
    return model


# ── Teddymer data loading ─────────────────────────────────────────────────────

def load_teddymer_structure_list(
    metadata_file: str | None,
    structures_dir: str | None,
    teddymer_ids_file: str,
    n_targets: int,
    seed: int,
    chunk: int | None = None,
) -> list[tuple[str, str]]:
    """
    Return a (possibly sampled) list of (structure_path, example_id) tuples.

    When `chunk` is set, loads the pre-split chunk parquet
    (ted_dimers_chunk_{chunk:02d}.parquet) and uses ALL entries in it,
    ignoring n_targets.  Otherwise falls back to metadata_file /
    structures_dir / auto-detection and samples n_targets entries.
    """
    data_path   = os.environ.get("DATA_PATH", "assets/target_data")
    parquet_dir = os.path.join(data_path, "latent_train_parquet_files")

    if chunk is not None:
        chunk_path = os.path.join(parquet_dir, f"ted_dimers_chunk_{chunk:02d}.parquet")
        if not os.path.isfile(chunk_path):
            raise FileNotFoundError(f"Chunk parquet not found: {chunk_path}")
        logger.info(f"Loading chunk {chunk}: {chunk_path}")
        df = pd.read_parquet(chunk_path)
        entries = [
            (str(row["path"]), str(row["example_id"]))
            for _, row in df.iterrows()
            if os.path.isfile(str(row["path"]))
        ]
        logger.info(f"Chunk {chunk}: {len(entries):,} accessible structures")
        return entries

    if metadata_file is None and structures_dir is None:
        data_path = os.environ.get("DATA_PATH", "assets/target_data")
        parquet_dir = os.path.join(data_path, "latent_train_parquet_files")
        default_parquet = os.path.join(parquet_dir, "ted_dimers.parquet")
        default_dir = os.path.join(parquet_dir, "teddymer_structures")
        if os.path.isfile(default_parquet):
            logger.info(f"Auto-detected Teddymer parquet: {default_parquet}")
            metadata_file = default_parquet
        elif os.path.isdir(default_dir):
            logger.info(f"Auto-detected Teddymer structures directory: {default_dir}")
            structures_dir = default_dir
        else:
            raise ValueError(
                "No Teddymer data source configured and auto-detection failed. "
                f"Expected parquet at {default_parquet} or directory at {default_dir}. "
                "Run script_utils/download/download_teddymer.py first, or set "
                "data.metadata_file / data.structures_dir explicitly."
            )

    valid_ids: set[str] = set()
    if os.path.isfile(teddymer_ids_file):
        with open(teddymer_ids_file) as fh:
            valid_ids = {line.strip() for line in fh if line.strip()}
        logger.info(f"Loaded {len(valid_ids):,} valid Teddymer IDs from {teddymer_ids_file}")
    else:
        logger.warning(f"Teddymer IDs file not found ({teddymer_ids_file}); using all structures.")

    entries: list[tuple[str, str]] = []

    if metadata_file is not None:
        logger.info(f"Loading metadata: {metadata_file}")
        df = pd.read_parquet(metadata_file) if metadata_file.endswith(".parquet") \
             else pd.read_csv(metadata_file)
        id_col   = "example_id" if "example_id" in df.columns else "id"
        path_col = "path"       if "path"       in df.columns else "pdb_path"
        if valid_ids:
            df = df[df[id_col].isin(valid_ids)]
        for _, row in df.iterrows():
            path = str(row[path_col])
            sid  = str(row[id_col])
            if os.path.isfile(path):
                entries.append((path, sid))
            else:
                logger.debug(f"Structure file missing, skipping: {path}")
        logger.info(f"Found {len(entries):,} accessible Teddymer structures in parquet.")
    else:
        logger.info(f"Scanning structures directory: {structures_dir}")
        extensions = {".cif", ".pdb", ".cif.gz", ".pdb.gz"}
        for fname in sorted(os.listdir(structures_dir)):
            if not any(fname.endswith(ext) for ext in extensions):
                continue
            sid = fname
            for ext in sorted(extensions, key=len, reverse=True):
                if sid.endswith(ext):
                    sid = sid[: -len(ext)]
                    break
            if valid_ids and sid not in valid_ids:
                continue
            entries.append((os.path.join(structures_dir, fname), sid))
        logger.info(f"Found {len(entries):,} Teddymer structures in directory.")

    if not entries:
        raise ValueError(
            "No Teddymer structures found. "
            "Check your metadata_file / structures_dir and verify DATA_PATH."
        )

    rng = np.random.default_rng(seed)
    n = min(n_targets, len(entries))
    indices = rng.choice(len(entries), size=n, replace=False)
    return [entries[i] for i in indices]


# ── Dataset construction ──────────────────────────────────────────────────────

MAX_BINDER_LENGTH = 256   # autoencoder training limit


def build_dataset(
    structure_list: list[tuple[str, str]],
    n_binders_per_target: int,
    seed: int,
    already_done: set[str] | None = None,
) -> tuple[TeddymerTargetDataset, dict]:
    """
    Load each dimer, randomly choose one chain as target, use the other
    chain's length as the binder length.

    Returns
    -------
    dataset     : TeddymerTargetDataset
    sample_info : dict  sample_id → {target_sequence, n_target_residues,
                                      binder_length, structure_path,
                                      target_chain_id}
    """
    rng = np.random.default_rng(seed + 1)
    already_done = already_done or set()
    samples:     list[dict] = []
    sample_ids:  list[str]  = []
    sample_info: dict       = {}
    n_failed = 0
    n_skipped_done = 0

    for structure_path, example_id in structure_list:
        # Resume: skip if output already exists
        sid = example_id if n_binders_per_target == 1 else f"{example_id}_0"
        if sid in already_done:
            n_skipped_done += 1
            continue

        try:
            atom_array   = load_structure_file(structure_path)
            unique_chains = np.unique(atom_array.chain_id)

            if len(unique_chains) < 1:
                raise ValueError("No chains found.")

            if len(unique_chains) < 2:
                logger.debug(f"Skipping {example_id}: single-chain structure (no second domain).")
                n_failed += 1
                continue

            # Randomly pick one chain as target; the other determines binder length.
            target_chain_id = str(rng.choice(unique_chains))
            other_chain_id  = [c for c in unique_chains if c != target_chain_id][0]
            target_length   = count_chain_ca(atom_array, target_chain_id)
            binder_length   = count_chain_ca(atom_array, other_chain_id)

            if target_length >= MAX_BINDER_LENGTH:
                logger.debug(f"Skipping {example_id}: target length {target_length} >= {MAX_BINDER_LENGTH}.")
                n_failed += 1
                continue

            if binder_length > MAX_BINDER_LENGTH:
                logger.debug(f"Skipping {example_id}: binder length {binder_length} > {MAX_BINDER_LENGTH}.")
                n_failed += 1
                continue

            binder_length = max(binder_length, 1)

            target_mask, target_structure, target_residue_type, target_chain = \
                extract_target_tensors(atom_array, target_chain_id)

            n_res = int(target_mask.shape[0])
            if n_res < 20:
                logger.warning(f"Skipping {example_id}: chain '{target_chain_id}' too short ({n_res} res).")
                n_failed += 1
                continue
            if binder_length < 1:
                logger.warning(f"Skipping {example_id}: other chain has no Cα atoms.")
                n_failed += 1
                continue

            target_seq = aatype_to_sequence(target_residue_type.numpy())
            sample_info[example_id] = {
                "structure_path":    structure_path,
                "target_chain_id":   target_chain_id,
                "target_sequence":   target_seq,
                "n_target_residues": n_res,
                "binder_length":     binder_length,
            }

            for binder_idx in range(n_binders_per_target):
                sid = example_id if n_binders_per_target == 1 else f"{example_id}_{binder_idx}"
                samples.append(
                    build_sample(
                        target_mask=target_mask,
                        target_structure=target_structure,
                        target_residue_type=target_residue_type,
                        target_chain=target_chain,
                        binder_length=binder_length,
                    )
                )
                sample_ids.append(sid)

        except Exception as exc:
            logger.warning(f"Failed to process {example_id}: {exc}")
            n_failed += 1

    logger.info(
        f"Dataset built: {len(samples)} generation samples from "
        f"{len(sample_info)} targets  "
        f"({n_skipped_done} already done, {n_failed} skipped/failed)."
    )
    return TeddymerTargetDataset(samples, sample_ids), sample_info


# ── Saving utilities ──────────────────────────────────────────────────────────

def save_dimer_pdb(
    coors_atom37: torch.Tensor,    # [n_total, 37, 3] Angstroms
    residue_type: torch.Tensor,    # [n_total]
    chain_index: torch.Tensor,     # [n_total]
    mask: torch.Tensor,            # [n_total] bool
    output_path: str,
) -> None:
    """Write target (chain A) + generated binder (chain B) as a single PDB."""
    valid     = mask.bool()
    coors     = coors_atom37[valid].float().cpu().numpy()   # [n_valid, 37, 3]
    aatypes   = residue_type[valid].cpu().numpy()           # [n_valid]
    chains    = chain_index[valid].cpu().numpy()            # [n_valid]

    # Remap chain indices to consecutive 0-based ints so write_prot_to_pdb
    # assigns A, B, ... correctly even if source indices aren't 0-based.
    unique = sorted(np.unique(chains))
    remap  = {old: new for new, old in enumerate(unique)}
    chains = np.array([remap[c] for c in chains], dtype=np.int64)

    write_prot_to_pdb(
        prot_pos=coors,
        aatype=aatypes,
        chain_index=chains,
        file_path=output_path,
        overwrite=True,
        no_indexing=True,
    )


# ── Generation + saving ───────────────────────────────────────────────────────

class BatchSaveCallback(L.Callback):
    """
    Saves each batch of generated binders to disk immediately after prediction,
    so partial results survive job cancellations.

    After all batches complete, call `.finalize()` to write the parquet index.
    """

    def __init__(
        self,
        output_dir: str,
        sample_ids: list[str],
        sample_info: dict,
        n_binders_per_target: int,
    ):
        self.output_dir          = output_dir
        self.sample_ids          = sample_ids
        self.sample_info         = sample_info
        self.n_binders_per_target = n_binders_per_target
        self._global_idx         = 0

    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):  # noqa: ARG002
        batch_sz = outputs["coors"].shape[0]

        for i in range(batch_sz):
            sample_id = (
                self.sample_ids[self._global_idx]
                if self._global_idx < len(self.sample_ids)
                else None
            )

            coors_atom37   = outputs["coors"][i]
            residue_type_i = outputs["residue_type"][i]
            chain_index_i  = outputs["chain_index"][i]
            mask_i         = outputs["mask"][i].bool()

            self._global_idx += 1

            if not mask_i.any():
                logger.warning(f"Empty prediction for {sample_id}, skipping.")
                continue

            out_path = os.path.join(self.output_dir, f"{sample_id}.pdb")
            try:
                save_dimer_pdb(
                    coors_atom37=coors_atom37,
                    residue_type=residue_type_i,
                    chain_index=chain_index_i,
                    mask=mask_i,
                    output_path=out_path,
                )
            except Exception as exc:
                logger.warning(f"Failed to save dimer PDB for {sample_id}: {exc}")

    def finalize(self) -> pd.DataFrame:
        """Scan output dir and write parquet + CSV from whatever was saved."""
        rows = []
        for pdb in sorted(Path(self.output_dir).glob("*.pdb")):
            sample_id  = pdb.stem
            example_id = (
                sample_id.rsplit("_", 1)[0]
                if self.n_binders_per_target > 1
                else sample_id
            )
            info = self.sample_info.get(example_id, {})
            rows.append({
                "example_id":         sample_id,
                "path":               str(pdb.resolve()),
                "target_sequence":    info.get("target_sequence", ""),
                "n_target_residues":  info.get("n_target_residues", 0),
                "binder_length":      info.get("binder_length", 0),
            })

        df = pd.DataFrame(rows)
        parquet_path = os.path.join(self.output_dir, "synthetic.parquet")
        df[["example_id", "path"]].to_parquet(parquet_path, index=False)
        logger.info(f"Wrote training parquet → {parquet_path} ({len(df):,} entries)")

        csv_path = os.path.join(self.output_dir, "results.csv")
        df.to_csv(csv_path, index=False)
        logger.info(f"Wrote results CSV → {csv_path}")
        return df


def run_generation_and_save(
    model:       Proteina,
    dataset:     TeddymerTargetDataset,
    sample_info: dict,
    batch_size:  int,
    output_dir:  str,
    n_binders_per_target: int,
) -> pd.DataFrame:
    """
    Run binder generation via Lightning Trainer, saving each batch to disk
    immediately via BatchSaveCallback so partial results survive cancellation.
    """
    os.makedirs(output_dir, exist_ok=True)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_generation_batch,
        num_workers=0,
        pin_memory=False,
    )

    callback = BatchSaveCallback(
        output_dir=output_dir,
        sample_ids=dataset.sample_ids,
        sample_info=sample_info,
        n_binders_per_target=n_binders_per_target,
    )

    trainer = L.Trainer(
        accelerator="gpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        inference_mode=False,
        callbacks=[callback],
    )

    logger.info(
        f"Generating binders for {len(dataset)} samples "
        f"across {len(dataloader)} batches …"
    )
    trainer.predict(model, dataloader)

    return callback.finalize()


@hydra.main(
    version_base=None,
    config_path="configs",
    config_name="teddymer_generate",
)
def main(cfg: DictConfig) -> None:
    load_dotenv()

    assert torch.cuda.is_available(), (
        "CUDA GPU required for Proteina-Complexa inference. "
        "Please run on a machine with a GPU."
    )

    L.seed_everything(cfg.seed)
    torch.set_float32_matmul_precision("high")

    output_dir = (
        os.path.join(cfg.output_dir, f"chunk_{cfg.data.chunk:02d}")
        if cfg.data.chunk is not None
        else cfg.output_dir
    )
    os.makedirs(output_dir, exist_ok=True)

    # ── 1. Load model ──────────────────────────────────────────────────────
    model = load_model(cfg)

    # ── 2. Load Teddymer structure list ────────────────────────────────────
    structure_list = load_teddymer_structure_list(
        metadata_file=cfg.data.metadata_file,
        structures_dir=cfg.data.structures_dir,
        teddymer_ids_file=cfg.data.teddymer_ids_file,
        n_targets=cfg.generation.n_targets,
        seed=cfg.seed,
        chunk=cfg.data.chunk,
    )
    logger.info(f"Sampled {len(structure_list)} target structures from Teddymer.")

    # ── 3. Build generation dataset ────────────────────────────────────────
    # Collect already-generated IDs from the output dir for resume support.
    already_done = {
        p.stem
        for p in Path(output_dir).glob("*.pdb")
    } if os.path.isdir(output_dir) else set()
    if already_done:
        logger.info(f"Resuming: {len(already_done):,} structures already generated in {output_dir}")

    dataset, sample_info = build_dataset(
        structure_list=structure_list,
        n_binders_per_target=cfg.generation.n_binders_per_target,
        seed=cfg.seed,
        already_done=already_done,
    )

    if len(dataset) == 0:
        logger.error("No valid samples to generate. Exiting.")
        sys.exit(1)

    # ── 4. Generate and save ───────────────────────────────────────────────
    df = run_generation_and_save(
        model=model,
        dataset=dataset,
        sample_info=sample_info,
        batch_size=cfg.generation.batch_size,
        output_dir=output_dir,
        n_binders_per_target=cfg.generation.n_binders_per_target,
    )

    # ── 5. Summary ─────────────────────────────────────────────────────────
    logger.info(
        f"\nDone!\n"
        f"  Dimers generated : {len(df)}\n"
        f"  Output directory : {os.path.abspath(output_dir)}\n"
        f"    {len(df)} dimer PDB files\n"
        f"    synthetic.parquet  → training-ready index\n"
        f"    results.csv        → full metadata"
    )


if __name__ == "__main__":
    main()
