"""Utilities for SID-style few-step distillation in Proteina-Complexa."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from proteinfoundation.utils.sample_utils import add_clean_samples

ONE_STEP_DISTILLED_T = 0.37


def move_to_device(obj: Any, device: torch.device) -> Any:
    """Recursively move tensors in *obj* to *device*.

    Supports plain tensors, mappings, sequences, and batch-like objects that
    implement ``.to(device)`` (e.g. PyG/Atomworks Data objects).
    """
    if torch.is_tensor(obj):
        return obj.to(device)
    if hasattr(obj, "to") and not isinstance(obj, (str, bytes, Mapping, Sequence)):
        try:
            return obj.to(device)
        except TypeError:
            pass
    if isinstance(obj, Mapping):
        return type(obj)({k: move_to_device(v, device) for k, v in obj.items()})
    if isinstance(obj, list):
        return [move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_to_device(v, device) for v in obj)
    return obj


def get_distilled_step_indices(
    teacher_nsteps: int,
    student_nsteps: int,
    start_step: int,
    end_step: int | None = None,
) -> list[int]:
    """Select coarse teacher-step indices for distilled generation.

    Args:
        teacher_nsteps: Number of steps in the teacher reference schedule.
        student_nsteps: Desired number of distilled generation steps.
        start_step: First teacher simulation step to use (inclusive). This
            follows Complexa's simulation convention where valid step numbers
            span ``0..teacher_nsteps-1``.
        end_step: Final teacher step bound. ``end_step=teacher_nsteps`` maps to
            the last pre-terminal simulation step before ``t=1``.

    Returns:
        Sorted list of valid zero-based step indices into the teacher schedule.
    """
    if teacher_nsteps < 1:
        raise ValueError(f"teacher_nsteps must be >= 1, got {teacher_nsteps}")
    if student_nsteps < 1:
        raise ValueError(f"student_nsteps must be >= 1, got {student_nsteps}")

    end_step = teacher_nsteps if end_step is None else end_step
    start_idx = max(0, min(int(start_step), teacher_nsteps - 1))
    end_idx = max(start_idx, min(int(end_step) - 1, teacher_nsteps - 1))

    if student_nsteps == 1:
        return [start_idx]

    step_tensor = torch.linspace(float(start_idx), float(end_idx), steps=student_nsteps)
    step_indices = torch.round(step_tensor).long().tolist()

    # Preserve order but drop duplicates when the requested interval is too
    # short for the number of student steps.
    unique_indices: list[int] = []
    for idx in step_indices:
        idx = int(idx)
        if not unique_indices or unique_indices[-1] != idx:
            unique_indices.append(idx)

    return unique_indices


def build_t_from_step_index(
    ts: dict[str, torch.Tensor],
    step_idx: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Build per-modality time tensors for a specific teacher step index."""
    return {
        data_mode: ts[data_mode][step_idx].to(device) * torch.ones(batch_size, device=device)
        for data_mode in ts
    }


def build_distilled_t(
    ts: dict[str, torch.Tensor],
    step_idx: int,
    batch_size: int,
    device: torch.device,
    n_distilled_steps: int,
) -> dict[str, torch.Tensor]:
    """Build the time tensors used by the SID generator unroll.

    SiD_Protein uses a fixed ``t=0.37`` for one-step generators instead of
    looking up a teacher schedule entry. For multi-step generators we retain
    Complexa's native per-modality schedule values.
    """
    if n_distilled_steps == 1:
        return {
            data_mode: torch.full(
                (batch_size,),
                ONE_STEP_DISTILLED_T,
                device=device,
                dtype=ts[data_mode].dtype,
            )
            for data_mode in ts
        }
    return build_t_from_step_index(ts=ts, step_idx=step_idx, batch_size=batch_size, device=device)


def ensure_clean_samples(model, batch: dict) -> dict[str, torch.Tensor]:
    """Ensure ``batch['x_1']`` exists and return the clean product-space sample."""
    if "x_1" not in batch or not isinstance(batch["x_1"], dict):
        add_clean_samples(
            batch,
            model.cfg_exp.product_flowmatcher,
            getattr(model, "autoencoder", None),
        )
    return batch["x_1"]


def make_zero_clean_like(x_clean: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Create an all-zero clean sample dict with the same shapes as *x_clean*."""
    return {data_mode: torch.zeros_like(tensor) for data_mode, tensor in x_clean.items()}


def unroll_generator_to_step(
    generator,
    batch: dict,
    ts: dict[str, torch.Tensor],
    step_indices: list[int],
    target_step_pos: int,
    noise_scale: float,
    self_cond: bool = False,
    n_recycle: int = 0,
    track_grad_last: bool = False,
) -> dict[str, torch.Tensor]:
    """Unroll the few-step generator up to ``target_step_pos``.

    Earlier coarse steps are always executed without gradient tracking. The
    final coarse step optionally keeps gradients when ``track_grad_last=True``.
    """
    if target_step_pos < 0 or target_step_pos >= len(step_indices):
        raise IndexError(
            f"target_step_pos must be in [0, {len(step_indices) - 1}], got {target_step_pos}"
        )

    mask = batch["mask"]
    nsamples, n = mask.shape
    device = mask.device

    x_clean_template = ensure_clean_samples(generator, copy.deepcopy(batch))
    x_clean = make_zero_clean_like(x_clean_template)
    n_distilled_steps = len(step_indices)

    for step_num, step_idx in enumerate(step_indices[: target_step_pos + 1]):
        t = build_distilled_t(
            ts=ts,
            step_idx=step_idx,
            batch_size=nsamples,
            device=device,
            n_distilled_steps=n_distilled_steps,
        )
        x_0 = generator.fm.sample_noise(
            n=n,
            shape=(nsamples,),
            device=device,
            mask=mask,
        )
        x_0 = {data_mode: noise_scale * x_0[data_mode] for data_mode in generator.fm.data_modes}

        batch["x_t"] = generator.fm.interpolate(
            x_0=x_0,
            x_1=x_clean,
            t=t,
            mask=mask,
        )
        batch["t"] = t
        batch["mask"] = mask

        if step_num > 0 and self_cond:
            batch["x_sc"] = x_clean
        elif "x_sc" in batch:
            batch.pop("x_sc")

        needs_grad = track_grad_last and step_num == target_step_pos
        if needs_grad:
            x_clean, _ = generator.predict_clean(batch=batch, mode="full", n_recycle=n_recycle)
        else:
            with torch.no_grad():
                x_clean, _ = generator.predict_clean(batch=batch, mode="full", n_recycle=n_recycle)

    return x_clean
