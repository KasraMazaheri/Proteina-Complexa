"""SID-style few-step distillation entrypoint for Proteina-Complexa."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import hydra
import torch
from dotenv import load_dotenv
from loguru import logger
from omegaconf import OmegaConf

from proteinfoundation.distillation.sid_loss import ComplexaSIDLoss
from proteinfoundation.distillation.sid_utils import (
    ensure_clean_samples,
    get_distilled_step_indices,
    move_to_device,
    unroll_generator_to_step,
)
from proteinfoundation.proteina import Proteina


def _create_run_dirs(cfg) -> tuple[Path, Path]:
    root_dir = Path(cfg.output_root) / cfg.run_name
    ckpt_dir = root_dir / "checkpoints"
    root_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return root_dir, ckpt_dir


def _save_config(cfg, root_dir: Path) -> None:
    cfg_path = root_dir / "distill_config.json"
    with open(cfg_path, "w") as f:
        json.dump(OmegaConf.to_container(cfg, resolve=True), f, indent=2, sort_keys=True)


def _freeze_autoencoder(model: Proteina) -> None:
    """Keep the partial autoencoder frozen during SID training."""
    autoencoder = getattr(model, "autoencoder", None)
    if autoencoder is None:
        return
    autoencoder.eval()
    autoencoder.requires_grad_(False)


def _get_trainable_parameters(model: Proteina) -> list[torch.nn.Parameter]:
    return [param for param in model.parameters() if param.requires_grad]


def _set_train_mode_with_frozen_autoencoder(model: Proteina) -> list[torch.nn.Parameter]:
    model.train()
    model.requires_grad_(True)
    _freeze_autoencoder(model)
    return _get_trainable_parameters(model)


def _load_teacher(cfg, device: torch.device) -> Proteina:
    ckpt_file = os.path.join(cfg.teacher_ckpt_path, cfg.teacher_ckpt_name)
    if not os.path.exists(ckpt_file):
        raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_file}")
    if ckpt_file.endswith(".ckpt") and not ckpt_file.endswith("-EMA.ckpt"):
        ema_ckpt_file = ckpt_file.replace(".ckpt", "-EMA.ckpt")
        if os.path.exists(ema_ckpt_file):
            logger.warning(
                "Using teacher checkpoint {} while an EMA checkpoint also exists at {}. "
                "SiD_Protein initializes the teacher from EMA weights, so prefer the EMA file unless you have a reason not to.",
                ckpt_file,
                ema_ckpt_file,
            )
    teacher = Proteina.load_from_checkpoint(
        ckpt_file,
        strict=False,
        autoencoder_ckpt_path=cfg.autoencoder_ckpt_path,
    )
    teacher = teacher.to(device)
    teacher.eval().requires_grad_(False)
    _freeze_autoencoder(teacher)
    return teacher


def _save_distilled_checkpoint(
    ckpt_dir: Path,
    generator_ema: Proteina,
    cfg,
    step: int,
    fake_score: Proteina,
    generator: Proteina,
    fake_opt: torch.optim.Optimizer,
    gen_opt: torch.optim.Optimizer,
) -> Path:
    ckpt_path = ckpt_dir / f"sid_generator_step_{step:08d}.pt"
    payload = {
        "student_state_dict": generator_ema.state_dict(),
        "generator_state_dict": generator.state_dict(),
        "fake_score_state_dict": fake_score.state_dict(),
        "fake_score_optimizer_state": fake_opt.state_dict(),
        "generator_optimizer_state": gen_opt.state_dict(),
        "teacher_ckpt_path": cfg.teacher_ckpt_path,
        "teacher_ckpt_name": cfg.teacher_ckpt_name,
        "autoencoder_ckpt_path": cfg.autoencoder_ckpt_path,
        "global_step": step,
        "distillation_cfg": OmegaConf.to_container(cfg.distillation, resolve=True),
    }
    torch.save(payload, ckpt_path)
    return ckpt_path


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="training_sid_binder",
)
def main(cfg) -> None:
    load_dotenv()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))

    if cfg.hardware.get("ngpus_per_node_", 1) != 1 or cfg.hardware.get("nnodes_", 1) != 1:
        logger.warning(
            "The first-pass SID entrypoint currently runs on a single process/GPU only. "
            "Proceeding with the current device without DDP."
        )

    root_dir, ckpt_dir = _create_run_dirs(cfg)
    _save_config(cfg, root_dir)

    datamodule = hydra.utils.instantiate(cfg.dataset.datamodule)
    datamodule.prepare_data()
    datamodule.setup("fit")
    train_loader = datamodule.train_dataloader()
    train_iter = iter(train_loader)

    teacher = _load_teacher(cfg, device)
    fake_score = copy.deepcopy(teacher).to(device)
    generator = copy.deepcopy(teacher).to(device)
    generator_ema = copy.deepcopy(teacher).to(device)
    _freeze_autoencoder(fake_score)
    _freeze_autoencoder(generator)
    _freeze_autoencoder(generator_ema)
    generator_ema.eval().requires_grad_(False)

    fake_params = _set_train_mode_with_frozen_autoencoder(fake_score)
    generator_params = _set_train_mode_with_frozen_autoencoder(generator)

    fake_opt = torch.optim.Adam(
        fake_params,
        lr=float(cfg.distillation.fake_score_lr),
        weight_decay=float(cfg.distillation.get("weight_decay", 0.0)),
    )
    gen_opt = torch.optim.Adam(
        generator_params,
        lr=float(cfg.distillation.generator_lr),
        weight_decay=float(cfg.distillation.get("weight_decay", 0.0)),
    )

    sid_loss = ComplexaSIDLoss(
        alpha=float(cfg.distillation.alpha),
        modality_weights=OmegaConf.to_container(cfg.distillation.modality_weights, resolve=True),
        fake_score_start_step=int(cfg.distillation.start_step),
        fake_score_end_step=int(cfg.distillation.end_step),
        generator_start_step=int(cfg.distillation.start_step),
        generator_end_step=int(cfg.distillation.end_step),
    )

    teacher_nsteps = int(cfg.model_sampling.args.nsteps)
    step_indices = get_distilled_step_indices(
        teacher_nsteps=teacher_nsteps,
        student_nsteps=int(cfg.distillation.nsteps),
        start_step=int(cfg.distillation.start_step),
        end_step=int(cfg.distillation.end_step),
    )
    ts, _gt = teacher.fm.sample_schedule(
        nsteps=teacher_nsteps,
        sampling_model_args=cfg.model_sampling.model,
    )

    logger.info(
        "Starting SID distillation | run_name={} | device={} | coarse_steps={}",
        cfg.run_name,
        device,
        step_indices,
    )

    max_steps = int(cfg.distillation.max_steps)
    log_every = int(cfg.distillation.log_every_n_steps)
    checkpoint_every = int(cfg.distillation.checkpoint_every_n_steps)
    grad_clip = float(cfg.distillation.get("grad_clip_norm", 1.0))
    noise_scale = float(cfg.distillation.noise_scale)
    ema_decay = float(cfg.distillation.ema_decay)
    n_recycle = int(cfg.distillation.get("n_recycle", 0))
    self_cond = bool(cfg.distillation.get("self_cond", False))

    for step in range(1, max_steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        batch = move_to_device(batch, device)
        if hasattr(batch, "to_dict"):
            batch = batch.to_dict()
        elif not isinstance(batch, dict):
            batch = dict(batch)

        ensure_clean_samples(teacher, batch)

        coarse_step_pos = int(torch.randint(0, len(step_indices), (1,), device=device).item())

        # ---- Fake score update ----
        fake_params = _set_train_mode_with_frozen_autoencoder(fake_score)
        fake_opt.zero_grad(set_to_none=True)
        batch_fake = copy.deepcopy(batch)
        with torch.no_grad():
            x_g_fake = unroll_generator_to_step(
                generator=generator,
                batch=batch_fake,
                ts=ts,
                step_indices=step_indices,
                target_step_pos=coarse_step_pos,
                noise_scale=noise_scale,
                self_cond=self_cond,
                n_recycle=n_recycle,
                track_grad_last=False,
            )
        fake_loss, fake_stats = sid_loss.fake_score_loss(
            fake_score=fake_score,
            batch=batch_fake,
            x_g=x_g_fake,
            ts=ts,
        )
        fake_loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in fake_params if p.grad is not None], grad_clip)
        fake_opt.step()
        fake_score.eval().requires_grad_(False)
        _freeze_autoencoder(fake_score)

        # ---- Generator update ----
        generator_params = _set_train_mode_with_frozen_autoencoder(generator)
        gen_opt.zero_grad(set_to_none=True)
        batch_gen = copy.deepcopy(batch)
        x_g = unroll_generator_to_step(
            generator=generator,
            batch=batch_gen,
            ts=ts,
            step_indices=step_indices,
            target_step_pos=coarse_step_pos,
            noise_scale=noise_scale,
            self_cond=self_cond,
            n_recycle=n_recycle,
            track_grad_last=True,
        )
        gen_loss, gen_stats = sid_loss.generator_loss(
            true_score=teacher,
            fake_score=fake_score,
            batch=batch_gen,
            x_g=x_g,
            ts=ts,
            teacher_nsteps=teacher_nsteps,
        )
        gen_loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in generator_params if p.grad is not None], grad_clip)
        gen_opt.step()

        with torch.no_grad():
            for p_ema, p_gen in zip(generator_ema.parameters(), generator.parameters()):
                p_ema.copy_(p_gen.detach().lerp(p_ema, ema_decay))

        if step % log_every == 0 or step == 1:
            fake_t_stats = ", ".join(
                f"{data_mode.replace('fake_score_t_mean_', '')}={value:.4f}"
                for data_mode, value in fake_stats.items()
                if data_mode.startswith("fake_score_t_mean_")
            )
            gen_t_stats = ", ".join(
                f"{data_mode.replace('generator_t_mean_', '')}={value:.4f}"
                for data_mode, value in gen_stats.items()
                if data_mode.startswith("generator_t_mean_")
            )
            logger.info(
                "step={} coarse_step_pos={} fake_loss={:.6f} gen_loss={:.6f} fake_t=[{}] gen_step={} gen_t=[{}]",
                step,
                coarse_step_pos,
                fake_loss.item(),
                gen_loss.item(),
                fake_t_stats,
                int(gen_stats["teacher_step_idx"]),
                gen_t_stats,
            )

        if step % checkpoint_every == 0 or step == max_steps:
            ckpt_path = _save_distilled_checkpoint(
                ckpt_dir=ckpt_dir,
                generator_ema=generator_ema,
                cfg=cfg,
                step=step,
                fake_score=fake_score,
                generator=generator,
                fake_opt=fake_opt,
                gen_opt=gen_opt,
            )
            logger.info("Saved distilled checkpoint to {}", ckpt_path)


if __name__ == "__main__":
    main()
