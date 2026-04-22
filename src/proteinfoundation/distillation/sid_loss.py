"""Complexa-native SID loss functions."""

from __future__ import annotations

import torch

from proteinfoundation.distillation.sid_utils import build_t_from_step_index


class ComplexaSIDLoss:
    """SID-style losses adapted to Complexa's product-space representation."""

    def __init__(
        self,
        alpha: float = 1.2,
        modality_weights: dict[str, float] | None = None,
        fake_score_start_step: int = 30,
        fake_score_end_step: int = 400,
        generator_start_step: int = 30,
        generator_end_step: int = 400,
    ):
        self.alpha = alpha
        self.modality_weights = modality_weights or {"bb_ca": 1.0, "local_latents": 1.0}
        self.fake_score_start_step = fake_score_start_step
        self.fake_score_end_step = fake_score_end_step
        self.generator_start_step = generator_start_step
        self.generator_end_step = generator_end_step

    def _sample_step_index(self, start_step: int, end_step: int, teacher_nsteps: int, device: torch.device) -> int:
        start_idx = max(0, min(int(start_step), teacher_nsteps - 1))
        end_idx = max(start_idx, min(int(end_step) - 1, teacher_nsteps - 1))
        return int(torch.randint(start_idx, end_idx + 1, (1,), device=device).item())

    def _modality_weight(self, data_mode: str) -> float:
        return float(self.modality_weights.get(data_mode, 1.0))

    def _clamp_t_to_step_window(
        self,
        sampled_t: dict[str, torch.Tensor],
        ts: dict[str, torch.Tensor],
        start_step: int,
        end_step: int,
    ) -> dict[str, torch.Tensor]:
        """Clamp sampled time tensors to the configured teacher-step window."""
        clamped_t: dict[str, torch.Tensor] = {}
        for data_mode, t_dm in sampled_t.items():
            schedule = ts[data_mode].to(t_dm.device)
            start_idx = max(0, min(int(start_step), schedule.shape[0] - 1))
            end_idx = max(start_idx, min(int(end_step) - 1, schedule.shape[0] - 1))
            t_min = schedule[start_idx]
            t_max = schedule[end_idx]
            clamped_t[data_mode] = t_dm.clamp(min=t_min, max=t_max)
        return clamped_t

    def _per_sample_abs_weight(
        self,
        x_g: dict[str, torch.Tensor],
        y_real: dict[str, torch.Tensor],
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the shared per-sample normalization used by SID."""
        weight = torch.zeros(mask.shape[0], device=mask.device, dtype=torch.float32)
        for data_mode, x_tensor in x_g.items():
            err = torch.abs((x_tensor - y_real[data_mode]) * mask[..., None]).to(torch.float32)
            weight = weight + err.sum(dim=tuple(range(1, err.ndim)))
        return weight.clamp_min(1e-5)

    def fake_score_loss(
        self,
        fake_score,
        batch: dict,
        x_g: dict[str, torch.Tensor],
        ts: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Train the fake-score network around generator-produced samples."""
        mask = batch["mask"]
        nsamples, n = mask.shape
        device = mask.device

        t = fake_score.fm.sample_t(shape=(nsamples,), device=device)
        t = self._clamp_t_to_step_window(
            sampled_t=t,
            ts=ts,
            start_step=self.fake_score_start_step,
            end_step=self.fake_score_end_step,
        )
        x_0 = fake_score.fm.sample_noise(
            n=n,
            shape=(nsamples,),
            device=device,
            mask=mask,
        )

        batch["x_t"] = fake_score.fm.interpolate(
            x_0=x_0,
            x_1=x_g,
            t=t,
            mask=mask,
        )
        batch["t"] = t
        batch["mask"] = mask
        if "x_sc" in batch:
            batch.pop("x_sc")

        x_pred, _nn_out = fake_score.predict_clean(batch=batch, mode="full")

        losses = []
        log_stats: dict[str, float] = {}
        for data_mode in fake_score.fm.data_modes:
            modality_loss = fake_score.fm.base_flow_matchers[data_mode].compute_fm_loss(
                x_0=x_0[data_mode],
                x_1=x_g[data_mode],
                x_t=batch["x_t"][data_mode],
                mask=mask,
                t=batch["t"][data_mode],
                nn_out={"x_1": x_pred[data_mode]},
            )
            weighted_loss = self._modality_weight(data_mode) * modality_loss.mean()
            losses.append(weighted_loss)
            log_stats[f"fake_score_loss_{data_mode}"] = float(modality_loss.mean().detach().cpu())
            log_stats[f"fake_score_t_mean_{data_mode}"] = float(t[data_mode].mean().detach().cpu())

        return sum(losses), log_stats

    def generator_loss(
        self,
        true_score,
        fake_score,
        batch: dict,
        x_g: dict[str, torch.Tensor],
        ts: dict[str, torch.Tensor],
        teacher_nsteps: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """SID generator loss for product-space clean-sample predictions."""
        mask = batch["mask"]
        nsamples, n = mask.shape
        device = mask.device

        step_idx = self._sample_step_index(
            start_step=self.generator_start_step,
            end_step=self.generator_end_step,
            teacher_nsteps=teacher_nsteps,
            device=device,
        )
        t = build_t_from_step_index(ts=ts, step_idx=step_idx, batch_size=nsamples, device=device)
        x_0 = true_score.fm.sample_noise(
            n=n,
            shape=(nsamples,),
            device=device,
            mask=mask,
        )

        batch["x_t"] = true_score.fm.interpolate(
            x_0=x_0,
            x_1=x_g,
            t=t,
            mask=mask,
        )
        batch["t"] = t
        batch["mask"] = mask
        if "x_sc" in batch:
            batch.pop("x_sc")

        with torch.no_grad():
            y_real, _ = true_score.predict_clean(batch=batch, mode="full")
        y_fake, _ = fake_score.predict_clean(batch=batch, mode="full")

        weight_factor = self._per_sample_abs_weight(x_g=x_g, y_real=y_real, mask=mask)

        losses = []
        log_stats: dict[str, float] = {"teacher_step_idx": float(step_idx)}
        for data_mode in x_g:
            y_real_dm = y_real[data_mode]
            y_fake_dm = y_fake[data_mode]
            x_g_dm = x_g[data_mode]

            loss_dm = (y_real_dm - y_fake_dm) * (
                (y_real_dm - x_g_dm) - self.alpha * (y_real_dm - y_fake_dm)
            )
            loss_dm = loss_dm / weight_factor[:, None, None]
            loss_dm = (loss_dm * mask[..., None]).sum(dim=(-1, -2)) / mask.sum(dim=-1).clamp_min(1)
            weighted_loss = self._modality_weight(data_mode) * loss_dm.mean()
            losses.append(weighted_loss)

            log_stats[f"generator_loss_{data_mode}"] = float(loss_dm.mean().detach().cpu())
            log_stats[f"teacher_fake_gap_{data_mode}"] = float(
                ((y_real_dm - y_fake_dm) * mask[..., None]).abs().mean().detach().cpu()
            )
            log_stats[f"generator_t_mean_{data_mode}"] = float(t[data_mode].mean().detach().cpu())

        return sum(losses), log_stats
