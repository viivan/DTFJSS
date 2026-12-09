from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List
import torch
from torch import nn


@dataclass
class Transition:
    state: Dict
    action: int
    old_logprob: float
    value: float
    reward: float
    done: bool


@dataclass
class EpisodeBuffer:
    transitions: List[Transition] = field(default_factory=list)

    def append(self, *args, **kwargs) -> None:
        self.transitions.append(Transition(*args, **kwargs))

    def __len__(self) -> int:
        return len(self.transitions)


class PPOTrainer:
    def __init__(
        self,
        model: nn.Module,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        q_aux_coef: float = 0.0,
        max_grad_norm: float = 1.0,
        update_epochs: int = 4,
        minibatch_size: int = 0,
        lr_schedule: str = "constant",
        min_lr: float = 0.0,
        total_updates: int = 0,
        warmup_updates: int = 0,
        target_kl: float = 0.03,
        stage1_updates: int = 0,
        restart_warmup_updates: int = 0,
        restart_peak_lr: float | None = None,
        stage1_min_lr: float | None = None,
        final_min_lr: float | None = None,
        use_amp: bool = False,
    ):
        self.model = model
        model_device = next(model.parameters()).device
        self.use_amp = bool(
            use_amp and model_device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        self.base_lr = float(lr)
        self.min_lr = float(min_lr)
        self.lr_schedule = str(lr_schedule or "constant").lower()
        self.total_updates = max(0, int(total_updates))
        self.warmup_updates = max(0, int(warmup_updates))
        self.target_kl = float(target_kl)
        self.stage1_updates = max(0, int(stage1_updates))
        self.restart_warmup_updates = max(0, int(restart_warmup_updates))
        self.restart_peak_lr = (
            float(restart_peak_lr) if restart_peak_lr is not None else self.base_lr
        )
        self.stage1_min_lr = (
            float(stage1_min_lr) if stage1_min_lr is not None else self.min_lr
        )
        self.final_min_lr = (
            float(final_min_lr) if final_min_lr is not None else self.min_lr
        )
        self.update_count = 0
        use_fused_adam = model_device.type == "cuda"
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.base_lr,
            fused=use_fused_adam,
        )
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.q_aux_coef = float(q_aux_coef)
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.minibatch_size = int(minibatch_size)

    def _scheduled_lr(self, update_index: int) -> float:
        if self.lr_schedule in {"constant", "none"} or self.total_updates <= 1:
            return self.base_lr

        if self.lr_schedule == "two_stage_cosine":
            if not (1 < self.stage1_updates < self.total_updates):
                raise ValueError(
                    "two_stage_cosine requires 1 < stage1_updates < total_updates"
                )
            if self.restart_warmup_updates <= 0:
                raise ValueError("two_stage_cosine requires restart_warmup_updates > 0")
            if self.stage1_updates + self.restart_warmup_updates >= self.total_updates:
                raise ValueError(
                    "two_stage_cosine restart warmup must end before total_updates"
                )
            if self.restart_peak_lr < max(self.stage1_min_lr, self.final_min_lr):
                raise ValueError(
                    "restart_peak_lr must be >= max(stage1_min_lr, final_min_lr)"
                )

            update_index = min(max(1, update_index), self.total_updates)
            if update_index <= self.stage1_updates:
                progress = (update_index - 1) / (self.stage1_updates - 1)
                factor = 0.5 * (1.0 + math.cos(math.pi * progress))
                return self.stage1_min_lr + (self.base_lr - self.stage1_min_lr) * factor

            restart_end = self.stage1_updates + self.restart_warmup_updates
            if update_index <= restart_end:
                progress = (
                    update_index - self.stage1_updates
                ) / self.restart_warmup_updates
                factor = 0.5 * (1.0 - math.cos(math.pi * progress))
                return (
                    self.stage1_min_lr
                    + (self.restart_peak_lr - self.stage1_min_lr) * factor
                )

            decay_updates = self.total_updates - restart_end
            progress = (update_index - restart_end) / decay_updates
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return (
                self.final_min_lr + (self.restart_peak_lr - self.final_min_lr) * factor
            )

        if self.warmup_updates > 0 and update_index <= self.warmup_updates:
            return self.min_lr + (self.base_lr - self.min_lr) * (
                update_index / self.warmup_updates
            )

        decay_updates = max(1, self.total_updates - self.warmup_updates)
        progress = (update_index - self.warmup_updates - 1) / max(1, decay_updates - 1)
        progress = min(1.0, max(0.0, progress))

        if self.lr_schedule == "linear":
            factor = 1.0 - progress
        elif self.lr_schedule == "cosine":
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            raise ValueError(f"Unsupported lr_schedule: {self.lr_schedule}")
        return self.min_lr + (self.base_lr - self.min_lr) * factor

    def current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def _set_lr(self, lr: float) -> None:
        lr = max(float(lr), self.min_lr)
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _compute_returns_advantages(self, episodes: List[EpisodeBuffer]):
        flat = []
        for ep in episodes:
            rewards = [t.reward for t in ep.transitions]
            values = [t.value for t in ep.transitions] + [0.0]
            advantages = [0.0 for _ in rewards]
            gae = 0.0
            for t in reversed(range(len(rewards))):
                delta = rewards[t] + self.gamma * values[t + 1] - values[t]
                gae = delta + self.gamma * self.gae_lambda * gae
                advantages[t] = gae
            returns = [adv + val for adv, val in zip(advantages, values[:-1])]
            for tr, adv, ret in zip(ep.transitions, advantages, returns):
                flat.append((tr, adv, ret))
        adv_tensor = torch.tensor([x[1] for x in flat], dtype=torch.float32)
        if adv_tensor.numel() > 1:
            adv_tensor = (adv_tensor - adv_tensor.mean()) / (
                adv_tensor.std(unbiased=False) + 1e-8
            )
        normalized_advantages = adv_tensor.tolist()
        for i, (tr, _adv, ret) in enumerate(flat):
            flat[i] = (tr, normalized_advantages[i], float(ret))
        return flat

    def update(self, episodes: List[EpisodeBuffer]) -> Dict[str, float]:
        self.update_count += 1
        self._set_lr(self._scheduled_lr(self.update_count))
        samples = self._compute_returns_advantages(episodes)
        if not samples:
            return {
                "loss": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "q_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "early_stopped": 0.0,
                "update_epochs_ran": 0.0,
                "samples": 0.0,
                "lr": self.current_lr(),
            }

        metrics = []
        kl_values = []
        early_stopped = False
        update_epochs_ran = 0
        n_samples = len(samples)
        minibatch_size = self.minibatch_size if self.minibatch_size > 0 else n_samples
        minibatch_size = max(1, min(minibatch_size, n_samples))
        for _ in range(self.update_epochs):
            epoch_kl_values = []
            update_epochs_ran += 1
            order = (
                torch.randperm(n_samples).tolist()
                if minibatch_size < n_samples
                else list(range(n_samples))
            )
            for start in range(0, n_samples, minibatch_size):
                batch = [samples[i] for i in order[start : start + minibatch_size]]
                states = [tr.state for tr, _adv, _ret in batch]
                actions = [tr.action for tr, _adv, _ret in batch]
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=self.use_amp,
                ):
                    logprobs, entropies, values, q_preds = self.model.evaluate_actions(
                        states, actions
                    )
                    old_logprobs = torch.as_tensor(
                        [tr.old_logprob for tr, _adv, _ret in batch],
                        dtype=torch.float32,
                        device=logprobs.device,
                    )
                    advantages = torch.as_tensor(
                        [adv for _tr, adv, _ret in batch],
                        dtype=torch.float32,
                        device=logprobs.device,
                    )
                    returns = torch.as_tensor(
                        [ret for _tr, _adv, ret in batch],
                        dtype=torch.float32,
                        device=logprobs.device,
                    )

                    log_ratio = logprobs - old_logprobs
                    ratios = torch.exp(log_ratio)
                    approx_kl = ((ratios - 1.0) - log_ratio).detach()
                    unclipped = ratios * advantages
                    clipped = (
                        torch.clamp(
                            ratios,
                            1.0 - self.clip_ratio,
                            1.0 + self.clip_ratio,
                        )
                        * advantages
                    )
                    policy_loss = -torch.min(unclipped, clipped).mean()
                    value_loss = (values - returns).pow(2).mean()
                    q_loss = (q_preds - advantages.detach()).pow(2).mean()
                    entropy = entropies.mean()
                    kl_values.append(approx_kl.mean())
                    epoch_kl_values.append(approx_kl.mean())
                    loss = (
                        policy_loss
                        + self.value_coef * value_loss
                        + self.q_aux_coef * q_loss
                        - self.entropy_coef * entropy
                    )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                metrics.append(
                    (
                        loss.detach(),
                        policy_loss.detach(),
                        value_loss.detach(),
                        q_loss.detach(),
                        entropy.detach(),
                        len(batch),
                    )
                )

            epoch_kl = (
                float(torch.stack(epoch_kl_values).mean().item())
                if epoch_kl_values
                else 0.0
            )
            # Stop policy updates when the KL threshold is exceeded.
            if self.target_kl > 0.0 and epoch_kl > self.target_kl:
                early_stopped = True
                break

        total = sum(item[5] for item in metrics)
        if total <= 0:
            return {
                "loss": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "q_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "early_stopped": float(early_stopped),
                "update_epochs_ran": float(update_epochs_ran),
                "samples": float(n_samples),
                "lr": self.current_lr(),
            }
        weighted_tensor = torch.stack(
            [
                torch.stack([item[i] * item[5] for item in metrics]).sum() / total
                for i in range(5)
            ]
        )
        weighted = weighted_tensor.cpu().tolist()
        approx_kl = float(torch.stack(kl_values).mean().item()) if kl_values else 0.0
        return {
            "loss": weighted[0],
            "policy_loss": weighted[1],
            "value_loss": weighted[2],
            "q_loss": weighted[3],
            "entropy": weighted[4],
            "approx_kl": approx_kl,
            "early_stopped": float(early_stopped),
            "update_epochs_ran": float(update_epochs_ran),
            "samples": float(n_samples),
            "lr": self.current_lr(),
        }
