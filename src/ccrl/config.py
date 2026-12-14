from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import torch

Label = str | int | float


@dataclass(slots=True)
class DataConfig:
    class_order: list[Label] | None = None
    pretrain_label: Label | None = None
    test_samples_per_class: int = 10


@dataclass(slots=True)
class SimCLRConfig:
    temperature: float = 1.0
    negative_weight: float | Literal["auto"] = "auto"
    positive_reduction: Literal["class_mean", "pair_mean"] = "class_mean"
    encoder_lr: float = 1e-4
    projector_lr: float = 1e-3
    projection_hidden_dim: int | None = None
    projection_output_dim: int | None = None
    epochs: int = 500
    early_stop_patience: int = 10
    batch_size: int = 32


@dataclass(slots=True)
class DQNConfig:
    min_epoch: int = 15
    episodes: int = 300
    gamma: float = 0.01
    mini_batch: int = 16
    learn_when_capacity: int = 50
    target_update_interval: int = 500
    memory_capacity: int = 80
    epsilon: float | None = None
    initial_epsilon: float = 0.3
    final_epsilon: float = 0.0001
    epsilon_decay_steps: int = 10000
    reward_plus: float = 0.0
    learning_rate: float = 1e-3
    hidden_size: int = 32
    layers: int = 1
    autoencoder_epochs: int = 500
    autoencoder_lr: float = 1e-3
    autoencoder_patience: int = 10
    early_stop: int = 10

    @property
    def replay_start(self) -> int:
        return max(self.learn_when_capacity + 1, self.mini_batch)


@dataclass(slots=True)
class RuntimeConfig:
    device: torch.device = field(
        default_factory=lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    num_workers: int = 0
    pin_memory: bool = False
    label_names: list[Label] = field(default_factory=list)
    num_classes: int = 0
    seq_len: int = 0
    feature_dim: int = 0


@dataclass(slots=True)
class CCRLConfig:
    data: DataConfig = field(default_factory=DataConfig)
    simclr: SimCLRConfig = field(default_factory=SimCLRConfig)
    dqn: DQNConfig = field(default_factory=DQNConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def validate(self, n_samples: int) -> None:
        c, d = self.simclr, self.dqn
        if c.positive_reduction not in ("class_mean", "pair_mean"):
            raise ValueError("positive_reduction must be 'class_mean' or 'pair_mean'")
        if c.negative_weight != "auto" and (
            not isinstance(c.negative_weight, (float, int))
            or not math.isfinite(c.negative_weight)
            or c.negative_weight <= 0
        ):
            raise ValueError("negative_weight must be 'auto' or a positive finite number")
        if c.batch_size < 3:
            raise ValueError("Contrastive batch_size must be at least 3 to form positive and negative pairs")
        for key, value in (
            ("temperature", c.temperature),
            ("encoder_lr", c.encoder_lr),
            ("projector_lr", c.projector_lr),
            ("autoencoder_lr", d.autoencoder_lr),
            ("learning_rate", d.learning_rate),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be positive and finite")
        for key in ("projection_hidden_dim", "projection_output_dim"):
            value = getattr(c, key)
            if value is not None and value < 1:
                raise ValueError(f"{key} must be positive")
        if c.epochs < 1 or d.autoencoder_epochs < 1 or d.episodes < 1:
            raise ValueError("All three training stages require at least one epoch or episode")
        if min(c.early_stop_patience, d.autoencoder_patience, d.early_stop) < 1 or d.min_epoch < 0:
            raise ValueError("Early stopping patience must be positive and min_epoch nonnegative")
        if not 0 <= d.gamma <= 1 or not 0 <= d.final_epsilon <= d.initial_epsilon <= 1:
            raise ValueError("Expected gamma in [0, 1] and 0 <= final_epsilon <= initial_epsilon <= 1")
        if d.epsilon is not None and not 0 <= d.epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")
        if (
            min(d.epsilon_decay_steps, d.target_update_interval, d.mini_batch) < 1
            or d.learn_when_capacity < 0
        ):
            raise ValueError("Invalid DQN intervals, mini_batch or learn_when_capacity")
        if d.memory_capacity < d.replay_start:
            raise ValueError("memory_capacity must fit mini_batch and exceed learn_when_capacity")
        if n_samples * d.episodes < d.replay_start:
            raise ValueError(
                "DQN cannot update. Increase episodes or reduce learn_when_capacity and mini_batch."
            )
