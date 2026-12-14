from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .game import run_episode
from .models import DQN, DuelingLstmModel, LSTMAutoencoder, ProjectionHead, contrastive_loss


@dataclass
class EarlyStopping:
    patience: int
    min_epochs: int = 1
    best: float = math.inf
    stale: int = 0

    def stop(self, epoch, loss):
        if loss is None:
            return False
        if loss < self.best:
            self.best = loss
            self.stale = 0
        else:
            self.stale += 1
        return epoch >= self.min_epochs and self.stale >= self.patience


def _train_stage(name, dataset, batch_size, epochs, patience, optimizer, objective, runtime, seed, report):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=runtime.num_workers,
        pin_memory=runtime.pin_memory,
        generator=torch.Generator().manual_seed(seed),
    )
    stopping = EarlyStopping(patience)
    updates = 0
    for epoch in range(1, epochs + 1):
        total, batches = 0.0, 0
        for batch in loader:
            optimizer.zero_grad()
            loss = objective(*(x.to(runtime.device, non_blocking=runtime.pin_memory) for x in batch))
            if loss is None:
                continue
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite {name} loss")
            loss.backward()
            optimizer.step()
            total += value
            batches += 1
        if not batches:
            continue
        updates += batches
        if report is not None:
            report(f"loss/{name}", total / batches, epoch)
        if stopping.stop(epoch, total / batches):
            break
    if not updates:
        raise ValueError(
            f"{name} made no updates. Check class counts and increase batch_size for valid pairs."
        )
    return updates


def train_encoder(x, y, pretrain_index, negative_weight, config, seed, report):
    r, d, c = config.runtime, config.dqn, config.simclr
    ae = LSTMAutoencoder(r.feature_dim, d.hidden_size, d.layers).to(r.device)
    ae_updates = _train_stage(
        "autoencoder",
        TensorDataset(x[y == pretrain_index]),
        1,
        d.autoencoder_epochs,
        d.autoencoder_patience,
        torch.optim.Adam(ae.parameters(), lr=d.autoencoder_lr),
        lambda batch: F.mse_loss(ae(batch), batch),
        r,
        seed + 1,
        report,
    )

    width = r.seq_len * d.hidden_size
    head = ProjectionHead(
        width,
        c.projection_hidden_dim or max(width // 2, r.num_classes),
        c.projection_output_dim or r.num_classes,
    ).to(r.device)
    optimizer = torch.optim.Adam(
        [
            {"params": ae.encoder.parameters(), "lr": c.encoder_lr},
            {"params": head.parameters(), "lr": c.projector_lr},
        ]
    )

    def objective(batch, labels):
        encoded, _ = ae.encoder(batch)
        return contrastive_loss(
            head(encoded.flatten(1)),
            labels,
            temperature=c.temperature,
            negative_weight=negative_weight,
            positive_reduction=c.positive_reduction,
        )

    contrastive_updates = _train_stage(
        "simclr",
        TensorDataset(x, y),
        c.batch_size,
        c.epochs,
        c.early_stop_patience,
        optimizer,
        objective,
        r,
        seed + 2,
        report,
    )
    return ae.encoder, ae_updates, contrastive_updates


def make_agent(config, seed, encoder=None):
    r, d = config.runtime, config.dqn
    if encoder is None:
        encoder = torch.nn.LSTM(r.feature_dim, d.hidden_size, d.layers, batch_first=True)
    network = DuelingLstmModel(encoder, d.hidden_size, d.layers, r.num_classes)
    return DQN(network, config, seed=seed)


def train_agent(agent, x, y, rewards, report):
    cfg = agent.config.dqn
    stopping = EarlyStopping(cfg.early_stop, cfg.min_epoch)
    for episode in range(1, cfg.episodes + 1):
        loss, reward = run_episode(agent, x, y, rewards, shuffle=True, report=report)
        if report is not None:
            if loss is not None:
                report("train_loss_episode", loss, episode)
            report("train_reward_episode", reward, episode)
        if stopping.stop(episode, loss):
            break
    if not agent.updates:
        raise ValueError("DQN made no updates. Check the replay warm-up and number of episodes.")
