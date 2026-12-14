from __future__ import annotations

import copy
import math
import random
from collections import deque, namedtuple

import torch
import torch.nn.functional as F
from torch import nn

from .config import CCRLConfig

Transition = namedtuple("Transition", ("state", "action", "next_state", "reward"))


class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size=4, hidden_size=128, num_layers=1):
        super().__init__()
        self.encoder = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, input_size, num_layers, batch_first=True)

    def forward(self, x):
        encoded, _ = self.encoder(x)
        decoded, _ = self.decoder(encoded)
        return decoded


class ProjectionHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return F.normalize(self.fc2(F.relu(self.fc1(x))), dim=1)


def contrastive_loss(features, labels, *, negative_weight, temperature=1.0, positive_reduction="class_mean"):
    z = F.normalize(features, dim=1)
    i, j = torch.triu_indices(len(z), len(z), offset=1, device=z.device)
    similarities = (z @ z.T)[i, j]
    same = labels[i] == labels[j]
    positive, negative = similarities[same], similarities[~same]
    if not positive.numel() or not negative.numel():
        return None

    log_neg = torch.logsumexp(negative * (negative_weight / temperature), dim=0)
    losses = F.softplus(log_neg - positive / temperature)
    if positive_reduction == "pair_mean":
        return losses.mean()
    if positive_reduction != "class_mean":
        raise ValueError("Unknown positive_reduction")
    _, index, counts = torch.unique(labels[i[same]], return_inverse=True, return_counts=True)
    return (losses / counts[index]).sum() / len(counts)


class DuelingLstmModel(nn.Module):
    def __init__(self, encoder_lstm, hidden_size, num_layers, num_actions):
        super().__init__()
        self.num_actions = num_actions
        encoder_lstm.zero_grad(set_to_none=True)
        self.ae_lstm = encoder_lstm.requires_grad_(False).eval()
        self.lstm = nn.LSTM(encoder_lstm.hidden_size, hidden_size, num_layers, batch_first=True)
        self.value_stream = nn.Linear(hidden_size, 1)
        self.advantage_stream = nn.Linear(hidden_size, num_actions)

    def forward(self, x):
        with torch.no_grad():
            encoded, _ = self.ae_lstm(x)
        _, (hidden_state, _) = self.lstm(encoded)
        value = self.value_stream(hidden_state[-1])
        advantage = self.advantage_stream(hidden_state[-1])
        return value + (advantage - advantage.mean(dim=1, keepdim=True))


class DQN(nn.Module):
    def __init__(self, network: nn.Module, config: CCRLConfig, seed: int = 2024):
        super().__init__()
        self.config = config
        self.policy_net = network.to(config.runtime.device)
        self.target_net = copy.deepcopy(self.policy_net).requires_grad_(False).eval()
        for layer in self.target_net.modules():
            if isinstance(layer, nn.LSTM):
                layer.flatten_parameters()
        self.data_pool = deque(maxlen=config.dqn.memory_capacity)
        self.optimizer = torch.optim.Adam(
            (p for p in self.policy_net.parameters() if p.requires_grad), lr=config.dqn.learning_rate
        )
        self.rng = random.Random(seed)
        self.global_step = 0
        self.updates = 0

    @property
    def epsilon(self):
        cfg = self.config.dqn
        if cfg.epsilon is not None:
            return cfg.epsilon
        if not self.updates:
            return cfg.initial_epsilon
        if self.global_step >= cfg.epsilon_decay_steps:
            return cfg.final_epsilon
        progress = self.global_step / cfg.epsilon_decay_steps
        return cfg.initial_epsilon + (cfg.final_epsilon - cfg.initial_epsilon) * progress

    @torch.no_grad()
    def choose_action(self, state):
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(self.policy_net.num_actions)
        return int(self.policy_net(state).argmax(dim=1).item())

    def observe(self, state, action, next_state, reward):
        self.data_pool.append(Transition(state, action, next_state, reward))
        self.global_step += 1
        if len(self.data_pool) < self.config.dqn.replay_start:
            return None
        loss = self.learn()
        if self.global_step % self.config.dqn.target_update_interval == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        return loss

    def learn(self):
        cfg = self.config.dqn
        batch = Transition(*zip(*self.rng.sample(self.data_pool, cfg.mini_batch)))
        device = self.config.runtime.device
        states = torch.cat(batch.state)
        actions = torch.tensor(batch.action, dtype=torch.long, device=device).view(-1, 1)
        targets = torch.tensor(batch.reward, dtype=torch.float32, device=device)
        nonterminal = [i for i, state in enumerate(batch.next_state) if state is not None]
        with torch.no_grad():
            if nonterminal and cfg.gamma:
                next_states = torch.cat([batch.next_state[i] for i in nonterminal])
                selected = self.policy_net(next_states).argmax(1, keepdim=True)
                future = self.target_net(next_states).gather(1, selected).squeeze(1)
                targets[nonterminal] += cfg.gamma * future

        q = self.policy_net(states).gather(1, actions).squeeze(1)
        loss = F.mse_loss(q, targets)
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite DQN loss")
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        return value

    def training_state(self):
        return {
            "target": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "pool": [tuple(item) for item in self.data_pool],
            "global_step": self.global_step,
            "updates": self.updates,
            "rng": self.rng.getstate(),
        }

    def restore_training_state(self, state):
        self.target_net.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.global_step = state["global_step"]
        self.updates = state["updates"]
        self.rng.setstate(state["rng"])
        device = self.config.runtime.device
        self.data_pool.clear()
        for x, action, next_x, reward in state["pool"]:
            self.data_pool.append(
                Transition(x.to(device), action, None if next_x is None else next_x.to(device), reward)
            )
