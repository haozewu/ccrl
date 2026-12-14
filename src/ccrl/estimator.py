from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler

from .config import CCRLConfig, DataConfig, DQNConfig, RuntimeConfig, SimCLRConfig
from .game import run_episode
from .training import make_agent, train_agent, train_encoder


def _features(X, shape=None):
    if isinstance(X, torch.Tensor):
        X = X.detach().cpu().numpy()
    values = np.asarray(X, dtype=np.float32)
    if values.ndim != 3 or 0 in values.shape:
        raise ValueError("X must have nonempty shape (n_samples, seq_len, feature_dim)")
    if shape is not None and values.shape[1:] != shape:
        raise ValueError(f"Expected windows of shape {shape}, got {values.shape[1:]}")
    if not np.isfinite(values).all():
        raise ValueError("X must contain only finite values")
    return values


def _labels(y, size):
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()
    values = np.asarray(y, dtype=object)
    if values.shape != (size,):
        raise ValueError("y must be one-dimensional with one label per sample")
    labels = [v.item() if isinstance(v, np.generic) else v for v in values]
    strings = all(isinstance(v, str) for v in labels)
    numbers = all(isinstance(v, (int, float)) and np.isfinite(v) for v in labels)
    if not strings and not numbers:
        raise ValueError("Use either string labels or finite numeric labels")
    return labels


def _encode(labels, classes):
    mapping = {label: i for i, label in enumerate(classes)}
    try:
        return [mapping[label] for label in labels]
    except KeyError as error:
        raise ValueError(f"Unknown class {error.args[0]!r}. Fit again with all classes.") from None


def _pretrain_index(classes, counts, label):
    if label is not None:
        if label not in classes:
            raise ValueError(f"pretrain_label {label!r} is absent from the training classes")
        return classes.index(label)
    for i, name in enumerate(classes):
        if isinstance(name, str) and name.lower() == "normal":
            return i
    return int(counts.argmax())


def _pair_ratio(counts):
    total = int(counts.sum())
    positive = sum(int(n) * (int(n) - 1) // 2 for n in counts)
    if not positive:
        raise ValueError("Contrastive training needs at least one class with two samples for a positive pair")
    return positive / (total * (total - 1) // 2 - positive)


class CCRL:
    def __init__(self, config: CCRLConfig | None = None, *, seed: int = 2024):
        self.config = copy.deepcopy(config) if config is not None else CCRLConfig()
        self.seed = int(seed)

    def fit(self, X, y, *, on_metric=None) -> CCRL:
        values = _features(X)
        labels = _labels(y, len(values))
        config = copy.deepcopy(self.config)
        config.validate(len(values))
        order = config.data.class_order
        classes = list(dict.fromkeys(labels)) if order is None else _labels(order, len(order))
        if len(classes) != len(set(classes)) or set(classes) != set(labels):
            raise ValueError("class_order must contain each training class exactly once")
        if len(classes) < 2:
            raise ValueError("CCRL requires at least two training classes")
        encoded = _encode(labels, classes)
        counts = np.bincount(encoded)
        pretrain = _pretrain_index(classes, counts, config.data.pretrain_label)
        ratio = _pair_ratio(counts)
        weight = config.simclr.negative_weight
        rho = ratio if weight == "auto" else float(weight)
        inverse = 1.0 / counts
        rewards = (inverse / np.linalg.norm(inverse)).round(4).tolist()

        runtime = config.runtime
        runtime.label_names = classes
        runtime.num_classes = len(classes)
        runtime.seq_len, runtime.feature_dim = values.shape[1:]
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(values.reshape(-1, runtime.feature_dim))
        x = torch.from_numpy(scaled.reshape(values.shape))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            encoder, ae_steps, contrast_steps = train_encoder(
                x, torch.tensor(encoded), pretrain, rho, config, self.seed, on_metric
            )
            torch.random.default_generator.manual_seed(self.seed + 3)
            agent = make_agent(config, self.seed + 4, encoder)
        train_agent(agent, x, encoded, rewards, on_metric)

        self.config = config
        self.classes_ = np.asarray(classes)
        self.scale_ = torch.from_numpy(scaler.scale_)
        self.offset_ = torch.from_numpy(scaler.min_)
        self.rewards_ = rewards
        self.negative_weight_ = rho
        self.autoencoder_updates_ = ae_steps
        self.contrastive_updates_ = contrast_steps
        self.agent_ = agent
        self._can_update = True
        return self

    def _check_fitted(self):
        if not hasattr(self, "agent_"):
            raise RuntimeError("Call fit or load a trained CCRL model first")

    def _transform(self, X):
        self._check_fitted()
        r = self.config.runtime
        values = _features(X, (r.seq_len, r.feature_dim))
        return torch.from_numpy(np.ascontiguousarray(values)) * self.scale_ + self.offset_

    @torch.no_grad()
    def predict_q(self, X) -> np.ndarray:
        features = self._transform(X)
        policy = self.agent_.policy_net.eval()
        batches = features.split(256)
        return torch.cat([policy(b.to(self.config.runtime.device)).cpu() for b in batches]).numpy()

    def predict(self, X) -> np.ndarray:
        scores = self.predict_q(X)
        return self.classes_[scores.argmax(axis=1)]

    def partial_fit(self, X, y) -> CCRL:
        self._check_fitted()
        if not self._can_update:
            raise RuntimeError("This inference-only checkpoint has no training state")
        features = self._transform(X)
        labels = _encode(_labels(y, len(features)), self.classes_.tolist())
        run_episode(self.agent_, features, labels, self.rewards_, shuffle=False)
        return self

    def save(self, path: str | Path, *, include_training_state: bool = True) -> None:
        self._check_fitted()
        config = asdict(self.config)
        config["runtime"]["device"] = str(self.config.runtime.device)
        if isinstance(config["data"]["pretrain_label"], np.generic):
            config["data"]["pretrain_label"] = config["data"]["pretrain_label"].item()
        if config["data"]["class_order"] is not None:
            config["data"]["class_order"] = self.classes_.tolist()
        state = {
            "format_version": 1,
            "config": config,
            "seed": self.seed,
            "scale": self.scale_,
            "offset": self.offset_,
            "rewards": self.rewards_,
            "negative_weight": self.negative_weight_,
            "autoencoder_updates": self.autoencoder_updates_,
            "contrastive_updates": self.contrastive_updates_,
            "policy": self.agent_.policy_net.state_dict(),
        }
        if include_training_state and self._can_update:
            state["training"] = self.agent_.training_state()
        torch.save(state, path)

    @classmethod
    def load(cls, path: str | Path, *, device: str | torch.device | None = None) -> CCRL:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format_version") != 1:
            raise ValueError("Unsupported CCRL checkpoint format")
        raw = state["config"]
        runtime = RuntimeConfig(**raw["runtime"])
        saved_device = torch.device(runtime.device)
        if device is None:
            device = "cpu" if saved_device.type == "cuda" and not torch.cuda.is_available() else saved_device
        runtime.device = torch.device(device)
        model = cls(
            CCRLConfig(
                data=DataConfig(**raw["data"]),
                simclr=SimCLRConfig(**raw["simclr"]),
                dqn=DQNConfig(**raw["dqn"]),
                runtime=runtime,
            ),
            seed=state["seed"],
        )
        model.classes_ = np.asarray(runtime.label_names)
        model.scale_ = state["scale"]
        model.offset_ = state["offset"]
        model.rewards_ = state["rewards"]
        model.negative_weight_ = state["negative_weight"]
        model.autoencoder_updates_ = state["autoencoder_updates"]
        model.contrastive_updates_ = state["contrastive_updates"]
        with torch.random.fork_rng(devices=[]):
            model.agent_ = make_agent(model.config, model.seed + 4)
        model.agent_.policy_net.load_state_dict(state["policy"])
        model.agent_.policy_net.eval()
        model._can_update = "training" in state
        if model._can_update:
            model.agent_.restore_training_state(state["training"])
        return model
