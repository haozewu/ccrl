from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_fscore_support

from .config import CCRLConfig
from .cv import ImbalanceCrossValidation
from .data import DatasetBundle, load_ccrl_pickle
from .estimator import CCRL
from .tracking import create_logger, create_writer


@dataclass(slots=True)
class FoldResult:
    fold_index: int
    mean_f1: float
    precision: list[float]
    recall: list[float]
    f1: list[float]
    kappa: float
    confusion_matrix: list[list[int]]


@dataclass(slots=True)
class RunResult:
    folds: list[FoldResult]
    mean_f1: float
    std_f1: float


def run_single_fold(
    dataset_bundle: DatasetBundle,
    train_index,
    test_index,
    fold_index: int,
    config: CCRLConfig,
    writer,
    logger,
    *,
    seed: int = 2024,
):
    names = dataset_bundle.label_names
    model = CCRL(config, seed=seed)
    model.config.data.class_order = list(names)

    def subset(indices):
        features = np.concatenate([group[idx] for group, idx in zip(dataset_bundle.data_arr, indices)])
        labels = np.repeat(names, [len(idx) for idx in indices])
        return features, labels

    def report(name, value, step):
        writer.add_scalar(f"fold_{fold_index}/{name}", value, step)

    train_x, train_y = subset(train_index)
    test_x, test_y = subset(test_index)
    model.fit(train_x, train_y, on_metric=report)
    predictions = model.predict(test_x)
    precision, recall, f1, _ = precision_recall_fscore_support(
        test_y, predictions, labels=names, zero_division=0
    )
    logger.info(
        "fold %s train %s test %s rho %.6f DQN updates %s macro F1 %.4f",
        fold_index,
        len(train_x),
        len(test_x),
        model.negative_weight_,
        model.agent_.updates,
        f1.mean(),
    )
    return FoldResult(
        fold_index=fold_index,
        mean_f1=float(f1.mean()),
        precision=precision.tolist(),
        recall=recall.tolist(),
        f1=f1.tolist(),
        kappa=float(cohen_kappa_score(test_y, predictions)),
        confusion_matrix=confusion_matrix(test_y, predictions, labels=names).tolist(),
    )


def run_ccrl_diag(
    data_path: str | Path,
    config: CCRLConfig | None = None,
    repeats: int = 1,
    seed: int = 2024,
    log_dir: str | Path | None = None,
) -> RunResult:
    config = config or CCRLConfig()
    if repeats < 1 or config.data.test_samples_per_class < 1:
        raise ValueError("repeats and test_samples_per_class must be positive")
    bundle = load_ccrl_pickle(data_path, class_order=config.data.class_order)
    config.runtime.label_names = list(bundle.label_names)
    config.runtime.num_classes = len(bundle.label_names)
    config.runtime.seq_len = bundle.seq_len
    config.runtime.feature_dim = bundle.feature_dim
    sizes = [len(group) for group in bundle.data_arr]
    if len(sizes) < 2 or min(sizes) < 2 or max(sizes) < 3:
        raise ValueError("Need at least two classes, two samples per class and one class with at least three")
    test_count = min(config.data.test_samples_per_class, min(sizes) - 1, max(sizes) - 2)
    splits = ImbalanceCrossValidation(n_splits=test_count, n_repeats=repeats, random_state=seed)
    logger = create_logger("ccrl", log_dir)
    writer = create_writer(log_dir)
    folds = []
    try:
        for index, train, test in splits.split(bundle.data_arr):
            folds.append(
                run_single_fold(bundle, train, test, index, config, writer, logger, seed=seed + index)
            )
    finally:
        writer.close()

    scores = [fold.mean_f1 for fold in folds]
    result = RunResult(folds, float(np.mean(scores)), float(np.std(scores)))
    logger.info("completed %s folds mean_f1 %.4f std %.4f", len(folds), result.mean_f1, result.std_f1)
    return result
