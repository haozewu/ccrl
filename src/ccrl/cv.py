from __future__ import annotations

import random


class ImbalanceCrossValidation:
    def __init__(self, n_splits=5, n_repeats=10, random_state=None):
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.random_state = random_state

    def split(self, dataset):
        rng = random.Random(self.random_state)
        for idx in range(self.n_repeats):
            train, test = [], []
            for group in dataset:
                indices = range(len(group))
                held_out = rng.sample(indices, self.n_splits)
                held_out_set = set(held_out)
                train.append([i for i in indices if i not in held_out_set])
                test.append(held_out)
            yield idx, train, test
