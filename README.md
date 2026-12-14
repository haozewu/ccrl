# Continual contrastive reinforcement learning (CCRL)

Towards a stronger, environment-aware agent for commercial aero-engine fault diagnosis through long-term optimization under highly imbalanced scenarios.

English | [中文说明](./README.zh-CN.md)

`ccrl` is a Python package implementing the method described in the following paper:

> Wu, H., Zhong, S., Zhao, M., Fu, X., Zhang, Y., and Fu, S. Continual contrastive reinforcement learning: Towards stronger agent for environment-aware fault diagnosis of aero-engines through long-term optimization under highly imbalance scenarios. *Advanced Engineering Informatics*, 65, 103297 (2025). https://doi.org/10.1016/j.aei.2025.103297

## Paper and Project Links

- Paper: *Continual contrastive reinforcement learning: Towards stronger agent for environment-aware fault diagnosis of aero-engines through long-term optimization under highly imbalance scenarios*
- DOI: [https://doi.org/10.1016/j.aei.2025.103297](https://doi.org/10.1016/j.aei.2025.103297)
- Repository: [https://github.com/haozewu/ccrl](https://github.com/haozewu/ccrl)
- PyPI: [https://pypi.org/project/ccrl/](https://pypi.org/project/ccrl/)

## Installation

For the 0.2.0 API, install this checkout with `python -m pip install .` from the repository root. Python 3.10 or later is required.

## Train and predict

Supply a finite array or tensor of shape `(samples, time steps, features)` and one string or numeric label per window. The caller chooses the training and evaluation sets. The short synthetic example exercises all three training stages.

```python
import numpy as np
from ccrl import CCRL, CCRLConfig

rng = np.random.default_rng(2024)
y = np.repeat(["normal", "fault_a", "fault_b"], [7, 5, 4])
X = rng.normal(size=(len(y), 10, 4)).astype("float32")
X[y == "fault_a", :, 0] += 2
X[y == "fault_b", :, 1] -= 2

config = CCRLConfig()
config.data.pretrain_label = "normal"
config.dqn.autoencoder_epochs = 3
config.simclr.epochs = 3
config.dqn.episodes = 6
config.dqn.learn_when_capacity = 8
config.dqn.mini_batch = 4

model = CCRL(config, seed=2024).fit(X, y)
X_new = rng.normal(size=(2, 10, 4)).astype("float32")
print(model.predict(X_new))
print(model.classes_, model.predict_q(X_new))

model.partial_fit(X_new, ["normal", "fault_b"])
model.save("ccrl.pt")
restored = CCRL.load("ccrl.pt", device="cpu")
print(restored.predict(X_new))
```

- `fit` starts a fresh model and fits per-feature MinMax scaling on the supplied training windows. Labels follow their first occurrence unless `config.data.class_order` specifies the full order. Set `pretrain_label` to choose the class for LSTM autoencoder training. When omitted, it uses "normal" (case insensitive) if present, then falls back to the largest class.
- `predict` returns the original labels in input order. `predict_q` returns action values with columns in `classes_` order. These scores are uncalibrated.
- `partial_fit` takes one pass over newly labeled windows in the supplied order. Each call forms one episode, ending at the last window. It updates the diagnostic network with replay while keeping the feature scaler, encoder, classes and initial reward weights fixed. It requires a fitted model and known labels. To add classes, fit a fresh model with all classes.
- `save` includes normalized replay samples, optimizer state, both networks, counters and the agent's random state by default. For sharing, use `model.save("inference.pt", include_training_state=False)` to omit replay and training state. This smaller checkpoint supports prediction only. `CCRL.load` accepts a target device.

## Training settings

The decoder uses all encoder time steps. Training needs at least two classes, a same-class pair and a contrastive batch size of at least three. A batch without both positive and negative pairs is skipped. A stage that never updates raises an error.

| Setting | Default | Effect |
|---|---|---|
| `config.simclr.positive_reduction` | `"class_mean"` | Average positive-pair losses within each represented class, then across those classes. Use `"pair_mean"` for equal weight per positive pair. |
| `config.simclr.negative_weight` | `"auto"` | Count same-class unordered pairs divided by different-class pairs across the training set. A positive number overrides this ratio. It scales negative similarities inside the exponential. |
| `config.simclr.temperature` | `1.0` | Temperature for both positive and negative similarities. |
| `config.dqn.epsilon` | `None` | The schedule starts at 0.3 and decays to 0.0001 by step 10000 across episodes. A number fixes the probability. |
| `config.dqn.min_epoch` | `15` | Minimum number of episodes before early stopping. The configured episode budget remains the upper limit. |

Replay updates start when the buffer exceeds `learn_when_capacity` and holds at least `mini_batch` samples. Warm-up episodes with no updates do not count against patience. The fitted model exposes `negative_weight_`, `autoencoder_updates_`, `contrastive_updates_` and `agent_.updates`. An optional `fit(..., on_metric=callback)` receives `(name, value, step)`.

## Optional repeated evaluation

The original `run_ccrl_diag` and CLI accept a trusted pickle containing a dictionary of class names mapped to 3D arrays. The wrapper samples an equal test count per class on each repeat and fits a fresh model. It caps the requested count to leave at least one training example per class and a positive pair overall. Use the direct API for custom splits. With the example above:

```python
import pickle
from ccrl import run_ccrl_diag

data = {name: X[y == name] for name in model.classes_.tolist()}
with open("fault_dataset.pkl", "wb") as file:
    pickle.dump(data, file)

config.data.test_samples_per_class = 1
result = run_ccrl_diag("fault_dataset.pkl", config=config, repeats=2, seed=2024)
print(result.mean_f1, result.std_f1)
```

```bash
ccrl --data fault_dataset.pkl --repeats 1 --seed 2024 --log-dir logs
```

The CLI uses default training settings. Run the tests from this checkout with `PYTHONPATH=src python -m unittest discover -s tests -v`.

## What's new in 0.2.0

CCRL 0.2.0 supports full-sequence decoding, class-balanced contrastive learning and automatic scaling of negative-pair similarities. The new `CCRL` interface supports training, prediction, incremental updates, and saving and loading models.

When upgrading from 0.1, omit `positive_weight`, `model_name` and `multi_process` from your configuration. The updated default temperature and training schedule may affect numerical results.

## License

This project is released under the Apache License 2.0. See [LICENSE](./LICENSE).
