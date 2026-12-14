import itertools
import pickle
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from ccrl import CCRL, CCRLConfig, run_ccrl_diag
from ccrl.cv import ImbalanceCrossValidation
from ccrl.models import LSTMAutoencoder, contrastive_loss
from ccrl.training import EarlyStopping, make_agent


def small_config():
    config = CCRLConfig()
    config.runtime.device = torch.device("cpu")
    config.dqn.hidden_size = 5
    config.dqn.autoencoder_epochs = 2
    config.simclr.epochs = 2
    config.simclr.batch_size = 16
    config.dqn.episodes = 3
    config.dqn.memory_capacity = 10
    config.dqn.learn_when_capacity = 5
    config.dqn.mini_batch = 4
    config.dqn.target_update_interval = 9
    return config


class LossTests(unittest.TestCase):
    def test_decoder_sees_entire_sequence(self):
        model = LSTMAutoencoder(2, 4)
        x = torch.randn(3, 5, 2)
        encoded, _ = model.encoder(x)
        expected, _ = model.decoder(encoded)
        torch.testing.assert_close(model(x), expected)

    def test_loss_and_gradient(self):
        z = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([1, 1, 1, 1, 4, 4, 4, 7])
        similarities = F.normalize(z) @ F.normalize(z).T
        pairs = list(itertools.combinations(range(len(z)), 2))
        neg = sum(torch.exp(0.47 * similarities[i, j] / 0.8) for i, j in pairs if labels[i] != labels[j])
        by_class = {}
        for i, j in pairs:
            if labels[i] == labels[j]:
                term = torch.log1p(neg * torch.exp(-similarities[i, j] / 0.8))
                by_class.setdefault(int(labels[i]), []).append(term)
        groups = [torch.stack(terms) for terms in by_class.values()]
        expected = {
            "class_mean": torch.stack([group.mean() for group in groups]).mean(),
            "pair_mean": torch.cat(groups).mean(),
        }
        for reduction, reference in expected.items():
            loss = contrastive_loss(
                z, labels, negative_weight=0.47, temperature=0.8, positive_reduction=reduction
            )
            torch.testing.assert_close(loss, reference)
            (actual_grad,) = torch.autograd.grad(loss, z)
            (ref_grad,) = torch.autograd.grad(reference, z, retain_graph=True)
            torch.testing.assert_close(actual_grad, ref_grad)

    def test_low_temperature_and_invalid_batches(self):
        z = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]], requires_grad=True)
        loss = contrastive_loss(z, torch.tensor([0, 0, 1]), negative_weight=0.3, temperature=0.001)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        for y in ([1, 1, 1], [0, 1, 2]):
            self.assertIsNone(contrastive_loss(z, torch.tensor(y), negative_weight=0.3))


class AgentTests(unittest.TestCase):
    def test_warmup_minimum_epochs_and_zero_loss(self):
        stopper = EarlyStopping(patience=2, min_epochs=6)
        for epoch in (1, 2):
            self.assertFalse(stopper.stop(epoch, None))
        self.assertEqual(stopper.stale, 0)
        for epoch in (3, 4, 5):
            self.assertFalse(stopper.stop(epoch, 0.0))
        self.assertEqual(stopper.best, 0.0)
        self.assertTrue(stopper.stop(6, 0.0))

    def test_terminal_only_replay_and_target_sync(self):
        c = small_config()
        c.runtime.feature_dim = c.runtime.num_classes = 2
        c.dqn.target_update_interval = 6
        agent = make_agent(c, seed=10)
        for _ in range(5):
            self.assertIsNone(agent.observe(torch.randn(1, 3, 2), 0, None, 1.0))
        self.assertEqual(agent.epsilon, 0.3)
        self.assertTrue(np.isfinite(agent.observe(torch.randn(1, 3, 2), 1, None, -1.0)))
        self.assertEqual(agent.updates, 1)
        self.assertLess(agent.epsilon, 0.3)
        for a, b in zip(agent.policy_net.parameters(), agent.target_net.parameters()):
            torch.testing.assert_close(a, b)
            self.assertIsNone(b.grad)


class EstimatorTests(unittest.TestCase):
    def setUp(self):
        self.c = small_config()
        self.x = np.random.default_rng(3).normal(size=(10, 4, 2)).astype("float32")
        self.y = np.repeat(["normal", "A", "B"], [5, 3, 2])

    def test_fit_partial_fit_and_schedule(self):
        self.c.data.class_order = ["B", "normal", "A"]
        self.c.dqn.epsilon_decay_steps = 15
        schedule = {}
        model = CCRL(self.c).fit(
            self.x,
            self.y,
            on_metric=lambda tag, value, step: (
                schedule.update({step: value}) if tag == "epsilon_step" else None
            ),
        )
        self.assertEqual(model.classes_.tolist(), ["B", "normal", "A"])
        self.assertAlmostEqual(model.negative_weight_, 14 / 31)
        self.assertEqual(model.autoencoder_updates_, 10)
        self.assertEqual(model.contrastive_updates_, 2)
        self.assertEqual(model.agent_.updates, 25)
        self.assertLess(schedule[11], schedule[10])
        self.assertEqual(schedule[21], self.c.dqn.final_epsilon)
        self.assertEqual(model.predict_q(self.x).shape, (10, 3))
        self.assertEqual(model.predict(self.x).shape, (10,))
        self.assertEqual(model.agent_.global_step, 30)
        self.assertFalse(model.agent_.policy_net.ae_lstm.training)
        before = {k: v.clone() for k, v in model.agent_.policy_net.state_dict().items()}
        scale = model.scale_.clone()
        self.assertIs(model.partial_fit(self.x[:2] + 1000, self.y[:2]), model)
        self.assertEqual(model.agent_.updates, 27)
        self.assertEqual(model.agent_.global_step, 32)
        self.assertEqual(len(model.agent_.data_pool), 10)
        self.assertTrue(torch.equal(scale, model.scale_))
        changed = [
            k for k, v in model.agent_.policy_net.state_dict().items() if not torch.equal(v, before[k])
        ]
        self.assertTrue(changed)
        self.assertFalse(any(k.startswith("ae_lstm") for k in changed))

    def test_numeric_labels_fixed_epsilon_and_manual_weight(self):
        self.c.simclr.positive_reduction = "pair_mean"
        self.c.simclr.negative_weight = 0.47
        self.c.dqn.epsilon = 0.7
        self.c.data.pretrain_label = 5
        y = torch.tensor([5, 5, 5, 5, 5, 8, 8, 8, 9, 9])
        model = CCRL(self.c).fit(torch.from_numpy(self.x), y)
        self.assertEqual(model.negative_weight_, 0.47)
        self.assertTrue(set(model.predict(self.x)).issubset({5, 8, 9}))
        self.assertEqual(model.agent_.epsilon, 0.7)
        model.partial_fit(self.x[-1:], y[-1:])
        self.assertEqual(model.agent_.epsilon, 0.7)

    def test_fit_is_repeatable_and_isolates_random_state(self):
        cpu_state = torch.random.get_rng_state()
        rng_state = random.getstate()
        model = CCRL(self.c, seed=8).fit(self.x, self.y)
        scores = model.predict_q(self.x)
        self.assertTrue(torch.equal(cpu_state, torch.random.get_rng_state()))
        self.assertEqual(rng_state, random.getstate())
        model.partial_fit(self.x[:1], self.y[:1])
        model.fit(self.x, self.y)
        np.testing.assert_array_equal(model.predict_q(self.x), scores)
        self.assertEqual(model.agent_.global_step, 30)

    def test_training_state_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            model = CCRL(self.c, seed=11).fit(self.x, self.y)
            model.partial_fit(self.x[4:5], self.y[4:5])
            model.save(path)
            restored = CCRL.load(path, device="cpu")
            np.testing.assert_array_equal(model.predict_q(self.x), restored.predict_q(self.x))
            for instance in (model, restored):
                instance.partial_fit(self.x[:5], self.y[:5])
            self.assertEqual(model.agent_.global_step, restored.agent_.global_step)
            self.assertEqual(model.agent_.updates, restored.agent_.updates)
            self.assertEqual(model.agent_.epsilon, restored.agent_.epsilon)
            np.testing.assert_array_equal(model.predict_q(self.x), restored.predict_q(self.x))
            model.save(path, include_training_state=False)
            inference = CCRL.load(path)
            np.testing.assert_array_equal(inference.predict(self.x), model.predict(self.x))
            self.assertFalse(inference.agent_.data_pool)
            with self.assertRaisesRegex(RuntimeError, "training state"):
                inference.partial_fit(self.x, self.y)

    def test_tiny_dataset_survives_warmup(self):
        c = CCRLConfig()
        c.runtime.device = "cpu"
        c.dqn.autoencoder_epochs = c.simclr.epochs = 1
        c.dqn.episodes = 18
        c.dqn.early_stop = 1
        c.dqn.min_epoch = 1
        model = CCRL(c).fit(self.x[:3], ["A", "A", "B"])
        self.assertGreater(model.agent_.updates, 0)
        self.assertGreater(model.agent_.global_step, 50)

    def test_training_validation(self):
        with self.assertRaisesRegex(RuntimeError, "fit"):
            CCRL(self.c).predict(self.x)
        with self.assertRaisesRegex(ValueError, "positive pair"):
            CCRL(self.c).fit(self.x[:3], ["A", "B", "C"])
        with self.assertRaisesRegex(ValueError, "one label"):
            CCRL(self.c).fit(self.x, self.y[:-1])
        with self.assertRaisesRegex(ValueError, "two training classes"):
            CCRL(self.c).fit(self.x[:2], [1, 1])
        with (
            patch("ccrl.training.contrastive_loss", return_value=None),
            self.assertRaisesRegex(ValueError, "no updates"),
        ):
            CCRL(self.c).fit(self.x, self.y)
        self.c.data.pretrain_label = "absent"
        with self.assertRaisesRegex(ValueError, "pretrain_label"):
            CCRL(self.c).fit(self.x, self.y)
        self.c.data.pretrain_label = None
        self.c.dqn.episodes = 1
        self.c.dqn.learn_when_capacity = 10
        self.c.dqn.memory_capacity = 20
        with self.assertRaisesRegex(ValueError, "cannot update"):
            CCRL(self.c).fit(self.x, self.y)

    def test_bad_feedback_cannot_mutate_model(self):
        model = CCRL(self.c).fit(self.x, self.y)
        steps = model.agent_.global_step
        with self.assertRaisesRegex(ValueError, "Unknown class"):
            model.partial_fit(self.x[:2], ["A", "not_seen"])
        with self.assertRaisesRegex(ValueError, "shape"):
            model.predict(self.x[:, :1])
        with self.assertRaisesRegex(ValueError, "finite"):
            model.partial_fit(self.x[:1] * np.nan, ["A"])
        self.assertEqual(model.agent_.global_step, steps)

    def test_experiment_wrapper_and_split_isolation(self):
        groups = {name: self.x[self.y == name] for name in ("normal", "A", "B")}
        splits = ImbalanceCrossValidation(1, 2, 2024)
        expected = list(splits.split(list(groups.values())))
        iterator = splits.split(list(groups.values()))
        self.assertEqual(next(iterator), expected[0])
        with patch.object(random, "sample", side_effect=AssertionError("global RNG used")):
            actual = next(iterator)
        self.assertEqual(actual, expected[1])
        self.c.data.test_samples_per_class = 1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.pkl"
            path.write_bytes(pickle.dumps(groups))
            r = run_ccrl_diag(path, config=self.c, repeats=2)
            self.assertEqual(len(r.folds), 2)
            self.assertTrue(np.isfinite(r.mean_f1))
            for fold in r.folds:
                np.testing.assert_array_equal(np.array(fold.confusion_matrix).sum(1), [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
