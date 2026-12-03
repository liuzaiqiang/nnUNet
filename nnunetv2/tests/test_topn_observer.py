"""Unit tests for ranking and model-only observation snapshots, no real data required."""
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nnunetv2.training.topn_observer import (
    TopNBoard, TopNObserver, checkpoint_name, config_from_env, should_enter,
    is_synapse_dataset, SYNAPSE_LABELS,
)


class TestTopNObserver(unittest.TestCase):
    def test_synapse_only_gate(self):
        self.assertTrue(is_synapse_dataset("Dataset801_Synapse", SYNAPSE_LABELS))
        self.assertTrue(is_synapse_dataset("Dataset123_Synapse_CT", SYNAPSE_LABELS))
        for name in ("Dataset802_ColonDB", "Dataset027_ACDC", "Dataset999_BTCV", "Dataset801_SynapseOther"):
            self.assertFalse(is_synapse_dataset(name, SYNAPSE_LABELS))
        self.assertFalse(is_synapse_dataset("Dataset801_Synapse", {"background": 0, "polyp": 1}))


    def test_config_and_boundary(self):
        with patch.dict("os.environ", {"TOPN_ENABLED": "0"}, clear=True):
            self.assertIsNone(config_from_env())
        with patch.dict("os.environ", {"TOPN_ENABLED": "1", "TOPN_SIZE": "0"}, clear=True):
            with self.assertRaises(ValueError):
                config_from_env()
        self.assertFalse(should_enter(.838999, [], 6, 83.9))
        self.assertTrue(should_enter(.839, [], 6, 83.9))
        self.assertFalse(should_enter(.839, [{"rank_dice": .839}], 1, 0))
        self.assertFalse(should_enter(math.nan, [], 6, 0))
        self.assertEqual(checkpoint_name(7, .851234, 12.5), "epoch_007_dice_85.1234_hd95_12.5000.pth")
        self.assertEqual(checkpoint_name(7, None, None), "epoch_007_dice_NA_hd95_NA.pth")

    def test_dynamic_board_and_external_metrics_cannot_rank(self):
        config = {"size": 2, "threshold_percent": 50}
        with TemporaryDirectory() as folder:
            b = TopNBoard(folder, config, 0)
            calls = []
            def snapshot(path):
                path.write_bytes(b"model-only snapshot")
            def observe(path, reports):
                calls.append(reports)
                if len(calls) == 2:
                    raise RuntimeError("mock inference failure")
                # Attempted score overwrite must be ignored; metric direction is deliberately inverted.
                return {"rank_dice": 1., "epoch": 99, "admitted": False,
                        "external_dice": .99 if len(calls) == 1 else .1, "external_hd95": 12.}
            for e, score in enumerate([.4, .6, .8, .6, .7, .8, .81], 1):
                b.process(e, score, snapshot, observe)
            self.assertEqual(len(calls), 5)
            self.assertEqual([x["epoch"] for x in b.state["entries"]], [7, 3])
            self.assertEqual([x["rank_dice"] for x in b.state["entries"]], [.81, .8])
            self.assertEqual(len(list(b.root.glob("epoch_*.pth"))), 2)
            self.assertIn("NA", b.state["entries"][1]["checkpoint"])
            self.assertEqual(len((b.root / "history.jsonl").read_text().splitlines()), 7)
            b2 = TopNBoard(folder, config, 7)
            self.assertEqual(b2.state, b.state)
            b3 = TopNBoard(folder, config, 4)
            self.assertEqual(b3.state["entries"], [])
            self.assertEqual(len(list(Path(folder).glob("topn_rollback_*"))), 1)

    def test_snapshot_does_not_modify_training_network(self):
        import torch
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3), torch.nn.BatchNorm2d(2))
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=.01, momentum=.99)
        model(torch.rand(2, 1, 8, 8)).mean().backward()
        opt.step()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        grads = [p.grad.clone() for p in model.parameters()]
        momentum = [opt.state[p]["momentum_buffer"].clone() for p in model.parameters()]
        rng = torch.random.get_rng_state().clone()
        fake = SimpleNamespace(network=model, configuration_name="2d", current_epoch=2,
                               inference_allowed_mirroring_axes=(0, 1))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "candidate.pth"
            TopNObserver.snapshot(fake, path)
            snap = torch.load(path, weights_only=True, map_location="cpu")
            self.assertTrue(snap["observation_only"])
            self.assertNotIn("optimizer_state", snap)
            self.assertEqual(snap["current_epoch"], 3)
            self.assertTrue(all(torch.equal(before[k], v) for k, v in snap["network_weights"].items()))
            self.assertTrue(model.training)
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            self.assertTrue(all(torch.equal(before[k], v) for k, v in model.state_dict().items()))
            self.assertTrue(all(torch.equal(g, p.grad) for g, p in zip(grads, model.parameters())))
            self.assertTrue(all(torch.equal(m, opt.state[p]["momentum_buffer"]) for m, p in zip(momentum, model.parameters())))


if __name__ == "__main__":
    unittest.main()
