"""Exercise the supplied checkpoint without data or specialized hardware."""

import json
from pathlib import Path
import sys
import unittest

import torch

PROJECT = Path(__file__).resolve().parents[1] / "project"
sys.path.insert(0, str(PROJECT))
from models import HorizonTransformer  # noqa: E402


class CheckpointSmokeTest(unittest.TestCase):
    def test_checkpoint_loads_and_predicts(self):
        torch.set_num_threads(1)
        config = json.loads((PROJECT / "config" / "config.json").read_text())
        model = HorizonTransformer(
            num_gears=config["num_gears"],
            input_dim=config["num_model_features"],
            d_model=config["d_model"],
            nhead=config["nhead"],
            num_encoder_layers=config["num_encoder_layers"],
            num_decoder_layers=config["num_decoder_layers"],
            dropout=config["dropout"],
            future_horizon=config["future_horizon_steps"],
            past_context=config["past_context_steps"],
            model_architecture=config["model_architecture"],
        )
        state = torch.load(
            PROJECT / "checkpoints" / "best_model_overall.pth",
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in state.items()})
        model.eval()
        sample = torch.zeros(
            1,
            config["past_context_steps"] + config["future_horizon_steps"],
            config["num_model_features"],
        )
        with torch.no_grad():
            torque, soft_gears, hard_gears, brake = model(sample, tau=0.1)
        horizon, gears = config["future_horizon_steps"], config["num_gears"]
        self.assertEqual(tuple(torque.shape), (1, horizon, 1))
        self.assertEqual(tuple(soft_gears.shape), (1, horizon, gears))
        self.assertEqual(tuple(hard_gears.shape), (1, horizon, gears))
        self.assertEqual(tuple(brake.shape), (1, horizon, 1))
        for result in (torque, soft_gears, hard_gears, brake):
            self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.allclose(hard_gears.sum(dim=-1), torch.ones(1, horizon)))


if __name__ == "__main__":
    unittest.main()
