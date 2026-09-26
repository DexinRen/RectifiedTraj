from __future__ import annotations

import unittest

import numpy as np
import torch

from encoder_decoder import EncoderDecoder
from theta_model import build_theta_model
from theta_train import train_step
from theta_train import _validate_model_data_contract
from utils.data_loader_standalone import build_online_eval_triplets
from utils.evaluations.benchmark_schema import normalize_data_hypothesis
from utils.evaluations.benchmark_schema import normalize_model_root_with_hypothesis
from utils.evaluations.benchmark_schema import validate_model_root_matches_hypothesis


class _ConstantResidualModel(torch.nn.Module):
    """Return one configured residual vector for every sequence point."""

    def __init__(self, residual: tuple[float, float]):
        super().__init__()
        self.register_buffer(
            "residual",
            torch.tensor(residual, dtype=torch.float32).reshape(1, 1, 2),
        )

    def forward(self, model_input: torch.Tensor) -> torch.Tensor:
        batch_size = int(model_input.shape[0])
        point_count = int(model_input.shape[1])
        return self.residual.expand(batch_size, point_count, 2)


class ResidualRegressionTests(unittest.TestCase):
    """Verify the hybrid ResidualReg training and decoding contract."""

    def test_online_target_is_clean_minus_noisy(self) -> None:
        point_count = 4
        x_t = torch.tensor(
            [
                [
                    [0.0, 0.0],
                    [2.0, 1.0],
                    [4.0, 1.5],
                    [7.0, 2.0],
                ]
            ],
            dtype=torch.float32,
        )
        velocity = torch.tensor(
            [
                [
                    [0.2, -0.1],
                    [0.5, 0.3],
                    [-0.4, 0.8],
                    [1.0, -0.6],
                ]
            ],
            dtype=torch.float32,
        )
        time = torch.tensor([[0.35]], dtype=torch.float32)

        model_input, target, model_time, valid_mask = build_online_eval_triplets(
            x_t,
            velocity,
            time,
            target_k=point_count,
            data_hypothesis="ResidualReg",
            model_type="hybrid_online",
        )

        time_view = time.reshape(1, 1, 1)
        noisy = x_t + velocity * (1.0 - time_view)
        expected_local_input = noisy - noisy[:, :1, :]
        self.assertTrue(torch.allclose(model_input[:, :, :2], expected_local_input))
        self.assertTrue(torch.allclose(model_input[:, :, 2], torch.zeros(1, point_count)))
        self.assertTrue(torch.allclose(target, -velocity))
        self.assertTrue(torch.allclose(model_time, torch.ones_like(model_time)))
        self.assertTrue(torch.allclose(valid_mask, torch.ones_like(valid_mask)))

        translated_input, translated_target, _, _ = build_online_eval_triplets(
            x_t + torch.tensor([[[1000.0, -500.0]]]),
            velocity,
            time,
            target_k=point_count,
            data_hypothesis="ResidualReg",
            model_type="hybrid_online",
        )
        self.assertTrue(torch.allclose(translated_input, model_input))
        self.assertTrue(torch.allclose(translated_target, target))

    def test_direct_regression_target_remains_absolute_clean_position(self) -> None:
        x_t = torch.tensor([[[1.0, 2.0], [4.0, 8.0]]], dtype=torch.float32)
        velocity = torch.tensor([[[0.5, -1.0], [2.0, 3.0]]], dtype=torch.float32)
        time = torch.tensor([[0.25]], dtype=torch.float32)

        _, target, _, _ = build_online_eval_triplets(
            x_t,
            velocity,
            time,
            target_k=2,
            data_hypothesis="DirectReg",
            model_type="hybrid_online",
        )

        expected_clean = x_t - velocity * time.reshape(1, 1, 1)
        self.assertTrue(torch.allclose(target, expected_clean))

    def test_decoder_adds_residual_exactly_once(self) -> None:
        decoder = EncoderDecoder.__new__(EncoderDecoder)
        decoder.model = _ConstantResidualModel((1.25, -0.75))
        decoder.is_causal_mlp = False
        decoder.data_hypothesis = "ResidualReg"
        decoder.input_coord_dim = 3
        decoder.t_delta = 1.0

        noisy = np.array(
            [[0.0, 0.0], [3.0, 2.0], [6.0, 5.0]],
            dtype=np.float32,
        )
        clean = decoder.denoise_chunk_enu(noisy)

        expected = noisy + np.array([1.25, -0.75], dtype=np.float32)
        np.testing.assert_allclose(clean, expected, rtol=0.0, atol=1e-6)

    def test_hybrid_output_is_sequence_shaped_and_causal(self) -> None:
        runtime = {
            "config": {
                "model_type": "hybrid_online",
                "data_hypothesis": "ResidualReg",
                "use_time_conditioning": False,
                "K": 6,
                "coord_dim": 2,
                "input_coord_dim": 3,
                "hidden": 8,
                "layers": 1,
                "cnn_layers": 1,
                "nhead": 2,
                "noise_dim": 8,
                "kernel_size": 3,
                "dropout": 0.0,
            }
        }
        torch.manual_seed(11)
        model = build_theta_model(runtime)
        model.eval()
        self.assertFalse(hasattr(model, "noise_embed"))
        self.assertFalse(hasattr(model, "noise_proj"))
        original = torch.randn(2, 6, 3)
        mutated = original.clone()
        mutated[:, 4:, :2] += 100.0
        with torch.no_grad():
            original_output = model(original)
            mutated_output = model(mutated)

        self.assertEqual(tuple(original_output.shape), (2, 6, 2))
        with self.assertRaisesRegex(ValueError, "does not accept t input"):
            model(original, torch.ones(2, 1))
        self.assertTrue(
            torch.allclose(
                original_output[:, :4, :],
                mutated_output[:, :4, :],
                rtol=0.0,
                atol=1e-6,
            )
        )

    def test_training_contract_requires_online_hybrid(self) -> None:
        valid_packet = _validate_model_data_contract(
            {
                "model_type": "hybrid_online",
                "data_hypothesis": "ResidualReg",
                "prediction_mode": "online",
                "use_time_conditioning": False,
            }
        )
        self.assertEqual(valid_packet["error_code"], 0)
        self.assertEqual(valid_packet["data_hypothesis"], "ResidualReg")

        with self.assertRaisesRegex(KeyError, "requires use_time_conditioning=false"):
            _validate_model_data_contract(
                {
                    "model_type": "hybrid_online",
                    "data_hypothesis": "ResidualReg",
                    "prediction_mode": "online",
                }
            )

        with self.assertRaisesRegex(ValueError, "requires model_type=hybrid_online"):
            _validate_model_data_contract(
                {
                    "model_type": "causal_mlp",
                    "data_hypothesis": "ResidualReg",
                    "prediction_mode": "online",
                    "use_time_conditioning": False,
                }
            )

    def test_train_step_accepts_full_residual_sequence(self) -> None:
        config = {
            "model_type": "hybrid_online",
            "data_hypothesis": "ResidualReg",
            "use_time_conditioning": False,
            "K": 4,
            "coord_dim": 2,
            "input_coord_dim": 3,
            "hidden": 8,
            "layers": 1,
            "cnn_layers": 1,
            "nhead": 2,
            "noise_dim": 8,
            "kernel_size": 3,
            "dropout": 0.0,
            "lr_floor": 1e-8,
        }
        runtime = {
            "config": config,
            "device": torch.device("cpu"),
            "loss_mask": None,
        }
        runtime["model"] = build_theta_model(runtime)
        runtime["optimizer"] = torch.optim.AdamW(
            runtime["model"].parameters(),
            lr=1e-3,
        )
        runtime["scheduler"] = torch.optim.lr_scheduler.LambdaLR(
            runtime["optimizer"],
            lambda _: 1.0,
        )
        batch = build_online_eval_triplets(
            torch.randn(3, 4, 2),
            torch.randn(3, 4, 2),
            torch.rand(3, 1),
            target_k=4,
            data_hypothesis="ResidualReg",
            model_type="hybrid_online",
        )

        result = train_step(runtime, batch)

        self.assertGreater(result["loss"], 0.0)
        self.assertGreater(result["mean_error"], 0.0)

    def test_benchmark_schema_preserves_residual_family(self) -> None:
        self.assertEqual(normalize_data_hypothesis("rr"), "ResidualReg")
        self.assertEqual(
            normalize_model_root_with_hypothesis("./bin/model", "ResidualReg"),
            "bin/model/ResidualReg_online",
        )
        validate_model_root_matches_hypothesis(
            "./bin/model/ResidualReg_online",
            "ResidualReg",
            context="test",
        )
        with self.assertRaisesRegex(ValueError, "must match data_hypothesis"):
            validate_model_root_matches_hypothesis(
                "./bin/model/DirectReg_online",
                "ResidualReg",
                context="test",
            )


if __name__ == "__main__":
    unittest.main()
