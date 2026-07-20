from __future__ import annotations

import argparse
from pathlib import Path

from car_racing_world_model.train import (
    CollectConfig,
    ControllerTrainConfig,
    DynamicsTrainConfig,
    EncodeConfig,
    EvaluateConfig,
    VAETrainConfig,
    collect_data,
    encode_dataset,
    evaluate,
    train_controller,
    train_vae,
    train_world_model,
)


def collect_data_main() -> None:
    parser = argparse.ArgumentParser(description="Collect CarRacing frame episodes.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/frames"))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    collect_data(CollectConfig(**vars(args)))


def train_vae_main() -> None:
    parser = argparse.ArgumentParser(description="Train the convolutional VAE.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/frames"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--limit-frames", type=int, default=None)
    args = parser.parse_args()
    train_vae(VAETrainConfig(**vars(args)))


def encode_dataset_main() -> None:
    parser = argparse.ArgumentParser(description="Encode frame episodes to latent episodes.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/frames"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/latents"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/vae.pt"))
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    encode_dataset(EncodeConfig(**vars(args)))


def train_world_model_main() -> None:
    parser = argparse.ArgumentParser(description="Train LSTM latent dynamics.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/latents"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    args = parser.parse_args()
    train_world_model(DynamicsTrainConfig(**vars(args)))


def train_controller_main() -> None:
    parser = argparse.ArgumentParser(description="Train a latent-space Q controller.")
    parser.add_argument("--dynamics-checkpoint", type=Path, default=Path("checkpoints/world_model.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/latents"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.1)
    parser.add_argument("--replay-capacity", type=int, default=50_000)
    parser.add_argument("--replay-warmup", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--target-update-interval", type=int, default=500)
    parser.add_argument("--gradient-clip-norm", type=float, default=10.0)
    args = parser.parse_args()
    train_controller(ControllerTrainConfig(**vars(args)))


def evaluate_main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the controller in real CarRacing.")
    parser.add_argument("--vae-checkpoint", type=Path, default=Path("checkpoints/vae.pt"))
    parser.add_argument("--controller-checkpoint", type=Path, default=Path("checkpoints/controller.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/eval"))
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    evaluate(EvaluateConfig(**vars(args)))


def demo_main() -> None:
    from car_racing_world_model.demo import DemoConfig, run_demo

    parser = argparse.ArgumentParser(description="Run the live CarRacing controller dashboard.")
    parser.add_argument("--vae-checkpoint", type=Path, default=Path("checkpoints/vae.pt"))
    parser.add_argument("--controller-checkpoint", type=Path, default=Path("checkpoints/controller.pt"))
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    run_demo(DemoConfig(**vars(args)))
