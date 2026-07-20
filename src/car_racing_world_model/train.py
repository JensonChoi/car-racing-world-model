from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from car_racing_world_model.actions import DISCRETE_ACTIONS, action_from_index, sample_action
from car_racing_world_model.datasets import (
    Episode,
    FrameDataset,
    LatentDataset,
    LatentEpisode,
    LatentSequenceDataset,
    frame_episode_paths,
    load_frame_episode,
    save_frame_episode,
    save_latent_episode,
    split_latent_episode_paths,
)
from car_racing_world_model.device import default_device
from car_racing_world_model.inference import PolicyInference
from car_racing_world_model.models import ConvVAE, LatentDynamics, LatentQNetwork, LSTMState
from car_racing_world_model.preprocess import preprocess_observation
from car_racing_world_model.replay import ReplayBuffer


@dataclass(frozen=True)
class CollectConfig:
    output_dir: Path = Path("data/frames")
    episodes: int = 100
    max_steps: int = 1000
    seed: int = 0


@dataclass(frozen=True)
class VAETrainConfig:
    data_dir: Path = Path("data/frames")
    checkpoint_dir: Path = Path("checkpoints")
    epochs: int = 10
    batch_size: int = 64
    lr: float = 1e-3
    beta: float = 1e-4
    latent_dim: int = 32
    limit_frames: int | None = None


@dataclass(frozen=True)
class EncodeConfig:
    data_dir: Path = Path("data/frames")
    output_dir: Path = Path("data/latents")
    checkpoint: Path = Path("checkpoints/vae.pt")
    latent_dim: int = 32
    batch_size: int = 256


@dataclass(frozen=True)
class DynamicsTrainConfig:
    data_dir: Path = Path("data/latents")
    checkpoint_dir: Path = Path("checkpoints")
    epochs: int = 10
    batch_size: int = 64
    sequence_length: int = 8
    lr: float = 1e-3
    latent_dim: int = 32
    hidden_dim: int = 128


@dataclass(frozen=True)
class ControllerTrainConfig:
    dynamics_checkpoint: Path = Path("checkpoints/world_model.pt")
    data_dir: Path = Path("data/latents")
    checkpoint_dir: Path = Path("checkpoints")
    episodes: int = 100
    max_steps: int = 200
    latent_dim: int = 32
    lr: float = 1e-4
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.1
    replay_capacity: int = 50_000
    replay_warmup: int = 1_000
    batch_size: int = 64
    target_update_interval: int = 500
    gradient_clip_norm: float = 10.0


@dataclass(frozen=True)
class EvaluateConfig:
    vae_checkpoint: Path = Path("checkpoints/vae.pt")
    controller_checkpoint: Path = Path("checkpoints/controller.pt")
    output_dir: Path = Path("runs/eval")
    episodes: int = 5
    max_steps: int = 1000
    latent_dim: int = 32
    seed: int = 0
    video: bool = False


def make_env(render_mode: str | None = None) -> gym.Env:
    return gym.make("CarRacing-v3", continuous=True, render_mode=render_mode)


def collect_data(config: CollectConfig) -> list[Path]:
    rng = np.random.default_rng(config.seed)
    env = make_env()
    written: list[Path] = []
    try:
        for episode_index in tqdm(range(config.episodes), desc="collect"):
            obs, _ = env.reset(seed=config.seed + episode_index)
            frames: list[np.ndarray] = []
            actions: list[np.ndarray] = []
            rewards: list[float] = []
            dones: list[bool] = []
            for _ in range(config.max_steps):
                action = sample_action(rng)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                frames.append(preprocess_observation(obs))
                actions.append(action.astype(np.float32))
                rewards.append(float(reward))
                done = bool(terminated or truncated)
                dones.append(done)
                obs = next_obs
                if done:
                    break
            path = config.output_dir / f"episode_{episode_index:05d}.npz"
            save_frame_episode(
                path,
                Episode(
                    frames=np.stack(frames),
                    actions=np.stack(actions),
                    rewards=np.asarray(rewards, dtype=np.float32),
                    dones=np.asarray(dones, dtype=bool),
                ),
            )
            written.append(path)
    finally:
        env.close()
    return written


def vae_loss(
    recon: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    recon_loss = nn.functional.mse_loss(recon, x, reduction="mean")
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl


def train_vae(config: VAETrainConfig) -> Path:
    device = default_device()
    dataset = FrameDataset(config.data_dir, limit_frames=config.limit_frames)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    model = ConvVAE(config.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    model.train()
    for epoch in range(config.epochs):
        losses: list[float] = []
        for batch in tqdm(loader, desc=f"vae {epoch + 1}/{config.epochs}"):
            batch = batch.to(device)
            recon, mu, logvar, _ = model(batch)
            loss = vae_loss(recon, batch, mu, logvar, config.beta)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(f"vae epoch={epoch + 1} loss={np.mean(losses):.6f}")
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = config.checkpoint_dir / "vae.pt"
    torch.save({"model": model.state_dict(), "latent_dim": config.latent_dim}, path)
    return path


def encode_dataset(config: EncodeConfig) -> list[Path]:
    device = default_device()
    model = ConvVAE(config.latent_dim).to(device)
    checkpoint = torch.load(config.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    written: list[Path] = []
    for path in tqdm(frame_episode_paths(config.data_dir), desc="encode"):
        episode = load_frame_episode(path)
        latents: list[np.ndarray] = []
        loader = DataLoader(torch.from_numpy(episode.frames), batch_size=config.batch_size)
        with torch.no_grad():
            for batch in loader:
                mu, _ = model.encode(batch.to(device))
                latents.append(mu.cpu().numpy().astype(np.float32))
        out_path = config.output_dir / path.name
        save_latent_episode(
            out_path,
            LatentEpisode(
                latents=np.concatenate(latents, axis=0),
                actions=episode.actions,
                rewards=episode.rewards,
                dones=episode.dones,
            ),
        )
        written.append(out_path)
    return written


def _masked_latent_loss(
    predictions: torch.Tensor, targets: torch.Tensor, target_mask: torch.Tensor
) -> torch.Tensor:
    if not torch.any(target_mask):
        return predictions.sum() * 0.0
    return nn.functional.mse_loss(predictions[target_mask], targets[target_mask])


def train_world_model(config: DynamicsTrainConfig) -> Path:
    device = default_device()
    train_paths, val_paths = split_latent_episode_paths(config.data_dir)
    train_dataset = LatentSequenceDataset(train_paths, config.sequence_length)
    val_dataset = LatentSequenceDataset(val_paths, config.sequence_length)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size)
    model = LatentDynamics(config.latent_dim, hidden_dim=config.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    criterion = nn.MSELoss()
    negative_dones = train_dataset.transition_count - train_dataset.done_count
    positive_dones = max(1, train_dataset.done_count)
    done_pos_weight = torch.tensor(
        max(1.0, negative_dones / positive_dones), dtype=torch.float32, device=device
    )
    done_criterion = nn.BCEWithLogitsLoss(pos_weight=done_pos_weight)
    for epoch in range(config.epochs):
        model.train()
        train_losses: list[float] = []
        for latents, actions, targets, rewards, dones, target_mask in tqdm(
            train_loader, desc=f"world {epoch + 1}/{config.epochs}"
        ):
            latents = latents.to(device)
            actions = actions.to(device)
            targets = targets.to(device)
            rewards = rewards.to(device)
            dones = dones.to(device)
            target_mask = target_mask.to(device)
            pred_latents, pred_rewards, pred_done_logits, _ = model(latents, actions)
            loss = (
                _masked_latent_loss(pred_latents, targets, target_mask)
                + 0.1 * criterion(pred_rewards, rewards)
                + 0.1 * done_criterion(pred_done_logits, dones)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for latents, actions, targets, rewards, dones, target_mask in val_loader:
                pred_latents, pred_rewards, pred_done_logits, _ = model(
                    latents.to(device), actions.to(device)
                )
                loss = (
                    _masked_latent_loss(pred_latents, targets.to(device), target_mask.to(device))
                    + 0.1 * criterion(pred_rewards, rewards.to(device))
                    + 0.1 * done_criterion(pred_done_logits, dones.to(device))
                )
                val_losses.append(float(loss.detach().cpu()))
        print(
            f"world epoch={epoch + 1} train={np.mean(train_losses):.6f} "
            f"val={np.mean(val_losses):.6f}"
        )
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = config.checkpoint_dir / "world_model.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "latent_dim": config.latent_dim,
            "hidden_dim": config.hidden_dim,
        },
        path,
    )
    return path


def _load_dynamics(path: Path, latent_dim: int) -> LatentDynamics:
    checkpoint = torch.load(path, map_location="cpu")
    if "done_head.weight" not in checkpoint["model"]:
        raise ValueError(
            "world model checkpoint does not include terminal prediction; retrain the world model"
        )
    hidden_dim = int(checkpoint.get("hidden_dim", 128))
    model = LatentDynamics(latent_dim, hidden_dim=hidden_dim)
    model.load_state_dict(checkpoint["model"])
    return model


def _controller_target(
    reward: torch.Tensor,
    online_next_q_values: torch.Tensor,
    target_next_q_values: torch.Tensor,
    done: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    next_actions = online_next_q_values.argmax(dim=-1, keepdim=True)
    bootstrap = target_next_q_values.gather(1, next_actions).squeeze(1)
    return reward + gamma * (~done).to(reward.dtype) * bootstrap


def _validate_controller_config(config: ControllerTrainConfig) -> None:
    if config.batch_size < 1:
        raise ValueError("controller batch size must be positive")
    if not config.batch_size <= config.replay_warmup <= config.replay_capacity:
        raise ValueError(
            "replay settings must satisfy batch_size <= replay_warmup <= replay_capacity"
        )
    if config.target_update_interval < 1:
        raise ValueError("target_update_interval must be positive")
    if config.gradient_clip_norm <= 0.0:
        raise ValueError("gradient_clip_norm must be positive")


def train_controller(config: ControllerTrainConfig) -> Path:
    _validate_controller_config(config)
    device = default_device()
    initial_latents = LatentDataset(config.data_dir)
    dataset_latent_dim = initial_latents[0].numel()
    if dataset_latent_dim != config.latent_dim:
        raise ValueError(
            f"latent dataset has dimension {dataset_latent_dim}, expected {config.latent_dim}"
        )
    dynamics = _load_dynamics(config.dynamics_checkpoint, config.latent_dim).to(device)
    dynamics.eval()
    q = LatentQNetwork(config.latent_dim, len(DISCRETE_ACTIONS)).to(device)
    target_q = LatentQNetwork(config.latent_dim, len(DISCRETE_ACTIONS)).to(device)
    target_q.load_state_dict(q.state_dict())
    target_q.requires_grad_(False)
    target_q.eval()
    optimizer = torch.optim.Adam(q.parameters(), lr=config.lr)
    replay = ReplayBuffer(config.replay_capacity, config.latent_dim)
    rng = random.Random(0)
    replay_rng = random.Random(1)
    losses: list[float] = []
    q_magnitudes: list[float] = []
    update_count = 0
    for episode in tqdm(range(config.episodes), desc="controller"):
        latent = initial_latents[rng.randrange(len(initial_latents))].unsqueeze(0).to(device)
        dynamics_state: LSTMState | None = None
        epsilon = max(
            config.epsilon_end,
            config.epsilon_start
            - (config.epsilon_start - config.epsilon_end) * episode / max(1, config.episodes - 1),
        )
        for _ in range(config.max_steps):
            if rng.random() < epsilon:
                action_index = rng.randrange(len(DISCRETE_ACTIONS))
            else:
                with torch.no_grad():
                    action_index = int(q(latent).argmax(dim=-1).item())
            action = torch.from_numpy(action_from_index(action_index)).to(device).view(1, 1, 3)
            with torch.no_grad():
                pred_latents, pred_rewards, pred_done_logits, dynamics_state = dynamics(
                    latent.view(1, 1, -1), action, dynamics_state
                )
                next_latent = pred_latents[:, -1, :]
                reward = pred_rewards[:, -1]
                done = pred_done_logits[:, -1] >= 0.0
            replay.add(latent, action_index, reward, next_latent, done)
            if len(replay) >= config.replay_warmup:
                batch = replay.sample(config.batch_size, replay_rng, device)
                predicted_q = q(batch.latents).gather(1, batch.actions.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    target = _controller_target(
                        batch.rewards,
                        q(batch.next_latents),
                        target_q(batch.next_latents),
                        batch.dones,
                        config.gamma,
                    )
                loss = nn.functional.smooth_l1_loss(predicted_q, target)
                if not torch.isfinite(loss):
                    raise RuntimeError("controller loss became non-finite")
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), config.gradient_clip_norm)
                optimizer.step()
                update_count += 1
                if update_count % config.target_update_interval == 0:
                    target_q.load_state_dict(q.state_dict())
                losses.append(float(loss.detach().cpu()))
                q_magnitudes.append(float(predicted_q.detach().abs().mean().cpu()))
            latent = next_latent.detach()
            if bool(done.item()):
                break
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = config.checkpoint_dir / "controller.pt"
    mean_loss = float(np.mean(losses)) if losses else float("nan")
    mean_abs_q = float(np.mean(q_magnitudes)) if q_magnitudes else float("nan")
    print(
        f"controller updates={update_count} replay={len(replay)} "
        f"loss={mean_loss:.6f} mean_abs_q={mean_abs_q:.6f}"
    )
    torch.save(
        {
            "model": q.state_dict(),
            "latent_dim": config.latent_dim,
            "training": {
                "updates": update_count,
                "replay_size": len(replay),
                "mean_loss": mean_loss,
                "mean_abs_q": mean_abs_q,
            },
        },
        path,
    )
    return path


def evaluate(config: EvaluateConfig) -> dict[str, float]:
    policy = PolicyInference.load(
        config.vae_checkpoint,
        config.controller_checkpoint,
        config.latent_dim,
    )
    env = make_env(render_mode="rgb_array" if config.video else None)
    returns: list[float] = []
    config.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        for episode_index in range(config.episodes):
            obs, _ = env.reset(seed=config.seed + episode_index)
            total = 0.0
            video_frames: list[np.ndarray] = []
            for _ in range(config.max_steps):
                action_index = policy.select_action(obs)
                obs, reward, terminated, truncated, _ = env.step(action_from_index(action_index))
                total += float(reward)
                if config.video:
                    rendered = env.render()
                    video_frames.append(rendered if rendered is not None else obs)
                if terminated or truncated:
                    break
            returns.append(total)
            if config.video and video_frames:
                imageio.mimsave(config.output_dir / f"episode_{episode_index:03d}.mp4", video_frames, fps=30)
    finally:
        env.close()
    metrics = {"mean_return": float(np.mean(returns)), "episodes": float(len(returns))}
    print(metrics)
    return metrics
