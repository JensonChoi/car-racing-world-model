# CarRacing World Model

[![CI](https://github.com/JensonChoi/car-racing-world-model/actions/workflows/ci.yml/badge.svg)](https://github.com/JensonChoi/car-racing-world-model/actions/workflows/ci.yml)

An educational pixel-to-control world-model project for Gymnasium CarRacing.
The pipeline separates visual representation learning, temporal sequence
modeling, and controller training:

1. **VAE encoder** compresses `64x64x3` frames to 32-d latent vectors.
2. **LSTM world model** predicts the next latent from latent/action history.
3. **Controller** learns over latent states and can be evaluated in the real
   CarRacing environment.

The defaults are intentionally small so each stage can smoke-run locally. Larger
runs need more collected episodes and longer training.

## Documentation

- [Architecture](docs/ARCHITECTURE.md): component design, data flow, artifact
  dependencies, and current system constraints.
- [Known bugs](docs/BUGS.md): confirmed defects, modeling limitations, and the
  recommended fix order.
- [Roadmap](docs/ROADMAP.md): planned experiments, diagnostics, and possible
  model improvements.

## Continuous Integration

GitHub Actions runs the test suite on Python 3.11 and 3.12 for pull requests to
`main`, pushes to `main`, and manual workflow runs. Successful `main` pushes and
manual runs also build a wheel and source archive. Download those packages from
the run's **Artifacts** section as `python-package-<commit SHA>`; they are kept
for 14 days.

## Setup

```bash
uv sync --extra dev
```

Gymnasium CarRacing uses Box2D. If Box2D fails to install on your platform,
install the system build dependencies recommended by Gymnasium, then rerun
`uv sync --extra dev`.

## Pipeline

```bash
uv run collect-data --episodes 100 --max-steps 1000
uv run train-vae --epochs 10
uv run encode-dataset
uv run train-world-model --epochs 10
uv run train-controller --episodes 100
uv run evaluate --episodes 5 --video
```

## Live Demo

Run the trained controller in a local browser dashboard:

```bash
uv run demo
```

Open `http://127.0.0.1:8000` to view the live game, score, step, reward, and
selected action. **Start** begins or resumes the current episode, **Stop**
pauses it, and **New Episode** resets the environment with the next seed.
Completed episodes remain paused until a new episode is requested.

The demo reads `checkpoints/vae.pt` and `checkpoints/controller.pt` by default.
Paths, seed, maximum steps, frame rate, host, and port can be changed with CLI
options; run `uv run demo --help` for the complete list.

Fast smoke path:

```bash
uv run collect-data --episodes 2 --max-steps 50
uv run train-vae --epochs 1 --limit-frames 128
uv run encode-dataset
uv run train-world-model --epochs 1
uv run train-controller --episodes 1 --max-steps 20 \
  --replay-capacity 32 --replay-warmup 8 --batch-size 8 \
  --target-update-interval 4
uv run evaluate --episodes 1 --max-steps 20
```

## Artifacts

- Frame episodes: `data/frames/episode_*.npz`
- Latent episodes: `data/latents/episode_*.npz`
- Checkpoints: `checkpoints/`
- Logs and videos: `runs/`

These directories are ignored by git.
