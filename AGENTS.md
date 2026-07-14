# Repository Guidelines

## Project Structure & Module Organization

This is a `uv`-managed Python project for a Gymnasium CarRacing world-model agent.
Source lives in `src/car_racing_world_model/`. Core modules cover image
preprocessing, episode datasets, PyTorch models, training loops, controller
logic, and CLI entrypoints. Tests live in `tests/`.

Generated artifacts belong in ignored directories such as `data/`, `runs/`,
`checkpoints/`, and `videos/`.

## Build, Test, and Development Commands

- `uv sync --extra dev`: create or update the local environment.
- `uv run collect-data --episodes 100`: collect CarRacing frame episodes.
- `uv run train-vae --epochs 10`: train the visual VAE.
- `uv run encode-dataset`: encode frame episodes into latent episodes.
- `uv run train-world-model --epochs 10`: train LSTM latent dynamics.
- `uv run train-controller --episodes 100`: train a latent-space controller.
- `uv run evaluate --episodes 5`: evaluate and optionally save videos.
- `uv run python -m pytest`: run the test suite.

## Coding Style & Naming Conventions

Use Python 3.11+ syntax, type hints for public functions, and small dataclasses
for configuration. Use `snake_case` for functions and modules and `PascalCase`
for classes. Keep comments concise and reserved for non-obvious behavior.

## Testing Guidelines

Use `pytest`. Keep tests focused on data contracts, tensor shapes, preprocessing,
action mapping, and CLI import behavior. Do not require long training runs in
automated tests.
