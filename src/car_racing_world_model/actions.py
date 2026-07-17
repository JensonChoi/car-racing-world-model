from __future__ import annotations

import numpy as np


DISCRETE_ACTIONS = np.asarray(
    [
        [0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.8],
        [-1.0, 0.7, 0.0],
        [1.0, 0.7, 0.0],
    ],
    dtype=np.float32,
)

ACTION_LABELS = (
    "Coast",
    "Steer left",
    "Steer right",
    "Accelerate",
    "Brake",
    "Left + accelerate",
    "Right + accelerate",
)

if len(ACTION_LABELS) != len(DISCRETE_ACTIONS):
    raise RuntimeError("action labels must match the discrete action vocabulary")


def action_from_index(index: int) -> np.ndarray:
    if index < 0 or index >= len(DISCRETE_ACTIONS):
        raise IndexError(f"action index {index} outside [0, {len(DISCRETE_ACTIONS)})")
    return DISCRETE_ACTIONS[index].copy()


def action_label(index: int) -> str:
    if index < 0 or index >= len(ACTION_LABELS):
        raise IndexError(f"action index {index} outside [0, {len(ACTION_LABELS)})")
    return ACTION_LABELS[index]


def sample_action(rng: np.random.Generator | None = None) -> np.ndarray:
    generator = rng if rng is not None else np.random.default_rng()
    return action_from_index(int(generator.integers(len(DISCRETE_ACTIONS))))
