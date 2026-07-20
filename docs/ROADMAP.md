# Project Roadmap

This document collects possible features and research directions for the
CarRacing world-model project. It is an idea backlog, not a commitment to a
particular implementation order.

## Recommended Next Milestone

Build dream-rollout visualization and a repeatable evaluation suite first.
Together, these make it possible to distinguish failures in visual compression,
temporal prediction, and control before increasing model complexity.

- Render real frames alongside VAE reconstructions and decoded world-model
  predictions.
- Support multi-step imagined rollouts to reveal accumulated prediction drift.
- Track reconstruction loss, one-step latent error, reward error, rollout drift,
  real-environment score, and score variance across fixed seeds.
- Save checkpoint comparisons and frame-by-frame episode replays.

## Modeling Improvements

- **Uncertainty-aware dynamics:** Predict a distribution over future states or
  use an ensemble of dynamics models. Let the controller account for uncertainty
  and avoid exploiting poorly modeled states.
- **Recurrent controller:** Give the policy memory so it can infer velocity,
  steering momentum, and track direction from recent latent states.
- **Continuous actions:** Replace the discrete action bins with continuous
  steering, throttle, and brake outputs.
- **Model-predictive control:** Simulate candidate action sequences in the world
  model, score them, and execute the first action from the best sequence.
- **Reward shaping:** Penalize leaving the road, excessive braking, oscillating
  steering, and low forward progress while preserving the environment reward as
  the primary objective.

## Data and Training

- **Prioritized data collection:** Collect more real-environment samples from
  unfamiliar states and states with high world-model prediction error.
- **Curriculum training:** Start with road following and survival, then
  progressively optimize speed and lap score.
- **Human demonstrations:** Add keyboard driving and episode recording, then use
  behavior cloning to initialize the controller before reinforcement learning.
- **Track generalization:** Use separate training and evaluation seeds and
  report performance on unseen track layouts.
- **Visual robustness experiments:** Add irrelevant scenery, color shifts,
  weather effects, or camera noise to test whether the latent representation
  focuses on actionable driving dynamics.

## Analysis and Tooling

- **Prediction dashboard:** Display real, reconstructed, and predicted frames
  together with latent error, reward error, and rollout drift over time.
- **Latent inspection:** Plot latent embeddings colored by speed, steering, road
  contact, and track curvature to reveal what the VAE represents.
- **Replay viewer:** Save actions, rewards, reconstructions, predictions, and
  controller confidence for frame-by-frame inspection.
- **Checkpoint evaluation:** Automatically compare checkpoints using fixed data,
  fixed environment seeds, and aggregate metrics.

## Possible Sequence

1. Dream rollouts, replay artifacts, and baseline evaluation metrics.
2. Held-out track seeds and automated checkpoint comparison.
3. Recurrent controller and continuous-action policy.
4. Prioritized collection and curriculum training.
5. Uncertainty-aware dynamics and model-predictive control.
6. Human demonstrations and visual robustness experiments.
