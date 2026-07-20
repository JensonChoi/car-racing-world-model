# Architecture

## Overview

This project implements a compact world-model pipeline for Gymnasium's
`CarRacing-v3` environment. It separates learning into three concerns:

1. **Vision:** A convolutional variational autoencoder (VAE) converts game
   frames into compact latent states.
2. **Dynamics:** An LSTM predicts the next latent state and reward from latent
   states and actions.
3. **Control:** A Q-network learns which discrete action to select from a latent
   state using transitions imagined by the dynamics model.

Training is staged and artifact-driven. Each command reads the output of the
previous stage and writes data or a checkpoint for the next one.

```mermaid
flowchart LR
    ENV[CarRacing-v3] -->|observations, actions, rewards| FRAMES[Frame episodes]
    FRAMES --> VAE[ConvVAE training]
    VAE --> VAECP[vae.pt]
    FRAMES --> ENCODE[Dataset encoding]
    VAECP --> ENCODE
    ENCODE --> LATENTS[Latent episodes]
    LATENTS --> DYN[LatentDynamics training]
    DYN --> DYNCP[world_model.pt]
    DYNCP --> CTRL[LatentQNetwork training]
    CTRL --> CTRLCP[controller.pt]
    VAECP --> EVAL[Real-environment evaluation]
    CTRLCP --> EVAL
    ENV --> EVAL
```

## Data Collection

`collect-data` runs `CarRacing-v3` with continuous environment actions, sampled
from a fixed set of seven steering, throttle, and brake combinations. Every
observation is resized to `64 x 64`, normalized to `[0, 1]`, and converted from
HWC to CHW layout.

Each episode is stored as a compressed NumPy archive in
`data/frames/episode_*.npz` with:

| Field | Shape | Meaning |
| --- | --- | --- |
| `frames` | `[T, 3, 64, 64]` | Preprocessed observations |
| `actions` | `[T, 3]` | Steering, throttle, and brake values |
| `rewards` | `[T]` | Environment rewards |
| `dones` | `[T]` | Episode termination flags |

The current collector uses uniformly sampled discrete actions. This keeps data
collection simple, but it does not guarantee broad coverage of useful driving
states.

## Vision Model

`ConvVAE` compresses each frame into a latent distribution with a default size
of 32. Four stride-2 convolutions reduce the image to a `256 x 4 x 4` feature
map. Separate linear layers produce the latent mean and log variance. During VAE
training, a sampled latent is decoded by four transposed convolutions back into
an RGB frame.

```text
[B, 3, 64, 64]
    -> convolutional encoder
    -> mu [B, 32] + logvar [B, 32]
    -> sampled z [B, 32]
    -> convolutional decoder
    -> reconstruction [B, 3, 64, 64]
```

The loss combines pixel reconstruction mean squared error with a beta-weighted
KL-divergence term. The trained parameters are written to
`checkpoints/vae.pt`.

`encode-dataset` uses the latent mean rather than a random sample, producing a
stable representation for downstream training. It replaces each episode's
frames with latents and writes `data/latents/episode_*.npz`; actions, rewards,
and termination flags are retained.

## Dynamics Model

`LatentDynamics` models transitions in compressed state space. Its input at
each timestep is the concatenation of a latent state and a continuous
three-value action:

```text
[B, T, 32] latents + [B, T, 3] actions
    -> [B, T, 35]
    -> LSTM with hidden size 128
    -> next-latent predictions [B, T, 32]
    -> reward predictions [B, T]
    -> terminal logits [B, T]
```

`LatentSequenceDataset` constructs overlapping sequences, eight timesteps long
by default. Targets are the same latent sequence shifted forward by one frame.
Terminal-ending windows include the recorded done flag and mask the final
next-latent target because collection does not store a frame after termination.
The training objective combines masked latent mean squared error, reward mean
squared error, and class-balanced terminal binary cross-entropy. Episode files
are deterministically split before sequence construction, with ten percent of
complete episodes held out for validation. At least two latent episodes are
required so both partitions contain an independent episode.

The trained dynamics model is stored in `checkpoints/world_model.pt`. Dynamics
checkpoints created before terminal prediction was added must be retrained.

## Controller

`LatentQNetwork` is a multilayer perceptron that maps a 32-value latent state to
seven Q-values, one for each action in `DISCRETE_ACTIONS`.

Controller training occurs entirely in the learned world model:

1. Sample an encoded observation from the latent episode dataset.
2. Select an action using an epsilon-greedy policy.
3. Ask `LatentDynamics` for the predicted next latent and reward.
4. Store the transition in a bounded replay buffer.
5. Sample replay batches after warmup and build terminal-masked Double DQN targets.
6. Update the online network with Huber loss and clipped gradients.
7. Periodically copy online parameters to a separate target network.
8. End a predicted terminal rollout or continue from the predicted latent.

This stage does not run the real CarRacing environment or load the VAE. Its
output is `checkpoints/controller.pt`, including training diagnostics for the
update count, replay size, mean loss, and mean absolute Q-value.

## Evaluation

Evaluation reconnects the learned controller to the real environment:

```mermaid
flowchart LR
    OBS[Real RGB observation] --> PRE[Resize and normalize]
    PRE --> ENC[VAE encoder mean]
    ENC --> Z[32-value latent]
    Z --> Q[Q-network]
    Q --> IDX[Best of 7 actions]
    IDX --> ACT[Steering, throttle, brake]
    ACT --> ENV[CarRacing-v3]
    ENV --> OBS
```

The dynamics model is not used during evaluation. The VAE encodes each real
frame, the Q-network chooses the highest-valued discrete action, and the action
is executed in `CarRacing-v3`. Episode returns are aggregated into a mean. With
`--video`, rendered frames are written to `runs/eval/episode_*.mp4`.

## Live Demo

The local browser demo uses the same `PolicyInference` path as evaluation, so
checkpoint loading, frame preprocessing, VAE encoding, and action selection are
identical in both modes.

```mermaid
flowchart LR
    UI[Browser dashboard] -->|start, stop, new episode| API[FastAPI controls]
    API --> RUNNER[Background demo runner]
    RUNNER --> ENV[CarRacing-v3]
    ENV --> POLICY[VAE and Q-network inference]
    POLICY --> RUNNER
    RUNNER -->|JPEG frame and status snapshot| API
    API --> UI
```

One background thread owns the environment and model inference. HTTP handlers
only issue commands or read lock-protected snapshots, preventing concurrent
access to Gymnasium and PyTorch state. The dashboard polls `/api/status` and
loads a new JPEG from `/api/frame` when the frame version changes. The server
closes the environment and joins the runner thread during shutdown.

## Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `cli.py` | Defines command-line entry points and maps arguments to configs |
| `train.py` | Orchestrates collection, training, encoding, and evaluation |
| `models.py` | Defines the VAE, LSTM dynamics model, and Q-network |
| `datasets.py` | Persists episodes and exposes frame and latent datasets |
| `preprocess.py` | Converts environment observations to model-ready frames |
| `actions.py` | Defines the seven-action controller vocabulary |
| `device.py` | Selects CUDA, Apple MPS, or CPU at runtime |
| `inference.py` | Loads policy checkpoints and selects actions from observations |
| `demo.py` | Runs the live environment and serves the local browser dashboard |

## Artifact Dependencies

| Command | Reads | Writes |
| --- | --- | --- |
| `collect-data` | CarRacing environment | `data/frames/episode_*.npz` |
| `train-vae` | Frame episodes | `checkpoints/vae.pt` |
| `encode-dataset` | Frame episodes, `vae.pt` | `data/latents/episode_*.npz` |
| `train-world-model` | Latent episodes | `checkpoints/world_model.pt` |
| `train-controller` | Latent episodes, `world_model.pt` | `checkpoints/controller.pt` |
| `evaluate` | `vae.pt`, `controller.pt`, CarRacing environment | Metrics and optional MP4 files |
| `demo` | `vae.pt`, `controller.pt`, CarRacing environment | Live browser frames and telemetry |

All generated data, checkpoints, and run outputs are excluded from Git.

## Current Constraints

- The action space is reduced from continuous control to seven fixed actions.
- The Q-network selects actions from one latent frame and has no recurrence or
  direct motion features.
- Controller learning occurs entirely in predicted rollouts and remains bounded
  by the accuracy of the learned dynamics, rewards, and terminal probabilities.
- Random data collection provides limited examples of coherent driving and
  recovery behavior.
- Evaluation reports mean return but does not yet report variance, reconstruction
  quality, prediction drift, or held-out-track performance.

These constraints keep the implementation approachable, but they are also the
main areas where future work can improve model fidelity and controller quality.
