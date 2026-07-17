from __future__ import annotations

import io
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from PIL import Image

from car_racing_world_model.actions import action_from_index, action_label
from car_racing_world_model.inference import PolicyInference
from car_racing_world_model.train import make_env


class Policy(Protocol):
    def select_action(self, observation: np.ndarray) -> int: ...


@dataclass(frozen=True)
class DemoConfig:
    vae_checkpoint: Path = Path("checkpoints/vae.pt")
    controller_checkpoint: Path = Path("checkpoints/controller.pt")
    latent_dim: int = 32
    seed: int = 0
    max_steps: int = 1000
    host: str = "127.0.0.1"
    port: int = 8000
    fps: float = 30.0


class InvalidTransition(RuntimeError):
    pass


class DemoRunner:
    def __init__(
        self,
        policy_loader: Callable[[], Policy],
        env_factory: Callable[[], Any],
        *,
        seed: int = 0,
        max_steps: int = 1000,
        fps: float = 30.0,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if fps <= 0:
            raise ValueError("fps must be positive")
        self._policy_loader = policy_loader
        self._env_factory = env_factory
        self._base_seed = seed
        self._max_steps = max_steps
        self._frame_interval = 1.0 / fps
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self._close_requested = False
        self._reset_requested = False
        self._status = "loading"
        self._episode_index = 0
        self._step = 0
        self._total_reward = 0.0
        self._last_reward = 0.0
        self._action_index: int | None = None
        self._frame: bytes | None = None
        self._frame_version = 0
        self._error: str | None = None
        self._completion_reason: str | None = None

    def start_worker(self) -> None:
        with self._condition:
            if self._thread is not None:
                return
            self._thread = threading.Thread(target=self._run, name="car-racing-demo", daemon=True)
            self._thread.start()

    def close(self) -> None:
        with self._condition:
            self._close_requested = True
            self._condition.notify_all()
            thread = self._thread
        if thread is not None:
            thread.join(timeout=5.0)
        with self._condition:
            self._status = "closed"

    def start(self) -> dict[str, object]:
        with self._condition:
            if self._status != "paused":
                raise InvalidTransition(f"cannot start while demo is {self._status}")
            self._status = "running"
            self._condition.notify_all()
            return self._snapshot_unlocked()

    def stop(self) -> dict[str, object]:
        with self._condition:
            if self._status != "running":
                raise InvalidTransition(f"cannot stop while demo is {self._status}")
            self._status = "paused"
            return self._snapshot_unlocked()

    def new_episode(self) -> dict[str, object]:
        with self._condition:
            if self._status in {"loading", "resetting", "error", "closed"}:
                raise InvalidTransition(f"cannot reset while demo is {self._status}")
            self._episode_index += 1
            self._status = "resetting"
            self._reset_requested = True
            self._condition.notify_all()
            return self._snapshot_unlocked()

    def snapshot(self) -> dict[str, object]:
        with self._condition:
            return self._snapshot_unlocked()

    def frame(self) -> bytes | None:
        with self._condition:
            return self._frame

    def _snapshot_unlocked(self) -> dict[str, object]:
        return {
            "status": self._status,
            "episode": self._episode_index + 1,
            "seed": self._base_seed + self._episode_index,
            "step": self._step,
            "max_steps": self._max_steps,
            "total_reward": self._total_reward,
            "last_reward": self._last_reward,
            "action_index": self._action_index,
            "action_label": action_label(self._action_index) if self._action_index is not None else None,
            "frame_version": self._frame_version,
            "error": self._error,
            "completion_reason": self._completion_reason,
        }

    def _run(self) -> None:
        env: Any | None = None
        try:
            policy = self._policy_loader()
            env = self._env_factory()
            observation = self._reset_environment(env)
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._close_requested
                        or self._reset_requested
                        or self._status == "running"
                    )
                    if self._close_requested:
                        break
                    reset_requested = self._reset_requested
                    self._reset_requested = False

                if reset_requested:
                    observation = self._reset_environment(env)
                    continue

                started_at = time.monotonic()
                action_index = policy.select_action(observation)
                next_observation, reward, terminated, truncated, _ = env.step(
                    action_from_index(action_index)
                )
                rendered = env.render()

                with self._condition:
                    observation = next_observation
                    self._step += 1
                    self._last_reward = float(reward)
                    self._total_reward += float(reward)
                    self._action_index = action_index
                    self._set_frame_unlocked(rendered if rendered is not None else observation)
                    if terminated or truncated:
                        self._status = "completed"
                        self._completion_reason = "environment"
                    elif self._step >= self._max_steps:
                        self._status = "completed"
                        self._completion_reason = "max_steps"

                remaining = self._frame_interval - (time.monotonic() - started_at)
                if remaining > 0:
                    with self._condition:
                        self._condition.wait(timeout=remaining)
        except Exception as exc:
            with self._condition:
                self._status = "error"
                self._error = f"{type(exc).__name__}: {exc}"
                self._condition.notify_all()
        finally:
            if env is not None:
                env.close()

    def _reset_environment(self, env: Any) -> np.ndarray:
        seed = self._base_seed + self._episode_index
        observation, _ = env.reset(seed=seed)
        rendered = env.render()
        with self._condition:
            self._step = 0
            self._total_reward = 0.0
            self._last_reward = 0.0
            self._action_index = None
            self._error = None
            self._completion_reason = None
            self._set_frame_unlocked(rendered if rendered is not None else observation)
            self._status = "paused"
            self._condition.notify_all()
        return observation

    def _set_frame_unlocked(self, frame: np.ndarray) -> None:
        image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=88)
        self._frame = buffer.getvalue()
        self._frame_version += 1


def build_runner(config: DemoConfig) -> DemoRunner:
    return DemoRunner(
        lambda: PolicyInference.load(
            config.vae_checkpoint,
            config.controller_checkpoint,
            config.latent_dim,
        ),
        lambda: make_env(render_mode="rgb_array"),
        seed=config.seed,
        max_steps=config.max_steps,
        fps=config.fps,
    )


def create_app(config: DemoConfig | None = None, runner: DemoRunner | None = None) -> FastAPI:
    active_runner = runner if runner is not None else build_runner(config or DemoConfig())

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        active_runner.start_worker()
        try:
            yield
        finally:
            active_runner.close()

    app = FastAPI(title="CarRacing World Model Demo", lifespan=lifespan)
    app.state.runner = active_runner

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return DASHBOARD_HTML

    @app.get("/api/status")
    def get_status() -> dict[str, object]:
        return active_runner.snapshot()

    @app.get("/api/frame")
    def get_frame() -> Response:
        frame = active_runner.frame()
        if frame is None:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        return Response(frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    def control(operation: Callable[[], dict[str, object]]) -> dict[str, object]:
        try:
            return operation()
        except InvalidTransition as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/start")
    def start() -> dict[str, object]:
        return control(active_runner.start)

    @app.post("/api/stop")
    def stop() -> dict[str, object]:
        return control(active_runner.stop)

    @app.post("/api/new-episode")
    def new_episode() -> dict[str, object]:
        return control(active_runner.new_episode)

    return app


def run_demo(config: DemoConfig) -> None:
    uvicorn.run(create_app(config), host=config.host, port=config.port, log_level="info")


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CarRacing World Model</title>
  <style>
    :root {
      color-scheme: dark;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #101210;
      color: #f4f6f1;
    }
    * { box-sizing: border-box; }
    body { margin: 0; min-width: 320px; background: #101210; }
    header {
      min-height: 76px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 24px;
      padding: 18px clamp(18px, 4vw, 56px);
      border-bottom: 1px solid #313631;
      background: #171a17;
    }
    h1 { margin: 0; font-size: clamp(20px, 3vw, 30px); font-weight: 720; letter-spacing: 0; }
    .subtitle { margin: 4px 0 0; color: #aab1a8; font-size: 13px; }
    .status {
      display: inline-flex;
      align-items: center;
      gap: 9px;
      min-width: 112px;
      justify-content: center;
      padding: 8px 12px;
      border: 1px solid #414741;
      border-radius: 6px;
      background: #202420;
      font-size: 13px;
      text-transform: capitalize;
    }
    .status-dot { width: 9px; height: 9px; border-radius: 50%; background: #d3a72f; }
    .status[data-state="running"] .status-dot { background: #55c979; }
    .status[data-state="completed"] .status-dot { background: #5da9e9; }
    .status[data-state="error"] .status-dot { background: #ef6a61; }
    main { width: min(1180px, 100%); margin: 0 auto; padding: clamp(18px, 3vw, 38px); }
    .stage {
      position: relative;
      width: 100%;
      aspect-ratio: 16 / 9;
      max-height: 68vh;
      overflow: hidden;
      border: 1px solid #3a403a;
      border-radius: 6px;
      background: #080908;
    }
    .stage img { width: 100%; height: 100%; object-fit: contain; display: block; }
    .stage-message {
      position: absolute;
      inset: 0;
      display: grid;
      place-items: center;
      padding: 24px;
      color: #b9c0b7;
      text-align: center;
      background: rgba(8, 9, 8, 0.84);
    }
    .stage-message[hidden] { display: none; }
    .telemetry {
      display: grid;
      grid-template-columns: repeat(5, minmax(0, 1fr));
      border: 1px solid #353a35;
      border-top: 0;
      background: #171a17;
    }
    .metric { min-width: 0; padding: 15px 18px; border-right: 1px solid #353a35; }
    .metric:last-child { border-right: 0; }
    .metric-label { display: block; color: #929a90; font-size: 11px; text-transform: uppercase; }
    .metric-value { display: block; margin-top: 5px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-variant-numeric: tabular-nums; }
    .controls { display: flex; flex-wrap: wrap; gap: 10px; padding-top: 20px; }
    button {
      min-width: 112px;
      min-height: 42px;
      border: 1px solid #515851;
      border-radius: 6px;
      background: #252a25;
      color: #f4f6f1;
      font: inherit;
      font-weight: 650;
      cursor: pointer;
    }
    button.primary { border-color: #4d9d68; background: #34784b; }
    button.danger { border-color: #9b514c; background: #6f3632; }
    button:hover:not(:disabled) { filter: brightness(1.12); }
    button:focus-visible { outline: 3px solid #d3a72f; outline-offset: 2px; }
    button:disabled { cursor: not-allowed; opacity: 0.4; }
    .error { margin: 16px 0 0; color: #ff938b; overflow-wrap: anywhere; }
    .error[hidden] { display: none; }
    @media (max-width: 720px) {
      header { align-items: flex-start; }
      .status { min-width: 100px; }
      main { padding: 16px; }
      .stage { aspect-ratio: 4 / 3; }
      .telemetry { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .metric { border-bottom: 1px solid #353a35; }
      .metric:nth-child(2n) { border-right: 0; }
      .metric:last-child { grid-column: 1 / -1; border-bottom: 0; }
      .controls { display: grid; grid-template-columns: 1fr 1fr; }
      button { width: 100%; }
      button:last-child { grid-column: 1 / -1; }
    }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>CarRacing World Model</h1>
      <p class="subtitle">AI controller live run</p>
    </div>
    <div id="status" class="status" data-state="loading" aria-live="polite">
      <span class="status-dot"></span><span id="status-text">Loading</span>
    </div>
  </header>
  <main>
    <section class="stage" aria-label="Live CarRacing game">
      <img id="game-frame" alt="Live CarRacing environment frame">
      <div id="stage-message" class="stage-message">Loading checkpoints and environment...</div>
    </section>
    <section class="telemetry" aria-label="Episode telemetry">
      <div class="metric"><span class="metric-label">Episode</span><span id="episode" class="metric-value">1</span></div>
      <div class="metric"><span class="metric-label">Score</span><span id="score" class="metric-value">0.00</span></div>
      <div class="metric"><span class="metric-label">Step</span><span id="step" class="metric-value">0 / 1000</span></div>
      <div class="metric"><span class="metric-label">Reward</span><span id="reward" class="metric-value">0.00</span></div>
      <div class="metric"><span class="metric-label">Action</span><span id="action" class="metric-value">None</span></div>
    </section>
    <div class="controls">
      <button id="start" class="primary" type="button">Start</button>
      <button id="stop" class="danger" type="button">Stop</button>
      <button id="new-episode" type="button">New Episode</button>
    </div>
    <p id="error" class="error" role="alert" hidden></p>
  </main>
  <script>
    const elements = {
      status: document.querySelector('#status'),
      statusText: document.querySelector('#status-text'),
      frame: document.querySelector('#game-frame'),
      message: document.querySelector('#stage-message'),
      episode: document.querySelector('#episode'),
      score: document.querySelector('#score'),
      step: document.querySelector('#step'),
      reward: document.querySelector('#reward'),
      action: document.querySelector('#action'),
      start: document.querySelector('#start'),
      stop: document.querySelector('#stop'),
      next: document.querySelector('#new-episode'),
      error: document.querySelector('#error'),
    };
    let frameVersion = -1;

    function render(state) {
      elements.status.dataset.state = state.status;
      elements.statusText.textContent = state.status;
      elements.episode.textContent = `${state.episode} (seed ${state.seed})`;
      elements.score.textContent = state.total_reward.toFixed(2);
      elements.step.textContent = `${state.step} / ${state.max_steps}`;
      elements.reward.textContent = state.last_reward.toFixed(2);
      elements.action.textContent = state.action_label ?? 'None';
      elements.start.disabled = state.status !== 'paused';
      elements.stop.disabled = state.status !== 'running';
      elements.next.disabled = !['paused', 'running', 'completed'].includes(state.status);
      elements.error.hidden = !state.error;
      elements.error.textContent = state.error ?? '';

      if (state.frame_version !== frameVersion && state.frame_version > 0) {
        frameVersion = state.frame_version;
        elements.frame.src = `/api/frame?v=${frameVersion}`;
      }
      const messages = {
        loading: 'Loading checkpoints and environment...',
        resetting: 'Preparing the next episode...',
        paused: 'Paused',
        completed: state.completion_reason === 'max_steps' ? 'Maximum steps reached' : 'Episode complete',
        error: 'The demo could not continue',
      };
      elements.message.hidden = state.status === 'running';
      elements.message.textContent = messages[state.status] ?? '';
    }

    async function refresh() {
      try {
        const response = await fetch('/api/status', { cache: 'no-store' });
        render(await response.json());
      } catch (error) {
        elements.error.hidden = false;
        elements.error.textContent = `Connection error: ${error.message}`;
      }
    }

    async function command(path) {
      const response = await fetch(path, { method: 'POST' });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail ?? 'Command failed');
      render(body);
    }

    elements.start.addEventListener('click', () => command('/api/start').catch(showError));
    elements.stop.addEventListener('click', () => command('/api/stop').catch(showError));
    elements.next.addEventListener('click', () => command('/api/new-episode').catch(showError));
    function showError(error) {
      elements.error.hidden = false;
      elements.error.textContent = error.message;
    }

    refresh();
    setInterval(refresh, 100);
  </script>
</body>
</html>
"""
