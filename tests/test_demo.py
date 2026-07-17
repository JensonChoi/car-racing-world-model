from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
from fastapi.testclient import TestClient

from car_racing_world_model.demo import DemoRunner, create_app


class FakePolicy:
    def select_action(self, observation: np.ndarray) -> int:
        return 3


class FakeEnv:
    def __init__(self, terminate_after: int | None = None) -> None:
        self.terminate_after = terminate_after
        self.steps = 0
        self.closed = False
        self.seed: int | None = None
        self.observation = np.zeros((96, 96, 3), dtype=np.uint8)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, object]]:
        self.seed = seed
        self.steps = 0
        self.observation.fill(20)
        return self.observation.copy(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        self.steps += 1
        self.observation.fill(20 + self.steps)
        terminated = self.terminate_after is not None and self.steps >= self.terminate_after
        return self.observation.copy(), 1.5, terminated, False, {}

    def render(self) -> np.ndarray:
        return self.observation.copy()

    def close(self) -> None:
        self.closed = True


def wait_for(predicate: Callable[[], bool], timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition was not reached before timeout")


def test_runner_completes_and_resets_episode() -> None:
    env = FakeEnv()
    runner = DemoRunner(lambda: FakePolicy(), lambda: env, seed=10, max_steps=3, fps=1000)
    runner.start_worker()
    wait_for(lambda: runner.snapshot()["status"] == "paused")

    initial = runner.snapshot()
    assert initial["episode"] == 1
    assert initial["seed"] == 10
    assert runner.frame() is not None

    runner.start()
    wait_for(lambda: runner.snapshot()["status"] == "completed")
    completed = runner.snapshot()
    assert completed["step"] == 3
    assert completed["total_reward"] == 4.5
    assert completed["action_label"] == "Accelerate"
    assert completed["completion_reason"] == "max_steps"

    runner.new_episode()
    wait_for(lambda: runner.snapshot()["status"] == "paused")
    reset = runner.snapshot()
    assert reset["episode"] == 2
    assert reset["seed"] == 11
    assert reset["step"] == 0
    assert reset["total_reward"] == 0.0

    runner.start()
    runner.stop()
    assert runner.snapshot()["status"] == "paused"
    runner.close()
    assert env.closed
    assert runner.snapshot()["status"] == "closed"


def test_runner_reports_environment_termination() -> None:
    runner = DemoRunner(
        lambda: FakePolicy(),
        lambda: FakeEnv(terminate_after=1),
        max_steps=10,
        fps=1000,
    )
    runner.start_worker()
    wait_for(lambda: runner.snapshot()["status"] == "paused")
    runner.start()
    wait_for(lambda: runner.snapshot()["status"] == "completed")

    assert runner.snapshot()["completion_reason"] == "environment"
    runner.close()


def test_runner_exposes_startup_error() -> None:
    def fail_to_load() -> FakePolicy:
        raise FileNotFoundError("missing checkpoint")

    runner = DemoRunner(fail_to_load, lambda: FakeEnv())
    runner.start_worker()
    wait_for(lambda: runner.snapshot()["status"] == "error")

    assert runner.snapshot()["error"] == "FileNotFoundError: missing checkpoint"
    runner.close()


def test_demo_api_serves_dashboard_frame_and_controls() -> None:
    runner = DemoRunner(lambda: FakePolicy(), lambda: FakeEnv(), max_steps=100, fps=10)
    app = create_app(runner=runner)

    with TestClient(app) as client:
        wait_for(lambda: client.get("/api/status").json()["status"] == "paused")

        page = client.get("/")
        assert page.status_code == 200
        assert "CarRacing World Model" in page.text

        frame = client.get("/api/frame")
        assert frame.status_code == 200
        assert frame.headers["content-type"] == "image/jpeg"
        assert frame.content.startswith(b"\xff\xd8")

        started = client.post("/api/start")
        assert started.status_code == 200
        assert started.json()["status"] == "running"
        assert client.post("/api/start").status_code == 409

        stopped = client.post("/api/stop")
        assert stopped.status_code == 200
        assert stopped.json()["status"] == "paused"

        next_episode = client.post("/api/new-episode")
        assert next_episode.status_code == 200
        assert next_episode.json()["episode"] == 2
