"""Unit and integration tests for the shared Pygame GridWorld visualization."""

import pygame
import pytest

from config import DOWN, GOAL_POSITION, MAX_STEPS, RIGHT, SEED, UP
from environment.gridworld import GridWorldEnv
from environment.state_encoder import encode_state
from environment.visualization import DEFAULT_ASSETS_DIR, GridWorldRenderer


@pytest.fixture(autouse=True)
def headless_pygame(monkeypatch):
    """Ensure Pygame runs safely with dummy video/audio drivers in tests."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    yield
    if pygame.get_init():
        pygame.quit()


def test_renderer_instantiation_does_not_initialize_pygame():
    if pygame.get_init():
        pygame.quit()

    renderer = GridWorldRenderer()

    assert not pygame.get_init()
    renderer.close()


def test_invalid_cell_size_raises():
    with pytest.raises(ValueError):
        GridWorldRenderer(cell_size=16)


def test_expected_sprite_assets_exist():
    for filename in GridWorldRenderer.SPRITE_FILES.values():
        asset_path = DEFAULT_ASSETS_DIR / filename
        assert asset_path.is_file(), f"Missing sprite asset: {asset_path}"


def test_render_active_environment_via_gridworld_env():
    env = GridWorldEnv(
        render_mode="human",
        algorithm_name="Q-Learning",
        render_fps=60,
    )
    env.reset(seed=SEED)

    keep_running = env.render()

    assert keep_running is True
    assert isinstance(env._renderer, GridWorldRenderer)
    assert len(env._renderer._sprites) == len(GridWorldRenderer.SPRITE_FILES)

    env.close()
    assert env._renderer is None


def test_render_does_not_modify_environment_state():
    env = GridWorldEnv(
        render_mode="human",
        algorithm_name="Q-Learning",
        render_fps=60,
    )
    env.reset(seed=SEED)
    env.step(DOWN)
    env.step(DOWN)  # Collects battery at (2, 0)

    snapshot = (
        env.state,
        env.step_count,
        env.cumulative_reward,
        env.hazard_encounters,
        env.terminated,
        env.truncated,
    )

    assert env.render() is True

    after = (
        env.state,
        env.step_count,
        env.cumulative_reward,
        env.hazard_encounters,
        env.terminated,
        env.truncated,
    )

    assert after == snapshot
    env.close()


def test_render_across_battery_hazard_goal_and_truncation():
    # Goal episode
    env = GridWorldEnv(
        render_mode="human",
        algorithm_name="Q-Learning",
        render_fps=120,
    )
    env.reset(seed=SEED)
    assert env.render() is True

    # Collect battery at (2, 0)
    env.step(DOWN)
    assert env.render() is True
    env.step(DOWN)
    assert env.render() is True

    # Visit hazard at (1, 3)
    env.state = encode_state(1, 2, 2)
    env.step(RIGHT)
    assert env.hazard_encounters == 1
    assert env.render() is True

    # Reach goal at (6, 6)
    env.state = encode_state(5, 6, 2)
    env.step(DOWN)
    assert env.terminated is True
    assert env.render() is True

    # Truncated episode
    env.reset(seed=SEED)
    for _ in range(MAX_STEPS):
        env.step(UP)
    assert env.truncated is True
    assert env.render() is True

    env.close()


def test_quit_event_stops_rendering_without_mutating_env():
    env = GridWorldEnv(
        render_mode="human",
        algorithm_name="Q-Learning",
        render_fps=60,
    )
    env.reset(seed=SEED)

    assert env.render() is True

    # Simulate user closing the window
    pygame.event.post(pygame.event.Event(pygame.QUIT))

    keep_running = env.render()

    assert keep_running is False
    # Window closure must NOT change environment termination/truncation flags
    assert env.terminated is False
    assert env.truncated is False
    assert env.step_count == 0
    assert env.state == encode_state(0, 0, 0)

    # Subsequent render calls continue returning False cleanly
    assert env.render() is False
    env.close()


def test_close_is_safe_and_idempotent():
    renderer = GridWorldRenderer()
    # Close before ever rendering
    renderer.close()
    renderer.close()

    # Close after rendering
    env = GridWorldEnv(render_mode="human", render_fps=60)
    env.reset(seed=SEED)
    assert env.render() is True
    env.close()
    env.close()


def test_fallback_rendering_without_sprite_files(tmp_path):
    """Renderer must work cleanly using vector fallbacks if sprites are absent."""
    env = GridWorldEnv(render_mode=None, algorithm_name="FallbackTest", render_fps=60)
    env.reset(seed=SEED)

    renderer = GridWorldRenderer(assets_dir=tmp_path)
    assert renderer.render(env) is True
    assert renderer._sprites == {}

    env.state = encode_state(*GOAL_POSITION, 7)
    env.terminated = True
    assert renderer.render(env) is True

    renderer.close()
    env.close()
