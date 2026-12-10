
"""Automated tests for the graphical S.O.S. main menu."""

from pathlib import Path
from unittest.mock import Mock

import pygame
import pytest

from config import (
    EXPERIMENT_SEEDS,
    RESULTS_DIR,
    DEFAULT_RENDER_FPS,
)

from game_menu import (
    ALGORITHMS,
    FINAL_EXPERIMENT_IDS,
    GameMenu,
    get_final_model_paths,
    build_demo_arguments,
    launch_menu,
)

from main import (
    build_parser,
    handle_play,
    read_json,
    validate_model_configuration,
)

from training.train import create_agent
from evaluation.evaluate import verify_model_integrity
from environment.gridworld import GridWorldEnv


# ==========================================================
# Fixtures
# ==========================================================


@pytest.fixture
def menu(tmp_path):
    """Create a menu without opening a graphical window."""

    return GameMenu(
        demo_handler=Mock(),
        results_dir=tmp_path,
    )


@pytest.fixture
def available_model(tmp_path):
    """Create temporary model and configuration files."""

    model_path, config_path = get_final_model_paths(
        "policy_iteration",
        42,
        tmp_path,
    )

    model_path.parent.mkdir(parents=True)
    config_path.parent.mkdir(parents=True)

    model_path.write_bytes(b"test-model")
    config_path.write_text("{}", encoding="utf-8")

    return model_path, config_path


# ==========================================================
# Final model path resolution
# ==========================================================


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("seed", EXPERIMENT_SEEDS)
def test_final_model_paths(tmp_path, algorithm, seed):
    model_path, config_path = get_final_model_paths(
        algorithm,
        seed,
        tmp_path,
    )

    experiment_id = FINAL_EXPERIMENT_IDS[algorithm]
    run_id = f"{experiment_id}_{algorithm}_seed{seed}"

    assert model_path == (
        tmp_path
        / "models"
        / "final"
        / run_id
        / f"{algorithm}_seed{seed}.npz"
    )

    assert config_path == (
        tmp_path
        / "metrics"
        / "final"
        / run_id
        / "config.json"
    )


@pytest.mark.parametrize(
    "algorithm",
    ["unknown", "", "random", None],
)
def test_invalid_algorithm(tmp_path, algorithm):
    with pytest.raises(ValueError):
        get_final_model_paths(
            algorithm,
            42,
            tmp_path,
        )


@pytest.mark.parametrize(
    "seed",
    [-1, 0, 41, 47, 100, None],
)
def test_invalid_seed(tmp_path, seed):
    with pytest.raises(ValueError):
        get_final_model_paths(
            "policy_iteration",
            seed,
            tmp_path,
        )


# ==========================================================
# Demo argument construction
# ==========================================================


def test_build_demo_arguments(tmp_path, available_model):
    model_path, config_path = available_model

    args = build_demo_arguments(
        "policy_iteration",
        42,
        tmp_path,
    )

    assert args.algorithm == "policy_iteration"
    assert args.seed == 42
    assert args.model == model_path
    assert args.config == config_path
    assert args.episodes == 1
    assert args.fps == DEFAULT_RENDER_FPS


def test_custom_fps(tmp_path, available_model):
    args = build_demo_arguments(
        "policy_iteration",
        42,
        tmp_path,
        fps=30,
    )

    assert args.fps == 30


@pytest.mark.parametrize("fps", [0, -1, -10])
def test_invalid_fps(tmp_path, fps):
    with pytest.raises(ValueError):
        build_demo_arguments(
            "policy_iteration",
            42,
            tmp_path,
            fps=fps,
        )


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_demo_arguments(
            "policy_iteration",
            42,
            tmp_path,
        )


def test_missing_configuration(tmp_path, available_model):
    _, config_path = available_model
    config_path.unlink()

    with pytest.raises(FileNotFoundError):
        build_demo_arguments(
            "policy_iteration",
            42,
            tmp_path,
        )


# ==========================================================
# Menu initialization
# ==========================================================


def test_default_menu_selection(menu):
    assert menu.selected_algorithm == "policy_iteration"
    assert menu.selected_seed == 42
    assert menu.running is False


def test_menu_initialization_is_lazy(menu):
    assert menu.screen is None
    assert menu.clock is None
    assert menu.fonts == {}


def test_menu_contains_all_algorithms(menu):
    assert set(menu.algorithm_rects) == set(ALGORITHMS)


def test_menu_contains_all_seeds(menu):
    assert set(menu.seed_rects) == set(EXPERIMENT_SEEDS)


def test_invalid_demo_handler():
    with pytest.raises(TypeError):
        GameMenu(demo_handler=None)


@pytest.mark.parametrize("fps", [0, -1])
def test_invalid_menu_fps(fps):
    with pytest.raises(ValueError):
        GameMenu(
            demo_handler=Mock(),
            fps=fps,
        )


# ==========================================================
# Mouse interaction
# ==========================================================


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_algorithm_mouse_selection(menu, algorithm):
    position = menu.algorithm_rects[algorithm].center

    menu._handle_click(position)

    assert menu.selected_algorithm == algorithm


@pytest.mark.parametrize("seed", EXPERIMENT_SEEDS)
def test_seed_mouse_selection(menu, seed):
    position = menu.seed_rects[seed].center

    menu._handle_click(position)

    assert menu.selected_seed == seed


def test_start_button(menu, monkeypatch):
    start_mission = Mock()

    monkeypatch.setattr(
        menu,
        "_start_mission",
        start_mission,
    )

    result = menu._handle_click(
        menu.start_rect.center
    )

    start_mission.assert_called_once_with()
    assert result is True


def test_exit_button(menu):
    menu.running = True

    menu._handle_click(
        menu.exit_rect.center
    )

    assert menu.running is False


def test_click_outside_controls(menu):
    menu._handle_click((0, 0))

    assert menu.selected_algorithm == "policy_iteration"
    assert menu.selected_seed == 42


# ==========================================================
# Keyboard interaction
# ==========================================================


def test_down_key_selects_next_algorithm(menu):
    menu._handle_key(pygame.K_DOWN)

    assert menu.selected_algorithm == "q_learning"


def test_up_key_wraps_algorithm_selection(menu):
    menu._handle_key(pygame.K_UP)

    assert menu.selected_algorithm == "reinforce"


def test_right_key_selects_next_seed(menu):
    menu._handle_key(pygame.K_RIGHT)

    assert menu.selected_seed == 43


def test_left_key_wraps_seed_selection(menu):
    menu._handle_key(pygame.K_LEFT)

    assert menu.selected_seed == 46


def test_escape_key_exits_menu(menu):
    menu.running = True

    menu._handle_key(pygame.K_ESCAPE)

    assert menu.running is False


@pytest.mark.parametrize(
    "key",
    [pygame.K_RETURN, pygame.K_KP_ENTER],
)
def test_enter_starts_mission(menu, monkeypatch, key):
    start_mission = Mock()

    monkeypatch.setattr(
        menu,
        "_start_mission",
        start_mission,
    )

    result = menu._handle_key(key)

    start_mission.assert_called_once_with()
    assert result is True


def test_unknown_key_does_not_change_selection(menu):
    menu._handle_key(pygame.K_SPACE)

    assert menu.selected_algorithm == "policy_iteration"
    assert menu.selected_seed == 42


# ==========================================================
# Event handling
# ==========================================================


def test_window_close_event(menu, monkeypatch):
    menu.running = True

    monkeypatch.setattr(
        pygame.event,
        "get",
        lambda: [pygame.event.Event(pygame.QUIT)],
    )

    menu._handle_events()

    assert menu.running is False


def test_mouse_selection_event(menu, monkeypatch):
    menu.running = True

    event = pygame.event.Event(
        pygame.MOUSEBUTTONDOWN,
        {
            "button": 1,
            "pos": menu.algorithm_rects["reinforce"].center,
        },
    )

    monkeypatch.setattr(
        pygame.event,
        "get",
        lambda: [event],
    )

    menu._handle_events()

    assert menu.selected_algorithm == "reinforce"


def test_right_click_is_ignored(menu, monkeypatch):
    menu.running = True

    event = pygame.event.Event(
        pygame.MOUSEBUTTONDOWN,
        {
            "button": 3,
            "pos": menu.algorithm_rects["reinforce"].center,
        },
    )

    monkeypatch.setattr(
        pygame.event,
        "get",
        lambda: [event],
    )

    menu._handle_events()

    assert menu.selected_algorithm == "policy_iteration"


# ==========================================================
# Mission execution and resource lifecycle
# ==========================================================


def test_start_mission_calls_demo_handler(
    menu,
    available_model,
    monkeypatch,
):
    menu.running = True

    monkeypatch.setattr(menu, "_draw", Mock())
    monkeypatch.setattr(
        menu,
        "_initialize_display",
        Mock(),
    )

    quit_mock = Mock()
    monkeypatch.setattr(pygame, "quit", quit_mock)

    menu._start_mission()

    menu.demo_handler.assert_called_once()

    args = menu.demo_handler.call_args.args[0]

    assert args.algorithm == "policy_iteration"
    assert args.seed == 42
    assert args.episodes == 1

    assert quit_mock.call_count == 2

    menu._initialize_display.assert_called_once()


def test_missing_model_does_not_launch_demo(menu):
    menu._start_mission()

    menu.demo_handler.assert_not_called()

    assert "Unable to locate" in menu.status_message


def test_demo_failure_reopens_menu(
    menu,
    available_model,
    monkeypatch,
):
    menu.running = True

    menu.demo_handler.side_effect = RuntimeError(
        "Simulated mission failure"
    )

    monkeypatch.setattr(menu, "_draw", Mock())
    monkeypatch.setattr(
        menu,
        "_initialize_display",
        Mock(),
    )
    monkeypatch.setattr(pygame, "quit", Mock())

    menu._start_mission()

    assert "Mission could not start" in menu.status_message

    menu._initialize_display.assert_called_once()


def test_menu_preserves_selection_after_mission(
    menu,
    monkeypatch,
):
    menu.selected_algorithm = "q_learning"
    menu.selected_seed = 46
    menu.running = True

    model_path, config_path = get_final_model_paths(
        "q_learning",
        46,
        menu.results_dir,
    )

    model_path.parent.mkdir(parents=True)
    config_path.parent.mkdir(parents=True)

    model_path.write_bytes(b"test-model")
    config_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(menu, "_draw", Mock())
    monkeypatch.setattr(
        menu,
        "_initialize_display",
        Mock(),
    )
    monkeypatch.setattr(pygame, "quit", Mock())

    menu._start_mission()

    assert menu.selected_algorithm == "q_learning"
    assert menu.selected_seed == 46


def test_run_releases_resources_on_exit(menu, monkeypatch):
    monkeypatch.setattr(
        menu,
        "_initialize_display",
        Mock(),
    )

    def stop_menu():
        menu.running = False

    monkeypatch.setattr(
        menu,
        "_handle_events",
        stop_menu,
    )

    quit_mock = Mock()
    monkeypatch.setattr(pygame, "quit", quit_mock)

    menu.run()

    assert menu.running is False
    assert menu.screen is None
    assert menu.clock is None
    assert menu.fonts == {}

    quit_mock.assert_called_once()


def test_run_releases_resources_on_error(
    menu,
    monkeypatch,
):
    monkeypatch.setattr(
        menu,
        "_initialize_display",
        Mock(side_effect=RuntimeError("Display failure")),
    )

    quit_mock = Mock()
    monkeypatch.setattr(pygame, "quit", quit_mock)

    with pytest.raises(RuntimeError):
        menu.run()

    assert menu.running is False
    assert menu.screen is None
    assert menu.clock is None

    quit_mock.assert_called_once()


def test_launch_menu(monkeypatch, tmp_path):
    menu_class = Mock()

    monkeypatch.setattr(
        "game_menu.GameMenu",
        menu_class,
    )

    handler = Mock()

    launch_menu(
        demo_handler=handler,
        results_dir=tmp_path,
        fps=20,
    )

    menu_class.assert_called_once_with(
        demo_handler=handler,
        results_dir=tmp_path,
        fps=20,
    )

    menu_class.return_value.run.assert_called_once()


# ==========================================================
# CLI integration
# ==========================================================


def test_play_command_defaults():
    args = build_parser().parse_args(["play"])

    assert args.command == "play"
    assert args.handler is handle_play
    assert args.results_dir == RESULTS_DIR
    assert args.fps == DEFAULT_RENDER_FPS


def test_play_command_custom_fps():
    args = build_parser().parse_args(
        ["play", "--fps", "30"]
    )

    assert args.fps == 30


def test_play_command_custom_results_directory(tmp_path):
    args = build_parser().parse_args(
        [
            "play",
            "--results-dir",
            str(tmp_path),
        ]
    )

    assert args.results_dir == Path(tmp_path)


@pytest.mark.parametrize("fps", ["0", "-1", "invalid"])
def test_play_command_rejects_invalid_fps(fps):
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["play", "--fps", fps]
        )


def test_play_handler_launches_menu(monkeypatch):
    launch_mock = Mock()

    monkeypatch.setattr(
        "game_menu.launch_menu",
        launch_mock,
    )

    args = build_parser().parse_args(
        ["play", "--fps", "20"]
    )

    handle_play(args)

    launch_mock.assert_called_once()

    kwargs = launch_mock.call_args.kwargs

    assert callable(kwargs["demo_handler"])
    assert kwargs["results_dir"] == RESULTS_DIR
    assert kwargs["fps"] == 20


# ==========================================================
# Official final model integration
# ==========================================================


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("seed", EXPERIMENT_SEEDS)
def test_official_final_model_integrity(algorithm, seed):
    """Verify all 15 official final model files."""

    args = build_demo_arguments(algorithm, seed)

    configuration = read_json(args.config)

    validate_model_configuration(
        configuration,
        algorithm,
        seed,
    )

    assert configuration["mode"] == "final"

    assert verify_model_integrity(
        args.model,
        configuration.get("model_sha256"),
        required=True,
    )


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("seed", EXPERIMENT_SEEDS)
def test_official_final_model_execution(algorithm, seed):
    """Load and execute each final model without rendering."""

    args = build_demo_arguments(algorithm, seed)

    configuration = read_json(args.config)

    validate_model_configuration(
        configuration,
        algorithm,
        seed,
    )

    verify_model_integrity(
        args.model,
        configuration.get("model_sha256"),
        required=True,
    )

    agent = create_agent(
        algorithm=algorithm,
        seed=seed,
        hyperparameters=configuration["hyperparameters"],
    )

    agent.load(args.model)

    env = GridWorldEnv(render_mode=None)

    total_reward = 0.0
    steps = 0

    try:
        state, _ = env.reset(seed=seed)

        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = agent.select_action(
                state,
                deterministic=True,
            )

            (
                state,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)

            total_reward += float(reward)
            steps += 1

            assert steps <= 100

        expected_success = (
            algorithm != "reinforce"
            or seed == 42
        )

        if expected_success:
            assert total_reward == pytest.approx(121.0)
            assert steps == 12
            assert info["success"] is True
            assert info["batteries_collected"] == 2
            assert terminated is True
            assert truncated is False

        else:
            assert total_reward == pytest.approx(-84.0)
            assert steps == 100
            assert info["success"] is False
            assert info["batteries_collected"] == 1
            assert terminated is False
            assert truncated is True

        assert info["hazard_encounters"] == 0

    finally:
        env.close()
