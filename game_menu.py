
"""Graphical main menu for the S.O.S. survival game."""

import argparse
from pathlib import Path

import pygame

from config import (
    ALGORITHM_NAMES,
    DEFAULT_RENDER_FPS,
    EXPERIMENT_SEEDS,
    RESULTS_DIR,
    SEED,
)

from environment.visualization import (
    COLOR_BG,
    COLOR_PANEL_BG,
    COLOR_PANEL_BORDER,
    COLOR_CARD_BG,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_MUTED,
    COLOR_ACCENT_CYAN,
    COLOR_ACCENT_GREEN,
    COLOR_ACCENT_RED,
    COLOR_ACCENT_YELLOW,
)


# Official final experiment identifiers
FINAL_EXPERIMENT_IDS = {
    "policy_iteration": "pi_final_v1",
    "q_learning": "q_learning_unified_final_v1",
    "reinforce": "reinforce_final_v1",
}

ALGORITHM_DESCRIPTIONS = {
    "policy_iteration": "Model-based | Dynamic Programming",
    "q_learning": "Model-free | Temporal Difference",
    "reinforce": "Model-free | Policy Gradient",
}

ALGORITHM_COLORS = {
    "policy_iteration": COLOR_ACCENT_CYAN,
    "q_learning": COLOR_ACCENT_GREEN,
    "reinforce": COLOR_ACCENT_YELLOW,
}

ALGORITHMS = tuple(FINAL_EXPERIMENT_IDS)

ENVIRONMENT_VARIANTS = (
    "original",
    "starting_states",
    "stochastic_dynamics",
    "modified_rewards",
)

VARIANT_LABELS = {
    "original": "Original",
    "starting_states": "Starting States",
    "stochastic_dynamics": "Stochastic Dynamics",
    "modified_rewards": "Modified Rewards",
}

WINDOW_WIDTH = 942
WINDOW_HEIGHT = 656
MENU_FPS = 60

COLOR_SELECTED = (22, 57, 77)
COLOR_HOVER = (42, 56, 78)
COLOR_START_BUTTON = (3, 105, 133)
COLOR_START_HOVER = (8, 145, 178)


def get_final_model_paths(
    algorithm,
    seed,
    results_dir=RESULTS_DIR,
):
    """Resolve the official final model and configuration paths."""

    if algorithm not in FINAL_EXPERIMENT_IDS:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    if seed not in EXPERIMENT_SEEDS:
        raise ValueError(f"Unsupported final seed: {seed}")

    results_dir = Path(results_dir)

    experiment_id = FINAL_EXPERIMENT_IDS[algorithm]

    run_id = f"{experiment_id}_{algorithm}_seed{seed}"

    model_path = (
        results_dir
        / "models"
        / "final"
        / run_id
        / f"{algorithm}_seed{seed}.npz"
    )

    config_path = (
        results_dir
        / "metrics"
        / "final"
        / run_id
        / "config.json"
    )

    return model_path, config_path


def build_demo_arguments(
    algorithm,
    seed,
    results_dir=RESULTS_DIR,
    fps=DEFAULT_RENDER_FPS,
    condition="original",
):
    """Build arguments compatible with the existing demo handler."""

    if fps <= 0:
        raise ValueError("Render FPS must be positive.")

    if condition not in ENVIRONMENT_VARIANTS:
        raise ValueError(f"Unknown environment variant: {condition}")

    model_path, config_path = get_final_model_paths(
        algorithm,
        seed,
        results_dir,
    )

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Final model not found: {model_path}"
        )

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration not found: {config_path}"
        )

    return argparse.Namespace(
        algorithm=algorithm,
        seed=seed,
        model=model_path,
        config=config_path,
        episodes=1,
        fps=fps,
        condition=condition,
    )


class GameMenu:
    """Interactive algorithm and seed selection menu."""

    def __init__(
        self,
        demo_handler,
        results_dir=RESULTS_DIR,
        fps=DEFAULT_RENDER_FPS,
    ):
        if not callable(demo_handler):
            raise TypeError("demo_handler must be callable.")

        if fps <= 0:
            raise ValueError("Render FPS must be positive.")

        self.demo_handler = demo_handler
        self.results_dir = Path(results_dir)
        self.fps = fps

        self.selected_algorithm = "policy_iteration"
        self.selected_seed = SEED
        self.selected_condition = "original"

        self.running = False
        self.screen = None
        self.clock = None
        self.fonts = {}

        self.status_message = ""
        self.status_color = COLOR_TEXT_MUTED

        self.algorithm_rects = {
            algorithm: pygame.Rect(
                60,
                176 + index * 72,
                822,
                62,
            )
            for index, algorithm in enumerate(ALGORITHMS)
        }

        self.seed_rects = {
            seed: pygame.Rect(
                60 + index * 168,
                416,
                150,
                38,
            )
            for index, seed in enumerate(EXPERIMENT_SEEDS)
        }

        self.condition_rects = {
            condition: pygame.Rect(
                60 + index * 205,
                484,
                195,
                34,
            )
            for index, condition in enumerate(ENVIRONMENT_VARIANTS)
        }

        self.start_rect = pygame.Rect(
            60, 574, 600, 48
        )

        self.exit_rect = pygame.Rect(
            676, 574, 206, 48
        )

    def _initialize_display(self):
        """Initialize or reopen the menu display."""

        if not pygame.get_init():
            pygame.init()

        if not pygame.display.get_init():
            pygame.display.init()

        if not pygame.font.get_init():
            pygame.font.init()

        self.screen = pygame.display.set_mode(
            (WINDOW_WIDTH, WINDOW_HEIGHT)
        )

        pygame.display.set_caption(
            "S.O.S. - Main Menu"
        )

        self.clock = pygame.time.Clock()

        self.fonts = {
            "title": pygame.font.SysFont(
                "segoeui,arial,dejavusans",
                48,
                bold=True,
            ),
            "subtitle": pygame.font.SysFont(
                "segoeui,arial,dejavusans",
                20,
                bold=True,
            ),
            "heading": pygame.font.SysFont(
                "segoeui,arial,dejavusans",
                16,
                bold=True,
            ),
            "algorithm": pygame.font.SysFont(
                "segoeui,arial,dejavusans",
                20,
                bold=True,
            ),
            "body": pygame.font.SysFont(
                "segoeui,arial,dejavusans",
                15,
            ),
            "button": pygame.font.SysFont(
                "segoeui,arial,dejavusans",
                19,
                bold=True,
            ),
            "small": pygame.font.SysFont(
                "segoeui,arial,dejavusans",
                13,
            ),
        }

    def _draw_text(
        self,
        text,
        font_name,
        color,
        position,
        centered=False,
    ):
        """Draw a text label."""

        surface = self.fonts[font_name].render(
            str(text),
            True,
            color,
        )

        if centered:
            rect = surface.get_rect(center=position)
        else:
            rect = surface.get_rect(topleft=position)

        self.screen.blit(surface, rect)

    def _draw_card(
        self,
        rect,
        fill,
        border=COLOR_PANEL_BORDER,
        border_width=1,
    ):
        """Draw a rounded rectangular UI component."""

        pygame.draw.rect(
            self.screen,
            fill,
            rect,
            border_radius=10,
        )

        pygame.draw.rect(
            self.screen,
            border,
            rect,
            width=border_width,
            border_radius=10,
        )

    def _draw_header(self):
        """Draw the game title and menu heading."""

        self._draw_text(
            "S.O.S.",
            "title",
            COLOR_ACCENT_CYAN,
            (WINDOW_WIDTH // 2, 38),
            centered=True,
        )

        self._draw_text(
            "SELF-OPTIMIZING SURVIVAL GAME",
            "subtitle",
            COLOR_TEXT_PRIMARY,
            (WINDOW_WIDTH // 2, 82),
            centered=True,
        )

        self._draw_text(
            "LEARN. ADAPT. SURVIVE.",
            "body",
            COLOR_TEXT_MUTED,
            (WINDOW_WIDTH // 2, 110),
            centered=True,
        )

        pygame.draw.line(
            self.screen,
            COLOR_PANEL_BORDER,
            (60, 136),
            (882, 136),
        )

    def _draw_algorithm_options(self, mouse_position):
        """Draw selectable algorithm cards."""

        self._draw_text(
            "01 / SELECT ALGORITHM",
            "heading",
            COLOR_TEXT_MUTED,
            (60, 150),
        )

        for algorithm, rect in self.algorithm_rects.items():

            selected = (
                algorithm == self.selected_algorithm
            )

            hovered = rect.collidepoint(mouse_position)

            fill = (
                COLOR_SELECTED
                if selected
                else COLOR_HOVER
                if hovered
                else COLOR_CARD_BG
            )

            border = (
                COLOR_ACCENT_CYAN
                if selected
                else COLOR_PANEL_BORDER
            )

            self._draw_card(
                rect,
                fill,
                border,
                border_width=2 if selected else 1,
            )

            pygame.draw.circle(
                self.screen,
                ALGORITHM_COLORS[algorithm],
                (rect.x + 24, rect.centery),
                7,
            )

            self._draw_text(
                ALGORITHM_NAMES[algorithm],
                "algorithm",
                COLOR_TEXT_PRIMARY,
                (rect.x + 45, rect.y + 7),
            )

            self._draw_text(
                ALGORITHM_DESCRIPTIONS[algorithm],
                "small",
                COLOR_TEXT_MUTED,
                (rect.x + 45, rect.y + 34),
            )

            indicator = (
                rect.right - 25,
                rect.centery,
            )

            pygame.draw.circle(
                self.screen,
                border,
                indicator,
                9,
                width=2,
            )

            if selected:
                pygame.draw.circle(
                    self.screen,
                    COLOR_ACCENT_CYAN,
                    indicator,
                    5,
                )

    def _draw_seed_options(self, mouse_position):
        """Draw the five official training seed options."""

        self._draw_text(
            "02 / SELECT TRAINING SEED",
            "heading",
            COLOR_TEXT_MUTED,
            (60, 390),
        )

        for seed, rect in self.seed_rects.items():

            selected = seed == self.selected_seed
            hovered = rect.collidepoint(mouse_position)

            fill = (
                COLOR_SELECTED
                if selected
                else COLOR_HOVER
                if hovered
                else COLOR_CARD_BG
            )

            self._draw_card(
                rect,
                fill,
                (
                    COLOR_ACCENT_CYAN
                    if selected
                    else COLOR_PANEL_BORDER
                ),
                border_width=2 if selected else 1,
            )

            self._draw_text(
                str(seed),
                "button",
                (
                    COLOR_ACCENT_CYAN
                    if selected
                    else COLOR_TEXT_PRIMARY
                ),
                rect.center,
                centered=True,
            )

    def _draw_condition_options(self, mouse_position):
        """Draw the four robustness environment variants."""

        self._draw_text(
            "03 / SELECT ENVIRONMENT VARIANT",
            "heading",
            COLOR_TEXT_MUTED,
            (60, 462),
        )

        for condition, rect in self.condition_rects.items():
            selected = condition == self.selected_condition
            hovered = rect.collidepoint(mouse_position)

            fill = (
                COLOR_SELECTED
                if selected
                else COLOR_HOVER
                if hovered
                else COLOR_CARD_BG
            )

            self._draw_card(
                rect,
                fill,
                COLOR_ACCENT_CYAN if selected else COLOR_PANEL_BORDER,
                border_width=2 if selected else 1,
            )

            self._draw_text(
                VARIANT_LABELS[condition],
                "small",
                COLOR_ACCENT_CYAN if selected else COLOR_TEXT_PRIMARY,
                rect.center,
                centered=True,
            )

    def _draw_model_status(self):
        """Display availability of the selected final model."""

        model_path, config_path = get_final_model_paths(
            self.selected_algorithm,
            self.selected_seed,
            self.results_dir,
        )

        available = (
            model_path.is_file()
            and config_path.is_file()
        )

        rect = pygame.Rect(60, 522, 822, 48)

        self._draw_card(
            rect,
            COLOR_PANEL_BG,
        )

        self._draw_text(
            (
                "FINAL TRAINED MODEL AVAILABLE"
                if available
                else "FINAL MODEL OR CONFIGURATION MISSING"
            ),
            "heading",
            (
                COLOR_ACCENT_GREEN
                if available
                else COLOR_ACCENT_RED
            ),
            (rect.x + 14, rect.y + 6),
        )

        self._draw_text(
            (
                f"{ALGORITHM_NAMES[self.selected_algorithm]}"
                f" | Seed {self.selected_seed}"
                f" | {VARIANT_LABELS[self.selected_condition]}"
                " | Frozen deterministic policy"
            ),
            "small",
            COLOR_TEXT_MUTED,
            (rect.x + 14, rect.y + 27),
        )

    def _draw_buttons(self, mouse_position):
        """Draw Start Mission and Exit Game buttons."""

        start_hovered = self.start_rect.collidepoint(
            mouse_position
        )

        exit_hovered = self.exit_rect.collidepoint(
            mouse_position
        )

        self._draw_card(
            self.start_rect,
            (
                COLOR_START_HOVER
                if start_hovered
                else COLOR_START_BUTTON
            ),
            COLOR_ACCENT_CYAN,
        )

        self._draw_text(
            "START MISSION",
            "button",
            COLOR_TEXT_PRIMARY,
            self.start_rect.center,
            centered=True,
        )

        self._draw_card(
            self.exit_rect,
            (
                COLOR_HOVER
                if exit_hovered
                else COLOR_CARD_BG
            ),
        )

        self._draw_text(
            "EXIT GAME",
            "button",
            COLOR_TEXT_PRIMARY,
            self.exit_rect.center,
            centered=True,
        )

    def _draw_footer(self):
        """Draw status messages and keyboard instructions."""

        if self.status_message:
            self._draw_text(
                self.status_message,
                "small",
                self.status_color,
                (WINDOW_WIDTH // 2, 628),
                centered=True,
            )

        self._draw_text(
            "ENTER: Start | ESC: Exit | In mission: ESC to return",
            "small",
            COLOR_TEXT_MUTED,
            (WINDOW_WIDTH // 2, 648),
            centered=True,
        )

    def _draw(self):
        """Render the complete menu frame."""

        mouse_position = pygame.mouse.get_pos()

        self.screen.fill(COLOR_BG)

        self._draw_header()
        self._draw_algorithm_options(mouse_position)
        self._draw_seed_options(mouse_position)
        self._draw_condition_options(mouse_position)
        self._draw_model_status()
        self._draw_buttons(mouse_position)
        self._draw_footer()

        pygame.display.flip()

    def _select_algorithm(self, algorithm):
        """Update the selected algorithm."""

        self.selected_algorithm = algorithm
        self.status_message = ""

    def _select_seed(self, seed):
        """Update the selected training seed."""

        self.selected_seed = seed
        self.status_message = ""

    def _select_condition(self, condition):
        """Update the selected robustness environment variant."""

        if condition not in ENVIRONMENT_VARIANTS:
            raise ValueError(f"Unknown environment variant: {condition}")

        self.selected_condition = condition
        self.status_message = ""

    def _start_mission(self):
        """Launch the selected frozen policy in live robustness simulation."""

        try:
            args = build_demo_arguments(
                algorithm=self.selected_algorithm,
                seed=self.selected_seed,
                results_dir=self.results_dir,
                fps=self.fps,
                condition=self.selected_condition,
            )

        except (ValueError, OSError) as error:
            self.status_message = (
                "Unable to locate the selected final model."
            )
            self.status_color = COLOR_ACCENT_RED

            print(f"Menu error: {error}")
            return

        self.status_message = "Loading final trained model..."
        self.status_color = COLOR_ACCENT_CYAN

        self._draw()

        try:
            # Release menu resources before opening the renderer.
            pygame.quit()

            self.screen = None
            self.clock = None
            self.fonts.clear()

            # Identify the selected model in the terminal.
            print("\n" + "=" * 60)
            print("S.O.S. - STARTING MISSION")
            print(f"Algorithm: {ALGORITHM_NAMES[args.algorithm]}")
            print(f"Training seed: {args.seed}")
            print(f"Environment: {VARIANT_LABELS[args.condition]}")
            print(f"Model: {args.model.name}")
            print("=" * 60)

            # Reuse the existing verified model loading pipeline.
            result = self.demo_handler(args)

            if isinstance(result, dict) and result.get("success"):
                self.status_message = "Mission complete. Select another mission."
                self.status_color = COLOR_ACCENT_GREEN
            else:
                self.status_message = "Mission ended. Select another mission."
                self.status_color = COLOR_TEXT_MUTED

        except (
            ValueError,
            OSError,
            RuntimeError,
            KeyError,
            pygame.error,
        ) as error:

            self.status_message = (
                "Mission could not start. See terminal for details."
            )

            self.status_color = COLOR_ACCENT_RED

            print(f"Mission error: {error}")

        finally:
            # The existing renderer may have called pygame.quit().
            # Reinitialize the menu with fresh display resources.
            pygame.quit()

            if self.running:
                self._initialize_display()

    def _handle_click(self, position):
        """Handle left-click interactions."""

        for algorithm, rect in self.algorithm_rects.items():
            if rect.collidepoint(position):
                self._select_algorithm(algorithm)
                return False

        for seed, rect in self.seed_rects.items():
            if rect.collidepoint(position):
                self._select_seed(seed)
                return False

        for condition, rect in self.condition_rects.items():
            if rect.collidepoint(position):
                self._select_condition(condition)
                return False

        if self.start_rect.collidepoint(position):
            self._start_mission()
            return True

        if self.exit_rect.collidepoint(position):
            self.running = False

        return False

    def _handle_key(self, key):
        """Handle keyboard shortcuts."""

        if key == pygame.K_ESCAPE:
            self.running = False

        elif key in (
            pygame.K_RETURN,
            pygame.K_KP_ENTER,
        ):
            self._start_mission()
            return True

        elif key in (pygame.K_UP, pygame.K_DOWN):

            index = ALGORITHMS.index(
                self.selected_algorithm
            )

            direction = (
                -1 if key == pygame.K_UP else 1
            )

            self._select_algorithm(
                ALGORITHMS[
                    (index + direction) % len(ALGORITHMS)
                ]
            )

        elif key in (pygame.K_LEFT, pygame.K_RIGHT):

            index = EXPERIMENT_SEEDS.index(
                self.selected_seed
            )

            direction = (
                -1 if key == pygame.K_LEFT else 1
            )

            self._select_seed(
                EXPERIMENT_SEEDS[
                    (index + direction)
                    % len(EXPERIMENT_SEEDS)
                ]
            )

        return False

    def _handle_events(self):
        """Process menu events."""

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                self.running = False
                return

            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    if self._handle_click(event.pos):
                        return

            elif event.type == pygame.KEYDOWN:
                if self._handle_key(event.key):
                    return

            if not self.running:
                return

    def run(self):
        """Run the graphical menu until the user exits."""

        self.running = True

        try:
            self._initialize_display()

            while self.running:

                self._handle_events()

                if not self.running:
                    break

                self._draw()
                self.clock.tick(MENU_FPS)

        finally:
            self.running = False
            self.screen = None
            self.clock = None
            self.fonts.clear()

            pygame.quit()


def launch_menu(
    demo_handler,
    results_dir=RESULTS_DIR,
    fps=DEFAULT_RENDER_FPS,
):
    """Launch the graphical S.O.S. main menu."""

    menu = GameMenu(
        demo_handler=demo_handler,
        results_dir=results_dir,
        fps=fps,
    )

    menu.run()
