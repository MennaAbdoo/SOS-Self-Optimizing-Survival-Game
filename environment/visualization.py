"""Shared Pygame graphical visualization for the S.O.S. GridWorld environment."""

from pathlib import Path

import pygame

from config import (
    DEFAULT_RENDER_FPS,
    BATTERY_REWARD,
    GOAL_POSITION,
    GRID_SIZE,
    MAX_STEPS,
    NUM_BATTERIES,
    PROJECT_ROOT,
    START_POSITION,
)
from environment.maps import BATTERIES, HAZARDS, WALLS
from environment.state_encoder import decode_state


DEFAULT_ASSETS_DIR = PROJECT_ROOT / "assets" / "images"

# Color palette (dark sci-fi survival theme)
COLOR_BG = (15, 23, 42)
COLOR_PANEL_BG = (22, 33, 55)
COLOR_PANEL_BORDER = (51, 65, 85)
COLOR_CARD_BG = (30, 41, 59)
COLOR_CELL_LIGHT = (28, 39, 60)
COLOR_CELL_DARK = (23, 33, 52)
COLOR_GRID_LINE = (51, 65, 85)
COLOR_COORD_TEXT = (148, 163, 184)
COLOR_TEXT_PRIMARY = (241, 245, 249)
COLOR_TEXT_MUTED = (148, 163, 184)
COLOR_ACCENT_CYAN = (56, 189, 248)
COLOR_ACCENT_GREEN = (34, 197, 94)
COLOR_ACCENT_YELLOW = (250, 204, 21)
COLOR_ACCENT_RED = (239, 68, 68)
COLOR_ACCENT_INDIGO = (129, 140, 248)
COLOR_WALL_FILL = (51, 65, 85)
COLOR_HAZARD_TINT = (69, 20, 28)
COLOR_GOAL_TINT = (22, 48, 66)
COLOR_START_TINT = (31, 36, 68)
COLOR_TRAIL = (56, 189, 248)


class GridWorldRenderer:
    """Shared Pygame renderer for visualizing any S.O.S. RL agent.

    Follows the Visualization Contract in ``docs/interfaces.md``:
    - Does not initialize Pygame on module import.
    - Does not mutate environment state, termination flags, or agent state.
    - Returns ``True`` while the window remains active and ``False`` upon
      window closure request.
    - Safely releases resources in ``close()``.
    """

    SPRITE_FILES = {
        "robot": "robot.png",
        "battery": "battery.png",
        "hazard": "hazard.png",
        "wall": "wall.png",
        "goal": "goal.png",
        "start": "start.png",
    }

    def __init__(self, cell_size=80, assets_dir=None):
        """Initialize renderer geometry and configuration.

        Pygame display resources are initialized lazily on the first call to
        ``render(env)`` so headless workflows never touch the video driver.

        Args:
            cell_size: Pixel size of each square grid cell.
            assets_dir: Optional directory containing PNG sprite images.
                Defaults to ``assets/images/``.
        """
        if cell_size < 32:
            raise ValueError("cell_size must be at least 32 pixels.")

        self.cell_size = int(cell_size)
        self.assets_dir = (
            Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
        )

        # Layout dimensions
        self.margin_top = 64
        self.margin_left = 44
        self.margin_bottom = 32
        self.panel_gap = 24
        self.panel_width = 290
        self.margin_right = 24

        self.grid_pixel_size = GRID_SIZE * self.cell_size
        self.window_width = (
            self.margin_left
            + self.grid_pixel_size
            + self.panel_gap
            + self.panel_width
            + self.margin_right
        )
        self.window_height = (
            self.margin_top + self.grid_pixel_size + self.margin_bottom
        )

        self._initialized = False
        self._closed = False
        self._screen = None
        self._clock = None
        self._fonts = {}
        self._sprites = {}
        self._legend_sprites = {}
        self._trail = []

    def _load_font(self, size, bold=False):
        """Load a clean sans-serif font with reliable headless fallback."""
        try:
            font = pygame.font.SysFont(
                "segoeui,dejavusans,arial,helvetica", size, bold=bold
            )
            if font is not None:
                return font
        except pygame.error:
            pass
        return pygame.font.Font(None, size)

    def _load_sprites(self):
        """Load and scale PNG sprites from ``assets_dir`` if available."""
        self._sprites = {}
        self._legend_sprites = {}

        sprite_padding = max(6, self.cell_size // 10)
        wall_size = (self.cell_size - 4, self.cell_size - 4)
        icon_size = (
            self.cell_size - 2 * sprite_padding,
            self.cell_size - 2 * sprite_padding,
        )
        legend_size = (22, 22)

        for key, filename in self.SPRITE_FILES.items():
            path = self.assets_dir / filename
            if not path.is_file():
                continue

            try:
                with open(path, "rb") as file_obj:
                    raw_surface = pygame.image.load(file_obj, filename)
                if pygame.display.get_surface() is not None:
                    raw_surface = raw_surface.convert_alpha()
            except (pygame.error, OSError):
                continue

            target_size = wall_size if key == "wall" else icon_size
            self._sprites[key] = pygame.transform.smoothscale(
                raw_surface, target_size
            )
            self._legend_sprites[key] = pygame.transform.smoothscale(
                raw_surface, legend_size
            )

    def _ensure_initialized(self, algorithm_name="Demo"):
        """Initialize Pygame display, clock, fonts, and sprites on demand."""
        if self._initialized:
            return

        if not pygame.get_init():
            pygame.init()
        if not pygame.display.get_init():
            pygame.display.init()
        if not pygame.font.get_init():
            pygame.font.init()

        self._screen = pygame.display.set_mode(
            (self.window_width, self.window_height)
        )
        pygame.display.set_caption(f"S.O.S. — {algorithm_name}")
        self._clock = pygame.time.Clock()

        self._fonts = {
            "title": self._load_font(22, bold=True),
            "subtitle": self._load_font(13, bold=False),
            "section": self._load_font(14, bold=True),
            "label": self._load_font(13, bold=False),
            "value": self._load_font(18, bold=True),
            "coord": self._load_font(13, bold=True),
            "badge": self._load_font(13, bold=True),
            "banner": self._load_font(15, bold=True),
        }

        self._load_sprites()
        self._initialized = True
        self._closed = False

    def _handle_events(self):
        """Process Pygame window events and report whether window stays open."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False
        return True

    def _cell_rect(self, row, col):
        """Return the ``pygame.Rect`` for grid cell ``(row, col)``."""
        x = self.margin_left + col * self.cell_size
        y = self.margin_top + row * self.cell_size
        return pygame.Rect(x, y, self.cell_size, self.cell_size)

    def _blit_centered(self, surface, rect):
        """Draw ``surface`` centered inside ``rect``."""
        target = surface.get_rect(center=rect.center)
        self._screen.blit(surface, target)

    def _draw_fallback_icon(self, key, rect):
        """Programmatic vector fallback if a sprite image is unavailable."""
        cx, cy = rect.center
        radius = max(10, self.cell_size // 3)

        if key == "wall":
            inner = rect.inflate(-6, -6)
            pygame.draw.rect(
                self._screen, COLOR_WALL_FILL, inner, border_radius=6
            )
            pygame.draw.rect(
                self._screen, COLOR_COORD_TEXT, inner, width=2, border_radius=6
            )
        elif key == "hazard":
            points = [
                (cx, cy - radius),
                (cx - radius, cy + radius),
                (cx + radius, cy + radius),
            ]
            pygame.draw.polygon(self._screen, COLOR_ACCENT_RED, points)
            pygame.draw.polygon(
                self._screen, COLOR_ACCENT_YELLOW, points, width=2
            )
        elif key == "battery":
            body = pygame.Rect(
                cx - radius // 2, cy - radius + 4, radius, int(radius * 1.7)
            )
            pygame.draw.rect(
                self._screen, COLOR_ACCENT_GREEN, body, border_radius=4
            )
            pygame.draw.rect(
                self._screen, COLOR_TEXT_PRIMARY, body, width=2, border_radius=4
            )
        elif key == "goal":
            pygame.draw.circle(
                self._screen, COLOR_ACCENT_YELLOW, (cx, cy), radius, width=4
            )
            pygame.draw.circle(
                self._screen, COLOR_ACCENT_CYAN, (cx, cy), radius // 2
            )
        elif key == "start":
            pygame.draw.rect(
                self._screen,
                COLOR_ACCENT_INDIGO,
                rect.inflate(-14, -14),
                width=2,
                border_radius=6,
            )
        elif key == "robot":
            pygame.draw.circle(
                self._screen, COLOR_ACCENT_CYAN, (cx, cy), radius
            )
            pygame.draw.circle(
                self._screen, COLOR_TEXT_PRIMARY, (cx, cy), radius, width=2
            )

    def _draw_element(self, key, rect):
        """Draw sprite for ``key`` in ``rect``, with vector fallback."""
        sprite = self._sprites.get(key)
        if sprite is not None:
            self._blit_centered(sprite, rect)
        else:
            self._draw_fallback_icon(key, rect)

    def _draw_header(self, algorithm_name, variant_name=None):
        """Draw top title banner above the grid."""
        title_surf = self._fonts["title"].render(
            "S.O.S. — Self-Optimizing Survival", True, COLOR_TEXT_PRIMARY
        )
        self._screen.blit(title_surf, (self.margin_left, 14))

        subtitle = f"7x7 GridWorld Live Simulation  |  Agent: {algorithm_name}"
        if variant_name:
            subtitle += f"  |  Variant: {variant_name}"
        subtitle_surf = self._fonts["subtitle"].render(
            subtitle,
            True,
            COLOR_TEXT_MUTED,
        )
        self._screen.blit(subtitle_surf, (self.margin_left, 40))

    def _draw_grid(self, robot_pos, battery_mask, start_position=START_POSITION):
        """Draw the 7x7 survival grid, elements, trail, and robot."""
        grid_frame = pygame.Rect(
            self.margin_left - 3,
            self.margin_top - 3,
            self.grid_pixel_size + 6,
            self.grid_pixel_size + 6,
        )
        pygame.draw.rect(
            self._screen, COLOR_PANEL_BORDER, grid_frame, border_radius=10
        )

        # Row and column coordinate labels
        for idx in range(GRID_SIZE):
            col_label = self._fonts["coord"].render(
                str(idx), True, COLOR_COORD_TEXT
            )
            col_x = (
                self.margin_left
                + idx * self.cell_size
                + self.cell_size // 2
                - col_label.get_width() // 2
            )
            self._screen.blit(
                col_label,
                (col_x, self.margin_top + self.grid_pixel_size + 8),
            )

            row_label = self._fonts["coord"].render(
                str(idx), True, COLOR_COORD_TEXT
            )
            row_y = (
                self.margin_top
                + idx * self.cell_size
                + self.cell_size // 2
                - row_label.get_height() // 2
            )
            self._screen.blit(row_label, (16, row_y))

        # Cells and static/dynamic map items
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                pos = (row, col)
                rect = self._cell_rect(row, col)

                base_color = (
                    COLOR_CELL_LIGHT
                    if (row + col) % 2 == 0
                    else COLOR_CELL_DARK
                )
                if pos == start_position:
                    base_color = COLOR_START_TINT
                elif pos == GOAL_POSITION:
                    base_color = COLOR_GOAL_TINT
                elif pos in HAZARDS:
                    base_color = COLOR_HAZARD_TINT

                pygame.draw.rect(self._screen, base_color, rect)
                pygame.draw.rect(self._screen, COLOR_GRID_LINE, rect, width=1)

                if pos == start_position:
                    self._draw_element("start", rect)
                elif pos == GOAL_POSITION:
                    self._draw_element("goal", rect)
                elif pos in WALLS:
                    self._draw_element("wall", rect)
                elif pos in HAZARDS:
                    self._draw_element("hazard", rect)
                elif pos in BATTERIES:
                    mask_bit = BATTERIES[pos]
                    if not (battery_mask & mask_bit):
                        self._draw_element("battery", rect)
                    else:
                        # Subtle collected battery ring indicator
                        pygame.draw.circle(
                            self._screen,
                            (34, 197, 94),
                            rect.center,
                            max(6, self.cell_size // 8),
                            width=2,
                        )

        # Draw recent movement trail
        if len(self._trail) >= 2:
            points = [self._cell_rect(r, c).center for r, c in self._trail]
            pygame.draw.lines(self._screen, COLOR_TRAIL, False, points, 3)
            for pt in points[:-1]:
                pygame.draw.circle(self._screen, COLOR_TRAIL, pt, 4)

        # Draw robot on top of its current cell
        robot_rect = self._cell_rect(*robot_pos)
        pygame.draw.rect(
            self._screen,
            COLOR_ACCENT_CYAN,
            robot_rect.inflate(-4, -4),
            width=2,
            border_radius=8,
        )
        self._draw_element("robot", robot_rect)

    def _draw_status_banner(self, terminated, truncated):
        """Draw a clean completion banner above the telemetry panel."""
        if not (terminated or truncated):
            return

        panel_x = self.margin_left + self.grid_pixel_size + self.panel_gap
        banner_rect = pygame.Rect(panel_x, 16, self.panel_width, 36)

        if terminated:
            fill_color = (20, 83, 45)
            border_color = COLOR_ACCENT_GREEN
            text = "MISSION COMPLETE!"
        else:
            fill_color = (113, 63, 18)
            border_color = COLOR_ACCENT_YELLOW
            text = "TIME LIMIT REACHED"

        pygame.draw.rect(
            self._screen, fill_color, banner_rect, border_radius=8
        )
        pygame.draw.rect(
            self._screen, border_color, banner_rect, width=2, border_radius=8
        )
        text_surf = self._fonts["banner"].render(
            text, True, COLOR_TEXT_PRIMARY
        )
        self._blit_centered(text_surf, banner_rect)

    def _draw_telemetry_panel(
        self,
        *,
        algorithm_name,
        position,
        battery_mask,
        step_count,
        cumulative_reward,
        hazard_encounters,
        terminated,
        truncated,
        start_position=START_POSITION,
        battery_reward=BATTERY_REWARD,
    ):
        """Draw right-hand telemetry HUD and visual legend."""
        panel_x = self.margin_left + self.grid_pixel_size + self.panel_gap
        panel_rect = pygame.Rect(
            panel_x,
            self.margin_top,
            self.panel_width,
            self.grid_pixel_size,
        )
        pygame.draw.rect(
            self._screen, COLOR_PANEL_BG, panel_rect, border_radius=12
        )
        pygame.draw.rect(
            self._screen,
            COLOR_PANEL_BORDER,
            panel_rect,
            width=2,
            border_radius=12,
        )

        pad = 16
        cursor_x = panel_x + pad
        cursor_y = self.margin_top + pad
        inner_w = self.panel_width - 2 * pad

        # Algorithm card
        algo_card = pygame.Rect(cursor_x, cursor_y, inner_w, 58)
        pygame.draw.rect(
            self._screen, COLOR_CARD_BG, algo_card, border_radius=8
        )
        lbl = self._fonts["label"].render("ALGORITHM", True, COLOR_TEXT_MUTED)
        self._screen.blit(lbl, (cursor_x + 12, cursor_y + 8))
        val = self._fonts["value"].render(
            str(algorithm_name), True, COLOR_ACCENT_CYAN
        )
        self._screen.blit(val, (cursor_x + 12, cursor_y + 28))
        cursor_y += 68

        # Status pill
        if terminated:
            status_text = "STATUS: GOAL REACHED"
            status_color = COLOR_ACCENT_GREEN
        elif truncated:
            status_text = "STATUS: TIME LIMIT"
            status_color = COLOR_ACCENT_YELLOW
        else:
            status_text = "STATUS: ACTIVE"
            status_color = COLOR_ACCENT_CYAN

        status_rect = pygame.Rect(cursor_x, cursor_y, inner_w, 30)
        pygame.draw.rect(
            self._screen, COLOR_CARD_BG, status_rect, border_radius=6
        )
        pygame.draw.rect(
            self._screen, status_color, status_rect, width=1, border_radius=6
        )
        status_surf = self._fonts["badge"].render(
            status_text, True, status_color
        )
        self._blit_centered(status_surf, status_rect)
        cursor_y += 42

        # Metrics block: Step progress
        step_lbl = self._fonts["label"].render(
            f"Steps: {step_count} / {MAX_STEPS}", True, COLOR_TEXT_PRIMARY
        )
        self._screen.blit(step_lbl, (cursor_x, cursor_y))
        cursor_y += 20

        bar_bg = pygame.Rect(cursor_x, cursor_y, inner_w, 10)
        pygame.draw.rect(self._screen, COLOR_CARD_BG, bar_bg, border_radius=5)
        progress_ratio = min(1.0, max(0.0, step_count / float(MAX_STEPS)))
        bar_fill_w = int(inner_w * progress_ratio)
        if bar_fill_w > 0:
            bar_fill = pygame.Rect(cursor_x, cursor_y, bar_fill_w, 10)
            pygame.draw.rect(
                self._screen, COLOR_ACCENT_CYAN, bar_fill, border_radius=5
            )
        cursor_y += 22

        # Two-column metric cards: Reward & Position
        half_w = (inner_w - 10) // 2
        reward_card = pygame.Rect(cursor_x, cursor_y, half_w, 56)
        pos_card = pygame.Rect(cursor_x + half_w + 10, cursor_y, half_w, 56)
        pygame.draw.rect(
            self._screen, COLOR_CARD_BG, reward_card, border_radius=8
        )
        pygame.draw.rect(
            self._screen, COLOR_CARD_BG, pos_card, border_radius=8
        )

        rew_color = (
            COLOR_ACCENT_GREEN
            if cumulative_reward > 0
            else (
                COLOR_ACCENT_RED
                if cumulative_reward < 0
                else COLOR_TEXT_PRIMARY
            )
        )
        self._screen.blit(
            self._fonts["label"].render("REWARD", True, COLOR_TEXT_MUTED),
            (reward_card.x + 10, reward_card.y + 8),
        )
        self._screen.blit(
            self._fonts["value"].render(
                f"{cumulative_reward:+.0f}"
                if float(cumulative_reward).is_integer()
                else f"{cumulative_reward:+.1f}",
                True,
                rew_color,
            ),
            (reward_card.x + 10, reward_card.y + 27),
        )

        self._screen.blit(
            self._fonts["label"].render("POSITION", True, COLOR_TEXT_MUTED),
            (pos_card.x + 10, pos_card.y + 8),
        )
        self._screen.blit(
            self._fonts["value"].render(
                f"({position[0]}, {position[1]})", True, COLOR_TEXT_PRIMARY
            ),
            (pos_card.x + 10, pos_card.y + 27),
        )
        cursor_y += 66

        # Two-column metric cards: Batteries & Hazards
        batteries_collected = int(battery_mask).bit_count()
        bat_card = pygame.Rect(cursor_x, cursor_y, half_w, 56)
        haz_card = pygame.Rect(cursor_x + half_w + 10, cursor_y, half_w, 56)
        pygame.draw.rect(
            self._screen, COLOR_CARD_BG, bat_card, border_radius=8
        )
        pygame.draw.rect(
            self._screen, COLOR_CARD_BG, haz_card, border_radius=8
        )

        self._screen.blit(
            self._fonts["label"].render("BATTERIES", True, COLOR_TEXT_MUTED),
            (bat_card.x + 10, bat_card.y + 8),
        )
        self._screen.blit(
            self._fonts["value"].render(
                f"{batteries_collected} / {NUM_BATTERIES}",
                True,
                COLOR_ACCENT_GREEN,
            ),
            (bat_card.x + 10, bat_card.y + 27),
        )

        self._screen.blit(
            self._fonts["label"].render("HAZARDS", True, COLOR_TEXT_MUTED),
            (haz_card.x + 10, haz_card.y + 8),
        )
        haz_color = (
            COLOR_ACCENT_RED if hazard_encounters > 0 else COLOR_TEXT_PRIMARY
        )
        self._screen.blit(
            self._fonts["value"].render(
                str(hazard_encounters), True, haz_color
            ),
            (haz_card.x + 10, haz_card.y + 27),
        )
        cursor_y += 72

        # Divider line
        pygame.draw.line(
            self._screen,
            COLOR_PANEL_BORDER,
            (cursor_x, cursor_y),
            (cursor_x + inner_w, cursor_y),
            1,
        )
        cursor_y += 12

        # Legend
        legend_title = self._fonts["section"].render(
            "MAP LEGEND", True, COLOR_TEXT_PRIMARY
        )
        self._screen.blit(legend_title, (cursor_x, cursor_y))
        cursor_y += 26

        legend_items = [
            ("robot", "Robot (Agent)", COLOR_ACCENT_CYAN),
            ("goal", "Safe Exit (+100)", COLOR_ACCENT_YELLOW),
            ("battery", f"Battery ({battery_reward:+g})", COLOR_ACCENT_GREEN),
            ("hazard", "Hazard (-20)", COLOR_ACCENT_RED),
            ("wall", "Wall (-5 collision)", COLOR_COORD_TEXT),
            ("start", f"Start Cell {start_position}", COLOR_ACCENT_INDIGO),
        ]

        for key, label_text, fallback_color in legend_items:
            if cursor_y + 24 > panel_rect.bottom - 8:
                break
            icon_rect = pygame.Rect(cursor_x, cursor_y, 22, 22)
            icon_surf = self._legend_sprites.get(key)
            if icon_surf is not None:
                self._screen.blit(icon_surf, icon_rect)
            else:
                pygame.draw.circle(
                    self._screen, fallback_color, icon_rect.center, 8
                )

            item_surf = self._fonts["label"].render(
                label_text, True, COLOR_TEXT_PRIMARY
            )
            self._screen.blit(item_surf, (cursor_x + 32, cursor_y + 3))
            cursor_y += 29

    def render(self, env, process_events=True):
        """Render the current environment state using Pygame.

        Args:
            env: ``GridWorldEnv`` instance providing ``state``,
                ``algorithm_name``, ``render_fps``, ``step_count``,
                ``cumulative_reward``, ``hazard_encounters``, ``terminated``,
                and ``truncated``.

        Returns:
            ``True`` while the window remains active; ``False`` if the user
            requests window closure.
        """
        if self._closed:
            return False

        algorithm_name = getattr(env, "algorithm_name", "Demo")
        render_fps = getattr(env, "render_fps", DEFAULT_RENDER_FPS)

        self._ensure_initialized(algorithm_name=algorithm_name)

        if process_events and not self._handle_events():
            self.close()
            return False

        pygame.display.set_caption(f"S.O.S. — {algorithm_name}")

        row, col, battery_mask = decode_state(env.state)
        position = (row, col)
        step_count = getattr(env, "step_count", 0)
        cumulative_reward = getattr(env, "cumulative_reward", 0)
        hazard_encounters = getattr(env, "hazard_encounters", 0)
        terminated = bool(getattr(env, "terminated", False))
        truncated = bool(getattr(env, "truncated", False))

        # Track visual trail locally without mutating env
        if step_count == 0 or not self._trail:
            self._trail = [position]
        elif self._trail[-1] != position:
            self._trail.append(position)

        self._screen.fill(COLOR_BG)
        self._draw_header(algorithm_name, getattr(env, "variant_name", None))
        self._draw_grid(
            position,
            battery_mask,
            start_position=getattr(env, "start_position", START_POSITION),
        )
        self._draw_status_banner(terminated, truncated)
        self._draw_telemetry_panel(
            algorithm_name=algorithm_name,
            position=position,
            battery_mask=battery_mask,
            step_count=step_count,
            cumulative_reward=cumulative_reward,
            hazard_encounters=hazard_encounters,
            terminated=terminated,
            truncated=truncated,
            start_position=getattr(env, "start_position", START_POSITION),
            battery_reward=getattr(env, "battery_reward", BATTERY_REWARD),
        )

        pygame.display.flip()

        if process_events and self._clock is not None and render_fps > 0:
            self._clock.tick(render_fps)

        return True

    def close(self):
        """Release Pygame graphical resources safely and idempotently."""
        self._closed = True
        if self._initialized:
            self._sprites.clear()
            self._legend_sprites.clear()
            self._fonts.clear()
            self._screen = None
            self._clock = None
            self._initialized = False
            try:
                if pygame.display.get_init():
                    pygame.display.quit()
            except pygame.error:
                pass
            try:
                if pygame.get_init():
                    pygame.quit()
            except pygame.error:
                pass
