"""Pygame controller for an interactive frozen-policy robustness episode."""

import pygame

from environment.visualization import (
    GridWorldRenderer,
    COLOR_PANEL_BG,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_MUTED,
    COLOR_ACCENT_CYAN,
    COLOR_ACCENT_GREEN,
    COLOR_ACCENT_YELLOW,
)
from robustness.live_simulation import LiveRobustnessEpisode


def run_live_episode(
    agent,
    algorithm,
    seed,
    condition,
    render_fps=2,
):
    """Run one live episode, then return to the main menu automatically."""
    if not pygame.get_init():
        pygame.init()
    if not pygame.display.get_init():
        pygame.display.init()
    if not pygame.font.get_init():
        pygame.font.init()

    # Cap the actual simulation to two environment steps per second.
    simulation_fps = min(max(1, int(render_fps)), 2)
    loop_clock = pygame.time.Clock()

    env = LiveRobustnessEpisode(
        agent=agent,
        algorithm=algorithm,
        training_seed=seed,
        condition=condition,
        render_fps=simulation_fps,
    )
    renderer = GridWorldRenderer()
    paused = False
    running = True
    completed = False

    font = None
    button_rects = {}

    def draw_controls():
        nonlocal font, button_rects
        screen = renderer._screen
        if font is None:
            font = pygame.font.SysFont("segoeui,arial,dejavusans", 14, bold=True)

        y = renderer.window_height - 28
        x = renderer.margin_left
        specs = [
            ("RESUME" if paused else "PAUSE", "pause", COLOR_ACCENT_GREEN),
            ("RESET", "reset", COLOR_ACCENT_YELLOW),
            ("BACK TO MENU", "back", COLOR_ACCENT_CYAN),
        ]
        button_rects = {}
        for label, key, color in specs:
            rect = pygame.Rect(x, y, 132 if key == "back" else 104, 23)
            pygame.draw.rect(screen, COLOR_PANEL_BG, rect, border_radius=6)
            pygame.draw.rect(screen, color, rect, width=1, border_radius=6)
            text_surface = font.render(label, True, COLOR_TEXT_PRIMARY)
            screen.blit(text_surface, text_surface.get_rect(center=rect.center))
            button_rects[key] = rect
            x = rect.right + 10

        hint = font.render(
            "SPACE: Pause/Resume   R: Reset   ESC: Back",
            True,
            COLOR_TEXT_MUTED,
        )
        screen.blit(
            hint,
            (renderer.window_width - hint.get_width() - 18, y + 4),
        )

        if paused:
            overlay = pygame.Surface(
                (renderer.grid_pixel_size, renderer.grid_pixel_size),
                pygame.SRCALPHA,
            )
            overlay.fill((15, 23, 42, 155))
            screen.blit(overlay, (renderer.margin_left, renderer.margin_top))
            paused_font = pygame.font.SysFont(
                "segoeui,arial,dejavusans", 34, bold=True
            )
            label = paused_font.render("PAUSED", True, COLOR_ACCENT_YELLOW)
            screen.blit(
                label,
                label.get_rect(
                    center=(
                        renderer.margin_left + renderer.grid_pixel_size // 2,
                        renderer.margin_top + renderer.grid_pixel_size // 2,
                    )
                ),
            )

        pygame.display.flip()

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    break

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE and not env.done:
                        paused = not paused
                    elif event.key == pygame.K_r and not env.done:
                        env.reset()
                        renderer._trail = []
                        paused = False
                        completed = False

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for key, rect in button_rects.items():
                        if rect.collidepoint(event.pos):
                            if key == "pause" and not env.done:
                                paused = not paused
                            elif key == "reset" and not env.done:
                                env.reset()
                                renderer._trail = []
                                paused = False
                                completed = False
                            elif key == "back":
                                running = False
                            break

            if not running:
                break

            if not paused and not env.done:
                env.step()
                if env.done:
                    completed = True

            if not renderer.render(env, process_events=False):
                break

            # Do not draw controls after the episode has ended.
            if env.done:
                pygame.display.flip()
                pygame.time.wait(1200)  # Briefly show the final result.
                break

            draw_controls()
            loop_clock.tick(simulation_fps)

        return {
            "algorithm": algorithm,
            "seed": int(seed),
            "condition": condition,
            "total_reward": float(env.cumulative_reward),
            "steps": int(env.step_count),
            "success": bool(env.terminated),
            "terminated": bool(env.terminated),
            "truncated": bool(env.truncated),
            "batteries_collected": int(env.batteries_collected),
            "hazard_encounters": int(env.hazard_encounters),
            "completed": completed,
        }
    finally:
        renderer.close()
