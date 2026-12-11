"""Display one frozen-policy episode and return to the menu."""
import pygame
from environment.visualization import GridWorldRenderer
from robustness.live_simulation import LiveRobustnessEpisode


def run_live_episode(agent, algorithm, seed, condition, render_fps=2):
    simulation_fps = min(max(1, int(render_fps)), 2)
    env = LiveRobustnessEpisode(agent=agent, algorithm=algorithm,
        training_seed=seed, condition=condition, render_fps=simulation_fps)
    renderer = GridWorldRenderer()
    try:
        # Show the actual initial state before taking any action.
        renderer.render(env, process_events=False)
        clock = pygame.time.Clock()
        next_step = pygame.time.get_ticks() + 1000
        finish_at = None
        while True:
            events = pygame.event.get()
            if any(e.type == pygame.QUIT or
                   (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE)
                   for e in events):
                break  # Return to menu, not exit the application.
            now = pygame.time.get_ticks()
            if finish_at is not None:
                if now >= finish_at:
                    break
            elif now >= next_step:
                env.step()
                renderer.render(env, process_events=False)
                next_step = pygame.time.get_ticks() + 1000 // simulation_fps
                if env.done:
                    finish_at = pygame.time.get_ticks() + 1200
            clock.tick(60)
        return {
            "algorithm": algorithm, "seed": int(seed), "condition": condition,
            "total_reward": float(env.cumulative_reward), "steps": int(env.step_count),
            "success": bool(env.terminated), "terminated": bool(env.terminated),
            "truncated": bool(env.truncated), "batteries_collected": int(env.batteries_collected),
            "hazard_encounters": int(env.hazard_encounters), "completed": bool(env.done),
        }
    finally:
        renderer.close()
