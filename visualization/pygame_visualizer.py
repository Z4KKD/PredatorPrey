"""Pygame-based visualizer for the predator-prey simulation.

This module initializes a pygame window and draws a grid, the predator
and prey as colored squares, and simple status messages. Importing this
module requires pygame to be installed.
"""
from __future__ import annotations
import pygame
from pygame import Surface
from typing import Tuple
from predator_prey.environment import Environment
from predator_prey.agents import Predator, Prey


class PygameVisualizer:
    """Visualize the environment and agents using pygame.

    Parameters:
        cell_size: size of each grid cell in pixels
        margin: pixel margin around the grid
    """

    COLOR_BG = (30, 30, 30)
    COLOR_GRID = (50, 50, 50)
    COLOR_PREDATOR = (220, 50, 50)
    COLOR_PREY = (50, 120, 220)
    COLOR_TEXT = (240, 240, 240)

    def __init__(self, env: Environment, cell_size: int = 24, margin: int = 20):
        pygame.init()
        self.env = env
        self.cell_size = cell_size
        self.margin = margin
        w = env.width * cell_size + margin * 2
        h = env.height * cell_size + margin * 2
        self.screen = pygame.display.set_mode((w, h))
        pygame.display.set_caption("Predator-Prey Simulation")
        self.font = pygame.font.SysFont(None, 24)

    def draw_obstacles(self):
        """Draw obstacles (if any) in the environment."""
        if not hasattr(self.env, "obstacles"):
            return
        for x in range(self.env.width):
            for y in range(self.env.height):
                if self.env.obstacles[x, y]:
                    rect = self._to_pixel((x, y))
                    pygame.draw.rect(self.screen, (90, 90, 90), rect)

    def draw_traps(self):
        """Draw traps (if any) in the environment."""
        if not hasattr(self.env, "traps"):
            return
        for x in range(self.env.width):
            for y in range(self.env.height):
                t = int(self.env.traps[x, y])
                if t > 0:
                    rect = self._to_pixel((x, y))
                    # darker brown for traps
                    pygame.draw.rect(self.screen, (120, 70, 20), rect)

    def draw_hide_spots(self):
        """Draw hide spots (if any) in the environment."""
        if not hasattr(self.env, "hide_spots"):
            return
        for x in range(self.env.width):
            for y in range(self.env.height):
                if self.env.hide_spots[x, y]:
                    rect = self._to_pixel((x, y))
                    # use a subtle green for hide spots
                    pygame.draw.rect(self.screen, (40, 90, 40), rect)

    def _to_pixel(self, pos: Tuple[int, int]) -> Tuple[int, int, int, int]:
        x, y = pos
        px = self.margin + x * self.cell_size
        py = self.margin + y * self.cell_size
        return (px, py, self.cell_size, self.cell_size)

    def draw(self, env: Environment, predator: Predator, prey: Prey, info: dict | None = None):
        """Draw the current frame: grid, predator, prey and optionally info."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit()

        self.screen.fill(self.COLOR_BG)

        # draw grid lines (lightweight)
        for gx in range(env.width + 1):
            x = self.margin + gx * self.cell_size
            pygame.draw.line(self.screen, self.COLOR_GRID, (x, self.margin), (x, self.margin + env.height * self.cell_size))
        for gy in range(env.height + 1):
            y = self.margin + gy * self.cell_size
            pygame.draw.line(self.screen, self.COLOR_GRID, (self.margin, y), (self.margin + env.width * self.cell_size, y))
        # draw obstacles and traps first
        self.draw_obstacles()
        self.draw_traps()
        # draw hide spots (only affect predators visually)
        self.draw_hide_spots()

        # support lists of agents or single agent inputs
        preds = predator if isinstance(predator, (list, tuple)) else [predator]
        preys = prey if isinstance(prey, (list, tuple)) else [prey]

        for p in preds:
            pygame.draw.rect(self.screen, self.COLOR_PREDATOR, self._to_pixel(p.pos))
        for q in preys:
            pygame.draw.rect(self.screen, self.COLOR_PREY, self._to_pixel(q.pos))

        # optional info text (left)
        if info:
            txt = f"Step: {info.get('step', '?')} / {info.get('max_steps', '?')}"
            surf = self.font.render(txt, True, self.COLOR_TEXT)
            self.screen.blit(surf, (10, 10))

            # right-aligned scoreboard
            sb = info.get("scoreboard")
            if sb:
                lines = [
                    f"Predator wins: {sb.get('predator_wins', 0)}",
                    f"Prey survived: {sb.get('prey_survived', 0)}",
                ]
                # show counts
                lines.append(f"P: {info.get('num_predators', '?')}  Prey: {info.get('num_prey', '?')}")
                for i, line in enumerate(lines):
                    surf = self.font.render(line, True, self.COLOR_TEXT)
                    rect = surf.get_rect(topright=(self.screen.get_width() - 10, 10 + i * 20))
                    self.screen.blit(surf, rect)

        pygame.display.flip()

    def show_message(self, text: str, duration: float = 1.5):
        """Show a transient message centered in the window."""
        surf = self.font.render(text, True, self.COLOR_TEXT)
        rect = surf.get_rect(center=(self.screen.get_width() // 2, 20))
        # draw semi-transparent overlay
        overlay = Surface(self.screen.get_size(), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 0))
        overlay.blit(surf, rect)
        self.screen.blit(overlay, (0, 0))
        pygame.display.flip()
        # small pause to allow the message to be seen
        pygame.time.delay(int(duration * 1000))

    def close(self):
        pygame.quit()

    # Enhancement: keyboard control could be added later (left as an exercise).
