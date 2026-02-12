"""
replay.py — Visual replay of a trained DQN agent using Pygame.

Ported from racing_replay.cpp.
Usage:
    python replay.py <model_path>
    python replay.py models/model_episode_50.pt

Controls:
    SPACE  — Restart episode
    L      — Toggle LIDAR visualization
    ESC    — Exit
"""

import sys
import math
import pygame
import numpy as np
from PIL import Image as PILImage

from environment import (
    RacingEnv, STATE_SIZE, ACTION_SIZE, CHECKPOINTS, TOTAL_LAPS,
    LIDAR_SHORT_OFFSETS, LIDAR_LONG_OFFSETS,
    LIDAR_SHORT_RANGE, LIDAR_LONG_RANGE,
)
from dqn import DQNAgent

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SCREEN_W = 900
SCREEN_H = 900
FPS = 60

# Colors
COL_BG       = (240, 240, 240)
COL_RED      = (220, 50, 50)
COL_YELLOW   = (220, 200, 50)
COL_GREEN    = (50, 200, 50)
COL_BLUE     = (50, 100, 220)
COL_ORANGE   = (255, 165, 0)
COL_DARK     = (60, 60, 60)
COL_GOLD     = (255, 215, 0)
COL_WHITE    = (255, 255, 255)
COL_BLACK    = (0, 0, 0)


def make_car_surface(size=24):
    """Create a simple car shape (triangle) as a Pygame surface."""
    surf = pygame.Surface((size * 2, size), pygame.SRCALPHA)
    # Draw a simple arrow/triangle pointing right (angle = 0)
    points = [
        (size * 2, size // 2),       # nose
        (0, 0),                       # top-left
        (4, size // 2),               # indent
        (0, size),                    # bottom-left
    ]
    pygame.draw.polygon(surf, (220, 40, 40), points)
    pygame.draw.polygon(surf, (180, 30, 30), points, 2)
    return surf


def load_car_texture(path, scale=0.15):
    """Try to load the car texture from assets, fall back to simple shape."""
    try:
        img = PILImage.open(path).convert("RGBA")
        new_w = int(img.width * scale)
        new_h = int(img.height * scale)
        img = img.resize((new_w, new_h), PILImage.LANCZOS)
        data = img.tobytes()
        surf = pygame.image.fromstring(data, (new_w, new_h), "RGBA").convert_alpha()
        return surf
    except Exception:
        return make_car_surface()


def main():
    if len(sys.argv) < 2:
        print("Usage: python replay.py <model_path>")
        print("Example: python replay.py models/model_episode_50.pt")
        sys.exit(1)

    model_path = sys.argv[1]

    print("=== Racing DQN Replay (Python Port) ===")
    print(f"Loading model: {model_path}")

    # Initialize Pygame
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("Speed Racer - AI Replay")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 18)
    font_big = pygame.font.SysFont("consolas", 28, bold=True)
    font_small = pygame.font.SysFont("consolas", 14)

    # Load environment + track texture
    env = RacingEnv(track_path="../assets/raceTrackFullyWalled.png")

    # Create track surface from the PIL image
    track_img = PILImage.open("../assets/raceTrackFullyWalled.png").convert("RGB")
    track_data = track_img.tobytes()
    track_surface = pygame.image.fromstring(track_data, track_img.size, "RGB").convert()

    # Load car texture
    car_surface = load_car_texture("../assets/racecarTransparent.png", scale=0.15)

    # Load DQN agent
    agent = DQNAgent(STATE_SIZE, ACTION_SIZE)
    try:
        agent.load_model(model_path)
        agent.set_training_mode(False)
        print("Model loaded successfully!\n")
        print("Controls:")
        print("  SPACE - Restart episode")
        print("  L     - Toggle LIDAR visualization")
        print("  ESC   - Exit")
        print("=" * 42)
    except Exception as e:
        print(f"Error loading model: {e}")
        pygame.quit()
        sys.exit(1)

    # State
    state = env.reset()
    show_lidar = True
    current_lap_time = 0.0
    best_lap_time = 999999.0
    lap_times = []

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0  # seconds

        # Event handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    # Restart
                    state = env.reset()
                    current_lap_time = 0.0
                    best_lap_time = 999999.0
                    lap_times = []
                elif event.key == pygame.K_l:
                    show_lidar = not show_lidar

        # Update lap time
        if not env.race_finished:
            current_lap_time += dt

        # AI action
        if not env.race_finished:
            prev_lap = env.current_lap
            q_values = agent.predict(state)
            action = int(np.argmax(q_values))
            state, reward, done, info = env.step(action)

            # Detect lap completion for timing
            if env.current_lap > prev_lap and prev_lap > 0:
                lap_times.append(current_lap_time)
                if current_lap_time < best_lap_time:
                    best_lap_time = current_lap_time
                current_lap_time = 0.0

        # ---- Drawing ----
        screen.fill(COL_BG)
        screen.blit(track_surface, (0, 0))

        # Draw checkpoints
        for i, cp in enumerate(CHECKPOINTS):
            if i == 0:
                color = COL_RED
            else:
                color = COL_YELLOW

            if env.checkpoint_crossed[i]:
                color = COL_GREEN
            if i == env.next_checkpoint:
                color = COL_BLUE

            pygame.draw.line(screen, color,
                             (int(cp[0][0]), int(cp[0][1])),
                             (int(cp[1][0]), int(cp[1][1])), 3)

            # Checkpoint number
            mid_x = (cp[0][0] + cp[1][0]) // 2
            mid_y = (cp[0][1] + cp[1][1]) // 2
            label = font_small.render(str(i), True, color)
            screen.blit(label, (mid_x - 5, mid_y - 8))

        # Draw LIDAR rays
        if show_lidar and not env.race_finished:
            rays = env.get_lidar_rays()
            for start, end, ray_type in rays:
                if ray_type == "short":
                    color = (*COL_ORANGE, 90)  # semi-transparent orange
                    dot_color = COL_ORANGE
                else:
                    color = (*COL_BLUE, 65)  # semi-transparent blue
                    dot_color = COL_BLUE

                # Draw line (Pygame doesn't support alpha on lines easily,
                # so we draw with full color but thin lines)
                pygame.draw.line(screen, dot_color,
                                 (int(start[0]), int(start[1])),
                                 (int(end[0]), int(end[1])), 1)
                pygame.draw.circle(screen, dot_color,
                                   (int(end[0]), int(end[1])), 3)

        # Draw car
        angle_deg = -math.degrees(env.angle)  # Pygame rotation is counter-clockwise
        rotated_car = pygame.transform.rotate(car_surface, angle_deg)
        car_rect = rotated_car.get_rect(center=(int(env.pos_x), int(env.pos_y)))
        screen.blit(rotated_car, car_rect)

        # ---- HUD ----
        hud_y = 10
        texts = [
            ("AI Racing!", COL_RED, font),
            (f"Speed: {abs(env.speed):.0f}", COL_DARK, font),
            (f"Lap: {env.current_lap} / {TOTAL_LAPS}", COL_DARK, font),
            (f"Time: {current_lap_time:.2f}s", COL_DARK, font),
        ]

        if best_lap_time < 999999.0:
            texts.append((f"Best: {best_lap_time:.2f}s", COL_GOLD, font))

        for text, color, f in texts:
            surf = f.render(text, True, color)
            screen.blit(surf, (10, hud_y))
            hud_y += 22

        # Controls hint
        hint = font_small.render(
            "SPACE - Restart | L - Toggle LIDAR | ESC - Exit",
            True, COL_DARK
        )
        screen.blit(hint, (10, SCREEN_H - 25))

        # Race finished overlay
        if env.race_finished and len(lap_times) >= 3:
            overlay = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 180))
            screen.blit(overlay, (0, 0))

            finished_text = font_big.render("RACE FINISHED!", True, COL_GOLD)
            total_time = sum(lap_times[:3])
            time_text = font.render(f"Total Time: {total_time:.2f}s", True, COL_WHITE)
            restart_text = font.render("Press SPACE to restart", True, COL_WHITE)

            screen.blit(finished_text,
                        (SCREEN_W // 2 - finished_text.get_width() // 2,
                         SCREEN_H // 2 - 40))
            screen.blit(time_text,
                        (SCREEN_W // 2 - time_text.get_width() // 2,
                         SCREEN_H // 2))
            screen.blit(restart_text,
                        (SCREEN_W // 2 - restart_text.get_width() // 2,
                         SCREEN_H // 2 + 40))

        pygame.display.flip()

    pygame.quit()
    print("Replay ended.")


if __name__ == "__main__":
    main()
