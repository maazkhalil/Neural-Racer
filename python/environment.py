"""
environment.py — Racing environment for RL training and replay.

Ported from racing_trainer.cpp and racing_replay.cpp.
Handles: track loading, physics, surface detection, wall collision,
checkpoint/lap system, LIDAR raycasting, state generation, and reward shaping.
"""

import math
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Constants (must match C++ trainer exactly for identical behavior)
# ---------------------------------------------------------------------------
MAX_SPEED = 300.0
ACCELERATION = 150.0
FRICTION = 50.0
TURN_SPEED_BASE = 3.0
TURN_SPEED_FACTOR = 0.3
DT = 1.0 / 60.0  # Fixed timestep (60 FPS simulation)

STATE_SIZE = 23   # 5 base + 13 short LIDAR + 5 long LIDAR
ACTION_SIZE = 7   # 0=fwd, 1=rev, 2=left, 3=right, 4=fwd+left, 5=fwd+right, 6=noop

# LIDAR parameters
LIDAR_SHORT_RANGE = 200.0
LIDAR_LONG_RANGE = 900.0
LIDAR_REFERENCE_DIST = 50.0  # Distance at which danger ≈ 1.0
LIDAR_STEP = 2.0

# Short-range ray angles (relative to heading, radians)
LIDAR_SHORT_OFFSETS = [
    -math.pi / 2,        # -90°
    -5 * math.pi / 12,   # -75°
    -math.pi / 3,        # -60°
    -math.pi / 4,        # -45°
    -math.pi / 6,        # -30°
    -math.pi / 12,       # -15°
    0.0,                  #   0°
    math.pi / 12,         # +15°
    math.pi / 6,          # +30°
    math.pi / 4,          # +45°
    math.pi / 3,          # +60°
    5 * math.pi / 12,     # +75°
    math.pi / 2,          # +90°
]

# Long-range anticipation ray angles
LIDAR_LONG_OFFSETS = [
    -math.pi / 6,   # -30°
    -math.pi / 12,  # -15°
    0.0,             #   0°
    math.pi / 12,    # +15°
    math.pi / 6,     # +30°
]

# Surface pixel colors (RGB)
WALL_COLOR = (15, 15, 15)
TRACK_COLOR = (35, 35, 35)
GRASS_COLOR = (34, 177, 76)

# Starting position
START_POS = (430.0, 92.0)
START_ANGLE = 0.0

# Checkpoint definitions: list of ((x1,y1), (x2,y2))
CHECKPOINTS = [
    ((450, 35),  (450, 150)),
    ((719, 260), (850, 260)),
    ((850, 665), (723, 665)),
    ((523, 482), (625, 517)),
    ((409, 438), (295, 413)),
    ((160, 730), (220, 815)),
    ((138, 600), (49, 600)),
    ((138, 205), (49, 205)),
]

TOTAL_LAPS = 3


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _is_wall(r, g, b):
    return r == 15 and g == 15 and b == 15

def _is_track(r, g, b):
    return r == 35 and g == 35 and b == 35

def _is_grass(r, g, b):
    return r == 34 and g == 177 and b == 76

def _get_friction(r, g, b):
    if _is_wall(r, g, b):
        return 999.0
    if _is_grass(r, g, b):
        return 3.0
    return 1.0  # track or anything else


def _line_segments_intersect(x1, y1, x2, y2, x3, y3, x4, y4):
    """Check if line segment (x1,y1)-(x2,y2) crosses segment (x3,y3)-(x4,y4)."""
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 0.001:
        return False
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
    return 0 <= t <= 1 and 0 <= u <= 1


def _dist(x1, y1, x2, y2):
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


# ---------------------------------------------------------------------------
# Racing Environment
# ---------------------------------------------------------------------------

class RacingEnv:
    """
    2D top-down racing environment with pixel-based track, LIDAR perception,
    checkpoint/lap system, and shaped rewards.
    """

    def __init__(self, track_path="assets/raceTrackFullyWalled.png"):
        # Load track image as numpy array for fast pixel access
        img = Image.open(track_path).convert("RGB")
        self.track_pixels = np.array(img)  # shape: (H, W, 3)
        self.track_h, self.track_w = self.track_pixels.shape[:2]

        # Precompute wall mask for fast LIDAR (True where wall)
        r = self.track_pixels[:, :, 0]
        g = self.track_pixels[:, :, 1]
        b = self.track_pixels[:, :, 2]
        self.wall_mask = (r == 15) & (g == 15) & (b == 15)

        self.reset()

    def reset(self):
        """Reset car to starting position and clear race state."""
        # Car state
        self.pos_x, self.pos_y = START_POS
        self.angle = START_ANGLE
        self.speed = 0.0
        self.vel_x = 0.0
        self.vel_y = 0.0

        # Race state
        self.current_lap = -1  # -1 = haven't crossed start yet
        self.next_checkpoint = 0
        self.race_finished = False
        self.checkpoint_crossed = [False] * len(CHECKPOINTS)

        # Step tracking
        self.episode_steps = 0
        self.episode_reward = 0.0

        # Stuck detection
        self.stuck_counter = 0
        self.last_check_pos = (self.pos_x, self.pos_y)

        # Idle detection
        self.idle_counter = 0

        return self._get_state()

    # ------------------------------------------------------------------
    # Core step
    # ------------------------------------------------------------------

    def step(self, action):
        """
        Execute one action. Returns (next_state, reward, done, info).
        Action mapping:
          0=forward, 1=reverse, 2=left, 3=right,
          4=forward+left, 5=forward+right, 6=no-op
        """
        prev_x, prev_y = self.pos_x, self.pos_y

        # ---- Stuck detection (every 75 steps) ----
        if self.episode_steps > 0 and self.episode_steps % 75 == 0:
            dist_moved = _dist(self.pos_x, self.pos_y,
                               self.last_check_pos[0], self.last_check_pos[1])
            if dist_moved < 30.0:
                self.stuck_counter += 1
                if self.stuck_counter >= 3:
                    self.episode_reward -= 50.0
                    return self._get_state(), -50.0, True, {"reason": "stuck"}
            else:
                self.stuck_counter = 0
            self.last_check_pos = (self.pos_x, self.pos_y)

        # ---- Decode action ----
        accel_input = 0.0
        steer_input = 0.0
        if action == 0:
            accel_input = 1.0
        elif action == 1:
            accel_input = -0.4
        elif action == 2:
            steer_input = -1.0
        elif action == 3:
            steer_input = 1.0
        elif action == 4:
            accel_input = 1.0; steer_input = -1.0
        elif action == 5:
            accel_input = 1.0; steer_input = 1.0
        # action 6 = no-op

        # ---- Surface detection ----
        px = int(self.pos_x)
        py = int(self.pos_y)
        surface_friction = 1.0
        if 0 <= px < self.track_w and 0 <= py < self.track_h:
            r, g, b = self.track_pixels[py, px]
            surface_friction = _get_friction(int(r), int(g), int(b))

        # ---- Physics (match C++ exactly) ----
        self.speed += accel_input * ACCELERATION * DT

        friction_to_apply = FRICTION
        if accel_input == 0.0:
            friction_to_apply = FRICTION * surface_friction

        if self.speed > 0:
            self.speed -= friction_to_apply * DT
            if self.speed < 0:
                self.speed = 0
        elif self.speed < 0:
            self.speed += friction_to_apply * DT
            if self.speed > 0:
                self.speed = 0

        max_speed_surface = MAX_SPEED
        if surface_friction > 2.0:
            max_speed_surface = MAX_SPEED * 0.5

        self.speed = max(-max_speed_surface * 0.5,
                         min(max_speed_surface, self.speed))

        # Steering
        speed_factor = 1.0 / (1.0 + abs(self.speed) / MAX_SPEED * TURN_SPEED_FACTOR)
        turn_rate = TURN_SPEED_BASE * speed_factor
        if abs(self.speed) > 1.0:
            direction = 1.0 if self.speed > 0 else -1.0
            self.angle += steer_input * turn_rate * DT * direction

        # Velocity + position
        self.vel_x = math.cos(self.angle) * self.speed
        self.vel_y = math.sin(self.angle) * self.speed
        self.pos_x += self.vel_x * DT
        self.pos_y += self.vel_y * DT

        # ---- Wall collision ----
        hit_wall = False
        px2 = int(self.pos_x)
        py2 = int(self.pos_y)
        if 0 <= px2 < self.track_w and 0 <= py2 < self.track_h:
            r2, g2, b2 = self.track_pixels[py2, px2]
            if _is_wall(int(r2), int(g2), int(b2)):
                hit_wall = True
                self.pos_x, self.pos_y = prev_x, prev_y
                self.speed *= -0.3
        else:
            hit_wall = True
            self.pos_x, self.pos_y = prev_x, prev_y
            self.speed *= -0.3

        # ---- Reward calculation ----
        reward = 0.0

        # Progress toward next checkpoint
        dist_to_cp = self._dist_to_checkpoint(self.next_checkpoint,
                                               self.pos_x, self.pos_y)
        prev_dist_to_cp = self._dist_to_checkpoint(self.next_checkpoint,
                                                    prev_x, prev_y)
        progress = prev_dist_to_cp - dist_to_cp
        reward += progress * 0.1

        # Speed bonus (only when making progress)
        if progress > 0.0:
            reward += abs(self.speed) * DT * 0.0075

        # Penalties
        if hit_wall:
            reward -= 10.0
        if surface_friction > 2.0:
            reward -= 2.0 * DT
        reward -= 0.005  # time penalty

        # Idle penalty
        if abs(self.speed) < 8.0 and progress <= 0.0:
            self.idle_counter += 1
            if self.idle_counter > 30:
                reward -= 0.02
        else:
            self.idle_counter = 0

        # ---- Checkpoint / lap logic ----
        cp = CHECKPOINTS[self.next_checkpoint]
        crossed = _line_segments_intersect(
            prev_x, prev_y, self.pos_x, self.pos_y,
            cp[0][0], cp[0][1], cp[1][0], cp[1][1]
        )

        if crossed:
            if self.next_checkpoint == 0:
                if self.current_lap > 0:
                    all_crossed = all(self.checkpoint_crossed[i]
                                      for i in range(1, len(CHECKPOINTS)))
                    if all_crossed:
                        self.checkpoint_crossed[0] = True
                        reward += 50.0   # checkpoint bonus
                        self.current_lap += 1
                        reward += 200.0  # lap bonus

                        self.checkpoint_crossed = [False] * len(CHECKPOINTS)
                        self.next_checkpoint = 1

                        if self.current_lap >= TOTAL_LAPS:
                            self.race_finished = True
                            reward += 500.0  # finish bonus
                else:
                    # First crossing of start line → begin lap 1
                    self.current_lap = 1
                    self.checkpoint_crossed[0] = False
                    self.next_checkpoint = 1
            else:
                if self.current_lap > 0 and self.next_checkpoint != 0:
                    self.checkpoint_crossed[self.next_checkpoint] = True
                    reward += 50.0  # checkpoint bonus
                    self.next_checkpoint = (self.next_checkpoint + 1) % len(CHECKPOINTS)

        # Penalty for crossing finish line in wrong order
        if self.next_checkpoint != 0:
            fl = CHECKPOINTS[0]
            if _line_segments_intersect(prev_x, prev_y, self.pos_x, self.pos_y,
                                        fl[0][0], fl[0][1], fl[1][0], fl[1][1]):
                reward -= 10.0

        self.episode_steps += 1
        self.episode_reward += reward

        done = self.race_finished or self.episode_steps >= 7500
        state = self._get_state()

        info = {
            "lap": self.current_lap,
            "speed": self.speed,
            "steps": self.episode_steps,
            "finished": self.race_finished,
        }

        return state, reward, done, info

    # ------------------------------------------------------------------
    # LIDAR + State
    # ------------------------------------------------------------------

    def _cast_ray(self, angle, max_distance):
        """Cast a single ray and return the distance to the nearest wall."""
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        dist = 0.0
        while dist < max_distance:
            cx = self.pos_x + cos_a * dist
            cy = self.pos_y + sin_a * dist
            ix, iy = int(cx), int(cy)
            if ix < 0 or ix >= self.track_w or iy < 0 or iy >= self.track_h:
                return dist
            if self.wall_mask[iy, ix]:
                return dist
            dist += LIDAR_STEP
        return max_distance

    def _get_state(self):
        """Build 23-dimensional state vector."""
        state = []

        # 1. Normalized speed
        state.append(self.speed / MAX_SPEED)
        # 2-3. Heading as sin/cos
        state.append(math.sin(self.angle))
        state.append(math.cos(self.angle))
        # 4-5. Normalized position
        state.append(self.pos_x / self.track_w)
        state.append(self.pos_y / self.track_h)

        # 6-18. Short-range LIDAR (danger values)
        for offset in LIDAR_SHORT_OFFSETS:
            d = self._cast_ray(self.angle + offset, LIDAR_SHORT_RANGE)
            danger = 1.0 / ((d / LIDAR_REFERENCE_DIST) + 0.1)
            state.append(min(1.0, danger))

        # 19-23. Long-range anticipation LIDAR (distance values)
        for offset in LIDAR_LONG_OFFSETS:
            d = self._cast_ray(self.angle + offset, LIDAR_LONG_RANGE)
            norm = max(0.0, min(1.0, d / LIDAR_LONG_RANGE))
            state.append(norm)

        return state

    def _dist_to_checkpoint(self, cp_index, x, y):
        """Distance from (x,y) to the midpoint of a checkpoint line."""
        cp = CHECKPOINTS[cp_index]
        mid_x = (cp[0][0] + cp[1][0]) * 0.5
        mid_y = (cp[0][1] + cp[1][1]) * 0.5
        return _dist(x, y, mid_x, mid_y)

    # ------------------------------------------------------------------
    # For replay: get ray endpoints for visualization
    # ------------------------------------------------------------------

    def get_lidar_rays(self):
        """Return lists of (start, end, color_type) for LIDAR visualization."""
        rays = []

        # Short-range (orange)
        for offset in LIDAR_SHORT_OFFSETS:
            ray_angle = self.angle + offset
            d = self._cast_ray(ray_angle, LIDAR_SHORT_RANGE)
            end_x = self.pos_x + math.cos(ray_angle) * d
            end_y = self.pos_y + math.sin(ray_angle) * d
            rays.append(((self.pos_x, self.pos_y), (end_x, end_y), "short"))

        # Long-range (blue)
        for offset in LIDAR_LONG_OFFSETS:
            ray_angle = self.angle + offset
            d = self._cast_ray(ray_angle, LIDAR_LONG_RANGE)
            end_x = self.pos_x + math.cos(ray_angle) * d
            end_y = self.pos_y + math.sin(ray_angle) * d
            rays.append(((self.pos_x, self.pos_y), (end_x, end_y), "long"))

        return rays
