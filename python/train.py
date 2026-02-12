"""
train.py — Headless DQN training for the racing environment.

Ported from racing_trainer.cpp main().
Usage:
    python train.py [milestone_frequency]

Trains a DQN agent on the racing environment. Periodically saves checkpoints
and runs greedy evaluations to track the best model. Press Ctrl+C to save
and exit gracefully.
"""

import os
import sys
import math
import time
import signal
import csv

from environment import RacingEnv, STATE_SIZE, ACTION_SIZE, TOTAL_LAPS, DT
from dqn import DQNAgent, ReplayBuffer

# ---------------------------------------------------------------------------
# Configuration (matches C++ trainer)
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
REPLAY_BUFFER_SIZE = 50_000
LEARNING_RATE = 0.001
GAMMA = 0.99

EPSILON_START = 1.0
EPSILON_END = 0.005
EPSILON_DECAY = 0.995
WARMUP_EPISODES = 5

TRAIN_EVERY_N_STEPS = 3
MAX_STEPS = 7500

EVAL_EPISODES = 20
MILESTONE_FREQUENCY = 50

# ---------------------------------------------------------------------------
# Graceful exit
# ---------------------------------------------------------------------------
interrupted = False

def _signal_handler(sig, frame):
    global interrupted
    interrupted = True

signal.signal(signal.SIGINT, _signal_handler)


# ---------------------------------------------------------------------------
# Greedy evaluation (epsilon=0)
# ---------------------------------------------------------------------------

def evaluate_greedy(agent, env, num_episodes, max_steps):
    """Run greedy evaluation episodes and return performance metrics."""
    agent.set_training_mode(False)

    total_laps = 0
    total_steps = 0
    finishes = 0
    finish_steps = 0
    total_wall_hits = 0
    total_score = 0.0

    FINISH_BONUS = 100_000.0
    STEP_PENALTY = 1.0
    WALL_HIT_PENALTY = 200.0

    for ep in range(num_episodes):
        state = env.reset()
        ep_steps = 0
        wall_hits = 0

        while ep_steps < max_steps and not env.race_finished:
            q_values = agent.predict(state)
            action = int(q_values.argmax())
            state, reward, done, info = env.step(action)

            # Count wall hits from reward (approximate)
            if reward <= -9.5:  # wall hit gives -10
                wall_hits += 1

            ep_steps += 1
            if done:
                break

        score = 0.0
        if env.race_finished:
            score += FINISH_BONUS
            finishes += 1
            finish_steps += ep_steps
        score -= ep_steps * STEP_PENALTY
        score -= wall_hits * WALL_HIT_PENALTY

        total_score += score
        total_laps += max(0, env.current_lap)
        total_steps += ep_steps
        total_wall_hits += wall_hits

    agent.set_training_mode(True)

    n = max(1, num_episodes)
    return {
        "episodes": num_episodes,
        "finishes": finishes,
        "finish_rate": finishes / n,
        "avg_laps": total_laps / n,
        "avg_steps_all": total_steps / n,
        "avg_steps_finish": (finish_steps / finishes) if finishes > 0 else 0,
        "avg_wall_hits": total_wall_hits / n,
        "avg_score": total_score / n,
    }


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    global interrupted

    milestone_freq = MILESTONE_FREQUENCY
    if len(sys.argv) > 1:
        milestone_freq = int(sys.argv[1])

    print("=== Racing DQN Training (Python Port) ===")
    print(f"Milestone frequency: {milestone_freq} episodes")
    print(f"Batch size: {BATCH_SIZE}")
    print("Press Ctrl+C to save and exit gracefully")
    print("=" * 42)
    print()

    # Create models directory
    os.makedirs("models", exist_ok=True)

    # Initialize
    env = RacingEnv(track_path="../assets/raceTrackFullyWalled.png")
    agent = DQNAgent(STATE_SIZE, ACTION_SIZE, lr=LEARNING_RATE, gamma=GAMMA)
    replay_buffer = ReplayBuffer(REPLAY_BUFFER_SIZE)

    epsilon = EPSILON_START

    # Training statistics
    episode_rewards = []
    episode_lengths = []
    episode_losses = []
    episode_laps = []
    episode_finishes = []

    # Best model tracking
    best_finish_rate = -1.0
    best_time_avg = 1e18
    best_score = -1e18

    lr_dropped_once = False
    lr_dropped_twice = False

    training_start = time.time()

    episode = 0
    while not interrupted:
        episode += 1
        state = env.reset()

        ep_reward = 0.0
        ep_steps = 0
        total_loss = 0.0
        loss_count = 0

        while not env.race_finished and ep_steps < MAX_STEPS and not interrupted:
            action = agent.select_action(state, epsilon)
            next_state, reward, done, info = env.step(action)

            ep_reward += reward
            ep_steps += 1

            replay_buffer.add(state, action, reward, next_state, done)

            # Train the network
            if (episode >= WARMUP_EPISODES and
                replay_buffer.can_sample(BATCH_SIZE) and
                ep_steps % TRAIN_EVERY_N_STEPS == 0):

                batch = replay_buffer.sample(BATCH_SIZE)
                loss = agent.train_batch(*batch, BATCH_SIZE)
                total_loss += loss
                loss_count += 1

            state = next_state
            if done:
                break

        # Epsilon decay
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

        # Record statistics
        avg_loss = total_loss / loss_count if loss_count > 0 else 0.0
        episode_rewards.append(ep_reward)
        episode_lengths.append(ep_steps)
        episode_losses.append(avg_loss)
        episode_laps.append(max(0, env.current_lap))
        episode_finishes.append(1 if env.race_finished else 0)

        # Adaptive LR schedule
        if env.race_finished and not lr_dropped_once:
            agent.set_learning_rate(3e-4)
            lr_dropped_once = True
            print(f"LR schedule: first finish detected. Lowering LR to {agent.get_learning_rate()}")

        if not lr_dropped_twice and len(episode_finishes) >= 20:
            recent_finishes = sum(episode_finishes[-20:])
            if recent_finishes / 20.0 >= 0.50:
                agent.set_learning_rate(1e-4)
                lr_dropped_twice = True
                print(f"LR schedule: finishRate(last20)={recent_finishes/20:.2f}. "
                      f"Lowering LR to {agent.get_learning_rate()}")

        # Console output every 10 episodes
        if episode % 10 == 0:
            window = min(10, len(episode_rewards))
            avg_reward = sum(episode_rewards[-window:]) / window
            elapsed = time.time() - training_start

            print(f"Episode: {episode:>5} | Reward: {ep_reward:>8.2f} | "
                  f"Avg(10): {avg_reward:>8.2f} | Laps: {env.current_lap} | "
                  f"ε: {epsilon:.3f} | Steps: {ep_steps:>5} | "
                  f"LR: {agent.get_learning_rate():.1e} | Time: {elapsed:.0f}s")

        # Milestone: save + evaluate
        if episode % milestone_freq == 0:
            model_path = f"models/model_episode_{episode}.pt"
            agent.save_model(model_path)

            # Save training stats CSV for this window
            stats_path = f"models/training_stats_{episode}.csv"
            start_ep = max(1, episode - milestone_freq + 1)
            with open(stats_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["episode", "reward", "length", "avg_loss", "laps", "finished"])
                for ep_i in range(start_ep, episode + 1):
                    idx = ep_i - 1
                    if 0 <= idx < len(episode_rewards):
                        writer.writerow([
                            ep_i,
                            f"{episode_rewards[idx]:.4f}",
                            episode_lengths[idx],
                            f"{episode_losses[idx]:.6f}",
                            episode_laps[idx],
                            episode_finishes[idx],
                        ])

            # Greedy evaluation
            eval_result = evaluate_greedy(agent, env, EVAL_EPISODES, MAX_STEPS)

            print(f"\n✓ Milestone {episode} saved!")
            print(f"  Model: {model_path}")
            print(f"  Stats: {stats_path}")
            print(f"  Eval (greedy, {EVAL_EPISODES} eps)"
                  f" | finishes={eval_result['finishes']}/{eval_result['episodes']}"
                  f" ({eval_result['finish_rate']*100:.1f}%)"
                  f" | avg_laps={eval_result['avg_laps']:.2f}"
                  f" | avg_steps_finish={eval_result['avg_steps_finish']:.1f}"
                  f" | avg_wall_hits={eval_result['avg_wall_hits']:.2f}"
                  f" | avg_score={eval_result['avg_score']:.1f}")

            # Best model saving
            if best_finish_rate < 0 or eval_result['finishes'] >= int(round(best_finish_rate * EVAL_EPISODES)) + 2:
                best_finish_rate = eval_result['finish_rate']
                agent.save_model("models/best_finish_rate.pt")
                print(f"★ Updated best_finish_rate.pt (finish_rate={best_finish_rate:.3f})")

            if eval_result['finishes'] > 0:
                if best_time_avg >= 1e17 or eval_result['avg_steps_finish'] + 50 < best_time_avg:
                    best_time_avg = eval_result['avg_steps_finish']
                    agent.save_model("models/best_time.pt")
                    print(f"★ Updated best_time.pt (avg_steps_finish={best_time_avg:.1f})")

            if best_score <= -1e17 or eval_result['avg_score'] > best_score + 500:
                best_score = eval_result['avg_score']
                agent.save_model("models/best_score.pt")
                print(f"★ Updated best_score.pt (avg_score={best_score:.1f})")

            print()

    # Graceful exit
    if interrupted:
        print("\n\nInterrupted! Saving final model...")
        agent.save_model("models/model_final.pt")
        print("Final model saved. Safe to exit.")


if __name__ == "__main__":
    main()
