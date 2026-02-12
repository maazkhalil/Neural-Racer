"""
fine_tune.py — Fine-tune an existing trained model with conservative hyperparameters.

Loads a previously trained model and continues training with:
- Lower learning rate (1e-4) for careful, stable updates
- Lower epsilon start (0.1) to mostly exploit learned behavior
- Lower epsilon floor (0.005) for minimal random exploration

Usage:
    python fine_tune.py                              # defaults to model_episode_560.pt
    python fine_tune.py models/model_episode_580.pt  # specify which model to load
"""

import os
import sys
import time
import signal
import csv

from environment import RacingEnv, STATE_SIZE, ACTION_SIZE, TOTAL_LAPS, DT
from dqn import DQNAgent, ReplayBuffer

# ---------------------------------------------------------------------------
# Fine-tuning config (more conservative than initial training)
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
REPLAY_BUFFER_SIZE = 50_000

LEARNING_RATE = 1e-4       # 10x lower than initial training
GAMMA = 0.99

EPSILON_START = 0.10       # Start with only 10% random actions
EPSILON_END = 0.005
EPSILON_DECAY = 0.998      # Slower decay (was 0.995)

TRAIN_EVERY_N_STEPS = 3
MAX_STEPS = 7500
MILESTONE_FREQUENCY = 10
EVAL_EPISODES = 20

# ---------------------------------------------------------------------------
# Graceful exit
# ---------------------------------------------------------------------------
interrupted = False

def _signal_handler(sig, frame):
    global interrupted
    interrupted = True

signal.signal(signal.SIGINT, _signal_handler)


def evaluate_greedy(agent, env, num_episodes, max_steps):
    """Run greedy evaluation episodes."""
    agent.set_training_mode(False)
    finishes = 0
    finish_steps = 0
    total_laps = 0
    total_steps = 0
    total_wall_hits = 0

    for ep in range(num_episodes):
        state = env.reset()
        ep_steps = 0
        wall_hits = 0

        while ep_steps < max_steps and not env.race_finished:
            q_values = agent.predict(state)
            action = int(q_values.argmax())
            state, reward, done, info = env.step(action)
            if reward <= -9.5:
                wall_hits += 1
            ep_steps += 1
            if done:
                break

        if env.race_finished:
            finishes += 1
            finish_steps += ep_steps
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
        "avg_steps_finish": (finish_steps / finishes) if finishes > 0 else 0,
        "avg_wall_hits": total_wall_hits / n,
    }


def main():
    global interrupted

    # Determine which model to load
    model_path = "models/ft_fastest.pt"
    if len(sys.argv) > 1:
        model_path = sys.argv[1]

    print("=== Racing DQN Fine-Tuning ===")
    print(f"Loading model: {model_path}")
    print(f"Learning rate: {LEARNING_RATE} (conservative)")
    print(f"Epsilon: {EPSILON_START} → {EPSILON_END} (mostly exploiting)")
    print("Press Ctrl+C to save and exit")
    print("=" * 42)

    os.makedirs("models", exist_ok=True)

    env = RacingEnv(track_path="../assets/raceTrackFullyWalled.png")
    agent = DQNAgent(STATE_SIZE, ACTION_SIZE, lr=LEARNING_RATE, gamma=GAMMA)

    # Load the pre-trained model
    agent.load_model(model_path)
    print()

    replay_buffer = ReplayBuffer(REPLAY_BUFFER_SIZE)
    epsilon = EPSILON_START

    episode_rewards = []
    episode_finishes = []
    best_finish_rate = -1.0
    best_time_avg = 1e18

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

            if (replay_buffer.can_sample(BATCH_SIZE) and
                ep_steps % TRAIN_EVERY_N_STEPS == 0):
                batch = replay_buffer.sample(BATCH_SIZE)
                loss = agent.train_batch(*batch, BATCH_SIZE)
                total_loss += loss
                loss_count += 1

            state = next_state
            if done:
                break

        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
        episode_rewards.append(ep_reward)
        episode_finishes.append(1 if env.race_finished else 0)

        if episode % 10 == 0:
            window = min(10, len(episode_rewards))
            avg_reward = sum(episode_rewards[-window:]) / window
            elapsed = time.time() - training_start
            fin_str = "✓ FINISHED" if env.race_finished else ""
            print(f"FT Episode: {episode:>4} | Reward: {ep_reward:>8.2f} | "
                  f"Avg(10): {avg_reward:>8.2f} | Laps: {env.current_lap} | "
                  f"ε: {epsilon:.4f} | Steps: {ep_steps:>5} | "
                  f"Time: {elapsed:.0f}s {fin_str}")

        if episode % MILESTONE_FREQUENCY == 0:
            ft_path = f"models/ft_episode_{episode}.pt"
            agent.save_model(ft_path)

            ev = evaluate_greedy(agent, env, EVAL_EPISODES, MAX_STEPS)
            print(f"\n✓ Fine-tune milestone {episode}")
            print(f"  Eval: finishes={ev['finishes']}/{ev['episodes']}"
                  f" ({ev['finish_rate']*100:.1f}%)"
                  f" | avg_laps={ev['avg_laps']:.2f}"
                  f" | avg_wall_hits={ev['avg_wall_hits']:.1f}")

            if ev['finish_rate'] > best_finish_rate:
                best_finish_rate = ev['finish_rate']
                agent.save_model("models/ft_best.pt")
                print(f"★ New best! ft_best.pt (finish_rate={best_finish_rate:.1%})")

            if ev['finishes'] > 0 and ev['avg_steps_finish'] + 50 < best_time_avg:
                best_time_avg = ev['avg_steps_finish']
                agent.save_model("models/ft_fastest.pt")
                print(f"★ New fastest! ft_fastest.pt (avg_steps={best_time_avg:.0f})")
            print()

    if interrupted:
        print("\n\nInterrupted! Saving final fine-tuned model...")
        agent.save_model("models/ft_final.pt")
        print("Saved. Use: python replay.py models/ft_final.pt")


if __name__ == "__main__":
    main()
