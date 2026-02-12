"""
dqn.py — Deep Q-Network agent with replay buffer.

Ported from dqn.h and replay_buffer.h.
Architecture: Double DQN with soft target updates, Adam optimizer, MSE loss.
Network: 3-layer MLP (state_size → 64 → 64 → action_size).
"""

import random
import math
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


# ---------------------------------------------------------------------------
# DQN Network
# ---------------------------------------------------------------------------

class DQNNet(nn.Module):
    """Simple MLP policy network: state → Q-values for each action."""

    def __init__(self, state_size, action_size):
        super().__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


# ---------------------------------------------------------------------------
# Replay Buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """Fixed-size circular experience replay buffer with random sampling."""

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)

    def can_sample(self, batch_size):
        return len(self.buffer) >= batch_size


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------

class DQNAgent:
    """
    Double DQN agent with soft target updates.

    - Policy net selects actions and is trained.
    - Target net provides stable Q-value targets.
    - Soft update: θ' ← τθ + (1-τ)θ'  each training step.
    """

    def __init__(self, state_size, action_size, lr=0.001, gamma=0.99, device=None):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.current_lr = lr

        # Use CPU (matching C++ version behavior)
        self.device = device or torch.device("cpu")

        # Networks
        self.policy_net = DQNNet(state_size, action_size).to(self.device)
        self.target_net = DQNNet(state_size, action_size).to(self.device)
        self._copy_weights()
        self.target_net.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

    def _copy_weights(self):
        """Hard copy policy → target."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def soft_update_target(self, tau=0.005):
        """Gradually blend target network toward policy network."""
        for target_param, policy_param in zip(self.target_net.parameters(),
                                               self.policy_net.parameters()):
            target_param.data.copy_(
                tau * policy_param.data + (1.0 - tau) * target_param.data
            )

    def set_learning_rate(self, new_lr):
        """Change learning rate during training."""
        self.current_lr = new_lr
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = new_lr

    def get_learning_rate(self):
        return self.current_lr

    def predict(self, state):
        """Get Q-values for a single state (no gradient)."""
        with torch.no_grad():
            state_t = torch.tensor([state], dtype=torch.float32, device=self.device)
            q_values = self.policy_net(state_t)
            return q_values.cpu().numpy()[0]

    def select_action(self, state, epsilon):
        """Epsilon-greedy action selection."""
        if random.random() < epsilon:
            return random.randint(0, self.action_size - 1)
        q_values = self.predict(state)
        return int(np.argmax(q_values))

    def train_batch(self, states, actions, rewards, next_states, dones, batch_size):
        """
        Train on a batch of experiences. Returns the loss value.
        Uses Double DQN: policy net selects actions, target net evaluates them.
        """
        states_t = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.tensor(next_states, dtype=torch.float32, device=self.device)
        dones_t = torch.tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        # Current Q(s, a)
        current_q = self.policy_net(states_t).gather(1, actions_t)

        # Double DQN target:
        #   action selection with policy net, evaluation with target net
        with torch.no_grad():
            next_q_policy = self.policy_net(next_states_t)
            next_actions = next_q_policy.argmax(dim=1, keepdim=True)  # [B, 1]

            next_q_target = self.target_net(next_states_t)
            next_q = next_q_target.gather(1, next_actions)  # [B, 1]

        target_q = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        # MSE loss
        loss = nn.functional.mse_loss(current_q, target_q)

        # Backprop with gradient clipping
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        # Soft update target network
        self.soft_update_target(tau=0.005)

        return loss.item()

    def set_training_mode(self, training):
        if training:
            self.policy_net.train()
        else:
            self.policy_net.eval()

    def save_model(self, path):
        """Save policy network weights."""
        torch.save(self.policy_net.state_dict(), path)
        print(f"Model saved to {path}")

    def load_model(self, path):
        """Load policy network weights and sync target."""
        self.policy_net.load_state_dict(torch.load(path, weights_only=True))
        self._copy_weights()
        print(f"Model loaded from {path}")
