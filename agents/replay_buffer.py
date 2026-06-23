"""
Prioritized Experience Replay (PER) with Sum-Tree for O(log n) sampling.
Section 4.2 in paper — "prioritized sampling".
"""

import numpy as np
from config.config import DQNConfig


class SumTree:
    """Binary sum-tree: leaves store priorities, internal nodes store sums."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float32)
        self._write = 0
        self.size = 0

    def _propagate(self, idx: int, delta: float) -> None:
        parent = (idx - 1) // 2
        self.tree[parent] += delta
        if parent:
            self._propagate(parent, delta)

    def add(self, priority: float) -> int:
        leaf = self._write + self.capacity - 1
        delta = priority - self.tree[leaf]
        self.tree[leaf] = priority
        self._propagate(leaf, delta)
        data_idx = self._write
        self._write = (self._write + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return data_idx

    def update(self, data_idx: int, priority: float) -> None:
        leaf = data_idx + self.capacity - 1
        delta = priority - self.tree[leaf]
        self.tree[leaf] = priority
        self._propagate(leaf, delta)

    def get(self, value: float):
        """Retrieve leaf index and its priority for cumulative-sum value."""
        idx = 0
        while idx < self.capacity - 1:
            left = 2 * idx + 1
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = left + 1
        data_idx = idx - self.capacity + 1
        return data_idx, self.tree[idx]

    @property
    def total(self) -> float:
        return float(self.tree[0])


class PrioritizedReplayBuffer:

    def __init__(self, cfg: DQNConfig, state_dim: int):
        cap = cfg.buffer_capacity
        self.tree  = SumTree(cap)
        self.alpha = cfg.per_alpha
        self.eps   = cfg.per_eps

        # Pre-allocated arrays
        self.states      = np.zeros((cap, state_dim), np.float32)
        self.actions     = np.zeros(cap, np.int64)
        self.rewards     = np.zeros(cap, np.float32)
        self.next_states = np.zeros((cap, state_dim), np.float32)
        self.dones       = np.zeros(cap, np.float32)

    def push(self, state, action, reward, next_state, done) -> None:
        # New experience gets max priority to ensure it is sampled at least once
        max_p = self.tree.tree[self.tree.capacity - 1:].max()
        priority = max(max_p, self.eps)

        idx = self.tree.add(float(priority))
        self.states[idx]      = state
        self.actions[idx]     = action
        self.rewards[idx]     = reward
        self.next_states[idx] = next_state
        self.dones[idx]       = float(done)

    def sample(self, batch_size: int, beta: float) -> dict:
        indices, priorities = [], []
        segment = self.tree.total / batch_size
        for i in range(batch_size):
            s = np.random.uniform(segment * i, segment * (i + 1))
            data_idx, p = self.tree.get(s)
            indices.append(data_idx)
            priorities.append(p)

        indices    = np.array(indices)
        priorities = np.array(priorities, np.float32)

        # Importance-sampling weights
        probs      = priorities / (self.tree.total + 1e-8)
        weights    = (self.tree.size * probs) ** (-beta)
        weights   /= weights.max() + 1e-8

        return dict(
            states      = self.states[indices],
            actions     = self.actions[indices],
            rewards     = self.rewards[indices],
            next_states = self.next_states[indices],
            dones       = self.dones[indices],
            weights     = weights.astype(np.float32),
            indices     = indices,
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        priorities = (np.abs(td_errors) + self.eps) ** self.alpha
        for idx, p in zip(indices, priorities):
            self.tree.update(int(idx), float(p))

    def __len__(self) -> int:
        return self.tree.size
