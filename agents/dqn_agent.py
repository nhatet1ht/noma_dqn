"""
DQN agent with:
  - Online + Target network (hard copy every target_update_freq episodes)
  - Prioritized Experience Replay
  - ε-greedy exploration with exponential decay
  - Gradient clipping for training stability
"""

from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config.config import DQNConfig
from agents.networks import DQNNetwork
from agents.replay_buffer import PrioritizedReplayBuffer


class DQNAgent:

    def __init__(self, state_dim: int, n_actions: int, cfg: DQNConfig, seed: int = 42):
        self.cfg       = cfg
        self.n_actions = n_actions
        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        torch.manual_seed(seed)
        np.random.seed(seed)

        # Online & target networks (Section 4.2)
        self.online = DQNNetwork(state_dim, n_actions, cfg).to(self.device)
        self.target = DQNNetwork(state_dim, n_actions, cfg).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = optim.Adam(self.online.parameters(), lr=cfg.learning_rate)
        self.memory    = PrioritizedReplayBuffer(cfg, state_dim)

        # Training counters
        self.epsilon   = cfg.eps_start
        self.beta      = cfg.per_beta_start
        self.episode   = 0
        self.t_steps   = 0

    # ── Action selection (ε-greedy) ───────────────────────────────────

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        if training and np.random.random() < self.epsilon:
            return int(np.random.randint(self.n_actions))
        self.online.eval()
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q = self.online(s)
        self.online.train()
        return int(q.argmax(1).item())

    # ── Memory ────────────────────────────────────────────────────────

    def store(self, state, action, reward, next_state, done) -> None:
        self.memory.push(state, action, reward, next_state, done)

    # ── Learning step (Bellman update) ────────────────────────────────

    def learn(self) -> Optional[float]:
        if len(self.memory) < self.cfg.min_buffer_size:
            return None

        batch = self.memory.sample(self.cfg.batch_size, self.beta)

        s  = torch.FloatTensor(batch["states"]).to(self.device)
        a  = torch.LongTensor(batch["actions"]).to(self.device)
        r  = torch.FloatTensor(batch["rewards"]).to(self.device)
        ns = torch.FloatTensor(batch["next_states"]).to(self.device)
        d  = torch.FloatTensor(batch["dones"]).to(self.device)
        w  = torch.FloatTensor(batch["weights"]).to(self.device)

        # Q(s,a) from online network
        q_curr = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)

        # TD target: r + γ * max_a' Q_target(s', a')
        with torch.no_grad():
            q_next  = self.target(ns).max(1)[0]
            q_tgt   = r + self.cfg.gamma * q_next * (1.0 - d)

        # Weighted MSE loss (IS correction from PER)
        td_err = (q_tgt - q_curr).detach().cpu().numpy()
        loss   = (w * (q_curr - q_tgt) ** 2).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.memory.update_priorities(batch["indices"], td_err)
        self.t_steps += 1
        return float(loss.item())

    # ── Scheduled updates ─────────────────────────────────────────────

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.cfg.eps_end, self.epsilon * self.cfg.eps_decay)

    def anneal_beta(self, n_episodes: int) -> None:
        frac = min(self.episode / max(n_episodes, 1), 1.0)
        self.beta = self.cfg.per_beta_start + frac * (
            self.cfg.per_beta_end - self.cfg.per_beta_start
        )

    def sync_target(self) -> None:
        """Hard copy online → target."""
        self.target.load_state_dict(self.online.state_dict())

    # ── Checkpointing ─────────────────────────────────────────────────

    def save(self, path: str) -> None:
        torch.save(dict(
            online   = self.online.state_dict(),
            target   = self.target.state_dict(),
            optim    = self.optimizer.state_dict(),
            epsilon  = self.epsilon,
            beta     = self.beta,
            episode  = self.episode,
            t_steps  = self.t_steps,
        ), path)

    def load(self, path: str) -> None:
        ck = torch.load(path, map_location=self.device)
        self.online.load_state_dict(ck["online"])
        self.target.load_state_dict(ck["target"])
        self.optimizer.load_state_dict(ck["optim"])
        self.epsilon = ck["epsilon"]
        self.beta    = ck["beta"]
        self.episode = ck["episode"]
        self.t_steps = ck["t_steps"]
