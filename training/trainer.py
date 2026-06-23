"""
Training loop: DQN agent ↔ NOMA environment.
"""

import os
import time
from collections import deque
from typing import Dict, List

import numpy as np

from config.config import SystemConfig, DQNConfig, TrainingConfig
from environment.noma_env import NomaEnv
from agents.dqn_agent import DQNAgent
from utils.visualization import Visualizer


class Trainer:

    def __init__(self, sys_cfg: SystemConfig, dqn_cfg: DQNConfig, train_cfg: TrainingConfig):
        self.sys_cfg   = sys_cfg
        self.dqn_cfg   = dqn_cfg
        self.train_cfg = train_cfg

        os.makedirs(train_cfg.results_dir,    exist_ok=True)
        os.makedirs(train_cfg.checkpoint_dir, exist_ok=True)

        self.env  = NomaEnv(sys_cfg, dqn_cfg, seed=train_cfg.seed)
        self.agent = DQNAgent(
            state_dim = self.env.state_dim,
            n_actions = self.env.n_actions,
            cfg       = dqn_cfg,
            seed      = train_cfg.seed,
        )
        self.viz = Visualizer(train_cfg.results_dir)

        self.metrics: Dict[str, List[float]] = dict(
            reward=[], hsr=[], throughput=[], epsilon=[], loss=[]
        )
        self._recent_r   = deque(maxlen=100)
        self._recent_hsr = deque(maxlen=100)

    # ── Main loop ────────────────────────────────────────────────────

    def train(self) -> Dict[str, List[float]]:
        device = next(self.agent.online.parameters()).device
        n_ep   = self.train_cfg.n_episodes

        print(f"Device : {device}")
        print(f"Actions: {self.env.n_actions}  |  State dim: {self.env.state_dim}")
        print(f"Episodes: {n_ep}  |  Steps/ep: {self.sys_cfg.steps_per_episode}")
        print("-" * 60)

        t0 = time.time()

        for ep in range(1, n_ep + 1):
            self.agent.episode = ep
            state = self.env.reset()
            ep_reward, ep_losses = 0.0, []

            for _ in range(self.sys_cfg.steps_per_episode):
                action = self.agent.select_action(state, training=True)
                next_state, reward, done, info = self.env.step(action)
                self.agent.store(state, action, reward, next_state, done)
                loss = self.agent.learn()
                if loss is not None:
                    ep_losses.append(loss)
                state = next_state
                ep_reward += reward
                if done:
                    break

            # ── Post-episode bookkeeping ──────────────────────────────
            self.agent.decay_epsilon()
            self.agent.anneal_beta(n_ep)

            if ep % self.dqn_cfg.target_update_freq == 0:
                self.agent.sync_target()

            hsr        = info.get("hsr", 0.0)
            throughput = info.get("ep_stats", {}).get("throughput", 0.0) / self.sys_cfg.steps_per_episode
            avg_loss   = float(np.mean(ep_losses)) if ep_losses else 0.0

            self.metrics["reward"].append(ep_reward)
            self.metrics["hsr"].append(hsr)
            self.metrics["throughput"].append(throughput)
            self.metrics["epsilon"].append(self.agent.epsilon)
            self.metrics["loss"].append(avg_loss)

            self._recent_r.append(ep_reward)
            self._recent_hsr.append(hsr)

            # ── Logging ───────────────────────────────────────────────
            if ep % self.train_cfg.log_freq == 0:
                elapsed = time.time() - t0
                print(
                    f"Ep {ep:5d}/{n_ep} | "
                    f"Reward {np.mean(self._recent_r):6.2f} | "
                    f"HSR {np.mean(self._recent_hsr)*100:5.1f}% | "
                    f"eps {self.agent.epsilon:.3f} | "
                    f"Loss {avg_loss:.4f} | "
                    f"{elapsed:5.0f}s"
                )

            # ── Checkpoint ───────────────────────────────────────────
            if ep % self.train_cfg.save_freq == 0:
                path = os.path.join(self.train_cfg.checkpoint_dir, f"dqn_ep{ep:05d}.pt")
                self.agent.save(path)

            # ── Visualise ─────────────────────────────────────────────
            if ep % self.train_cfg.eval_freq == 0:
                self.viz.plot_training(self.metrics)

        # ── Final plots ───────────────────────────────────────────────
        final_hsr = float(np.mean(self._recent_hsr))
        self.viz.plot_training(self.metrics, fname="training_final.png")
        self.viz.plot_convergence(self.metrics)
        self.viz.plot_hsr_comparison(proposed_hsr=final_hsr)

        print("\nTraining complete.")
        print(f"  Final HSR  : {final_hsr*100:.1f}%")
        print(f"  Final Reward: {np.mean(self._recent_r):.2f}")

        return self.metrics
