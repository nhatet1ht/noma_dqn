from dataclasses import dataclass, field
from typing import List
import numpy as np


@dataclass
class SystemConfig:
    # ── Network topology ──────────────────────────────────────────────
    n_bs: int = 19
    inter_site_distance: float = 500.0   # meters
    carrier_freq: float = 3.5e9          # 3.5 GHz
    bandwidth: float = 100e6             # 100 MHz

    # ── Users ─────────────────────────────────────────────────────────
    min_users_per_bs: int = 4
    max_users_per_bs: int = 8

    # ── Channel model (Eq. 2 in paper) ───────────────────────────────
    path_loss_ref_db: float = -30.0      # L0 at d0 (dBm)
    ref_distance: float = 1.0            # d0 (m)
    path_loss_exp: float = 3.5           # β
    noise_power_dbm: float = -104.0      # σ²

    # ── User mobility ─────────────────────────────────────────────────
    v_min_kmh: float = 3.0
    v_max_kmh: float = 120.0

    # ── NOMA power ────────────────────────────────────────────────────
    total_power_dbm: float = 43.0        # 20 W = 43 dBm

    # ── Handover (Eq. 3 in paper) ─────────────────────────────────────
    ho_margin_init_db: float = 3.0
    ho_margin_min_db: float = 0.0
    ho_margin_max_db: float = 6.0
    ho_execution_time: float = 0.05      # 50 ms
    min_ho_interval: float = 0.5         # seconds between HO triggers

    # ── Sequences ─────────────────────────────────────────────────────
    seq_length: int = 64
    n_sequences: int = 8

    # ── Simulation timing ─────────────────────────────────────────────
    dt: float = 0.01                     # 10 ms per step
    steps_per_episode: int = 200         # 2 s per episode

    # ── Derived (read-only) ───────────────────────────────────────────
    @property
    def noise_power_w(self) -> float:
        return 10 ** (self.noise_power_dbm / 10) * 1e-3

    @property
    def total_power_w(self) -> float:
        return 10 ** (self.total_power_dbm / 10) * 1e-3

    @property
    def path_loss_ref_linear(self) -> float:
        return 10 ** (self.path_loss_ref_db / 10) * 1e-3


@dataclass
class DQNConfig:
    # ── Network architecture ──────────────────────────────────────────
    hidden_sizes: List[int] = field(default_factory=lambda: [256, 256, 128])
    dropout_rate: float = 0.2

    # ── Optimisation ──────────────────────────────────────────────────
    learning_rate: float = 1e-3
    batch_size: int = 64
    gamma: float = 0.99

    # ── Exploration (ε-greedy) ────────────────────────────────────────
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay: float = 0.995

    # ── Replay buffer ─────────────────────────────────────────────────
    buffer_capacity: int = 50_000
    min_buffer_size: int = 1_000

    # ── Target network ────────────────────────────────────────────────
    target_update_freq: int = 100        # episodes

    # ── Prioritised Experience Replay ─────────────────────────────────
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_end: float = 1.0
    per_eps: float = 1e-6

    # ── Action space dimensions ───────────────────────────────────────
    n_seq_actions: int = 8               # sequence choices
    n_power_actions: int = 5             # α levels
    n_margin_actions: int = 3            # ΔHO adjustments {-1, 0, +1} dB

    # ── Derived ───────────────────────────────────────────────────────
    @property
    def n_actions(self) -> int:
        return self.n_seq_actions * self.n_power_actions * self.n_margin_actions

    @property
    def state_dim(self) -> int:
        return 7  # [SINR, RSS, velocity, BS_load, interference, QoS, HO_margin]


@dataclass
class TrainingConfig:
    n_episodes: int = 10_000
    eval_freq: int = 100
    save_freq: int = 500
    log_freq: int = 10
    seed: int = 42
    results_dir: str = "results"
    checkpoint_dir: str = "checkpoints"
