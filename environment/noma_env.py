"""
NOMA 5G environment — Gym-compatible interface.

State  (7-dim): [SINR_dB, RSS_dBm, velocity_kmh, bs_load, inter_dBm, qos, ho_margin]
Action (flat):  seq_idx × power_idx × margin_idx  →  120 discrete actions
Reward:         weighted sum of throughput, interference, handover outcomes, QoS, energy
"""

from typing import Tuple, Dict, Optional
import numpy as np
from config.config import SystemConfig, DQNConfig
from environment.channel import ChannelModel
from environment.handover import HandoverManager
from environment.sequences import SequenceGenerator


# Discrete action tables
_POWER_LEVELS    = np.array([0.1, 0.2, 0.3, 0.4, 0.5])   # α_i for tracking user
_MARGIN_DELTA_DB = np.array([-1.0, 0.0, 1.0])              # Δ_HO adjustments

# Reward weights
_W = dict(throughput=0.35, interference=0.25,
          ho=0.20, qos=0.15, energy=0.05)

# State normalisation bounds [low, high] for each of the 7 features
_STATE_LOW  = np.array([-20.0, -130.0,  0.0, 0.0, -130.0, 0.0, 0.0], np.float32)
_STATE_HIGH = np.array([ 40.0,  -50.0, 120.0, 8.0,  -50.0, 1.0, 6.0], np.float32)


class NomaEnv:

    def __init__(self, sys_cfg: SystemConfig, dqn_cfg: DQNConfig, seed: int = 42):
        self.sys_cfg = sys_cfg
        self.dqn_cfg = dqn_cfg
        self.rng = np.random.default_rng(seed)

        self.seq_gen  = SequenceGenerator(sys_cfg)
        self.channel  = ChannelModel(sys_cfg, self.rng)
        self.ho_mgr   = HandoverManager(sys_cfg)
        self.bs_pos   = self._hex_grid()          # (19, 2) metres

        # Episode state (initialised in reset)
        self._pos: Optional[np.ndarray] = None
        self._dir: Optional[np.ndarray] = None
        self._vel_kmh: float = 0.0
        self._ho_margin: float = sys_cfg.ho_margin_init_db
        self._step: int = 0
        self._ep_stats: dict = {}

        # Action space dimensions
        self._n_s = dqn_cfg.n_seq_actions
        self._n_p = dqn_cfg.n_power_actions
        self._n_m = dqn_cfg.n_margin_actions

    # ── Hexagonal grid ────────────────────────────────────────────────

    def _hex_grid(self) -> np.ndarray:
        """19-cell hexagonal layout using axial coordinates."""
        d = self.sys_cfg.inter_site_distance
        coords = [
            (0,0),
            (1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1),
            (2,0),(1,1),(0,2),(-1,2),(-2,2),(-2,1),
            (-2,0),(-1,-1),(0,-2),(1,-2),(2,-2),(2,-1),
        ]
        pos = []
        for q, r in coords:
            x = d * 1.5 * q
            y = d * (np.sqrt(3) / 2 * q + np.sqrt(3) * r)
            pos.append([x, y])
        return np.array(pos, dtype=np.float64)

    # ── Action codec ──────────────────────────────────────────────────

    def decode(self, action: int) -> Tuple[int, int, int]:
        m = action % self._n_m
        p = (action // self._n_m) % self._n_p
        s = action // (self._n_p * self._n_m)
        return s, p, m

    # ── Helpers ───────────────────────────────────────────────────────

    def _distances(self) -> np.ndarray:
        return np.linalg.norm(self.bs_pos - self._pos, axis=1)

    def _normalise_state(self, raw: np.ndarray) -> np.ndarray:
        clipped = np.clip(raw, _STATE_LOW, _STATE_HIGH)
        return (clipped - _STATE_LOW) / (_STATE_HIGH - _STATE_LOW + 1e-8)

    def _inter_cell_interference(self, h_all: np.ndarray, serving: int) -> float:
        """Simplified inter-cell interference from the 6 nearest neighbour BSs."""
        mask = np.ones(self.sys_cfg.n_bs, bool)
        mask[serving] = False
        h_neigh = h_all[mask][:6]
        alpha_rand = self.rng.uniform(0.3, 0.7, len(h_neigh))
        # sequence cross-correlation reduces interference
        corr = np.array([
            self.seq_gen.cross_correlation(0, i % self._n_s) ** 2
            for i in range(len(h_neigh))
        ], dtype=np.float64)
        return float(np.sum(np.abs(h_neigh)**2 * alpha_rand
                            * self.sys_cfg.total_power_w * corr * 0.1))

    # ── Reward ────────────────────────────────────────────────────────

    def _reward(
        self, rate: float, interference: float,
        ho_event: dict, energy: float,
        target_rate: float = 100.0, qos_min: float = 10.0,
    ) -> Tuple[float, dict]:
        r_tp   = min(rate / target_rate, 1.0)
        inter_dbm = 10.0 * np.log10(max(interference, 1e-30)) + 30.0
        r_int  = max(0.0, 1.0 - (inter_dbm + 130.0) / 80.0)
        r_ho   = (-1.0 if ho_event["failure"]
                  else -0.5 if ho_event["pingpong"]
                  else  0.2 if ho_event["success"]
                  else  0.0)
        r_qos  = 1.0 if rate >= qos_min else rate / qos_min
        r_en   = max(0.0, 1.0 - energy / self.sys_cfg.total_power_w)

        total = (_W["throughput"]   * r_tp
               + _W["interference"] * r_int
               + _W["ho"]           * r_ho
               + _W["qos"]          * r_qos
               - _W["energy"]       * r_en)
        return total, dict(r_tp=r_tp, r_int=r_int, r_ho=r_ho, r_qos=r_qos, r_en=r_en)

    # ── Gym interface ─────────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        # Random start position within half the coverage radius
        radius = self.sys_cfg.inter_site_distance * self.rng.uniform(0.1, 1.5)
        angle  = self.rng.uniform(0, 2 * np.pi)
        self._pos = np.array([radius * np.cos(angle), radius * np.sin(angle)])

        # Random direction and speed
        da = self.rng.uniform(0, 2 * np.pi)
        self._dir = np.array([np.cos(da), np.sin(da)])
        self._vel_kmh = self.rng.uniform(self.sys_cfg.v_min_kmh, self.sys_cfg.v_max_kmh)
        self._ho_margin = self.sys_cfg.ho_margin_init_db
        self._step = 0
        self._ep_stats = dict(reward=0.0, throughput=0.0, n_ho=0, n_fail=0)

        # Nearest BS as initial serving cell
        dists = self._distances()
        self.ho_mgr.reset(int(np.argmin(dists)))

        return self._observe(dists)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        seq_idx, pow_idx, mar_idx = self.decode(action)

        # ── Apply action ──────────────────────────────────────────────
        seq = self.seq_gen.get(seq_idx)
        alpha_i = float(_POWER_LEVELS[pow_idx])
        self._ho_margin = float(np.clip(
            self._ho_margin + _MARGIN_DELTA_DB[mar_idx],
            self.sys_cfg.ho_margin_min_db,
            self.sys_cfg.ho_margin_max_db,
        ))

        # ── Move user ─────────────────────────────────────────────────
        v_ms = self._vel_kmh / 3.6
        self._pos = self._pos + self._dir * v_ms * self.sys_cfg.dt
        if self.rng.random() < 0.05:           # random direction change 5%/step
            da = self.rng.uniform(0, 2 * np.pi)
            self._dir = np.array([np.cos(da), np.sin(da)])
        # Wrap inside coverage area
        coverage = self.sys_cfg.inter_site_distance * 2.5
        if np.linalg.norm(self._pos) > coverage:
            self._pos = -self._pos * 0.7

        # ── Channel ───────────────────────────────────────────────────
        dists   = self._distances()
        ch      = self.channel.compute(dists)
        serving = self.ho_mgr.stats.serving_bs
        h_serv  = ch.h[serving]

        # Intra-cell: one other user with remaining power
        alpha_other = np.array([max(0.0, 0.9 - alpha_i)])

        # Inter-cell: 3 nearest neighbours
        mask = np.ones(self.sys_cfg.n_bs, bool); mask[serving] = False
        h_inter = ch.h[mask][:3]
        p_inter = np.ones(3) * 0.4 * self.sys_cfg.total_power_w

        interference = self._inter_cell_interference(ch.h, serving)
        sinr_lin  = self.channel.sinr(h_serv, alpha_i, alpha_other,
                                       h_inter, p_inter, seq)
        rate      = self.channel.rate_mbps(sinr_lin)
        energy    = alpha_i * self.sys_cfg.total_power_w

        # ── Handover ──────────────────────────────────────────────────
        ho_raw = self.ho_mgr.step(ch.rsrp_dbm, self._ho_margin, self.sys_cfg.dt)
        ho_event = dict(
            success  = ho_raw.get("success",  False),
            failure  = ho_raw.get("failure",  False),
            pingpong = ho_raw.get("pingpong", False),
        )

        # ── Reward ────────────────────────────────────────────────────
        reward, rew_info = self._reward(rate, interference, ho_event, energy)

        # ── Stats ─────────────────────────────────────────────────────
        self._step += 1
        self._ep_stats["reward"]     += reward
        self._ep_stats["throughput"] += rate
        if ho_raw.get("occurred", False):
            self._ep_stats["n_ho"] += 1
        if ho_event["failure"]:
            self._ep_stats["n_fail"] += 1

        done = self._step >= self.sys_cfg.steps_per_episode

        info = dict(
            rate_mbps  = rate,
            sinr_db    = 10.0 * np.log10(max(sinr_lin, 1e-10)),
            serving_bs = self.ho_mgr.stats.serving_bs,
            ho_margin  = self._ho_margin,
            **rew_info,
        )
        if done:
            info["ep_stats"] = self._ep_stats
            info["hsr"]      = self.ho_mgr.stats.hsr

        return self._observe(dists), reward, done, info

    def _observe(self, dists: np.ndarray) -> np.ndarray:
        """Build and normalise the 7-dim state vector."""
        ch      = self.channel.compute(dists)
        serving = self.ho_mgr.stats.serving_bs
        h_serv  = ch.h[serving]
        seq     = self.seq_gen.get(0)
        alpha   = 0.3

        mask = np.ones(self.sys_cfg.n_bs, bool); mask[serving] = False
        h_inter = ch.h[mask][:3]
        p_inter = np.ones(3) * 0.4 * self.sys_cfg.total_power_w

        sinr = self.channel.sinr(h_serv, alpha, np.array([0.4]),
                                  h_inter, p_inter, seq)
        rate = self.channel.rate_mbps(sinr)
        inter = self._inter_cell_interference(ch.h, serving)

        sinr_db   = 10.0 * np.log10(max(sinr, 1e-10))
        rss_dbm   = float(ch.rsrp_dbm[serving])
        bs_load   = float(self.rng.integers(self.sys_cfg.min_users_per_bs,
                                             self.sys_cfg.max_users_per_bs + 1))
        inter_dbm = 10.0 * np.log10(max(inter, 1e-30)) + 30.0
        qos       = min(rate / 100.0, 1.0)

        raw = np.array([sinr_db, rss_dbm, self._vel_kmh,
                        bs_load, inter_dbm, qos, self._ho_margin], np.float32)
        return self._normalise_state(raw)

    # ── Properties ────────────────────────────────────────────────────

    @property
    def state_dim(self) -> int:
        return 7

    @property
    def n_actions(self) -> int:
        return self.dqn_cfg.n_actions
