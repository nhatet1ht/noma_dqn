"""
3GPP A3 event-based handover manager (Eq. 3 in paper):
  RSRP_target > RSRP_serving + Δ_HO
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from config.config import SystemConfig


@dataclass
class HOStats:
    serving_bs: int = 0
    n_success: int = 0
    n_failure: int = 0
    n_pingpong: int = 0
    last_bs: Optional[int] = None
    time_since_ho: float = 0.0
    # A3 timer state
    in_execution: bool = False
    exec_timer: float = 0.0
    candidate_bs: Optional[int] = None

    @property
    def total(self) -> int:
        return self.n_success + self.n_failure

    @property
    def hsr(self) -> float:
        return self.n_success / self.total if self.total > 0 else 1.0


class HandoverManager:

    def __init__(self, cfg: SystemConfig):
        self.cfg = cfg
        self.stats = HOStats()

    def reset(self, initial_bs: int) -> None:
        self.stats = HOStats(serving_bs=initial_bs)

    # ── A3 condition check ────────────────────────────────────────────

    def _best_candidate(self, rsrp: np.ndarray, ho_margin: float) -> Optional[int]:
        """Return index of BS satisfying A3 with highest RSRP, or None."""
        serving_rsrp = rsrp[self.stats.serving_bs]
        best_bs, best_rsrp = None, -np.inf
        for idx, r in enumerate(rsrp):
            if idx == self.stats.serving_bs:
                continue
            if r > serving_rsrp + ho_margin and r > best_rsrp:
                best_bs, best_rsrp = idx, r
        return best_bs

    # ── Step ──────────────────────────────────────────────────────────

    def step(self, rsrp: np.ndarray, ho_margin: float, dt: float) -> dict:
        """
        Advance handover state machine by dt seconds.
        Returns an event dict with boolean flags.
        """
        event = dict(occurred=False, success=False, failure=False, pingpong=False)
        self.stats.time_since_ho += dt

        # ── Currently executing a handover ────────────────────────────
        if self.stats.in_execution:
            self.stats.exec_timer += dt
            if self.stats.exec_timer >= self.cfg.ho_execution_time:
                cand = self.stats.candidate_bs
                # Success if candidate still has decent signal
                if rsrp[cand] >= rsrp[self.stats.serving_bs] - 3.0:
                    prev = self.stats.serving_bs
                    self.stats.serving_bs = cand
                    self.stats.n_success += 1
                    event.update(occurred=True, success=True)
                    # Ping-pong: back to previous BS too soon
                    if cand == self.stats.last_bs and self.stats.time_since_ho < 1.0:
                        self.stats.n_pingpong += 1
                        event["pingpong"] = True
                    self.stats.last_bs = prev
                    self.stats.time_since_ho = 0.0
                else:
                    self.stats.n_failure += 1
                    event.update(occurred=True, failure=True)

                self.stats.in_execution = False
                self.stats.exec_timer = 0.0
                self.stats.candidate_bs = None
            return event

        # ── Idle: check A3 condition ──────────────────────────────────
        if self.stats.time_since_ho < self.cfg.min_ho_interval:
            return event

        cand = self._best_candidate(rsrp, ho_margin)
        if cand is not None:
            self.stats.in_execution = True
            self.stats.candidate_bs = cand
            self.stats.exec_timer = 0.0

        return event
