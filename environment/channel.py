"""
Composite fading channel: large-scale path loss + small-scale Rayleigh fading.
h_{i,j} = sqrt(L0 * (d/d0)^{-β}) * g_{i,j},  g ~ CN(0,1)   (Eq. 2)
"""

from dataclasses import dataclass
import numpy as np
from config.config import SystemConfig


@dataclass
class ChannelState:
    h: np.ndarray        # complex channel gains  (n_bs,)
    path_loss: np.ndarray  # linear path gain      (n_bs,)
    rsrp_dbm: np.ndarray   # RSRP per BS in dBm   (n_bs,)
    distances: np.ndarray  # metres to each BS     (n_bs,)


class ChannelModel:

    def __init__(self, cfg: SystemConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng

    # ── Path loss  ────────────────────────────────────────────────────

    def _path_loss(self, distances: np.ndarray) -> np.ndarray:
        """Linear path gain: L0 * (d/d0)^{-β}."""
        d = np.maximum(distances, self.cfg.ref_distance)
        return self.cfg.path_loss_ref_linear * (d / self.cfg.ref_distance) ** (-self.cfg.path_loss_exp)

    # ── Rayleigh fading ───────────────────────────────────────────────

    def _rayleigh(self, n: int) -> np.ndarray:
        """g ~ CN(0,1): complex Gaussian fading coefficients."""
        return (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n)) / np.sqrt(2)

    # ── Full channel ──────────────────────────────────────────────────

    def compute(self, distances: np.ndarray) -> ChannelState:
        """Return channel state for all BSs."""
        pl = self._path_loss(distances)
        g  = self._rayleigh(len(distances))
        h  = np.sqrt(pl) * g

        # RSRP = path_gain * total_power  (simplified, one subcarrier reference)
        rsrp_w   = pl * self.cfg.total_power_w
        rsrp_dbm = 10.0 * np.log10(np.maximum(rsrp_w, 1e-30)) + 30.0

        return ChannelState(h=h, path_loss=pl, rsrp_dbm=rsrp_dbm, distances=distances)

    # ── SINR (Eq. 4) ─────────────────────────────────────────────────

    def sinr(
        self,
        h_serving: complex,
        alpha_i: float,
        alpha_interference: np.ndarray,  # intra-cell interference alphas (after SIC)
        h_inter: np.ndarray,             # complex gains from interfering BSs
        p_inter: np.ndarray,             # power from interfering BSs (W)
        seq: np.ndarray,                 # hybrid sequence H[n]
    ) -> float:
        """
        Compute SINR for user i after SIC.
        Sequence modulation reduces interference via cross-correlation shaping.
        """
        seq_gain = float(np.mean(seq ** 2))  # average sequence energy
        h2 = np.abs(h_serving) ** 2 * seq_gain

        signal  = h2 * alpha_i * self.cfg.total_power_w
        intra   = h2 * float(np.sum(alpha_interference)) * self.cfg.total_power_w
        inter   = float(np.sum(np.abs(h_inter) ** 2 * p_inter))
        noise   = self.cfg.noise_power_w

        return signal / (intra + inter + noise + 1e-30)

    # ── Shannon rate ──────────────────────────────────────────────────

    def rate_mbps(self, sinr_linear: float) -> float:
        """R = B * log2(1 + SINR)  in Mbps."""
        return float(self.cfg.bandwidth * np.log2(1.0 + max(sinr_linear, 0.0)) / 1e6)
