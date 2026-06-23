"""
Gold, Walsh-Hadamard, and Hybrid sequence generation.
Hybrid: H[n] = G[n] ⊙ W[n]  (Eq. 10 in paper)
"""

import numpy as np
from config.config import SystemConfig


class SequenceGenerator:

    def __init__(self, cfg: SystemConfig):
        self.N = cfg.seq_length       # 64
        self.n_seq = cfg.n_sequences  # 8

        self._gold   = self._build_gold_family()
        self._walsh  = self._build_walsh_family()
        self._hybrid = self._build_hybrid_family()

    # ── Gold sequences (LFSR-based) ───────────────────────────────────

    def _lfsr(self, n: int, taps: list, init: list) -> np.ndarray:
        """Maximum-length sequence via Linear Feedback Shift Register."""
        state = list(init)
        out = []
        for _ in range(2 ** n - 1):
            out.append(state[0])
            fb = 0
            for t in taps:
                fb ^= state[t - 1]
            state = state[1:] + [fb]
        return np.array(out, dtype=np.int8)

    def _gold_sequence(self, shift: int) -> np.ndarray:
        """One Gold sequence = XOR of two m-sequences with relative shift."""
        n = 6  # 2^6 - 1 = 63 ≈ seq_length 64
        # Primitive polynomials for n=6
        m1 = self._lfsr(n, taps=[6, 1], init=[1] * n)
        m2 = self._lfsr(n, taps=[6, 4, 2, 1], init=[1] * n)
        m2_shifted = np.roll(m2, shift)
        gold = (m1 ^ m2_shifted).astype(np.float32)
        seq = 2.0 * gold - 1.0  # {0,1} → {-1,+1}
        # Pad/truncate to self.N
        if len(seq) >= self.N:
            return seq[: self.N]
        return np.pad(seq, (0, self.N - len(seq)), constant_values=1.0)

    def _build_gold_family(self) -> np.ndarray:
        return np.stack([self._gold_sequence(i * 3) for i in range(self.n_seq)])

    # ── Walsh-Hadamard sequences ──────────────────────────────────────

    def _hadamard(self, order: int) -> np.ndarray:
        H = np.array([[1.0]])
        for _ in range(order):
            H = np.block([[H, H], [H, -H]])
        return H

    def _build_walsh_family(self) -> np.ndarray:
        k = int(np.ceil(np.log2(max(self.N, self.n_seq))))
        H = self._hadamard(k)  # (2^k, 2^k)
        H = H / np.sqrt(H.shape[0])  # normalize
        return H[: self.n_seq, : self.N].astype(np.float32)

    # ── Hybrid H[n] = G[n] ⊙ W[n] ────────────────────────────────────

    def _build_hybrid_family(self) -> np.ndarray:
        hybrid = self._gold * self._walsh
        norms = np.linalg.norm(hybrid, axis=1, keepdims=True) + 1e-8
        return (hybrid / norms).astype(np.float32)

    # ── Public API ────────────────────────────────────────────────────

    def get(self, idx: int) -> np.ndarray:
        return self._hybrid[idx]

    def cross_correlation(self, i: int, j: int) -> float:
        return float(np.dot(self._hybrid[i], self._hybrid[j]))

    def papr(self, idx: int) -> float:
        s = self._hybrid[idx]
        return float(np.max(s ** 2) / (np.mean(s ** 2) + 1e-8))
