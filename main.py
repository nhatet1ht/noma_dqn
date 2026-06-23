"""
Entry point — DQN for NOMA Handover Optimisation
Reproducing: "Enhancing NOMA Handover Performance Using
              Hybrid AI-Driven Modulated Deterministic Sequences"
              arXiv:2602.13202v1

Usage:
  uv run main.py
  uv run main.py --episodes 5000 --lr 5e-4 --seed 0
  uv run main.py --resume checkpoints/dqn_ep05000.pt
"""

import argparse
import random
import numpy as np
import torch

from config.config import SystemConfig, DQNConfig, TrainingConfig
from training.trainer import Trainer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DQN — NOMA Handover Optimisation")
    p.add_argument("--episodes",       type=int,   default=10_000)
    p.add_argument("--lr",             type=float, default=1e-3)
    p.add_argument("--seed",           type=int,   default=42)
    p.add_argument("--results-dir",    type=str,   default="results")
    p.add_argument("--checkpoint-dir", type=str,   default="checkpoints")
    p.add_argument("--resume",         type=str,   default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    sys_cfg   = SystemConfig()
    dqn_cfg   = DQNConfig(learning_rate=args.lr)
    train_cfg = TrainingConfig(
        n_episodes     = args.episodes,
        seed           = args.seed,
        results_dir    = args.results_dir,
        checkpoint_dir = args.checkpoint_dir,
    )

    trainer = Trainer(sys_cfg, dqn_cfg, train_cfg)

    if args.resume:
        print(f"Resuming from: {args.resume}")
        trainer.agent.load(args.resume)

    trainer.train()


if __name__ == "__main__":
    main()
