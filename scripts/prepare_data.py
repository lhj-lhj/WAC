#!/usr/bin/env python3
"""Build Stage1 expert data or Stage2 rollout data from native recordings."""
import argparse
from pathlib import Path

from wac.config import adaptation, pretrain
from wac.dataloader.prepare import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--rollouts", action="store_true", help="Read WAC --record files with a Stage2 config")
    parser.add_argument("--allow-subset", action="store_true", help="Allow partial Stage1 task coverage")
    parser.add_argument("--batch-size", type=int, default=8, help="Frames per AE forward")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = (adaptation if args.rollouts else pretrain).load_config(args.config)
    print(prepare(config, args.source, batch_size=args.batch_size, device=args.device, allow_subset=args.allow_subset))


if __name__ == "__main__":
    main()
