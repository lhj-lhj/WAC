#!/usr/bin/env python3
"""Run WAC through RoboTwin's own scene, instruction and success evaluator."""
import importlib.util
import os
from pathlib import Path
import sys

from wac.inference.cli import parser, settings


def main():
    cli = parser("RoboTwin")
    cli.add_argument("--simulator", required=True, type=Path, help="RoboTwin checkout")
    cli.add_argument("--environment", choices=("demo_clean", "demo_randomized"), default="demo_clean")
    cli.add_argument("--instruction-type", default="unseen", choices=("seen", "unseen"))
    args = cli.parse_args()
    options = settings(args)
    root = args.simulator.resolve()
    entry = root / "script/eval_policy.py"
    if not entry.is_file():
        cli.error(f"Missing RoboTwin evaluator: {entry}")
    os.chdir(root)
    sys.path[:0] = [str(root), str(entry.parent), str(root / "description/utils")]
    spec = importlib.util.spec_from_file_location("robotwin_evaluator", entry)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    harness.main(dict(task_name=args.task, task_config=args.environment, seed=args.seed,
                      ckpt_setting=f"{Path(options['actor']).name}-{args.mode}", policy_name="wac.inference.robotwin",
                      instruction_type=args.instruction_type, wac=options))


if __name__ == "__main__":
    main()
