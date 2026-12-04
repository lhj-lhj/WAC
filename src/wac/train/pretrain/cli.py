"""Stage1 entry point.

    python -m wac.train.pretrain.cli --config CONFIG            # validate and print the resolved config
    python -m wac.train.pretrain.cli --config CONFIG --execute  # train (one process per configured GPU)
    python -m wac.train.pretrain.cli --config CONFIG --execute --resume
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path

from wac.config.pretrain import dump_config, load_config

ROOT = Path(__file__).resolve().parents[3]
RESOLVED = "training_config.json"


def worker(config_path: str, *, resume: bool, test_only: bool, trainer: str, stop_step: int | None = None) -> None:
    module, name = trainer.split(":")
    config = load_config(config_path)
    run = getattr(importlib.import_module(module), name)(config, test_only=test_only)
    run.stop_step = stop_step
    run.prepare()
    if resume:
        run.resume()
    run.train()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true", help="continue this output from its last complete checkpoint")
    parser.add_argument("--execute", action="store_true", help="launch training; without it only print the config")
    parser.add_argument("--test-only", action="store_true", help="label the checkpoints of this run test_only")
    parser.add_argument("--trainer", default="wac.train.pretrain.trainer:WACTrainer", help="module:Class to run")
    parser.add_argument("--stop-step", type=int, help="end the process after this optimizer step (schedules unchanged)")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args.config, resume=args.resume, test_only=args.test_only, trainer=args.trainer,
                      stop_step=args.stop_step)
    config = load_config(args.config)
    resolved = dump_config(config)
    if not args.execute:
        print(json.dumps(resolved, indent=2))
        return
    import torch
    if torch.cuda.device_count() < len(config.optimization.gpus):
        raise RuntimeError("Fewer visible GPUs than the config lists")
    from wac.train.utils.launch import claim_output, launch
    output = config.paths.output
    lock = claim_output(output, resolved, resume=args.resume, config_name=RESOLVED)   # held until the workers exit
    env = dict(os.environ)
    # Workers are fresh interpreters: give them the source tree when the package is not installed.
    extra = [str(path) for path in (ROOT / "src", ROOT / "third_party/flux2/src") if path.is_dir()]
    env["PYTHONPATH"] = os.pathsep.join(extra + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    flags = ["--config", str(output / RESOLVED), "--worker", "--trainer", args.trainer]
    flags += ["--resume"] * args.resume + ["--test-only"] * args.test_only
    flags += ["--stop-step", str(args.stop_step)] if args.stop_step else []
    launch("wac.train.pretrain.cli", flags, gpus=config.optimization.gpus, env=env)
    lock.close()


if __name__ == "__main__":
    main()
