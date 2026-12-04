"""Rollout adaptation (Stage2) entry point.

    python -m wac.train.adaptation.cli --config CONFIG                # validate and print the resolved config
    python -m wac.train.adaptation.cli --config CONFIG --execute      # train (one process per configured GPU)
    python -m wac.train.adaptation.cli --config CONFIG --execute --resume

``--weights``, ``--eval-dataset`` and ``--output`` override the config's top-level paths.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESOLVED = "training_config.json"


def stage_parser(description: str, *, paths: tuple[str, ...]) -> argparse.ArgumentParser:
    """Rollout-adaptation arguments; ``paths`` are the overridable path keys."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    for key in paths:
        parser.add_argument("--" + key.replace("_", "-"), help=f"override the config's {key}")
    parser.add_argument("--resume", action="store_true", help="continue this output from its last complete checkpoint")
    parser.add_argument("--execute", action="store_true", help="launch training; without it only print the config")
    parser.add_argument("--test-only", action="store_true", help="label the checkpoints of this run test_only")
    parser.add_argument("--stop-step", type=int, help="end the process after this optimizer step (schedules unchanged)")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser


def apply_overrides(config, args, *, paths: tuple[str, ...]):
    """The config with command-line paths and the validation flag applied."""
    changes = {key: Path(value).expanduser().resolve() for key in paths
               if (value := getattr(args, key)) is not None}
    if args.test_only:
        changes["test_only"] = True
    return replace(config, **changes) if changes else config


def run_worker(trainer, *, resume: bool, stop_step: int | None) -> None:
    trainer.stop_step = stop_step
    trainer.prepare()
    if resume:
        trainer.resume()
    trainer.train()


def launch_stage(module: str, config, resolved: dict, args, *, distributed: str = "deepspeed") -> None:
    """Claim the output, store the resolved config and start one worker per configured GPU."""
    import torch
    from wac.train.utils.launch import claim_output, launch
    gpus = config.optimization.gpus
    if torch.cuda.device_count() < len(gpus):
        raise RuntimeError("Fewer visible GPUs than the config lists")
    lock = claim_output(config.output, resolved, resume=args.resume, config_name=RESOLVED)   # held until the workers exit
    env = dict(os.environ)
    # Workers are fresh interpreters: give them the source tree when the package is not installed.
    extra = [str(path) for path in (ROOT / "src", ROOT / "third_party/flux2/src") if path.is_dir()]
    env["PYTHONPATH"] = os.pathsep.join(extra + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    flags = ["--config", str(config.output / RESOLVED), "--worker"]
    flags += ["--resume"] * args.resume
    flags += ["--stop-step", str(args.stop_step)] if args.stop_step else []
    launch(module, flags, gpus=gpus, distributed=distributed, env=env)
    lock.close()


def main(argv: list[str] | None = None) -> None:
    from wac.config.adaptation import dump_config, load_config
    paths = ("weights", "eval_dataset", "output")
    args = stage_parser(__doc__, paths=paths).parse_args(argv)
    config = apply_overrides(load_config(args.config), args, paths=paths)
    if args.worker:
        from wac.train.adaptation.trainer import AdaptationTrainer
        return run_worker(AdaptationTrainer(config, resume=args.resume), resume=args.resume, stop_step=args.stop_step)
    resolved = dump_config(config)
    if not args.execute:
        print(json.dumps(resolved, indent=2))
        return
    config.require_paths()
    launch_stage("wac.train.adaptation.cli", config, resolved, args)


if __name__ == "__main__":
    main()
