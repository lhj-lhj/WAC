"""Arguments shared by the native simulation entry points."""
import argparse
from pathlib import Path

from wac.inference.interface import policy_mode


def parser(benchmark):
    result = argparse.ArgumentParser(description=f"WAC closed-loop inference on {benchmark}")
    result.add_argument("--actor", required=True, type=Path, help="Stage1 checkpoint directory")
    result.add_argument("--world", type=Path, help="Optional separate adapted world/value checkpoint")
    result.add_argument("--mode", required=True, metavar="MODE", type=policy_mode,
                        help="direct, wm-planning, or a separately installed module:factory")
    result.add_argument("--ae", required=True, type=Path, help="FLUX autoencoder safetensors")
    result.add_argument("--text", required=True, type=Path, help="Directory containing text_encoder/ and tokenizer/")
    result.add_argument("--candidates", type=int, default=4)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--task", required=True)
    result.add_argument("--seed", type=int, default=0)
    return result


def settings(args):
    if args.candidates < 1 or (args.mode == "direct" and args.world is not None):
        raise ValueError("Check candidate count and checkpoint arguments for the selected mode")
    return dict(actor=str(args.actor.resolve()), world=str(args.world.resolve()) if args.world else None,
                ae=str(args.ae.resolve()), text=str(args.text.resolve()), mode=args.mode,
                candidates=args.candidates, device=args.device)
