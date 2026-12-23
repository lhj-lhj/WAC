"""Start one worker process per GPU through ``accelerate launch`` (DeepSpeed ZeRO-2)."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import IO, Sequence

ZERO2 = Path(__file__).with_name("zero2.json")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def lock_file(path: Path, *, shared: bool = False) -> IO:
    """Lock without truncating. Every rank keeps a shared config lock until it exits."""
    stream = path.open("r" if shared else "a+")
    try:
        fcntl.flock(stream, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        stream.close()
        raise RuntimeError(f"Another run holds {path}") from exc
    return stream


def claim_output(output: Path, resolved: dict, *, resume: bool, checkpoint_folder: str = "checkpoints",
                 config_name: str = "training_config.json"):
    """Take exclusive ownership of an output directory and record the resolved config.

    A fresh run needs an output without checkpoints. A resume needs the stored resolved config
    to equal the current one, so a run can never silently continue under different settings.
    Returns the lock handle; keep it referenced for the lifetime of the run.
    """
    output.mkdir(parents=True, exist_ok=True)
    lock = lock_file(output / "TRAIN.lock")
    try:
        checkpoints, stored = output / checkpoint_folder, output / config_name
        started = checkpoints.exists() and any(checkpoints.iterdir())
        if resume and (not started or not stored.is_file()):
            raise RuntimeError(f"Nothing to resume in {output}")
        if not resume and started:
            raise RuntimeError(f"{checkpoints} is not empty: pass --resume or choose a new output")
        # Torchrun may put ranks in separate sessions. A surviving rank must block a new
        # launch even after both supervisors die. Keep the same inode for all readers.
        with lock_file(stored) as stream:
            if resume:
                stream.seek(0)
                previous = json.load(stream)
                if previous != resolved:
                    changed = sorted(k for k in previous.keys() | resolved.keys() if previous.get(k) != resolved.get(k))
                    raise ValueError(f"Resume with a different config (sections {changed}); start a new output instead")
            else:
                payload = json.dumps(resolved, indent=2) + "\n"
                stream.truncate(0)
                stream.write(payload)
    except BaseException:
        lock.close()
        raise
    return lock


def _stop_group(process: subprocess.Popen) -> None:
    """Wait for the whole group, even if the launcher exits ahead of its workers."""
    deadline = time.monotonic() + 10
    try:
        os.killpg(process.pid, signal.SIGTERM)
        while time.monotonic() < deadline:
            process.poll()  # reap the leader so it cannot keep an empty group alive
            os.killpg(process.pid, 0)
            time.sleep(0.05)
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _supervise(command: list[str], env: dict[str, str], lock: IO) -> None:
    # Record signals even during Popen. Do not interrupt creation before we own the child PID.
    requested = None

    def request_stop(signum, frame):
        nonlocal requested
        requested = signum

    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        # The child also owns the flock if the parent is killed without warning.
        process = subprocess.Popen(command, env=env, start_new_session=True, pass_fds=(lock.fileno(),))
        try:
            while requested is None:
                try:
                    process.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if requested is not None or process.returncode != 0:
                _stop_group(process)
        if requested is not None:
            raise SystemExit(128 + requested)
        if process.returncode:
            raise SystemExit(process.returncode)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _run_options(parser):
    parser.add_argument("--resume", action="store_true", help="resume the latest complete checkpoint")
    parser.add_argument("--test-only", action="store_true", help="mark these weights as test-only")
    parser.add_argument("--stop-step", type=int, help="save and stop at this step without changing the schedule")


def main(stage: str, argv=None) -> None:
    """Resolve one stage config and start the same worker code on every rank."""
    from wac.config import adaptation, pretrain

    schema = pretrain if stage == "stage1" else adaptation
    parser = argparse.ArgumentParser(description=f"WAC {stage} training")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--execute", action="store_true", help="train instead of printing the resolved config")
    _run_options(parser)
    overrides = ("weights", "eval_dataset", "output") if stage == "stage2" else ()
    for key in overrides:
        parser.add_argument("--" + key.replace("_", "-"), type=Path, help=f"override {key}")
    args = parser.parse_args(argv)
    if args.stop_step is not None and args.stop_step < 1:
        raise ValueError("--stop-step must be positive")
    config = schema.load_config(args.config)
    if stage == "stage2":
        changes = {key: path.expanduser().resolve() for key in overrides if (path := getattr(args, key))}
        if args.test_only:
            changes["test_only"] = True
        config = replace(config, **changes)
        if args.execute:
            config.require_paths()

    resolved = schema.dump_config(config)
    if not args.execute:
        print(json.dumps(resolved, indent=2))
        return
    import torch

    output = config.paths.output if stage == "stage1" else config.output
    gpus = config.optimization.gpus
    if torch.cuda.device_count() < len(gpus):
        raise RuntimeError("Fewer visible GPUs than the config lists")
    flags = [stage, str(output / "training_config.json")]
    if args.resume:
        flags.append("--resume")
    if args.test_only:
        flags.append("--test-only")
    if args.stop_step is not None:
        flags.extend(["--stop-step", str(args.stop_step)])
    with claim_output(output, resolved, resume=args.resume) as lock:
        launch("wac.train.launch", flags, gpus=gpus, lock=lock)


def launch(module: str, args: Sequence[str], *, gpus: Sequence[int], lock: IO) -> None:
    """Run one worker directly, or launch multi-GPU ZeRO-2 with Accelerate."""
    env = os.environ.copy()
    root = Path(__file__).resolve().parents[3]
    paths = [str(p) for p in (root / "src", root / "third_party/flux2/src") if p.is_dir()]
    env["PYTHONPATH"] = os.pathsep.join(paths + list(filter(None, env.get("PYTHONPATH", "").split(os.pathsep))))
    command = [sys.executable, "-m", module, *args]
    cluster = None
    if len(gpus) == 1:
        env["CUDA_VISIBLE_DEVICES"] = str(gpus[0])
    else:
        from accelerate.commands.config.config_args import ClusterConfig
        from accelerate.utils import ComputeEnvironment, DistributedType
        handle, cluster = tempfile.mkstemp(prefix="wac_accelerate_", suffix=".json")
        os.close(handle)
        ClusterConfig(
            compute_environment=ComputeEnvironment.LOCAL_MACHINE,
            distributed_type=DistributedType.DEEPSPEED,
            mixed_precision=None, use_cpu=False, debug=False, num_processes=len(gpus),
            gpu_ids=",".join(map(str, gpus)), main_process_ip="127.0.0.1", main_process_port=_free_port(),
            deepspeed_config=dict(deepspeed_config_file=str(ZERO2))).to_json_file(cluster)
        command = [sys.executable, "-m", "accelerate.commands.accelerate_cli", "launch", "--config_file", cluster,
                   "--num_cpu_threads_per_process", "2", "--module", module, *args]
    print(" ".join(command), flush=True)
    try:
        _supervise(command, env, lock)
    finally:
        if cluster is not None and os.path.exists(cluster):
            os.remove(cluster)


def worker(argv=None) -> None:
    """Workers read the exact config saved by main() under the shared output lock."""
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("stage1", "stage2"))
    parser.add_argument("config", type=Path)
    _run_options(parser)
    args = parser.parse_args(argv)
    with lock_file(args.config, shared=True):
        if args.stage == "stage1":
            from wac.config.pretrain import load_config
            from wac.train.pretrain import WACTrainer
            trainer = WACTrainer(load_config(args.config), test_only=args.test_only)
        else:
            from wac.config.adaptation import load_config
            from wac.train.adaptation import AdaptationTrainer
            trainer = AdaptationTrainer(load_config(args.config), resume=args.resume)
        trainer.stop_step = args.stop_step
        trainer.prepare()
        if args.resume:
            trainer.resume()
        trainer.train()


if __name__ == "__main__":
    worker()
