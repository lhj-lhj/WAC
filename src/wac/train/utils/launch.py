"""Start one worker process per GPU through ``accelerate launch`` (DeepSpeed ZeRO-2)."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

ZERO2 = Path(__file__).with_name("zero2.json")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def claim_output(output: Path, resolved: dict, *, resume: bool, checkpoint_folder: str = "checkpoints",
                 config_name: str = "training_config.json"):
    """Take exclusive ownership of an output directory and record the resolved config.

    A fresh run needs an output without checkpoints. A resume needs the stored resolved config
    to equal the current one, so a run can never silently continue under different settings.
    Returns the lock handle; keep it referenced for the lifetime of the run.
    """
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "TRAIN.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        raise RuntimeError(f"Another run holds {output}") from None
    checkpoints, stored = output / checkpoint_folder, output / config_name
    started = checkpoints.exists() and any(checkpoints.iterdir())
    if resume:
        if not started or not stored.exists():
            raise RuntimeError(f"Nothing to resume in {output}")
        previous = json.loads(stored.read_text())
        if previous != resolved:
            changed = sorted(key for key in set(previous) | set(resolved) if previous.get(key) != resolved.get(key))
            raise ValueError(f"Resume with a different config (sections {changed}); start a new output instead")
    elif started:
        raise RuntimeError(f"{checkpoints} is not empty: pass --resume or choose a new output")
    stored.write_text(json.dumps(resolved, indent=2) + "\n")
    return lock


def launch(module: str, args: Sequence[str], *, gpus: Sequence[int], distributed: str = "deepspeed",
           cpu_threads: int = 2, env: dict[str, str] | None = None) -> None:
    """Run ``python -m module *args`` on ``gpus``; returns when every worker has exited cleanly.

    One GPU runs the module directly (plain single-process training). More GPUs go through
    Accelerate's local launcher: ``distributed="deepspeed"`` uses ZeRO-2 with the config next to
    this file, ``"ddp"`` starts plain multi-GPU workers for trainers that manage their own
    parameter synchronization.
    """
    if distributed not in ("deepspeed", "ddp"):
        raise ValueError("distributed must be 'deepspeed' or 'ddp'")
    env = dict(os.environ if env is None else env)
    command = [sys.executable, "-m", module, *args]
    cluster = None
    if len(gpus) == 1:
        env["CUDA_VISIBLE_DEVICES"] = str(gpus[0])
    else:
        from accelerate.commands.config.config_args import ClusterConfig
        from accelerate.utils import ComputeEnvironment, DistributedType
        handle, cluster = tempfile.mkstemp(prefix="wac_accelerate_", suffix=".json")
        os.close(handle)
        zero = distributed == "deepspeed"
        ClusterConfig(
            compute_environment=ComputeEnvironment.LOCAL_MACHINE,
            distributed_type=DistributedType.DEEPSPEED if zero else DistributedType.MULTI_GPU,
            mixed_precision=None, use_cpu=False, debug=False, num_processes=len(gpus),
            gpu_ids=",".join(map(str, gpus)), main_process_ip="127.0.0.1", main_process_port=_free_port(),
            deepspeed_config=dict(deepspeed_config_file=str(ZERO2)) if zero else None).to_json_file(cluster)
        command = [sys.executable, "-m", "accelerate.commands.accelerate_cli", "launch", "--config_file", cluster,
                   "--num_cpu_threads_per_process", str(cpu_threads), "--module", module, *args]
    print(" ".join(command), flush=True)
    process = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        code = process.wait()
    except KeyboardInterrupt:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sig)
                process.wait(timeout=10)
                break
            except (ProcessLookupError, subprocess.TimeoutExpired):
                continue
        raise
    finally:
        if cluster is not None and os.path.exists(cluster):
            os.remove(cluster)
    if code:
        raise SystemExit(code)
