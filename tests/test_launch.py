"""Output ownership across launcher shutdown. The worker only exchanges files on CPU."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from wac.train.launch import claim_output, lock_file


@pytest.mark.parametrize("resume", [False, True])
def test_surviving_ranks_block_relaunch(tmp_path, resume):
    config = tmp_path / "training_config.json"
    settings = {"seed": 42}
    launcher = claim_output(tmp_path, settings, resume=False)
    if resume:
        (tmp_path / "checkpoints" / "step_000100").mkdir(parents=True)
    original = config.read_bytes()
    with lock_file(config, shared=True):
        with lock_file(config, shared=True):
            launcher.close()
            with pytest.raises(RuntimeError, match="Another run"):
                claim_output(tmp_path, settings, resume=resume)
        with pytest.raises(RuntimeError, match="Another run"):
            claim_output(tmp_path, settings, resume=resume)
        assert config.read_bytes() == original
    claim_output(tmp_path, settings, resume=resume).close()


def wait_for(path):
    deadline = time.monotonic() + 5
    while not path.exists():
        assert time.monotonic() < deadline, f"Timed out waiting for {path}"
        time.sleep(0.02)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGKILL])
def test_lock_survives_launcher_shutdown(tmp_path, sig):
    (tmp_path / "dummy_worker.py").write_text("""
import signal, time
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *_: Path('stopping').touch())
Path('ready').touch()
for _ in range(1000):
    if Path('release').exists():
        break
    time.sleep(0.01)
Path('done').touch()
""")
    script = """
from pathlib import Path
from wac.train.launch import claim_output, launch
with claim_output(Path('out'), {}, resume=False) as lock:
    launch('dummy_worker', [], gpus=[0], lock=lock)
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    proc = subprocess.Popen([sys.executable, "-B", "-c", script], cwd=tmp_path, env=env)
    try:
        wait_for(tmp_path / "ready")
        proc.send_signal(sig)
        if sig == signal.SIGKILL:
            assert proc.wait(timeout=5) == -sig
        else:
            wait_for(tmp_path / "stopping")
        with pytest.raises(RuntimeError, match="Another run"):
            claim_output(tmp_path / "out", {}, resume=False)
    finally:
        (tmp_path / "release").touch()
        proc.wait(timeout=5)
    wait_for(tmp_path / "done")
    if sig != signal.SIGKILL:
        assert proc.returncode == 128 + sig
    # SIGKILL leaves the child responsible for the lock until its interpreter exits.
    deadline = time.monotonic() + 5
    while True:
        try:
            claim_output(tmp_path / "out", {}, resume=False).close()
            break
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.02)


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_launcher_hands_resolved_config_to_worker(stage, tmp_path, monkeypatch):
    """Exercise Accelerate command generation and argument parsing without a GPU."""
    import torch
    from wac.config import adaptation, pretrain
    from wac.train import launch
    from wac.train import adaptation as stage2, pretrain as stage1

    schema = pretrain if stage == "stage1" else adaptation
    source = Path(__file__).resolve().parents[1] / "configs" / stage / "robotwin.json"
    recipe = schema.dump_config(schema.load_config(source))
    output = tmp_path / "run"
    path = tmp_path / "recipe.json"
    args = ["--config", str(path), "--execute", "--stop-step", "2", "--test-only"]
    if stage == "stage1":
        recipe["paths"]["output"] = str(output)
    else:
        args.extend(["--output", str(output)])
    path.write_text(json.dumps(recipe))
    trained = []

    class DummyTrainer:
        def __init__(self, config, **options):
            self.config = config
            self.test_only = options.get("test_only") if stage == "stage1" else config.test_only

        def prepare(self):
            assert self.test_only
            assert schema.dump_config(self.config) == json.loads((output / "training_config.json").read_text())

        def train(self):
            trained.append(self.stop_step)

    def supervise(command, env, lock):
        cluster = json.loads(Path(command[command.index("--config_file") + 1]).read_text())
        zero = Path(cluster["deepspeed_config"]["deepspeed_config_file"])
        assert cluster["num_processes"] == 8 and json.loads(zero.read_text())["zero_optimization"]["stage"] == 2
        module, *arguments = command[command.index("--module") + 1:]
        assert module == launch.__name__ and arguments[0] == stage
        launch.worker(arguments)

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(launch, "_supervise", supervise)
    monkeypatch.setattr(stage1, "WACTrainer", DummyTrainer)
    monkeypatch.setattr(stage2, "AdaptationTrainer", DummyTrainer)
    launch.main(stage, args)
    assert trained == [2]
