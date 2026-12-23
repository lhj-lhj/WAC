"""Training-state recovery, including the actual single-process Accelerate save/load hooks."""
import json
from types import SimpleNamespace

import pytest
import torch

from wac.train.trainer import Trainer
from wac.checkpoint import resume_files


class TinyTrainer(Trainer):
    save_sampler = True
    loss_weights = {"loss": 1.}

    def build_dataset(self):
        return SimpleNamespace(normalization_stats={"default": {"scale": 1.}})

    def build_sampler(self, dataset):
        return Sampler()

    def build_model(self):
        return torch.nn.Linear(2, 1)

    def build_optimizer(self, model):
        return torch.optim.AdamW(model.parameters(), lr=.01)

    def update(self):
        x = torch.randn(4, 2, generator=self.sampler.generator).to(self.device)
        loss = self.model(x + torch.randn_like(x)).square().mean()
        with self.accelerator.accumulate(self.model):
            self.backward(self.total_loss({"loss": loss}))


class Sampler:
    def __init__(self):
        self.generator = torch.Generator().manual_seed(17)

    def state_dict(self):
        return {"rng": self.generator.get_state()}

    def load_state_dict(self, saved):
        self.generator.set_state(saved["rng"])


def make_trainer(path):
    trainer = TinyTrainer(output=path, microbatch=4, max_steps=5, checkpoint_interval=4,
                          checkpoint_keep=1, protected_steps=(1,), mixed_precision=None)
    trainer.prepare()
    return trainer


def test_pause_resume_and_pruning(tmp_path):
    run = make_trainer(tmp_path)
    run.stop_step = 2
    run.train()
    assert [step for step, _ in run.checkpoints()] == [1, 2]
    second = run.checkpoint_dir(2)
    resumed = make_trainer(tmp_path)
    resumed.resume()
    assert resumed.step == 2
    assert resumed.optimizer.state_dict()["state"]
    assert resumed.scheduler.state_dict() == run.scheduler.state_dict()
    resumed.train()
    assert not second.exists()
    assert [step for step, _ in resumed.checkpoints()] == [1, 5]
    reference = make_trainer(tmp_path / "continuous")
    reference.train()
    torch.testing.assert_close(resumed.model.state_dict(), reference.model.state_dict(), rtol=0, atol=0)


def test_incomplete_checkpoint_never_replaces_good_state(tmp_path):
    run = make_trainer(tmp_path)
    run.stop_step = 2
    run.train()
    directory = run.checkpoint_dir(2)
    for name in ("rank_0.pt", "random_states_0.pkl", "optimizer.bin", "model.safetensors", "scheduler.bin"):
        path = directory / name
        contents = path.read_bytes()
        path.unlink()
        assert not run.is_complete(directory)
        path.write_bytes(contents[:5])
        assert not run.is_complete(directory)
        path.write_bytes(contents)
        assert run.is_complete(directory)
    (directory / "rank_0.pt").unlink()
    marker_only = run.checkpoint_dir(3)
    marker_only.mkdir()
    (marker_only / "COMPLETE.json").write_text(json.dumps({"step": 3}))
    resumed = make_trainer(tmp_path)
    resumed.resume()
    assert resumed.step == 1
    resumed.stop_step = 2
    resumed.train()
    assert resumed.is_complete(directory)
    assert marker_only.is_dir() and list(directory.parent.glob(".step_000002.incomplete-*"))


def test_zero2_requires_all_ranks(tmp_path):
    names = ["model.safetensors", "metadata.json", "normalization_stats.json", "latest",
             "custom_checkpoint_0.pkl", "scheduler.bin", "pytorch_model/mp_rank_00_model_states.pt"]
    for rank in range(8):
        names.extend([f"random_states_{rank}.pkl", f"rank_{rank}.pt",
                      f"pytorch_model/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt"])
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"fixture")
    assert set(resume_files(tmp_path, 8, deepspeed=True, sampler=True)) == set(names)
    path.unlink()
    with pytest.raises(ValueError, match="optimizer"):
        resume_files(tmp_path, 8, deepspeed=True, sampler=True)
