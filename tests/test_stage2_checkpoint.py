"""Exercise the Stage1 to Stage2 handoff with real CPU weights and both public presets."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import json

import pytest
import torch

from data_fixtures import ROOT, dexjoco_stats, robotwin_stats
from wac.config.adaptation import dump_config, load_config
from wac.dataloader.base import FeatureNormalizer
from wac.model.model import RewardSpec, reward_spec
from wac.train.adaptation import AdaptationTrainer
from wac.train.trainer import Trainer
from wac.train.pretrain import WACTrainer
from wac.checkpoint import _model, describe_model, load_checkpoint, write_checkpoint


@pytest.fixture(params=["dexjoco", "robotwin"])
def trainer(request, tmp_path):
    config = load_config(ROOT / "configs/stage2" / f"{request.param}.json")
    base = config.base
    flux = dict(base.model.flux_params, in_channels=4, context_in_dim=6, hidden_size=32, num_heads=2,
                depth=1, depth_single_blocks=1, axes_dim=[4] * 4, mlp_ratio=2)
    base = replace(base, model=replace(base.model, expert_hidden_dim=16, flux_params=flux))
    config = replace(config, base=base, weights=tmp_path / "stage1")
    moments = robotwin_stats() if request.param == "robotwin" else dexjoco_stats()
    stats = {"default": FeatureNormalizer.from_moments(moments).payload}
    source = dump_config(config)["base"]
    reward = RewardSpec(mode="linear_mse", smoothing=base.objectives.reward_smoothing,
                        aggregation=base.objectives.reward_aggregation, terminal_value="zero")
    model = _model(source, reward)
    metadata = dict(stage="pretrain", config=source, test_only=config.test_only, step=1, **describe_model(model))
    write_checkpoint(config.weights, model.state_dict(), metadata, stats)
    # Skip distributed setup, but exercise the actual Stage2 objective initialization.
    with patch.object(Trainer, "__init__", return_value=None), patch.object(AdaptationTrainer, "ranks", 8):
        run = AdaptationTrainer(config)
    run.dataset = SimpleNamespace(normalization_stats=stats)
    run.accelerator = SimpleNamespace(is_main_process=False, unwrap_model=lambda model, **kw: model,
                                      num_processes=1, device=torch.device("cpu"))
    return run


def test_stage2_export_reloads(trainer, tmp_path):
    # An explicit equivalent horizon and moving the dataset must remain supported.
    base = trainer.config.base
    base = replace(base, paths=replace(base.paths, dataset=tmp_path / "moved"),
                   action_flow=replace(base.action_flow, num_inference_steps=7, infer_shift=1.5),
                   video_flow=replace(base.video_flow, num_inference_steps=4, infer_shift=2.5),
                   data=replace(base.data, world_horizon=16, execution_horizon=16))
    trainer.config = replace(trainer.config, base=base)
    trainer.resolved = dump_config(trainer.config)
    trainer.step = 1
    trainer.model = trainer.build_model()
    trainer.export_model(trainer.model.state_dict(), tmp_path / "stage2")
    trainer.check_checkpoint(tmp_path / "stage2")
    restored = load_checkpoint(tmp_path / "stage2")
    torch.testing.assert_close(restored.state_dict(), trainer.model.state_dict(), rtol=0, atol=0)
    assert restored.reward == trainer.model.reward
    assert restored.inference.flow == base.action_flow
    assert restored.inference.world_flow == base.video_flow
    assert restored.inference != load_checkpoint(trainer.config.weights).inference


def test_resume_checks_value_targets_before_restoring_state(trainer):
    trainer.step = 1
    trainer.model = trainer.build_model()
    path = trainer.config.weights.parent / "stage2"
    trainer.export_model(trainer.model.state_dict(), path)
    metadata = path / "metadata.json"
    saved = json.loads(metadata.read_text())
    saved["config"]["base"]["objectives"]["td"]["discount_per_step"] = .99
    metadata.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="checkpoint config"):
        trainer.check_checkpoint(path)


@pytest.mark.parametrize("field", ["expert_hidden_dim", "flux_params", "context_tokens"])
def test_stage2_rejects_incompatible_stage1_before_loading(trainer, field, monkeypatch):
    base = trainer.config.base
    if field == "context_tokens":
        base = replace(base, data=replace(base.data, context_tokens=32))
    elif field == "flux_params":
        # Same tensor shapes, different rotary embedding.
        base = replace(base, model=replace(base.model, flux_params=dict(base.model.flux_params, theta=1000)))
    else:
        base = replace(base, model=replace(base.model, expert_hidden_dim=24))
    trainer.config = replace(trainer.config, base=base)
    trainer.resolved = dump_config(trainer.config)
    monkeypatch.setattr("wac.checkpoint._read_state", lambda *_: pytest.fail("read weights"))
    with pytest.raises(ValueError, match=field):
        trainer.build_model()


@pytest.mark.parametrize("field", ["state_tokens", "future_state_tokens"])
def test_checkpoint_requires_explicit_state_layout(trainer, field):
    path = trainer.config.weights / "metadata.json"
    record = json.loads(path.read_text())
    del record["config"]["model"][field]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="dual input and future state tokens"):
        load_checkpoint(trainer.config.weights)


def test_stage2_rejects_changed_normalization(trainer):
    trainer.dataset.normalization_stats["default"]["stats"]["action"]["mean"][0] += 1
    with pytest.raises(ValueError, match="normalization"):
        trainer.build_model()


def test_both_stages_use_one_recipe(trainer):
    from wac.config.adaptation import parse_config
    run = trainer.resolved
    targets = run["base"]["objectives"]
    assert targets["td"] == dict(mode="step_cost", discount_per_step=.997)
    assert targets["reward"] == dict(
        mode="linear_mse", aggregation="frame", balance_alpha=.5,
        smoothing=dict(kind="pre_success_gaussian", sigma_frames=16., window_frames=48, normalization="peak_one"))
    assert dump_config(parse_config(run)) == run
    assert trainer.config.base.optimization.accumulation == trainer.config.optimization.accumulation == 1
    assert trainer.config.objective.loss_weights["action_loss"] == 0.
    for key in ("value_loss", "q_loss"):
        assert trainer.loss_weights[key] == targets["loss_weights"][key] == .1


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_adaptation_requires_a_trained_and_trainable_world_q(trainer, stage):
    from wac.config.adaptation import parse_config
    run = trainer.resolved
    settings = run["base"]["objectives"] if stage == "stage1" else run["objective"]
    settings["loss_weights"]["q_loss"] = 0.
    with pytest.raises(ValueError, match="world Q|q_loss"):
        parse_config(run)


@pytest.mark.parametrize("field", ["td", "reward", "readout", "world_q"])
def test_stage2_rejects_changed_targets_before_loading(trainer, field, monkeypatch):
    path = trainer.config.weights / "metadata.json"
    record = json.loads(path.read_text())
    objectives = record["config"]["objectives"]
    if field == "td":
        objectives["td"]["discount_per_step"] = .99
    elif field == "world_q":
        objectives["loss_weights"]["q_loss"] = 0.
    elif field == "reward":
        objectives["reward"]["balance_alpha"] = .2
    else:
        record["reward"]["smoothing"]["window_frames"] = 33
    path.write_text(json.dumps(record))
    monkeypatch.setattr("wac.checkpoint._read_state", lambda *_: pytest.fail("read weights"))
    with pytest.raises(ValueError, match="reward|objectives.td|world Q"):
        trainer.build_model()


def test_training_paths_and_checkpoint_roundtrip(trainer, tmp_path):
    """Use both real trainer steps with a tiny FLUX backbone and the native robot layouts."""
    from flux2.model import Flux2, Flux2Params
    from safetensors.torch import save_file
    from tiny_model import EpisodeSource
    from torch.utils.data import default_collate
    from wac.dataloader.rollouts import WorldValueTransitions
    from wac.inference.interface import build_policy

    torch.manual_seed(72)
    base = trainer.config.base
    data = WorldValueTransitions(EpisodeSource([21]), EpisodeSource([17], [False]),
                                 reward_smoothing=base.objectives.reward_smoothing)
    batch = default_collate(data.pair(4))
    tokens = base.data.latent_grid_width * base.data.latent_grid_height
    batch.update(context=torch.randn(2, 3, 6), context_mask=torch.ones(2, 3, dtype=torch.bool),
                 current_latents=torch.randn(2, tokens, 4), future_latents=torch.randn(2, tokens, 4),
                 state=torch.randn(2, base.data.state_dim), future_state=torch.randn(2, base.data.state_dim),
                 state_dim_mask=torch.ones(2, base.data.state_dim, dtype=torch.bool),
                 action=torch.randn(2, 30, base.data.action_dim),
                 action_loss_mask=torch.ones(2))
    batch["future_latents"][:] = batch["current_latents"][1]
    batch["future_state"][:] = batch["state"][1]
    if base.data.dataset_profile == "robotwin50":
        batch["action_imitation_mask"] = batch["action_valid_mask"] | (torch.arange(30) < 16)
    actor = WACTrainer.__new__(WACTrainer)
    backbone = Flux2(Flux2Params(**base.model.flux_params))
    save_file(backbone.state_dict(), str(tmp_path / "flux-2-klein-base-4b.safetensors"))
    actor.config = replace(base, paths=replace(base.paths, flux_checkpoint=tmp_path))
    actor.accelerator, actor.dataset = trainer.accelerator, trainer.dataset
    assert base.data.horizons == (30, 16, 16)
    actor.horizon, actor.world_horizon, actor.execution_horizon = base.data.horizons
    actor.dtype = torch.float32
    actor.objectives = base.objectives
    actor.cont_balance = base.objectives.cont_balance_alpha
    actor.reward_spec = reward_spec(base.objectives)
    actor.loss_weights = base.objectives.loss_weights
    actor.test_only = trainer.config.test_only
    actor.model = actor.build_model()
    for run in (actor, trainer):
        run.step = run.accumulation = 1
        run._totals = {}
        run._logged_batches = 0
        run.log_interval = 1
        run.action_scheduler = base.action_flow.training_scheduler()
        run.video_scheduler = base.video_flow.training_scheduler()
        if run is trainer:
            run.model = trainer.build_model()
            batch["action_loss_mask"].zero_()
        run.begin_update([batch])
        if run is actor:
            expected = 2 if "action_imitation_mask" in batch else 1
            assert run._paired_window.counts["action"] == expected
        terms = run.forward_step(batch)
        loss = run.total_loss(terms)
        assert torch.isfinite(loss)
        loss.backward()
        for head in (run.model.reward_out, run.model.policy_expert.value_head):
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())
        assert terms["q_loss"].item() > 0
        q_params = [run.model.world_q_token.weight, run.model.world_q_out.weight]
        for p in q_params:
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        before = [p.detach().clone() for p in q_params]
        if run is actor:
            assert terms["action_loss"] > 0
            optimizer = torch.optim.AdamW(run.model.parameters(), lr=1e-5)
        else:
            assert terms["action_loss"] == 0
            assert trainer.take_losses()["q_loss"].item() == terms["q_loss"].item()
            optimizer = run.build_optimizer(run.model)
            torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=run.lr_lambdas(optimizer))
            params = {p for group in optimizer.param_groups for p in group["params"]}
            expert = run.model.policy_expert
            for module in (expert.action_encoder, expert.action_head):
                assert all(not p.requires_grad and p not in params for p in module.parameters())
        optimizer.step()
        for p, previous in zip(q_params, before):
            assert p in optimizer.state and not torch.equal(p, previous)
        path = trainer.config.weights if run is actor else tmp_path / "adapted"
        run.export_model(run.model.state_dict(), path)
        run.check_checkpoint(path)
        restored = load_checkpoint(path)
        torch.testing.assert_close(restored.state_dict(), run.model.state_dict(), rtol=0, atol=0)

    # Use the public inference entry with fresh exports. Only the large RGB and text encoders are stubbed.
    profile = base.data.dataset_profile
    task = "hanging_mug" if profile == "robotwin50" else "bimanual_hanoi"
    context = torch.zeros(1, base.data.context_tokens, 6, dtype=torch.bfloat16)
    context[:, :3] = batch["context"][:1]
    mask = torch.arange(context.size(1))[None] < 3
    with (
        patch("wac.inference.policy.TextEmbedder") as text,
        patch("wac.inference.policy.load_vae"),
        patch("wac.inference.policy.encode_views", return_value=batch["current_latents"][:1].bfloat16()),
    ):
        text.return_value.eval.return_value.encode_with_mask.return_value = context, mask
        for mode, world in (("direct", None), ("wm-planning", tmp_path / "adapted")):
            policy = build_policy(profile, mode=mode, actor=trainer.config.weights, world=world,
                                  ae=tmp_path, text=tmp_path, device="cpu")
            action, index, scores = policy.predict(task, "test", batch["state"][0].numpy(), {})
            assert action.shape == (16, base.data.action_dim)
            assert policy.actor.chunk_horizon == 30 and policy.world.world_horizon == 16
            if world is None:
                assert policy.world is policy.actor and index == 0 and scores is None
            else:
                assert policy.world is not policy.actor and len(scores) == 4
                assert index == scores.index(max(scores))


@pytest.mark.parametrize("enabled", [True, False])
def test_stage2_uses_requested_gradient_checkpointing(trainer, enabled):
    base = trainer.config.base
    base = replace(base, model=replace(base.model, gradient_checkpointing=enabled))
    trainer.config = replace(trainer.config, base=base)
    trainer.resolved = dump_config(trainer.config)
    assert trainer.build_model().gradient_checkpointing is enabled
