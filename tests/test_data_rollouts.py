"""Policy-rollout data of adaptation and RL: rollout rows, real transitions and their index streams.

Regression suite of ``wac.dataloader.rollout_*`` and ``rollouts``. Synthetic DexJoCo and RoboTwin
rollout collections (``data_fixtures.build_*_rollouts``) are read next to the expert fixtures of
the pretraining suites through ``real_sources``; rows and sampled index streams are compared with
``data_goldens.ROLLOUTS``.

Not covered: real collections and their videos, and the world/value relabelling of
``wac.train.adaptation.world_value``.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import data_fixtures as fx
from data_goldens import ROLLOUTS as GOLDEN
from wac.dataloader.base import FeatureNormalizer
from wac.dataloader.paired import check_pair_observations
from wac.dataloader.rollout_dexjoco import DexJoCoRolloutDataset
from wac.dataloader.rollouts import BalancedFrames, PairedFrames, RealTransitions, TaskBalancedFrames, real_sources
from wac.dataloader.task_selection import TaskSelection

ROBOTWIN_TASKS = ("task_00", "task_03")
# name -> (source, episode, frame); source 0 is the expert dataset, 1 the rollouts.
DEXJOCO_FRAMES = {
    "expert/middle": (0, 0, 30), "expert/last": (0, 0, 69), "expert/bimanual": (0, 500, 20),
    "success/start": (1, 0, 0), "success/tail": (1, 0, 20), "success/last": (1, 0, 29),
    "failure/start": (1, 1, 0), "failure/before_last": (1, 1, 18), "failure/last": (1, 1, 19),
    "bimanual_success/last": (1, 250, 24), "bimanual_failure/middle": (1, 251, 8), "final_episode/last": (1, 399, 4),
}
ROBOTWIN_FRAMES = {
    "expert/start": (0, 0, 0), "expert/last": (0, 0, 39), "expert/short": (0, 1, 5),
    "success/start": (1, 0, 0), "success/last": (1, 0, 29), "failure/tail": (1, 1, 10), "failure/last": (1, 1, 19),
    "other_task/middle": (1, 2, 10), "final_episode/last": (1, 3, 4),
}
# Current frames of real transitions (a failed rollout's last frame is an endpoint only).
TRANSITIONS = ("expert/middle", "expert/last", "success/tail", "success/last", "failure/start", "failure/before_last",
               "bimanual_failure/middle")
STREAMS = {  # name -> (sampler, settings, rows per draw)
    "balanced/seed42/rank0": (BalancedFrames, dict(seed=42, rank=0, world_size=8, terminal_fraction=0.02), 32),
    "balanced/seed7/rank3": (BalancedFrames, dict(seed=7, rank=3, world_size=8, terminal_fraction=0.25), 32),
    "paired/seed42/rank0": (PairedFrames, dict(seed=42, rank=0, world_size=8, terminal_fraction=0.02), 16),
    "paired/seed7/rank3": (PairedFrames, dict(seed=7, rank=3, world_size=8, terminal_fraction=0.25), 16),
    "tasks/seed42/rank0": (TaskBalancedFrames, dict(seed=42, rank=0, world_size=8, tasks=fx.DEXJOCO_TASKS), 32),
    "tasks/seed7/rank3": (TaskBalancedFrames, dict(seed=7, rank=3, world_size=8, tasks=fx.DEXJOCO_TASKS), 32),
}
DRAWS = 4


def make_bench(root: Path) -> SimpleNamespace:
    """Expert and rollout sources of both simulation profiles, and the real transitions over them."""
    dexjoco = fx.build_dexjoco(root / "dexjoco")
    rollouts = fx.build_dexjoco_rollouts(root / "dexjoco_rollouts")
    base = fx.train_config("dexjoco.json", dexjoco, data=dict(context_tokens=76))
    dexjoco_sources = real_sources(base, eval_dataset=rollouts.root)
    robotwin = fx.build_robotwin(root / "robotwin")
    robotwin_rollouts = fx.build_robotwin_rollouts(root / "robotwin_rollouts")
    base = fx.train_config("robotwin.json", robotwin)
    locations = dict(eval_cache=robotwin_rollouts.cache, dataset_meta=robotwin_rollouts.metadata,
                     expert_text_cache=robotwin.cache)
    robotwin_sources = real_sources(base, eval_dataset=robotwin_rollouts.dataset, robotwin=locations)
    selected = real_sources(base, eval_dataset=robotwin_rollouts.dataset, include_tasks=ROBOTWIN_TASKS,
                            robotwin=locations)
    return SimpleNamespace(
        fixtures=SimpleNamespace(dexjoco=dexjoco, rollouts=rollouts, robotwin=robotwin),
        sources=dict(dexjoco=dexjoco_sources, robotwin=robotwin_sources),
        transitions=dict(
            labels=RealTransitions(*dexjoco_sources), gaussian=RealTransitions(*dexjoco_sources, reward_smoothing=fx.GAUSSIAN),
            robotwin=RealTransitions(*selected, reward_smoothing=fx.GAUSSIAN)))


def frame_index(source, episode: int, frame: int) -> int:
    source.open()
    return int(source.episode_starts[episode]) + frame


def transition_index(dataset: RealTransitions, source: int, episode: int, frame: int) -> int:
    """Index of a current frame among the real transitions (failed last frames are not counted)."""
    stops = dataset.current_stops[source]
    return (dataset.source_lengths[0] if source else 0) + (stops[episode - 1] if episode else 0) + frame


def source_row(bench, profile: str, name: str) -> dict:
    source, episode, frame = (DEXJOCO_FRAMES if profile == "dexjoco" else ROBOTWIN_FRAMES)[name]
    dataset = bench.sources[profile][source]
    return dataset[frame_index(dataset, episode, frame)]


def transition(bench, variant: str, name: str, *, pair: bool = False):
    dataset = bench.transitions[variant]
    index = transition_index(dataset, *DEXJOCO_FRAMES[name])
    return dataset.pair(index) if pair else dataset[index]


def draws(bench, name: str) -> list[str]:
    sampler_class, settings, count = STREAMS[name]
    sampler = sampler_class(bench.transitions["labels"], **settings)
    return [fx.block_digest(sampler.sample_indices(count).tolist()) for _ in range(DRAWS)]


def collect(bench) -> dict:
    """Everything the goldens pin; see ``record_data_goldens.py``."""
    rows = {f"{profile}/{name}": fx.row_summary(source_row(bench, profile, name))
            for profile, frames in (("dexjoco", DEXJOCO_FRAMES), ("robotwin", ROBOTWIN_FRAMES)) for name in frames}
    for variant in ("labels", "gaussian"):
        for name in TRANSITIONS:
            rows[f"transition/{variant}/{name}"] = fx.row_summary(transition(bench, variant, name))
            anchor, successor = transition(bench, variant, name, pair=True)
            rows[f"pair/{variant}/{name}/anchor"] = fx.row_summary(anchor)
            rows[f"pair/{variant}/{name}/successor"] = fx.row_summary(successor)
    robotwin = bench.transitions["robotwin"]
    for index in (0, 39, robotwin.source_lengths[0], len(robotwin) - 1):       # expert episode 0; first / last rollout frame
        rows[f"transition/robotwin/{index}"] = fx.row_summary(robotwin[index])
    return dict(
        schemas={"dexjoco/rollout": fx.row_schema(source_row(bench, "dexjoco", "success/start")),
                 "robotwin/expert": fx.row_schema(source_row(bench, "robotwin", "expert/start")),
                 "robotwin/rollout": fx.row_schema(source_row(bench, "robotwin", "success/start")),
                 "transition/gaussian": fx.row_schema(transition(bench, "gaussian", "success/tail")),
                 "pair/gaussian": fx.row_schema(transition(bench, "gaussian", "success/tail", pair=True)[1])},
        rows=rows, streams={name: draws(bench, name) for name in STREAMS})


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("DEXRSI_LANGUAGE_CACHE_ROOT", raising=False)
        yield make_bench(tmp_path_factory.mktemp("rollouts"))


@pytest.fixture(scope="module")
def actual(bench):
    return collect(bench)


# ------------------------------------------------------------------------------------------ goldens
@pytest.mark.parametrize("section", ["schemas", "rows", "streams"])
def test_goldens_cover_exactly_these_cases(actual, section):
    assert set(actual[section]) == set(GOLDEN[section])


@pytest.mark.parametrize("case", sorted(GOLDEN["rows"]))
def test_row_is_unchanged(actual, case):
    assert actual["rows"][case] == GOLDEN["rows"][case]


@pytest.mark.parametrize("case", sorted(GOLDEN["schemas"]))
def test_schema_is_unchanged(actual, case):
    assert actual["schemas"][case] == GOLDEN["schemas"][case]


@pytest.mark.parametrize("name", sorted(GOLDEN["streams"]))
def test_stream_is_unchanged(actual, name):
    assert actual["streams"][name] == GOLDEN["streams"][name]


# ------------------------------------------------------------------------------------------ row contract
@pytest.mark.parametrize("name", [name for name, (source, _, _) in DEXJOCO_FRAMES.items() if source])
def test_dexjoco_rollout_row_follows_the_expert_layout_with_recorded_outcomes(bench, name):
    _, episode, frame = DEXJOCO_FRAMES[name]
    length, success = fx.DEXJOCO_ROLLOUT_PROBES[episode]
    task = fx.DEXJOCO_TASKS[episode // 50]
    bimanual = task.startswith("bimanual_")
    last = length - 1
    endpoint = min(frame + 16, last)
    steps = frame + np.arange(16)
    state = fx.pattern((length, 46 if bimanual else 23), episode + 2000)
    action = fx.pattern((last, 44 if bimanual else 22), episode + 3000)        # one command per transition
    if bimanual:
        state = np.concatenate((state[:, :7], state[:, 14:30], state[:, 7:14], state[:, 30:46]), -1)
    else:
        state = np.concatenate((state, np.zeros_like(state)), -1)
        action = np.concatenate((action, np.zeros_like(action)), -1)
    state_mask, action_mask = np.arange(46) < (46 if bimanual else 23), np.arange(44) < (44 if bimanual else 22)
    state = fx.zscore(state, fx.moments(46, 1, zero_std_at=5)) * state_mask
    action = fx.zscore(action, fx.moments(44, 2, zero_std_at=9)) * action_mask
    images = fx.latents(length, 768, episode + 2000, present_tokens=None if bimanual else 512)
    context = torch.from_numpy(fx.pattern((512, 7680), episode + 2000)).to(torch.bfloat16)
    row = source_row(bench, "dexjoco", name)
    fx.assert_same(row, dict(
        context=context[:76], context_mask=torch.arange(76) < 25 + episode % 5,
        current_latents=images[frame], future_latents=images[endpoint],
        state=torch.from_numpy(state[frame]), future_state=torch.from_numpy(state[endpoint]),
        action=torch.from_numpy(action[np.minimum(steps, last - 1)]), action_valid_mask=torch.from_numpy(steps < last),
        state_dim_mask=torch.from_numpy(state_mask), action_dim_mask=torch.from_numpy(action_mask),
        image_token_mask=torch.arange(768) < (768 if bimanual else 512),
        # rollouts are never imitated; a failed rollout continues at every frame, a success ends at its last
        action_loss_mask=torch.tensor(0.0), cont_loss_mask=torch.tensor(1.0), is_play=torch.tensor(False),
        reward_target=torch.tensor([float(success and frame == last)]),
        cont=torch.tensor([float(not (success and frame == last))]),
        chunk_horizon=torch.tensor(16), world_horizon=torch.tensor(16),
        task_id=torch.tensor(fx.DEXJOCO_NINE_TASKS.index(task)), episode_id=torch.tensor(episode),
        frame_index=torch.tensor(frame)))
    assert len(row) == 21


@pytest.mark.parametrize("name", ROBOTWIN_FRAMES)
def test_robotwin_frame_row_follows_the_alignment_contract(bench, name):
    source, episode, frame = ROBOTWIN_FRAMES[name]
    tasks = [f"task_{index:02d}" for index in range(50)][::-1]
    if source:      # rollout: recorded states and commanded joint targets, one per transition
        task, length, success = fx.ROBOTWIN_ROLLOUTS[episode]
        states, targets = fx.pattern((length, 14), episode + 400), fx.pattern((length - 1, 14), episode + 500)
        seed, valid_tokens = episode + 400, 33 + episode
    else:           # expert: the next observed joint position is the action
        task, length, success = f"task_{episode // 550:02d}", fx.ROBOTWIN_PROBES[episode], True
        states = fx.pattern((length, 14), episode + 7)
        targets, seed, valid_tokens = states[1:], episode + 7, 30 + episode % 5
    last = length - 1
    endpoint = min(frame + 16, last)
    steps = frame + np.arange(16)
    state = fx.zscore(states, fx.moments(14, 3, zero_std_at=6))
    action = fx.zscore(targets, fx.moments(14, 4))
    images = fx.latents(length, 288, seed)
    context = torch.from_numpy(fx.pattern((512, 7680), seed)).to(torch.bfloat16)
    fx.assert_same(source_row(bench, "robotwin", name), dict(
        context=context[:128], context_mask=torch.arange(128) < valid_tokens,
        current_latents=images[frame], future_latents=images[endpoint],
        state=torch.from_numpy(state[frame]), future_state=torch.from_numpy(state[endpoint]),
        action=torch.from_numpy(action[np.minimum(steps, last - 1)]), action_valid_mask=torch.from_numpy(steps < last),
        action_imitation_mask=torch.full((16,), not source, dtype=torch.bool),
        state_dim_mask=torch.ones(14, dtype=torch.bool), action_dim_mask=torch.ones(14, dtype=torch.bool),
        image_token_mask=torch.ones(288, dtype=torch.bool),
        action_loss_mask=torch.tensor(float(not source)), cont_loss_mask=torch.tensor(1.0),
        is_play=torch.tensor(bool(source)),
        reward_target=torch.tensor([float(success and frame == last)]),
        cont=torch.tensor([float(not (success and frame == last))]),
        chunk_horizon=torch.tensor(16), world_horizon=torch.tensor(16), task_id=torch.tensor(tasks.index(task)),
        episode_id=torch.tensor(episode), frame_index=torch.tensor(frame)))


def test_real_transitions_count_every_frame_but_the_last_of_a_failure(bench):
    dataset = bench.transitions["labels"]
    expert, rollouts = dataset.sources
    failures = sum(not outcome for outcome in rollouts.stage2_verified_outcomes)
    assert dataset.source_lengths == (len(expert), len(rollouts) - failures) and failures > 100
    assert len(rollouts.records) == 400 and rollouts.stage2_verified_outcomes[:2] == [True, False]
    for name in TRANSITIONS:
        anchor, successor = transition(bench, "gaussian", name, pair=True)
        check_pair_observations(anchor, successor)
        source, episode, frame = DEXJOCO_FRAMES[name]
        length = int(dataset.sources[source].records[episode].length)
        success = bool(source == 0 or rollouts.stage2_verified_outcomes[episode])
        assert int(anchor["source_id"]) == source and bool(anchor["episode_success"]) == success
        assert int(successor["frame_index"]) == min(frame + 16, length - 1)
        # the last frame of a failed rollout is a target only
        failed_end = not success and int(successor["frame_index"]) == length - 1
        assert bool(successor["current_loss_mask"]) == (not failed_end) and bool(anchor["current_loss_mask"])
        assert float(anchor["reward_target"]) == pytest.approx(
            fx.gaussian_reward(frame, length) if success else 0.0, abs=1e-7)
    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_task_selection_keeps_original_rows_and_task_ids(bench):
    dataset = bench.transitions["robotwin"]
    expert, rollouts = dataset.sources
    assert [len(source.records) for source in dataset.sources] == [1100, 4]
    assert {record.task for record in expert.records} == set(ROBOTWIN_TASKS)
    assert rollouts.stage2_verified_outcomes == [True, False, True, False]
    assert expert.records[550].episode_id == 1650                 # the first demonstration of task_03
    row = expert[39]                                              # rows and ids are those of the full source
    assert fx.row_digest(row) == fx.row_digest(bench.sources["robotwin"][0][39])
    assert int(row["task_id"]) == 49 and float(row["action_loss_mask"]) == 1.0
    with pytest.raises(ValueError, match="task selection"):
        TaskSelection(bench.sources["robotwin"][0], ("task_00", "unknown"))


@pytest.mark.parametrize("name", STREAMS)
def test_stream_restores_from_its_state(bench, name):
    sampler_class, settings, count = STREAMS[name]
    sampler = sampler_class(bench.transitions["labels"], **settings)
    sampler.sample_indices(count)
    state = sampler.state_dict()
    expected = [sampler.sample_indices(count).tolist() for _ in range(2)]
    sampler.load_state_dict(state)
    assert [sampler.sample_indices(count).tolist() for _ in range(2)] == expected
    assert all(0 <= index < len(bench.transitions["labels"]) for draw in expected for index in draw)


# ------------------------------------------------------------------------------------------ statistics and malformed inputs
def test_rollout_sources_share_the_expert_statistics(bench):
    for profile, stats in (("dexjoco", fx.dexjoco_stats()), ("robotwin", fx.robotwin_stats())):
        expert, rollouts = bench.sources[profile]
        entry = expert.normalization_stats["default"]
        assert entry == rollouts.normalization_stats["default"] == dict(method="zscore", epsilon=1e-8, clip=5.0, stats=stats)
        FeatureNormalizer.from_payload(json.loads(json.dumps(entry)))
    assert bench.transitions["gaussian"].normalization_stats == bench.sources["dexjoco"][0].normalization_stats
    assert bench.transitions["robotwin"].normalization_stats == bench.sources["robotwin"][0].normalization_stats


def test_merged_collection_is_read_like_a_single_run(bench, tmp_path):
    """A collection that merges runs lists its episodes with merged ids and paths; nothing else differs."""
    rows = [dict(row, final=f"runs/seed0/{row['final']}") for row in bench.fixtures.rollouts.rows[:3]]
    fx.write_json(tmp_path / "DATASET_COMPLETE.json", dict(schema="dexrsiv2-eval-collection-mixed8-v1", episodes=rows))
    (tmp_path / "runs/seed0").mkdir(parents=True)
    (tmp_path / "runs/seed0/runs").symlink_to(bench.fixtures.rollouts.root / "runs", target_is_directory=True)
    (tmp_path / "cache").symlink_to(bench.fixtures.rollouts.cache, target_is_directory=True)
    stats = bench.fixtures.dexjoco.dataset / "meta/stats.json"
    merged = DexJoCoRolloutDataset(tmp_path, stats_path=stats, context_tokens=76)
    assert len(merged.records) == 0 and len(merged) == 30 + 20 + 4       # opened on first use
    assert fx.row_digest(merged[29]) == fx.row_digest(source_row(bench, "dexjoco", "success/last"))


def rollout_copy(bench, root: Path) -> Path:
    source = bench.fixtures.rollouts.root
    root.mkdir()
    for name in ("runs", "cache"):
        (root / name).symlink_to(source / name, target_is_directory=True)
    fx.write_json(root / "DATASET_COMPLETE.json", json.loads((source / "DATASET_COMPLETE.json").read_text()))
    return root


ROLLOUT_ERRORS = {
    "no episode list": (lambda m: m.pop("episodes"), "Malformed rollout entry"),
    "entry without an outcome": (lambda m: m["episodes"][4].pop("success"), "Malformed rollout entry"),
    "outcome that is not boolean": (lambda m: m["episodes"][4].update(success=1), "boolean success"),
    "episode id gap": (lambda m: m["episodes"][4].update(episode_id=7), "episode_id = position"),
    "one-frame rollout": (lambda m: m["episodes"][4].update(length=1), "at least two frames"),
    "unknown task": (lambda m: m["episodes"][4].update(task="pinch_tongs"), "Unadmitted task"),
}


@pytest.mark.parametrize("case", ROLLOUT_ERRORS)
def test_malformed_rollout_index_is_rejected(bench, tmp_path, case):
    change, message = ROLLOUT_ERRORS[case]
    root = rollout_copy(bench, tmp_path / "rollouts")
    fx.edit_json(root / "DATASET_COMPLETE.json", change)
    with pytest.raises(ValueError, match=message):
        DexJoCoRolloutDataset(root, stats_path=bench.fixtures.dexjoco.dataset / "meta/stats.json").open()


def test_trajectory_must_match_its_entry(bench, tmp_path):
    root = rollout_copy(bench, tmp_path / "rollouts")
    stats = bench.fixtures.dexjoco.dataset / "meta/stats.json"
    # episode 0 is recorded as a 30-frame success
    fx.edit_json(root / "DATASET_COMPLETE.json", lambda m: m["episodes"][0].update(length=29))
    with pytest.raises(ValueError, match=r"29 frames of click_mouse cannot have state \[30, 23\]"):
        DexJoCoRolloutDataset(root, stats_path=stats, context_tokens=76)[0]
    fx.edit_json(root / "DATASET_COMPLETE.json", lambda m: m["episodes"][0].update(length=30, success=False))
    with pytest.raises(ValueError, match="contradict the recorded outcome"):
        DexJoCoRolloutDataset(root, stats_path=stats, context_tokens=76)[0]
    fx.edit_json(root / "DATASET_COMPLETE.json", lambda m: m["episodes"][0].update(success=True, final="runs/absent/FINAL.json"))
    with pytest.raises(FileNotFoundError, match="trajectory.npz"):
        DexJoCoRolloutDataset(root, stats_path=stats, context_tokens=76)[0]
    with pytest.raises(FileNotFoundError, match="images/episode_000002.pt"):      # recorded, but never encoded
        bench.sources["dexjoco"][1][frame_index(bench.sources["dexjoco"][1], 2, 0)]


def test_robotwin_rollout_files_are_checked(bench, tmp_path):
    expert, rollouts = bench.sources["robotwin"]
    with pytest.raises(IndexError):
        rollouts[len(rollouts)]
    with pytest.raises(FileNotFoundError, match="episode_000002.npy"):
        expert[frame_index(expert, 2, 0)]
    metadata = tmp_path / "metadata"
    manifest = json.loads((rollouts.metadata / "manifest.json").read_text())
    manifest["episodes"][0]["length"] = 31                           # the file holds 30 states
    fx.write_json(metadata / "manifest.json", manifest)
    changed = type(rollouts)(rollouts.root, rollouts.cache_dir, rollouts.stats_path, expert=False, metadata=metadata)
    with pytest.raises(ValueError, match=r"expected states \[31, 14\] and 30 actions"):
        changed[0]
    manifest["episodes"][1]["success"] = "no"
    fx.write_json(metadata / "manifest.json", manifest)
    with pytest.raises(ValueError, match="boolean success"):
        type(rollouts)(rollouts.root, rollouts.cache_dir, rollouts.stats_path, expert=False, metadata=metadata).open()
