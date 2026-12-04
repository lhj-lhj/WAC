"""RoboTwin50 Stage1 data: paired rows, the task-uniform pair stream and malformed inputs.

Regression suite of the data layer, built like ``test_data_dexjoco``: a synthetic index with the
inventory of the released dataset (27500 episodes / 6102603 frames / 50 tasks) is read through
``wac.dataloader.build_dataset`` / ``build_sampler`` and compared with ``data_goldens.ROBOTWIN``.

Not covered: joint files and caches of all but three probe episodes (the manifest alone drives the
index and the sampler), the HDF5 sources, and AE / text encoding.
"""
import itertools
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

import data_fixtures as fx
from data_goldens import ROBOTWIN as GOLDEN
from wac.dataloader import build_dataset
from wac.dataloader.base import FeatureNormalizer
from wac.dataloader.paired import PairIndex, check_pair_observations, validate_pairs

LOSSES = dict(image_loss=0.5, action_loss=1.0, future_state_loss=0.4, reward_loss=0.1, cont_loss=0.1,
              value_loss=0.1, q_loss=0.0)
DATA = dict(terminal_fraction=0.02, context_tokens=128)
OPTIMIZATION = dict(seed=42, gpus=list(range(8)), microbatch=48, global_batch=384)


def variant(*, smoothing: bool, aggregation: str = "frame") -> dict:
    reward = dict(mode="linear_mse", smoothing=fx.GAUSSIAN) if smoothing else dict(mode="bce")
    return dict(data=DATA, optimization=OPTIMIZATION, objectives=dict(
        loss_weights=LOSSES, td=dict(mode="reward_bootstrap", discount_per_pair=.98),
        reward=dict(reward, aggregation=aggregation)))


VARIANTS = {
    "labels": variant(smoothing=False),
    "gaussian": variant(smoothing=True),
    "chunk": variant(smoothing=True, aggregation="endpoint_chunk_sum"),      # the production Stage1 setting
}
# name -> (episode, anchor frame). Episode 0 has 40 frames: 23 is the last anchor with a 16-step chunk.
FRAMES = {
    "long/start": (0, 0), "long/middle": (0, 20), "long/last_full_chunk": (0, 23), "long/tail": (0, 30),
    "long/last": (0, 39), "short/start": (1, 0), "short/last": (1, 16),
    "final_episode/start": (27499, 0), "final_episode/last": (27499, 4),
}
ROW_CASES = {f"{name}/{frame}/{role}": (name, frame, role)
             for name in VARIANTS for frame in FRAMES for role in ("anchor", "successor")}
STREAMS = {  # the first is the production batch layout
    "seed42/batch384": dict(seed=42, gpus=8, microbatch=48, global_batch=384, terminal_fraction=0.02),
    "seed7/batch16": dict(seed=7, gpus=2, microbatch=4, global_batch=16, terminal_fraction=0.25),
}


def stream_steps(sampler) -> list[int]:
    """First blocks and the start of the second epoch (later blocks of an epoch replay all earlier ones)."""
    epoch = sampler.blocks_per_epoch
    return [0, 1, 2, 5, epoch, epoch + 1]


def make_bench(root: Path) -> fx.Bench:
    return fx.Bench(fx.build_robotwin(root), "robotwin.json", VARIANTS)


def read_row(bench: fx.Bench, case: str) -> dict:
    name, frame, role = ROW_CASES[case]
    return bench.dataset(name)[PairIndex(bench.index(*FRAMES[frame]), role == "successor")]


def collect(bench: fx.Bench) -> dict:
    """Everything the goldens pin; see ``record_data_goldens.py``."""
    first = {name: next(case for case, (owner, _, _) in ROW_CASES.items() if owner == name) for name in VARIANTS}
    return dict(
        schemas={name: fx.row_schema(read_row(bench, case)) for name, case in first.items()},
        rows={case: fx.row_summary(read_row(bench, case)) for case in ROW_CASES},
        streams={name: fx.stream_summary(sampler, stream_steps(sampler))
                 for name, settings in STREAMS.items() for sampler in [bench.sampler("chunk", **settings)]})


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("DEXRSI_LANGUAGE_CACHE_ROOT", raising=False)
        yield make_bench(tmp_path_factory.mktemp("robotwin"))


# ------------------------------------------------------------------------------------------ goldens
@pytest.mark.parametrize("case", ROW_CASES)
def test_row_is_unchanged(bench, case):
    row = read_row(bench, case)
    assert fx.row_summary(row) == GOLDEN["rows"][case], fx.key_digests(row)
    assert fx.row_schema(row) == GOLDEN["schemas"][ROW_CASES[case][0]]


@pytest.mark.parametrize("name", STREAMS)
def test_stream_is_unchanged(bench, name):
    sampler = bench.sampler("chunk", **STREAMS[name])
    assert fx.stream_summary(sampler, stream_steps(sampler)) == GOLDEN["streams"][name]


def test_goldens_cover_exactly_these_cases():
    assert set(GOLDEN["rows"]) == set(ROW_CASES) and set(GOLDEN["streams"]) == set(STREAMS)
    assert set(GOLDEN["schemas"]) == set(VARIANTS)


# ------------------------------------------------------------------------------------------ stream
@pytest.mark.parametrize("name", STREAMS)
def test_stream_resumes_at_any_step_and_draws_tasks_uniformly(bench, name):
    settings = STREAMS[name]
    sampler, dataset = bench.sampler("chunk", **settings), bench.dataset("chunk")
    epoch = sampler.blocks_per_epoch
    assert epoch == math.ceil(fx.ROBOTWIN_FRAMES / settings["global_batch"])
    full = list(itertools.islice(sampler.stream(0), 8))
    for start in (1, 4):                                              # mid-epoch resume
        assert list(itertools.islice(sampler.stream(start), 3)) == full[start:start + 3]
        assert list(sampler.block(start)) == full[start]
    assert list(itertools.islice(sampler.stream(epoch), 2)) == [list(sampler.block(epoch)), list(sampler.block(epoch + 1))]
    ends = set((dataset.episode_stops - 1).tolist())
    quota = math.ceil(settings["global_batch"] * settings["terminal_fraction"])
    tasks = set()
    for block in full:
        assert len(block) == sampler.block_size == settings["global_batch"]
        assert all(a.anchor == b.anchor and not a.successor and b.successor for a, b in zip(block[::2], block[1::2]))
        anchors = [index.anchor for index in block[::2]]
        assert all(0 <= index < fx.ROBOTWIN_FRAMES for index in anchors)
        assert sum(index in ends for index in anchors) >= quota
        tasks |= {int(np.searchsorted(dataset.episode_stops, index, side="right")) // 550 for index in anchors}
    if settings["global_batch"] >= 256:                               # 8 blocks x 192 anchors reach every task
        assert tasks == set(range(fx.ROBOTWIN_TASKS))


# ------------------------------------------------------------------------------------------ row contract
def expected_observation(fixture, episode: int, frame: int) -> dict:
    """The label-independent part of a frame row, recomputed from the fixture."""
    length = fixture.rows[episode]["length"]
    last = length - 1
    endpoint = min(frame + 16, last)
    steps = frame + np.arange(16)
    qpos = fx.pattern((length, 14), episode + 7)
    state = fx.zscore(qpos, fx.moments(14, 3, zero_std_at=6))
    action = fx.zscore(qpos, fx.moments(14, 4))            # the same joints under the action statistics
    images = fx.latents(length, 288, episode + 7)
    context = torch.from_numpy(fx.pattern((512, 7680), episode + 7)).to(torch.bfloat16)
    tasks = [f"task_{index:02d}" for index in range(fx.ROBOTWIN_TASKS)][::-1]        # manifest order
    return dict(
        context=context[:128], context_mask=torch.arange(128) < 30 + episode % 5,
        current_latents=images[frame], future_latents=images[endpoint],
        state=torch.from_numpy(state[frame]), future_state=torch.from_numpy(state[endpoint]),
        # action k is the joint position observed at frame + k + 1 (the next waypoint), clamped to the
        # last observation; steps without an observed successor are invalid.
        action=torch.from_numpy(action[np.minimum(steps + 1, last)]), action_valid_mask=torch.from_numpy(steps < last),
        action_imitation_mask=torch.ones(16, dtype=torch.bool),
        state_dim_mask=torch.ones(14, dtype=torch.bool), action_dim_mask=torch.ones(14, dtype=torch.bool),
        image_token_mask=torch.ones(288, dtype=torch.bool),
        action_loss_mask=torch.tensor(1.0), cont_loss_mask=torch.tensor(1.0), is_play=torch.tensor(False),
        chunk_horizon=torch.tensor(16), world_horizon=torch.tensor(16),
        task_id=torch.tensor(tasks.index(fixture.rows[episode]["task"])),
        episode_id=torch.tensor(episode), frame_index=torch.tensor(frame),
        # every demonstration succeeds at its last observation
        reward_raw=torch.tensor([float(frame == last)]), cont=torch.tensor([float(frame != last)]))


@pytest.mark.parametrize("name", VARIANTS)
@pytest.mark.parametrize("frame", FRAMES)
def test_pair_follows_the_alignment_and_reward_contract(bench, name, frame):
    episode, index = FRAMES[frame]
    length = bench.fixture.rows[episode]["length"]
    endpoint = min(index + 16, length - 1)
    flat = bench.index(episode, index)
    dataset = bench.dataset(name)
    anchor, successor = dataset[PairIndex(flat, False)], dataset[PairIndex(flat, True)]
    check_pair_observations(anchor, successor)
    validate_pairs(default_collate([anchor, successor]))
    for row, current, is_anchor in ((anchor, index, True), (successor, endpoint, False)):
        expected = expected_observation(bench.fixture, episode, current)
        if name == "labels":                              # binary labels are served as the reward target
            expected["reward_target"] = expected.pop("reward_raw")
        fx.assert_same(row, expected)
        fx.assert_same(row, dict(td_anchor=torch.tensor(is_anchor), pair_id=torch.tensor(flat),
                              pair_endpoint_frame=torch.tensor(endpoint), source_id=torch.tensor(0),
                              episode_success=torch.tensor(True), current_loss_mask=torch.tensor(True)))
        if name == "gaussian":
            assert float(row["reward_target"]) == pytest.approx(fx.gaussian_reward(current, length), abs=1e-7)
        if name == "chunk":
            # The anchor sums the rewards of its own preceding chunk; the successor those of the
            # transition anchor -> endpoint, which is shorter than 16 at the episode end.
            window = min(16, index) if is_anchor else endpoint - index
            assert int(row["reward_window"]) == window
            assert float(row["reward_target"]) == pytest.approx(fx.chunk_reward(current, length, window), abs=1e-7)
            assert float(row["reward_frame_target"]) == pytest.approx(fx.gaussian_reward(current, length), abs=1e-7)


def test_index_follows_the_manifest(bench):
    dataset = bench.dataset("chunk")
    assert (len(dataset.records), len(dataset)) == (fx.ROBOTWIN_EPISODES, fx.ROBOTWIN_FRAMES)
    assert dataset.episode_starts[:3].tolist() == [0, 40, 57] and int(dataset.episode_stops[-1]) == fx.ROBOTWIN_FRAMES
    assert dataset.image_profile == "g3" and dataset.cache_dir == bench.fixture.cache.resolve()
    assert sorted(dataset.task_episodes) == [f"task_{index:02d}" for index in range(50)]
    assert all(len(episodes) == 550 for episodes in dataset.task_episodes.values())
    assert list(dataset.task_episodes["task_03"]) == list(range(1650, 2200))


def test_normalization_stats_rebuild_the_normalizer(bench):
    entry = bench.dataset("chunk").normalization_stats["default"]
    assert entry == dict(method="zscore", epsilon=1e-8, clip=5.0, stats=fx.robotwin_stats())
    rebuilt = FeatureNormalizer.from_payload(json.loads(json.dumps(entry)))
    qpos = fx.pattern((40, 14), 7)
    row = bench.dataset("chunk")[PairIndex(bench.index(0, 20), False)]
    assert torch.equal(row["state"], torch.from_numpy(rebuilt.normalize_state(qpos[20])))
    assert torch.equal(row["action"], torch.from_numpy(rebuilt.normalize_action(qpos[21:37])))


# ------------------------------------------------------------------------------------------ malformed inputs
def clone_dataset(fixture, root: Path) -> SimpleNamespace:
    (root / "meta").mkdir(parents=True)
    for name in ("meta/manifest.json", "meta/stats.json"):
        shutil.copy(fixture.dataset / name, root / name)
    return SimpleNamespace(dataset=root, cache=fixture.cache)


def swap_episode_ids(manifest: dict) -> None:
    manifest["episodes"][3]["episode_id"], manifest["episodes"][4]["episode_id"] = 4, 3


INDEX_ERRORS = {
    "no task list": (lambda m: m.pop("tasks"), "Malformed RoboTwin manifest"),
    "task missing from the list": (lambda m: m["tasks"].remove("task_07"), "Malformed RoboTwin manifest"),
    "entry without a length": (lambda m: m["episodes"][5].pop("length"), "need an integer episode_id and length"),
    "episode ids out of order": (swap_episode_ids, "ordered by episode_id"),
    "empty episode": (lambda m: m["episodes"][5].update(length=0), "at least one observation"),
}
STATS_ERRORS = {
    "thirteen joints": (lambda s: s["action"].update(std=s["action"]["std"][:13]), "action.std: need 14"),
    "nonfinite": (lambda s: s["observation.state"]["mean"].__setitem__(2, float("inf")), "observation.state.mean"),
    "negative std": (lambda s: s["action"]["std"].__setitem__(0, -0.5), "action.std"),
    "another epsilon": (lambda s: s.update(normalization={"epsilon": 1e-6, "clip": 5.0}), "computed for normalization"),
}


@pytest.mark.parametrize("case", INDEX_ERRORS)
def test_malformed_index_is_rejected(bench, tmp_path, case):
    change, message = INDEX_ERRORS[case]
    source = clone_dataset(bench.fixture, tmp_path / "dataset")
    fx.edit_json(source.dataset / "meta/manifest.json", change)
    with pytest.raises(ValueError, match=message):
        build_dataset(fx.train_config("robotwin.json", source, **VARIANTS["chunk"]))


@pytest.mark.parametrize("case", STATS_ERRORS)
def test_malformed_statistics_are_rejected(bench, tmp_path, case):
    change, message = STATS_ERRORS[case]
    source = clone_dataset(bench.fixture, tmp_path / "dataset")
    fx.edit_json(source.dataset / "meta/stats.json", change)
    with pytest.raises(ValueError, match=message):
        build_dataset(fx.train_config("robotwin.json", source, **VARIANTS["chunk"]))


def test_index_types_bounds_and_episode_files(bench, tmp_path):
    dataset = bench.dataset("chunk")
    with pytest.raises(ValueError, match="[Pp]aired"):
        dataset[0]
    for index in (-1, fx.ROBOTWIN_FRAMES):
        with pytest.raises(IndexError):
            dataset[PairIndex(index, False)]
    with pytest.raises(FileNotFoundError, match="episode_000002.npy"):         # only the probe episodes have files
        dataset[PairIndex(bench.index(2, 0), False)]

    def linked(name, kinds):
        cache = tmp_path / name
        for kind in kinds:
            (cache / kind).mkdir(parents=True)
            (cache / f"{kind}/episode_000001.pt").symlink_to(bench.fixture.cache / f"{kind}/episode_000001.pt")
        source = SimpleNamespace(dataset=bench.fixture.dataset, cache=cache)
        return build_dataset(fx.train_config("robotwin.json", source, **VARIANTS["chunk"]))
    index = PairIndex(bench.index(1, 0), False)
    with pytest.raises(FileNotFoundError, match="images/episode_000001.pt"):
        linked("no_images", ["text"])[index]
    with pytest.raises(FileNotFoundError, match="text/episode_000001.pt"):
        linked("no_text", ["images"])[index]
    wrong = tmp_path / "wrong_tokens"
    (wrong / "text").mkdir(parents=True)
    (wrong / "text/episode_000001.pt").symlink_to(bench.fixture.cache / "text/episode_000001.pt")
    fx.write_latents(wrong, 1, fx.latents(17, 768, 1))                           # latents of another image profile
    source = SimpleNamespace(dataset=bench.fixture.dataset, cache=wrong)
    with pytest.raises(ValueError, match=r"expected bfloat16 \[17, 288, 128\] for profile g3"):
        build_dataset(fx.train_config("robotwin.json", source, **VARIANTS["chunk"]))[index]

    # joint files of the wrong shape
    source = clone_dataset(bench.fixture, tmp_path / "dataset")
    joints = tmp_path / "short.npy"
    np.save(joints, fx.pattern((16, 14), 1))
    fx.edit_json(source.dataset / "meta/manifest.json", lambda m: m["episodes"][1].update(qpos_path=str(joints)))
    with pytest.raises(ValueError, match=r"expected \[17, 14\], got \[16, 14\]"):
        build_dataset(fx.train_config("robotwin.json", source, **VARIANTS["chunk"]))[index]
