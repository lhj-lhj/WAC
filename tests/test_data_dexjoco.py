"""DexJoCo mixed8 Stage1 data: row contents, index streams and malformed inputs.

Regression suite of the data layer. A synthetic eight-task dataset (``data_fixtures.build_dexjoco``)
is read through the production entry points ``wac.dataloader.build_dataset`` / ``build_sampler``; rows and
sampler blocks are compared with the goldens in ``data_goldens.DEXJOCO`` (exact bits), and with an
independent reading of the fixture that spells out the row contract.

Not covered: the real 800-episode inventory and its videos, AE / text encoding (the caches here hold
synthetic latents), and dataloader workers.
"""
import itertools
import json
import logging
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

import data_fixtures as fx
from data_goldens import DEXJOCO as GOLDEN
from wac.dataloader import build_dataset
from wac.dataloader.base import FeatureNormalizer
from wac.dataloader.paired import PairIndex, check_pair_observations, validate_pairs

LOSSES = dict(image_loss=0.5, action_loss=1.0, future_state_loss=0.4, reward_loss=0.1, cont_loss=0.1)
DATA = dict(terminal_fraction=0.02, context_tokens=76)
OPTIMIZATION = dict(seed=42, gpus=list(range(8)), microbatch=32, global_batch=256)


def objectives(*, paired: bool, smoothing: bool, aggregation: str = "frame") -> dict:
    reward = dict(mode="linear_mse", smoothing=fx.GAUSSIAN) if smoothing else dict(mode="bce")
    return dict(loss_weights=dict(LOSSES, value_loss=0.1, q_loss=0.0) if paired else LOSSES,
                td=dict(mode="reward_bootstrap", discount_per_pair=.99) if paired else dict(mode="off"),
                reward=dict(reward, aggregation=aggregation))


def variant(**reward) -> dict:
    return dict(data=DATA, optimization=OPTIMIZATION, objectives=objectives(**reward))


VARIANTS = {
    "labels": variant(paired=False, smoothing=False),                       # sealed binary labels
    "gaussian": variant(paired=False, smoothing=True),                      # Gaussian frame targets
    "chunk": variant(paired=False, smoothing=True, aggregation="endpoint_chunk_sum"),
    "paired_labels": variant(paired=True, smoothing=False),
    "paired_gaussian": variant(paired=True, smoothing=True),                # the production Stage1 setting
    "paired_chunk": variant(paired=True, smoothing=True, aggregation="endpoint_chunk_sum"),
}
PAIRED = tuple(name for name in VARIANTS if name.startswith("paired"))
# name -> (episode, frame). Episode 0 has 70 frames (last = 69), so frames < 21 lie before the 48-frame
# Gaussian window, 53 is the last frame with a complete 16-step chunk and 60 has a 9-step tail.
FRAMES = {
    "single/start": (0, 0), "single/before_window": (0, 5), "single/middle": (0, 30),
    "single/last_full_chunk": (0, 53), "single/tail": (0, 60), "single/last": (0, 69),
    "short/start": (1, 0), "short/last": (1, 19),
    "minimal/start": (2, 0), "minimal/last": (2, 1),
    "bimanual/start": (500, 0), "bimanual/middle": (500, 20), "bimanual/last": (500, 39),
    "final_episode/start": (799, 0), "final_episode/last": (799, 16),
}
ROW_CASES = {
    f"{name}/{frame}{role}": (name, frame, role)
    for name in VARIANTS for frame in FRAMES
    for role in (("/anchor", "/successor") if name in PAIRED else ("",))
}
STREAMS = {  # name -> (variant, sampler settings); the first of each kind is the production batch layout
    "frames/seed42/batch256": ("gaussian", dict(seed=42, gpus=8, microbatch=32, global_batch=256, terminal_fraction=0.02)),
    "frames/seed7/batch16": ("gaussian", dict(seed=7, gpus=2, microbatch=4, global_batch=16, terminal_fraction=0.25)),
    "pairs/seed42/batch256": ("paired_gaussian", dict(seed=42, gpus=8, microbatch=32, global_batch=256, terminal_fraction=0.02)),
    "pairs/seed7/batch16": ("paired_gaussian", dict(seed=7, gpus=2, microbatch=4, global_batch=16, terminal_fraction=0.25)),
}


def stream_steps(sampler) -> list[int]:
    """Steps pinned per stream: the first blocks, an epoch boundary and a later epoch."""
    epoch = sampler.blocks_per_epoch
    return [0, 1, 2, epoch - 1, epoch, epoch + 1, 2 * epoch + 3]


def make_bench(root: Path) -> fx.Bench:
    return fx.Bench(fx.build_dexjoco(root), "dexjoco.json", VARIANTS)


def read_row(bench: fx.Bench, case: str) -> dict:
    name, frame, role = ROW_CASES[case]
    index = bench.index(*FRAMES[frame])
    return bench.dataset(name)[PairIndex(index, role == "/successor") if role else index]


def collect(bench: fx.Bench) -> dict:
    """Everything the goldens pin; ``data_fixtures.main`` writes it to ``data_goldens.py``."""
    first = {name: next(case for case, (owner, _, _) in ROW_CASES.items() if owner == name) for name in VARIANTS}
    return dict(
        schemas={name: fx.row_schema(read_row(bench, case)) for name, case in first.items()},
        rows={case: fx.row_summary(read_row(bench, case)) for case in ROW_CASES},
        streams={name: fx.stream_summary(sampler, stream_steps(sampler))
                 for name, (owner, settings) in STREAMS.items()
                 for sampler in [bench.sampler(owner, **settings)]})


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("DEXRSI_LANGUAGE_CACHE_ROOT", raising=False)
        yield make_bench(tmp_path_factory.mktemp("dexjoco"))


# ------------------------------------------------------------------------------------------ goldens
@pytest.mark.parametrize("case", ROW_CASES)
def test_row_is_unchanged(bench, case):
    row = read_row(bench, case)
    assert fx.row_summary(row) == GOLDEN["rows"][case], fx.key_digests(row)
    assert fx.row_schema(row) == GOLDEN["schemas"][ROW_CASES[case][0]]


@pytest.mark.parametrize("name", STREAMS)
def test_stream_is_unchanged(bench, name):
    owner, settings = STREAMS[name]
    sampler = bench.sampler(owner, **settings)
    assert fx.stream_summary(sampler, stream_steps(sampler)) == GOLDEN["streams"][name]


def test_goldens_cover_exactly_these_cases():
    assert set(GOLDEN["rows"]) == set(ROW_CASES) and set(GOLDEN["streams"]) == set(STREAMS)
    assert set(GOLDEN["schemas"]) == set(VARIANTS)


# ------------------------------------------------------------------------------------------ streams
@pytest.mark.parametrize("name", STREAMS)
def test_stream_resumes_at_any_step_and_keeps_its_layout(bench, name):
    owner, settings = STREAMS[name]
    sampler, dataset = bench.sampler(owner, **settings), bench.dataset(owner)
    epoch = sampler.blocks_per_epoch
    assert epoch == math.ceil(len(dataset) / settings["global_batch"])
    full = list(itertools.islice(sampler.stream(0), epoch + 5))
    for start in (1, 3, epoch - 1, epoch, epoch + 2):                   # mid-epoch and across the boundary
        assert list(itertools.islice(sampler.stream(start), 3)) == full[start:start + 3]
        assert list(sampler.block(start)) == full[start]
    ends = set((dataset.episode_stops - 1).tolist())
    quota = math.ceil(settings["global_batch"] * settings["terminal_fraction"])
    for block in full:
        assert len(block) == sampler.block_size == settings["global_batch"]
        if owner in PAIRED:                                             # [anchor, successor] rows stay adjacent
            assert all(a.anchor == b.anchor and not a.successor and b.successor
                       for a, b in zip(block[::2], block[1::2]))
            anchors = [index.anchor for index in block[::2]]
        else:
            anchors = block
        assert all(0 <= index < len(dataset) for index in anchors)
        assert sum(index in ends for index in anchors) >= quota         # terminal quota (counted in anchors)


# ------------------------------------------------------------------------------------------ row contract
def native_vectors(fixture, episode: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Canonical 46-D state / 44-D action of a fixture episode, written out from the layout rules."""
    row = fixture.rows[episode]
    bimanual = row["task"].startswith("bimanual_")
    state = fx.pattern((row["length"], 46 if bimanual else 23), episode)
    action = fx.pattern((row["length"], 44 if bimanual else 22), episode + 1000)
    if bimanual:    # native [right pose 7, left pose 7, right hand 16, left hand 16] -> right arm, then left arm
        state = np.concatenate((state[:, :7], state[:, 14:30], state[:, 7:14], state[:, 30:46]), -1)
    else:           # the absent left arm is zero padding
        state = np.concatenate((state, np.zeros_like(state)), -1)
        action = np.concatenate((action, np.zeros_like(action)), -1)
    return state, action, bimanual


def expected_observation(fixture, episode: int, frame: int) -> dict:
    """The label-independent part of a row, recomputed from the fixture."""
    state, action, bimanual = native_vectors(fixture, episode)
    length = fixture.rows[episode]["length"]
    last = length - 1
    endpoint = min(frame + 16, last)
    steps = frame + np.arange(16)
    state_mask, action_mask = np.arange(46) < (46 if bimanual else 23), np.arange(44) < (44 if bimanual else 22)
    state = fx.zscore(state, fx.moments(46, 1, zero_std_at=5)) * state_mask
    action = fx.zscore(action, fx.moments(44, 2, zero_std_at=9)) * action_mask
    images = fx.latents(length, 768, episode, present_tokens=None if bimanual else 512)
    context = torch.from_numpy(fx.pattern((512, 7680), episode)).to(torch.bfloat16)
    return dict(
        context=context[:76], context_mask=torch.arange(76) < 20 + episode % 7,
        current_latents=images[frame], future_latents=images[endpoint],
        state=torch.from_numpy(state[frame]), future_state=torch.from_numpy(state[endpoint]),
        # action k of the chunk is the command recorded at frame + k; the last observation has no
        # successor, so steps beyond it repeat the last aligned command and are marked invalid.
        action=torch.from_numpy(action[np.minimum(steps, last - 1)]), action_valid_mask=torch.from_numpy(steps < last),
        state_dim_mask=torch.from_numpy(state_mask), action_dim_mask=torch.from_numpy(action_mask),
        image_token_mask=torch.arange(768) < (768 if bimanual else 512),
        action_loss_mask=torch.tensor(1.0), cont_loss_mask=torch.tensor(1.0), is_play=torch.tensor(False),
        chunk_horizon=torch.tensor(16), world_horizon=torch.tensor(16),
        task_id=torch.tensor(fx.DEXJOCO_NINE_TASKS.index(fixture.rows[episode]["task"])),
        episode_id=torch.tensor(episode), frame_index=torch.tensor(frame))


@pytest.mark.parametrize("frame", FRAMES)
def test_row_follows_the_alignment_and_padding_contract(bench, frame):
    episode, index = FRAMES[frame]
    last = bench.fixture.rows[episode]["length"] - 1
    row = bench.dataset("labels")[bench.index(episode, index)]
    fx.assert_same(row, expected_observation(bench.fixture, episode, index))
    assert set(row) == set(expected_observation(bench.fixture, episode, index)) | {"reward_target", "cont"}
    # Expert episodes succeed at their last observation: reward 1 / continuation 0 there only.
    assert row["reward_target"].tolist() == [float(index == last)] and row["cont"].tolist() == [float(index != last)]
    # Absent arm and camera stay exactly zero after normalization.
    assert not row["state"][~row["state_dim_mask"]].any() and not row["action"][:, ~row["action_dim_mask"]].any()
    assert not row["current_latents"][~row["image_token_mask"]].any()


@pytest.mark.parametrize("frame", FRAMES)
def test_reward_targets_only_relabel_the_reward(bench, frame):
    episode, index = FRAMES[frame]
    length = bench.fixture.rows[episode]["length"]
    flat = bench.index(episode, index)
    labels, gaussian, chunk = (bench.dataset(name)[flat] for name in ("labels", "gaussian", "chunk"))
    for row in (gaussian, chunk):
        fx.assert_same(row, {key: value for key, value in labels.items() if key != "reward_target"})
        assert torch.equal(row["reward_raw"], labels["reward_target"])
    assert float(gaussian["reward_target"]) == pytest.approx(fx.gaussian_reward(index, length), abs=1e-7)
    assert set(gaussian) == set(labels) | {"reward_raw"}
    # A chunk target sums the rewards of the (up to) 16 frames that led to this observation.
    assert int(chunk["reward_window"]) == min(16, index)
    assert float(chunk["reward_target"]) == pytest.approx(fx.chunk_reward(index, length, min(16, index)), abs=1e-7)
    assert torch.equal(chunk["reward_frame_target"], gaussian["reward_target"])
    assert set(chunk) == set(gaussian) | {"reward_window", "reward_frame_target"}


def test_gaussian_targets_sum_to_one_per_episode(bench):
    for episode in (0, 1, 2):
        length = bench.fixture.rows[episode]["length"]
        rows = [bench.dataset("gaussian")[bench.index(episode, frame)] for frame in range(length)]
        assert sum(float(row["reward_target"]) for row in rows) == pytest.approx(1.0, abs=1e-6)
        assert sum(float(row["reward_target"]) > 0 for row in rows) == min(length, 49)


@pytest.mark.parametrize("name", PAIRED)
@pytest.mark.parametrize("frame", FRAMES)
def test_pair_is_the_anchor_frame_and_its_chunk_endpoint(bench, name, frame):
    episode, index = FRAMES[frame]
    length = bench.fixture.rows[episode]["length"]
    endpoint = min(index + 16, length - 1)
    flat = bench.index(episode, index)
    paired, frames = bench.dataset(name), bench.dataset(name.removeprefix("paired_"))
    anchor, successor = paired[PairIndex(flat, False)], paired[PairIndex(flat, True)]
    check_pair_observations(anchor, successor)
    validate_pairs(default_collate([anchor, successor]))
    # Both members are ordinary frame rows; only the successor of a chunk-reward pair is relabelled.
    fx.assert_same(anchor, frames[flat])
    relabelled = ("reward_target", "reward_window") if name == "paired_chunk" else ()
    fx.assert_same(successor, {key: value for key, value in frames[bench.index(episode, endpoint)].items()
                            if key not in relabelled})
    for row, is_anchor in ((anchor, True), (successor, False)):
        fx.assert_same(row, dict(td_anchor=torch.tensor(is_anchor), pair_id=torch.tensor(flat),
                              pair_endpoint_frame=torch.tensor(endpoint), source_id=torch.tensor(0),
                              episode_success=torch.tensor(True), current_loss_mask=torch.tensor(True)))
    if name == "paired_chunk":      # reward of the transition anchor -> endpoint: exactly the frames in between
        assert int(successor["reward_window"]) == endpoint - index
        assert float(successor["reward_target"]) == pytest.approx(fx.chunk_reward(endpoint, length, endpoint - index), abs=1e-7)


def test_dataset_reopens_after_close_and_serves_many_episodes(bench):
    dataset = bench.dataset("labels")
    before = [fx.row_digest(dataset[bench.index(episode, 0)]) for episode in fx.DEXJOCO_PROBES]
    dataset.close()
    assert [fx.row_digest(dataset[bench.index(episode, 0)]) for episode in fx.DEXJOCO_PROBES] == before
    assert len(dataset) == bench.fixture.frames and len(dataset.records) == 800
    assert dataset.episode_starts.tolist() == bench.fixture.starts
    assert (dataset.episode_stops - dataset.episode_starts).tolist() == bench.fixture.lengths
    assert dataset.image_profile == "dexjoco_mixed_rgb3" and dataset.cache_dir == bench.fixture.cache.resolve()


# ------------------------------------------------------------------------------------------ tasks and statistics
def test_nine_task_dataset_shares_the_task_ids(tmp_path):
    """The first mixed release had a ninth task; ``task_id`` is the index in that nine-task list."""
    fixture = fx.build_dexjoco(tmp_path, tasks=fx.DEXJOCO_NINE_TASKS, probes={800: 3})
    dataset = build_dataset(fx.train_config("dexjoco.json", fixture, **VARIANTS["labels"]))
    assert len(dataset.records) == 900 and dataset.records[800].task == "bimanual_unlock_ipad"
    row = dataset[fixture.starts[800] + 1]
    assert int(row["task_id"]) == 8 and int(row["episode_id"]) == 800
    fx.assert_same(row, expected_observation(fixture, 800, 1))
    assert fx.DEXJOCO_NINE_TASKS[:8] == fx.DEXJOCO_TASKS       # the eight-task view keeps these ids


def test_normalization_stats_rebuild_the_normalizer(bench):
    """``normalization_stats`` is the statistics file plus the z-score parameters, and suffices on its own."""
    stats = bench.dataset("paired_gaussian").normalization_stats
    assert list(stats) == ["default"] and stats == bench.dataset("labels").normalization_stats
    entry = stats["default"]
    assert {key: entry[key] for key in ("method", "epsilon", "clip")} == dict(method="zscore", epsilon=1e-8, clip=5.0)
    assert entry["stats"] == fx.dexjoco_stats()
    rebuilt = FeatureNormalizer.from_payload(json.loads(json.dumps(entry)))       # as saved with a checkpoint
    state, action, _ = native_vectors(bench.fixture, 500)
    row = bench.dataset("labels")[bench.index(500, 20)]
    assert torch.equal(row["state"], torch.from_numpy(rebuilt.normalize_state(state[20])))
    assert torch.equal(row["action"], torch.from_numpy(rebuilt.normalize_action(action[20:36])))
    restored = rebuilt.denormalize_action(row["action"])
    kept = fx.zscore(action[20:36], fx.moments(44, 2, zero_std_at=9))
    unclipped = torch.from_numpy(np.abs(kept) < 5)
    assert torch.allclose(restored[unclipped], torch.from_numpy(action[20:36])[unclipped], atol=1e-5)


def test_open_logs_the_inventory(bench, caplog):
    with caplog.at_level(logging.INFO, logger="wac.dataloader.base"):
        dataset_with(bench.fixture)
    assert f"800 episodes, {bench.fixture.frames} frames, 8 tasks" in caplog.text


# ------------------------------------------------------------------------------------------ caches
def link_cache(fixture, cache: Path, *, images=(), text=()) -> Path:
    """A cache directory that shares selected episode files of the fixture cache."""
    for kind, episodes in (("images", images), ("text", text)):
        (cache / kind).mkdir(parents=True, exist_ok=True)
        for episode in episodes:
            name = f"{kind}/episode_{episode:06d}.pt"
            (cache / name).symlink_to(fixture.cache / name)
    return cache


def dataset_with(fixture, *, dataset=None, cache=None, name="labels", **sections):
    source = SimpleNamespace(dataset=dataset or fixture.dataset, cache=cache or fixture.cache)
    merged = {**VARIANTS[name], **{key: {**VARIANTS[name].get(key, {}), **value} for key, value in sections.items()}}
    return build_dataset(fx.train_config("dexjoco.json", source, **merged))


def test_language_cache_root_can_be_redirected(bench, tmp_path, monkeypatch):
    """``DEXRSI_LANGUAGE_CACHE_ROOT`` points the per-episode language cache at another root."""
    fx.write_language(tmp_path / "text/episode_000002.pt", seed=999, valid_tokens=11)
    monkeypatch.setenv("DEXRSI_LANGUAGE_CACHE_ROOT", str(tmp_path))
    row = dataset_with(bench.fixture)[bench.index(2, 0)]
    assert torch.equal(row["context"], torch.from_numpy(fx.pattern((512, 7680), 999)).to(torch.bfloat16)[:76])
    assert int(row["context_mask"].sum()) == 11


def test_missing_and_malformed_caches_are_named(bench, tmp_path):
    fixture, index = bench.fixture, bench.index(2, 0)
    with pytest.raises(FileNotFoundError, match="images/episode_000002.pt"):
        dataset_with(fixture, cache=link_cache(fixture, tmp_path / "no_images", text=[2]))[index]
    with pytest.raises(FileNotFoundError, match="text/episode_000002.pt"):
        dataset_with(fixture, cache=link_cache(fixture, tmp_path / "no_text", images=[2]))[index]

    wrong_length = link_cache(fixture, tmp_path / "wrong_length", text=[2])       # latents of a 20-frame episode
    (wrong_length / "images/episode_000002.pt").symlink_to(fixture.cache / "images/episode_000001.pt")
    with pytest.raises(ValueError, match=r"expected bfloat16 \[2, 768, 128\].*got torch.bfloat16 \[20, 768, 128\]"):
        dataset_with(fixture, cache=wrong_length)[index]

    other_profile = link_cache(fixture, tmp_path / "other_profile", text=[2])      # latents of a 288-token profile
    fx.write_latents(other_profile, 2, fx.latents(2, 288, 2))
    with pytest.raises(ValueError, match=r"Image cache .*got torch.bfloat16 \[2, 288, 128\]"):
        dataset_with(fixture, cache=other_profile)[index]

    short_text = link_cache(fixture, tmp_path / "short_text", images=[2])
    torch.save({"text_hidden_states": torch.zeros(76, 7680, dtype=torch.bfloat16),
                "text_attention_mask": torch.ones(76, dtype=torch.bool)}, short_text / "text/episode_000002.pt")
    with pytest.raises(ValueError, match=r"Language cache .*expected bfloat16 \[512, 7680\]"):
        dataset_with(fixture, cache=short_text)[index]

    garbage = link_cache(fixture, tmp_path / "garbage", text=[2])
    (garbage / "images/episode_000002.pt").write_bytes(b"not a tensor file")
    with pytest.raises(ValueError, match="Unreadable image cache"):
        dataset_with(fixture, cache=garbage)[index]

    with pytest.raises(ValueError, match="discard valid tokens"):                # 22 valid tokens, crop to 8
        dataset_with(fixture, data=dict(context_tokens=8))[index]


def test_index_bounds_and_index_types(bench):
    frames, pairs = bench.dataset("labels"), bench.dataset("paired_gaussian")
    for index in (-1, bench.fixture.frames):
        with pytest.raises(IndexError):
            frames[index]
        with pytest.raises(IndexError):
            pairs[PairIndex(index, False)]
    with pytest.raises(ValueError, match="[Pp]aired"):
        pairs[0]


# ------------------------------------------------------------------------------------------ malformed datasets
def clone_dataset(fixture, root: Path) -> Path:
    """A dataset root with its own manifest and statistics that shares the fixture's payload."""
    root.mkdir(parents=True)
    for name in ("source", "labels"):
        (root / name).symlink_to(fixture.dataset / name, target_is_directory=True)
    shutil.copytree(fixture.dataset / "meta", root / "meta")
    return root


def own_label(fixture, root: Path, episode: int) -> Path:
    """Give ``root`` a private copy of one label file; returns its path."""
    (root / "labels").unlink()
    (root / "labels").mkdir()
    for path in (fixture.dataset / "labels").iterdir():
        if path.stem == f"episode_{episode:06d}":
            shutil.copy(path, root / "labels" / path.name)
        else:
            (root / "labels" / path.name).symlink_to(path)
    return root / "labels" / f"episode_{episode:06d}.npz"


def episode(index: int, **changes):
    return lambda manifest: manifest["episodes"][index].update(changes)


MANIFEST_ERRORS = {
    "no episode list": (lambda m: m.pop("episodes"), "Malformed episode entry"),
    "entry without a length": (lambda m: m["episodes"][5].pop("length"), "Malformed episode entry"),
    "episode id gap": (episode(5, episode_id=6), "ordered by episode_id"),
    "unknown task": (episode(5, task="pinch_tongs"), "Unadmitted task"),
    "one-frame episode": (episode(5, length=1), "at least 2"),
    "interval differs from length": (episode(5, source_row_stop=10**6), "do not hold its 4 frames"),
}


@pytest.mark.parametrize("case", MANIFEST_ERRORS)
def test_malformed_manifest_is_rejected(bench, tmp_path, case):
    change, message = MANIFEST_ERRORS[case]
    root = clone_dataset(bench.fixture, tmp_path / "dataset")
    fx.edit_json(root / "meta/manifest.json", change)
    with pytest.raises(ValueError, match=message):
        dataset_with(bench.fixture, dataset=root)


def test_unreadable_manifest_and_missing_files(bench, tmp_path):
    root = clone_dataset(bench.fixture, tmp_path / "dataset")
    (root / "meta/manifest.json").write_text("{ not json")
    with pytest.raises(ValueError, match="Unreadable JSON file"):
        dataset_with(bench.fixture, dataset=root)
    (root / "meta/manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        dataset_with(bench.fixture, dataset=root)
    # A failed open leaves the dataset closed: it opens once the file is back.
    shutil.copy(bench.fixture.dataset / "meta/manifest.json", root / "meta/manifest.json")
    (root / "meta/stats.json").rename(root / "meta/stats.moved")
    with pytest.raises(FileNotFoundError, match="stats.json"):
        dataset_with(bench.fixture, dataset=root)
    (root / "meta/stats.moved").rename(root / "meta/stats.json")
    assert len(dataset_with(bench.fixture, dataset=root)) == bench.fixture.frames


def relabel(path: Path, reward) -> None:
    reward = np.asarray(reward, np.float32)
    np.savez(path, reward=reward, cont=1 - reward)


LABEL_ERRORS = {   # changes to the label file of episode 4 (three frames)
    "success before the last frame": (lambda npz: relabel(npz, [0, 1, 1]), ValueError, "last frame only"),
    "no success": (lambda npz: relabel(npz, [0, 0, 0]), ValueError, "last frame only"),
    "wrong length": (lambda npz: relabel(npz, [0, 1]), ValueError, "3-frame expert episode"),
    "no continuation array": (lambda npz: np.savez(npz, reward=np.float32([0, 0, 1])), ValueError, "Unreadable reward"),
    "not an npz file": (lambda npz: npz.write_bytes(b"garbage"), ValueError, "Unreadable reward"),
    "missing": (lambda npz: npz.unlink(), FileNotFoundError, "episode_000004.npz"),
}


@pytest.mark.parametrize("case", LABEL_ERRORS)
def test_malformed_label_is_rejected(bench, tmp_path, case):
    change, error, message = LABEL_ERRORS[case]
    root = clone_dataset(bench.fixture, tmp_path / "dataset")
    change(own_label(bench.fixture, root, 4))
    with pytest.raises(error, match=message):
        dataset_with(bench.fixture, dataset=root)


STATS_ERRORS = {
    "another clip": (lambda s: s.update(normalization={"epsilon": 1e-8, "clip": 10.0}), "computed for normalization"),
    "single-arm width": (lambda s: s["action"].update(mean=s["action"]["mean"][:22]), r"action.mean: need 44"),
    "negative std": (lambda s: s["observation.state"]["std"].__setitem__(0, -1.0), "observation.state.std"),
    "nonfinite mean": (lambda s: s["observation.state"]["mean"].__setitem__(0, float("nan")), "observation.state.mean"),
    "no action statistics": (lambda s: s.pop("action"), "lack a numeric action.mean"),
}


@pytest.mark.parametrize("case", STATS_ERRORS)
def test_malformed_statistics_are_rejected(bench, tmp_path, case):
    change, message = STATS_ERRORS[case]
    root = clone_dataset(bench.fixture, tmp_path / "dataset")
    fx.edit_json(root / "meta/stats.json", change)
    with pytest.raises(ValueError, match=message):
        dataset_with(bench.fixture, dataset=root)


def test_source_rows_must_be_the_frames_of_their_episode(bench, tmp_path):
    """The parquet interval of an episode must hold exactly its frames, in order, of its source episode."""
    import pandas as pd

    fixture = bench.fixture
    root = clone_dataset(fixture, tmp_path / "dataset")
    (root / "source").unlink()
    (root / "source/click_mouse").mkdir(parents=True)
    table = pd.read_parquet(fixture.dataset / "source/click_mouse/data.parquet")
    table.loc[fixture.rows[2]["source_row_start"], "frame_index"] = 1
    table.to_parquet(root / "source/click_mouse/data.parquet")
    with pytest.raises(ValueError, match="Source alignment changed"):
        dataset_with(fixture, dataset=root)[bench.index(2, 0)]
    with pytest.raises(FileNotFoundError):                         # the source file of another task is absent
        dataset_with(fixture, dataset=root)[bench.index(500, 0)]
