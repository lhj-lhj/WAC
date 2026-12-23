"""Real storage formats with small deterministic substitutes for the FLUX encoders."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import av
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from wac.config import adaptation
from wac.dataloader import build_dataset, dexjoco
from wac.dataloader.prepare import check_rollouts, check_tasks, prepare
from wac.dataloader.paired import PairIndex
from wac.dataloader.rollouts import real_sources
from wac.inference.runner import finish_recording, rollout


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))

    def encode(self, images):
        return images[:, :1, ::16, ::16].expand(-1, 128, -1, -1)

    def encode_with_mask(self, prompts):
        return torch.zeros(1, 512, 7680, dtype=torch.bfloat16), torch.arange(512)[None] < 8


def rgb(i):
    return np.full((32, 32, 3), 30 * i, dtype=np.uint8)


def write_robotwin(root, task, views):
    folder = root / task / "aloha-agilex_clean_50"
    (folder / "data").mkdir(parents=True)
    (folder / "instructions").mkdir()
    (folder / "instructions/episode0.json").write_text(json.dumps({"seen": ["hang the mug"]}))
    with h5py.File(folder / "data/episode0.hdf5", "w") as file:
        file["joint_action/vector"] = np.arange(42).reshape(3, 14)
        for key in views:
            file[f"observation/{key}_camera/rgb"] = np.stack([rgb(i) for i in range(3)])


def write_dexjoco(root, task):
    base = root / task
    width = 44 if dexjoco.dual(task) else 22
    entries = [{"episode_index": i, "length": 3, "tasks": [task],
                "data/chunk_index": 0, "data/file_index": 0} for i in range(2)]
    for name in dexjoco.cameras(task).values():
        key = f"videos/observation.images.{name}"
        path = base / key / "chunk-000/file-000.mp4"
        path.parent.mkdir(parents=True)
        with av.open(str(path), "w") as video:
            stream = video.add_stream("mpeg4", rate=30)
            stream.codec_context.width = stream.codec_context.height = 32
            for i in range(6):
                video.mux(stream.encode(av.VideoFrame.from_ndarray(rgb(i), format="rgb24")))
            video.mux(stream.encode())
        for i, entry in enumerate(entries):
            entry.update({key + "/chunk_index": 0, key + "/file_index": 0,
                          key + "/from_timestamp": i / 10, key + "/to_timestamp": (i + 1) / 10})
    (base / "meta/episodes/chunk-000").mkdir(parents=True)
    (base / "meta/info.json").write_text('{"fps":30}')
    (base / "data/chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(entries), base / "meta/episodes/chunk-000/file-000.parquet")
    values = [{"observation.state": [i] * (width + width // 22), "action": [i] * width,
               "frame_index": i % 3, "episode_index": i // 3} for i in range(6)]
    pq.write_table(pa.Table.from_pylist(values), base / "data/chunk-000/file-000.parquet")


@pytest.mark.parametrize("name", ["robotwin", "dexjoco"])
def test_public_data_to_both_stages(tmp_path, name):
    shutil.copytree(Path(__file__).resolve().parents[1] / "configs", tmp_path / "configs")
    cfg = adaptation.load_config(tmp_path / f"configs/stage2/{name}.json")
    base, source = cfg.base, tmp_path / "raw"
    robotwin = name == "robotwin"
    task = "hanging_mug" if robotwin else "fold_glasses"
    views = ["head", "left", "right"] if robotwin else dexjoco.cameras(task).values()
    if robotwin:
        write_robotwin(source, task, views)
    else:
        write_dexjoco(source, task)
        write_dexjoco(source, "bimanual_hanoi")

    encoder = Encoder().eval()
    prepare(base, source, encoder, encoder, batch_size=2, allow_subset=True)
    stats = base.paths.dataset / "meta/stats.json"
    demos = build_dataset(base)
    first = demos[PairIndex(0, False)]
    endpoint = demos[PairIndex(0, True)]
    assert torch.equal(first["future_latents"], endpoint["current_latents"])
    assert first["context"].shape[0] == base.data.context_tokens
    assert first["action_loss_mask"] == 1
    assert first["future_latents"].float().mean() > first["current_latents"].float().mean()
    if robotwin:
        assert first["action"][0, 0] == -1
    else:
        assert json.loads(stats.read_text())["action"]["count"] == [12] * 22 + [6] * 22
        assert first["current_latents"][512:].count_nonzero() == 0
        assert demos[PairIndex(3, False)]["current_latents"].float().mean() > first["future_latents"].float().mean()
        assert demos[PairIndex(6, False)]["action_dim_mask"].all()

    if not robotwin:
        cfg = replace(cfg, data=replace(cfg.data, include_tasks=(task,)))
    args = SimpleNamespace(task=task, max_frames=2, record=tmp_path / "records")
    state, action = (14, 14) if robotwin else (23, 22)
    for seed in (0, 1):
        frames = iter(range(3))
        def observe():
            i = next(frames)
            return np.full(state, i, np.float32), {key: rgb(i) for key in views}
        result = rollout(args, seed, task, lambda *_: np.ones((2, action), np.float32), observe,
                lambda _: (False, bool(seed)))
        finish_recording(dict(result, seed=seed, task=task, decisions=[], run={"mode": "direct"}))
        if seed == 0:
            with pytest.raises(ValueError, match="successful rollout"):
                prepare(cfg, args.record)
            assert not cfg.eval_dataset.exists()
            if robotwin:
                assert not cfg.data.dataset_meta.exists() and not cfg.data.eval_cache.exists()

    # Adding a successful episode must allow the same command to run without cleanup.
    prepare(cfg, args.record, encoder, encoder)
    options = dict(eval_cache=cfg.data.eval_cache, dataset_meta=cfg.data.dataset_meta,
                   expert_text_cache=cfg.data.expert_text_cache)
    _, recordings = real_sources(base, eval_dataset=cfg.eval_dataset, include_tasks=cfg.data.include_tasks,
                                 robotwin=options)
    assert len(recordings) == 6
    assert recordings.stage2_verified_outcomes == [False, True]
    assert recordings[0]["action_loss_mask"] == 0
    assert recordings[2]["cont"] == 1 and recordings[5]["cont"] == 0
    assert recordings[5]["reward_target"] == 1
    assert torch.equal(recordings[0]["future_latents"], recordings[2]["current_latents"])


def test_dexjoco_needs_all_selected_recordings_before_caching(tmp_path):
    shutil.copytree(Path(__file__).resolve().parents[1] / "configs", tmp_path / "configs")
    cfg = adaptation.load_config(tmp_path / "configs/stage2/dexjoco.json")
    meta = cfg.base.paths.dataset / "meta"
    meta.mkdir(parents=True)
    (meta / "manifest.json").write_text(json.dumps({"tasks": dexjoco.TASKS}))
    source = tmp_path / "records"
    source.mkdir()
    with h5py.File(source / "0.h5", "w") as file:
        file.attrs.update(task="fold_glasses", seed=0, instruction="Fold the glasses.", success=True)
        file["state"] = np.zeros((2, 23))
        file["action"] = np.zeros((1, 22))
    with pytest.raises(ValueError, match="Missing Stage 2 recordings.*click_mouse"):
        prepare(cfg, source)
    assert not cfg.eval_dataset.exists()


def test_terminal_quota_only_counts_selected_rollouts():
    data = adaptation.Data(include_tasks=("fold_glasses",))
    rows = [dict(task="fold_glasses", success=False), dict(task="hammer_nail", success=True)]
    with pytest.raises(ValueError, match="successful rollout"):
        check_rollouts(data, dexjoco.TASKS, rows)
    check_rollouts(replace(data, terminal_fraction=0), dexjoco.TASKS, rows)
    with pytest.raises(ValueError, match="Stage 1.*fold_glasses"):
        check_rollouts(data, ["hammer_nail"], rows)


@pytest.mark.parametrize("profile", ["robotwin50", "dexjoco_mixed8"])
def test_incomplete_expert_task_list_requires_explicit_subset(profile):
    counts = {("hanging_mug" if profile == "robotwin50" else "click_mouse"): 1}
    with pytest.raises(ValueError, match="--allow-subset"):
        check_tasks(counts, profile, False)
    check_tasks(counts, profile, True)
