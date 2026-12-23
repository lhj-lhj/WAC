"""Index public demonstrations and WAC recordings. Compute statistics on expert data only."""
from collections import Counter, OrderedDict
from io import BytesIO
from itertools import islice
import json
import os
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import torch

from wac.config.adaptation import AdaptationConfig
from wac.dataloader import dexjoco
from wac.dataloader.base import CLIP, EPSILON
from wac.dataloader.cache import (
    episode_cache_path, episode_language_context_path, format_prompt, read_language_context,
)
from wac.dataloader.images import load_image_cache, save_image_cache
from wac.model.encoders import TextEmbedder, encode_views, load_vae
from wac.checkpoint import atomic_json


class Moments:
    """Per-coordinate population statistics. Missing left arms must not contribute zeros."""

    def __init__(self, width):
        self.count = np.zeros(width, dtype=np.int64)
        self.total = np.zeros(width)
        self.square = np.zeros(width)

    def add(self, values, mask=True):
        x = values.astype(np.float64)
        self.count += len(x) * mask
        self.total += x.sum(axis=0) * mask
        self.square += (x * x).sum(axis=0) * mask

    def stats(self):
        count = np.maximum(self.count, 1)
        mean = self.total / count
        std = np.sqrt(np.maximum(0, self.square / count - mean**2))
        return dict(count=self.count.tolist(), mean=mean.tolist(), std=std.tolist())


def robotwin_demos(source, root, states, actions):
    (root / "vectors").mkdir(parents=True, exist_ok=True)
    episode_id = 0
    for split in sorted(source.glob("*/*/data")):
        task = split.parent.parent.name
        for path in sorted(split.glob("episode*.hdf5"), key=lambda p: int(p.stem[7:])):
            prompt = split.parent / "instructions" / (path.stem + ".json")
            with h5py.File(path, "r") as file:
                qpos = file["joint_action/vector"][:].astype(np.float32)
            states.add(qpos)
            actions.add(qpos[1:])
            dest = f"vectors/episode_{episode_id:06d}.npy"
            np.save(root / dest, qpos)
            yield dict(episode_id=episode_id, task=task, split=split.parent.name, length=len(qpos),
                       source_hdf5=str(path), qpos_path=dest, instruction=json.loads(prompt.read_text())["seen"][0])
            episode_id += 1


def dexjoco_demos(source, root, states, actions):
    import pyarrow.parquet as pq

    (root / "labels").mkdir(parents=True, exist_ok=True)
    tables = OrderedDict()
    episode_id = 0
    for task in dexjoco.TASKS:
        base = source / task
        if not base.is_dir():
            continue
        if json.loads((base / "meta/info.json").read_text())["fps"] != 30:
            raise ValueError(f"{task} requires 30 Hz LeRobot videos")
        offsets = {}
        files = sorted((base / "meta/episodes").rglob("file-*.parquet"))
        episodes = [row for file in files for row in pq.read_table(file).to_pylist()]
        for ep in sorted(episodes, key=lambda row: row["episode_index"]):
            def filename(key, extension):
                chunk, part = ep[key + "/chunk_index"], ep[key + "/file_index"]
                path = base / key / f"chunk-{chunk:03d}/file-{part:03d}.{extension}"
                return os.path.relpath(path, root)

            parquet = filename("data", "parquet")
            start, length = offsets.get(parquet, 0), int(ep["length"])
            offsets[parquet] = start + length
            videos = {}
            for name in dexjoco.cameras(task).values():
                key = "videos/observation.images." + name
                begin = round(ep[key + "/from_timestamp"] * 30)
                if round(ep[key + "/to_timestamp"] * 30) - begin != length:
                    raise ValueError(f"Video duration mismatch for {task}/{name}")
                videos[name] = dict(path=filename(key, "mp4"), start_frame=begin)
            row = dict(task=task, instruction=ep["tasks"][0], length=length, source_videos=videos,
                       source_parquet=parquet, source_row_start=start, source_row_stop=start + length,
                       source_episode_index=int(ep["episode_index"]))
            row.update(episode_id=episode_id, reward_path=f"labels/episode_{episode_id:06d}.npz")
            record = dexjoco.episode_from_row(root, row)
            state, action = dexjoco.vectors(record, tables)
            sm, am, _ = dexjoco.feature_masks(task)
            states.add(state, sm)
            actions.add(action, am)
            np.savez(record.reward_path, **_labels(length, True))
            yield row
            episode_id += 1


def _labels(length, success):
    reward = np.zeros(length, np.float32)
    reward[-1] = success
    return dict(reward=reward, cont=1 - reward)


def index_experts(config, source):
    root = config.paths.dataset
    state, action = Moments(config.data.state_dim), Moments(config.data.action_dim)
    reader = robotwin_demos if config.data.dataset_profile == "robotwin50" else dexjoco_demos
    rows = list(reader(source, root, state, action))
    stats = {"observation.state": state.stats(), "action": action.stats(),
             "normalization": dict(epsilon=EPSILON, clip=CLIP)}
    return rows, stats


def index_rollouts(source):
    """Scan recording headers before writing any training data."""
    rows = []
    for i, path in enumerate(sorted(source.rglob("*.h5"))):
        with h5py.File(path, "r") as file:
            length = len(file["state"])
            if length < 2 or length != len(file["action"]) + 1:
                raise ValueError(f"Expected at least one action and one extra observation in {path}")
            row = dict(task=file.attrs["task"], seed=int(file.attrs["seed"]), success=bool(file.attrs["success"]),
                       length=length, episode_id=i, instruction=file.attrs["instruction"], recording=str(path))
            if "result" in file:
                row["run"] = json.loads(file["result"][()])["run"]
        rows.append(row)
    return rows


def check_rollouts(data, expert_tasks, rows):
    recorded = {row["task"] for row in rows}
    selected = recorded if data.include_tasks is None else set(data.include_tasks)
    if data.include_tasks is not None and (not selected or len(selected) != len(data.include_tasks)):
        raise ValueError("include_tasks must contain distinct task names")
    if missing := (selected | recorded) - set(expert_tasks):
        raise ValueError(f"Missing Stage 1 demonstrations for {sorted(missing)}")
    if missing := selected - recorded:
        raise ValueError(f"Missing Stage 2 recordings for {sorted(missing)}")
    if data.terminal_fraction and not any(row["success"] and row["task"] in selected for row in rows):
        raise ValueError("A positive terminal_fraction requires a successful rollout among the selected tasks")


def save_rollout(row, root, robotwin):
    with h5py.File(row["recording"], "r") as file:
        state, action = file["state"][:], file["action"][:]
    i = row["episode_id"]
    if robotwin:
        row.update(npz_path=f"episode_{i:06d}.npz", text_path=f"text/episode_{i:06d}.pt")
        root.mkdir(parents=True, exist_ok=True)
        np.savez(root / row["npz_path"], states=state, action_targets=action)
    else:
        folder = Path(f"episodes/{i:06d}")
        (root / folder).mkdir(parents=True, exist_ok=True)
        row["final"] = str(folder / "FINAL.json")
        (root / row["final"]).write_text(json.dumps(row))
        np.savez(root / folder / "trajectory.npz", state=state, action=action, **_labels(len(state), row["success"]))


def _video(path, start, length):
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if start:
            container.seek(int(start / 30 / stream.time_base), stream=stream)
        expected = start
        for frame in container.decode(stream):
            index = round(frame.pts * stream.time_base * 30)
            if index < start:
                continue
            if index != expected:
                raise ValueError(f"Missing or repeated frame {expected} in {path}")
            yield frame.to_ndarray(format="rgb24")
            expected += 1
            if expected == start + length:
                return


def _rgb(frames):
    if frames.ndim == 4:
        return frames
    return np.stack([np.asarray(Image.open(BytesIO(bytes(raw))).convert("RGB")) for raw in frames])


def camera_batches(row, root, size):
    length = row["length"]
    if "source_videos" in row:
        videos = {name: _video(root / v["path"], v["start_frame"], length)
                  for name, v in row["source_videos"].items()}
        for start in range(0, length, size):
            count = min(length - start, size)
            yield {name: np.stack(list(islice(frames, count))) for name, frames in videos.items()}
        return

    recorded = "recording" in row
    with h5py.File(row["recording"] if recorded else row["source_hdf5"], "r") as file:
        cameras = file["rgb"] if recorded else {
            view: file[f"observation/{view}_camera/rgb"] for view in ("head", "left", "right")}
        for start in range(0, length, size):
            yield {name: _rgb(data[start:start + size]) for name, data in cameras.items()}


@torch.inference_mode()
def cache_episode(row, config, cache, vae, text, batch_size):
    image_path = episode_cache_path(cache, row["episode_id"])
    profile = config.data.image_profile
    if not image_path.exists():
        batches = camera_batches(row, config.paths.dataset, batch_size)
        tokens = torch.cat([encode_views(vae, config.data.dataset_profile, row["task"], views).cpu()
                            for views in batches])
        if len(tokens) != row["length"]:
            raise ValueError(f"Missing image frames in episode {row['episode_id']}")
        save_image_cache(tokens, image_path, profile=profile)
    load_image_cache(image_path, row["length"], profile=profile)

    path = episode_language_context_path(cache, row["episode_id"])
    if not path.exists():
        context, mask = text.encode_with_mask([format_prompt(row["instruction"])])
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".tmp")
        torch.save(dict(text_hidden_states=context[0].cpu(), text_attention_mask=mask[0].cpu()), pending)
        pending.replace(path)
    read_language_context(path, config.data.context_tokens)


def check_tasks(counts, profile, allow_subset):
    if allow_subset:
        return
    if profile == "dexjoco_mixed8":
        missing = sorted(set(dexjoco.TASKS) - counts.keys())
        if missing:
            raise ValueError(f"Missing DexJoCo tasks: {missing}. For a subset use --allow-subset.")
    elif len(counts) != 50:
        raise ValueError(f"Expected 50 RoboTwin tasks, found {len(counts)}. For a subset use --allow-subset.")


def prepare(config, source, vae=None, text=None, batch_size=8, *, device="cuda:0", allow_subset=False):
    """The pending manifest fixes the episode order across interrupted cache builds."""
    source = Path(source).resolve()
    adaptation = isinstance(config, AdaptationConfig)
    base = config.base if adaptation else config
    meta = base.paths.dataset / "meta"
    if not adaptation:
        manifest, cache = meta / "manifest.json", base.paths.cache
    elif base.data.dataset_profile == "robotwin50":
        manifest, cache = config.data.dataset_meta / "manifest.json", config.data.eval_cache
    else:
        manifest, cache = config.eval_dataset / "DATASET_COMPLETE.json", config.eval_dataset / "cache"

    inputs = dict(profile=base.data.dataset_profile, cache=str(cache), ae=str(base.paths.ae_checkpoint),
                  text=str(base.paths.text_encoder or base.paths.flux_checkpoint))
    pending = manifest.with_suffix(".pending")
    if manifest.exists():
        raise FileExistsError(f"Already prepared: {manifest}")
    resuming = pending.exists()
    if resuming:
        plan = json.loads(pending.read_text())
        if plan["source"] != str(source):
            raise ValueError(f"Resume with the original source {plan['source']}")
        if plan["inputs"] != inputs:
            raise ValueError("Resume with the same profile, encoders and cache paths")
        rows, counts, tasks = plan["episodes"], plan["episodes_per_task"], plan["tasks"]
    else:
        if cache.exists() and any(cache.iterdir()):
            raise FileExistsError(f"Choose an empty cache directory: {cache}")
        if adaptation:
            tasks = json.loads((meta / "manifest.json").read_text())["tasks"]
            rows = index_rollouts(source)
        else:
            rows, stats = index_experts(config, source)
        if not rows:
            raise ValueError(f"No episodes found under {source}")
        counts = Counter(row["task"] for row in rows)

    if adaptation:
        check_rollouts(config.data, tasks, rows)
    else:
        check_tasks(counts, inputs["profile"], allow_subset)
    if not resuming:
        if adaptation:
            for row in rows:
                save_rollout(row, config.eval_dataset, inputs["profile"] == "robotwin50")
        else:
            tasks = sorted(counts)
            atomic_json(meta / "stats.json", stats)
        atomic_json(pending, dict(source=str(source), inputs=inputs, tasks=tasks, episodes=rows,
                                  episodes_per_task=counts, total_frames=sum(row["length"] for row in rows)))

    print("Episodes per task:", dict(counts), flush=True)
    if vae is None:
        vae = load_vae(base.paths.ae_checkpoint, device)
    if text is None:
        text = TextEmbedder(base.paths.text_encoder or base.paths.flux_checkpoint, device)
    for i, row in enumerate(rows, 1):
        cache_episode(row, base, cache, vae, text, batch_size)
        if i % 50 == 0 or i == len(rows):
            print(f"{i}/{len(rows)} episodes", flush=True)
    pending.replace(manifest)
    return manifest
