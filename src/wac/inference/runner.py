"""One policy on the GPU. Persistent simulator processes step while other scenes request actions."""

import json
import multiprocessing as mp
from contextlib import ExitStack
from copy import copy
from multiprocessing.connection import wait
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from wac.checkpoint import atomic_json
from wac.inference.interface import build_policy, settings


def _worker(conn, simulator, args):
    env = simulator(args)

    def predict(instruction, state, views):
        conn.send(("predict", (instruction, state, views)))
        actions = conn.recv()
        if not len(actions):
            raise ValueError("Policy returned no actions")
        return actions

    with conn:
        while (seed := conn.recv()) is not None:
            result = env.run(seed, predict)
            conn.send(("result", result))


def finish_recording(row):
    """Publish the video arrays and the controller's decisions together, once per scene."""
    import h5py
    pending = Path(row.pop("_pending"))
    dest = pending.with_name(f"{row['seed']}.h5")
    with h5py.File(pending, "r+") as file:
        file["result"] = json.dumps(row, allow_nan=False)
    if dest.exists():
        raise FileExistsError(dest)
    pending.rename(dest)


def previous_results(args, run):
    rows = {}
    if args.results and args.results.exists():
        rows = {row["seed"]: row for row in json.loads(args.results.read_text())}
        if any(row.get("run") != run for row in rows.values()):
            raise ValueError("Existing results use different evaluation settings. Choose a new output.")
    if args.record:
        import h5py
        # A recording is complete only once the simulator data and decisions are together.
        rows = {}
        for path in (args.record / args.task).glob("*.h5"):
            with h5py.File(path) as file:
                row = json.loads(file["result"][()])
            if row["run"] != run:
                raise ValueError(f"{path} uses different evaluation settings. Choose a new output.")
            rows[row["seed"]] = row
    return rows


def evaluate(args, profile, simulator, first_seed):
    """Resume matching completed scenes. Only skipped expert checks need replacement seeds."""
    options = settings(args)
    run = dict(profile=profile, task=args.task, first_seed=first_seed, episodes=args.episodes,
               max_frames=args.max_frames, **{k: v for k, v in options.items() if k != "device"})
    for key in ("environment", "instruction_type", "instruction", "randomize"):
        if hasattr(args, key):
            run[key] = getattr(args, key)
    results = previous_results(args, run)

    def ordered():
        return [results[seed] for seed in sorted(results)]

    if len(results) == args.episodes:
        if args.results:
            atomic_json(args.results, ordered())
        return ordered()
    ctx = mp.get_context("spawn")
    workers = {}
    active = {}
    model = build_policy(profile, **options)
    seed = first_seed
    try:
        for _ in range(min(args.workers, args.episodes - len(results))):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=_worker, args=(child, simulator, args))
            process.start()
            child.close()
            workers[parent] = process
        while len(results) < args.episodes:
            for conn in workers:
                if len(active) + len(results) == args.episodes:
                    break
                if conn in active:
                    continue
                # A shallow copy shares the networks. reset() allocates independent per-scene generators.
                policy = copy(model) if args.mode in ("direct", "wm-planning") else model
                while seed in results:
                    seed += 1
                policy.reset(seed)
                active[conn] = policy, dict(task=args.task, seed=seed, mode=args.mode, run=run, decisions=[])
                conn.send(seed)
                seed += 1
            for conn in wait(active):
                policy, row = active[conn]
                kind, data = conn.recv()
                if kind == "predict":
                    actions, selected, scores = policy.predict(args.task, *data)
                    conn.send(actions)
                    row["decisions"].append(dict(selected=selected, scores=scores))
                else:
                    del active[conn]
                    if data is not None:
                        row.update(data)
                        if args.record:
                            finish_recording(row)
                        results[row["seed"]] = row
                        if args.results:
                            atomic_json(args.results, ordered())
                        print(json.dumps({k: v for k, v in row.items() if k not in ("decisions", "run")}), flush=True)
    finally:
        for conn, process in workers.items():
            if process.is_alive():
                if conn in active:
                    process.terminate()
                else:
                    conn.send(None)
            conn.close()
            process.join()
    rows = ordered()
    successes = sum(row["success"] for row in rows)
    print(f"{successes}/{len(rows)} successful ({successes / len(rows):.2%})")
    return rows


def _append(file, key, value):
    value = np.asarray(value)
    if key not in file:
        file.create_dataset(key, (0, *value.shape), maxshape=(None, *value.shape),
                            chunks=(1, *value.shape), dtype=value.dtype, compression="lzf")
    dataset = file[key]
    dataset.resize(len(dataset) + 1, axis=0)
    dataset[-1] = value


def rollout(args, seed, instruction, predict, observe, step, *, initial_actions=()):
    """Store one observation more than the number of executed controls, including the terminal frame."""
    with ExitStack() as stack:
        if args.record:
            import h5py
            directory = args.record / args.task
            directory.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=directory, prefix=f"{seed}.", suffix=".partial", delete=False) as tmp:
                pending = tmp.name
            file = stack.enter_context(h5py.File(pending, "w"))
            file.attrs.update(task=args.task, seed=seed, instruction=instruction)

        def current():
            state, views = observe()
            if args.record:
                _append(file, "state", state)
                for name, image in views.items():
                    _append(file, "rgb/" + name, image)
            return state, views

        frames = 0
        state, views = current()
        actions = initial_actions
        while True:
            if not len(actions):
                actions = predict(instruction, state, views)
            for action in actions:
                ended, success = step(action)
                frames += 1
                if args.record:
                    _append(file, "action", action)
                done = ended or frames >= args.max_frames
                state, views = current()
                if done:
                    result = dict(frames=frames, success=bool(success), instruction=instruction)
                    if args.record:
                        file.attrs["success"] = bool(success)
                        result["_pending"] = pending
                    return result
            actions = ()
