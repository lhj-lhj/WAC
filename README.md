<h1 align="center">
  <img src="assets/dexwac.svg" width="100%" alt="DexWAC"><br>
  A Unified World--Actor--Critic Model
</h1>

<p align="center">
  <a href="https://lhj-lhj.github.io/DexWAC/"><strong>Project Website</strong></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2611.32654"><strong>Paper</strong></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/pdf/2611.32654"><strong>PDF</strong></a> &nbsp;·&nbsp;
  <a href="#citation"><strong>BibTeX</strong></a>
</p>

**DexWAC** jointly trains a world model, an actor and a critic on **RoboTwin** and **DexJoCo**. At each decision, the actor proposes 30-step action sequences. The robot executes the first 16 steps of the selected sequence, observes the scene and replans.

| Mode | How DexWAC selects a sequence | Checkpoints |
| --- | --- | --- |
| **Direct** | Execute the first proposal. | Stage 1 actor |
| **WM planning** | Predict each proposal’s next image and state after 16 controls. Pick the proposal with the highest endpoint value **V**. | Stage 1 actor and, optionally, a Stage 2 world model |

[Install](#install) · [Train from demonstrations](#stage-1-training) · [Run a policy](#run-a-policy) · [Adapt from rollouts](#stage-2-adaptation) · [Resume training](#checkpoints-and-resume)

## Install

Run these commands on Linux from the repository root or the unpacked source distribution. Use Python 3.10 or 3.11 and a CUDA build of PyTorch with BF16 support.

```bash
python -m pip install -e '.[train,data,dexjoco]'
BENCH=robotwin  # or dexjoco
python scripts/train.py --config "configs/stage1/$BENCH.json"
```

Use the same `$BENCH` throughout. Without `--execute`, both training scripts only print the resolved configuration.

Place the [FLUX.2-klein-base-4B files](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/main) and the [FLUX.2 autoencoder](https://huggingface.co/black-forest-labs/FLUX.2-dev/tree/main) here, or edit the [Stage 1 paths](configs/stage1). Relative paths in a preset resolve from its JSON file.

```text
weights/
├── FLUX.2-klein-base-4B/
│   ├── flux-2-klein-base-4b.safetensors
│   ├── text_encoder/
│   └── tokenizer/
└── ae.safetensors
```

For evaluation, install the simulator and its assets in the same environment as DexWAC. The `dexjoco` extra installs SciPy only.

| Benchmark | Simulator revision | Expert data layout under `$DEMOS` |
| --- | --- | --- |
| RoboTwin | [RoboTwin 2.0 · ea8b211](https://github.com/RoboTwin-Platform/RoboTwin/tree/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f) | [Clean and randomized demos](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) in `<task>/<split>/{data,instructions}/` |
| DexJoCo | [DexJoCo · 8d23b0f](https://github.com/brave-eai/dexjoco/tree/8d23b0fab23b17a58c4b55f3942e17013aaf8267) | [LeRobot demos](https://huggingface.co/datasets/DexJoCo/DexJoCo-Datasets-LeRobot) in `<task>/{meta,data,videos}/` |

## Stage 1 training

Set `$DEMOS` to the extracted demonstrations for your benchmark. Include only the splits you want to train on.

```bash
DEMOS=/path/to/extracted/demos

python scripts/prepare_data.py --config "configs/stage1/$BENCH.json" --source "$DEMOS"
python scripts/train.py --config "configs/stage1/$BENCH.json" --execute
```

Preparation writes normalization statistics, image and text caches, and an episode manifest under `data/$BENCH/`. Keep DexJoCo's original Parquet files in place. If interrupted, rerun preparation with the same inputs. Use fresh directories for new data or encoders.

| Preset | GPUs × rows per GPU | Global batch | Stage 1 updates | Stage 2 updates |
| --- | ---: | ---: | ---: | ---: |
| [RoboTwin](configs/stage1/robotwin.json) · 50 tasks | 8 × 48 | 384 | 30,000 | 10,000 |
| [DexJoCo](configs/stage1/dexjoco.json) · 8 tasks | 8 × 32 | 256 | 10,000 | 10,000 |

Each training pair uses two rows, one for the current observation and one for the endpoint up to 16 controls later. Neither stage accumulates gradients across batches.

## Run a policy

Each example runs one scene with a Stage 1 checkpoint from this codebase.

```bash
AE=weights/ae.safetensors
TEXT=weights/FLUX.2-klein-base-4B
```

**RoboTwin** generates the instruction. With `--seed 0`, the simulator checks scenes starting at 100000 and skips invalid ones. Use `demo_randomized` for randomized scenes.

```bash
ROBOTWIN=/path/to/RoboTwin
python scripts/infer_robotwin.py --simulator "$ROBOTWIN" --task hanging_mug \
  --environment demo_clean --seed 0 --episodes 1 --mode direct \
  --actor runs/robotwin/stage1/checkpoints/step_030000 --ae "$AE" --text "$TEXT"
```

**DexJoCo** takes a task instruction and uses the supplied scene seed. Add `--randomize` for randomized cameras.

```bash
python scripts/infer_dexjoco.py --task fold_glasses --instruction "Fold the glasses." \
  --seed 0 --episodes 1 --mode direct \
  --actor runs/dexjoco/stage1/checkpoints/step_010000 --ae "$AE" --text "$TEXT"
```

**WM planning** uses the same command and actor. Replace `--mode direct` with one of these options.

| World model | Flags |
| --- | --- |
| Stage 1 | `--mode wm-planning --candidates 4` |
| Adapted in Stage 2 | `--mode wm-planning --candidates 4 --world "runs/$BENCH/stage2/checkpoints/step_010000"` |

For paired runs, keep the task, environment, seed, episode count and candidate count fixed. Both modes default to four candidates and a 1,200-control limit.

Use `--workers 2` to share one policy across two simulator processes. Add `--results runs/eval.json` to save scores and resume interrupted runs. Use a fresh results file per task, environment, mode and checkpoint.

## Stage 2 adaptation

1. In each task's Direct command, replace `--episodes 1` with `--episodes 25 --record "recordings/$BENCH/clean"`. Use a separate directory for randomized scenes.
2. Keep successes and failures. The default sampler needs at least one success across the selected tasks. The [DexJoCo preset](configs/stage2/dexjoco.json) requires recordings for all eight tasks.
3. Preparation checks task coverage and success labels before building caches. If this check fails, add the missing recordings and retry. Once preparation finishes, use fresh output and cache directories for a different collection.

```bash
python scripts/prepare_data.py --rollouts --config "configs/stage2/$BENCH.json" \
  --source "recordings/$BENCH"
python scripts/train_posttrain.py --config "configs/stage2/$BENCH.json" --execute
```

Stage 2 draws **3/16** of its pairs from experts and **13/16** from rollouts. It disables action imitation, freezes the action encoder and head, and updates the shared representation, world model, V and Q.

## Checkpoints and resume

Both stages save every 1,000 updates under `runs/<benchmark>/<stage>/checkpoints/`. Stage 1 keeps the latest two checkpoints. Stage 2 keeps all scheduled checkpoints.

- **Training.** To pause at step 1,500, add `--stop-step 1500`. Replace it with `--resume` to continue from the latest complete checkpoint. Keep the entire run directory and initialization files. Only resume trusted runs.
- **Inference.** Keep `model.safetensors`, `metadata.json` and `normalization_stats.json` together. The actor and world model each use their own normalization and denoising settings.

<details>
<summary>Model inputs and learning targets</summary>

| Benchmark | Camera input | State and action |
| --- | --- | --- |
| RoboTwin | One 288 × 256 image (H × W) with the head view above both wrists | 14 joint and gripper coordinates. Expert actions use the next joint positions. |
| DexJoCo | Separate 256 × 256 views for the primary camera and each active wrist | 23 state and 22 action coordinates per arm. Single-arm tasks mask the left arm. |

The [reward target](src/wac/dataloader/rewards.py) is a Gaussian that peaks at success and extends 48 frames back. Failed trajectories have zero reward. [V and Q](src/wac/train/losses.py) share a discounted step-cost target with γ = 0.997 per control. Success ends the bootstrap. A timeout retains it. [WM planning](src/wac/inference/planning.py) ranks proposals by endpoint V.

</details>

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

Both simulators use the same [policy interface](src/wac/inference/interface.py). To plug in an external policy, pass `--mode your_package.module:factory`.

## Citation

If you use DexWAC in your research, please cite our paper.

```bibtex
@article{liu2026dexwac,
  title={DexWAC: A Unified World--Actor--Critic Model for Dexterous Robot Manipulation},
  author={Liu, Hongjia and Zhou, Dacheng and Fu, Minghao and Guo, Chuanjun and
          Wang, Tianze and Liu, Qingtao and Wang, He and Yi, Li},
  journal={arXiv preprint arXiv:2611.32654},
  year={2026}
}
```

## Licensing

The [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) covers original DexWAC code and documentation. This source-available license excludes Anthropic and the other parties defined in Section 2. The exclusion also applies to redistributions and derivative works.

The bundled FLUX.2 code retains its [Apache 2.0 license](licenses/FLUX2-LICENSE). The ImageWAM portions of the flow scheduler and expert blocks retain their [MIT license](licenses/ImageWAM-LICENSE).
