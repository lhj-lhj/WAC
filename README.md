# WAC

WAC trains an action policy, a world model and a value function for two manipulation benchmarks. Stage1 learns from expert demonstrations. Stage2 adapts the predictive components and value function on expert demonstrations and recorded policy rollouts. At inference, use the Stage1 actor directly or rank its proposals with a world model.

## Installation and inputs

Use Python 3.10 or newer with a CUDA-enabled PyTorch installation on Linux. From the repository root, install WAC into the environment that will run the corresponding commands.

```bash
python -m pip install -e '.[train,dexjoco]'
```

For simulator inference, also install the benchmark simulator and its assets. The RoboTwin entry uses the RoboTwin 2.0 evaluation harness in the supplied checkout. The DexJoCo entry uses the native `dexjoco.tasks.CONFIG_MAPPING` API from simulator revision `8d23b0fab23b17a58c4b55f3942e17013aaf8267`.

Set the paths in the four JSON presets to your prepared datasets and weights. Relative paths resolve from the JSON file containing them. The default layout under the repository root is:

| Input | Contents |
|---|---|
| `weights/FLUX.2-klein-base-4B/` | `flux-2-klein-base-4b.safetensors` for Stage1 initialization; `text_encoder/` and `tokenizer/` for live language conditioning |
| `weights/ae.safetensors` | Matching FLUX autoencoder for encoding simulator RGB |
| `data/{robotwin,dexjoco}/expert/` | `meta/manifest.json`, `meta/stats.json` and referenced trajectories. RoboTwin uses joint-position arrays. DexJoCo uses indexed source Parquet rows and episode labels. |
| `data/{robotwin,dexjoco}/expert_cache/` | Per-episode BF16 image latents under `images/` and language embeddings with attention masks under `text/` |
| `data/robotwin/{rollouts/episodes,rollout_meta,rollout_cache}/` | Stage2 rollout vectors, `rollout_meta/manifest.json` with episode outcomes and asset paths, and rollout caches |
| `data/dexjoco/rollouts/` | Stage2 `DATASET_COMPLETE.json`, indexed attempts containing `trajectory.npz`, and `cache/{images,text}/` |

Inputs use the WAC prepared format. For the exact fields and shapes, the readers and small on-disk examples are in [the dataloaders](src/wac/dataloader/) and [the test fixtures](tests/data_fixtures.py). Model weights, prepared datasets and simulator assets are supplied separately.

## Training

| Preset | Training data | GPUs × local rows | Global rows | Updates |
|---|---|---:|---:|---:|
| RoboTwin Stage1 | Expert demonstrations, 50 tasks | 8 × 48 | 384 | 30,000 |
| DexJoCo Stage1 | Expert demonstrations, 8 tasks | 8 × 32 | 256 | 10,000 |
| RoboTwin Stage2 | Expert and policy rollout pairs | 8 × 48 | 384 | 10,000 |
| DexJoCo Stage2 | Expert and policy rollout pairs | 8 × 32 | 256 | 10,000 |

All four presets use one forward/backward batch per optimizer update on each rank. The retained Stage1 presets use a 16-control action chunk, world horizon and execution horizon. Each Stage2 update uses 36 expert and 156 rollout pairs for RoboTwin, or 24 expert and 104 rollout pairs for DexJoCo. Each pair contains an anchor and its successor. Stage2 uses image, future-state, reward, continuation and value losses, with zero action imitation weight. The V target accumulates discounted reward over the recorded interval and bootstraps from the paired successor except at successful termination. The action encoder and action head are frozen during this adaptation.

```bash
# Stage1
python scripts/train.py --config configs/stage1/robotwin.json --execute
python scripts/train.py --config configs/stage1/dexjoco.json --execute

# Stage2, initialized from the corresponding Stage1 checkpoint
python scripts/train_posttrain.py --config configs/stage2/robotwin.json --execute
python scripts/train_posttrain.py --config configs/stage2/dexjoco.json --execute
```

Omit `--execute` to inspect the resolved configuration. Add `--resume` to resume an existing run with its optimizer and RNG state. Stage1 and Stage2 write to separate `runs/<benchmark>/stage{1,2}/` directories. A completed training checkpoint is under `checkpoints/step_XXXXXX/` and has a `COMPLETE.json` marker. Stage2 accepts a different Stage1 checkpoint via `--weights`.

## Direct and world-model planning

Direct samples one action chunk and executes its prefix. WM planning draws four chunks by default, predicts the next image latents and robot state for each at the execution horizon, and selects the highest predicted endpoint V. All candidates share the same initial world noise at a decision. Candidate zero uses the same actor RNG stream as Direct. Both modes observe the simulator again after the executed chunk. The commands below use the same Stage1 actor in both modes and use the adapted Stage2 model to plan.

```bash
AE=weights/ae.safetensors
TEXT=weights/FLUX.2-klein-base-4B
RT1=runs/robotwin/stage1/checkpoints/step_030000
RT2=runs/robotwin/stage2/checkpoints/step_010000
DJ1=runs/dexjoco/stage1/checkpoints/step_010000
DJ2=runs/dexjoco/stage2/checkpoints/step_010000
ROBOTWIN=/path/to/RoboTwin

python scripts/infer_robotwin.py --simulator "$ROBOTWIN" --task hanging_mug \
  --environment demo_clean --seed 0 --mode direct --actor "$RT1" --ae "$AE" --text "$TEXT"
python scripts/infer_robotwin.py --simulator "$ROBOTWIN" --task hanging_mug \
  --environment demo_clean --seed 0 --mode wm-planning --candidates 4 \
  --actor "$RT1" --world "$RT2" --ae "$AE" --text "$TEXT"

INSTRUCTION="Move the mouse to the purple mouse pad and click the left mouse button."
python scripts/infer_dexjoco.py --task click_mouse --seed 0 --instruction "$INSTRUCTION" \
  --mode direct --actor "$DJ1" --ae "$AE" --text "$TEXT"
python scripts/infer_dexjoco.py --task click_mouse --seed 0 --instruction "$INSTRUCTION" \
  --mode wm-planning --candidates 4 --actor "$DJ1" --world "$DJ2" --ae "$AE" --text "$TEXT"
```

Both drivers use the same [actor sampler and endpoint-V planner](src/wac/inference/planning.py). Their observation and action formats match their respective training readers.

| Benchmark | Visual input (height × width) | State and executed action |
|---|---|---|
| RoboTwin | Encode one 288 × 256 mosaic. Head on top, left and right wrist below. 288 tokens. | 14-D absolute joint targets, left arm and gripper followed by right arm and gripper. Expert labels come from the next measured joint position. |
| DexJoCo | Encode each 256 × 256 view separately in primary, right-wrist, left-wrist order. 768 slots; a single-arm task masks the last 256. | Per arm, 23 state coordinates (XYZ, quaternion, 16 hand joints) and 22 absolute action targets (XYZ, rotation vector, 16 hand joints). Right arm first. Single-arm inference masks the left arm and executes 22 coordinates. |

RoboTwin uses its harness's episode selection, instructions and success checks. Use `--environment demo_randomized` for randomized scenes. DexJoCo runs a single seeded episode synchronously, with a default limit of 1,200 control frames.

Use checkpoints with embedded training configuration and `normalization_stats.json`. Both modes read per-coordinate state and action statistics from the checkpoint. Actions passed to the simulator use the actor's inverse transform. A separate world model uses its own state and action statistics; when these differ, proposals are converted through native action units before world prediction. The benchmark, language context length and executed prediction horizon must match. Omit `--world` to use a single jointly trained checkpoint.

### External policy interface

Either driver accepts `--mode your_package.module:factory` for a separately installed policy. The factory receives `profile`, `actor`, `world`, `ae`, `text`, `candidates` and `device` as keyword arguments. Its [policy interface](src/wac/inference/interface.py) has two methods:

* `reset(seed)` starts an episode.
* `predict(task, instruction, state, views)` returns the native action chunk to execute, the selected candidate index, and optional scores. RoboTwin supplies RGB views named `head`, `left` and `right`. DexJoCo supplies the native camera keys for that task.

## Third-party notices

The vendored FLUX.2 backbone and autoencoder are covered by [the FLUX.2 code license](licenses/FLUX2-LICENSE). The flow scheduler and expert blocks incorporate ImageWAM code covered by [the ImageWAM license](licenses/ImageWAM-LICENSE). The license for the WAC authors' own code is pending selection.
