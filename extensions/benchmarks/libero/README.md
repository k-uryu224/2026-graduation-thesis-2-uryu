# LIBERO VLA Evaluation

## Overview

LeRobotを利用して、LIBERO上で学習済みVLAの
推論およびロボット操作評価を行う環境である。

対応モデル：

- SmolVLA
- pi0.5

公開済みのLIBERO学習済みチェックポイントを利用するため、
初期学習は不要である。

## Verified Environment

Verified on 2026-12-08.

| Component | Version |
|---|---|
| Host | cicero |
| OS | Ubuntu 24.04.1 LTS |
| GPU | NVIDIA RTX 6000 Ada Generation |
| VRAM | 48 GiB |
| NVIDIA Driver | 565.57.01 |
| Python | 3.12.12 |
| uv | 0.10.2 |
| PyTorch | 2.14.1+cu126 |
| CUDA Runtime | 12.6 |
| LeRobot | 0.7.0 |
| Transformers | 5.22.2 |
| MuJoCo | 3.8.1 |
| hf-libero | 0.1.5 |
| Robosuite | 1.4.0 |
| Gymnasium | 1.4.0 |

Installed package versions are recorded in
`requirements-cicero.txt`.

## Installation

Create an isolated Python environment.

```bash
uv venv --python 3.12 \
    "$HOME/.venvs/vla-instruction-transfer"

source "$HOME/.venvs/vla-instruction-transfer/bin/activate"

uv pip install \
    --torch-backend cu126 \
    "lerobot[libero,pi,smolvla,evaluation,training]==0.7.0"

uv pip check
```

The commands above were used to establish the verified environment.

For reproducing the recorded package versions, use:

```bash
uv pip install \
    --torch-backend cu126 \
    -r extensions/benchmarks/libero/requirements-cicero.txt
```

Reinstallation from the frozen requirements has not yet been tested.

## LIBERO Initial Configuration

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$HOME/.config/vla-instruction-transfer/libero"

mkdir -p "$LIBERO_CONFIG_PATH"

python -c "import libero.libero; print('LIBERO import OK')"
```

Answer N when asked whether to specify a custom dataset path.

LIBERO assets are downloaded when required.

## Supported Models

| Model | Hugging Face Repository |
|---|---|
| SmolVLA | lerobot/smolvla_libero |
| pi0.5 | lerobot/pi05_libero_finetuned_v044 |

Pinned revisions:

- SmolVLA: a24f1f380461b665158d52acd140152c79e8b36d
- pi0.5: 7152f13e34c6c115d808aea0e5d08aca74eac14b

## Quick Start

Execute from the repository root.

### SmolVLA

```bash
bash extensions/benchmarks/libero/run_smoke.sh smolvla
```

### pi0.5

```bash
bash extensions/benchmarks/libero/run_smoke.sh pi05
```

The scripts use the official LeRobot evaluation CLI.

SmolVLA requires an observation image rename map.
pi0.5 does not require this rename map.

Model compilation is disabled for the pi0.5 smoke test.

## Smoke Test Configuration

| Parameter | Value |
|---|---|
| Benchmark | LIBERO-Spatial |
| Task ID | 0 |
| Episodes | 1 |
| Seed | 42 |
| Batch Size | 1 |
| Parallel Tasks | 1 |
| Device | CUDA |

## Verified Results

Evaluation date: 2026-12-08.

| Model | Success | Success Rate | Evaluation Time |
|---|---:|---:|---:|
| SmolVLA | 1/1 | 100% | 15.646 s |
| pi0.5 | 1/1 | 100% | 17.697 s |

Both models successfully completed the same LIBERO task
without additional training.

These results demonstrate environment and model compatibility.
They are not sufficient for comparing model performance.

The original evaluation commands were executed successfully.
The consolidated run_smoke.sh has passed a shell syntax check
but has not yet been independently executed.

## Output Files

Evaluation outputs are stored under:

```text
outputs/libero/
```

Expected files:

- run.log
- eval_info.json
- task_descriptions.json
- videos/
- model_revision.txt

Model weights, datasets, caches, evaluation logs, and videos
are not committed to Git.

## References

- https://github.com/huggingface/lerobot
- https://huggingface.co/docs/lerobot/libero
- https://huggingface.co/lerobot/smolvla_libero
- https://huggingface.co/lerobot/pi05_libero_finetuned_v044
- https://github.com/Lifelong-Robot-Learning/LIBERO
