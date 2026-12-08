#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

source "$HOME/.venvs/vla-instruction-transfer/bin/activate"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$HOME/.config/vla-instruction-transfer/libero"

MODEL_TYPE="${1:-smolvla}"

case "$MODEL_TYPE" in
    smolvla)
        MODEL="lerobot/smolvla_libero"
        REVISION="a24f1f380461b665158d52acd140152c79e8b36d"
        EXTRA_ARGS=(
            '--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'
        )
        ;;
    pi05)
        MODEL="lerobot/pi05_libero_finetuned_v044"
        REVISION="7152f13e34c6c115d808aea0e5d08aca74eac14b"
        EXTRA_ARGS=(
            --policy.compile_model=false
        )
        ;;
    *)
        echo "Usage: $0 {smolvla|pi05}"
        exit 1
        ;;
esac

RUN_ID=$(date +%Y%m%d_%H%M%S)
OUT="outputs/libero/${MODEL_TYPE}_spatial_smoke_${RUN_ID}"

mkdir -p "$OUT"

printf '%s\n' "$MODEL" "$REVISION" > "$OUT/model_revision.txt"

echo "===== LIBERO SMOKE TEST ====="
echo "Model: $MODEL"
echo "Revision: $REVISION"
echo "Output: $OUT"

time lerobot-eval \
    --policy.path="$MODEL" \
    --policy.pretrained_revision="$REVISION" \
    --policy.device=cuda \
    --env.type=libero \
    --env.task=libero_spatial \
    --env.task_ids='[0]' \
    --env.max_parallel_tasks=1 \
    --eval.n_episodes=1 \
    --eval.batch_size=1 \
    --seed=42 \
    --output_dir="$OUT" \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "$OUT/run.log"

echo "===== EVALUATION COMPLETE ====="
echo "$OUT"
