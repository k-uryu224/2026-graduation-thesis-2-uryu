#!/usr/bin/env bash
set -euo pipefail

ROOT="$(
  cd "$(
    dirname "${BASH_SOURCE[0]}"
  )/.."
  pwd
)"

cd "$ROOT"

PY="$ROOT/.venv-lerobot/bin/python"

EVAL="$ROOT/scripts/evaluate_smolvla_precision_place_phase_response_kd_v1.py"

PROTOCOL="$ROOT/configs/evaluation/precision_place_phase_response_kd_v1_final.yaml"

SELECTION="$ROOT/results/precision_place_phase_response_kd_v1/development_selection.json"

RESULT_ROOT="$ROOT/results/precision_place_phase_response_kd_v1/final"

SELECTED="$(
  "$PY" - "$SELECTION" <<'PY'
import json
import sys
from pathlib import Path

p = Path(sys.argv[1])

d = json.loads(
    p.read_text(
        encoding="utf-8"
    )
)

print(
    d["selected_candidate"]
)
PY
)"

if [[ "$SELECTED" != "phase_response_lambda025" ]]; then
  echo "ERROR: unexpected selected candidate: $SELECTED"
  exit 1
fi

mapfile -t POSITIONS < <(
  "$PY" - "$PROTOCOL" <<'PY'
import sys
from pathlib import Path
import yaml

p = yaml.safe_load(
    Path(sys.argv[1]).read_text(
        encoding="utf-8"
    )
)

for x in p["positions"]["ordered_x_m"]:
    print(
        f"{float(x):.3f}"
    )
PY
)

mapfile -t VARIATIONS < <(
  "$PY" - "$PROTOCOL" <<'PY'
import sys
from pathlib import Path
import yaml

p = yaml.safe_load(
    Path(sys.argv[1]).read_text(
        encoding="utf-8"
    )
)

for x in p["variations"]["ids"]:
    print(x)
PY
)

mapfile -t SEEDS < <(
  "$PY" - "$PROTOCOL" <<'PY'
import sys
from pathlib import Path
import yaml

p = yaml.safe_load(
    Path(sys.argv[1]).read_text(
        encoding="utf-8"
    )
)

for x in p["policy_noise_seeds"]:
    print(int(x))
PY
)

FRAMES="$(
  "$PY" - "$PROTOCOL" <<'PY'
import sys
from pathlib import Path
import yaml

p = yaml.safe_load(
    Path(sys.argv[1]).read_text(
        encoding="utf-8"
    )
)

print(
    int(
        p["rollout"]["frames"]
    )
)
PY
)"

TOTAL="$(
  (
    ${#POSITIONS[@]}
    * ${#VARIATIONS[@]}
    * ${#SEEDS[@]}
  )
)"

echo "=== FINAL FROZEN DESIGN ==="
echo "selected: $SELECTED"
echo "positions: ${POSITIONS[*]}"
echo "variations: ${VARIATIONS[*]}"
echo "seeds: ${SEEDS[*]}"
echo "frames: $FRAMES"
echo "trials per policy: $TOTAL"

if [[ "$TOTAL" -ne 500 ]]; then
  echo "ERROR: expected 500 final trials per policy"
  exit 1
fi

run_policy () {
  local name="$1"
  local checkpoint="$2"

  local output="$RESULT_ROOT/$name"
  local summary="$output/trial_summary.csv"

  local done=0

  if [[ -f "$summary" ]]; then
    done="$(
      awk 'END {print NR-1}' \
        "$summary"
    )"
  fi

  echo
  echo "========================================"
  echo "$name"
  echo "========================================"
  echo "already completed: $done / $TOTAL"

  if [[ "$done" -eq "$TOTAL" ]]; then
    echo "SKIP: already complete"
    return
  fi

  if [[ "$done" -gt "$TOTAL" ]]; then
    echo "ERROR: too many rows: $done"
    exit 1
  fi

  "$PY" \
    "$EVAL" \
    --protocol "$PROTOCOL" \
    --checkpoint "$checkpoint" \
    --output-dir "$output" \
    --object-xs "${POSITIONS[@]}" \
    --variation-ids "${VARIATIONS[@]}" \
    --noise-seeds "${SEEDS[@]}" \
    --frames "$FRAMES" \
    --resume

  local after

  after="$(
    awk 'END {print NR-1}' \
      "$summary"
  )"

  if [[ "$after" -ne "$TOTAL" ]]; then
    echo "ERROR: $name completed $after / $TOTAL"
    exit 1
  fi

  echo "$name: $TOTAL/$TOTAL PASS"
}

run_policy \
  matched_control \
  "$ROOT/outputs/train/precision_place_phase_response_kd_v1/matched_control/checkpoints/000010/pretrained_model"

run_policy \
  "$SELECTED" \
  "$ROOT/outputs/train/precision_place_phase_response_kd_v1/$SELECTED/checkpoints/000010/pretrained_model"

echo
echo "ALL PHASE-RESPONSE KD V1 FINAL EVALUATIONS COMPLETE"
