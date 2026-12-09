#!/usr/bin/env bash
# Serve a trained pi05 checkpoint on ws://0.0.0.0:8000 for policy_node.py.
# Pick a model from the menu; add new checkpoints to MODELS below.
#
# Usage:
#   bash serve.sh          # interactive menu
#   bash serve.sh 2        # skip the menu, pick entry 2

set -eo pipefail

# name|train-config|checkpoint-dir  — config and checkpoint's assets must
# come from the same training run (norm stats live under the dataset repo_id).
MODELS_ROOT="/home/disk1/hopper/models/pi0.5_dex_hand"
# Robot machine (no /home/disk1 mount) keeps ckpts under ~/models instead.
[ -d "$MODELS_ROOT" ] || MODELS_ROOT="$HOME/models/pi0.5_dex_hand"
MODELS=(
    "subtask_ki_stage1 step 9999|pi05_openarm_rohand_subtask_ki_stage1|$MODELS_ROOT/lora_subtask_ki_stage1/9999"
    "subtask_mix270_stage2 step 4999|pi05_openarm_rohand_subtask_mix270_stage2|$MODELS_ROOT/lora_subtask_mix270_stage2/4999"
    "subtask_grasp180_stage2 step 4999|pi05_openarm_rohand_subtask_grasp180_stage2|$MODELS_ROOT/lora_subtask_grasp180_stage2/4999"
    "subtask_mix270 step 9999|pi05_openarm_rohand_subtask_mix270|$MODELS_ROOT/lora_subtask_mix270/9999"
    "subtask_grasp180 step 9999|pi05_openarm_rohand_subtask_grasp180|$MODELS_ROOT/lora_subtask_grasp180/9999"
    "subtask_mix300 step 9999|pi05_openarm_rohand_subtask_mix300|$MODELS_ROOT/lora_subtask_mix300/9999"
    "multitask_mix300 step 9999|pi05_openarm_rohand_multitask_mix|$MODELS_ROOT/lora_multitask_mix300/9999"
    "banana_motor_mix100 step 9999|pi05_openarm_rohand_banana_motor|$MODELS_ROOT/lora_banana_motor_mix100/9999"
    "grasp_pinch_mix100 step 9999|pi05_openarm_rohand_grasp_pinch|$MODELS_ROOT/lora_grasp_pinch_mix100/9999"
    "grasp_can_mix60 step 9999|pi05_openarm_rohand_grasp_mix|$MODELS_ROOT/lora_grasp_can_mix60/9999"
    "grasp_can_mix60 step 5000|pi05_openarm_rohand_grasp_mix|$MODELS_ROOT/lora_grasp_can_mix60/5000"
    "pen_can_mix100 step 9999|pi05_openarm_rohand_pen_can_mix|$MODELS_ROOT/lora_put_pen_can_mix100/9999"
    "subtask_paired_can step 9999|pi05_openarm_rohand_subtask_paired_can|$MODELS_ROOT/lora_subtask_paired_can/9999"
    "subtask_paired_can_160 step 9999|pi05_openarm_rohand_subtask_paired_can_160|$MODELS_ROOT/lora_subtask_paired_can_160/9999"
    "subtask_paired_can_80_long step 19999|pi05_openarm_rohand_subtask_paired_can|$MODELS_ROOT/lora_subtask_paired_can_80_long/19999"
    "subtask_paired_can_80_long step 17499|pi05_openarm_rohand_subtask_paired_can|$MODELS_ROOT/lora_subtask_paired_can_80_long/17499"
    "first_lora_put_can|pi05_openarm_rohand|$MODELS_ROOT/first_lora_put_can/9999"
)

choice="${1:-}"
if [ -z "$choice" ]; then
    echo "Available models:"
    for i in "${!MODELS[@]}"; do
        IFS='|' read -r name _ _ <<< "${MODELS[$i]}"
        echo "  $((i + 1))) $name"
    done
    read -r -p "Select model [1]: " choice
    choice="${choice:-1}"
fi

if ! [[ "$choice" =~ ^[0-9]+$ ]] || [ "$choice" -lt 1 ] || [ "$choice" -gt "${#MODELS[@]}" ]; then
    echo "Invalid selection: $choice" >&2
    exit 1
fi

IFS='|' read -r name config dir <<< "${MODELS[$((choice - 1))]}"
echo "Serving '$name'  config=$config  dir=$dir"

cd "$HOME/openpi"
exec "$HOME/.venv/openpi/bin/python" scripts/serve_policy.py policy:checkpoint \
    --policy.config="$config" \
    --policy.dir="$dir"
