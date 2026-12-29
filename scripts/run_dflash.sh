#!/usr/bin/env bash
# End-to-end ShareDraft pipeline for DFlash:
#   1) Closed-form GLS 3-end alignment + ||fc||_F rescaling
#   2) Offline target hidden-state extraction
#   3) Interface-only pure D-PACE training (with optional LoRA or gradual unfreezing)
#   4) Export to SGLang-ready HF checkpoint + bit-exact core verification
#
# Required env vars:
#   TAG, SRC_MODEL, SRC_DRAFT, SRC_LAYERS, TARGET_MODEL, TARGET_LAYERS,
#   CAL_PROMPTS, TRAIN_DATA, CHAT_TEMPLATE
# Optional env vars:
#   WORK_DIR (./work), GPUS (0,1), NPROC (2), STEPS (600), BLOCK_SIZE (16),
#   LOSS_TYPE (dpace), LORA_RANK (0), UNFREEZE_LAYERS (0), DEVICE_MAP_AUTO (0)
set -euo pipefail

: "${TAG:?Set TAG (e.g. qwen35_4b_to_27b)}"
: "${SRC_MODEL:?Set SRC_MODEL path}"
: "${SRC_DRAFT:?Set SRC_DRAFT path}"
: "${SRC_LAYERS:?Set SRC_LAYERS (e.g. 1,5,9,13,17,21,25,29)}"
: "${TARGET_MODEL:?Set TARGET_MODEL path}"
: "${TARGET_LAYERS:?Set TARGET_LAYERS (e.g. 1,10,19,28,37,46,55,62)}"
: "${CAL_PROMPTS:?Set CAL_PROMPTS JSONL path}"
: "${TRAIN_DATA:?Set TRAIN_DATA JSONL path}"
: "${CHAT_TEMPLATE:?Set CHAT_TEMPLATE (e.g. qwen3.5, qwen3, llama3, glm4, gemma3)}"

WORK_DIR="${WORK_DIR:-./work}"
GPUS="${GPUS:-0,1}"
NPROC="${NPROC:-2}"
STEPS="${STEPS:-600}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
LOSS_TYPE="${LOSS_TYPE:-dpace}"
LORA_RANK="${LORA_RANK:-0}"
UNFREEZE_LAYERS="${UNFREEZE_LAYERS:-0}"
DEVICE_MAP_AUTO="${DEVICE_MAP_AUTO:-0}"

export CUDA_VISIBLE_DEVICES="$GPUS"
HS_DIR="$WORK_DIR/hidden_states/$TAG"
EXPORT_DIR="$WORK_DIR/exports/${TAG}_sharedraft"
mkdir -p "$HS_DIR" "$EXPORT_DIR"

ALIGN_EXTRA=()
EXTRACT_EXTRA=()
if [[ "$DEVICE_MAP_AUTO" == "1" ]]; then
  ALIGN_EXTRA+=(--device-map-auto)
  EXTRACT_EXTRA+=(--device-map-auto)
fi

echo "=== [1/4] Closed-Form GLS Alignment ($TAG) ==="
python3 -m sharedraft.align_dflash \
  --tag "$TAG" \
  --src-model "$SRC_MODEL" \
  --src-draft "$SRC_DRAFT" \
  --src-layers "$SRC_LAYERS" \
  --target-model "$TARGET_MODEL" \
  --target-layers "$TARGET_LAYERS" \
  --cal-prompts "$CAL_PROMPTS" \
  --work-dir "$WORK_DIR" \
  --hidden-states-dir "$HS_DIR" \
  --chat-template "$CHAT_TEMPLATE" \
  --block-size "$BLOCK_SIZE" \
  --loss-type "$LOSS_TYPE" \
  --max-steps "$STEPS" \
  --nproc "$NPROC" \
  "${ALIGN_EXTRA[@]}"

echo "=== [2/4] Extracting Offline Target Hidden States ==="
if [[ "$DEVICE_MAP_AUTO" == "1" || "$NPROC" == "1" ]]; then
  python3 -m sharedraft.extract_hidden_states \
    --family dflash --model-path "$TARGET_MODEL" --data-path "$TRAIN_DATA" \
    --output-path "$HS_DIR" --target-layer-ids "$TARGET_LAYERS" \
    --max-length 4096 --trust-remote-code "${EXTRACT_EXTRA[@]}"
else
  IFS=',' read -ra GPU_ARR <<< "$GPUS"
  PIDS=()
  for ((r=0; r<NPROC; r++)); do
    CUDA_VISIBLE_DEVICES="${GPU_ARR[$r]}" python3 -m sharedraft.extract_hidden_states \
      --family dflash --model-path "$TARGET_MODEL" --data-path "$TRAIN_DATA" \
      --output-path "$HS_DIR" --target-layer-ids "$TARGET_LAYERS" \
      --max-length 4096 --world-size "$NPROC" --rank "$r" --trust-remote-code &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do wait "$pid"; done
fi

echo "=== [3/4] Training ShareDraft ($LOSS_TYPE, steps=$STEPS) ==="
export SPECFORGE_ADAM_BETA2=0.95
export SPECFORGE_COSINE_MIN_LR_RATIO=0.1

if [[ "$LORA_RANK" -gt 0 ]]; then
  unset SPECFORGE_TRAINABLE_PREFIXES || true
  export SPECFORGE_DRAFTER_LORA_RANK="$LORA_RANK"
  export SPECFORGE_DRAFTER_LORA_ALPHA="$((LORA_RANK * 2))"
  export SPECFORGE_LORA_IO_PREFIXES="fc.,hidden_norm.,emb_proj.,out_proj."
else
  unset SPECFORGE_DRAFTER_LORA_RANK SPECFORGE_DRAFTER_LORA_ALPHA SPECFORGE_LORA_IO_PREFIXES || true
  PREFS="fc.,hidden_norm.,emb_proj.,out_proj."
  for ((k=0; k<UNFREEZE_LAYERS; k++)); do
    PREFS="${PREFS},layers.${k}."
  done
  export SPECFORGE_TRAINABLE_PREFIXES="$PREFS"
fi

env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u MASTER_ADDR -u MASTER_PORT \
  specforge train -c "$WORK_DIR/configs/${TAG}_sharedraft.yaml"

echo "=== [4/4] Exporting SGLang Checkpoint ==="
TGT_HIDDEN="$(python3 -c "import json; c=json.load(open('$TARGET_MODEL/config.json')); print(c.get('text_config', c)['hidden_size'])")"
VERIFY_ARGS=()
if [[ "$LORA_RANK" -eq 0 && "$UNFREEZE_LAYERS" -eq 0 ]]; then
  VERIFY_ARGS=(--verify-core-src "$SRC_DRAFT")
fi

python3 -m sharedraft.export_checkpoint \
  --family dflash \
  --checkpoint "$WORK_DIR/runs/${TAG}_sharedraft/${TAG}_sharedraft-step${STEPS}" \
  --draft-config "$WORK_DIR/configs/dflash_${TAG}_io.json" \
  --output-dir "$EXPORT_DIR" \
  --lora-rank "$LORA_RANK" \
  --lora-alpha "$((LORA_RANK * 2))" \
  --target-hidden-size "$TGT_HIDDEN" \
  --block-size "$BLOCK_SIZE" \
  --copy-mask-embed "$WORK_DIR/init_${TAG}_cf/src_mask_embed.pt" \
  "${VERIFY_ARGS[@]}"

echo "=== ShareDraft Ready: $EXPORT_DIR ==="
