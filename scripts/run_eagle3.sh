#!/usr/bin/env bash
# End-to-end ShareDraft pipeline for EAGLE-3 (`midlayer.*` reuse).
set -euo pipefail

: "${TAG:?Set TAG (e.g. e3_llama8b_to_70b)}"
: "${SRC_MODEL:?Set SRC_MODEL path}"
: "${SRC_DRAFT:?Set SRC_DRAFT path}"
: "${TARGET_MODEL:?Set TARGET_MODEL path}"
: "${CAL_PROMPTS:?Set CAL_PROMPTS JSONL path}"
: "${TRAIN_DATA:?Set TRAIN_DATA JSONL path}"
: "${CHAT_TEMPLATE:?Set CHAT_TEMPLATE (e.g. qwen3, llama3)}"

WORK_DIR="${WORK_DIR:-./work}"
GPUS="${GPUS:-0,1}"
NPROC="${NPROC:-2}"
STEPS="${STEPS:-600}"
DEVICE_MAP_AUTO="${DEVICE_MAP_AUTO:-0}"

export CUDA_VISIBLE_DEVICES="$GPUS"
HS_DIR="$WORK_DIR/hidden_states/$TAG"
EXPORT_DIR="$WORK_DIR/exports/${TAG}_sharedraft"
mkdir -p "$HS_DIR" "$EXPORT_DIR"

EXTRA=()
[[ "$DEVICE_MAP_AUTO" == "1" ]] && EXTRA+=(--device-map-auto)

python3 -m sharedraft.align_eagle3 \
  --tag "$TAG" --src-model "$SRC_MODEL" --src-draft "$SRC_DRAFT" \
  --target-model "$TARGET_MODEL" --cal-prompts "$CAL_PROMPTS" \
  --hidden-states-dir "$HS_DIR" --work-dir "$WORK_DIR" \
  --chat-template "$CHAT_TEMPLATE" --max-steps "$STEPS" --nproc "$NPROC" "${EXTRA[@]}"

python3 -m sharedraft.extract_hidden_states \
  --family eagle3 --model-path "$TARGET_MODEL" --data-path "$TRAIN_DATA" \
  --output-path "$HS_DIR" --max-length 4096 --trust-remote-code "${EXTRA[@]}"

export SPECFORGE_ADAM_BETA2=0.95
export SPECFORGE_COSINE_MIN_LR_RATIO=0.1
export SPECFORGE_TRAINABLE_PREFIXES="fc.,embed_tokens.,lm_head.,norm."
env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u MASTER_ADDR -u MASTER_PORT \
  specforge train -c "$WORK_DIR/configs/${TAG}_sharedraft.yaml"

python3 -m sharedraft.export_checkpoint \
  --family eagle3 \
  --checkpoint "$WORK_DIR/runs/${TAG}_sharedraft/${TAG}_sharedraft-step${STEPS}" \
  --draft-config "$WORK_DIR/configs/eagle3_${TAG}_io.json" \
  --output-dir "$EXPORT_DIR" \
  --vocab-map "$WORK_DIR/configs/vocab_map_${TAG}.pt" \
  --verify-core-src "$SRC_DRAFT"

echo "=== ShareDraft EAGLE-3 Ready: $EXPORT_DIR ==="
