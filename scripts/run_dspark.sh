#!/usr/bin/env bash
# End-to-end ShareDraft pipeline for DSpark (`layers.*` reuse).
set -euo pipefail

: "${TAG:?Set TAG (e.g. dspark_to_qwen35_27b)}"
: "${SRC_DRAFT:?Set SRC_DRAFT path}"
: "${PROXY_SRC_MODEL:?Set PROXY_SRC_MODEL path}"
: "${TARGET_MODEL:?Set TARGET_MODEL path}"
: "${TARGET_LAYERS:?Set TARGET_LAYERS (e.g. 5,19,33,47,61)}"
: "${CAL_PROMPTS:?Set CAL_PROMPTS JSONL path}"
: "${TRAIN_DATA:?Set TRAIN_DATA JSONL path}"

WORK_DIR="${WORK_DIR:-./work}"
GPUS="${GPUS:-0,1}"
NPROC="${NPROC:-2}"
STEPS="${STEPS:-600}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-qwen3.5}"
DEVICE_MAP_AUTO="${DEVICE_MAP_AUTO:-0}"

export CUDA_VISIBLE_DEVICES="$GPUS"
HS_DIR="$WORK_DIR/hidden_states/$TAG"
EXPORT_DIR="$WORK_DIR/exports/${TAG}_sharedraft"
mkdir -p "$HS_DIR" "$EXPORT_DIR"

EXTRA=()
[[ "$DEVICE_MAP_AUTO" == "1" ]] && EXTRA+=(--device-map-auto)

python3 -m sharedraft.align_dspark \
  --tag "$TAG" --src-draft "$SRC_DRAFT" --proxy-src-model "$PROXY_SRC_MODEL" \
  --target-model "$TARGET_MODEL" --target-layers "$TARGET_LAYERS" \
  --cal-prompts "$CAL_PROMPTS" --hidden-states-dir "$HS_DIR" \
  --work-dir "$WORK_DIR" --chat-template "$CHAT_TEMPLATE" \
  --max-steps "$STEPS" --nproc "$NPROC" "${EXTRA[@]}"

python3 -m sharedraft.extract_hidden_states \
  --family dspark --model-path "$TARGET_MODEL" --data-path "$TRAIN_DATA" \
  --output-path "$HS_DIR" --target-layer-ids "$TARGET_LAYERS" \
  --max-length 4096 --trust-remote-code "${EXTRA[@]}"

export SPECFORGE_ADAM_BETA2=0.95
export SPECFORGE_COSINE_MIN_LR_RATIO=0.1
export SPECFORGE_TRAINABLE_PREFIXES="fc.,hidden_norm.,emb_proj.,out_proj.,markov_head.,confidence_head."
env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u MASTER_ADDR -u MASTER_PORT \
  specforge train -c "$WORK_DIR/configs/${TAG}_sharedraft.yaml"

python3 -m sharedraft.export_checkpoint \
  --family dspark \
  --checkpoint "$WORK_DIR/runs/${TAG}_sharedraft/${TAG}_sharedraft-step${STEPS}" \
  --draft-config "$WORK_DIR/configs/dspark_${TAG}_io.json" \
  --output-dir "$EXPORT_DIR" \
  --verify-core-src "$SRC_DRAFT"

echo "=== ShareDraft DSpark Ready: $EXPORT_DIR ==="
