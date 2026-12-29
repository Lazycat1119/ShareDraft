#!/usr/bin/env bash
# End-to-end ShareDraft training pipeline for EAGLE-3 (`midlayer.*` reuse).
# Resumable across alignment and hidden-state extraction stages.
#
# Quickest usage with a preset from configs/presets.yaml:
#   PRESET=qwen3_8b CAL_PROMPTS=./work/prompts/cal_512.jsonl \
#   TRAIN_DATA=./work/data/qwen3_8b_2k.jsonl bash scripts/run_eagle3.sh
set -euo pipefail

if [[ -n "${PRESET:-}" ]]; then
  eval "$(python3 -m sharedraft.presets --family eagle3 --preset "$PRESET" --shell)"
fi

: "${TAG:?Set TAG or PRESET (e.g. PRESET=qwen3_8b)}"
: "${SRC_MODEL:?Set SRC_MODEL path or HF repo ID}"
: "${SRC_DRAFT:?Set SRC_DRAFT path or HF repo ID}"
: "${TARGET_MODEL:?Set TARGET_MODEL path or HF repo ID}"
: "${CAL_PROMPTS:?Set CAL_PROMPTS JSONL path}"
: "${TRAIN_DATA:?Set TRAIN_DATA JSONL path}"
: "${CHAT_TEMPLATE:?Set CHAT_TEMPLATE (e.g. qwen3, llama3)}"

WORK_DIR="${WORK_DIR:-./work}"
GPUS="${GPUS:-0,1}"
IFS=',' read -ra GPU_ARR <<< "$GPUS"
NPROC="${NPROC:-${#GPU_ARR[@]}}"
if [[ "$NPROC" -gt "${#GPU_ARR[@]}" ]]; then
  echo "[Error] NPROC=$NPROC exceeds GPU count (${#GPU_ARR[@]}) in GPUS=$GPUS" >&2
  exit 1
fi

STEPS="${STEPS:-600}"
LR="${LR:-6e-4}"
MICRO_BS="${MICRO_BS:-2}"
EFF_BS="${EFF_BS:-32}"
DEVICE_MAP_AUTO="${DEVICE_MAP_AUTO:-0}"
FORCE_ALIGN="${FORCE_ALIGN:-0}"
MASTER_PORT="${MASTER_PORT:-29892}"

export CUDA_VISIBLE_DEVICES="$GPUS"
HS_DIR="$WORK_DIR/hidden_states/$TAG"
INIT_DIR="$WORK_DIR/init_${TAG}_cf"
TRAIN_YAML="$WORK_DIR/configs/${TAG}_sharedraft.yaml"
EXPORT_DIR="$WORK_DIR/exports/${TAG}_sharedraft"
mkdir -p "$HS_DIR" "$EXPORT_DIR"

EXTRA=()
[[ "$DEVICE_MAP_AUTO" == "1" ]] && EXTRA+=(--device-map-auto)

if [[ "$FORCE_ALIGN" == "1" || ! -f "$INIT_DIR/model.safetensors" || ! -f "$TRAIN_YAML" ]]; then
  echo "=== [1/4] Closed-Form Alignment (EAGLE-3: $TAG) ==="
  python3 -m sharedraft.align_eagle3 \
    --tag "$TAG" --src-model "$SRC_MODEL" --src-draft "$SRC_DRAFT" \
    --target-model "$TARGET_MODEL" --cal-prompts "$CAL_PROMPTS" \
    --hidden-states-dir "$HS_DIR" --work-dir "$WORK_DIR" \
    --chat-template "$CHAT_TEMPLATE" --max-steps "$STEPS" \
    --lr "$LR" --nproc "$NPROC" --micro-bs "$MICRO_BS" --eff-bs "$EFF_BS" \
    --master-port "$MASTER_PORT" "${EXTRA[@]}"
else
  echo "=== [1/4] Reusing existing alignment: $INIT_DIR ==="
  python3 -m sharedraft.presets \
    --sync-yaml "$TRAIN_YAML" \
    --max-steps "$STEPS" --lr "$LR" --nproc "$NPROC" \
    --micro-bs "$MICRO_BS" --eff-bs "$EFF_BS" --master-port "$MASTER_PORT"
fi

echo "=== [2/4] Extracting Offline Target Hidden States (EAGLE-3) ==="
if [[ "$DEVICE_MAP_AUTO" == "1" || "$NPROC" == "1" ]]; then
  python3 -m sharedraft.extract_hidden_states \
    --family eagle3 --model-path "$TARGET_MODEL" --data-path "$TRAIN_DATA" \
    --output-path "$HS_DIR" --max-length 4096 --trust-remote-code "${EXTRA[@]}"
else
  PIDS=()
  for ((r=0; r<NPROC; r++)); do
    CUDA_VISIBLE_DEVICES="${GPU_ARR[$r]}" python3 -m sharedraft.extract_hidden_states \
      --family eagle3 --model-path "$TARGET_MODEL" --data-path "$TRAIN_DATA" \
      --output-path "$HS_DIR" --max-length 4096 --world-size "$NPROC" --rank "$r" --trust-remote-code &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do wait "$pid"; done
fi

echo "=== [3/4] Training ShareDraft EAGLE-3 (steps=$STEPS) ==="
export SPECFORGE_ADAM_BETA2=0.95
export SPECFORGE_COSINE_MIN_LR_RATIO=0.1
export SPECFORGE_TRAINABLE_PREFIXES="fc.,embed_tokens.,lm_head.,norm."
env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u MASTER_ADDR -u MASTER_PORT \
  specforge train -c "$TRAIN_YAML"

echo "=== [4/4] Exporting SGLang Checkpoint ==="
VOCAB_ARGS=()
if [[ -f "$WORK_DIR/configs/vocab_map_${TAG}.pt" ]]; then
  VOCAB_ARGS=(--vocab-map "$WORK_DIR/configs/vocab_map_${TAG}.pt")
fi

python3 -m sharedraft.export_checkpoint \
  --family eagle3 \
  --checkpoint "$WORK_DIR/runs/${TAG}_sharedraft/${TAG}_sharedraft-step${STEPS}" \
  --draft-config "$WORK_DIR/configs/eagle3_${TAG}_io.json" \
  --output-dir "$EXPORT_DIR" \
  --verify-core-src "$SRC_DRAFT" \
  "${VOCAB_ARGS[@]}"

echo "=== ShareDraft EAGLE-3 Ready: $EXPORT_DIR ==="
