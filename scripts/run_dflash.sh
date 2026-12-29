#!/usr/bin/env bash
# End-to-end ShareDraft training pipeline for DFlash (resumable & fault-tolerant):
#   1) Closed-form GLS 3-end alignment + ||fc||_F rescaling
#   2) Offline target hidden-state extraction (atomic per-rank .ckpt resume)
#   3) Interface-only training (with optional LoRA, gradual unfreezing, or diff-LR)
#   4) Export to SGLang-ready HF checkpoint + bit-exact core verification
#
# Quickest usage with a preset from configs/presets.yaml:
#   PRESET=qwen3_5_27b CAL_PROMPTS=./work/prompts/cal_512.jsonl \
#   TRAIN_DATA=./work/data/qwen35_27b_2k.jsonl bash scripts/run_dflash.sh
#
# Required env vars (auto-filled when PRESET is set):
#   TAG, SRC_MODEL, SRC_DRAFT, SRC_LAYERS, TARGET_MODEL, TARGET_LAYERS,
#   CAL_PROMPTS, TRAIN_DATA, CHAT_TEMPLATE
# Optional env vars:
#   PRESET (""), WORK_DIR (./work), GPUS (0,1), NPROC (auto from GPUS),
#   STEPS (600), BLOCK_SIZE (16), LR (6e-4), MICRO_BS (2), EFF_BS (32),
#   LOSS_TYPE (dpace), DPACE_ALPHA (0.5), LORA_RANK (0), UNFREEZE_LAYERS (0),
#   BODY_LR_SCALE (""), DEVICE_MAP_AUTO (0), TARGET_CAL_HS_DIR (""),
#   SKIP_EXTRACT (0), FORCE_ALIGN (0), MASTER_PORT (29891)
set -euo pipefail

if [[ -n "${PRESET:-}" ]]; then
  eval "$(python3 -m sharedraft.presets --family dflash --preset "$PRESET" --shell)"
fi

: "${TAG:?Set TAG or PRESET (e.g. PRESET=qwen3_5_27b)}"
: "${SRC_MODEL:?Set SRC_MODEL path or HF repo ID}"
: "${SRC_DRAFT:?Set SRC_DRAFT path or HF repo ID}"
: "${SRC_LAYERS:?Set SRC_LAYERS (e.g. 1,5,9,13,17,21,25,29)}"
: "${TARGET_MODEL:?Set TARGET_MODEL path or HF repo ID}"
: "${TARGET_LAYERS:?Set TARGET_LAYERS (e.g. 1,10,19,28,37,46,55,62)}"
: "${CAL_PROMPTS:?Set CAL_PROMPTS JSONL path}"
: "${TRAIN_DATA:?Set TRAIN_DATA JSONL path}"
: "${CHAT_TEMPLATE:?Set CHAT_TEMPLATE (e.g. qwen3.5, qwen3, llama3, glm4, gemma3)}"

WORK_DIR="${WORK_DIR:-./work}"
GPUS="${GPUS:-0,1}"
IFS=',' read -ra GPU_ARR <<< "$GPUS"
NPROC="${NPROC:-${#GPU_ARR[@]}}"
if [[ "$NPROC" -gt "${#GPU_ARR[@]}" ]]; then
  echo "[Error] NPROC=$NPROC exceeds GPU count (${#GPU_ARR[@]}) in GPUS=$GPUS" >&2
  exit 1
fi

STEPS="${STEPS:-600}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
LR="${LR:-6e-4}"
MICRO_BS="${MICRO_BS:-2}"
EFF_BS="${EFF_BS:-32}"
LOSS_TYPE="${LOSS_TYPE:-dpace}"
DPACE_ALPHA="${DPACE_ALPHA:-0.5}"
LORA_RANK="${LORA_RANK:-0}"
UNFREEZE_LAYERS="${UNFREEZE_LAYERS:-0}"
BODY_LR_SCALE="${BODY_LR_SCALE:-}"
DEVICE_MAP_AUTO="${DEVICE_MAP_AUTO:-0}"
TARGET_CAL_HS_DIR="${TARGET_CAL_HS_DIR:-}"
SKIP_EXTRACT="${SKIP_EXTRACT:-0}"
FORCE_ALIGN="${FORCE_ALIGN:-0}"
MASTER_PORT="${MASTER_PORT:-29891}"

export CUDA_VISIBLE_DEVICES="$GPUS"
HS_DIR="$WORK_DIR/hidden_states/$TAG"
INIT_DIR="$WORK_DIR/init_${TAG}_cf"
TRAIN_YAML="$WORK_DIR/configs/${TAG}_sharedraft.yaml"
DRAFT_CFG="$WORK_DIR/configs/dflash_${TAG}_io.json"
EXPORT_DIR="$WORK_DIR/exports/${TAG}_sharedraft"
mkdir -p "$HS_DIR" "$EXPORT_DIR"

ALIGN_EXTRA=()
EXTRACT_EXTRA=()
if [[ "$DEVICE_MAP_AUTO" == "1" ]]; then
  ALIGN_EXTRA+=(--device-map-auto)
  EXTRACT_EXTRA+=(--device-map-auto)
fi
if [[ -n "$TARGET_CAL_HS_DIR" ]]; then
  ALIGN_EXTRA+=(--target-cal-hs-dir "$TARGET_CAL_HS_DIR")
fi

if [[ "$FORCE_ALIGN" == "1" || ! -f "$INIT_DIR/model.safetensors" || ! -f "$TRAIN_YAML" ]]; then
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
    --dpace-alpha "$DPACE_ALPHA" \
    --max-steps "$STEPS" \
    --lr "$LR" \
    --nproc "$NPROC" \
    --micro-bs "$MICRO_BS" \
    --eff-bs "$EFF_BS" \
    --master-port "$MASTER_PORT" \
    "${ALIGN_EXTRA[@]}"
else
  echo "=== [1/4] Reusing existing GLS init: $INIT_DIR (set FORCE_ALIGN=1 to recompute) ==="
  python3 -m sharedraft.presets \
    --sync-yaml "$TRAIN_YAML" \
    --max-steps "$STEPS" --lr "$LR" --nproc "$NPROC" \
    --micro-bs "$MICRO_BS" --eff-bs "$EFF_BS" \
    --master-port "$MASTER_PORT" --loss-type "$LOSS_TYPE" --dpace-alpha "$DPACE_ALPHA"
fi

if [[ "$SKIP_EXTRACT" == "1" ]]; then
  echo "=== [2/4] Skipping HF extraction (SKIP_EXTRACT=1; expecting pre-extracted .ckpt in $HS_DIR) ==="
else
  echo "=== [2/4] Extracting Offline Target Hidden States (auto-resumes completed .ckpt) ==="
  if [[ "$DEVICE_MAP_AUTO" == "1" || "$NPROC" == "1" ]]; then
    python3 -m sharedraft.extract_hidden_states \
      --family dflash --model-path "$TARGET_MODEL" --data-path "$TRAIN_DATA" \
      --output-path "$HS_DIR" --target-layer-ids "$TARGET_LAYERS" \
      --max-length 4096 --trust-remote-code "${EXTRACT_EXTRA[@]}"
  else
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
fi

echo "=== [3/4] Training ShareDraft (loss=$LOSS_TYPE, steps=$STEPS, lora=$LORA_RANK, unfreeze=$UNFREEZE_LAYERS) ==="
export SPECFORGE_ADAM_BETA2=0.95
export SPECFORGE_COSINE_MIN_LR_RATIO=0.1

if [[ -n "$BODY_LR_SCALE" ]]; then
  export SPECFORGE_BODY_LR_SCALE="$BODY_LR_SCALE"
else
  unset SPECFORGE_BODY_LR_SCALE || true
fi

if [[ "$LORA_RANK" -gt 0 ]]; then
  unset SPECFORGE_TRAINABLE_PREFIXES || true
  export SPECFORGE_DRAFTER_LORA_RANK="$LORA_RANK"
  export SPECFORGE_DRAFTER_LORA_ALPHA="$((LORA_RANK * 2))"
  export SPECFORGE_LORA_IO_PREFIXES="fc.,hidden_norm.,emb_proj.,out_proj."
elif [[ -n "$BODY_LR_SCALE" && "$UNFREEZE_LAYERS" -eq 0 ]]; then
  unset SPECFORGE_DRAFTER_LORA_RANK SPECFORGE_DRAFTER_LORA_ALPHA SPECFORGE_LORA_IO_PREFIXES SPECFORGE_TRAINABLE_PREFIXES || true
else
  unset SPECFORGE_DRAFTER_LORA_RANK SPECFORGE_DRAFTER_LORA_ALPHA SPECFORGE_LORA_IO_PREFIXES || true
  PREFS="fc.,hidden_norm.,emb_proj.,out_proj."
  for ((k=0; k<UNFREEZE_LAYERS; k++)); do
    PREFS="${PREFS},layers.${k}."
  done
  export SPECFORGE_TRAINABLE_PREFIXES="$PREFS"
fi

env -u RANK -u WORLD_SIZE -u LOCAL_RANK -u MASTER_ADDR -u MASTER_PORT \
  specforge train -c "$TRAIN_YAML"

echo "=== [4/4] Exporting SGLang Checkpoint ==="
TGT_HIDDEN="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["target_hidden_size"])' "$DRAFT_CFG")"
VERIFY_ARGS=()
if [[ "$LORA_RANK" -eq 0 && "$UNFREEZE_LAYERS" -eq 0 && -z "$BODY_LR_SCALE" ]]; then
  VERIFY_ARGS=(--verify-core-src "$SRC_DRAFT")
fi

python3 -m sharedraft.export_checkpoint \
  --family dflash \
  --checkpoint "$WORK_DIR/runs/${TAG}_sharedraft/${TAG}_sharedraft-step${STEPS}" \
  --draft-config "$DRAFT_CFG" \
  --output-dir "$EXPORT_DIR" \
  --lora-rank "$LORA_RANK" \
  --lora-alpha "$((LORA_RANK * 2))" \
  --target-hidden-size "$TGT_HIDDEN" \
  --block-size "$BLOCK_SIZE" \
  --copy-mask-embed "$INIT_DIR/src_mask_embed.pt" \
  "${VERIFY_ARGS[@]}"

echo "=== ShareDraft Ready: $EXPORT_DIR ==="
