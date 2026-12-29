<div align="center">

<h1>ShareDraft</h1>

<p><strong>Adapting a Shared Drafting Core to Heterogeneous Target LLMs via Linear Interfaces</strong></p>

<!-- PLACEHOLDER: Replace arXiv and Blog links below once published -->
<p>
  <a href="#citation"><img src="https://img.shields.io/badge/arXiv-Coming%20Soon-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="#"><img src="https://img.shields.io/badge/Blog-Coming%20Soon-D4653F?style=flat-square&logo=readthedocs&logoColor=white" alt="Blog"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-2A6F82?style=flat-square" alt="License"></a>
  <a href="#training"><img src="https://img.shields.io/badge/Training-SpecForge-153944?style=flat-square" alt="SpecForge"></a>
  <a href="#installation"><img src="https://img.shields.io/badge/Serving-SGLang-153944?style=flat-square" alt="SGLang"></a>
</p>

<p>
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<br>

<img src="assets/hero.jpg" alt="ShareDraft Overview" width="92%">

</div>

---

## Overview

**ShareDraft** enables cross-target drafter reuse for speculative decoding without retraining a draft model from scratch for every target LLM. It decouples **local next-token drafting** (a frozen, reusable drafting core) from **hidden-space coordinate conversion** (three lightweight linear interfaces: `emb_proj`, `fc`, and `out_proj`):

- **Closed-form GLS initialization** aligns the input, context, and output interfaces between any source drafter and target LLM using 512 calibration prompts.
- **Interface-only adaptation (`<2%` data)** freezes the drafting core bit-for-bit (`max_abs_diff = 0.0`) and trains only the linear interfaces on ~2K on-policy samples (`~1.2h` on 2×H200).
- **Universal across axes and drafter families**: supports **0-step quantization reuse** (FP8 / AWQ / INT4), post-training, model scaling (**4B → 397B**), Dense → MoE, cross-family transfer (**Qwen / Llama / GLM-4 / Gemma-3**), and works across **DFlash**, **EAGLE-3**, and **DSpark**.

<!-- PLACEHOLDER: Insert Results figure here once provided -->

---

## Installation

Install ShareDraft and apply our lightweight patches to **SGLang** and **SpecForge** (for linear I/O interfaces, selective freezing, and optional LoRA):

```bash
git clone https://github.com/Lazycat1119/ShareDraft.git && cd ShareDraft
pip install -e .

# Install SGLang and SpecForge following their official guides, then apply patches:
bash scripts/apply_patches.sh --specforge-dir /path/to/SpecForge
```

---

## Training

ShareDraft training consists of two stages: preparing disjoint calibration + on-policy data, and running the end-to-end alignment, training, and export script. Canonical source drafters, capture layer IDs, and chat templates are provided in [`configs/presets.yaml`](configs/presets.yaml).

### 1. Prepare Calibration & On-Policy Training Data

```bash
# Build strictly decontaminated calibration (512) and training (12K) prompts
python3 -m sharedraft.build_prompts --out-dir ./work/prompts

# Generate 2K on-policy target responses via SGLang (use --limit 12000 for 12K scaling)
CUDA_VISIBLE_DEVICES=0,1 python3 -m sharedraft.generate_data \
  --model-path /models/Qwen3.5-27B \
  --prompts-path ./work/prompts/train_12k.jsonl \
  --out-path ./work/data/qwen35_27b_2k.jsonl \
  --limit 2048 --tp-size 2 --thinking-mode mixed_50_50
```

### 2. Align, Train & Export

The script below automatically executes **(1) closed-form GLS 3-end alignment**, **(2) offline target hidden-state extraction**, **(3) interface-only SpecForge training**, and **(4) SGLang-ready checkpoint export with bit-exact core verification**:

```bash
TAG=qwen35_4b_to_27b \
SRC_MODEL=/models/Qwen3.5-4B \
SRC_DRAFT=/models/Qwen3.5-4B-DFlash \
SRC_LAYERS="1,5,9,13,17,21,25,29" \
TARGET_MODEL=/models/Qwen3.5-27B \
TARGET_LAYERS="1,10,19,28,37,46,55,62" \
CAL_PROMPTS=./work/prompts/cal_512.jsonl \
TRAIN_DATA=./work/data/qwen35_27b_2k.jsonl \
CHAT_TEMPLATE=qwen3.5 \
GPUS=0,1 NPROC=2 STEPS=600 \
bash scripts/run_dflash.sh
```

The exported checkpoint is saved to `./work/exports/${TAG}_sharedraft` and can be loaded directly by SGLang.

### Training Recipes & Variants

| Scenario | How to Run |
| :--- | :--- |
| **Default (2K budget, same-arch scale / MoE / post-training)** | `STEPS=600` (freezes core; trains `fc`, `hidden_norm`, `emb_proj`, `out_proj`) |
| **12K data scaling** | Generate with `--limit 12000` and set `STEPS=2400` |
| **Cross-attention / cross-family (`Δ_op > 0`)** | Set `LORA_RANK=64` (or `UNFREEZE_LAYERS=3`) to lightly adapt core layers |
| **Vanilla CE loss (without D-PACE)** | Set `LOSS_TYPE=dflash` |
| **Large target models (multi-GPU sharded extraction)** | Set `DEVICE_MAP_AUTO=1` |
| **EAGLE-3 core reuse** | Use [`scripts/run_eagle3.sh`](scripts/run_eagle3.sh) with the same environment variables |
| **DSpark core reuse** | Use [`scripts/run_dspark.sh`](scripts/run_dspark.sh) (configure `PROXY_SRC_MODEL` per `presets.yaml`) |
| **Quantization reuse (FP8 / AWQ / INT4)** | **0-step** — no training needed; load the BF16 drafter directly |

---

## Acknowledgements

ShareDraft builds upon [DFlash](https://github.com/z-lab/dflash), [SpecForge](https://github.com/sgl-project/SpecForge), [SGLang](https://github.com/sgl-project/sglang), [EAGLE-3](https://github.com/SafeAILab/EAGLE), and DSpark. We thank the authors for their open-source code and checkpoints.

## Citation

<!-- PLACEHOLDER: Update authors and arXiv ID once preprint is live -->
```bibtex
@article{sharedraft2026,
  title         = {ShareDraft: Adapting a Shared Drafting Core to Heterogeneous Target LLMs via Linear Interfaces},
  author        = {ShareDraft Authors},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```
