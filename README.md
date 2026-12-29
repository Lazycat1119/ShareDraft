<div align="center">

# ShareDraft

### ShareDraft: Adapting a Shared Drafting Core to Heterogeneous Target LLMs via Linear Interfaces

<!-- TODO: Replace arXiv and Blog placeholder links below once published -->
[![arXiv](https://img.shields.io/badge/arXiv-Coming_Soon-B31B1B?style=flat-square)](#citation)
[![Blog](https://img.shields.io/badge/Blog-Coming_Soon-D4653F?style=flat-square)](#)
[![License](https://img.shields.io/badge/License-Apache_2.0-2A6F82?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-2A6F82?style=flat-square)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-D4653F?style=flat-square)](#installation)
[![SGLang](https://img.shields.io/badge/Serving-SGLang-153944?style=flat-square)](#evaluation--serving)
[![SpecForge](https://img.shields.io/badge/Training-SpecForge-153944?style=flat-square)](#quickstart)

*One Drafting Core, Any Target LLM — cross-target drafter reuse for speculative decoding via closed-form coordinate adaptation.*

<p>
  <b>Paper (arXiv):</b> <i>Coming Soon (TODO: add arXiv link)</i> &nbsp;|&nbsp;
  <b>Blog:</b> <i>Coming Soon (TODO: add Blog link)</i>
</p>

<br>

<img src="assets/hero.jpg" alt="ShareDraft Overview" width="96%">

</div>

---

## Highlights

- **Reuse Instead of Retraining**: Decouples local next-token drafting (reusable core) from hidden-space coordinate conversion (three linear interfaces: `emb_proj`, `fc`, `out_proj`).
- **0-Step Quantization & `<2%` Data Budget**: Plug BF16 drafters directly into FP8/AWQ/INT4 targets with zero training, or adapt across post-training, scale (**4B → 397B**), MoE, and model families (**Qwen / Llama / GLM-4 / Gemma-3**) using **0.4%–1.6%** of official sample-passes (`~1.2h` on 2×H200 for 2K).
- **Higher Multi-Concurrency Throughput**: Reusing a compact 4B core (`582M`, ~1/3 of official 27B native `1,599M`) surpasses the official 800K drafter on `Qwen3.5-27B` at `BS = 1 / 8 / 16` (**3,312 vs. 3,173 TPS**, `2.55×` bare).
- **Drafter-Agnostic & Shared Serving**: Works out of the box across **DFlash**, **EAGLE-3**, and **DSpark**, and serves 8 target models from one shared core with **80.9% less draft VRAM** (`0.5 μs` hot-swap).

---

## Key Results

All numbers below are end-to-end serving metrics (`τ / TPS`, Non-Thinking `T = 0`, `max_new_tokens = 4096`) measured on SGLang + H200 with lossless target parity.

| Reuse Axis | Source Core → Target LLM | Data | Bare Target | Scratch (Same Budget) | **ShareDraft** | Official Native (800K) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Quantization** | `Qwen3.5-4B-DFlash` → `Qwen3.5-4B-FP8` | `0-step` | `1.00 / 295` | — | **`6.38 / 836`** | `6.08 / 734` *(BF16)* |
| **Post-Training** | `Qwen3-4B-DFlash` → `Instruct-2507` | `2K` | `1.00 / 247` | `2.13 / 326` | **`4.33 / 693`** | — |
| **Scale (27B)** | `Qwen3.5-4B-DFlash` → `Qwen3.5-27B` | `12K` | `1.00 / 94` | `4.15 / 236` *(6-task)* | **`6.57 / 341`** *(3-task)* | `6.18 / 339` |
| **Scale (397B)** | `Qwen3.5-4B-DFlash` → `Qwen3.5-397B-FP8` | `2K` | `1.00 / 110` | `1.78 / 105` *(rand)* | **`6.18 / 269`** | `7.80 / 289` |
| **Dense → MoE** | `Qwen3.5-4B-DFlash` → `Qwen3.5-35B-A3B` | `2K` | `1.00 / 225` | `2.76 / 246` | **`6.03 / 483`** | `6.72 / 528` |
| **Cross-Family** | `Qwen3-4B-DFlash` → `Gemma-3-27B` *(262K)* | `2K` | `1.00 / 66` | `2.19 / 102` | **`4.08 / 186`** | — |
| **EAGLE-3** | `Qwen3-4B-EAGLE3` → `Qwen3-8B` | `2K` | `1.00 / 179` | `2.76 / 278` | **`3.59 / 389`** | `2.97 / 320` |
| **DSpark** | `Qwen3.8-27B-DSpark` → `Qwen3.5-27B` | `2K` | `1.00 / 94` | `2.05 / 129` | **`4.99 / 286`** | — |

<details>
<summary><b>View Data Scaling, Multi-Concurrency Crossover & Cross-Axis Panorama</b></summary>
<br>
<p align="center">
  <img src="assets/scaling_concurrency.png" alt="Data Scaling and Multi-Concurrency Crossover" width="96%">
</p>
<p align="center">
  <img src="assets/overview.png" alt="Cross-Axis Speedup Panorama" width="96%">
</p>
</details>

---

## Installation

ShareDraft builds cleanly on top of **SGLang** (serving) and **SpecForge** (training) with minimal patches for linear I/O interfaces (`emb_proj`, `out_proj`) and selective parameter updates.

```bash
git clone https://github.com/Lazycat1119/ShareDraft.git && cd ShareDraft
pip install -e .

# Install SGLang & SpecForge following their official instructions, then apply ShareDraft patches:
bash scripts/apply_patches.sh --specforge-dir /path/to/SpecForge
```

---

## Quickstart

### 1. Prepare Disjoint Calibration & On-Policy Training Data

```bash
# Build strictly decontaminated 512 calibration prompts + 12K training prompts
python3 -m sharedraft.build_prompts --out-dir ./work/prompts

# Generate 2K on-policy target responses (set --limit 12000 for the 12K budget)
CUDA_VISIBLE_DEVICES=0,1 python3 -m sharedraft.generate_data \
  --model-path /models/Qwen3.5-27B \
  --prompts-path ./work/prompts/train_12k.jsonl \
  --out-path ./work/data/qwen35_27b_2k.jsonl \
  --limit 2048 --tp-size 2 --thinking-mode mixed_50_50
```

### 2. Align, Train & Export (`Qwen3.5-4B → Qwen3.5-27B`)

Canonical presets (source drafters, capture layer IDs, chat templates, and block sizes) for all supported targets are listed in [`configs/presets.yaml`](configs/presets.yaml).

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

<details>
<summary><b>Common Variants (12K Scaling, Cross-Attention LoRA, Vanilla CE, EAGLE-3, DSpark, 0-Step Quantization)</b></summary>

- **12K Budget (27B)**: Generate with `--limit 12000` and set `STEPS=2400`.
- **Cross-Attention / Cross-Family (`Δ_op > 0`)**: Set `LORA_RANK=64` (or `UNFREEZE_LAYERS=3`) to lightly adapt core layers alongside interfaces.
- **Vanilla CE (without D-PACE)**: Set `LOSS_TYPE=dflash`.
- **EAGLE-3 / DSpark**: Use `scripts/run_eagle3.sh` or `scripts/run_dspark.sh` with the same environment variables.
- **0-Step Quantization Reuse**: No training needed — pass the BF16 drafter directly to `--speculative-draft-model-path` when serving an FP8 / AWQ / GPTQ target in SGLang.

</details>

---

## Evaluation & Serving

Serve any exported ShareDraft checkpoint directly with SGLang:

```bash
python3 -m sglang.launch_server \
  --model-path /models/Qwen3.5-27B \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path ./work/exports/qwen35_4b_to_27b_sharedraft \
  --speculative-dflash-block-size 16 \
  --tp-size 2 --dtype bfloat16 --attention-backend triton
```

Run standardized acceptance-length / TPS benchmarks or fixed-prompt multi-concurrency sweeps:

```bash
# Single-request evaluation (BS = 1, max_new_tokens = 4096)
python3 -m sharedraft.eval_sglang \
  --name qwen35_27b_sharedraft \
  --target-path /models/Qwen3.5-27B \
  --draft-path ./work/exports/qwen35_4b_to_27b_sharedraft \
  --eval-dir /path/to/eval_benchmarks \
  --gpus 0,1 --tp-size 2 --temp 0.0 --enable-thinking false \
  --benchmarks gsm8k,humaneval,mt-bench \
  --out-json ./work/evals/qwen35_27b_t0.json

# Multi-concurrency sweep (BS = 1, 4, 8, 16 on fixed 32 GSM8K prompts)
python3 -m sharedraft.eval_concurrency \
  --name qwen35_27b_bs \
  --target-path /models/Qwen3.5-27B \
  --draft-path ./work/exports/qwen35_4b_to_27b_sharedraft \
  --prompts-jsonl /path/to/eval_benchmarks/gsm8k.jsonl \
  --gpus 0,1 --tp-size 2 --batch-sizes 1,4,8,16 \
  --out-json ./work/evals/qwen35_27b_bs.json
```

---

## Repository Structure

```text
ShareDraft/
├── configs/presets.yaml              # Canonical model pairs, layer IDs, and templates
├── patches/
│   ├── sglang_sharedraft.patch       # SGLang linear I/O adapters + aux capture support
│   └── specforge_sharedraft.patch    # SpecForge linear I/O adapters, selective freezing & LoRA
├── sharedraft/
│   ├── align_{dflash,eagle3,dspark}.py  # Closed-form GLS init + ||fc||_F rescaling
│   ├── build_prompts.py              # Decontaminated calibration & training prompt builder
│   ├── generate_data.py              # SGLang on-policy target response generator
│   ├── extract_hidden_states.py      # Offline hidden-state extractor (DFlash/EAGLE-3/DSpark)
│   ├── export_checkpoint.py          # SGLang HF exporter + bit-exact core invariance check
│   └── eval_{sglang,concurrency,multitarget}.py
└── scripts/
    ├── apply_patches.sh              # One-command patch installer
    └── run_{dflash,eagle3,dspark}.sh # End-to-end training & export entrypoints
```

---

## Acknowledgements

ShareDraft builds upon [DFlash](https://github.com/z-lab/dflash), [SpecForge](https://github.com/sgl-project/SpecForge), [SGLang](https://github.com/sgl-project/sglang), [EAGLE-3](https://github.com/SafeAILab/EAGLE), and DSpark. We thank the authors for releasing open-source code and drafter checkpoints.

## Citation

```bibtex
@article{sharedraft2026,
  title         = {ShareDraft: Adapting a Shared Drafting Core to Heterogeneous Target LLMs via Linear Interfaces},
  author        = {TODO: Authors},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/XXXX.XXXXX}
}
```
