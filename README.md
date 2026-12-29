<div align="center">

<h1>ShareDraft</h1>

<p><strong>Adapting a Shared Drafting Core to Heterogeneous Target LLMs via Linear Interfaces</strong></p>

<p>
  <img src="assets/hero.jpg" alt="ShareDraft Architecture Overview" width="94%">
</p>

<p>
  <a href="https://lazycat1119.github.io/posts/sharedraft/"><img src="https://img.shields.io/badge/Blog-中文-D4653F?style=flat-square&logo=readthedocs&logoColor=white" alt="Blog ZH"></a>
  <a href="https://lazycat1119.github.io/posts/sharedraft/en/"><img src="https://img.shields.io/badge/Blog-English-2A6F82?style=flat-square&logo=readthedocs&logoColor=white" alt="Blog EN"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/arXiv-Coming%20Soon-7A7A7A?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-153944?style=flat-square" alt="License"></a>
  <a href="#installation"><img src="https://img.shields.io/badge/Training-SpecForge-153944?style=flat-square" alt="SpecForge"></a>
  <a href="#serving-in-sglang"><img src="https://img.shields.io/badge/Serving-SGLang-153944?style=flat-square" alt="SGLang"></a>
</p>

<p>
  <a href="#news">News</a> &nbsp;·&nbsp;
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#training-pipeline">Training Pipeline</a> &nbsp;·&nbsp;
  <a href="#training-recipes">Training Recipes</a> &nbsp;·&nbsp;
  <a href="#fault-tolerance--configuration">Fault Tolerance</a> &nbsp;·&nbsp;
  <a href="#serving-in-sglang">Serving</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

---

## News

- **[2026.12.29]** Released the **ShareDraft** codebase and technical blog ([中文](https://lazycat1119.github.io/posts/sharedraft/) | [English](https://lazycat1119.github.io/posts/sharedraft/en/)).
- **[Coming Soon]** Technical report on **arXiv** — stay tuned!
<!--
- **[2026.12.XX]** Our paper *"ShareDraft: Adapting a Shared Drafting Core to Heterogeneous Target LLMs via Linear Interfaces"* is now live on [arXiv](https://arxiv.org/abs/XXXX.XXXXX).
-->

---

## Overview

**ShareDraft** adapts an existing speculative drafter to new target LLMs without training a draft model from scratch. It separates **local next-token drafting** (a shared, frozen drafting core) from **hidden-space coordinate conversion** (three lightweight linear interfaces: `emb_proj`, `fc`, and `out_proj` plus `hidden_norm`):

- **Closed-Form GLS Alignment**: Initializes `emb_proj`, `fc` (with Frobenius-norm matching $`\lVert \mathbf{W}_{\mathrm{fc}} \rVert_F = \lVert \mathbf{W}_{\mathrm{fc}}^{\mathrm{src}} \rVert_F`$), and frequency-weighted adjoint `out_proj` using 512 disjoint calibration prompts.
- **`<10%` Native Drafter Parameters & `0.4%–1.6%` Data**: Freezes the drafting core bit-for-bit (`max_abs_diff = 0.0`) and updates only **`7.2%–9.1%`** of a native drafter's parameters on **2K–12K** on-policy target samples (`~1.2h` on 2×H200 for 2K, vs. 800K for training from scratch).
- **Universal Across Reuse Axes & Drafter Families**: Works across **0-step quantization** (FP8 / AWQ / INT4), post-training, model scaling (**4B → 397B**), Dense → MoE, cross-attention (Full → Hybrid Linear), cross-family transfer (**Qwen / Llama / GLM-4 / Gemma-3**), and generalizes cleanly to **DFlash**, **EAGLE-3**, and **DSpark**.

<p align="center">
  <img src="assets/overview.png" alt="Cross-Axis Speedup Panorama" width="96%">
</p>

<details>
<summary><b>Data Scaling, Multi-Concurrency Crossover & Training Regime Diagnostics</b></summary>
<br>
<p align="center">
  <img src="assets/scaling_concurrency.png" alt="Data Scaling and Multi-Concurrency Crossover" width="96%">
</p>
<p align="center">
  <img src="assets/attribution_regimes.png" alt="Component Attribution and Training Regimes" width="96%">
</p>
</details>

---

## Installation

ShareDraft builds on **SpecForge** (offline training) and **SGLang** (on-policy data generation and serving) through two lightweight patches.

```bash
git clone https://github.com/Lazycat1119/ShareDraft.git && cd ShareDraft
pip install -e .
```

Install **SGLang** (`>=0.5.14`) and **SpecForge** (`v0.2.x`, with `specforge/modeling/draft/dflash.py` and native `loss_type: dpace` support) following their official instructions, then verify and apply the ShareDraft patches:

```bash
# Dry-run first to verify clean patch application
bash scripts/apply_patches.sh --specforge-dir /path/to/SpecForge --dry-run

# Apply patches to installed SGLang and SpecForge
bash scripts/apply_patches.sh --specforge-dir /path/to/SpecForge
```

<details>
<summary><b>What the two patches modify</b></summary>

- [`patches/specforge_sharedraft.patch`](patches/specforge_sharedraft.patch) (5 files):
  - `specforge/modeling/draft/dflash.py`: Adds optional `emb_proj` and `out_proj` linear I/O interfaces (`use_io_adapters`, `target_hidden_size`) inherited by both DFlash and DSpark.
  - `specforge/training/assembly.py`: Adds prefix-based selective freezing (`SPECFORGE_TRAINABLE_PREFIXES`) and optional core-layer LoRA wrapping (`SPECFORGE_DRAFTER_LORA_RANK`).
  - `specforge/optimizer.py`: Adds configurable Adam $`\beta_2`$ (`SPECFORGE_ADAM_BETA2`), cosine floor (`SPECFORGE_COSINE_MIN_LR_RATIO`), and optional interface/body differential learning rates (`SPECFORGE_BODY_LR_SCALE`).
  - `specforge/data/template.py`: Registers the `glm4` chat template.
  - `specforge/modeling/target/target_utils.py`: Fixes VLM/Gemma-3 tied-weight resolution and applies $`\sqrt{d_T}`$ input-embedding scaling for Gemma-3 parity while keeping `lm_head` unscaled.
- [`patches/sglang_sharedraft.patch`](patches/sglang_sharedraft.patch):
  - Adds `emb_proj` / `out_proj`, pinned source mask-token embedding (`src_mask_embed.pt`), and auxiliary hidden-state capture support for Gemma-3 and GLM-4 in SGLang.

</details>

---

## Training Pipeline

All ShareDraft training runs follow the same four-stage pipeline, with canonical model pairs, capture layer IDs, block sizes, and chat templates documented in [`configs/presets.yaml`](configs/presets.yaml):

| Stage | Module | Artifact Written to `./work/` | Resumable? |
| :---: | :--- | :--- | :---: |
| **0** | `sharedraft.build_prompts` + `generate_data` | `prompts/{cal_512,train_12k}.jsonl`, `data/<tag>.jsonl` | Auto-skips completed `id`s |
| **1** | `sharedraft.align_{dflash,eagle3,dspark}` | `init_<tag>_cf/`, `configs/<tag>_sharedraft.yaml` | Reuses existing init (`FORCE_ALIGN=1` to rebuild) |
| **2** | `sharedraft.extract_hidden_states` *(or `_sglang`)* | `hidden_states/<tag>/rows_*/data_*.ckpt` | Atomic `.ckpt.tmp` → auto-skips existing |
| **3** | `specforge train` + `sharedraft.export_checkpoint` | `exports/<tag>_sharedraft/` (+ `max_abs_diff = 0.0` check) | Checkpoints saved every `STEPS / 2` |

### Step 1: Prepare Disjoint Calibration & On-Policy Training Data

Build strictly decontaminated calibration prompts (`512`) and training prompts (`12K`, 50/50 interleaved from `open-perfectblend` and `ultrachat_200k` so any prefix such as `[:2048]` stays balanced):

```bash
python3 -m sharedraft.build_prompts --out-dir ./work/prompts
```

Generate on-policy responses from your target LLM via SGLang (`--limit 2048` for the 2K budget, or `--limit 12000` for the 12K budget):

```bash
CUDA_VISIBLE_DEVICES=0,1 python3 -m sharedraft.generate_data \
  --model-path /models/Qwen3.5-27B \
  --prompts-path ./work/prompts/train_12k.jsonl \
  --out-path ./work/data/qwen35_27b_2k.jsonl \
  --limit 2048 --tp-size 2 --thinking-mode mixed_50_50
```

> [!TIP]
> Set `--thinking-mode` to match your target model: `mixed_50_50` for dual-mode targets (e.g., Qwen3.5), `thinking` for thinking-only models (e.g., `Qwen3-4B-Thinking-2507`), or `none` for standard instruct targets (`Llama-3`, `GLM-4`, `Gemma-3`, `Qwen3-4B-Instruct-2507`). For non-hybrid targets without Mamba layers, add `--no-mamba`.

### Step 2: Run End-to-End Alignment, Extraction, Training & Export

The unified entrypoint [`scripts/run_dflash.sh`](scripts/run_dflash.sh) executes all four stages (closed-form GLS init → offline target hidden-state extraction → interface-only SpecForge training → SGLang export + bit-exact core verification):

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

Upon completion, the ready-to-serve checkpoint is exported to `./work/exports/qwen35_4b_to_27b_sharedraft/` and verified bit-exact on every frozen core tensor (`[Core Check PASS] ... max_abs_diff=0.0`).

---

## Training Recipes

### 1. Data Scaling (12K Budget) & Loss Ablation (D-PACE vs. Vanilla CE)

- **12K scaling** (e.g., matching/surpassing official 800K native drafters on `Qwen3.5-27B`): generate data with `--limit 12000` and run with `STEPS=2400`.
- **Vanilla CE without D-PACE**: set `LOSS_TYPE=dflash` (useful for ablations or SpecForge builds without D-PACE enabled).

```bash
# 12K budget with default D-PACE (alpha=0.5)
STEPS=2400 bash scripts/run_dflash.sh

# 2K budget with vanilla decaying CE loss
LOSS_TYPE=dflash STEPS=600 bash scripts/run_dflash.sh
```

### 2. Cross-Attention & Cross-Family Transfer (`Δ_op > 0`): LoRA / Gradual Unfreezing / Diff-LR

When the underlying attention operator changes (e.g., Full Attention `Qwen3-4B-DFlash` → Hybrid Linear `Qwen3.5-4B`) or across model families (`Llama-3.1-8B`, `GLM-4-32B`, `Gemma-3-27B`), pure linear interfaces already recover 70–85% of native acceptance length. To further close the operator gap $`\Delta_{\mathrm{op}}`$, lightly adapt core layers using **LoRA** (folded cleanly back into standard weights at export) or **gradual layer unfreezing**:

```bash
# Option A: Interface + Core LoRA (rank=64, alpha=128; automatically merged on export)
TAG=qwen3_to_qwen35_4b_lora \
SRC_MODEL=/models/Qwen3-4B \
SRC_DRAFT=/models/Qwen3-4B-DFlash-b16 \
SRC_LAYERS="1,9,17,25,33" \
TARGET_MODEL=/models/Qwen3.5-4B \
TARGET_LAYERS="1,5,9,13,17,21,25,29" \
CAL_PROMPTS=./work/prompts/cal_512.jsonl \
TRAIN_DATA=./work/data/qwen35_4b_2k.jsonl \
CHAT_TEMPLATE=qwen3.5 \
GPUS=0,1 NPROC=2 STEPS=600 LORA_RANK=64 \
bash scripts/run_dflash.sh

# Option B: Interface + unfreeze the first k core layers (e.g., k=1..3)
UNFREEZE_LAYERS=3 bash scripts/run_dflash.sh

# Option C: Full-core differential LR (interfaces at 1.0x LR, core at 0.1x LR)
BODY_LR_SCALE=0.1 bash scripts/run_dflash.sh
```

### 3. Large Targets (70B BF16 & 397B FP8 MoE)

- **70B BF16 targets** (e.g., `Llama-3.3-70B-Instruct`, `BLOCK_SIZE=10`): enable multi-GPU sharded alignment and extraction with `DEVICE_MAP_AUTO=1`:

```bash
TAG=llama8b_to_70b \
SRC_MODEL=/models/Llama-3.1-8B-Instruct \
SRC_DRAFT=/models/LLaMA3.1-8B-Instruct-DFlash-UltraChat \
SRC_LAYERS="1,8,15,22,29" \
TARGET_MODEL=/models/Llama-3.3-70B-Instruct \
TARGET_LAYERS="1,19,37,55,73" \
CAL_PROMPTS=./work/prompts/cal_512.jsonl \
TRAIN_DATA=./work/data/llama70b_2k.jsonl \
CHAT_TEMPLATE=llama3 \
BLOCK_SIZE=10 DEVICE_MAP_AUTO=1 GPUS=0,1 NPROC=2 STEPS=600 \
bash scripts/run_dflash.sh
```

- **Giant FP8 MoE targets** (e.g., `Qwen3.5-397B-A17B-FP8` on 4 GPUs): extract both calibration and training hidden states in a single SGLang TP=4 pass using [`sharedraft/extract_hidden_states_sglang.py`](sharedraft/extract_hidden_states_sglang.py), then run `run_dflash.sh` with `TARGET_CAL_HS_DIR` and `SKIP_EXTRACT=1`:

```bash
# 1) Lockstep SGLang TP=4 capture for calibration + training hidden states
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
  -m sharedraft.extract_hidden_states_sglang \
  --model-path /models/Qwen3.5-397B-A17B-FP8 \
  --data-path ./work/data/qwen35_397b_2k.jsonl \
  --output-path ./work/hidden_states/qwen35_4b_to_397b \
  --target-layer-ids "1,9,17,25,33,41,49,57" \
  --cal-prompts-path ./work/prompts/cal_512.jsonl \
  --cal-output-path ./work/cal_hs/qwen35_397b \
  --tp-size 4 --trust-remote-code

# 2) GLS alignment (from pre-captured cal_*.ckpt) + 4-GPU D-PACE training + export
TAG=qwen35_4b_to_397b \
SRC_MODEL=/models/Qwen3.5-4B \
SRC_DRAFT=/models/Qwen3.5-4B-DFlash \
SRC_LAYERS="1,5,9,13,17,21,25,29" \
TARGET_MODEL=/models/Qwen3.5-397B-A17B-FP8 \
TARGET_LAYERS="1,9,17,25,33,41,49,57" \
CAL_PROMPTS=./work/prompts/cal_512.jsonl \
TRAIN_DATA=./work/data/qwen35_397b_2k.jsonl \
TARGET_CAL_HS_DIR=./work/cal_hs/qwen35_397b \
SKIP_EXTRACT=1 CHAT_TEMPLATE=qwen3.5 \
GPUS=0,1,2,3 NPROC=4 STEPS=600 \
bash scripts/run_dflash.sh
```

### 4. Other Drafter Families: EAGLE-3 & DSpark

ShareDraft applies the exact same frozen-core + interface adaptation recipe to **EAGLE-3** (reusing `midlayer.*`) and **DSpark** (reusing `layers.*`):

```bash
# EAGLE-3: Qwen3-4B-EAGLE3 -> Qwen3-8B (or Llama-3.1-8B -> Llama-3.3-70B with DEVICE_MAP_AUTO=1)
TAG=e3_qwen3_4b_to_8b \
SRC_MODEL=/models/Qwen3-4B \
SRC_DRAFT=/models/Qwen3-4B_eagle3 \
TARGET_MODEL=/models/Qwen3-8B \
CAL_PROMPTS=./work/prompts/cal_512.jsonl \
TRAIN_DATA=./work/data/qwen3_8b_2k.jsonl \
CHAT_TEMPLATE=qwen3 \
GPUS=0,1 NPROC=2 STEPS=600 \
bash scripts/run_eagle3.sh

# DSpark: Qwen3.8-27B-DSpark -> Qwen3.5-27B
TAG=dspark_to_qwen35_27b \
SRC_DRAFT=/models/Qwen3.8-27B-DSpark \
PROXY_SRC_MODEL=/models/Qwen3.5-27B \
TARGET_MODEL=/models/Qwen3.5-27B \
TARGET_LAYERS="5,19,33,47,61" \
CAL_PROMPTS=./work/prompts/cal_512.jsonl \
TRAIN_DATA=./work/data/qwen35_27b_2k.jsonl \
CHAT_TEMPLATE=qwen3.5 \
GPUS=0,1 NPROC=2 STEPS=600 \
bash scripts/run_dspark.sh
```

### 5. 0-Step Quantization Reuse (FP8 / AWQ / INT4)

No calibration or training is required when reusing a BF16 drafter for a quantized version of the same target model — pass the BF16 drafter directory directly to `--speculative-draft-model-path` in SGLang.

---

## Fault Tolerance & Configuration

ShareDraft's training scripts are designed so long runs and multi-GPU jobs recover cleanly from interruptions or memory constraints:

- **Automatic Resume Across All Stages**:
  - `generate_data.py` records completed prompt `id`s incrementally and skips them on restart.
  - `extract_hidden_states.py` and `extract_hidden_states_sglang.py` write via atomic `.ckpt.tmp` → `os.replace()` and remove incomplete `.ckpt.tmp` files on startup before skipping finished samples.
  - `run_dflash.sh`, `run_eagle3.sh`, and `run_dspark.sh` automatically reuse an existing `init_${TAG}_cf/` alignment unless `FORCE_ALIGN=1` is set.
- **Bit-Exact Core Verification**: In interface-only mode (`LORA_RANK=0`, `UNFREEZE_LAYERS=0`), `export_checkpoint.py` verifies `max_abs_diff == 0.0` against the source drafter on every frozen core tensor (`layers.*`, `norm.*` for DFlash/DSpark; `midlayer.*` for EAGLE-3).
- **Cross-Family Numerical Parity**: `align_dflash.py` automatically detects Gemma-3 (`model_type in {gemma3, gemma3_text}`) to match SGLang's $`\sqrt{d_T}`$ input-embedding scaling and pins `src_mask_embed.pt` so reserved mask tokens preserve source-core geometry.

<details>
<summary><b>Complete Environment Variable Reference (<code>scripts/run_dflash.sh</code>)</b></summary>

| Variable | Default | Description |
| :--- | :---: | :--- |
| `GPUS` / `NPROC` | `0,1` / `2` | Visible CUDA devices and training worker count |
| `STEPS` | `600` | Optimization steps (`600` for 2K, `2400` for 12K at `EFF_BS=32`) |
| `LR` | `6e-4` | Peak AdamW learning rate ($`\beta_2 = 0.95`$, cosine decay to $`0.1\times`$ LR) |
| `MICRO_BS` / `EFF_BS` | `2` / `32` | Per-GPU micro-batch size (lower to `1` on tighter VRAM) and global batch size |
| `BLOCK_SIZE` | `16` | Speculative draft block size (`16` for Qwen/GLM/Gemma, `10` for Llama-3) |
| `LOSS_TYPE` / `DPACE_ALPHA` | `dpace` / `0.5` | Training objective (`dpace` or vanilla CE `dflash`) |
| `LORA_RANK` | `0` | Core LoRA rank (`0` = frozen core; `64` recommended when $`\Delta_{\mathrm{op}} > 0`$) |
| `UNFREEZE_LAYERS` | `0` | Number of leading core layers to unfreeze alongside interfaces (`0..3`) |
| `BODY_LR_SCALE` | `""` | Optional differential LR multiplier for core layers (e.g., `0.1`) |
| `DEVICE_MAP_AUTO` | `0` | Set `1` to shard 70B+ targets across GPUs during alignment & extraction |
| `TARGET_CAL_HS_DIR` / `SKIP_EXTRACT` | `""` / `0` | Use pre-captured SGLang TP hidden states (e.g., 397B FP8 MoE) |
| `FORCE_ALIGN` | `0` | Set `1` to recompute closed-form GLS initialization even if cached |
| `MASTER_PORT` | `29891` | Distributed rendezvous port (override when running concurrent jobs) |

</details>

---

## Serving in SGLang

Load any exported ShareDraft checkpoint directly with SGLang (no custom serving wrapper required):

```bash
python3 -m sglang.launch_server \
  --model-path /models/Qwen3.5-27B \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path ./work/exports/qwen35_4b_to_27b_sharedraft \
  --speculative-dflash-block-size 16 \
  --tp-size 2 --dtype bfloat16 --attention-backend triton
```

*(For EAGLE-3 or DSpark checkpoints, switch `--speculative-algorithm` to `EAGLE3` or `DSPARK` accordingly.)*

---

## Repository Structure

```text
ShareDraft/
├── configs/
│   └── presets.yaml                        # Canonical model pairs, layer IDs, and chat templates
├── patches/
│   ├── sglang_sharedraft.patch             # SGLang linear I/O interfaces, pinned mask & aux capture
│   └── specforge_sharedraft.patch          # SpecForge linear I/O interfaces, freezing, LoRA & diff-LR
├── sharedraft/
│   ├── __init__.py
│   ├── utils.py                            # Chunked GPU ridge CV, model inspection & YAML builders
│   ├── build_prompts.py                    # Decontaminated 512 calibration + 12K training prompt builder
│   ├── generate_data.py                    # Resumable SGLang on-policy target response generator
│   ├── align_dflash.py                     # Closed-form GLS 3-end alignment + ||fc||_F rescaling
│   ├── align_eagle3.py                     # Closed-form alignment for EAGLE-3 (midlayer.* reuse)
│   ├── align_dspark.py                     # Closed-form alignment for DSpark (layers.* reuse)
│   ├── extract_hidden_states.py            # Multi-GPU / sharded HF offline hidden-state extractor
│   ├── extract_hidden_states_sglang.py     # Lockstep SGLang TP extractor for 397B+ FP8 MoE targets
│   └── export_checkpoint.py                # SGLang HF exporter, LoRA merge & bit-exact core check
└── scripts/
    ├── apply_patches.sh                    # Patch verifier & installer for SGLang and SpecForge
    ├── run_dflash.sh                       # End-to-end resumable DFlash training & export entrypoint
    ├── run_eagle3.sh                       # End-to-end resumable EAGLE-3 training & export entrypoint
    └── run_dspark.sh                       # End-to-end resumable DSpark training & export entrypoint
```

---

## Acknowledgements

ShareDraft builds upon [DFlash](https://github.com/z-lab/dflash), [SpecForge](https://github.com/sgl-project/SpecForge), [SGLang](https://github.com/sgl-project/sglang), [EAGLE-3](https://github.com/SafeAILab/EAGLE), and [DSpark](https://arxiv.org/abs/2607.05147). We thank the authors for releasing open-source code and draft checkpoints.

## Citation

If you find ShareDraft useful in your research or engineering, please cite:

```bibtex
@misc{hua2026sharedraft,
  title        = {ShareDraft: Adapting a Shared Drafting Core to Heterogeneous Target LLMs via Linear Interfaces},
  author       = {Hua, Zhixiu and Sun, Bohan and Shen, Yuhao and Su, Zunhai and Chen, Zhijin},
  year         = {2026},
  howpublished = {\url{https://lazycat1119.github.io/posts/sharedraft/}}
}
```
