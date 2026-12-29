#!/usr/bin/env python3
"""Export SpecForge checkpoints to SGLang-ready HuggingFace format with optional
LoRA folding and bit-exact core invariance verification (`max_abs_diff == 0.0`).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from sharedraft.utils import load_weights_any, resolve_model_dir


def merge_lora_state_dict(raw_sd: dict, lora_rank: int, lora_alpha: float) -> tuple[dict, int]:
    scaling = float(lora_alpha) / float(lora_rank) if lora_rank > 0 else 0.0
    merged = {}
    base_keys = [key for key in raw_sd if key.endswith(".base.weight")]
    handled = set()

    for base_key in base_keys:
        prefix = base_key[: -len(".base.weight")]
        lora_a_key = f"{prefix}.lora_A.weight"
        lora_b_key = f"{prefix}.lora_B.weight"
        handled.update((base_key, lora_a_key, lora_b_key))
        weight = raw_sd[base_key].float()
        if lora_a_key in raw_sd and lora_b_key in raw_sd:
            weight = weight + (raw_sd[lora_b_key].float() @ raw_sd[lora_a_key].float()) * scaling
        merged[f"{prefix}.weight"] = weight.to(torch.bfloat16).contiguous()

    for key, value in raw_sd.items():
        if key in handled or ".lora_" in key or ".base." in key:
            continue
        merged[key] = value.to(torch.bfloat16).contiguous() if value.is_floating_point() else value.contiguous()
    return merged, len(base_keys)


def verify_core_unchanged(src_dir: Path, exported_sd: dict, prefixes: tuple[str, ...]):
    src_state_dict = load_weights_any(src_dir)
    checked, max_diff = 0, 0.0
    for key, src_tensor in src_state_dict.items():
        if not any(key.startswith(prefix) for prefix in prefixes):
            continue
        if key not in exported_sd:
            raise AssertionError(f"Missing core tensor {key} in exported checkpoint")
        diff = float((exported_sd[key].float() - src_tensor.to(torch.bfloat16).float()).abs().max().item())
        max_diff = max(max_diff, diff)
        checked += 1
    if checked == 0:
        raise AssertionError(f"Core check matched 0 tensors for prefixes {prefixes}")
    if max_diff != 0.0:
        raise AssertionError(f"Core weights changed: max_abs_diff={max_diff} > 0 for prefixes {prefixes}")
    print(f"[Core Check PASS] prefixes={prefixes} tensors={checked} max_abs_diff=0.0", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Export ShareDraft checkpoint to SGLang-ready HuggingFace directory.")
    parser.add_argument("--family", choices=["dflash", "eagle3", "dspark"], default="dflash")
    parser.add_argument("--checkpoint", required=True, help="SpecForge step directory containing training_state.pt")
    parser.add_argument("--draft-config", required=True, help="Draft model config.json path")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lora-rank", type=int, default=0)
    parser.add_argument("--lora-alpha", type=float, default=0.0)
    parser.add_argument("--target-hidden-size", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--vocab-map", default="", help="EAGLE-3 vocab_map.pt containing d2t/t2d")
    parser.add_argument("--copy-mask-embed", default="", help="Optional src_mask_embed.pt to copy alongside weights")
    parser.add_argument("--verify-core-src", default="", help="Optional source drafter dir for bit-exact core check")
    parser.add_argument("--core-prefixes", default="", help="Comma-separated core prefixes (auto by family if omitted)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = torch.load(str(Path(args.checkpoint) / "training_state.pt"), map_location="cpu", weights_only=False)
    exported, num_merged = merge_lora_state_dict(state["draft_state_dict"], args.lora_rank, args.lora_alpha)

    if args.family == "eagle3" and args.vocab_map:
        vocab_map = torch.load(args.vocab_map, map_location="cpu", weights_only=False)
        for key in ("d2t", "t2d"):
            if key not in exported and key in vocab_map:
                exported[key] = vocab_map[key].contiguous()

    if args.verify_core_src:
        if args.core_prefixes:
            core_prefixes = tuple(x.strip() for x in args.core_prefixes.split(",") if x.strip())
        elif args.family == "eagle3":
            core_prefixes = ("midlayer.",)
        else:
            core_prefixes = ("layers.", "norm.")
        verify_core_unchanged(resolve_model_dir(args.verify_core_src), exported, core_prefixes)

    save_file(exported, str(out_dir / "model.safetensors"))

    draft_cfg = json.loads(Path(args.draft_config).read_text(encoding="utf-8"))
    if args.family == "dflash":
        draft_cfg["architectures"] = ["DFlashDraftModel"]
        draft_cfg["block_size"] = int(args.block_size)
        if args.target_hidden_size > 0:
            draft_cfg["target_hidden_size"] = int(args.target_hidden_size)
            draft_cfg["use_io_adapters"] = True
    elif args.family == "eagle3":
        draft_cfg["architectures"] = ["LlamaForCausalLMEagle3"]
    else:
        draft_cfg["architectures"] = ["DSparkDraftModel"]
    (out_dir / "config.json").write_text(json.dumps(draft_cfg, indent=2) + "\n", encoding="utf-8")

    if args.copy_mask_embed and Path(args.copy_mask_embed).is_file():
        shutil.copy2(args.copy_mask_embed, out_dir / "src_mask_embed.pt")

    print(f"[Export:{args.family}] DONE -> {out_dir} (tensors={len(exported)}, merged_lora={num_merged})", flush=True)


if __name__ == "__main__":
    main()
