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

from sharedraft.utils import load_weights_any


def merge_lora_state_dict(raw_sd: dict, lora_rank: int, lora_alpha: float) -> tuple[dict, int]:
    scaling = float(lora_alpha) / float(lora_rank) if lora_rank > 0 else 0.0
    merged = {}
    base_keys = [k for k in raw_sd if k.endswith(".base.weight")]
    handled = set()
    for bk in base_keys:
        prefix = bk[: -len(".base.weight")]
        ak, bk2 = f"{prefix}.lora_A.weight", f"{prefix}.lora_B.weight"
        handled.update([bk, ak, bk2])
        W = raw_sd[bk].float()
        if ak in raw_sd and bk2 in raw_sd:
            W = W + (raw_sd[bk2].float() @ raw_sd[ak].float()) * scaling
        merged[f"{prefix}.weight"] = W.to(torch.bfloat16).contiguous()

    for k, v in raw_sd.items():
        if k in handled or ".lora_" in k or ".base." in k:
            continue
        merged[k] = v.to(torch.bfloat16).contiguous() if v.is_floating_point() else v.contiguous()
    return merged, len(base_keys)


def verify_core_unchanged(src_dir: Path, exported_sd: dict, prefixes: tuple[str, ...]):
    src_sd = load_weights_any(src_dir)
    checked, max_diff = 0, 0.0
    for k, sv in src_sd.items():
        if not any(k.startswith(p) for p in prefixes):
            continue
        if k not in exported_sd:
            raise AssertionError(f"Missing core tensor {k} in exported checkpoint")
        diff = float((exported_sd[k].float() - sv.to(torch.bfloat16).float()).abs().max().item())
        max_diff = max(max_diff, diff)
        checked += 1
    if checked == 0:
        raise AssertionError(f"Core check matched 0 tensors for prefixes {prefixes}")
    if max_diff != 0.0:
        raise AssertionError(f"Core weights changed: max_abs_diff={max_diff} > 0 for prefixes {prefixes}")
    print(f"[Core Check PASS] prefixes={prefixes} tensors={checked} max_abs_diff=0.0", flush=True)


def main():
    p = argparse.ArgumentParser(description="Export ShareDraft checkpoint to SGLang-ready HuggingFace directory.")
    p.add_argument("--family", choices=["dflash", "eagle3", "dspark"], default="dflash")
    p.add_argument("--checkpoint", required=True, help="SpecForge step directory containing training_state.pt")
    p.add_argument("--draft-config", required=True, help="Draft model config.json path")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--lora-rank", type=int, default=0)
    p.add_argument("--lora-alpha", type=float, default=0.0)
    p.add_argument("--target-hidden-size", type=int, default=0)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--vocab-map", default="", help="EAGLE-3 vocab_map.pt containing d2t/t2d")
    p.add_argument("--copy-mask-embed", default="", help="Optional src_mask_embed.pt to copy alongside weights")
    p.add_argument("--verify-core-src", default="", help="Optional source drafter dir for bit-exact core check")
    p.add_argument("--core-prefixes", default="", help="Comma-separated core prefixes (auto by family if omitted)")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = torch.load(str(Path(args.checkpoint) / "training_state.pt"), map_location="cpu", weights_only=False)
    exported, n_merged = merge_lora_state_dict(state["draft_state_dict"], args.lora_rank, args.lora_alpha)

    if args.family == "eagle3" and args.vocab_map:
        vm = torch.load(args.vocab_map, map_location="cpu", weights_only=False)
        for bk in ("d2t", "t2d"):
            if bk not in exported and bk in vm:
                exported[bk] = vm[bk].contiguous()

    if args.verify_core_src:
        if args.core_prefixes:
            prefs = tuple(x.strip() for x in args.core_prefixes.split(",") if x.strip())
        elif args.family == "eagle3":
            prefs = ("midlayer.",)
        else:
            prefs = ("layers.", "norm.")
        verify_core_unchanged(Path(args.verify_core_src), exported, prefs)

    save_file(exported, str(out_dir / "model.safetensors"))

    cfg = json.loads(Path(args.draft_config).read_text(encoding="utf-8"))
    if args.family == "dflash":
        cfg["architectures"] = ["DFlashDraftModel"]
        cfg["block_size"] = int(args.block_size)
        if args.target_hidden_size > 0:
            cfg["target_hidden_size"] = int(args.target_hidden_size)
            cfg["use_io_adapters"] = True
    elif args.family == "eagle3":
        cfg["architectures"] = ["LlamaForCausalLMEagle3"]
    else:
        cfg["architectures"] = ["DSparkDraftModel"]
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    if args.copy_mask_embed and Path(args.copy_mask_embed).is_file():
        shutil.copy2(args.copy_mask_embed, out_dir / "src_mask_embed.pt")

    print(f"[Export:{args.family}] DONE -> {out_dir} (tensors={len(exported)}, merged_lora={n_merged})", flush=True)


if __name__ == "__main__":
    main()
