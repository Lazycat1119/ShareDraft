#!/usr/bin/env python3
"""Unified offline hidden-state extractor for DFlash, EAGLE-3, and DSpark."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from sharedraft.utils import get_backbone


def has_consecutive_supervised_tokens(loss_mask: torch.Tensor) -> bool:
    if loss_mask.numel() < 2:
        return False
    m = loss_mask.bool()
    return bool((m[:-1] & m[1:]).any().item())


def main():
    ap = argparse.ArgumentParser(description="Extract offline target hidden states for ShareDraft training.")
    ap.add_argument("--family", choices=["dflash", "eagle3", "dspark"], default="dflash")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--output-path", required=True)
    ap.add_argument("--target-layer-ids", default="", help="Comma-separated layer IDs (auto-selected for eagle3 if omitted)")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--group-size", type=int, default=500)
    ap.add_argument("--device-map-auto", action="store_true")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.output_path)
    out_root.mkdir(parents=True, exist_ok=True)

    rows, seen_ids = [], set()
    for line in Path(args.data_path).open(encoding="utf-8"):
        if not line.strip():
            continue
        obj = json.loads(line)
        rid = obj.get("id")
        if rid is not None and rid in seen_ids:
            continue
        if rid is not None:
            seen_ids.add(rid)
        rows.append((len(rows), obj))

    if args.device_map_auto:
        my_rows = rows
        dmap = "auto"
    else:
        my_rows = [item for item in rows if item[0] % args.world_size == args.rank]
        dev = "cuda:0" if torch.cuda.device_count() <= 1 else f"cuda:{args.rank}"
        dmap = {"": dev}

    load_kw = dict(torch_dtype=torch.bfloat16, device_map=dmap, trust_remote_code=args.trust_remote_code)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_path, **load_kw).eval()
    except ValueError:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(args.model_path, **load_kw).eval()

    lm = get_backbone(model)
    in_dev = next(lm.parameters()).device
    cfg = getattr(model.config, "text_config", model.config)
    num_layers = int(cfg.num_hidden_layers)

    if args.target_layer_ids.strip():
        layer_ids = [int(x.strip()) for x in args.target_layer_ids.split(",") if x.strip()]
    elif args.family == "eagle3":
        layer_ids = [1, num_layers // 2 - 1, num_layers - 4]
    else:
        raise ValueError("--target-layer-ids is required for dflash and dspark")

    captured, hooks = {}, []
    for lid in layer_ids:
        def _mk(k):
            return lambda _m, _i, o: captured.__setitem__(k, (o[0] if isinstance(o, tuple) else o).detach().cpu())
        hooks.append(lm.layers[lid].register_forward_hook(_mk(lid)))

    t0 = time.time()
    saved, skipped = 0, 0
    todo = []
    for global_idx, r in my_rows:
        grp = (global_idx // args.group_size) * args.group_size
        grp_dir = out_root / f"rows_{grp:04d}_{grp + args.group_size - 1:04d}"
        out_file = grp_dir / f"data_{global_idx:06d}.ckpt"
        if out_file.exists() and out_file.stat().st_size > 0:
            saved += 1
            continue
        p_ids, o_ids = r["prompt_ids"], r["output_ids"]
        full_ids = (p_ids + o_ids)[: args.max_length]
        mask = ([0] * len(p_ids) + [1] * len(o_ids))[: args.max_length]
        if len(full_ids) < 6:
            skipped += 1
            continue
        loss_mask = torch.tensor(mask, dtype=torch.long)
        if not has_consecutive_supervised_tokens(loss_mask):
            skipped += 1
            continue
        todo.append((global_idx, grp_dir, out_file, full_ids, loss_mask))
    todo.sort(key=lambda x: len(x[3]))

    if args.rank == 0:
        for tmp in out_root.rglob("*.ckpt.tmp"):
            tmp.unlink(missing_ok=True)

    try:
        with torch.no_grad():
            for global_idx, grp_dir, out_file, full_ids, loss_mask in todo:
                grp_dir.mkdir(parents=True, exist_ok=True)
                input_ids = torch.tensor([full_ids], dtype=torch.long, device=in_dev)
                captured.clear()
                out = lm(input_ids=input_ids, output_hidden_states=False, use_cache=False)
                aux_h = torch.cat([captured[lid][0] for lid in layer_ids], dim=-1).to(torch.bfloat16)
                captured.clear()

                if args.family == "dflash":
                    payload = {
                        "input_ids": input_ids[0].cpu(),
                        "loss_mask": loss_mask,
                        "hidden_states": aux_h,
                    }
                elif args.family == "eagle3":
                    payload = {
                        "input_ids": input_ids[0].cpu(),
                        "loss_mask": loss_mask,
                        "aux_hidden_state": aux_h,
                        "hidden_state": out.last_hidden_state[0].detach().cpu().to(torch.bfloat16),
                    }
                else:
                    payload = {
                        "input_ids": input_ids[0].cpu(),
                        "loss_mask": loss_mask,
                        "hidden_states": aux_h,
                        "target_last_hidden_states": out.last_hidden_state[0].detach().cpu().to(torch.bfloat16),
                    }
                del out
                tmp_file = out_file.with_suffix(".ckpt.tmp")
                torch.save(payload, tmp_file)
                os.replace(tmp_file, out_file)
                saved += 1
                if saved % 100 == 0:
                    print(f"[Extract:{args.family} r{args.rank}] saved={saved}/{len(my_rows)} ({time.time() - t0:.1f}s)", flush=True)
    finally:
        for h in hooks:
            h.remove()

    print(f"[Extract:{args.family} r{args.rank}] DONE saved={saved} skipped={skipped} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
