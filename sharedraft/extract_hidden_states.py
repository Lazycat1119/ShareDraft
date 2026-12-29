#!/usr/bin/env python3
"""Unified offline hidden-state extractor for DFlash, EAGLE-3, and DSpark."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from sharedraft.utils import get_backbone, load_hf_model, register_layer_hooks


def has_consecutive_supervised_tokens(loss_mask: torch.Tensor) -> bool:
    if loss_mask.numel() < 2:
        return False
    mask = loss_mask.bool()
    return bool((mask[:-1] & mask[1:]).any().item())


def main():
    parser = argparse.ArgumentParser(description="Extract offline target hidden states for ShareDraft training.")
    parser.add_argument("--family", choices=["dflash", "eagle3", "dspark"], default="dflash")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--target-layer-ids", default="", help="Comma-separated layer IDs (auto-selected for eagle3 if omitted)")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=500)
    parser.add_argument("--device-map-auto", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.output_path)
    out_root.mkdir(parents=True, exist_ok=True)
    for stale_tmp in out_root.rglob(f"*.ckpt.r{args.rank}.tmp"):
        stale_tmp.unlink(missing_ok=True)
    if args.rank == 0:
        for stale_tmp in out_root.rglob("*.ckpt.tmp"):
            stale_tmp.unlink(missing_ok=True)

    rows, seen_ids = [], set()
    with Path(args.data_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            record_id = record.get("id")
            if record_id is not None and record_id in seen_ids:
                continue
            if record_id is not None:
                seen_ids.add(record_id)
            rows.append((len(rows), record))

    if args.device_map_auto:
        shard_rows = rows
        device_map: object = "auto"
    else:
        shard_rows = [item for item in rows if item[0] % args.world_size == args.rank]
        device_name = "cuda:0" if torch.cuda.device_count() <= 1 else f"cuda:{args.rank}"
        device_map = {"": device_name}

    model = load_hf_model(
        args.model_path,
        device_map=device_map,
        trust_remote_code=args.trust_remote_code,
    )

    backbone = get_backbone(model)
    input_device = next(backbone.parameters()).device
    model_cfg = getattr(model.config, "text_config", model.config)
    num_layers = int(model_cfg.num_hidden_layers)

    if args.target_layer_ids.strip():
        layer_ids = [int(x.strip()) for x in args.target_layer_ids.split(",") if x.strip()]
    elif args.family == "eagle3":
        layer_ids = [1, num_layers // 2 - 1, num_layers - 4]
    else:
        raise ValueError("--target-layer-ids is required for dflash and dspark")

    captured: dict[int, torch.Tensor] = {}
    handles = register_layer_hooks(backbone.layers, layer_ids, captured)

    start_time = time.time()
    saved, skipped = 0, 0
    pending = []
    for global_idx, record in shard_rows:
        group_start = (global_idx // args.group_size) * args.group_size
        group_dir = out_root / f"rows_{group_start:04d}_{group_start + args.group_size - 1:04d}"
        out_file = group_dir / f"data_{global_idx:06d}.ckpt"
        if out_file.exists() and out_file.stat().st_size > 0:
            saved += 1
            continue
        prompt_ids, output_ids = record["prompt_ids"], record["output_ids"]
        full_ids = (prompt_ids + output_ids)[: args.max_length]
        mask = ([0] * len(prompt_ids) + [1] * len(output_ids))[: args.max_length]
        if len(full_ids) < 6:
            skipped += 1
            continue
        loss_mask = torch.tensor(mask, dtype=torch.long)
        if not has_consecutive_supervised_tokens(loss_mask):
            skipped += 1
            continue
        pending.append((global_idx, group_dir, out_file, full_ids, loss_mask))
    pending.sort(key=lambda item: len(item[3]))

    try:
        with torch.no_grad():
            for _global_idx, group_dir, out_file, full_ids, loss_mask in pending:
                group_dir.mkdir(parents=True, exist_ok=True)
                input_ids = torch.tensor([full_ids], dtype=torch.long, device=input_device)
                captured.clear()
                outputs = backbone(input_ids=input_ids, output_hidden_states=False, use_cache=False)
                aux_hidden = torch.cat([captured[lid][0] for lid in layer_ids], dim=-1).to(torch.bfloat16)
                captured.clear()

                if args.family == "dflash":
                    payload = {
                        "input_ids": input_ids[0].cpu(),
                        "loss_mask": loss_mask,
                        "hidden_states": aux_hidden,
                    }
                elif args.family == "eagle3":
                    payload = {
                        "input_ids": input_ids[0].cpu(),
                        "loss_mask": loss_mask,
                        "aux_hidden_state": aux_hidden,
                        "hidden_state": outputs.last_hidden_state[0].detach().cpu().to(torch.bfloat16),
                    }
                else:
                    payload = {
                        "input_ids": input_ids[0].cpu(),
                        "loss_mask": loss_mask,
                        "hidden_states": aux_hidden,
                        "target_last_hidden_states": outputs.last_hidden_state[0].detach().cpu().to(torch.bfloat16),
                    }
                del outputs
                tmp_file = out_file.with_suffix(f".ckpt.r{args.rank}.tmp")
                torch.save(payload, tmp_file)
                os.replace(tmp_file, out_file)
                saved += 1
                if saved % 100 == 0:
                    print(
                        f"[Extract:{args.family} r{args.rank}] saved={saved}/{len(shard_rows)} ({time.time() - start_time:.1f}s)",
                        flush=True,
                    )
    finally:
        for handle in handles:
            handle.remove()

    print(
        f"[Extract:{args.family} r{args.rank}] DONE saved={saved} skipped={skipped} ({time.time() - start_time:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
