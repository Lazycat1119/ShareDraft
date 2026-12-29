#!/usr/bin/env python3
"""SGLang tensor-parallel offline hidden-state & calibration extractor.

Designed for large or FP8 MoE target models (e.g., Qwen3.5-397B-A17B-FP8) that
cannot be loaded directly via HuggingFace single-process forward passes.

In a single model load, extracts both:
  1. Disjoint calibration hidden states (--cal-prompts-path -> --cal-output-path/cal_XXXXXX.ckpt),
     which feed directly into `sharedraft.align_dflash --target-cal-hs-dir`.
  2. Training trajectory hidden states (--data-path -> --output-path/rows_XXXX_YYYY/data_XXXXXX.ckpt).

All TP ranks execute in lockstep; only TP rank 0 writes atomic `.ckpt` files,
so interrupted runs resume cleanly without recomputing completed samples.

Usage:
  torchrun --nproc_per_node=4 -m sharedraft.extract_hidden_states_sglang \
    --model-path /models/Qwen3.5-397B-A17B-FP8 \
    --data-path ./work/data/qwen35_397b_2k.jsonl \
    --output-path ./work/hidden_states/qwen35_397b \
    --target-layer-ids "1,9,17,25,33,41,49,57" \
    --cal-prompts-path ./work/prompts/cal_512.jsonl \
    --cal-output-path ./work/cal_hs/qwen35_397b \
    --tp-size 4 --trust-remote-code
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from sharedraft.extract_hidden_states import has_consecutive_supervised_tokens


def main():
    from specforge.distributed import destroy_distributed, get_tp_group, init_distributed, is_tp_rank_0
    from specforge.offline_capture import load_offline_capture

    parser = argparse.ArgumentParser(description="SGLang TP offline hidden-state extractor for large/FP8 MoE targets.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--target-layer-ids", required=True)
    parser.add_argument("--cal-prompts-path", default="")
    parser.add_argument("--cal-output-path", default="")
    parser.add_argument("--cal-limit", type=int, default=512)
    parser.add_argument("--max-doc-tokens", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--tp-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=500)
    parser.add_argument("--mem-fraction-static", type=float, default=0.80)
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--attention-backend", default="triton")
    parser.add_argument("--no-mamba", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    layer_ids = [int(x.strip()) for x in args.target_layer_ids.split(",") if x.strip()]
    init_distributed(timeout=2000, tp_size=args.tp_size)
    tp_group = get_tp_group()
    is_rank0 = is_tp_rank_0()
    start_time = time.time()

    out_root = Path(args.output_path)
    cal_root = Path(args.cal_output_path) if args.cal_output_path else None
    if is_rank0:
        out_root.mkdir(parents=True, exist_ok=True)
        for tmp_file in out_root.rglob("*.ckpt.tmp"):
            tmp_file.unlink(missing_ok=True)
        if cal_root is not None:
            cal_root.mkdir(parents=True, exist_ok=True)
            for tmp_file in cal_root.rglob("*.ckpt.tmp"):
                tmp_file.unlink(missing_ok=True)
    dist.barrier()

    rows, seen_ids = [], set()
    with Path(args.data_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            record_id = record.get("id")
            if record_id is not None and record_id in seen_ids:
                continue
            if record_id is not None:
                seen_ids.add(record_id)
            rows.append(record)

    traj_items, skipped = [], 0
    for idx, record in enumerate(rows):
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
        group_start = (idx // args.group_size) * args.group_size
        group_dir = out_root / f"rows_{group_start:04d}_{group_start + args.group_size - 1:04d}"
        out_file = group_dir / f"data_{idx:06d}.ckpt"
        traj_items.append((idx, group_dir, out_file, full_ids, loss_mask))
    traj_items.sort(key=lambda item: (len(item[3]), item[0]))

    if is_rank0:
        need_traj = [not (item[2].exists() and item[2].stat().st_size > 0) for item in traj_items]
        need_traj_tensor = torch.tensor(need_traj, dtype=torch.bool, device="cuda")
    else:
        need_traj_tensor = torch.zeros(len(traj_items), dtype=torch.bool, device="cuda")
    if traj_items:
        dist.broadcast(need_traj_tensor, src=0, group=tp_group)
    pending_traj = [item for item, needed in zip(traj_items, need_traj_tensor.cpu().tolist()) if needed]

    pending_cal = []
    if args.cal_prompts_path and cal_root is not None:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code)
        with Path(args.cal_prompts_path).open(encoding="utf-8") as handle:
            cal_texts = [json.loads(line)["prompt"] for line in handle if line.strip()][: args.cal_limit]
        cal_items = []
        for cal_idx, text in enumerate(cal_texts):
            token_ids = tokenizer.encode(text, add_special_tokens=False)[: args.max_doc_tokens]
            if len(token_ids) < 8:
                continue
            cal_items.append((cal_idx, cal_root / f"cal_{cal_idx:06d}.ckpt", token_ids))
        if is_rank0:
            need_cal = [not (item[1].exists() and item[1].stat().st_size > 0) for item in cal_items]
            need_cal_tensor = torch.tensor(need_cal, dtype=torch.bool, device="cuda")
        else:
            need_cal_tensor = torch.zeros(len(cal_items), dtype=torch.bool, device="cuda")
        if cal_items:
            dist.broadcast(need_cal_tensor, src=0, group=tp_group)
        pending_cal = [item for item, needed in zip(cal_items, need_cal_tensor.cpu().tolist()) if needed]

    if is_rank0:
        print(
            f"[SGLang HS] model={args.model_path} layers={layer_ids} "
            f"traj_todo={len(pending_traj)}/{len(traj_items)} (skipped={skipped}) cal_todo={len(pending_cal)}",
            flush=True,
        )

    if not pending_traj and not pending_cal:
        if is_rank0:
            print("[SGLang HS] All checkpoints already present; nothing to extract.", flush=True)
        destroy_distributed()
        return

    sglang_kwargs = {
        "attention_backend": args.attention_backend,
        "mem_fraction_static": args.mem_fraction_static,
        "context_length": args.context_length,
        "disable_radix_cache": True,
        "disable_custom_all_reduce": args.tp_size > 1,
        "max_running_requests": 1,
        "max_total_tokens": args.context_length,
    }
    if not args.no_mamba:
        sglang_kwargs["mamba_ssm_dtype"] = "float32"

    try:
        target_model = load_offline_capture(
            args.model_path,
            torch_dtype="bfloat16",
            trust_remote_code=args.trust_remote_code,
            **sglang_kwargs,
        )
        target_model.set_capture_layers(layer_ids, capture_method="dflash")
        if is_rank0:
            print(f"[SGLang HS] Target loaded in {time.time() - start_time:.1f}s", flush=True)

        for step, (cal_idx, cal_file, token_ids) in enumerate(pending_cal, start=1):
            input_tensor = torch.tensor([token_ids], dtype=torch.long, device="cuda")
            attention_mask = torch.ones_like(input_tensor)
            capture = target_model.capture(
                input_ids=input_tensor,
                attention_mask=attention_mask,
                loss_mask=attention_mask,
            )
            if is_rank0:
                hidden_states = capture.hidden_states[0].detach().cpu().to(torch.bfloat16).contiguous()
                payload = {
                    "doc_idx": cal_idx,
                    "input_ids": torch.tensor(token_ids, dtype=torch.long),
                    "hidden_states": hidden_states,
                }
                tmp_file = cal_file.with_suffix(".ckpt.tmp")
                torch.save(payload, tmp_file)
                os.replace(tmp_file, cal_file)
                if step % 100 == 0 or step == len(pending_cal):
                    print(f"[SGLang HS CAL] {step}/{len(pending_cal)} ({time.time() - start_time:.1f}s)", flush=True)

        for step, (_idx, group_dir, out_file, full_ids, loss_mask) in enumerate(pending_traj, start=1):
            input_tensor = torch.tensor([full_ids], dtype=torch.long, device="cuda")
            attention_mask = torch.ones_like(input_tensor)
            capture = target_model.capture(
                input_ids=input_tensor,
                attention_mask=attention_mask,
                loss_mask=loss_mask.unsqueeze(0).cuda(),
            )
            if is_rank0:
                group_dir.mkdir(parents=True, exist_ok=True)
                hidden_states = capture.hidden_states[0].detach().cpu().to(torch.bfloat16).contiguous()
                payload = {
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "loss_mask": loss_mask,
                    "hidden_states": hidden_states,
                }
                tmp_file = out_file.with_suffix(".ckpt.tmp")
                torch.save(payload, tmp_file)
                os.replace(tmp_file, out_file)
                if step % 100 == 0 or step == len(pending_traj):
                    print(f"[SGLang HS TRAJ] {step}/{len(pending_traj)} ({time.time() - start_time:.1f}s)", flush=True)
    finally:
        destroy_distributed()

    if is_rank0:
        print(f"[SGLang HS] DONE in {(time.time() - start_time) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
