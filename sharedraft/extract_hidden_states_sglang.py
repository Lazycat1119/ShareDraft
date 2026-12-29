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

    ap = argparse.ArgumentParser(description="SGLang TP offline hidden-state extractor for large/FP8 MoE targets.")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--output-path", required=True)
    ap.add_argument("--target-layer-ids", required=True)
    ap.add_argument("--cal-prompts-path", default="")
    ap.add_argument("--cal-output-path", default="")
    ap.add_argument("--cal-limit", type=int, default=512)
    ap.add_argument("--max-doc-tokens", type=int, default=256)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--tp-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=500)
    ap.add_argument("--mem-fraction-static", type=float, default=0.80)
    ap.add_argument("--context-length", type=int, default=8192)
    ap.add_argument("--attention-backend", default="triton")
    ap.add_argument("--no-mamba", action="store_true")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()

    layer_ids = [int(x.strip()) for x in args.target_layer_ids.split(",") if x.strip()]
    init_distributed(timeout=2000, tp_size=args.tp_size)
    tp_group = get_tp_group()
    rank0 = is_tp_rank_0()
    t0 = time.time()

    out_root = Path(args.output_path)
    cal_root = Path(args.cal_output_path) if args.cal_output_path else None
    if rank0:
        out_root.mkdir(parents=True, exist_ok=True)
        for tmp in out_root.rglob("*.ckpt.tmp"):
            tmp.unlink(missing_ok=True)
        if cal_root is not None:
            cal_root.mkdir(parents=True, exist_ok=True)
            for tmp in cal_root.rglob("*.ckpt.tmp"):
                tmp.unlink(missing_ok=True)
    dist.barrier()

    rows, seen = [], set()
    with Path(args.data_path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = r.get("id")
            if rid is not None and rid in seen:
                continue
            if rid is not None:
                seen.add(rid)
            rows.append(r)

    traj_items, skipped = [], 0
    for idx, r in enumerate(rows):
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
        grp = (idx // args.group_size) * args.group_size
        grp_dir = out_root / f"rows_{grp:04d}_{grp + args.group_size - 1:04d}"
        out_file = grp_dir / f"data_{idx:06d}.ckpt"
        traj_items.append((idx, grp_dir, out_file, full_ids, loss_mask))
    traj_items.sort(key=lambda x: (len(x[3]), x[0]))

    if rank0:
        need_traj = [not (it[2].exists() and it[2].stat().st_size > 0) for it in traj_items]
        need_t = torch.tensor(need_traj, dtype=torch.bool, device="cuda")
    else:
        need_t = torch.zeros(len(traj_items), dtype=torch.bool, device="cuda")
    if traj_items:
        dist.broadcast(need_t, src=0, group=tp_group)
    todo_traj = [it for it, flg in zip(traj_items, need_t.cpu().tolist()) if flg]

    todo_cal = []
    if args.cal_prompts_path and cal_root is not None:
        tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code)
        cal_texts = [
            json.loads(line)["prompt"]
            for line in Path(args.cal_prompts_path).open(encoding="utf-8")
            if line.strip()
        ][: args.cal_limit]
        cal_items = []
        for ci, txt in enumerate(cal_texts):
            ids = tok.encode(txt, add_special_tokens=False)[: args.max_doc_tokens]
            if len(ids) < 8:
                continue
            cal_items.append((ci, cal_root / f"cal_{ci:06d}.ckpt", ids))
        if rank0:
            need_cal = [not (it[1].exists() and it[1].stat().st_size > 0) for it in cal_items]
            need_c = torch.tensor(need_cal, dtype=torch.bool, device="cuda")
        else:
            need_c = torch.zeros(len(cal_items), dtype=torch.bool, device="cuda")
        if cal_items:
            dist.broadcast(need_c, src=0, group=tp_group)
        todo_cal = [it for it, flg in zip(cal_items, need_c.cpu().tolist()) if flg]

    if rank0:
        print(
            f"[SGLang HS] model={args.model_path} layers={layer_ids} "
            f"traj_todo={len(todo_traj)}/{len(traj_items)} (skipped={skipped}) cal_todo={len(todo_cal)}",
            flush=True,
        )

    if not todo_traj and not todo_cal:
        if rank0:
            print("[SGLang HS] All checkpoints already present; nothing to extract.", flush=True)
        destroy_distributed()
        return

    sgl_kw = dict(
        attention_backend=args.attention_backend,
        mem_fraction_static=args.mem_fraction_static,
        context_length=args.context_length,
        disable_radix_cache=True,
        disable_custom_all_reduce=(args.tp_size > 1),
        max_running_requests=1,
        max_total_tokens=args.context_length,
    )
    if not args.no_mamba:
        sgl_kw["mamba_ssm_dtype"] = "float32"

    try:
        target_model = load_offline_capture(
            args.model_path,
            torch_dtype="bfloat16",
            trust_remote_code=args.trust_remote_code,
            **sgl_kw,
        )
        target_model.set_capture_layers(layer_ids, capture_method="dflash")
        if rank0:
            print(f"[SGLang HS] Target loaded in {time.time() - t0:.1f}s", flush=True)

        for k, (ci, cf, ids) in enumerate(todo_cal):
            inp = torch.tensor([ids], dtype=torch.long, device="cuda")
            att = torch.ones_like(inp)
            cap = target_model.capture(input_ids=inp, attention_mask=att, loss_mask=att)
            if rank0:
                hs = cap.hidden_states[0].detach().cpu().to(torch.bfloat16).contiguous()
                payload = {"doc_idx": ci, "input_ids": torch.tensor(ids, dtype=torch.long), "hidden_states": hs}
                tmp = cf.with_suffix(".ckpt.tmp")
                torch.save(payload, tmp)
                os.replace(tmp, cf)
                if (k + 1) % 100 == 0 or (k + 1) == len(todo_cal):
                    print(f"[SGLang HS CAL] {k + 1}/{len(todo_cal)} ({time.time() - t0:.1f}s)", flush=True)

        for k, (idx, grp_dir, out_file, full_ids, loss_mask) in enumerate(todo_traj):
            inp = torch.tensor([full_ids], dtype=torch.long, device="cuda")
            att = torch.ones_like(inp)
            cap = target_model.capture(input_ids=inp, attention_mask=att, loss_mask=loss_mask.unsqueeze(0).cuda())
            if rank0:
                grp_dir.mkdir(parents=True, exist_ok=True)
                hs = cap.hidden_states[0].detach().cpu().to(torch.bfloat16).contiguous()
                payload = {
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "loss_mask": loss_mask,
                    "hidden_states": hs,
                }
                tmp = out_file.with_suffix(".ckpt.tmp")
                torch.save(payload, tmp)
                os.replace(tmp, out_file)
                if (k + 1) % 100 == 0 or (k + 1) == len(todo_traj):
                    print(f"[SGLang HS TRAJ] {k + 1}/{len(todo_traj)} ({time.time() - t0:.1f}s)", flush=True)
    finally:
        destroy_distributed()

    if rank0:
        print(f"[SGLang HS] DONE in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
