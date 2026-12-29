#!/usr/bin/env python3
"""Fixed-prompt multi-concurrency throughput sweep across BS in {1, 4, 8, 16}."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import time
from pathlib import Path

from transformers import AutoTokenizer

from sharedraft.eval_sglang import launch_sglang, run_requests, wait_ready


def load_prompts(gsm8k_jsonl: Path, limit: int = 32):
    out = []
    for line in gsm8k_jsonl.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        q = r.get("question") or (r["turns"][0] if "turns" in r else r.get("prompt", ""))
        out.append([{"role": "user", "content": f"Solve step by step and put the final numerical answer in \\boxed{{}}.\n\n{q}"}])
        if len(out) >= limit:
            break
    return out


async def run_sweep(args):
    tok = AutoTokenizer.from_pretrained(args.target_path, trust_remote_code=True)
    bs_list = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    prompts = load_prompts(Path(args.prompts_jsonl), limit=args.num_prompts)
    proc, log_f = launch_sglang(
        gpus=args.gpus,
        tp_size=args.tp_size,
        port=args.port,
        target_path=args.target_path,
        draft_path=args.draft_path or None,
        block_size=args.block_size,
        max_running_reqs=max(max(bs_list) * 2, 32),
        context_len=8192,
        no_mamba=args.no_mamba,
        spec_algo=args.spec_algo,
        log_path=Path(args.out_json).with_suffix(".server.log"),
    )
    out = {
        "name": args.name,
        "target": args.target_path,
        "draft": args.draft_path or None,
        "enable_thinking": args.enable_thinking,
        "num_prompts_fixed": len(prompts),
        "tp_size": args.tp_size,
        "bs_results": {},
    }
    try:
        await wait_ready(args.port, proc)
        await run_requests(args.port, tok, prompts[:4], 4, 0.0, 1.0, 256, args.enable_thinking, context_length=8192)
        for bs in bs_list:
            res, wall = await run_requests(
                args.port, tok, prompts, bs, 0.0, 1.0, args.max_new_tokens, args.enable_thinking, context_length=8192
            )
            tot_tok = sum(r["completion_tokens"] for r in res)
            tot_ver = sum(r["spec_verify_ct"] for r in res)
            sys_tps = tot_tok / max(wall, 1e-6)
            tau = (tot_tok / tot_ver) if tot_ver > 0 else 1.0
            out["bs_results"][str(bs)] = {
                "n_reqs": len(res),
                "total_tokens": tot_tok,
                "wall_s": round(wall, 3),
                "system_tps": round(sys_tps, 2),
                "tau": round(tau, 4),
            }
            print(f"[Concurrency {args.name}] BS={bs}: sys_tps={sys_tps:.1f} tau={tau:.3f} wall={wall:.1f}s", flush=True)
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(os.getpgid(proc.pid), sig)
            except Exception:
                pass
            time.sleep(2)
        log_f.close()

    oj = Path(args.out_json)
    oj.parent.mkdir(parents=True, exist_ok=True)
    oj.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[Concurrency] Saved -> {oj}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Multi-concurrency throughput benchmark on fixed prompts.")
    p.add_argument("--name", required=True)
    p.add_argument("--target-path", required=True)
    p.add_argument("--draft-path", default="")
    p.add_argument("--prompts-jsonl", required=True)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--tp-size", type=int, default=2)
    p.add_argument("--port", type=int, default=38300)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--spec-algo", default="AUTO")
    p.add_argument("--batch-sizes", default="1,4,8,16")
    p.add_argument("--num-prompts", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--enable-thinking", type=lambda s: s.lower() == "true", default=False)
    p.add_argument("--no-mamba", action="store_true")
    p.add_argument("--out-json", required=True)
    args = p.parse_args()
    asyncio.run(run_sweep(args))


if __name__ == "__main__":
    main()
