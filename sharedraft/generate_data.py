#!/usr/bin/env python3
"""Generate on-policy target model responses via local SGLang server."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer


def wait_port_healthy(port: int, proc: subprocess.Popen, timeout_s: int = 1200):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"SGLang server on port {port} exited early (rc={proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(4)
    raise TimeoutError(f"SGLang server on port {port} timed out after {timeout_s}s")


def main():
    ap = argparse.ArgumentParser(description="Generate on-policy target responses via SGLang.")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--prompts-path", required=True)
    ap.add_argument("--out-path", required=True)
    ap.add_argument("--limit", type=int, default=2048)
    ap.add_argument("--port", type=int, default=32001)
    ap.add_argument("--tp-size", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=3584)
    ap.add_argument("--max-new-tokens-think", type=int, default=3584)
    ap.add_argument("--max-new-tokens-nothink", type=int, default=2048)
    ap.add_argument("--thinking-mode", default="mixed_50_50", choices=["mixed_50_50", "thinking", "non_thinking", "none"])
    ap.add_argument("--mem-fraction-static", type=float, default=0.80)
    ap.add_argument("--quantization", default="")
    ap.add_argument("--context-length", type=int, default=8192)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--no-mamba", action="store_true")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--log-file", default="")
    args = ap.parse_args()

    out_p = Path(args.out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if out_p.exists():
        for line in out_p.open(encoding="utf-8"):
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass

    prompts = [json.loads(line) for line in Path(args.prompts_path).open(encoding="utf-8") if line.strip()][: args.limit]
    todo = [r for r in prompts if r["id"] not in done_ids]
    print(f"[Generate] total={len(prompts)} done={len(done_ids)} todo={len(todo)}", flush=True)
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(args.model_path, use_fast=True, trust_remote_code=args.trust_remote_code)
    log_path = Path(args.log_file) if args.log_file else out_p.with_suffix(".server.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = log_path.open("w", encoding="utf-8")

    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", args.model_path,
        "--dtype", "bfloat16",
        "--attention-backend", "triton",
        "--mem-fraction-static", str(args.mem_fraction_static),
        "--context-length", str(args.context_length),
        "--tp-size", str(args.tp_size),
        "--host", "127.0.0.1",
        "--port", str(args.port),
    ]
    if not args.no_mamba:
        cmd.extend(["--mamba-ssm-dtype", "float32"])
    if args.tp_size > 1:
        cmd.append("--disable-custom-all-reduce")
    if args.quantization:
        cmd.extend(["--quantization", args.quantization])
    if args.trust_remote_code:
        cmd.append("--trust-remote-code")

    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_port_healthy(args.port, proc)

        async def run_all():
            q: asyncio.Queue = asyncio.Queue()
            for i, r in enumerate(todo):
                await q.put((i, r))
            lock = asyncio.Lock()
            t0 = time.time()
            completed = [0]

            async def worker(session: aiohttp.ClientSession):
                while not q.empty():
                    try:
                        ri, r = q.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    msgs = [{"role": "user", "content": r["prompt"]}]
                    if args.thinking_mode == "mixed_50_50":
                        et = (ri // 2) % 2 == 0
                    elif args.thinking_mode == "thinking":
                        et = True
                    elif args.thinking_mode == "non_thinking":
                        et = False
                    else:
                        et = None

                    try:
                        if et is None:
                            prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                        else:
                            prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=et)
                    except TypeError:
                        prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

                    p_ids = tok.encode(prompt_str, add_special_tokens=False)[: max(128, args.context_length - 256)]
                    mnt = args.max_new_tokens_think if et is True else (args.max_new_tokens_nothink if et is False else args.max_new_tokens)
                    max_new = min(mnt, max(16, args.context_length - len(p_ids)))
                    payload = {"input_ids": p_ids, "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new}}

                    o_ids = None
                    for att in range(2):
                        try:
                            async with session.post(f"http://127.0.0.1:{args.port}/generate", json=payload, timeout=aiohttp.ClientTimeout(total=420)) as resp:
                                if resp.status != 200:
                                    raise RuntimeError(f"HTTP {resp.status}")
                                res = await resp.json()
                                cand = res.get("output_ids") or tok.encode(res.get("text", ""), add_special_tokens=False)
                                if cand:
                                    o_ids = cand
                                    break
                        except Exception as e:
                            if att == 1:
                                print(f"[Warn] id={r['id']} failed: {e}", flush=True)
                            else:
                                await asyncio.sleep(2)
                    if not o_ids:
                        continue
                    rec = {
                        "id": r["id"],
                        "domain": r.get("domain", ""),
                        "source": r.get("source", ""),
                        "enable_thinking": et,
                        "prompt": r["prompt"],
                        "prompt_ids": p_ids,
                        "output_ids": o_ids,
                    }
                    async with lock:
                        with out_p.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            f.flush()
                        completed[0] += 1
                        if completed[0] % 256 == 0:
                            print(f"[Generate] +{completed[0]}/{len(todo)} ({time.time() - t0:.1f}s)", flush=True)

            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=args.concurrency + 8)) as sess:
                await asyncio.gather(*(asyncio.create_task(worker(sess)) for _ in range(args.concurrency)))

        asyncio.run(run_all())
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(os.getpgid(proc.pid), sig)
            except Exception:
                pass
            time.sleep(2)
        lf.close()

    print(f"[Generate] DONE -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
