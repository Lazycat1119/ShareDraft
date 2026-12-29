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
    start_time = time.time()
    while time.time() - start_time < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"SGLang server on port {port} exited early (rc={proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                if response.status == 200:
                    return
        except Exception:
            pass
        time.sleep(4)
    raise TimeoutError(f"SGLang server on port {port} timed out after {timeout_s}s")


def main():
    parser = argparse.ArgumentParser(description="Generate on-policy target responses via SGLang.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompts-path", required=True)
    parser.add_argument("--out-path", required=True)
    parser.add_argument("--limit", type=int, default=2048)
    parser.add_argument("--port", type=int, default=32001)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=3584)
    parser.add_argument("--max-new-tokens-think", type=int, default=3584)
    parser.add_argument("--max-new-tokens-nothink", type=int, default=2048)
    parser.add_argument("--thinking-mode", default="mixed_50_50", choices=["mixed_50_50", "thinking", "non_thinking", "none"])
    parser.add_argument("--mem-fraction-static", type=float, default=0.80)
    parser.add_argument("--quantization", default="")
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--no-mamba", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--log-file", default="")
    args = parser.parse_args()

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    completed_ids = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    try:
                        completed_ids.add(json.loads(line)["id"])
                    except Exception:
                        pass

    with Path(args.prompts_path).open(encoding="utf-8") as handle:
        prompts = [json.loads(line) for line in handle if line.strip()][: args.limit]
    pending = [row for row in prompts if row["id"] not in completed_ids]
    print(f"[Generate] total={len(prompts)} done={len(completed_ids)} todo={len(pending)}", flush=True)
    if not pending:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True, trust_remote_code=args.trust_remote_code)
    log_path = Path(args.log_file) if args.log_file else out_path.with_suffix(".server.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")

    server_cmd = [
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
        server_cmd.extend(["--mamba-ssm-dtype", "float32"])
    if args.tp_size > 1:
        server_cmd.append("--disable-custom-all-reduce")
    if args.quantization:
        server_cmd.extend(["--quantization", args.quantization])
    if args.trust_remote_code:
        server_cmd.append("--trust-remote-code")

    server_proc = subprocess.Popen(server_cmd, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_port_healthy(args.port, server_proc)

        async def run_all():
            queue: asyncio.Queue = asyncio.Queue()
            for req_idx, row in enumerate(pending):
                await queue.put((req_idx, row))
            write_lock = asyncio.Lock()
            start_time = time.time()
            completed = 0

            async def worker(session: aiohttp.ClientSession):
                nonlocal completed
                while not queue.empty():
                    try:
                        req_idx, row = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    messages = [{"role": "user", "content": row["prompt"]}]
                    if args.thinking_mode == "mixed_50_50":
                        enable_thinking = (req_idx // 2) % 2 == 0
                    elif args.thinking_mode == "thinking":
                        enable_thinking = True
                    elif args.thinking_mode == "non_thinking":
                        enable_thinking = False
                    else:
                        enable_thinking = None

                    try:
                        if enable_thinking is None:
                            prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                        else:
                            prompt_str = tokenizer.apply_chat_template(
                                messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
                            )
                    except TypeError:
                        prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

                    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)[: max(128, args.context_length - 256)]
                    max_tokens_budget = (
                        args.max_new_tokens_think
                        if enable_thinking is True
                        else (args.max_new_tokens_nothink if enable_thinking is False else args.max_new_tokens)
                    )
                    max_new_tokens = min(max_tokens_budget, max(16, args.context_length - len(prompt_ids)))
                    payload = {
                        "input_ids": prompt_ids,
                        "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new_tokens},
                    }

                    output_ids = None
                    for attempt in range(2):
                        try:
                            async with session.post(
                                f"http://127.0.0.1:{args.port}/generate",
                                json=payload,
                                timeout=aiohttp.ClientTimeout(total=420),
                            ) as response:
                                if response.status != 200:
                                    raise RuntimeError(f"HTTP {response.status}")
                                body = await response.json()
                                candidate = body.get("output_ids") or tokenizer.encode(body.get("text", ""), add_special_tokens=False)
                                if candidate:
                                    output_ids = candidate
                                    break
                        except Exception as exc:
                            if attempt == 1:
                                print(f"[Warn] id={row['id']} failed: {exc}", flush=True)
                            else:
                                await asyncio.sleep(2)
                    if not output_ids:
                        continue
                    record = {
                        "id": row["id"],
                        "domain": row.get("domain", ""),
                        "source": row.get("source", ""),
                        "enable_thinking": enable_thinking,
                        "prompt": row["prompt"],
                        "prompt_ids": prompt_ids,
                        "output_ids": output_ids,
                    }
                    async with write_lock:
                        with out_path.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                            handle.flush()
                        completed += 1
                        if completed % 256 == 0:
                            print(f"[Generate] +{completed}/{len(pending)} ({time.time() - start_time:.1f}s)", flush=True)

            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=args.concurrency + 8)) as session:
                await asyncio.gather(*(asyncio.create_task(worker(session)) for _ in range(args.concurrency)))

        asyncio.run(run_all())
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(os.getpgid(server_proc.pid), sig)
            except Exception:
                pass
            time.sleep(2)
        log_file.close()

    print(f"[Generate] DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
