#!/usr/bin/env python3
"""Standardized SGLang serving evaluator for ShareDraft (DFlash, EAGLE-3, DSpark, bare target)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer


def _extract_last_boxed(text: str):
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i, depth, out = idx + len("\\boxed{"), 1, []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out) if depth == 0 else None


def parse_boxed_or_last_num(text: str, enable_thinking: bool = False, truncated: bool = False):
    if "</think>" in text:
        text = text.split("</think>")[-1]
    elif truncated and (enable_thinking or "<think>" in text):
        return None
    bx = _extract_last_boxed(text)
    if bx is not None:
        s = bx.strip().replace(",", "").replace("$", "")
        nums = re.findall(r"-?\d+(?:\.\d+)?", s)
        return nums[-1] if nums else s
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None


def extract_python_code(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    return blocks[-1] if blocks else text


def eval_humaneval_pass1(outputs: list[str], he_tests: list[dict]):
    if not he_tests:
        return None
    passed = 0
    total = min(len(outputs), len(he_tests))
    with tempfile.TemporaryDirectory() as tmpd:
        for out_text, meta in zip(outputs[:total], he_tests[:total]):
            code = extract_python_code(out_text)
            prog = f"{meta['prompt']}\n{code}\n\n{meta['test']}\ncheck({meta['entry_point']})\n"
            prog_alt = (
                f"{code}\n\n{meta['test']}\ncheck({meta['entry_point']})\n"
                if f"def {meta['entry_point']}" in code
                else prog
            )
            for candidate in (prog_alt, prog):
                try:
                    res = subprocess.run([sys.executable, "-c", candidate], capture_output=True, timeout=5, cwd=tmpd)
                    if res.returncode == 0:
                        passed += 1
                        break
                except Exception:
                    pass
    return round(passed / max(total, 1), 4)


def apply_tpl(tokenizer, msgs, enable_thinking: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def launch_sglang(
    *,
    gpus: str,
    tp_size: int,
    port: int,
    target_path: str,
    draft_path: str | None,
    block_size: int,
    max_running_reqs: int,
    context_len: int,
    no_mamba: bool = False,
    mem_fraction_static: float = 0.78,
    spec_algo: str = "AUTO",
    spec_num_steps: int = 3,
    spec_topk: int = 1,
    spec_num_draft_tokens: int = 4,
    log_path: Path | None = None,
):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpus)
    env["PYTHONUNBUFFERED"] = "1"
    env["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] = "1"

    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", str(target_path),
        "--dtype", "bfloat16",
        "--attention-backend", "triton",
        "--disable-radix-cache",
        "--disable-overlap-schedule",
        "--disable-prefill-cuda-graph",
        "--max-running-requests", str(max_running_reqs),
        "--mem-fraction-static", str(mem_fraction_static),
        "--context-length", str(context_len),
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    if not no_mamba:
        cmd.extend(["--mamba-ssm-dtype", "float32"])
    if tp_size > 1:
        cmd.extend(["--tp-size", str(tp_size), "--disable-custom-all-reduce"])

    algo = (spec_algo or "AUTO").upper()
    if algo == "AUTO":
        algo = "DFLASH" if draft_path else "NONE"
    if algo == "DFLASH" and draft_path:
        cmd.extend([
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", str(draft_path),
            "--speculative-dflash-block-size", str(block_size),
        ])
    elif algo == "DSPARK" and draft_path:
        cmd.extend([
            "--speculative-algorithm", "DSPARK",
            "--speculative-draft-model-path", str(draft_path),
            "--speculative-dspark-block-size", str(block_size),
        ])
    elif algo == "EAGLE3" and draft_path:
        cmd.extend([
            "--speculative-algorithm", "EAGLE3",
            "--speculative-draft-model-path", str(draft_path),
            "--speculative-num-steps", str(spec_num_steps),
            "--speculative-eagle-topk", str(spec_topk),
            "--speculative-num-draft-tokens", str(spec_num_draft_tokens),
        ])
    elif algo == "NEXTN":
        cmd.extend([
            "--speculative-algorithm", "NEXTN",
            "--speculative-num-steps", str(spec_num_steps),
            "--speculative-eagle-topk", str(spec_topk),
            "--speculative-num-draft-tokens", str(spec_num_draft_tokens),
        ])

    if log_path is None:
        log_path = Path(tempfile.gettempdir()) / f"sglang_eval_{port}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    return proc, log_f


async def wait_ready(port: int, proc: subprocess.Popen, timeout_s: int = 1500) -> float:
    t0 = time.time()
    async with aiohttp.ClientSession() as sess:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"SGLang server on port {port} exited early (rc={proc.returncode})")
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"SGLang server on port {port} timed out after {timeout_s}s")
            try:
                async with sess.get(f"http://127.0.0.1:{port}/health", timeout=aiohttp.ClientTimeout(total=3)) as r:
                    if r.status == 200:
                        return time.time() - t0
            except Exception:
                pass
            await asyncio.sleep(2)


async def run_requests(
    port: int,
    tokenizer,
    requests_payload: list,
    concurrency: int,
    temp: float,
    top_p: float,
    max_new_tokens: int,
    enable_thinking: bool,
    seed: int = 42,
    context_length: int = 8192,
):
    url = f"http://127.0.0.1:{port}/generate"
    sem = asyncio.Semaphore(concurrency)
    results = [None] * len(requests_payload)
    t_wall0 = time.time()

    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=concurrency + 8)) as sess:
        async def one(idx, msgs):
            async with sem:
                text_in = apply_tpl(tokenizer, msgs, enable_thinking)
                prompt_ids = tokenizer.encode(text_in, add_special_tokens=False)
                if len(prompt_ids) > context_length - 64:
                    prompt_ids = prompt_ids[-(context_length - 64) :]
                eff_max_new = max(16, min(max_new_tokens, context_length - len(prompt_ids) - 32))
                sp = {"temperature": temp, "top_p": top_p, "max_new_tokens": eff_max_new}
                if temp > 0:
                    sp["sampling_seed"] = seed + idx

                t0 = time.time()
                res = None
                for att in range(3):
                    async with sess.post(
                        url,
                        json={"input_ids": prompt_ids, "sampling_params": sp},
                        timeout=aiohttp.ClientTimeout(total=900),
                    ) as resp:
                        if resp.status == 200:
                            res = await resp.json()
                            if "error" not in res:
                                break
                        if att == 2:
                            raise RuntimeError(f"/generate failed (HTTP {resp.status})")
                        await asyncio.sleep(3)
                meta = res.get("meta_info", {})
                results[idx] = {
                    "text": res.get("text", ""),
                    "completion_tokens": meta.get("completion_tokens", 0),
                    "spec_verify_ct": meta.get("spec_verify_ct", 0),
                    "finish_reason": meta.get("finish_reason"),
                    "latency_s": time.time() - t0,
                }

        await asyncio.gather(*(one(i, m) for i, m in enumerate(requests_payload)))
    return results, time.time() - t_wall0


async def eval_mt_bench(port: int, tokenizer, rows: list, temp: float, top_p: float, max_new_tokens: int, enable_thinking: bool, seed: int = 42, context_length: int = 8192):
    url = f"http://127.0.0.1:{port}/generate"
    t_wall0 = time.time()
    all_res = []
    async with aiohttp.ClientSession() as sess:
        for idx, row in enumerate(rows):
            msgs = []
            for t_idx, turn_text in enumerate(row["turns"]):
                msgs.append({"role": "user", "content": turn_text})
                text_in = apply_tpl(tokenizer, msgs, enable_thinking)
                prompt_ids = tokenizer.encode(text_in, add_special_tokens=False)
                if len(prompt_ids) > context_length - 64:
                    prompt_ids = prompt_ids[-(context_length - 64) :]
                eff_max_new = max(16, min(max_new_tokens, context_length - len(prompt_ids) - 32))
                sp = {"temperature": temp, "top_p": top_p, "max_new_tokens": eff_max_new}
                if temp > 0:
                    sp["sampling_seed"] = seed + idx * 10 + t_idx
                async with sess.post(
                    url,
                    json={"input_ids": prompt_ids, "sampling_params": sp},
                    timeout=aiohttp.ClientTimeout(total=900),
                ) as resp:
                    res = await resp.json()
                meta = res.get("meta_info", {})
                txt = res.get("text", "")
                is_trunc = (meta.get("finish_reason") or {}).get("type") == "length"
                clean_reply = txt.split("</think>")[-1].strip() if "</think>" in txt else ("" if ("<think>" in txt or (enable_thinking and is_trunc)) else txt.strip())
                msgs.append({"role": "assistant", "content": clean_reply})
                all_res.append({
                    "text": txt,
                    "completion_tokens": meta.get("completion_tokens", 0),
                    "spec_verify_ct": meta.get("spec_verify_ct", 0),
                    "finish_reason": meta.get("finish_reason"),
                })
    return all_res, time.time() - t_wall0


def summarize(items: list[dict], wall_s: float) -> dict:
    comp = sum(x["completion_tokens"] for x in items)
    ver = sum(x.get("spec_verify_ct") or 0 for x in items)
    return {
        "n_requests": len(items),
        "completion_tokens": comp,
        "spec_verify_ct": ver,
        "tau": round(comp / ver, 4) if ver > 0 else 1.0,
        "tps": round(comp / max(wall_s, 1e-6), 2),
        "wall_s": round(wall_s, 2),
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate ShareDraft acceptance length and TPS on SGLang.")
    ap.add_argument("--name", required=True)
    ap.add_argument("--target-path", required=True)
    ap.add_argument("--draft-path", default="")
    ap.add_argument("--eval-dir", required=True, help="Directory containing <benchmark>.jsonl files")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--tp-size", type=int, default=1)
    ap.add_argument("--port", type=int, default=32010)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--context-length", type=int, default=8192)
    ap.add_argument("--mem-fraction-static", type=float, default=0.78)
    ap.add_argument("--benchmarks", default="gsm8k,humaneval,mt-bench")
    ap.add_argument("--gsm8k-limit", type=int, default=80)
    ap.add_argument("--humaneval-limit", type=int, default=64)
    ap.add_argument("--mtbench-limit", type=int, default=40)
    ap.add_argument("--math500-limit", type=int, default=100)
    ap.add_argument("--mbpp-limit", type=int, default=100)
    ap.add_argument("--alpaca-limit", type=int, default=100)
    ap.add_argument("--no-mamba", action="store_true")
    ap.add_argument("--enable-thinking", default="false")
    ap.add_argument("--spec-algo", default="AUTO")
    ap.add_argument("--spec-num-steps", type=int, default=3)
    ap.add_argument("--spec-topk", type=int, default=1)
    ap.add_argument("--spec-num-draft-tokens", type=int, default=4)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    en_think = args.enable_thinking.lower() in {"1", "true", "yes"}
    eval_dir = Path(args.eval_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.target_path, trust_remote_code=True)
    proc, log_f = launch_sglang(
        gpus=args.gpus,
        tp_size=args.tp_size,
        port=args.port,
        target_path=args.target_path,
        draft_path=args.draft_path or None,
        block_size=args.block_size,
        max_running_reqs=max(4, args.concurrency),
        context_len=args.context_length,
        no_mamba=args.no_mamba,
        mem_fraction_static=args.mem_fraction_static,
        spec_algo=args.spec_algo,
        spec_num_steps=args.spec_num_steps,
        spec_topk=args.spec_topk,
        spec_num_draft_tokens=args.spec_num_draft_tokens,
        log_path=Path(args.out_json).with_suffix(".server.log"),
    )

    out = {
        "name": args.name,
        "target_path": args.target_path,
        "draft_path": args.draft_path or None,
        "spec_algo": args.spec_algo,
        "temp": args.temp,
        "enable_thinking": en_think,
        "tp_size": args.tp_size,
        "benchmarks": {},
    }
    limits = {
        "gsm8k": args.gsm8k_limit,
        "humaneval": args.humaneval_limit,
        "mt-bench": args.mtbench_limit,
        "math500": args.math500_limit,
        "mbpp": args.mbpp_limit,
        "alpaca_eval": args.alpaca_limit,
    }
    try:
        out["boot_s"] = round(asyncio.run(wait_ready(args.port, proc)), 1)
        asyncio.run(run_requests(args.port, tokenizer, [[{"role": "user", "content": "Say OK."}]], 1, 0.0, 1.0, 8, False))

        bms = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
        gsm_golds = json.loads((eval_dir / "gsm8k_golds.json").read_text()) if ("gsm8k" in bms and (eval_dir / "gsm8k_golds.json").exists()) else None
        he_tests = json.loads((eval_dir / "humaneval_tests.json").read_text()) if ("humaneval" in bms and (eval_dir / "humaneval_tests.json").exists()) else None

        for bm in bms:
            rows = [json.loads(line) for line in (eval_dir / f"{bm}.jsonl").open(encoding="utf-8") if line.strip()]
            lim = limits.get(bm, 0)
            if lim > 0:
                rows = rows[:lim]
            if bm == "mt-bench":
                items, wall_s = asyncio.run(eval_mt_bench(args.port, tokenizer, rows, args.temp, args.top_p, args.max_new_tokens, en_think))
            else:
                reqs = [[{"role": "user", "content": r["turns"][0] if "turns" in r else (r.get("question") or r.get("prompt"))}] for r in rows]
                items, wall_s = asyncio.run(run_requests(args.port, tokenizer, reqs, args.concurrency, args.temp, args.top_p, args.max_new_tokens, en_think))
            stat = summarize(items, wall_s)
            if bm == "gsm8k" and gsm_golds:
                correct = 0
                for idx, (r, it) in enumerate(zip(rows, items)):
                    gi = r.get("source_row_index", idx)
                    pred = parse_boxed_or_last_num(it["text"], en_think, (it.get("finish_reason") or {}).get("type") == "length")
                    gold = gsm_golds[gi] if gi < len(gsm_golds) else None
                    if pred is not None and gold is not None:
                        try:
                            if float(pred) == float(gold):
                                correct += 1
                        except ValueError:
                            if str(pred).strip() == str(gold).strip():
                                correct += 1
                stat["accuracy"] = round(correct / max(len(rows), 1), 4)
            elif bm == "humaneval" and he_tests:
                stat["pass_at_1"] = eval_humaneval_pass1([x["text"] for x in items], he_tests[: len(rows)])
            out["benchmarks"][bm] = stat
            print(f"[Eval {args.name}] {bm}: {stat}", flush=True)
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
    print(f"[Eval] Saved -> {oj}", flush=True)


if __name__ == "__main__":
    main()
