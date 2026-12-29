#!/usr/bin/env python3
"""Build strictly decontaminated calibration (512) and training (12K) prompt JSONLs.

Default dataset (DS1):
  - mlabonne/open-perfectblend (50%) + HuggingFaceH4/ultrachat_200k (50%), interleaved 1:1
    so any prefix [:2048] is strictly 50/50 balanced.
  - First 512 prompts form the disjoint calibration set; the remaining 12,000 form the training set.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

from datasets import load_dataset


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip()).lower()


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", norm_text(s))


def ngrams(ws: list[str], n: int):
    if len(ws) < n:
        return
    for i in range(len(ws) - n + 1):
        yield tuple(ws[i : i + n])


def load_eval_filters(eval_dir: Path | None):
    exact, ng13, ng8_code, code_defs = set(), set(), set(), set()
    if eval_dir is None or not eval_dir.exists():
        return exact, ng13, ng8_code, code_defs
    for bm in ("gsm8k", "humaneval", "math500", "mbpp", "mt-bench", "alpaca_eval"):
        p = eval_dir / f"{bm}.jsonl"
        if not p.exists():
            continue
        is_code = bm in ("humaneval", "mbpp")
        for line in p.open(encoding="utf-8"):
            if not line.strip():
                continue
            obj = json.loads(line)
            for t in obj.get("turns") or [obj.get("prompt") or obj.get("question") or ""]:
                nt = norm_text(t)
                if not nt:
                    continue
                exact.add(nt)
                ws = words(nt)
                ng13.update(ngrams(ws, 13))
                if is_code:
                    ng8_code.update(ngrams(ws, 8))
                    for m in re.finditer(r"def\s+([a-z_][a-z0-9_]{3,})\s*\(", nt):
                        fn = m.group(1)
                        if fn not in {"main", "test", "solve", "helper", "check", "init", "solution", "parse", "func"}:
                            code_defs.add(f"def {fn}(")
    return exact, ng13, ng8_code, code_defs


def is_contaminated(prompt: str, filters) -> bool:
    exact, ng13, ng8_code, code_defs = filters
    nt = norm_text(prompt)
    if len(nt) < 20 or len(nt) > 8000 or nt in exact:
        return True
    if any(cd in nt for cd in code_defs):
        return True
    ws = words(nt)
    if len(ws) >= 13 and any(g in ng13 for g in ngrams(ws, 13)):
        return True
    if len(ws) >= 8 and any(k in nt for k in ("def ", "function ", "python", "return", "list")):
        if any(g in ng8_code for g in ngrams(ws, 8)):
            return True
    return False


def extract_prompt(row: dict, kind: str) -> tuple[str, str]:
    if kind == "opb":
        convs = row.get("conversations") or row.get("messages") or []
        sub = str(row.get("source") or row.get("dataset") or "opb")
        for m in convs:
            role = (m.get("from") or m.get("role") or "").lower()
            if role in ("human", "user"):
                return str(m.get("value") or m.get("content") or "").strip(), f"opb:{sub}"
        return "", sub
    if kind == "ultrachat":
        msgs = row.get("messages") or []
        if msgs and isinstance(msgs[0], dict):
            return str(msgs[0].get("content") or "").strip(), "ultrachat_200k"
        return str(row.get("prompt") or "").strip(), "ultrachat_200k"
    return "", kind


def collect_streaming(repo_id: str, split: str, kind: str, target_n: int, domain: str, seen_global: set, filters, max_scan: int = 200000, step: int = 5, skip_sources=()):
    rows = []
    ds = load_dataset(repo_id, split=split, streaming=True)
    for idx, row in enumerate(ds):
        if idx >= max_scan or len(rows) >= target_n:
            break
        if idx % step != 0:
            continue
        txt, src = extract_prompt(row, kind)
        if not txt or any(ss in src.lower() for ss in skip_sources):
            continue
        nt = norm_text(txt)
        if nt in seen_global or is_contaminated(txt, filters):
            continue
        seen_global.add(nt)
        rows.append({"prompt": txt, "domain": domain, "source": src})
    return rows


def main():
    ap = argparse.ArgumentParser(description="Build decontaminated calibration + training prompts for ShareDraft.")
    ap.add_argument("--out-dir", required=True, help="Output directory for cal_512.jsonl and train_12k.jsonl")
    ap.add_argument("--eval-dir", default="", help="Optional evaluation benchmark JSONL directory for decontamination")
    ap.add_argument("--num-cal", type=int, default=512)
    ap.add_argument("--num-train", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filters = load_eval_filters(Path(args.eval_dir) if args.eval_dir else None)

    half = (args.num_cal + args.num_train + 1) // 2
    seen_global = set()
    opb = collect_streaming("mlabonne/open-perfectblend", "train", "opb", half, "mixed", seen_global, filters, skip_sources=("ultrachat",))
    uc = collect_streaming("HuggingFaceH4/ultrachat_200k", "train_sft", "ultrachat", half, "general", seen_global, filters)

    rng = random.Random(args.seed)
    rng.shuffle(opb)
    rng.shuffle(uc)

    merged = []
    for a, b in zip(opb, uc):
        merged.append(a)
        merged.append(b)

    cal_rows = merged[: args.num_cal]
    train_rows = merged[args.num_cal : args.num_cal + args.num_train]
    for i, r in enumerate(cal_rows):
        r["id"] = f"cal_{i:04d}"
    for i, r in enumerate(train_rows):
        r["id"] = f"train_{i:05d}"

    for fname, rows in (("cal_512.jsonl", cal_rows), ("train_12k.jsonl", train_rows)):
        p = out_dir / fname
        tmp = p.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, p)
        print(f"[Saved] {p} (n={len(rows)}, domains={dict(Counter(r['domain'] for r in rows))})", flush=True)

    print(f"[Done] Built disjoint cal + train prompts in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
