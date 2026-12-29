#!/usr/bin/env python3
"""Build strictly decontaminated calibration (512) and training (12K) prompt JSONLs.

Default prompt mix:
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

GENERIC_FUNCTION_NAMES = {
    "main",
    "test",
    "solve",
    "helper",
    "check",
    "init",
    "solution",
    "parse",
    "func",
}


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).lower()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", norm_text(text))


def ngrams(tokens: list[str], n: int):
    if len(tokens) < n:
        return
    for start in range(len(tokens) - n + 1):
        yield tuple(tokens[start : start + n])


def load_eval_filters(eval_dir: Path | None):
    exact_matches, ngrams_13, code_ngrams_8, code_defs = set(), set(), set(), set()
    if eval_dir is None or not eval_dir.exists():
        return exact_matches, ngrams_13, code_ngrams_8, code_defs

    for benchmark in ("gsm8k", "humaneval", "math500", "mbpp", "mt-bench", "alpaca_eval"):
        benchmark_path = eval_dir / f"{benchmark}.jsonl"
        if not benchmark_path.exists():
            continue
        is_code = benchmark in ("humaneval", "mbpp")
        with benchmark_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                turns = record.get("turns") or [record.get("prompt") or record.get("question") or ""]
                for turn in turns:
                    normalized = norm_text(turn)
                    if not normalized:
                        continue
                    exact_matches.add(normalized)
                    token_words = words(normalized)
                    ngrams_13.update(ngrams(token_words, 13))
                    if is_code:
                        code_ngrams_8.update(ngrams(token_words, 8))
                        for match in re.finditer(r"def\s+([a-z_][a-z0-9_]{3,})\s*\(", normalized):
                            func_name = match.group(1)
                            if func_name not in GENERIC_FUNCTION_NAMES:
                                code_defs.add(f"def {func_name}(")
    return exact_matches, ngrams_13, code_ngrams_8, code_defs


def is_contaminated(prompt: str, filters) -> bool:
    exact_matches, ngrams_13, code_ngrams_8, code_defs = filters
    normalized = norm_text(prompt)
    if len(normalized) < 20 or len(normalized) > 8000 or normalized in exact_matches:
        return True
    if any(signature in normalized for signature in code_defs):
        return True
    token_words = words(normalized)
    if len(token_words) >= 13 and any(gram in ngrams_13 for gram in ngrams(token_words, 13)):
        return True
    if len(token_words) >= 8 and any(kw in normalized for kw in ("def ", "function ", "python", "return", "list")):
        if any(gram in code_ngrams_8 for gram in ngrams(token_words, 8)):
            return True
    return False


def extract_prompt(row: dict, kind: str) -> tuple[str, str]:
    if kind == "opb":
        conversations = row.get("conversations") or row.get("messages") or []
        sub_source = str(row.get("source") or row.get("dataset") or "opb")
        for msg in conversations:
            role = (msg.get("from") or msg.get("role") or "").lower()
            if role in ("human", "user"):
                return str(msg.get("value") or msg.get("content") or "").strip(), f"opb:{sub_source}"
        return "", sub_source
    if kind == "ultrachat":
        messages = row.get("messages") or []
        if messages and isinstance(messages[0], dict):
            return str(messages[0].get("content") or "").strip(), "ultrachat_200k"
        return str(row.get("prompt") or "").strip(), "ultrachat_200k"
    return "", kind


def collect_streaming(
    repo_id: str,
    split: str,
    kind: str,
    target_n: int,
    domain: str,
    seen_global: set,
    filters,
    max_scan: int = 200000,
    step: int = 5,
    skip_sources=(),
):
    rows = []
    dataset = load_dataset(repo_id, split=split, streaming=True)
    for idx, row in enumerate(dataset):
        if idx >= max_scan or len(rows) >= target_n:
            break
        if idx % step != 0:
            continue
        prompt_text, source_name = extract_prompt(row, kind)
        if not prompt_text or any(skip in source_name.lower() for skip in skip_sources):
            continue
        normalized = norm_text(prompt_text)
        if normalized in seen_global or is_contaminated(prompt_text, filters):
            continue
        seen_global.add(normalized)
        rows.append({"prompt": prompt_text, "domain": domain, "source": source_name})
    return rows


def main():
    parser = argparse.ArgumentParser(description="Build decontaminated calibration + training prompts for ShareDraft.")
    parser.add_argument("--out-dir", required=True, help="Output directory for cal_512.jsonl and train_12k.jsonl")
    parser.add_argument("--eval-dir", default="", help="Optional evaluation benchmark JSONL directory for decontamination")
    parser.add_argument("--num-cal", type=int, default=512)
    parser.add_argument("--num-train", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    start_time = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filters = load_eval_filters(Path(args.eval_dir) if args.eval_dir else None)

    per_source_target = (args.num_cal + args.num_train + 1) // 2
    seen_global: set[str] = set()
    open_perfectblend = collect_streaming(
        "mlabonne/open-perfectblend",
        "train",
        "opb",
        per_source_target,
        "mixed",
        seen_global,
        filters,
        skip_sources=("ultrachat",),
    )
    ultrachat = collect_streaming(
        "HuggingFaceH4/ultrachat_200k",
        "train_sft",
        "ultrachat",
        per_source_target,
        "general",
        seen_global,
        filters,
    )

    rng = random.Random(args.seed)
    rng.shuffle(open_perfectblend)
    rng.shuffle(ultrachat)

    merged = []
    for mixed_row, general_row in zip(open_perfectblend, ultrachat):
        merged.append(mixed_row)
        merged.append(general_row)

    cal_rows = merged[: args.num_cal]
    train_rows = merged[args.num_cal : args.num_cal + args.num_train]
    for idx, row in enumerate(cal_rows):
        row["id"] = f"cal_{idx:04d}"
    for idx, row in enumerate(train_rows):
        row["id"] = f"train_{idx:05d}"

    for filename, rows in (("cal_512.jsonl", cal_rows), ("train_12k.jsonl", train_rows)):
        out_path = out_dir / filename
        tmp_path = out_path.with_suffix(".jsonl.tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp_path, out_path)
        domain_counts = dict(Counter(row["domain"] for row in rows))
        print(f"[Saved] {out_path} (n={len(rows)}, domains={domain_counts})", flush=True)

    print(f"[Done] Built disjoint cal + train prompts in {time.time() - start_time:.1f}s", flush=True)


if __name__ == "__main__":
    main()
