#!/usr/bin/env python3
"""Benchmark single shared core + K linear interface adapters: GPU VRAM and hot-swap latency."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file


def split_state_dict(sd: dict):
    core, iface = {}, {}
    for k, v in sd.items():
        if k.startswith(("fc.", "hidden_norm.", "emb_proj.", "out_proj.")):
            iface[k] = v
        else:
            core[k] = v
    return core, iface


def tensor_bytes(d: dict) -> int:
    return sum(v.numel() * v.element_size() for v in d.values())


def main():
    p = argparse.ArgumentParser(description="Measure shared-core multi-target VRAM savings and swap latency.")
    p.add_argument("--src-draft", required=True, help="Shared base drafter directory")
    p.add_argument("--adapter-dirs", required=True, help="Comma-separated exported ShareDraft checkpoint directories")
    p.add_argument("--num-zero-step-targets", type=int, default=3, help="Number of 0-step quantized targets sharing the core")
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    src_sd = load_file(str(Path(args.src_draft) / "model.safetensors"))
    src_core, src_iface = split_state_dict(src_sd)
    core_mb = tensor_bytes(src_core) / (1024**2)

    targets = [
        {"name": f"quant_zero_step_{i+1}", "iface_mb": 0.0, "max_core_diff": 0.0, "sd": src_iface}
        for i in range(args.num_zero_step_targets)
    ]
    for raw_p in [x.strip() for x in args.adapter_dirs.split(",") if x.strip()]:
        ep = Path(raw_p) / "model.safetensors"
        if not ep.exists():
            continue
        sd = load_file(str(ep))
        core, iface = split_state_dict(sd)
        max_diff = max(float((core[k].float() - src_core[k].float()).abs().max().item()) for k in src_core if k in core)
        targets.append({
            "name": Path(raw_p).name,
            "iface_mb": round(tensor_bytes(iface) / (1024**2), 2),
            "max_core_diff": max_diff,
            "sd": iface,
        })

    _gpu_core = {k: v.to(dev) for k, v in src_core.items()}
    gpu_ifaces = [{k: v.to(dev) for k, v in item["sd"].items()} for item in targets]

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for i in range(50):
        _ = gpu_ifaces[i % len(gpu_ifaces)]
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    gpu_swap_us = (time.perf_counter() - t0) / 50 * 1e6

    h2d_ms = 0.0
    if dev.type == "cuda":
        cpu_pinned = [{k: v.pin_memory() for k, v in item["sd"].items()} for item in targets]
        sample = cpu_pinned[-1]
        dst_buf = {k: torch.empty_like(v, device=dev) for k, v in sample.items()}
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(20):
            for k, v in sample.items():
                dst_buf[k].copy_(v, non_blocking=True)
        torch.cuda.synchronize(dev)
        h2d_ms = (time.perf_counter() - t0) / 20 * 1e3

    standalone_mb = round(sum(core_mb + item["iface_mb"] for item in targets), 2)
    shared_mb = round(core_mb + sum(item["iface_mb"] for item in targets), 2)
    savings_pct = round(100.0 * (1.0 - shared_mb / max(standalone_mb, 1e-6)), 2)

    res = {
        "num_targets": len(targets),
        "shared_core_mb": round(core_mb, 2),
        "standalone_total_mb": standalone_mb,
        "shared_total_mb": shared_mb,
        "memory_savings_pct": savings_pct,
        "gpu_resident_swap_us": round(gpu_swap_us, 3),
        "cpu_pinned_h2d_swap_ms": round(h2d_ms, 3),
        "targets": [{"name": x["name"], "adapter_mb": x["iface_mb"], "core_max_diff": x["max_core_diff"]} for x in targets],
    }
    oj = Path(args.out_json)
    oj.parent.mkdir(parents=True, exist_ok=True)
    oj.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
