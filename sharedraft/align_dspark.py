#!/usr/bin/env python3
"""Closed-form alignment + SpecForge YAML generator for DSpark core reuse (`layers.*`)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from sharedraft.utils import (
    fit_ridge_doc_cv,
    get_backbone,
    inspect_model_meta,
    load_embed_and_head,
)


def collect_ctx(model_path: Path, prompts: list[str], layer_ids: list[int], max_len: int = 512, device_map_auto: bool = False):
    tok = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    load_kw = dict(torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="auto" if device_map_auto else {"": "cuda:0"})
    model = AutoModelForCausalLM.from_pretrained(str(model_path), **load_kw).eval()
    lm = get_backbone(model)
    in_dev = next(lm.parameters()).device

    captured, hooks = {}, []
    for lid in layer_ids:
        def _mk(k):
            return lambda _m, _i, o: captured.__setitem__(k, (o[0] if isinstance(o, tuple) else o).detach().cpu())
        hooks.append(lm.layers[lid].register_forward_hook(_mk(lid)))

    feats = []
    try:
        with torch.no_grad():
            for text in prompts:
                ids = tok.encode(text, add_special_tokens=True)[:max_len]
                if len(ids) < 8:
                    continue
                captured.clear()
                _ = lm(input_ids=torch.tensor([ids], dtype=torch.long, device=in_dev), output_hidden_states=False, use_cache=False)
                h = torch.cat([captured[lid][0] for lid in layer_ids], dim=-1).float()
                step = max(1, h.shape[0] // 64)
                feats.append(h[::step])
    finally:
        for hk in hooks:
            hk.remove()
    del model, lm
    gc.collect()
    torch.cuda.empty_cache()
    return torch.cat(feats, dim=0)


def main():
    p = argparse.ArgumentParser(description="Closed-form alignment for DSpark ShareDraft.")
    p.add_argument("--tag", required=True)
    p.add_argument("--src-draft", required=True)
    p.add_argument("--proxy-src-model", required=True)
    p.add_argument("--src-layers", default="5,19,33,47,61")
    p.add_argument("--target-model", required=True)
    p.add_argument("--target-layers", required=True)
    p.add_argument("--cal-prompts", required=True)
    p.add_argument("--hidden-states-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--chat-template", default="qwen3.5")
    p.add_argument("--cal-limit", type=int, default=192)
    p.add_argument("--block-size", type=int, default=7)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--num-anchors", type=int, default=512)
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--nproc", type=int, default=2)
    p.add_argument("--micro-bs", type=int, default=2)
    p.add_argument("--eff-bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--device-map-auto", action="store_true")
    args = p.parse_args()

    work = Path(args.work_dir)
    cfg_dir = work / "configs"
    init_cf = work / f"init_{args.tag}_cf"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    init_cf.mkdir(parents=True, exist_ok=True)

    src_ds = Path(args.src_draft)
    proxy_dir = Path(args.proxy_src_model)
    tgt_dir = Path(args.target_model)

    src_cfg = json.loads((src_ds / "config.json").read_text(encoding="utf-8"))
    src_sd = load_file(str(src_ds / "model.safetensors"))
    _, _, proxy_v, proxy_ek, proxy_hk, proxy_wm = inspect_model_meta(proxy_dir)
    d_t, tgt_nl, tgt_v, tgt_ek, tgt_hk, tgt_wm = inspect_model_meta(tgt_dir)

    d_s = int(src_cfg["hidden_size"])
    src_layers = [int(x) for x in args.src_layers.split(",")]
    tgt_layers = [int(x) for x in args.target_layers.split(",")]
    same_dim = d_s == d_t

    if same_dim:
        emb_w = torch.eye(d_s, dtype=torch.float32)
        out_w = torch.eye(d_s, dtype=torch.float32)
        fc_w = src_sd["fc.weight"].float().clone()
    else:
        E_s, H_s = load_embed_and_head(proxy_dir, torch.arange(proxy_v, dtype=torch.long), proxy_ek, proxy_hk, proxy_wm)
        E_t, H_t = load_embed_and_head(tgt_dir, torch.arange(tgt_v, dtype=torch.long), tgt_ek, tgt_hk, tgt_wm)
        v_min = min(E_s.shape[0], E_t.shape[0])
        A_emb, _ = fit_ridge_doc_cv(E_t[:v_min], E_s[:v_min])
        W_out, _ = fit_ridge_doc_cv(H_t[:v_min], H_s[:v_min])  # Adjoint direction H_T @ A_out ≈ H_S
        emb_w = A_emb.T.contiguous()
        out_w = W_out.contiguous()

        cal_texts = [
            (json.loads(line).get("prompt") or json.loads(line).get("text") or "")
            for line in Path(args.cal_prompts).open(encoding="utf-8")
            if line.strip()
        ][: args.cal_limit]
        ctx_s = collect_ctx(proxy_dir, cal_texts, src_layers, device_map_auto=True)
        ctx_t = collect_ctx(tgt_dir, cal_texts, tgt_layers, device_map_auto=args.device_map_auto)
        n_min = min(ctx_s.shape[0], ctx_t.shape[0])
        fc_s = src_sd["fc.weight"].float()
        W_fc_T, _ = fit_ridge_doc_cv(ctx_t[:n_min], ctx_s[:n_min] @ fc_s.T)
        fc_w = W_fc_T.T.contiguous()
        if float(fc_w.norm().item()) > 1e-8:
            fc_w = fc_w * (float(fc_s.norm().item()) / float(fc_w.norm().item()))

    io_cfg = json.loads(json.dumps(src_cfg))
    io_cfg.update({
        "architectures": ["DSparkDraftModel"],
        "block_size": args.block_size,
        "training_block_size": args.block_size,
        "target_hidden_size": d_t,
        "use_io_adapters": True,
        "num_target_layers": tgt_nl,
        "target_layer_ids": tgt_layers,
        "vocab_size": tgt_v,
        "draft_vocab_size": tgt_v,
        "enable_confidence_head": bool(same_dim),
        "confidence_head_with_markov": bool(same_dim),
        "confidence_head_alpha": 1.0 if same_dim else 0.0,
    })
    for key in ("dflash_config", "dspark_config"):
        sub = dict(io_cfg.get(key) or {})
        sub.update({
            "target_layer_ids": tgt_layers,
            "projector_type": "dspark",
            "attention_mode": "gqa",
            "markov_head_type": "vanilla",
            "markov_rank": 256,
            "enable_confidence_head": bool(same_dim),
            "confidence_head_with_markov": bool(same_dim),
            "confidence_head_alpha": 1.0 if same_dim else 0.0,
        })
        io_cfg[key] = sub
    io_cfg_path = cfg_dir / f"dspark_{args.tag}_io.json"
    io_cfg_path.write_text(json.dumps(io_cfg, indent=2) + "\n", encoding="utf-8")

    cf_sd = {}
    for k, v in src_sd.items():
        if not same_dim and k.startswith("confidence_head."):
            continue
        if k == "fc.weight":
            cf_sd[k] = fc_w.to(torch.bfloat16).contiguous()
        else:
            cf_sd[k] = v.to(torch.bfloat16).contiguous() if v.is_floating_point() else v.contiguous()
    cf_sd["emb_proj.weight"] = emb_w.to(torch.bfloat16).contiguous()
    cf_sd["out_proj.weight"] = out_w.to(torch.bfloat16).contiguous()
    save_file(cf_sd, str(init_cf / "model.safetensors"))
    (init_cf / "config.json").write_text(json.dumps(io_cfg, indent=2) + "\n", encoding="utf-8")

    accum = max(1, args.eff_bs // max(1, args.micro_bs * args.nproc))
    rid = f"{args.tag}_sharedraft"
    doc = {
        "model": {
            "target_model_path": str(tgt_dir),
            "draft_model_config": str(io_cfg_path),
            "draft_checkpoint_path": str(init_cf),
            "target_backend": "sglang",
            "embedding_key": tgt_ek,
            "lm_head_key": tgt_hk,
            "torch_dtype": "bfloat16",
            "load_target_embedding": True,
        },
        "data": {
            "hidden_states_path": str(args.hidden_states_dir),
            "max_length": args.max_length,
            "chat_template": args.chat_template,
            "cache_dir": str(work / "cache_hf"),
        },
        "training": {
            "strategy": "dspark",
            "num_epochs": 200,
            "max_steps": args.max_steps,
            "batch_size": args.micro_bs,
            "accumulation_steps": accum,
            "learning_rate": args.lr,
            "lr_scheduler": "cosine",
            "warmup_ratio": 0.04,
            "max_grad_norm": 1.0,
            "attention_backend": "flex_attention",
            "num_anchors": args.num_anchors,
            "loss_decay_gamma": 7.0,
            "dspark_ce_loss_alpha": 0.1,
            "dspark_l1_loss_alpha": 0.9,
            "dspark_confidence_head_alpha": 1.0 if same_dim else 0.0,
            "save_interval": max(args.max_steps // 2, 100),
            "max_checkpoints": 2,
            "log_interval": 20,
            "dist_timeout": 30,
            "seed": 42,
        },
        "tracking": {"report_to": "none"},
        "run_id": rid,
        "output_dir": str(work / "runs" / rid),
        "deployment": {"mode": "local_colocated", "trainer": {"nnodes": 1, "nproc_per_node": args.nproc}},
    }
    yp = cfg_dir / f"{rid}.yaml"
    yp.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    print(f"[ShareDraft DSpark Align] DONE -> {init_cf} (same_dim={same_dim}, yaml={yp})", flush=True)


if __name__ == "__main__":
    main()
