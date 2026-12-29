#!/usr/bin/env python3
"""Closed-form alignment + SpecForge YAML generator for EAGLE-3 core reuse (`midlayer.*`)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file
from transformers import AutoTokenizer

from sharedraft.utils import (
    fit_ridge_doc_cv,
    get_backbone,
    inspect_model_meta,
    load_embed_and_head,
    load_hf_model,
    load_weights_any,
)


def collect_eagle3_aux(model_path: Path, prompts: list[str], layer_ids: list[int], max_len: int = 512, device_map_auto: bool = False):
    tok = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    model = load_hf_model(model_path, device_map_auto=device_map_auto)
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
    p = argparse.ArgumentParser(description="Closed-form alignment for EAGLE-3 ShareDraft.")
    p.add_argument("--tag", required=True)
    p.add_argument("--src-model", required=True)
    p.add_argument("--src-draft", required=True)
    p.add_argument("--target-model", required=True)
    p.add_argument("--cal-prompts", required=True)
    p.add_argument("--hidden-states-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--chat-template", required=True)
    p.add_argument("--cal-limit", type=int, default=192)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--nproc", type=int, default=2)
    p.add_argument("--micro-bs", type=int, default=2)
    p.add_argument("--eff-bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--master-port", type=int, default=29892)
    p.add_argument("--device-map-auto", action="store_true")
    args = p.parse_args()

    work = Path(args.work_dir)
    cfg_dir = work / "configs"
    init_cf = work / f"init_{args.tag}_cf"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    init_cf.mkdir(parents=True, exist_ok=True)

    src_base = Path(args.src_model)
    src_e3 = Path(args.src_draft)
    tgt_dir = Path(args.target_model)

    src_h, L_s, src_v, src_ek, src_hk, src_wm = inspect_model_meta(src_base)
    d_t, L_t, tgt_v, tgt_ek, tgt_hk, tgt_wm = inspect_model_meta(tgt_dir)
    src_cfg = json.loads((src_e3 / "config.json").read_text(encoding="utf-8"))
    src_sd = load_weights_any(src_e3)
    d_s = int(src_cfg["hidden_size"])
    src_layers = [1, L_s // 2 - 1, L_s - 4]
    tgt_layers = [1, L_t // 2 - 1, L_t - 4]

    vocab_map_path = cfg_dir / f"vocab_map_{args.tag}.pt"
    has_vocab_map = "d2t" in src_sd and "t2d" in src_sd
    if has_vocab_map:
        torch.save({"d2t": src_sd["d2t"].clone(), "t2d": src_sd["t2d"].clone()}, str(vocab_map_path))

    cal_texts = []
    for line in Path(args.cal_prompts).open(encoding="utf-8"):
        if not line.strip():
            continue
        obj = json.loads(line)
        txt = obj.get("prompt") or obj.get("text") or ""
        if txt:
            cal_texts.append(txt)
        if len(cal_texts) >= args.cal_limit:
            break

    aux_s = collect_eagle3_aux(src_base, cal_texts, src_layers, device_map_auto=False)
    aux_t = collect_eagle3_aux(tgt_dir, cal_texts, tgt_layers, device_map_auto=args.device_map_auto)
    n_min = min(aux_s.shape[0], aux_t.shape[0])
    fc_s = src_sd["fc.weight"].float()
    W_fc_T, fc_m = fit_ridge_doc_cv(aux_t[:n_min], aux_s[:n_min] @ fc_s.T)
    W_fc = W_fc_T.T.contiguous()
    if float(W_fc.norm().item()) > 1e-8:
        W_fc = W_fc * (float(fc_s.norm().item()) / float(W_fc.norm().item()))

    E_proj = None
    if d_t != d_s:
        E_s, _ = load_embed_and_head(src_base, torch.arange(src_v, dtype=torch.long), src_ek, src_hk, src_wm)
        E_t, _ = load_embed_and_head(tgt_dir, torch.arange(tgt_v, dtype=torch.long), tgt_ek, tgt_hk, tgt_wm)
        v_min = min(E_s.shape[0], E_t.shape[0])
        A_emb, _ = fit_ridge_doc_cv(E_t[:v_min], E_s[:v_min])
        E_proj = (E_t @ A_emb).to(torch.bfloat16).contiguous()

    cf_cfg = dict(src_cfg)
    cf_cfg.update({
        "architectures": ["LlamaForCausalLMEagle3"],
        "vocab_size": tgt_v,
        "hidden_size": d_s,
        "max_position_embeddings": max(int(cf_cfg.get("max_position_embeddings", 4096)), 40960),
        "torch_dtype": "bfloat16",
    })
    if d_t != d_s:
        cf_cfg["target_hidden_size"] = d_t
    else:
        cf_cfg.pop("target_hidden_size", None)
    cf_cfg_path = cfg_dir / f"eagle3_{args.tag}_io.json"
    cf_cfg_path.write_text(json.dumps(cf_cfg, indent=2) + "\n", encoding="utf-8")

    cf_sd = {}
    for k, v in src_sd.items():
        if k == "fc.weight":
            cf_sd[k] = W_fc.to(torch.bfloat16).contiguous()
        elif k == "embed_tokens.weight":
            continue
        else:
            cf_sd[k] = v.to(torch.bfloat16).contiguous() if v.is_floating_point() else v.contiguous()
    if E_proj is not None:
        cf_sd["embed_tokens.weight"] = E_proj

    save_file(cf_sd, str(init_cf / "model.safetensors"))
    (init_cf / "config.json").write_text(json.dumps(cf_cfg, indent=2) + "\n", encoding="utf-8")

    accum = max(1, args.eff_bs // max(1, args.micro_bs * args.nproc))
    rid = f"{args.tag}_sharedraft"
    model_cfg = {
        "target_model_path": str(tgt_dir),
        "draft_model_config": str(cf_cfg_path),
        "draft_checkpoint_path": str(init_cf),
        "target_backend": "sglang",
        "embedding_key": tgt_ek,
        "lm_head_key": tgt_hk,
        "torch_dtype": "bfloat16",
        "load_target_embedding": bool(d_t == d_s),
    }
    if has_vocab_map:
        model_cfg["vocab_mapping_path"] = str(vocab_map_path)

    doc = {
        "model": model_cfg,
        "data": {
            "hidden_states_path": str(args.hidden_states_dir),
            "max_length": args.max_length,
            "chat_template": args.chat_template,
            "cache_dir": str(work / "cache_hf"),
        },
        "training": {
            "strategy": "eagle3",
            "num_epochs": 200,
            "max_steps": args.max_steps,
            "batch_size": args.micro_bs,
            "accumulation_steps": accum,
            "learning_rate": args.lr,
            "lr_scheduler": "cosine",
            "warmup_ratio": 0.04,
            "max_grad_norm": 1.0,
            "attention_backend": "sdpa",
            "ttt_length": 7,
            "compact_teacher": True,
            "trim_loss_positions": True,
            "save_interval": max(args.max_steps // 2, 100),
            "max_checkpoints": 2,
            "log_interval": 20,
            "dist_timeout": 30,
            "seed": 42,
        },
        "tracking": {"report_to": "none"},
        "run_id": rid,
        "output_dir": str(work / "runs" / rid),
        "deployment": {
            "mode": "local_colocated",
            "trainer": {"nnodes": 1, "nproc_per_node": args.nproc, "master_port": args.master_port},
        },
    }
    yp = cfg_dir / f"{rid}.yaml"
    yp.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    print(f"[ShareDraft EAGLE-3 Align] DONE -> {init_cf} (fc_r2={fc_m['val_r2_ridge']}, yaml={yp})", flush=True)


if __name__ == "__main__":
    main()
