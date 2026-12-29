#!/usr/bin/env python3
"""Closed-form alignment + SpecForge YAML generator for DSpark core reuse (`layers.*`)."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

from sharedraft.utils import (
    collect_layer_hidden_states,
    fit_ridge_doc_cv,
    inspect_model_meta,
    load_embed_and_head,
    load_weights_any,
    resolve_model_dir,
)


def collect_ctx(
    model_path: Path,
    prompts: list[str],
    layer_ids: list[int],
    max_len: int = 512,
    device_map_auto: bool = False,
) -> torch.Tensor:
    return collect_layer_hidden_states(
        model_path=model_path,
        prompts=prompts,
        layer_ids=layer_ids,
        max_len=max_len,
        device_map_auto=device_map_auto,
    )


def main():
    parser = argparse.ArgumentParser(description="Closed-form alignment for DSpark ShareDraft.")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--src-draft", required=True)
    parser.add_argument("--proxy-src-model", required=True)
    parser.add_argument("--src-layers", default="5,19,33,47,61")
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--target-layers", required=True)
    parser.add_argument("--cal-prompts", required=True)
    parser.add_argument("--hidden-states-dir", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--chat-template", default="qwen3.5")
    parser.add_argument("--cal-limit", type=int, default=192)
    parser.add_argument("--block-size", type=int, default=7)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--num-anchors", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--nproc", type=int, default=2)
    parser.add_argument("--micro-bs", type=int, default=2)
    parser.add_argument("--eff-bs", type=int, default=32)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--master-port", type=int, default=29893)
    parser.add_argument("--device-map-auto", action="store_true")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    config_dir = work_dir / "configs"
    init_dir = work_dir / f"init_{args.tag}_cf"
    config_dir.mkdir(parents=True, exist_ok=True)
    init_dir.mkdir(parents=True, exist_ok=True)

    src_draft_dir = resolve_model_dir(args.src_draft)
    proxy_model_dir = resolve_model_dir(args.proxy_src_model)
    target_model_dir = resolve_model_dir(args.target_model)

    src_cfg = json.loads((src_draft_dir / "config.json").read_text(encoding="utf-8"))
    src_state_dict = load_weights_any(src_draft_dir)
    proxy_meta = inspect_model_meta(proxy_model_dir)
    tgt_meta = inspect_model_meta(target_model_dir)

    src_hidden_size = int(src_cfg["hidden_size"])
    tgt_hidden_size = tgt_meta.hidden_size
    src_layers = [int(x) for x in args.src_layers.split(",")]
    tgt_layers = [int(x) for x in args.target_layers.split(",")]
    same_dim = src_hidden_size == tgt_hidden_size

    if same_dim:
        emb_weight = torch.eye(src_hidden_size, dtype=torch.float32)
        out_weight = torch.eye(src_hidden_size, dtype=torch.float32)
        fc_weight = src_state_dict["fc.weight"].float().clone()
    else:
        embed_src, head_src = load_embed_and_head(
            proxy_model_dir,
            torch.arange(proxy_meta.vocab_size, dtype=torch.long),
            proxy_meta.embed_key,
            proxy_meta.lm_head_key,
            proxy_meta.weight_map,
        )
        embed_tgt, head_tgt = load_embed_and_head(
            target_model_dir,
            torch.arange(tgt_meta.vocab_size, dtype=torch.long),
            tgt_meta.embed_key,
            tgt_meta.lm_head_key,
            tgt_meta.weight_map,
        )
        shared_vocab = min(embed_src.shape[0], embed_tgt.shape[0])
        emb_map, _ = fit_ridge_doc_cv(embed_tgt[:shared_vocab], embed_src[:shared_vocab])
        out_map, _ = fit_ridge_doc_cv(head_tgt[:shared_vocab], head_src[:shared_vocab])
        emb_weight = emb_map.T.contiguous()
        out_weight = out_map.contiguous()

        cal_texts = []
        with Path(args.cal_prompts).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                cal_texts.append(record.get("prompt") or record.get("text") or "")
                if len(cal_texts) >= args.cal_limit:
                    break

        ctx_src = collect_ctx(proxy_model_dir, cal_texts, src_layers, device_map_auto=args.device_map_auto)
        ctx_tgt = collect_ctx(target_model_dir, cal_texts, tgt_layers, device_map_auto=args.device_map_auto)
        num_aligned = min(ctx_src.shape[0], ctx_tgt.shape[0])
        fc_src = src_state_dict["fc.weight"].float()
        fc_map, _ = fit_ridge_doc_cv(ctx_tgt[:num_aligned], ctx_src[:num_aligned] @ fc_src.T)
        fc_weight = fc_map.T.contiguous()
        fc_norm = float(fc_weight.norm().item())
        if fc_norm > 1e-8:
            fc_weight = fc_weight * (float(fc_src.norm().item()) / fc_norm)

    io_cfg = copy.deepcopy(src_cfg)
    io_cfg.update({
        "architectures": ["DSparkDraftModel"],
        "block_size": args.block_size,
        "training_block_size": args.block_size,
        "target_hidden_size": tgt_hidden_size,
        "use_io_adapters": True,
        "num_target_layers": tgt_meta.num_layers,
        "target_layer_ids": tgt_layers,
        "vocab_size": tgt_meta.vocab_size,
        "draft_vocab_size": tgt_meta.vocab_size,
        "enable_confidence_head": bool(same_dim),
        "confidence_head_with_markov": bool(same_dim),
        "confidence_head_alpha": 1.0 if same_dim else 0.0,
    })
    for key in ("dflash_config", "dspark_config"):
        sub_cfg = dict(io_cfg.get(key) or {})
        sub_cfg.update({
            "target_layer_ids": tgt_layers,
            "projector_type": "dspark",
            "attention_mode": "gqa",
            "markov_head_type": "vanilla",
            "markov_rank": 256,
            "enable_confidence_head": bool(same_dim),
            "confidence_head_with_markov": bool(same_dim),
            "confidence_head_alpha": 1.0 if same_dim else 0.0,
        })
        io_cfg[key] = sub_cfg
    draft_cfg_path = config_dir / f"dspark_{args.tag}_io.json"
    draft_cfg_path.write_text(json.dumps(io_cfg, indent=2) + "\n", encoding="utf-8")

    init_state_dict = {}
    for key, value in src_state_dict.items():
        if not same_dim and key.startswith("confidence_head."):
            continue
        if key == "fc.weight":
            init_state_dict[key] = fc_weight.to(torch.bfloat16).contiguous()
        else:
            init_state_dict[key] = value.to(torch.bfloat16).contiguous() if value.is_floating_point() else value.contiguous()
    init_state_dict["emb_proj.weight"] = emb_weight.to(torch.bfloat16).contiguous()
    init_state_dict["out_proj.weight"] = out_weight.to(torch.bfloat16).contiguous()
    save_file(init_state_dict, str(init_dir / "model.safetensors"))
    (init_dir / "config.json").write_text(json.dumps(io_cfg, indent=2) + "\n", encoding="utf-8")

    accum_steps = max(1, args.eff_bs // max(1, args.micro_bs * args.nproc))
    run_id = f"{args.tag}_sharedraft"
    train_yaml = {
        "model": {
            "target_model_path": str(target_model_dir),
            "draft_model_config": str(draft_cfg_path),
            "draft_checkpoint_path": str(init_dir),
            "target_backend": "sglang",
            "embedding_key": tgt_meta.embed_key,
            "lm_head_key": tgt_meta.lm_head_key,
            "torch_dtype": "bfloat16",
            "load_target_embedding": True,
        },
        "data": {
            "hidden_states_path": str(args.hidden_states_dir),
            "max_length": args.max_length,
            "chat_template": args.chat_template,
            "cache_dir": str(work_dir / "cache_hf"),
        },
        "training": {
            "strategy": "dspark",
            "num_epochs": 200,
            "max_steps": args.max_steps,
            "batch_size": args.micro_bs,
            "accumulation_steps": accum_steps,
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
        "run_id": run_id,
        "output_dir": str(work_dir / "runs" / run_id),
        "deployment": {
            "mode": "local_colocated",
            "trainer": {"nnodes": 1, "nproc_per_node": args.nproc, "master_port": args.master_port},
        },
    }
    yaml_path = config_dir / f"{run_id}.yaml"
    yaml_path.write_text(yaml.safe_dump(train_yaml, sort_keys=False), encoding="utf-8")
    print(f"[ShareDraft DSpark Align] DONE -> {init_dir} (same_dim={same_dim}, yaml={yaml_path})", flush=True)


if __name__ == "__main__":
    main()
