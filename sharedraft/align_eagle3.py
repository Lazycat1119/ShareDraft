#!/usr/bin/env python3
"""Closed-form alignment + SpecForge YAML generator for EAGLE-3 core reuse (`midlayer.*`)."""

from __future__ import annotations

import argparse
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


def collect_eagle3_aux(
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
    parser = argparse.ArgumentParser(description="Closed-form alignment for EAGLE-3 ShareDraft.")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--src-model", required=True)
    parser.add_argument("--src-draft", required=True)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--cal-prompts", required=True)
    parser.add_argument("--hidden-states-dir", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--chat-template", required=True)
    parser.add_argument("--cal-limit", type=int, default=192)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--nproc", type=int, default=2)
    parser.add_argument("--micro-bs", type=int, default=2)
    parser.add_argument("--eff-bs", type=int, default=32)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--master-port", type=int, default=29892)
    parser.add_argument("--device-map-auto", action="store_true")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    config_dir = work_dir / "configs"
    init_dir = work_dir / f"init_{args.tag}_cf"
    config_dir.mkdir(parents=True, exist_ok=True)
    init_dir.mkdir(parents=True, exist_ok=True)

    src_model_dir = resolve_model_dir(args.src_model)
    src_draft_dir = resolve_model_dir(args.src_draft)
    target_model_dir = resolve_model_dir(args.target_model)

    src_meta = inspect_model_meta(src_model_dir)
    tgt_meta = inspect_model_meta(target_model_dir)
    src_cfg = json.loads((src_draft_dir / "config.json").read_text(encoding="utf-8"))
    src_state_dict = load_weights_any(src_draft_dir)

    src_hidden_size = int(src_cfg["hidden_size"])
    tgt_hidden_size = tgt_meta.hidden_size
    src_layers = [1, src_meta.num_layers // 2 - 1, src_meta.num_layers - 4]
    tgt_layers = [1, tgt_meta.num_layers // 2 - 1, tgt_meta.num_layers - 4]

    vocab_map_path = config_dir / f"vocab_map_{args.tag}.pt"
    has_vocab_map = "d2t" in src_state_dict and "t2d" in src_state_dict
    if has_vocab_map:
        torch.save(
            {"d2t": src_state_dict["d2t"].clone(), "t2d": src_state_dict["t2d"].clone()},
            str(vocab_map_path),
        )

    cal_texts = []
    with Path(args.cal_prompts).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            prompt_text = record.get("prompt") or record.get("text") or ""
            if prompt_text:
                cal_texts.append(prompt_text)
            if len(cal_texts) >= args.cal_limit:
                break

    aux_src = collect_eagle3_aux(src_model_dir, cal_texts, src_layers, device_map_auto=False)
    aux_tgt = collect_eagle3_aux(target_model_dir, cal_texts, tgt_layers, device_map_auto=args.device_map_auto)
    num_aligned = min(aux_src.shape[0], aux_tgt.shape[0])

    fc_src = src_state_dict["fc.weight"].float()
    fc_map, fc_metrics = fit_ridge_doc_cv(aux_tgt[:num_aligned], aux_src[:num_aligned] @ fc_src.T)
    fc_weight = fc_map.T.contiguous()
    fc_norm = float(fc_weight.norm().item())
    if fc_norm > 1e-8:
        fc_weight = fc_weight * (float(fc_src.norm().item()) / fc_norm)

    projected_embed = None
    if tgt_hidden_size != src_hidden_size:
        embed_src, _ = load_embed_and_head(
            src_model_dir,
            torch.arange(src_meta.vocab_size, dtype=torch.long),
            src_meta.embed_key,
            src_meta.lm_head_key,
            src_meta.weight_map,
        )
        embed_tgt, _ = load_embed_and_head(
            target_model_dir,
            torch.arange(tgt_meta.vocab_size, dtype=torch.long),
            tgt_meta.embed_key,
            tgt_meta.lm_head_key,
            tgt_meta.weight_map,
        )
        shared_vocab = min(embed_src.shape[0], embed_tgt.shape[0])
        embed_map, _ = fit_ridge_doc_cv(embed_tgt[:shared_vocab], embed_src[:shared_vocab])
        projected_embed = (embed_tgt @ embed_map).to(torch.bfloat16).contiguous()

    init_cfg = dict(src_cfg)
    init_cfg.update({
        "architectures": ["LlamaForCausalLMEagle3"],
        "vocab_size": tgt_meta.vocab_size,
        "hidden_size": src_hidden_size,
        "max_position_embeddings": max(int(init_cfg.get("max_position_embeddings", 4096)), 40960),
        "torch_dtype": "bfloat16",
    })
    if tgt_hidden_size != src_hidden_size:
        init_cfg["target_hidden_size"] = tgt_hidden_size
    else:
        init_cfg.pop("target_hidden_size", None)
    draft_cfg_path = config_dir / f"eagle3_{args.tag}_io.json"
    draft_cfg_path.write_text(json.dumps(init_cfg, indent=2) + "\n", encoding="utf-8")

    init_state_dict = {}
    for key, value in src_state_dict.items():
        if key == "fc.weight":
            init_state_dict[key] = fc_weight.to(torch.bfloat16).contiguous()
        elif key == "embed_tokens.weight":
            continue
        else:
            init_state_dict[key] = value.to(torch.bfloat16).contiguous() if value.is_floating_point() else value.contiguous()
    if projected_embed is not None:
        init_state_dict["embed_tokens.weight"] = projected_embed

    save_file(init_state_dict, str(init_dir / "model.safetensors"))
    (init_dir / "config.json").write_text(json.dumps(init_cfg, indent=2) + "\n", encoding="utf-8")

    accum_steps = max(1, args.eff_bs // max(1, args.micro_bs * args.nproc))
    run_id = f"{args.tag}_sharedraft"
    model_cfg = {
        "target_model_path": str(target_model_dir),
        "draft_model_config": str(draft_cfg_path),
        "draft_checkpoint_path": str(init_dir),
        "target_backend": "sglang",
        "embedding_key": tgt_meta.embed_key,
        "lm_head_key": tgt_meta.lm_head_key,
        "torch_dtype": "bfloat16",
        "load_target_embedding": bool(tgt_hidden_size == src_hidden_size),
    }
    if has_vocab_map:
        model_cfg["vocab_mapping_path"] = str(vocab_map_path)

    train_yaml = {
        "model": model_cfg,
        "data": {
            "hidden_states_path": str(args.hidden_states_dir),
            "max_length": args.max_length,
            "chat_template": args.chat_template,
            "cache_dir": str(work_dir / "cache_hf"),
        },
        "training": {
            "strategy": "eagle3",
            "num_epochs": 200,
            "max_steps": args.max_steps,
            "batch_size": args.micro_bs,
            "accumulation_steps": accum_steps,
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
        "run_id": run_id,
        "output_dir": str(work_dir / "runs" / run_id),
        "deployment": {
            "mode": "local_colocated",
            "trainer": {"nnodes": 1, "nproc_per_node": args.nproc, "master_port": args.master_port},
        },
    }
    yaml_path = config_dir / f"{run_id}.yaml"
    yaml_path.write_text(yaml.safe_dump(train_yaml, sort_keys=False), encoding="utf-8")
    print(f"[ShareDraft EAGLE-3 Align] DONE -> {init_dir} (fc_r2={fc_metrics['val_r2_ridge']}, yaml={yaml_path})", flush=True)


if __name__ == "__main__":
    main()
