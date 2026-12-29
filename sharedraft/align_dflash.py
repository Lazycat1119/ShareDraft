#!/usr/bin/env python3
"""Closed-form GLS 3-end interface alignment + SpecForge YAML generator for DFlash.

Supports both:
  1. Direct HuggingFace calibration hidden-state extraction (default)
  2. Pre-captured SGLang target calibration hidden states (`--target-cal-hs-dir`),
     useful for large FP8 MoE models such as Qwen3.5-397B-A17B-FP8.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

from sharedraft.utils import (
    build_dflash_yaml,
    default_gamma,
    fit_ridge_doc_cv,
    get_backbone,
    inspect_model_meta,
    linear_cka,
    load_embed_and_head,
    load_hf_model,
    load_weights_any,
    register_layer_hooks,
    resolve_model_dir,
)


def match_vocab_pairs(src_tokenizer, tgt_tokenizer, src_vocab_size: int, tgt_vocab_size: int):
    vocab_src = src_tokenizer.get_vocab()
    vocab_tgt = tgt_tokenizer.get_vocab()
    special_src = set(getattr(src_tokenizer, "all_special_ids", []) or [])
    special_tgt = set(getattr(tgt_tokenizer, "all_special_ids", []) or [])

    pairs = []
    used_tgt, used_src = set(), set()

    for token, tgt_id in vocab_tgt.items():
        if tgt_id in special_tgt:
            continue
        if token in vocab_src and vocab_src[token] not in special_src:
            src_id = vocab_src[token]
            if tgt_id not in used_tgt and src_id not in used_src:
                pairs.append((tgt_id, src_id))
                used_tgt.add(tgt_id)
                used_src.add(src_id)

    if src_vocab_size != tgt_vocab_size or len(pairs) < min(len(vocab_src), len(vocab_tgt)) * 0.8:
        norm_src: dict[str, list[int]] = {}
        norm_tgt: dict[str, list[int]] = {}
        for token, token_id in vocab_src.items():
            if token_id in special_src or token_id in used_src:
                continue
            normalized = token.replace("\u0120", " ").replace("\u2581", " ")
            norm_src.setdefault(normalized, []).append(token_id)
        for token, token_id in vocab_tgt.items():
            if token_id in special_tgt or token_id in used_tgt:
                continue
            normalized = token.replace("\u0120", " ").replace("\u2581", " ")
            norm_tgt.setdefault(normalized, []).append(token_id)
        for normalized, tgt_ids in norm_tgt.items():
            src_ids = norm_src.get(normalized)
            if len(tgt_ids) == 1 and src_ids and len(src_ids) == 1:
                pairs.append((tgt_ids[0], src_ids[0]))

    pairs.sort(key=lambda pair: pair[0])
    ids_tgt = torch.tensor([pair[0] for pair in pairs], dtype=torch.long)
    ids_src = torch.tensor([pair[1] for pair in pairs], dtype=torch.long)
    return pairs, ids_tgt, ids_src


def resolve_mask_token_id(
    src_vocab_size: int,
    tgt_vocab_size: int,
    src_mask_tid: int,
    tgt_raw_cfg: dict,
    tgt_tokenizer,
) -> int:
    eos_raw = tgt_raw_cfg.get("eos_token_id", getattr(tgt_tokenizer, "eos_token_id", None))
    eos_ids = set(eos_raw) if isinstance(eos_raw, list) else ({int(eos_raw)} if eos_raw is not None else set())
    if getattr(tgt_tokenizer, "eos_token_id", None) is not None:
        eos_ids.add(int(tgt_tokenizer.eos_token_id))
    if src_vocab_size == tgt_vocab_size and 0 <= src_mask_tid < tgt_vocab_size and src_mask_tid not in eos_ids:
        return src_mask_tid
    if tgt_vocab_size == 248320:
        return 248077
    candidate = getattr(tgt_tokenizer, "mask_token_id", None)
    if candidate is not None and 0 <= int(candidate) < tgt_vocab_size and int(candidate) not in eos_ids:
        return int(candidate)
    return next(tid for tid in range(tgt_vocab_size - 1, -1, -1) if tid not in eos_ids)


def main():
    parser = argparse.ArgumentParser(description="Closed-form GLS 3-end alignment for DFlash ShareDraft.")
    parser.add_argument("--tag", required=True, help="Experiment identifier")
    parser.add_argument("--src-model", required=True, help="Path to source base LLM")
    parser.add_argument("--src-draft", required=True, help="Path to source DFlash drafter")
    parser.add_argument("--src-layers", required=True, help="Comma-separated source capture layer IDs")
    parser.add_argument("--target-model", required=True, help="Path to target LLM")
    parser.add_argument("--target-layers", required=True, help="Comma-separated target capture layer IDs")
    parser.add_argument("--cal-prompts", required=True, help="Disjoint calibration prompts JSONL (e.g., 512 prompts)")
    parser.add_argument("--work-dir", required=True, help="Output working directory for configs/init checkpoints")
    parser.add_argument("--hidden-states-dir", required=True, help="Training hidden-states directory for generated YAML")
    parser.add_argument("--chat-template", required=True, help="SpecForge chat template name (e.g., qwen3.5, qwen3, llama3, glm4, gemma3)")
    parser.add_argument("--target-cal-hs-dir", default="", help="Optional pre-captured SGLang target cal_*.ckpt directory")
    parser.add_argument("--freq-corpus", default="", help="Optional extra prompt JSONL for token-frequency GLS weighting")
    parser.add_argument("--cal-limit", type=int, default=512)
    parser.add_argument("--max-doc-tokens", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--loss-type", choices=["dpace", "dflash"], default="dpace")
    parser.add_argument("--dpace-alpha", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--num-anchors", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--nproc", type=int, default=2)
    parser.add_argument("--micro-bs", type=int, default=2)
    parser.add_argument("--eff-bs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--master-port", type=int, default=29891)
    parser.add_argument("--no-fc-renorm", action="store_true")
    parser.add_argument("--no-freq-out", action="store_true")
    parser.add_argument("--device-map-auto", action="store_true")
    args = parser.parse_args()

    start_time = time.time()
    work_dir = Path(args.work_dir)
    config_dir = work_dir / "configs"
    init_dir = work_dir / f"init_{args.tag}_cf"
    config_dir.mkdir(parents=True, exist_ok=True)
    init_dir.mkdir(parents=True, exist_ok=True)

    src_model_dir = resolve_model_dir(args.src_model)
    src_draft_dir = resolve_model_dir(args.src_draft)
    target_model_dir = resolve_model_dir(args.target_model)
    gamma = args.gamma if args.gamma is not None else default_gamma(args.block_size)

    src_meta = inspect_model_meta(src_model_dir)
    tgt_meta = inspect_model_meta(target_model_dir)
    src_layers = [int(x) for x in args.src_layers.split(",")]
    tgt_layers = [int(x) for x in args.target_layers.split(",")]

    src_tokenizer = AutoTokenizer.from_pretrained(src_model_dir, trust_remote_code=True)
    tgt_tokenizer = AutoTokenizer.from_pretrained(target_model_dir, trust_remote_code=True)
    tgt_raw_cfg = json.loads((target_model_dir / "config.json").read_text(encoding="utf-8"))
    src_draft_cfg = json.loads((src_draft_dir / "config.json").read_text(encoding="utf-8"))

    mask_candidates = (
        (src_draft_cfg.get("dflash_config") or {}).get("mask_token_id"),
        src_draft_cfg.get("mask_token_id"),
        getattr(src_tokenizer, "mask_token_id", None),
    )
    src_mask_raw = next((cand for cand in mask_candidates if cand is not None), None)
    src_mask_tid = int(src_mask_raw) if src_mask_raw is not None else -1
    mask_tid = resolve_mask_token_id(
        src_meta.vocab_size, tgt_meta.vocab_size, src_mask_tid, tgt_raw_cfg, tgt_tokenizer
    )

    tgt_text_cfg = tgt_raw_cfg.get("text_config", tgt_raw_cfg)
    io_cfg = dict(src_draft_cfg)
    io_cfg.update({
        "vocab_size": tgt_meta.vocab_size,
        "bos_token_id": tgt_text_cfg.get("bos_token_id", tgt_tokenizer.bos_token_id),
        "eos_token_id": tgt_text_cfg.get("eos_token_id", tgt_raw_cfg.get("eos_token_id", tgt_tokenizer.eos_token_id)),
        "num_target_layers": tgt_meta.num_layers,
        "target_hidden_size": tgt_meta.hidden_size,
        "use_io_adapters": True,
        "block_size": args.block_size,
        "tie_word_embeddings": False,
        "dflash_config": {
            "block_size": args.block_size,
            "mask_token_id": int(mask_tid),
            "target_layer_ids": tgt_layers,
        },
    })
    io_cfg.pop("auto_map", None)
    draft_cfg_path = config_dir / f"dflash_{args.tag}_io.json"
    draft_cfg_path.write_text(json.dumps(io_cfg, indent=2) + "\n", encoding="utf-8")

    # 1. Closed-form emb_proj and frequency-weighted adjoint GLS out_proj
    pairs, ids_tgt, ids_src = match_vocab_pairs(
        src_tokenizer, tgt_tokenizer, src_meta.vocab_size, tgt_meta.vocab_size
    )
    embed_tgt, head_tgt = load_embed_and_head(
        target_model_dir, ids_tgt, tgt_meta.embed_key, tgt_meta.lm_head_key, tgt_meta.weight_map
    )
    embed_src, head_src = load_embed_and_head(
        src_model_dir, ids_src, src_meta.embed_key, src_meta.lm_head_key, src_meta.weight_map
    )
    valid_mask = (
        (embed_tgt.norm(dim=-1) > 1e-6)
        & (head_tgt.norm(dim=-1) > 1e-6)
        & (embed_src.norm(dim=-1) > 1e-6)
        & (head_src.norm(dim=-1) > 1e-6)
    )
    if int(valid_mask.sum().item()) < len(ids_tgt):
        ids_tgt, ids_src = ids_tgt[valid_mask], ids_src[valid_mask]
        embed_tgt, head_tgt = embed_tgt[valid_mask], head_tgt[valid_mask]
        embed_src, head_src = embed_src[valid_mask], head_src[valid_mask]

    # Gemma-3 scales token embeddings by sqrt(d_T) while lm_head stays unscaled
    target_model_type = tgt_text_cfg.get("model_type", tgt_raw_cfg.get("model_type", ""))
    gemma_scale = math.sqrt(tgt_meta.hidden_size) if target_model_type in ("gemma3", "gemma3_text") else 1.0
    if gemma_scale != 1.0:
        embed_tgt = embed_tgt * gemma_scale

    emb_map, emb_metrics = fit_ridge_doc_cv(embed_tgt, embed_src)
    emb_proj_weight = emb_map.T.contiguous().to(torch.bfloat16)

    out_map_unweighted, out_unweighted_metrics = fit_ridge_doc_cv(head_tgt, head_src)
    if not args.no_freq_out:
        token_counts: Counter[int] = Counter()
        with Path(args.cal_prompts).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    token_counts.update(tgt_tokenizer.encode(json.loads(line)["prompt"], add_special_tokens=False))
        if args.freq_corpus and Path(args.freq_corpus).exists():
            with Path(args.freq_corpus).open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        token_counts.update(tgt_tokenizer.encode(json.loads(line)["prompt"], add_special_tokens=False))
        token_weights = torch.tensor(
            [1.0 + math.log1p(float(token_counts.get(int(tid), 0))) for tid in ids_tgt.tolist()],
            dtype=torch.float32,
        )
        token_weights = token_weights / token_weights.mean().clamp_min(1e-8)
        weight_sum = token_weights.sum()
        head_tgt_centered = head_tgt - (head_tgt * token_weights.unsqueeze(1)).sum(0, keepdim=True) / weight_sum
        head_src_centered = head_src - (head_src * token_weights.unsqueeze(1)).sum(0, keepdim=True) / weight_sum
        sqrt_weights = token_weights.sqrt().unsqueeze(1)
        out_map, out_metrics = fit_ridge_doc_cv(head_tgt_centered * sqrt_weights, head_src_centered * sqrt_weights)
        out_metrics["weighted_centered"] = True
        out_metrics["unweighted_val_r2"] = out_unweighted_metrics["val_r2_ridge"]
    else:
        out_map, out_metrics = out_map_unweighted, out_unweighted_metrics
        out_metrics["weighted_centered"] = False
    out_proj_weight = out_map.contiguous().to(torch.bfloat16)

    if src_mask_tid >= 0:
        with safe_open(str(src_model_dir / src_meta.weight_map[src_meta.embed_key]), framework="pt", device="cpu") as reader:
            src_mask_embed = reader.get_tensor(src_meta.embed_key)[src_mask_tid].float()
    else:
        src_mask_embed = None
    del embed_tgt, head_tgt, embed_src, head_src
    gc.collect()

    # 2. Closed-form context projector fc with document-level CV and ||fc||_F rescaling
    if args.target_cal_hs_dir:
        cal_files = sorted(glob.glob(os.path.join(args.target_cal_hs_dir, "cal_*.ckpt")))
        if len(cal_files) < 32:
            raise RuntimeError(f"Expected >= 32 cal_*.ckpt files in {args.target_cal_hs_dir}, got {len(cal_files)}")
        src_model = load_hf_model(src_model_dir, device_map_auto=False)
        src_backbone = get_backbone(src_model)
        input_device = next(src_backbone.parameters()).device
        tgt_hidden_list, src_hidden_list, doc_id_list = [], [], []
        num_matched_tokens = 0
        with torch.no_grad():
            for doc_idx, cal_file in enumerate(cal_files):
                record = torch.load(cal_file, map_location="cpu", weights_only=False)
                token_ids = record["input_ids"].long()
                tgt_hidden = record["hidden_states"].float()
                captured: dict[int, torch.Tensor] = {}
                handles = register_layer_hooks(
                    src_backbone.layers,
                    src_layers,
                    captured,
                    transform=lambda tensor: tensor[0].float(),
                )
                try:
                    src_backbone(
                        input_ids=token_ids.unsqueeze(0).to(input_device),
                        output_hidden_states=False,
                        use_cache=False,
                    )
                finally:
                    for handle in handles:
                        handle.remove()
                tgt_hidden_list.append(tgt_hidden)
                src_hidden_list.append(torch.cat([captured[lid] for lid in src_layers], dim=-1))
                doc_id_list.append(torch.full((len(token_ids),), doc_idx, dtype=torch.long))
                num_matched_tokens += len(token_ids)
        del src_backbone, src_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        tgt_hidden_cat = torch.cat(tgt_hidden_list, dim=0)
        src_hidden_cat = torch.cat(src_hidden_list, dim=0)
        doc_ids = torch.cat(doc_id_list, dim=0)
    else:
        with Path(args.cal_prompts).open(encoding="utf-8") as handle:
            texts = [json.loads(line)["prompt"] for line in handle if line.strip()][: args.cal_limit]

        aligned_docs, num_matched_tokens = [], 0
        for text in texts:
            tgt_enc = tgt_tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
            src_enc = src_tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
            tgt_token_ids = tgt_enc["input_ids"][: args.max_doc_tokens]
            tgt_offsets = tgt_enc["offset_mapping"][: args.max_doc_tokens]
            src_token_ids = src_enc["input_ids"][: args.max_doc_tokens]
            src_offsets = src_enc["offset_mapping"][: args.max_doc_tokens]
            if len(tgt_token_ids) < 8 or len(src_token_ids) < 8:
                continue
            src_span_to_pos = {(start, end): pos for pos, (start, end) in enumerate(src_offsets) if end > start}
            tgt_positions, src_positions = [], []
            for pos, (start, end) in enumerate(tgt_offsets):
                if end > start and (start, end) in src_span_to_pos:
                    tgt_positions.append(pos)
                    src_positions.append(src_span_to_pos[(start, end)])
            if len(tgt_positions) >= 4:
                aligned_docs.append((tgt_token_ids, tgt_positions, src_token_ids, src_positions))
                num_matched_tokens += len(tgt_positions)

        def _extract_aligned_hidden(model_dir: Path, layer_ids: list[int], is_target: bool):
            model = load_hf_model(model_dir, device_map_auto=(is_target and args.device_map_auto))
            backbone = get_backbone(model)
            input_device = next(backbone.parameters()).device
            hidden_chunks, doc_id_chunks = [], []
            with torch.no_grad():
                for doc_idx, (tgt_ids, tgt_pos, src_ids, src_pos) in enumerate(aligned_docs):
                    token_ids = tgt_ids if is_target else src_ids
                    selected_idx = torch.tensor(tgt_pos if is_target else src_pos, dtype=torch.long)
                    captured: dict[int, torch.Tensor] = {}
                    handles = register_layer_hooks(
                        backbone.layers,
                        layer_ids,
                        captured,
                        transform=lambda tensor, sel=selected_idx: tensor[0][sel, :],
                    )
                    try:
                        backbone(
                            input_ids=torch.tensor([token_ids], dtype=torch.long, device=input_device),
                            output_hidden_states=False,
                            use_cache=False,
                        )
                    finally:
                        for handle in handles:
                            handle.remove()
                    hidden_chunks.append(torch.cat([captured[lid] for lid in layer_ids], dim=-1))
                    doc_id_chunks.append(torch.full((len(selected_idx),), doc_idx, dtype=torch.long))
            del backbone, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return torch.cat(hidden_chunks, dim=0), torch.cat(doc_id_chunks, dim=0)

        tgt_hidden_cat, doc_ids = _extract_aligned_hidden(target_model_dir, tgt_layers, is_target=True)
        src_hidden_cat, _ = _extract_aligned_hidden(src_model_dir, src_layers, is_target=False)

    src_state_dict = load_weights_any(src_draft_dir)
    fc_src_weight = src_state_dict["fc.weight"].float()
    fc_src_norm = float(fc_src_weight.norm().item())
    src_context = (src_hidden_cat.float() @ fc_src_weight.T).contiguous()
    fc_map, fc_metrics = fit_ridge_doc_cv(tgt_hidden_cat, src_context, doc_ids=doc_ids)
    fc_raw = fc_map.T.contiguous().float()
    fc_raw_norm = float(fc_raw.norm().item())
    fc_scaled = fc_raw * (fc_src_norm / fc_raw_norm) if (not args.no_fc_renorm and fc_raw_norm > 1e-6) else fc_raw
    fc_final_norm = float(fc_scaled.norm().item())

    # 3. Save closed-form initialized checkpoint (with pinned mask embedding)
    init_state_dict = {key: value.clone().contiguous() for key, value in src_state_dict.items()}
    init_state_dict["fc.weight"] = fc_scaled.contiguous().to(torch.bfloat16)
    init_state_dict["emb_proj.weight"] = emb_proj_weight
    init_state_dict["out_proj.weight"] = out_proj_weight
    (init_dir / "config.json").write_text(json.dumps(io_cfg, indent=2) + "\n", encoding="utf-8")
    save_file(init_state_dict, str(init_dir / "model.safetensors"))
    if src_mask_embed is not None:
        torch.save(src_mask_embed.cpu().contiguous(), str(init_dir / "src_mask_embed.pt"))

    # 4. Write ready-to-run SpecForge YAML
    train_yaml = build_dflash_yaml(
        run_id=f"{args.tag}_sharedraft",
        target_model_path=target_model_dir,
        draft_config_path=draft_cfg_path,
        hidden_states_path=Path(args.hidden_states_dir),
        output_dir=work_dir / "runs" / f"{args.tag}_sharedraft",
        cache_dir=work_dir / "cache_hf",
        emb_key=tgt_meta.embed_key,
        head_key=tgt_meta.lm_head_key,
        chat_template=args.chat_template,
        max_steps=args.max_steps,
        draft_checkpoint_path=init_dir,
        lr=args.lr,
        max_length=args.max_length,
        num_anchors=args.num_anchors,
        loss_type=args.loss_type,
        dpace_alpha=args.dpace_alpha,
        gamma=gamma,
        nproc=args.nproc,
        micro_bs=args.micro_bs,
        eff_bs=args.eff_bs,
        seed=args.seed,
        master_port=args.master_port,
    )
    yaml_path = config_dir / f"{args.tag}_sharedraft.yaml"
    yaml_path.write_text(yaml.safe_dump(train_yaml, sort_keys=False), encoding="utf-8")

    report = {
        "tag": args.tag,
        "wall_s": round(time.time() - start_time, 1),
        "matched_vocab": len(pairs),
        "matched_cal_tokens": num_matched_tokens,
        "fc_src_norm": round(fc_src_norm, 2),
        "fc_raw_norm": round(fc_raw_norm, 2),
        "fc_final_norm": round(fc_final_norm, 2),
        "emb_proj": emb_metrics,
        "out_proj": out_metrics,
        "fc_to_draft_ctx": fc_metrics,
        "concat_hidden_linear_cka": linear_cka(tgt_hidden_cat, src_hidden_cat),
        "init_dir": str(init_dir),
        "train_yaml": str(yaml_path),
    }
    (work_dir / f"align_{args.tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ShareDraft Align] DONE -> {init_dir} (fc_norm {fc_raw_norm:.1f} -> {fc_final_norm:.1f}, yaml={yaml_path})", flush=True)


if __name__ == "__main__":
    main()
