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
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from sharedraft.utils import (
    build_dflash_yaml,
    default_gamma,
    fit_ridge_doc_cv,
    get_backbone,
    inspect_model_meta,
    linear_cka,
    load_embed_and_head,
)


def match_vocab_pairs(tok_src, tok_tgt, src_v: int, tgt_v: int):
    v_src, v_tgt = tok_src.get_vocab(), tok_tgt.get_vocab()
    sp_src = set(getattr(tok_src, "all_special_ids", []) or [])
    sp_tgt = set(getattr(tok_tgt, "all_special_ids", []) or [])
    pairs = []
    used_t, used_s = set(), set()

    for k, tid_t in v_tgt.items():
        if tid_t in sp_tgt:
            continue
        if k in v_src and v_src[k] not in sp_src:
            tid_s = v_src[k]
            if tid_t not in used_t and tid_s not in used_s:
                pairs.append((tid_t, tid_s))
                used_t.add(tid_t)
                used_s.add(tid_s)

    if src_v != tgt_v or len(pairs) < min(len(v_src), len(v_tgt)) * 0.8:
        norm_s, norm_t = {}, {}
        for k, tid in v_src.items():
            if tid in sp_src or tid in used_s:
                continue
            nk = k.replace("\u0120", " ").replace("\u2581", " ")
            norm_s.setdefault(nk, []).append(tid)
        for k, tid in v_tgt.items():
            if tid in sp_tgt or tid in used_t:
                continue
            nk = k.replace("\u0120", " ").replace("\u2581", " ")
            norm_t.setdefault(nk, []).append(tid)
        for nk, tids_t in norm_t.items():
            tids_s = norm_s.get(nk)
            if len(tids_t) == 1 and tids_s and len(tids_s) == 1:
                pairs.append((tids_t[0], tids_s[0]))

    pairs.sort(key=lambda x: x[0])
    ids_t = torch.tensor([x[0] for x in pairs], dtype=torch.long)
    ids_s = torch.tensor([x[1] for x in pairs], dtype=torch.long)
    return pairs, ids_t, ids_s


def resolve_mask_token_id(src_v: int, tgt_v: int, src_mask_tid: int, tgt_raw_cfg: dict, tok_tgt) -> int:
    eos_raw = tgt_raw_cfg.get("eos_token_id", getattr(tok_tgt, "eos_token_id", None))
    eos_set = set(eos_raw) if isinstance(eos_raw, list) else ({int(eos_raw)} if eos_raw is not None else set())
    if getattr(tok_tgt, "eos_token_id", None) is not None:
        eos_set.add(int(tok_tgt.eos_token_id))
    if src_v == tgt_v and 0 <= src_mask_tid < tgt_v and src_mask_tid not in eos_set:
        return src_mask_tid
    if tgt_v == 248320:
        return 248077
    cand = getattr(tok_tgt, "mask_token_id", None)
    if cand is not None and 0 <= int(cand) < tgt_v and int(cand) not in eos_set:
        return int(cand)
    return next(x for x in range(tgt_v - 1, -1, -1) if x not in eos_set)


def main():
    ap = argparse.ArgumentParser(description="Closed-form GLS 3-end alignment for DFlash ShareDraft.")
    ap.add_argument("--tag", required=True, help="Experiment identifier")
    ap.add_argument("--src-model", required=True, help="Path to source base LLM")
    ap.add_argument("--src-draft", required=True, help="Path to source DFlash drafter")
    ap.add_argument("--src-layers", required=True, help="Comma-separated source capture layer IDs")
    ap.add_argument("--target-model", required=True, help="Path to target LLM")
    ap.add_argument("--target-layers", required=True, help="Comma-separated target capture layer IDs")
    ap.add_argument("--cal-prompts", required=True, help="Disjoint calibration prompts JSONL (e.g., 512 prompts)")
    ap.add_argument("--work-dir", required=True, help="Output working directory for configs/init checkpoints")
    ap.add_argument("--hidden-states-dir", required=True, help="Training hidden-states directory for generated YAML")
    ap.add_argument("--chat-template", required=True, help="SpecForge chat template name (e.g., qwen3.5, qwen3, llama3, glm4, gemma3)")
    ap.add_argument("--target-cal-hs-dir", default="", help="Optional pre-captured SGLang target cal_*.ckpt directory")
    ap.add_argument("--freq-corpus", default="", help="Optional extra prompt JSONL for token-frequency GLS weighting")
    ap.add_argument("--cal-limit", type=int, default=512)
    ap.add_argument("--max-doc-tokens", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--loss-type", choices=["dpace", "dflash"], default="dpace")
    ap.add_argument("--dpace-alpha", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--num-anchors", type=int, default=512)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--nproc", type=int, default=2)
    ap.add_argument("--micro-bs", type=int, default=2)
    ap.add_argument("--eff-bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-fc-renorm", action="store_true")
    ap.add_argument("--no-freq-out", action="store_true")
    ap.add_argument("--device-map-auto", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    work = Path(args.work_dir)
    cfg_dir = work / "configs"
    init_cf = work / f"init_{args.tag}_cf"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    init_cf.mkdir(parents=True, exist_ok=True)

    src_base = Path(args.src_model)
    src_draft = Path(args.src_draft)
    tgt_dir = Path(args.target_model)
    gamma = args.gamma if args.gamma is not None else default_gamma(args.block_size)

    src_h, _, src_v, src_ek, src_hk, src_wm = inspect_model_meta(src_base)
    tgt_h, tgt_nl, tgt_v, tgt_ek, tgt_hk, tgt_wm = inspect_model_meta(tgt_dir)
    src_layers = [int(x) for x in args.src_layers.split(",")]
    tgt_layers = [int(x) for x in args.target_layers.split(",")]

    tok_src = AutoTokenizer.from_pretrained(src_base, trust_remote_code=True)
    tok_tgt = AutoTokenizer.from_pretrained(tgt_dir, trust_remote_code=True)
    tgt_raw_cfg = json.loads((tgt_dir / "config.json").read_text(encoding="utf-8"))
    src_draft_cfg = json.loads((src_draft / "config.json").read_text(encoding="utf-8"))
    src_mask_tid = int((src_draft_cfg.get("dflash_config") or {}).get("mask_token_id"))
    mask_tid = resolve_mask_token_id(src_v, tgt_v, src_mask_tid, tgt_raw_cfg, tok_tgt)

    tc_raw = tgt_raw_cfg.get("text_config", tgt_raw_cfg)
    io_cfg = dict(src_draft_cfg)
    io_cfg.update({
        "vocab_size": tgt_v,
        "bos_token_id": tc_raw.get("bos_token_id", tok_tgt.bos_token_id),
        "eos_token_id": tc_raw.get("eos_token_id", tgt_raw_cfg.get("eos_token_id", tok_tgt.eos_token_id)),
        "num_target_layers": tgt_nl,
        "target_hidden_size": tgt_h,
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
    cfg_io_path = cfg_dir / f"dflash_{args.tag}_io.json"
    cfg_io_path.write_text(json.dumps(io_cfg, indent=2) + "\n", encoding="utf-8")

    # 1. Closed-form emb_proj and frequency-weighted adjoint GLS out_proj
    pairs, ids_t, ids_s = match_vocab_pairs(tok_src, tok_tgt, src_v, tgt_v)
    E_t, H_t = load_embed_and_head(tgt_dir, ids_t, tgt_ek, tgt_hk, tgt_wm)
    E_s, H_s = load_embed_and_head(src_base, ids_s, src_ek, src_hk, src_wm)
    nz = (
        (E_t.norm(dim=-1) > 1e-6)
        & (H_t.norm(dim=-1) > 1e-6)
        & (E_s.norm(dim=-1) > 1e-6)
        & (H_s.norm(dim=-1) > 1e-6)
    )
    if int(nz.sum().item()) < len(ids_t):
        ids_t, ids_s = ids_t[nz], ids_s[nz]
        E_t, H_t, E_s, H_s = E_t[nz], H_t[nz], E_s[nz], H_s[nz]

    # Gemma-3 scales token embeddings by sqrt(d_T) while lm_head stays unscaled
    tgt_mt = tc_raw.get("model_type", tgt_raw_cfg.get("model_type", ""))
    gemma_scale = math.sqrt(tgt_h) if tgt_mt in ("gemma3", "gemma3_text") else 1.0
    if gemma_scale != 1.0:
        E_t = E_t * gemma_scale

    M_emb, emb_m = fit_ridge_doc_cv(E_t, E_s)
    emb_proj_w = M_emb.T.contiguous().to(torch.bfloat16)

    W_out_unw, out_unw_m = fit_ridge_doc_cv(H_t, H_s)  # Adjoint direction: H_T @ A_out ≈ H_S
    if not args.no_freq_out:
        cnt = Counter()
        for line in Path(args.cal_prompts).open(encoding="utf-8"):
            if line.strip():
                cnt.update(tok_tgt.encode(json.loads(line)["prompt"], add_special_tokens=False))
        if args.freq_corpus and Path(args.freq_corpus).exists():
            for line in Path(args.freq_corpus).open(encoding="utf-8"):
                if line.strip():
                    cnt.update(tok_tgt.encode(json.loads(line)["prompt"], add_special_tokens=False))
        wf = torch.tensor([1.0 + math.log1p(float(cnt.get(int(t), 0))) for t in ids_t.tolist()], dtype=torch.float32)
        wf = wf / wf.mean().clamp_min(1e-8)
        Htc = H_t - (H_t * wf.unsqueeze(1)).sum(0, keepdim=True) / wf.sum()
        Hsc = H_s - (H_s * wf.unsqueeze(1)).sum(0, keepdim=True) / wf.sum()
        sw = wf.sqrt().unsqueeze(1)
        W_out, out_m = fit_ridge_doc_cv(Htc * sw, Hsc * sw)
        out_m["weighted_centered"] = True
        out_m["unweighted_val_r2"] = out_unw_m["val_r2_ridge"]
    else:
        W_out, out_m = W_out_unw, out_unw_m
        out_m["weighted_centered"] = False
    out_proj_w = W_out.contiguous().to(torch.bfloat16)

    with safe_open(str(src_base / src_wm[src_ek]), framework="pt", device="cpu") as f:
        src_mask_vec = f.get_tensor(src_ek)[src_mask_tid].float()
    del E_t, H_t, E_s, H_s
    gc.collect()

    # 2. Closed-form context projector fc with document-level CV and ||fc||_F rescaling
    if args.target_cal_hs_dir:
        cal_files = sorted(glob.glob(os.path.join(args.target_cal_hs_dir, "cal_*.ckpt")))
        if len(cal_files) < 32:
            raise RuntimeError(f"Expected >= 32 cal_*.ckpt files in {args.target_cal_hs_dir}, got {len(cal_files)}")
        m_src = AutoModelForCausalLM.from_pretrained(
            str(src_base), torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, trust_remote_code=True
        ).eval()
        lm_src = get_backbone(m_src)
        in_dev = next(lm_src.parameters()).device
        tgt_cats, src_cats, doc_ids_list = [], [], []
        tot_m = 0
        with torch.no_grad():
            for di, cf in enumerate(cal_files):
                d = torch.load(cf, map_location="cpu", weights_only=False)
                ids = d["input_ids"].long()
                hs_t = d["hidden_states"].float()
                cap, hks = {}, []
                for lid in src_layers:
                    def _mk(k):
                        return lambda _m, _i, o: cap.__setitem__(k, (o[0] if isinstance(o, tuple) else o)[0].detach().cpu().float())
                    hks.append(lm_src.layers[lid].register_forward_hook(_mk(lid)))
                _ = lm_src(input_ids=ids.unsqueeze(0).to(in_dev), output_hidden_states=False, use_cache=False)
                for h in hks:
                    h.remove()
                tgt_cats.append(hs_t)
                src_cats.append(torch.cat([cap[lid] for lid in src_layers], dim=-1))
                doc_ids_list.append(torch.full((len(ids),), di, dtype=torch.long))
                tot_m += len(ids)
        del lm_src, m_src
        gc.collect()
        torch.cuda.empty_cache()
        h_tgt_cat = torch.cat(tgt_cats, 0)
        h_src_cat = torch.cat(src_cats, 0)
        doc_ids = torch.cat(doc_ids_list, 0)
    else:
        texts = [
            json.loads(line)["prompt"]
            for line in Path(args.cal_prompts).open(encoding="utf-8")
            if line.strip()
        ][: args.cal_limit]
        aligned_docs, tot_m = [], 0
        for txt in texts:
            et = tok_tgt(txt, return_offsets_mapping=True, add_special_tokens=False)
            es = tok_src(txt, return_offsets_mapping=True, add_special_tokens=False)
            it_d, ot_d = et["input_ids"][: args.max_doc_tokens], et["offset_mapping"][: args.max_doc_tokens]
            is_d, os_d = es["input_ids"][: args.max_doc_tokens], es["offset_mapping"][: args.max_doc_tokens]
            if len(it_d) < 8 or len(is_d) < 8:
                continue
            span_s = {(a, b): j for j, (a, b) in enumerate(os_d) if b > a}
            idx_t, idx_s = [], []
            for i, (a, b) in enumerate(ot_d):
                if b > a and (a, b) in span_s:
                    idx_t.append(i)
                    idx_s.append(span_s[(a, b)])
            if len(idx_t) >= 4:
                aligned_docs.append((it_d, idx_t, is_d, idx_s))
                tot_m += len(idx_t)

        def _extract_hs(mdir: Path, lids: list[int], is_tgt: bool):
            dmap = "auto" if (is_tgt and args.device_map_auto and torch.cuda.device_count() > 1) else {"": "cuda:0"}
            lkw = dict(torch_dtype=torch.bfloat16, device_map=dmap, trust_remote_code=True)
            try:
                m = AutoModelForCausalLM.from_pretrained(str(mdir), **lkw).eval()
            except ValueError:
                from transformers import AutoModelForImageTextToText
                m = AutoModelForImageTextToText.from_pretrained(str(mdir), **lkw).eval()
            lm = get_backbone(m)
            in_dev = next(lm.parameters()).device
            cats, dids = [], []
            with torch.no_grad():
                for di, (it_d, xt, is_d, xs) in enumerate(aligned_docs):
                    ids = it_d if is_tgt else is_d
                    sel = torch.tensor(xt if is_tgt else xs, dtype=torch.long)
                    cap, hks = {}, []
                    for lid in lids:
                        def _mk(k):
                            return lambda _m, _i, o: cap.__setitem__(k, (o[0] if isinstance(o, tuple) else o)[0].detach().cpu()[sel, :])
                        hks.append(lm.layers[lid].register_forward_hook(_mk(lid)))
                    _ = lm(input_ids=torch.tensor([ids], dtype=torch.long, device=in_dev), output_hidden_states=False, use_cache=False)
                    for h in hks:
                        h.remove()
                    cats.append(torch.cat([cap[lid] for lid in lids], dim=-1))
                    dids.append(torch.full((len(sel),), di, dtype=torch.long))
            del lm, m
            gc.collect()
            torch.cuda.empty_cache()
            return torch.cat(cats, 0), torch.cat(dids, 0)

        h_tgt_cat, doc_ids = _extract_hs(tgt_dir, tgt_layers, is_tgt=True)
        h_src_cat, _ = _extract_hs(src_base, src_layers, is_tgt=False)

    src_sd = load_file(str(src_draft / "model.safetensors"))
    fc_src_w = src_sd["fc.weight"].float()
    fc_src_norm = float(fc_src_w.norm().item())
    z_ctx = (h_src_cat.float() @ fc_src_w.T).contiguous()
    M_fc, fc_m = fit_ridge_doc_cv(h_tgt_cat, z_ctx, doc_ids=doc_ids)
    fc_raw = M_fc.T.contiguous().float()
    fc_raw_norm = float(fc_raw.norm().item())
    fc_scaled = fc_raw * (fc_src_norm / fc_raw_norm) if (not args.no_fc_renorm and fc_raw_norm > 1e-6) else fc_raw
    fc_final_norm = float(fc_scaled.norm().item())

    # 3. Save closed-form initialized checkpoint (with pinned mask embedding)
    sd_cf = {k: v.clone().contiguous() for k, v in src_sd.items()}
    sd_cf["fc.weight"] = fc_scaled.contiguous().to(torch.bfloat16)
    sd_cf["emb_proj.weight"] = emb_proj_w
    sd_cf["out_proj.weight"] = out_proj_w
    (init_cf / "config.json").write_text(json.dumps(io_cfg, indent=2) + "\n", encoding="utf-8")
    save_file(sd_cf, str(init_cf / "model.safetensors"))
    torch.save(src_mask_vec.cpu().contiguous(), str(init_cf / "src_mask_embed.pt"))

    # 4. Write ready-to-run SpecForge YAML
    train_yaml = build_dflash_yaml(
        run_id=f"{args.tag}_sharedraft",
        target_model_path=tgt_dir,
        draft_config_path=cfg_io_path,
        hidden_states_path=Path(args.hidden_states_dir),
        output_dir=work / "runs" / f"{args.tag}_sharedraft",
        cache_dir=work / "cache_hf",
        emb_key=tgt_ek,
        head_key=tgt_hk,
        chat_template=args.chat_template,
        max_steps=args.max_steps,
        draft_checkpoint_path=init_cf,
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
    )
    yaml_path = cfg_dir / f"{args.tag}_sharedraft.yaml"
    yaml_path.write_text(yaml.safe_dump(train_yaml, sort_keys=False), encoding="utf-8")

    report = {
        "tag": args.tag,
        "wall_s": round(time.time() - t0, 1),
        "matched_vocab": len(pairs),
        "matched_cal_tokens": tot_m,
        "fc_src_norm": round(fc_src_norm, 2),
        "fc_raw_norm": round(fc_raw_norm, 2),
        "fc_final_norm": round(fc_final_norm, 2),
        "emb_proj": emb_m,
        "out_proj": out_m,
        "fc_to_draft_ctx": fc_m,
        "concat_hidden_linear_cka": linear_cka(h_tgt_cat, h_src_cat),
        "init_dir": str(init_cf),
        "train_yaml": str(yaml_path),
    }
    (work / f"align_{args.tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[ShareDraft Align] DONE -> {init_cf} (fc_norm {fc_raw_norm:.1f} -> {fc_final_norm:.1f}, yaml={yaml_path})", flush=True)


if __name__ == "__main__":
    main()
