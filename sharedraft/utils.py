"""Core utilities for ShareDraft: model inspection, ridge CV alignment, and YAML generation."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file

LAMBDAS = (1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7)


def get_backbone(model: torch.nn.Module) -> torch.nn.Module:
    """Resolve the underlying transformer layer stack across CausalLM and VLM wrappers."""
    cur = model
    for _ in range(5):
        if hasattr(cur, "layers"):
            return cur
        if hasattr(cur, "language_model"):
            cur = cur.language_model
            continue
        if hasattr(cur, "model"):
            cur = cur.model
            continue
        break
    return cur


def load_hf_model(
    model_path: str | Path,
    *,
    device_map_auto: bool = False,
    device_map: Optional[object] = None,
    trust_remote_code: bool = True,
) -> torch.nn.Module:
    """Load a HuggingFace CausalLM or VLM (e.g., Qwen3.5 / Gemma-3) in bf16 eval mode."""
    from transformers import AutoModelForCausalLM

    if device_map is not None:
        dmap = device_map
    elif device_map_auto and torch.cuda.device_count() > 1:
        dmap = "auto"
    else:
        dmap = {"": "cuda:0"} if torch.cuda.is_available() else {"": "cpu"}

    load_kw = dict(
        torch_dtype=torch.bfloat16,
        device_map=dmap,
        trust_remote_code=trust_remote_code,
    )
    try:
        return AutoModelForCausalLM.from_pretrained(str(model_path), **load_kw).eval()
    except ValueError:
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText.from_pretrained(str(model_path), **load_kw).eval()


def load_weights_any(model_dir: Path) -> Dict[str, torch.Tensor]:
    """Load safetensors or PyTorch weights from a HuggingFace checkpoint directory."""
    sf = model_dir / "model.safetensors"
    if sf.exists():
        return load_file(str(sf))
    pt = model_dir / "pytorch_model.bin"
    if pt.exists():
        return torch.load(str(pt), map_location="cpu", weights_only=True)
    idx = model_dir / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
        out: Dict[str, torch.Tensor] = {}
        for fn in sorted(set(wm.values())):
            out.update(load_file(str(model_dir / fn)))
        return out
    raise FileNotFoundError(f"No supported weight files found in {model_dir}")


def inspect_model_meta(model_dir: Path) -> Tuple[int, int, int, str, str, Dict[str, str]]:
    """Inspect (hidden_size, num_layers, vocab_size, embed_key, lm_head_key, weight_map)."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    hidden_size = int(tc["hidden_size"])
    num_layers = int(tc["num_hidden_layers"])
    vocab_size_raw = tc.get("vocab_size") or cfg.get("vocab_size")

    idx_p = model_dir / "model.safetensors.index.json"
    if idx_p.exists():
        wmap = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
    else:
        with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            wmap = {k: "model.safetensors" for k in f.keys()}

    emb_key = next(
        k
        for k in (
            "model.language_model.embed_tokens.weight",
            "language_model.model.embed_tokens.weight",
            "model.embed_tokens.weight",
        )
        if k in wmap
    )
    if "lm_head.weight" in wmap:
        head_key = "lm_head.weight"
    elif "language_model.lm_head.weight" in wmap:
        head_key = "language_model.lm_head.weight"
    elif cfg.get("tie_word_embeddings", tc.get("tie_word_embeddings", True)):
        head_key = emb_key
    else:
        head_key = next(k for k in wmap if "lm_head" in k)

    if vocab_size_raw is None:
        with safe_open(str(model_dir / wmap[emb_key]), framework="pt", device="cpu") as f:
            vocab_size = int(f.get_slice(emb_key).get_shape()[0])
    else:
        vocab_size = int(vocab_size_raw)

    return hidden_size, num_layers, vocab_size, emb_key, head_key, wmap


def load_embed_and_head(
    model_dir: Path,
    ids: torch.Tensor,
    emb_key: str,
    head_key: str,
    wmap: Dict[str, str],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load selected rows of input embedding and lm_head matrices directly from safetensors."""
    with safe_open(str(model_dir / wmap[emb_key]), framework="pt", device="cpu") as f:
        E = f.get_tensor(emb_key)[ids].float()
    if head_key == emb_key:
        H = E.clone()
    else:
        with safe_open(str(model_dir / wmap[head_key]), framework="pt", device="cpu") as f:
            H = f.get_tensor(head_key)[ids].float()
    return E, H


def r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    p, t = pred.float(), target.float()
    ss_res = float(((p - t) ** 2).sum().item())
    ss_tot = float(((t - t.mean(dim=0, keepdim=True)) ** 2).sum().item())
    return (1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def linear_cka(X: torch.Tensor, Y: torch.Tensor, max_samples: int = 4096) -> float:
    n = min(X.shape[0], Y.shape[0])
    if n > max_samples:
        idx = torch.linspace(0, n - 1, steps=max_samples).long()
        X, Y = X[idx], Y[idx]
    Xc = X.float() - X.float().mean(dim=0, keepdim=True)
    Yc = Y.float() - Y.float().mean(dim=0, keepdim=True)
    Kx, Ky = Xc @ Xc.T, Yc @ Yc.T
    denom = float((Kx * Kx).sum().sqrt().item()) * float((Ky * Ky).sum().sqrt().item())
    return round(float((Kx * Ky).sum().item()) / denom, 6) if denom > 0 else 0.0


def fit_ridge_doc_cv(
    X: torch.Tensor,
    Y: torch.Tensor,
    doc_ids: Optional[torch.Tensor] = None,
    lambdas: Sequence[float] = LAMBDAS,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Closed-form chunked GPU ridge regression with document-level 80/20 CV and refit scaling."""
    dev = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    n, d_in = X.shape
    d_out = Y.shape[1]

    if doc_ids is not None:
        uniq = torch.unique(doc_ids).tolist()
        rng = random.Random(42)
        rng.shuffle(uniq)
        val_set = set(uniq[: max(1, int(len(uniq) * 0.2))])
        val_mask = torch.tensor([int(d) in val_set for d in doc_ids.tolist()], dtype=torch.bool)
        val_idx = val_mask.nonzero(as_tuple=False).squeeze(-1)
        tr_idx = (~val_mask).nonzero(as_tuple=False).squeeze(-1)
    else:
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(42))
        n_val = max(1, int(n * 0.2))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]

    chunk = 8192

    def accum(indices: torch.Tensor):
        XtX = torch.zeros((d_in, d_in), dtype=torch.float64, device=dev)
        XtY = torch.zeros((d_in, d_out), dtype=torch.float64, device=dev)
        for s in range(0, len(indices), chunk):
            ib = indices[s : s + chunk]
            xb = X[ib].to(dev, torch.float64)
            yb = Y[ib].to(dev, torch.float64)
            XtX.add_(xb.T @ xb)
            XtY.add_(xb.T @ yb)
        return XtX, XtY

    def eval_r2(indices: torch.Tensor, W_cpu: torch.Tensor) -> float:
        Wg = W_cpu.to(dev, torch.float32)
        ps, ts = [], []
        for s in range(0, len(indices), chunk):
            ib = indices[s : s + chunk]
            ps.append((X[ib].to(dev, torch.float32) @ Wg).cpu())
            ts.append(Y[ib].float())
        return r2_score(torch.cat(ps, 0), torch.cat(ts, 0))

    XtX_tr, XtY_tr = accum(tr_idx)
    orig = XtX_tr.diagonal().clone()
    best = None
    for lam in lambdas:
        XtX_tr.diagonal().copy_(orig + float(lam))
        try:
            W = torch.linalg.solve(XtX_tr, XtY_tr).float().cpu()
        except RuntimeError:
            W = torch.linalg.lstsq(XtX_tr, XtY_tr).solution.float().cpu()
        vr2 = eval_r2(val_idx, W)
        if best is None or vr2 > best["val_r2"]:
            best = {"lambda": float(lam), "val_r2": vr2, "W": W}

    tr_r2 = eval_r2(tr_idx, best["W"])
    del XtX_tr, XtY_tr, orig
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    scale_lam = float(n) / max(len(tr_idx), 1)
    lam_full = best["lambda"] * scale_lam
    XtX_all, XtY_all = accum(torch.arange(n))
    XtX_all.diagonal().add_(lam_full)
    try:
        W_full = torch.linalg.solve(XtX_all, XtY_all).float().cpu()
    except RuntimeError:
        W_full = torch.linalg.lstsq(XtX_all, XtY_all).solution.float().cpu()
    del XtX_all, XtY_all
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    metrics = {
        "n_total": int(n),
        "d_in": int(d_in),
        "d_out": int(d_out),
        "val_r2_ridge": round(best["val_r2"], 6),
        "train_r2_ridge": round(tr_r2, 6),
        "best_lambda_cv": best["lambda"],
        "refit_lambda": round(lam_full, 4),
        "cv_type": "doc_level" if doc_ids is not None else "row_level",
        "linear_cka": linear_cka(X, Y),
    }
    return W_full.contiguous(), metrics


def default_gamma(block_size: int) -> float:
    if block_size >= 14:
        return 7.0
    if block_size >= 9:
        return 5.0
    return 4.0


def build_dflash_yaml(
    *,
    run_id: str,
    target_model_path: Path,
    draft_config_path: Path,
    hidden_states_path: Path,
    output_dir: Path,
    cache_dir: Path,
    emb_key: str,
    head_key: str,
    chat_template: str,
    max_steps: int,
    draft_checkpoint_path: Optional[Path] = None,
    lr: float = 6e-4,
    max_length: int = 4096,
    num_anchors: int = 512,
    loss_type: str = "dpace",
    dpace_alpha: float = 0.5,
    gamma: float = 7.0,
    nproc: int = 2,
    micro_bs: int = 2,
    eff_bs: int = 32,
    seed: int = 42,
    master_port: int = 29891,
) -> dict:
    """Build a SpecForge training configuration dict for DFlash ShareDraft."""
    accum = max(1, eff_bs // max(1, nproc * micro_bs))
    model_cfg = {
        "target_model_path": str(target_model_path),
        "draft_model_config": str(draft_config_path),
        "target_backend": "sglang",
        "embedding_key": emb_key,
        "lm_head_key": head_key,
        "torch_dtype": "bfloat16",
        "load_target_embedding": True,
    }
    if draft_checkpoint_path is not None:
        model_cfg["draft_checkpoint_path"] = str(draft_checkpoint_path)

    train_cfg = {
        "strategy": "dflash",
        "num_epochs": 200,
        "max_steps": int(max_steps),
        "batch_size": int(micro_bs),
        "accumulation_steps": int(accum),
        "learning_rate": float(lr),
        "lr_scheduler": "cosine",
        "warmup_ratio": 0.04,
        "max_grad_norm": 1.0,
        "attention_backend": "flex_attention",
        "num_anchors": int(num_anchors),
        "loss_type": loss_type,
        "loss_decay_gamma": float(gamma),
        "objective_chunk_blocks": 32,
        "save_interval": max(100, int(max_steps) // 2),
        "max_checkpoints": 2,
        "log_interval": 20,
        "dist_timeout": 30,
        "seed": int(seed),
    }
    if loss_type == "dpace":
        train_cfg["dpace_alpha"] = float(dpace_alpha)

    return {
        "model": model_cfg,
        "data": {
            "hidden_states_path": str(hidden_states_path),
            "max_length": int(max_length),
            "chat_template": chat_template,
            "cache_dir": str(cache_dir),
        },
        "training": train_cfg,
        "tracking": {"report_to": "none"},
        "run_id": run_id,
        "output_dir": str(output_dir),
        "deployment": {
            "mode": "local_colocated",
            "trainer": {
                "nnodes": 1,
                "nproc_per_node": int(nproc),
                "master_port": int(master_port),
            },
        },
    }
