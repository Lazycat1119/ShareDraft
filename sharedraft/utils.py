"""Core utilities for ShareDraft: model inspection, ridge CV alignment, and config builders."""

from __future__ import annotations

import gc
import json
import random
from pathlib import Path
from typing import Callable, Dict, NamedTuple, Optional, Sequence, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file

RIDGE_LAMBDAS = (1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7)
LAMBDAS = RIDGE_LAMBDAS


def resolve_model_dir(model_path: str | Path) -> Path:
    """Return a local model directory, downloading from HuggingFace Hub if given a repo ID."""
    path = Path(model_path)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(model_path)))


class ModelMeta(NamedTuple):
    hidden_size: int
    num_layers: int
    vocab_size: int
    embed_key: str
    lm_head_key: str
    weight_map: Dict[str, str]


def get_backbone(model: torch.nn.Module) -> torch.nn.Module:
    """Resolve the underlying transformer layer stack across CausalLM and VLM wrappers."""
    current = model
    for _ in range(5):
        if hasattr(current, "layers"):
            return current
        if hasattr(current, "language_model"):
            current = current.language_model
            continue
        if hasattr(current, "model"):
            current = current.model
            continue
        break
    return current


def register_layer_hooks(
    layers: torch.nn.ModuleList,
    layer_ids: Sequence[int],
    storage: Dict[int, torch.Tensor],
    transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> list:
    """Attach forward hooks that copy selected layer outputs to CPU."""
    handles = []
    for layer_id in layer_ids:
        def _make_hook(target_layer_id: int):
            def _hook(_module, _inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                hidden = hidden.detach().cpu()
                if transform is not None:
                    hidden = transform(hidden)
                storage[target_layer_id] = hidden

            return _hook

        handles.append(layers[layer_id].register_forward_hook(_make_hook(layer_id)))
    return handles


def collect_layer_hidden_states(
    model_path: Path,
    prompts: Sequence[str],
    layer_ids: Sequence[int],
    max_len: int = 512,
    device_map_auto: bool = False,
) -> torch.Tensor:
    """Collect subsampled concatenated hidden states from specified transformer layers."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    model = load_hf_model(model_path, device_map_auto=device_map_auto)
    backbone = get_backbone(model)
    input_device = next(backbone.parameters()).device

    captured: Dict[int, torch.Tensor] = {}
    handles = register_layer_hooks(backbone.layers, layer_ids, captured)

    features = []
    try:
        with torch.no_grad():
            for text in prompts:
                token_ids = tokenizer.encode(text, add_special_tokens=True)[:max_len]
                if len(token_ids) < 8:
                    continue
                captured.clear()
                backbone(
                    input_ids=torch.tensor([token_ids], dtype=torch.long, device=input_device),
                    output_hidden_states=False,
                    use_cache=False,
                )
                concat_hidden = torch.cat([captured[lid][0] for lid in layer_ids], dim=-1).float()
                stride = max(1, concat_hidden.shape[0] // 64)
                features.append(concat_hidden[::stride])
    finally:
        for handle in handles:
            handle.remove()

    del model, backbone
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.cat(features, dim=0)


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
        resolved_device_map = device_map
    elif device_map_auto and torch.cuda.device_count() > 1:
        resolved_device_map = "auto"
    else:
        resolved_device_map = {"": "cuda:0"} if torch.cuda.is_available() else {"": "cpu"}

    load_kwargs = {
        "torch_dtype": torch.bfloat16,
        "device_map": resolved_device_map,
        "trust_remote_code": trust_remote_code,
    }
    try:
        return AutoModelForCausalLM.from_pretrained(str(model_path), **load_kwargs).eval()
    except ValueError:
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText.from_pretrained(str(model_path), **load_kwargs).eval()


def load_weights_any(model_dir: Path) -> Dict[str, torch.Tensor]:
    """Load safetensors or PyTorch weights from a HuggingFace checkpoint directory."""
    safetensors_path = model_dir / "model.safetensors"
    if safetensors_path.exists():
        return load_file(str(safetensors_path))

    pytorch_path = model_dir / "pytorch_model.bin"
    if pytorch_path.exists():
        return torch.load(str(pytorch_path), map_location="cpu", weights_only=True)

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        weights: Dict[str, torch.Tensor] = {}
        for shard_name in sorted(set(weight_map.values())):
            weights.update(load_file(str(model_dir / shard_name)))
        return weights

    raise FileNotFoundError(f"No supported weight files found in {model_dir}")


def inspect_model_meta(model_dir: Path) -> ModelMeta:
    """Inspect model dimensions, embedding/lm_head keys, and safetensors weight map."""
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_config = config.get("text_config", config)
    hidden_size = int(text_config["hidden_size"])
    num_layers = int(text_config["num_hidden_layers"])
    vocab_size_raw = text_config.get("vocab_size") or config.get("vocab_size")

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as reader:
            weight_map = {key: "model.safetensors" for key in reader.keys()}

    embed_candidates = (
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "model.embed_tokens.weight",
    )
    embed_key = next(key for key in embed_candidates if key in weight_map)

    if "lm_head.weight" in weight_map:
        lm_head_key = "lm_head.weight"
    elif "language_model.lm_head.weight" in weight_map:
        lm_head_key = "language_model.lm_head.weight"
    elif config.get("tie_word_embeddings", text_config.get("tie_word_embeddings", True)):
        lm_head_key = embed_key
    else:
        lm_head_key = next(key for key in weight_map if "lm_head" in key)

    if vocab_size_raw is None:
        with safe_open(str(model_dir / weight_map[embed_key]), framework="pt", device="cpu") as reader:
            vocab_size = int(reader.get_slice(embed_key).get_shape()[0])
    else:
        vocab_size = int(vocab_size_raw)

    return ModelMeta(
        hidden_size=hidden_size,
        num_layers=num_layers,
        vocab_size=vocab_size,
        embed_key=embed_key,
        lm_head_key=lm_head_key,
        weight_map=weight_map,
    )


def load_embed_and_head(
    model_dir: Path,
    ids: torch.Tensor,
    emb_key: str,
    head_key: str,
    wmap: Dict[str, str],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load selected rows of input embedding and lm_head matrices directly from safetensors."""
    with safe_open(str(model_dir / wmap[emb_key]), framework="pt", device="cpu") as reader:
        embed_rows = reader.get_tensor(emb_key)[ids].float()

    if head_key == emb_key:
        head_rows = embed_rows.clone()
    else:
        with safe_open(str(model_dir / wmap[head_key]), framework="pt", device="cpu") as reader:
            head_rows = reader.get_tensor(head_key)[ids].float()

    return embed_rows, head_rows


def r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred_f32 = pred.float()
    target_f32 = target.float()
    ss_res = float(((pred_f32 - target_f32) ** 2).sum().item())
    ss_tot = float(((target_f32 - target_f32.mean(dim=0, keepdim=True)) ** 2).sum().item())
    return (1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def linear_cka(X: torch.Tensor, Y: torch.Tensor, max_samples: int = 4096) -> float:
    num_samples = min(X.shape[0], Y.shape[0])
    if num_samples > max_samples:
        sample_idx = torch.linspace(0, num_samples - 1, steps=max_samples).long()
        X, Y = X[sample_idx], Y[sample_idx]
    x_centered = X.float() - X.float().mean(dim=0, keepdim=True)
    y_centered = Y.float() - Y.float().mean(dim=0, keepdim=True)
    gram_x = x_centered @ x_centered.T
    gram_y = y_centered @ y_centered.T
    denom = float((gram_x * gram_x).sum().sqrt().item()) * float((gram_y * gram_y).sum().sqrt().item())
    return round(float((gram_x * gram_y).sum().item()) / denom, 6) if denom > 0 else 0.0


def fit_ridge_doc_cv(
    X: torch.Tensor,
    Y: torch.Tensor,
    doc_ids: Optional[torch.Tensor] = None,
    lambdas: Sequence[float] = RIDGE_LAMBDAS,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Closed-form chunked GPU ridge regression with document-level 80/20 CV and refit scaling."""
    compute_device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_samples, in_dim = X.shape
    out_dim = Y.shape[1]

    if doc_ids is not None:
        unique_docs = torch.unique(doc_ids).tolist()
        rng = random.Random(42)
        rng.shuffle(unique_docs)
        val_docs = set(unique_docs[: max(1, int(len(unique_docs) * 0.2))])
        val_mask = torch.tensor([int(doc_id) in val_docs for doc_id in doc_ids.tolist()], dtype=torch.bool)
        val_indices = val_mask.nonzero(as_tuple=False).squeeze(-1)
        train_indices = (~val_mask).nonzero(as_tuple=False).squeeze(-1)
    else:
        perm = torch.randperm(num_samples, generator=torch.Generator().manual_seed(42))
        num_val = max(1, int(num_samples * 0.2))
        val_indices, train_indices = perm[:num_val], perm[num_val:]

    chunk_size = 8192

    def _accumulate_normal_equations(indices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xtx = torch.zeros((in_dim, in_dim), dtype=torch.float64, device=compute_device)
        xty = torch.zeros((in_dim, out_dim), dtype=torch.float64, device=compute_device)
        for start in range(0, len(indices), chunk_size):
            batch_idx = indices[start : start + chunk_size]
            x_batch = X[batch_idx].to(compute_device, torch.float64)
            y_batch = Y[batch_idx].to(compute_device, torch.float64)
            xtx.add_(x_batch.T @ x_batch)
            xty.add_(x_batch.T @ y_batch)
        return xtx, xty

    def _evaluate_r2(indices: torch.Tensor, weights_cpu: torch.Tensor) -> float:
        weights_dev = weights_cpu.to(compute_device, torch.float32)
        preds, targets = [], []
        for start in range(0, len(indices), chunk_size):
            batch_idx = indices[start : start + chunk_size]
            preds.append((X[batch_idx].to(compute_device, torch.float32) @ weights_dev).cpu())
            targets.append(Y[batch_idx].float())
        return r2_score(torch.cat(preds, dim=0), torch.cat(targets, dim=0))

    xtx_train, xty_train = _accumulate_normal_equations(train_indices)
    base_diag = xtx_train.diagonal().clone()
    best = None
    for reg in lambdas:
        xtx_train.diagonal().copy_(base_diag + float(reg))
        try:
            weights = torch.linalg.solve(xtx_train, xty_train).float().cpu()
        except RuntimeError:
            weights = torch.linalg.lstsq(xtx_train, xty_train).solution.float().cpu()
        val_r2 = _evaluate_r2(val_indices, weights)
        if best is None or val_r2 > best["val_r2"]:
            best = {"lambda": float(reg), "val_r2": val_r2, "weights": weights}

    train_r2 = _evaluate_r2(train_indices, best["weights"])
    del xtx_train, xty_train, base_diag
    if compute_device.type == "cuda":
        torch.cuda.empty_cache()

    lambda_scale = float(num_samples) / max(len(train_indices), 1)
    refit_lambda = best["lambda"] * lambda_scale
    xtx_all, xty_all = _accumulate_normal_equations(torch.arange(num_samples))
    xtx_all.diagonal().add_(refit_lambda)
    try:
        weights_full = torch.linalg.solve(xtx_all, xty_all).float().cpu()
    except RuntimeError:
        weights_full = torch.linalg.lstsq(xtx_all, xty_all).solution.float().cpu()
    del xtx_all, xty_all
    if compute_device.type == "cuda":
        torch.cuda.empty_cache()

    metrics = {
        "n_total": int(num_samples),
        "d_in": int(in_dim),
        "d_out": int(out_dim),
        "val_r2_ridge": round(best["val_r2"], 6),
        "train_r2_ridge": round(train_r2, 6),
        "best_lambda_cv": best["lambda"],
        "refit_lambda": round(refit_lambda, 4),
        "cv_type": "doc_level" if doc_ids is not None else "row_level",
        "linear_cka": linear_cka(X, Y),
    }
    return weights_full.contiguous(), metrics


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
    accum_steps = max(1, eff_bs // max(1, nproc * micro_bs))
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
        "accumulation_steps": int(accum_steps),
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
