#!/usr/bin/env python3
"""Load canonical ShareDraft training presets from `configs/presets.yaml`
and keep cached SpecForge training YAMLs in sync with CLI overrides on resume.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

import yaml

DEFAULT_PRESETS_PATH = Path(__file__).resolve().parent.parent / "configs" / "presets.yaml"


def load_presets(presets_path: Path = DEFAULT_PRESETS_PATH) -> dict:
    return yaml.safe_load(presets_path.read_text(encoding="utf-8"))


def format_preset_shell_exports(family: str, preset_name: str, presets: dict) -> list[str]:
    family_presets = presets.get(family) or {}
    if preset_name not in family_presets:
        available = ", ".join(sorted(family_presets.keys()))
        raise KeyError(f"Unknown {family} preset {preset_name!r}. Available: {available}")

    entry = family_presets[preset_name]
    mapping = {
        "TAG": preset_name,
        "SRC_MODEL": entry.get("src_base"),
        "PROXY_SRC_MODEL": entry.get("proxy_src_base"),
        "SRC_DRAFT": entry.get("src_draft"),
        "SRC_LAYERS": entry.get("src_layers"),
        "TARGET_MODEL": entry.get("target_model"),
        "TARGET_LAYERS": entry.get("target_layers"),
        "CHAT_TEMPLATE": entry.get("chat_template"),
        "BLOCK_SIZE": entry.get("block_size"),
        "THINKING_MODE": entry.get("thinking_mode"),
        "LORA_RANK": entry.get("recommended_lora_rank"),
    }

    lines = []
    for env_key, value in mapping.items():
        if value is None:
            continue
        quoted = shlex.quote(str(value))
        lines.append(f'if [[ -z "${{{env_key}:-}}" ]]; then {env_key}={quoted}; fi')
    return lines


def sync_train_yaml(
    yaml_path: Path,
    *,
    max_steps: int,
    lr: float,
    nproc: int,
    micro_bs: int,
    eff_bs: int,
    master_port: int,
    loss_type: str = "",
    dpace_alpha: float | None = None,
) -> None:
    doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    training = doc.setdefault("training", {})
    training["max_steps"] = int(max_steps)
    training["save_interval"] = max(100, int(max_steps) // 2)
    training["learning_rate"] = float(lr)
    training["batch_size"] = int(micro_bs)
    training["accumulation_steps"] = max(1, int(eff_bs) // max(1, int(nproc) * int(micro_bs)))

    if loss_type:
        training["loss_type"] = loss_type
        if loss_type == "dpace" and dpace_alpha is not None:
            training["dpace_alpha"] = float(dpace_alpha)
        elif loss_type != "dpace":
            training.pop("dpace_alpha", None)

    trainer = doc.setdefault("deployment", {}).setdefault("trainer", {})
    trainer["nproc_per_node"] = int(nproc)
    trainer["master_port"] = int(master_port)
    yaml_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Inspect presets or sync cached SpecForge YAML overrides.")
    parser.add_argument("--presets-file", default=str(DEFAULT_PRESETS_PATH))
    parser.add_argument("--family", choices=["dflash", "eagle3", "dspark"], default="dflash")
    parser.add_argument("--preset", default="", help="Preset name under the selected family")
    parser.add_argument("--list", action="store_true", help="List all available presets")
    parser.add_argument("--shell", action="store_true", help="Print bash default assignments for eval")
    parser.add_argument("--sync-yaml", default="", help="Update a cached SpecForge YAML with current hyperparameters")
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--nproc", type=int, default=2)
    parser.add_argument("--micro-bs", type=int, default=2)
    parser.add_argument("--eff-bs", type=int, default=32)
    parser.add_argument("--master-port", type=int, default=29891)
    parser.add_argument("--loss-type", default="")
    parser.add_argument("--dpace-alpha", type=float, default=None)
    args = parser.parse_args()

    if args.sync_yaml:
        sync_train_yaml(
            Path(args.sync_yaml),
            max_steps=args.max_steps,
            lr=args.lr,
            nproc=args.nproc,
            micro_bs=args.micro_bs,
            eff_bs=args.eff_bs,
            master_port=args.master_port,
            loss_type=args.loss_type,
            dpace_alpha=args.dpace_alpha,
        )
        return

    presets = load_presets(Path(args.presets_file))
    if args.list or not args.preset:
        for family, entries in presets.items():
            print(f"[{family}]")
            for name, cfg in entries.items():
                src = cfg.get("src_draft", "")
                tgt = cfg.get("target_model", "")
                lora = f" (recommended LORA_RANK={cfg['recommended_lora_rank']})" if cfg.get("recommended_lora_rank") else ""
                print(f"  {name:<32s} {src} -> {tgt}{lora}")
        return

    try:
        lines = format_preset_shell_exports(args.family, args.preset, presets)
    except KeyError as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        sys.exit(1)

    if args.shell:
        print("\n".join(lines))
    else:
        print(yaml.safe_dump(presets[args.family][args.preset], sort_keys=False))


if __name__ == "__main__":
    main()
