#!/usr/bin/env python3
"""Validate a Hugging Face PEFT LoRA directory against Splash 1.9.1/1.9.2 rules.

Pure Python stdlib (parses safetensors header directly without external packages).
Fails non-zero if any key prefix, target module, config option, or tensor shape
would be rejected by Splash's LoraAdapter.cpp or components.py.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

QWEN4_ALLOWED_MODULES = {
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_b",
    "linear_attn.in_proj_a",
    "linear_attn.out_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
}

MUSE_ALLOWED_MODULES = {
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "self_attn.gate_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
}

LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)\.lora_(A|B)\.weight$")

FORBIDDEN_TRUE_FLAGS = (
    "use_dora",
    "fan_in_fan_out",
    "use_qalora",
    "use_bdlora",
    "lora_bias",
)


def read_safetensors_header(path: Path) -> dict:
    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"{path}: file shorter than 8 bytes")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        raw = f.read(header_len)
        if len(raw) != header_len:
            raise ValueError(f"{path}: truncated safetensors header")
        return json.loads(raw.decode("utf-8"))


def strip_splash_prefix(name: str) -> str:
    # Mirrors Splash LoraAdapter.cpp: optional base_model.model., then model.language_model. or model.
    if name.startswith("base_model.model."):
        name = name[len("base_model.model.") :]
    if name.startswith("model.language_model."):
        name = name[len("model.language_model.") :]
    elif name.startswith("model."):
        name = name[len("model.") :]
    return name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter_dir", type=Path)
    ap.add_argument("--arch", choices=("qwen4", "muse"), default="qwen4")
    ap.add_argument("--allow-lm-head", action="store_true")
    args = ap.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    cfg_path = args.adapter_dir / "adapter_config.json"
    st_path = args.adapter_dir / "adapter_model.safetensors"

    if not cfg_path.is_file():
        errors.append(f"missing {cfg_path}")
    if not st_path.is_file():
        errors.append(f"missing {st_path}")
    if errors:
        print(json.dumps({"status": "FAIL", "errors": errors}, indent=2))
        return 1

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("peft_type") != "LORA":
        errors.append(f"peft_type must be 'LORA', got {cfg.get('peft_type')!r}")

    rank = cfg.get("r")
    if not isinstance(rank, int) or rank <= 0:
        errors.append(f"invalid rank r={rank!r}")
    elif rank % 32 != 0:
        warnings.append(f"rank r={rank} is not a multiple of 32 (Splash will pad to multiple of 32)")

    bias = cfg.get("bias", "none")
    if bias not in (None, "none"):
        errors.append(f"unsupported bias={bias!r} (Splash requires 'none')")

    for flag in FORBIDDEN_TRUE_FLAGS:
        if cfg.get(flag):
            errors.append(f"unsupported Splash LoRA option {flag}={cfg.get(flag)!r}")

    for field in ("modules_to_save", "alora_invocation_tokens", "target_parameters"):
        val = cfg.get(field)
        if val:
            errors.append(f"unsupported Splash LoRA field {field}={val!r}")

    header = read_safetensors_header(st_path)
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    if not tensors:
        errors.append("adapter_model.safetensors contains no tensors")

    allowed = QWEN4_ALLOWED_MODULES if args.arch == "qwen4" else MUSE_ALLOWED_MODULES
    max_layers = 40 if args.arch == "qwen4" else 52

    pairs: dict[str, dict[str, list[int]]] = {}
    dtypes: set[str] = set()
    modules_seen: set[str] = set()

    for raw_key, meta in sorted(tensors.items()):
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        dtypes.add(str(dtype))
        if dtype not in ("BF16", "F16", "F32"):
            errors.append(f"unsupported tensor dtype {dtype} on {raw_key}")

        stripped = strip_splash_prefix(raw_key)
        if stripped in ("lm_head.lora_A.weight", "lm_head.lora_B.weight"):
            if not args.allow_lm_head:
                errors.append(f"lm_head adapter present ({raw_key}); keep frozen for DFlash2")
            side = "A" if ".lora_A." in stripped else "B"
            pairs.setdefault("lm_head", {})[side] = shape
            continue

        m = LAYER_RE.match(stripped)
        if not m:
            errors.append(f"key rejected by Splash LoraAdapter.cpp prefix/format rules: {raw_key!r} -> {stripped!r}")
            continue

        layer_idx = int(m.group(1))
        mod_name = m.group(2)
        side = m.group(3)

        if not (0 <= layer_idx < max_layers):
            errors.append(f"layer index out of range ({layer_idx}) on {raw_key}")
        if mod_name not in allowed:
            errors.append(f"module {mod_name!r} not in Splash {args.arch} allowlist ({raw_key})")
        else:
            modules_seen.add(mod_name)
            if args.arch == "muse" and mod_name.startswith("mlp."):
                warnings.append(f"Muse FFN module {mod_name} requires --disable-ane in Splash")

        pairs.setdefault(f"layers.{layer_idx}.{mod_name}", {})[side] = shape

    for mod_key, sides in sorted(pairs.items()):
        if set(sides.keys()) != {"A", "B"}:
            errors.append(f"incomplete A/B LoRA pair on {mod_key}: {list(sides.keys())}")
            continue
        shape_a, shape_b = sides["A"], sides["B"]
        if len(shape_a) != 2 or len(shape_b) != 2 or shape_a[0] != shape_b[1]:
            errors.append(f"incompatible LoRA shapes on {mod_key}: A={shape_a}, B={shape_b}")

    size_mb = round(st_path.stat().st_size / (1024 * 1024), 2)
    result = {
        "status": "PASS" if not errors else "FAIL",
        "arch": args.arch,
        "adapter_dir": str(args.adapter_dir),
        "safetensors_mb": size_mb,
        "rank": rank,
        "lora_alpha": cfg.get("lora_alpha"),
        "tensor_count": len(tensors),
        "module_pair_count": len(pairs),
        "dtypes": sorted(dtypes),
        "modules_seen": sorted(modules_seen),
        "warnings": warnings,
        "errors": errors,
    }
    print(json.dumps(result, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
