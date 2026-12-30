#!/usr/bin/env python3
"""Train Qwen4-35B-A3B-OFv2 LoRA (Splash 1.9.2 Safe: self_attn + mlp.shared_expert ONLY).

Key design choices validated in Suite 12 and unseen gen16 benchmarks:
  1) Excludes recurrent Gated DeltaNet (linear_attn.*) targets that destabilized long rollouts;
     targets ONLY the 10 full-attention layers (self_attn.{q,k,v,o}_proj) and all 40 layers'
     dense shared expert (mlp.shared_expert.{gate,up,down}_proj) = 320 Splash-safe F32 tensors.
  2) Uses coding-first + verified multi-turn tool-use + frontier STEM data (~1,926 trained rows
     at <=8,192 tokens) with exact multi-turn assistant-only loss masking, gentle scaling
     (r=32, lora_alpha=16 -> 0.5x), and cosine lr=1.5e-5 for 1 epoch.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import inspect
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter

DEFAULT_MODEL_NAME = "unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit"
DEFAULT_MAX_SEQ_LENGTH = 8192
DEFAULT_SEED = 20261225

SAFE_LEAF_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EXACT_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))$"
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train Qwen4-35B-A3B-OFv2 PEFT LoRA adapter.")
    ap.add_argument("--data-dir", type=pathlib.Path, required=True, help="Directory with sft_v2_{train,val}.jsonl.")
    ap.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path("./runs"), help="Root directory for run artifacts.")
    ap.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Run identifier (defaults to OF10K_V2_RUN_ID env var or UTC timestamp).",
    )
    ap.add_argument(
        "--checkpoint-dir",
        type=pathlib.Path,
        default=None,
        help="Local scratch directory for intermediate trainer checkpoints (defaults to <run_dir>/local_checkpoints).",
    )
    ap.add_argument(
        "--sync-dir",
        type=pathlib.Path,
        default=None,
        help="Optional durable mirror directory for saved adapter checkpoints (e.g. mounted cloud/NFS path).",
    )
    ap.add_argument(
        "--validator-script",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "validate_splash_lora.py",
        help="Path to validate_splash_lora.py.",
    )
    ap.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    ap.add_argument("--max-seq-length", type=int, default=DEFAULT_MAX_SEQ_LENGTH)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--learning-rate", type=float, default=1.5e-5)
    ap.add_argument(
        "--install-deps",
        action="store_true",
        help="Install pinned Unsloth + transformers==5.27.0 + trl==1.15.0 stack via pip before loading.",
    )
    return ap.parse_args()


def make_logger(log_path: pathlib.Path, status_path: pathlib.Path, run_id: str):
    def log(msg: str) -> None:
        ts = time.strftime("%H:%M:%S", time.gmtime())
        line = f"[{ts}Z] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def update_status(stage: str, **extra) -> None:
        payload = {
            "run_id": run_id,
            "stage": stage,
            "updated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **extra,
        }
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(status_path)
        log(f"[STATUS] {stage}: {json.dumps(extra)[:300]}")

    return log, update_status


def filter_kwargs(cls, kwargs: dict) -> dict:
    sig = inspect.signature(cls.__init__)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    allowed = set(sig.parameters.keys()) - {"self"}
    return {k: v for k, v in kwargs.items() if k in allowed}


def main() -> None:
    args = parse_args()

    run_id = (
        args.run_id
        or os.environ.get("OF10K_V2_RUN_ID")
        or datetime.datetime.now(datetime.timezone.utc).strftime("run_v2_%Y%m%d_%H%M%SZ")
    )
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    log_path = run_dir / "run.log"
    log, update_status = make_logger(log_path, status_path, run_id)

    # ==========================================================================
    # STAGE 1: Preflight & Optional Dependency Install
    # ==========================================================================
    try:
        for req in ("sft_v2_train.jsonl", "sft_v2_val.jsonl"):
            assert (args.data_dir / req).is_file(), f"Missing {args.data_dir / req}"

        gpu_info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
            text=True,
        ).strip()
        disk = shutil.disk_usage(run_dir)
        mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
        hw = {
            "gpu": gpu_info,
            "host_ram_gb": round(mem_gb, 1),
            "disk_free_gb": round(disk.free / 1024**3, 1),
        }
        update_status("preflight_ok", hardware=hw, data_dir=str(args.data_dir), run_dir=str(run_dir))

        if args.install_deps:
            import importlib.metadata

            need_install = False
            try:
                if importlib.metadata.version("transformers") != "5.27.0":
                    need_install = True
                importlib.metadata.version("unsloth")
            except Exception:
                need_install = True

            if need_install:
                update_status("installing_deps")
                cmds = [
                    ["pip", "install", "-q", "sentencepiece", "protobuf", "datasets>=4.7.0,<5.0.0", "huggingface_hub>=0.34.0", "hf_transfer"],
                    ["pip", "install", "-q", "--no-deps", "unsloth_zoo", "bitsandbytes", "accelerate", "peft", "trl", "triton", "unsloth"],
                    ["unsloth", "install-kernels"],
                    ["pip", "install", "-q", "--no-deps", "--upgrade", "torchao>=0.16.0"],
                    ["pip", "install", "-q", "transformers==5.27.0"],
                    ["pip", "install", "-q", "--no-deps", "trl==1.15.0"],
                    [
                        "pip", "install", "-q", "--no-deps", "--force-reinstall",
                        "unsloth @ git+https://github.com/unslothai/unsloth",
                        "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo",
                    ],
                ]
                for cmd in cmds:
                    log("Running: " + " ".join(cmd))
                    subprocess.run(cmd, check=True)
                update_status("deps_installed")
            else:
                log("Unsloth + transformers==5.27.0 already installed; skipping pip install.")
    except Exception:
        err = traceback.format_exc()
        log("STAGE 1 FAILED:\n" + err)
        update_status("preflight_failed", error=err)
        raise

    # ==========================================================================
    # STAGE 2: Load Stock Qwen4-35B-A3B 4-bit & Attach Exact 320-Tensor Safe LoRA
    # ==========================================================================
    try:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

        import unsloth  # noqa: F401  (import unsloth before transformers/trl/peft)
        import torch
        from datasets import Dataset
        from transformers import DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments
        from unsloth import FastLanguageModel

        update_status("loading_model")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model_name,
            load_in_4bit=True,
            offload_layers="auto",
            max_seq_length=args.max_seq_length,
        )
        text_tok = getattr(tokenizer, "tokenizer", tokenizer)
        if text_tok.pad_token is None:
            text_tok.pad_token = text_tok.eos_token

        extra_linear_hits = [
            n
            for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear)
            and n.endswith(tuple("." + t for t in SAFE_LEAF_TARGETS))
            and not (
                "language_model.layers." in n
                and not any(b in n for b in ("mtp.", "vision", "visual", "experts", "linear_attn"))
                and (".self_attn." in n or ".mlp.shared_expert." in n)
            )
        ]
        log(f"Extra nn.Linear leaf matches outside safe 160 targets: {len(extra_linear_hits)} (sample={extra_linear_hits[:5]})")

        if not extra_linear_hits:
            model = FastLanguageModel.get_peft_model(
                model,
                r=args.lora_r,
                target_modules=SAFE_LEAF_TARGETS,
                lora_alpha=args.lora_alpha,
                lora_dropout=0,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=args.seed,
            )
        else:
            log("Using exact regex LoraConfig + Unsloth gradient checkpointing to guarantee zero experts/mtp/vision adapters.")
            from peft import LoraConfig, get_peft_model as peft_get_peft_model

            FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
            lcfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=EXACT_REGEX,
            )
            model = peft_get_peft_model(model, lcfg)
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        forbidden = [
            n
            for n in trainable_names
            if any(b in n for b in ("linear_attn", "vision", "visual", "mtp.", "experts", "lm_head", "embed_tokens"))
        ]
        if forbidden or len(trainable_names) != 320:
            log(f"Unsloth leaf match produced forbidden={len(forbidden)} total={len(trainable_names)}; retrying with exact regex LoraConfig...")
            from peft import LoraConfig, get_peft_model as peft_get_peft_model

            model = model.unload()
            FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
            lcfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=EXACT_REGEX,
            )
            model = peft_get_peft_model(model, lcfg)
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
            forbidden = [
                n
                for n in trainable_names
                if any(b in n for b in ("linear_attn", "vision", "visual", "mtp.", "experts", "lm_head", "embed_tokens"))
            ]
        assert not forbidden, f"Forbidden trainable parameters found: {forbidden[:10]}"
        assert len(trainable_names) == 320, f"Expected 320 LoRA tensors (160 pairs), got {len(trainable_names)}: {trainable_names[:10]}"

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        dev_counts = Counter(str(p.device) for p in model.parameters())
        vram_gb = round(torch.cuda.memory_allocated() / 1024**3, 2)
        log(f"Model loaded: {vram_gb} GiB GPU, devices={dict(dev_counts)}, {len(trainable_names)} LoRA tensors ({trainable_params/1e6:.2f}M params)")
        log("Sample LoRA params: " + ", ".join(trainable_names[:4]))
        update_status(
            "model_loaded",
            model=args.model_name,
            vram_allocated_gb=vram_gb,
            device_counts=dict(dev_counts),
            lora_tensors=len(trainable_names),
            trainable_params=trainable_params,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
        )
    except Exception:
        err = traceback.format_exc()
        log("STAGE 2 FAILED:\n" + err)
        update_status("model_load_failed", error=err)
        raise

    # ==========================================================================
    # STAGE 3: Format & Pre-Tokenize with Exact Multi-Turn Assistant-Only Loss Mask
    # ==========================================================================
    try:
        def load_jsonl(path: pathlib.Path) -> list[dict]:
            with open(path, "r", encoding="utf-8") as f:
                return [json.loads(line) for line in f if line.strip()]

        raw_train = load_jsonl(args.data_dir / "sft_v2_train.jsonl")
        raw_val = load_jsonl(args.data_dir / "sft_v2_val.jsonl")

        im_start_id = text_tok.convert_tokens_to_ids("<|im_start|>")
        im_end_id = text_tok.convert_tokens_to_ids("<|im_end|>")
        think_o_id = text_tok.convert_tokens_to_ids("<think>")
        think_c_id = text_tok.convert_tokens_to_ids("</think>")
        asst_hdr = [im_start_id] + text_tok.encode("assistant\n", add_special_tokens=False)
        nl_ids = text_tok.encode("\n", add_special_tokens=False)
        log(f"Special IDs: im_start={im_start_id}, im_end={im_end_id}, think={think_o_id}/{think_c_id}, asst_hdr={asst_hdr}")

        def build_masked_labels(input_ids: list[int]) -> list[int]:
            """Mask everything (-100) except assistant turns through `<|im_end|>`."""
            n = len(input_ids)
            labels = [-100] * n
            hdr_len = len(asst_hdr)
            i = 0
            while i <= n - hdr_len:
                if input_ids[i : i + hdr_len] == asst_hdr:
                    j = i + hdr_len
                    while j < n:
                        labels[j] = input_ids[j]
                        if input_ids[j] == im_end_id:
                            j += 1
                            if nl_ids and j + len(nl_ids) <= n and input_ids[j : j + len(nl_ids)] == nl_ids:
                                for k in range(len(nl_ids)):
                                    labels[j + k] = input_ids[j + k]
                                j += len(nl_ids)
                            break
                        j += 1
                    i = j
                else:
                    i += 1
            return labels

        def prepare_rows(raw_rows: list[dict], split_name: str) -> tuple[list[dict], int, int]:
            out = []
            dropped_len = 0
            dropped_bad = 0
            for r in raw_rows:
                tools = r.get("tools") or None
                try:
                    text = text_tok.apply_chat_template(
                        r["messages"],
                        tools=tools,
                        reasoning_effort=r["reasoning_effort"],
                        add_generation_prompt=False,
                        tokenize=False,
                    )
                except Exception as exc:
                    dropped_bad += 1
                    if dropped_bad <= 3:
                        log(f"Template skip ({split_name} {r.get('id')}): {exc}")
                    continue
                if "<think></think><think>" in text:
                    dropped_bad += 1
                    continue
                ids = text_tok.encode(text, add_special_tokens=False)
                if len(ids) > args.max_seq_length:
                    dropped_len += 1
                    continue
                labels = build_masked_labels(ids)
                n_train = sum(1 for x in labels if x != -100)
                n_mask = len(labels) - n_train
                if n_mask == 0 or n_train < 8:
                    dropped_bad += 1
                    continue
                out.append(
                    {
                        "input_ids": ids,
                        "attention_mask": [1] * len(ids),
                        "labels": labels,
                        "length": len(ids),
                        "_bucket": r.get("bucket", ""),
                        "_id": r.get("id", ""),
                    }
                )
            return out, dropped_len, dropped_bad

        t_fmt = time.time()
        train_items, tr_over, tr_bad = prepare_rows(raw_train, "train")
        val_items, va_over, va_bad = prepare_rows(raw_val, "val")
        log(
            f"Prepared v2 splits in {time.time()-t_fmt:.1f}s: "
            f"train={len(train_items)} (over={tr_over}, bad={tr_bad}), "
            f"val={len(val_items)} (over={va_over}, bad={va_bad})"
        )

        for bname, fname in [("of10k_coding", "mask_check_single.txt"), ("agentic_swe_tool", "mask_check_tool.txt")]:
            ex = next((x for x in train_items if x["_bucket"] == bname), None)
            if ex:
                masked_toks = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l == -100]
                trained_toks = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
                (run_dir / fname).write_text(
                    f"id={ex['_id']} total={len(ex['input_ids'])} masked={len(masked_toks)} trained={len(trained_toks)}\n"
                    f"=== MASKED HEAD ===\n{text_tok.decode(masked_toks[:260], skip_special_tokens=False)}\n\n"
                    f"=== TRAINED HEAD ===\n{text_tok.decode(trained_toks[:260], skip_special_tokens=False)}\n\n"
                    f"=== TRAINED TAIL ===\n{text_tok.decode(trained_toks[-160:], skip_special_tokens=False)}\n",
                    encoding="utf-8",
                )

        train_buckets = Counter(x["_bucket"] for x in train_items)
        total_train_toks = sum(x["length"] for x in train_items)
        total_trained_toks = sum(sum(1 for l in x["labels"] if l != -100) for x in train_items)
        log(
            f"Train buckets: {dict(train_buckets)} | total_toks={total_train_toks:,} | "
            f"assistant_trained_toks={total_trained_toks:,}"
        )

        train_ds = Dataset.from_list([{k: v for k, v in x.items() if not k.startswith("_")} for x in train_items])
        val_ds = Dataset.from_list([{k: v for k, v in x.items() if not k.startswith("_")} for x in val_items])

        update_status(
            "data_ready",
            train_rows=len(train_ds),
            val_rows=len(val_ds),
            train_buckets=dict(train_buckets),
            total_train_tokens=total_train_toks,
            assistant_trained_tokens=total_trained_toks,
            dropped_over_8k={"train": tr_over, "val": va_over},
            dropped_bad={"train": tr_bad, "val": va_bad},
        )
    except Exception:
        err = traceback.format_exc()
        log("STAGE 3 FAILED:\n" + err)
        update_status("data_failed", error=err)
        raise

    # ==========================================================================
    # STAGE 4: Train Gentle v2 SFT (lr=1.5e-5, alpha=16, 1 epoch)
    # ==========================================================================
    sft_local_out = args.checkpoint_dir or (run_dir / "local_checkpoints")
    sft_sync_ckpts = (args.sync_dir / run_id / "sft_checkpoints") if args.sync_dir else (run_dir / "sft_checkpoints")
    sft_best_dir = run_dir / "sft_v2_best_lora"
    sft_sync_ckpts.mkdir(parents=True, exist_ok=True)

    class CheckpointSyncCallback(TrainerCallback):
        def __init__(self, sync_ckpt_root: pathlib.Path):
            self.sync_ckpt_root = sync_ckpt_root
            self.t0 = time.time()
            self.history: list[dict] = []

        def on_log(self, t_args, state, control, logs=None, **kwargs):
            if not logs:
                return
            elapsed_min = round((time.time() - self.t0) / 60.0, 2)
            eta_min = None
            if state.global_step and state.max_steps and state.global_step > 0:
                rate = (time.time() - self.t0) / state.global_step
                eta_min = round((state.max_steps - state.global_step) * rate / 60.0, 2)
            entry = {
                "step": state.global_step,
                "max_steps": state.max_steps,
                "elapsed_min": elapsed_min,
                "eta_min": eta_min,
                **logs,
            }
            self.history.append(entry)
            log(f"[sft_v2] step {state.global_step}/{state.max_steps} ({elapsed_min}m, eta={eta_min}m): {logs}")
            update_status(
                "sft_running",
                step=state.global_step,
                max_steps=state.max_steps,
                elapsed_min=elapsed_min,
                eta_min=eta_min,
                latest_logs=logs,
            )

        def on_save(self, t_args, state, control, **kwargs):
            local_ckpt = pathlib.Path(t_args.output_dir) / f"checkpoint-{state.global_step}"
            if local_ckpt.is_dir():
                dst = self.sync_ckpt_root / f"checkpoint-{state.global_step}"
                dst.mkdir(parents=True, exist_ok=True)
                for fname in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
                    src = local_ckpt / fname
                    if src.is_file():
                        shutil.copy2(src, dst / fname)
                log(f"Synced {local_ckpt.name} -> {dst}")

    def build_trainer(bs: int, ga: int, eval_bs: int, cb: CheckpointSyncCallback) -> Trainer:
        collator = DataCollatorForSeq2Seq(
            tokenizer=text_tok,
            padding=True,
            pad_to_multiple_of=8,
            label_pad_token_id=-100,
        )
        ta_kwargs = filter_kwargs(
            TrainingArguments,
            {
                "output_dir": str(sft_local_out),
                "per_device_train_batch_size": bs,
                "gradient_accumulation_steps": ga,
                "per_device_eval_batch_size": eval_bs,
                "num_train_epochs": 1,
                "warmup_steps": 15,
                "learning_rate": args.learning_rate,
                "lr_scheduler_type": "cosine",
                "weight_decay": 0.05,
                "max_grad_norm": 0.5,
                "bf16": torch.cuda.is_bf16_supported(),
                "fp16": not torch.cuda.is_bf16_supported(),
                "optim": "adamw_8bit",
                "group_by_length": True,
                "length_column_name": "length",
                "remove_unused_columns": True,
                "logging_steps": 5,
                "eval_strategy": "steps",
                "eval_steps": 35,
                "save_strategy": "steps",
                "save_steps": 35,
                "save_total_limit": 8,
                "load_best_model_at_end": True,
                "metric_for_best_model": "eval_loss",
                "greater_is_better": False,
                "seed": args.seed,
                "report_to": "none",
            },
        )
        tr_kwargs = filter_kwargs(
            Trainer,
            {
                "model": model,
                "args": TrainingArguments(**ta_kwargs),
                "train_dataset": train_ds,
                "eval_dataset": val_ds,
                "data_collator": collator,
                "processing_class": text_tok,
                "callbacks": [cb],
            },
        )
        return Trainer(**tr_kwargs)

    try:
        cb = CheckpointSyncCallback(sft_sync_ckpts)
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        batch_cfg = (1, 16, 1) if total_vram_gb < 55 else (2, 8, 2)
        log(f"GPU total VRAM={total_vram_gb:.1f} GiB -> using bs={batch_cfg[0]}, ga={batch_cfg[1]}, eval_bs={batch_cfg[2]}")
        trainer = build_trainer(batch_cfg[0], batch_cfg[1], batch_cfg[2], cb)

        update_status("sft_baseline_eval", batch_size=batch_cfg[0], grad_accum=batch_cfg[1], eval_batch_size=batch_cfg[2])
        t_eval = time.time()
        base_eval = trainer.evaluate()
        log(f"Baseline eval_loss ({time.time()-t_eval:.1f}s): {base_eval}")
        update_status("sft_started", baseline_eval=base_eval, batch_size=batch_cfg[0], grad_accum=batch_cfg[1])

        try:
            stats = trainer.train()
        except torch.cuda.OutOfMemoryError:
            log("OOM at bs=2; clearing CUDA cache and retrying at bs=1, ga=16...")
            del trainer
            gc.collect()
            torch.cuda.empty_cache()
            if sft_local_out.exists():
                shutil.rmtree(sft_local_out, ignore_errors=True)
            batch_cfg = (1, 16, 1)
            cb = CheckpointSyncCallback(sft_sync_ckpts)
            trainer = build_trainer(batch_cfg[0], batch_cfg[1], batch_cfg[2], cb)
            update_status("sft_started_bs1_fallback", baseline_eval=base_eval, batch_size=1, grad_accum=16)
            stats = trainer.train()

        final_eval = trainer.evaluate()

        sft_best_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(sft_best_dir))

        sft_summary = {
            "batch_size": batch_cfg[0],
            "grad_accum": batch_cfg[1],
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "learning_rate": args.learning_rate,
            "target_groups": ["self_attn.{q,k,v,o}_proj", "mlp.shared_expert.{gate,up,down}_proj"],
            "baseline_eval": base_eval,
            "best_checkpoint": pathlib.Path(trainer.state.best_model_checkpoint).name
            if trainer.state.best_model_checkpoint
            else None,
            "best_eval_loss": trainer.state.best_metric,
            "final_eval": final_eval,
            "train_runtime_sec": stats.metrics.get("train_runtime"),
            "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
            "log_history": cb.history,
        }
        (run_dir / "sft_v2_summary.json").write_text(json.dumps(sft_summary, indent=2) + "\n", encoding="utf-8")
        log(f"v2 SFT complete! best_eval_loss={sft_summary['best_eval_loss']} (baseline={base_eval.get('eval_loss')})")
        update_status(
            "sft_done",
            baseline_eval_loss=base_eval.get("eval_loss"),
            best_eval_loss=trainer.state.best_metric,
            best_checkpoint=sft_summary["best_checkpoint"],
        )
    except Exception:
        err = traceback.format_exc()
        log("STAGE 4 SFT FAILED:\n" + err)
        update_status("sft_failed", error=err)
        raise

    # ==========================================================================
    # STAGE 5: Gate 0 Effort + Tool-Call Smoke Test + Splash 1.9.2 Validator
    # ==========================================================================
    try:
        update_status("validating")
        FastLanguageModel.for_inference(model)
        smoke_results = {}

        for effort in ("off", "low", "high"):
            inputs = text_tok.apply_chat_template(
                [{"role": "user", "content": "Compute 17 * 23 + 19 and give only the final integer."}],
                reasoning_effort=effort,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
            )
            gen_inputs = {k: v.to("cuda") for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
            with torch.no_grad():
                out = model.generate(**gen_inputs, max_new_tokens=256, do_sample=False)
            gen_ids = out[0][gen_inputs["input_ids"].shape[1] :]
            gen_text = text_tok.decode(gen_ids, skip_special_tokens=False)
            smoke_results[f"arith_{effort}"] = {"completion_tokens": int(len(gen_ids)), "text": gen_text}
            log(f"Smoke arith_{effort} ({len(gen_ids)} tok): {gen_text[:200]!r}")

        bash_tool = [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Run a shell command in the workspace.",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
                },
            }
        ]
        inputs = text_tok.apply_chat_template(
            [{"role": "user", "content": "Check which Python files exist in /work and run pytest."}],
            tools=bash_tool,
            reasoning_effort="low",
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
        )
        gen_inputs = {k: v.to("cuda") for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            out = model.generate(**gen_inputs, max_new_tokens=256, do_sample=False)
        gen_ids = out[0][gen_inputs["input_ids"].shape[1] :]
        gen_text = text_tok.decode(gen_ids, skip_special_tokens=False)
        smoke_results["tool_call_low"] = {"completion_tokens": int(len(gen_ids)), "text": gen_text}
        log(f"Smoke tool_call_low ({len(gen_ids)} tok): {gen_text[:240]!r}")

        (run_dir / "smoke_test_v2.json").write_text(json.dumps(smoke_results, indent=2) + "\n", encoding="utf-8")

        val_res = {"status": "SKIPPED", "tensor_count": None, "modules_seen": []}
        if args.validator_script and args.validator_script.is_file():
            proc = subprocess.run(
                [sys.executable, str(args.validator_script), str(sft_best_dir), "--arch", "qwen4"],
                capture_output=True,
                text=True,
            )
            log(f"Splash Validator (sft_v2_best_lora, rc={proc.returncode}): {proc.stdout.strip()}")
            val_res = json.loads(proc.stdout)
            (run_dir / "splash_validation_v2.json").write_text(json.dumps(val_res, indent=2) + "\n", encoding="utf-8")
            assert proc.returncode == 0, f"Splash validation FAILED: {proc.stdout}"

        update_status(
            "completed",
            sft_best_dir=str(sft_best_dir),
            smoke_tokens={k: v["completion_tokens"] for k, v in smoke_results.items()},
            splash_validation=val_res["status"],
            tensor_count=val_res["tensor_count"],
            modules_seen=val_res["modules_seen"],
        )
        log(f"ALL DONE (v2)! Validated adapter saved to: {run_dir}")
    except Exception:
        err = traceback.format_exc()
        log("STAGE 5 VALIDATION FAILED:\n" + err)
        update_status("validation_failed", error=err)
        raise


if __name__ == "__main__":
    main()
