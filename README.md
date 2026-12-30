# Qwen4-35B-A3B-OFv2-LoRA

Code, curation pipeline, training script, Splash validator, and verified evaluation summaries for **`Qwen4-35B-A3B-OFv2-LoRA`** — a lightweight (`66.9 MB` / `63.8 MiB`) PEFT LoRA adapter for Stock **[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)** that raises agentic and single-shot coding quality at `low` reasoning effort while keeping `~212 tok/s` Splash + DFlash2 speculative decode speed.

- **Adapter Weights (Hugging Face Hub):** [`Jbelnick/Qwen4-35B-A3B-OFv2-LoRA`](https://huggingface.co/Jbelnick/Qwen4-35B-A3B-OFv2-LoRA) (`CC-BY-NC-4.0`)
- **Code & Scripts License (this repo):** [`Apache-2.0`](LICENSE)
- **Canonical Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`Apache-2.0`)
- **Adapter Config & Checksums:** [`adapter/adapter_config.json`](adapter/adapter_config.json), [`SHA256SUMS.txt`](SHA256SUMS.txt)

> [!IMPORTANT]
> **Stock `Qwen/Qwen4-35B-A3B` lineage ONLY — NOT compatible with Swift-Qwen4 or other fine-tunes.**
>
> Use this adapter only on Stock `Qwen/Qwen4-35B-A3B` weights or direct quantizations of Stock `Qwen/Qwen4-35B-A3B` (such as `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` or `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit`). Do not apply it to `Swift-Qwen4-35B-A3B`, `Swift-Qwen4-Heretic`, `Cyber-Frost-35B`, or `ThinkingCap-Qwen4`.

## Verified Benchmark Results

Evaluated on Apple M4 Max (64 GB unified memory) running Splash `1.9.2` + DFlash2 speculative drafting over Stock `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` at **`low` reasoning effort** (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `0` serving errors). Full JSON artifacts are in [`evals/suite12_and_gen16_summary.json`](evals/suite12_and_gen16_summary.json).

| Arm (`low` effort, Splash 1.9.2) | Suite 12 Raw / Norm | Valid Checks (/56) | Agentic (/35) | Single-Shot (/21) | Wall Time | Median Decode (TTFT) | Completion Tokens | Unseen `gen16` (/41) |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **`Qwen4-35B-A3B + OFv2 LoRA` (`v2`)** | **9/12 raw / 10/12 norm** | **54/56 (96.4%)** | **35/35** | **19/21** | 18.8 m (`1,125.6 s`) | **212.1 tok/s** (`0.39 s`) | 156,785 | **22/41 (53.7%)** (`10/16` tasks) |
| Stock `Qwen4-35B-A3B` `oQ4e-mtp` (no LoRA) | 7/12 raw / 8/12 norm | 49/56 (87.5%) | 34/35 | 15/21 | 17.6 m (`1,056.0 s`) | 229.3 tok/s (`0.33 s`) | 184,228 | 17/41 (41.5%) (`9/16` tasks) |

### Why `v2` Won Over Earlier & Later Iterations

| Iteration | Key Design Choice | Suite 12 Valid Checks | Unseen `gen16` (/41) | Outcome |
|---|---|---:|---:|---|
| `v1` (`sft_best_lora`) | Included recurrent `linear_attn.*` (GDN); 0% tool-use trajectories | 22/56 (1/12 raw, 2/12 norm) | — | Failed (GDN destabilized long rollouts) |
| **`v2` (`sft_v2_best_lora`)** | **Zero `linear_attn.*`; `self_attn` + `mlp.shared_expert` only; `r=32, alpha=16`; `1,926` coding + tool-use rows** | **54/56 (9/12 raw, 10/12 norm)** | **22/41** | **Winner (released)** |
| `v3` | `r=64, alpha=32` + additional synthetic mixes | 21/56 (1/12 raw, 2/12 norm) | — | Regressed |
| `v4` | Expanded SWE-smith shards + effort re-bucketing | 49/56 (6/12 raw, 7/12 norm) | 24/41 | Trailed `v2` on Suite 12 (`-5` checks) |
| `v6` (`ckpt60`, RFT) | On-policy context-distilled RFT | 43/56 (5/12 raw, 6/12 norm) | 28/41 | High `gen16`, regressed on Suite 12 (`-11` checks) |
| `v7` (`ckpt80`) | Balanced RFT blend | 40/56 (5/12 raw, 6/12 norm) | 25/41 | Regressed on Suite 12 (`-14` checks) |
| `v8` (`Step 38` / `Step 19`) | Continual SFT on `v2` | 46/56 (`Step 38`) / 42/56 (`Step 19`) | 22/41 / 25/41 | Trailed `v2` on Suite 12 (`-8` to `-12` checks) |

## Adapter Architecture & Training Summary

- **Targets (`320` F32 tensors / `160` module pairs / `16,711,680` trainable params):**
  - 10 full-attention layers: `self_attn.{q_proj, k_proj, v_proj, o_proj}` (40 pairs)
  - All 40 dense shared-expert layers: `mlp.shared_expert.{gate_proj, up_proj, down_proj}` (120 pairs)
  - Explicitly excludes `linear_attn.*` (Gated DeltaNet), routed MoE `mlp.experts.*`, `mtp.*`, vision encoder, `embed_tokens`, and `lm_head`.
- **Scaling & precision:** `r=32`, `lora_alpha=16` (`0.5x`), `lora_dropout=0.0`, `bias="none"`, F32 weights (`66,896,904` bytes).
- **Dataset counts (seed `20261225`, `0` train/val prompt overlap, `0` Suite 12 13-gram leaks):**
  - `1,928` curated train rows -> **`1,926` trained** (`3,093,252` total tokens, `2,166,758` assistant-only masked tokens; `2` `SWE-smith` rows exceeded `8,192` tokens and were dropped).
  - `197` validation rows (`0` dropped).
  - Breakdown of trained rows: `870` `OpenFrontier-10K` STEM/reasoning + `550` `OpenFrontier-10K` coding + `405` `text_to_terminal` Bash tool-use + `101` resolved `SWE-smith` multi-turn SWE trajectories.
- **Training run:** 1 epoch (`121` steps, effective batch size `16`, cosine LR `1.5e-5`, `15` warmup steps, `weight_decay=0.05`, `max_grad_norm=0.5`, `adamw_8bit`, BF16) on `NVIDIA A100-SXM4-40GB` (`41.1 m` / `2,464.7 s`, `27.21 GiB` peak VRAM reserved). Held-out validation loss dropped monotonically from `0.9275` -> `0.8541` (`-0.0734` nats / `-7.9%`). See [`evals/sft_v2_training_summary.json`](evals/sft_v2_training_summary.json) and [`evals/smoke_test_v2.json`](evals/smoke_test_v2.json).

## Quick Start

Download the weights from Hugging Face Hub and verify checksums against [`SHA256SUMS.txt`](SHA256SUMS.txt):

```bash
hf download Jbelnick/Qwen4-35B-A3B-OFv2-LoRA --local-dir ./Qwen4-35B-A3B-OFv2-LoRA
(cd ./Qwen4-35B-A3B-OFv2-LoRA && shasum -a 256 -c SHA256SUMS.txt)
python3 scripts/validate_splash_lora.py ./Qwen4-35B-A3B-OFv2-LoRA --arch qwen4
```

### Splash (Apple Silicon / MLX — Verified Benchmark Runtime)

```bash
splash serve \
  --model mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --lora ./Qwen4-35B-A3B-OFv2-LoRA \
  --host 127.0.0.1 \
  --port 8000 \
  --kv-format int8 \
  --state-format fp32 \
  --activations bf16 \
  --sampling-default temperature=1.0 \
  --sampling-default top_p=0.95 \
  --sampling-default top_k=20 \
  --served-model-name Qwen4-35B-A3B-OFv2
```

Recommended wire setting: `reasoning_effort="low"`.

### vLLM (`--enable-lora`)

```bash
vllm serve Qwen/Qwen4-35B-A3B \
  --enable-lora \
  --max-lora-rank 32 \
  --lora-modules qwen4-ofv2=Jbelnick/Qwen4-35B-A3B-OFv2-LoRA \
  --port 8000
```

### Transformers + PEFT

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

base_id = "Qwen/Qwen4-35B-A3B"
processor = AutoProcessor.from_pretrained(base_id, trust_remote_code=True)
base_model = AutoModelForImageTextToText.from_pretrained(
    base_id, torch_dtype=torch.bfloat16, device_map="auto"
)
model = PeftModel.from_pretrained(base_model, "Jbelnick/Qwen4-35B-A3B-OFv2-LoRA")
```

### llama.cpp (`convert_lora_to_gguf.py`)

```bash
python3 convert_lora_to_gguf.py \
  --base Qwen/Qwen4-35B-A3B \
  --outtype f16 \
  --outfile qwen4-35b-a3b-ofv2-lora-f16.gguf \
  ./Qwen4-35B-A3B-OFv2-LoRA

llama-server \
  -m Qwen4-35B-A3B-Q4_K_M.gguf \
  --lora qwen4-35b-a3b-ofv2-lora-f16.gguf \
  --temp 1.0 --top-p 0.95 --top-k 20
```

## Reproducing v2 From Scratch

1. **Download upstream datasets at the verified commits:**
   ```bash
   # 1) OpenFrontier-10K
   hf download aimar00/OpenFrontier-10K \
     --type dataset \
     --revision a130bc6298412a468154910823a5adf918837b6a \
     --local-dir ./datasets/OpenFrontier-10K

   # 2) Text-to-Terminal v2 (shard 0)
   mkdir -p ./raw_tool_sources
   hf download AmanPriyanshu/tool-reasoning-sft-CODING-text_to_terminal_v2-sft-tool-use-agent-data-cleaned-rectified \
     data/train-00000-of-00009.parquet \
     --type dataset \
     --revision 528942dabacdb087f3798212a96ca7537cee338d \
     --local-dir ./raw_tool_sources/tmp_tt
   mv ./raw_tool_sources/tmp_tt/data/train-00000-of-00009.parquet ./raw_tool_sources/text_to_terminal_0.parquet

   # 3) SWE-smith-trajectories (tool split shards 1-4)
   hf download SWE-bench/SWE-smith-trajectories \
     --type dataset \
     --revision 08e109b4a59eaeebf80e4675cd125d42e7ac99a4 \
     --include "data/tool-0000[1-4]-of-00008.parquet" \
     --local-dir ./raw_tool_sources/tmp_swe
   for i in 1 2 3 4; do
     mv "./raw_tool_sources/tmp_swe/data/tool-0000${i}-of-00008.parquet" "./raw_tool_sources/swe_smith_tool_${i}.parquet"
   done
   ```

2. **Run base OpenFrontier filtering (`v1` clean splits) and `v2` curation:**
   ```bash
   python3 scripts/curate_openfrontier_base.py \
     --dataset-dir ./datasets/OpenFrontier-10K \
     --out-dir ./data_v1

   python3 scripts/curate_v2.py \
     --v1-dir ./data_v1 \
     --raw-tools-dir ./raw_tool_sources \
     --out-dir ./data_v2
   ```

3. **Train QLoRA (`r=32, lora_alpha=16`, 1 epoch on 40 GB+ CUDA GPU):**
   ```bash
   python3 scripts/train_v2_lora.py \
     --data-dir ./data_v2 \
     --output-dir ./runs \
     --validator-script ./scripts/validate_splash_lora.py
   ```

4. **Validate Splash compatibility (pure Python stdlib, zero external deps):**
   ```bash
   python3 scripts/validate_splash_lora.py ./runs/<run_id>/sft_v2_best_lora --arch qwen4
   ```

## Repository Layout

- [`adapter/adapter_config.json`](adapter/adapter_config.json) — PEFT adapter configuration matching the Hugging Face Hub release byte-for-byte (no binary weights stored in Git).
- [`SHA256SUMS.txt`](SHA256SUMS.txt) — SHA-256 checksums for `adapter_model.safetensors` and `adapter_config.json`.
- [`scripts/curate_openfrontier_base.py`](scripts/curate_openfrontier_base.py) — Deterministic OpenFrontier-10K quality/control-token filter.
- [`scripts/curate_v2.py`](scripts/curate_v2.py) — Deterministic v2 coding + tool-use + SWE-smith curation & 13-gram decontamination script.
- [`scripts/train_v2_lora.py`](scripts/train_v2_lora.py) — Reproducible QLoRA training, exact multi-turn assistant-only loss masking, Gate 0 smoke tests, and Splash validation script.
- [`scripts/validate_splash_lora.py`](scripts/validate_splash_lora.py) — Pure-stdlib validator enforcing Splash 1.9.1/1.9.2 Qwen4 LoRA allowlist and safetensors header checks.
- [`evals/`](evals/suite12_and_gen16_summary.json) — Verified curation, training, smoke-test, Splash-validation, and Suite 12 / `gen16` evaluation summaries.
- [`docs/PUBLISH.md`](docs/PUBLISH.md) — Maintainer publishing and verification runbook.
- [`LICENSE`](LICENSE) & [`NOTICE`](NOTICE) — `Apache-2.0` license for this code repository (`CC-BY-NC-4.0` for the HF LoRA weights) and complete upstream model/dataset attributions and provenance caveats.

## Licensing & Upstream Caveats

- **Code, scripts, evaluation summaries, and documentation (this GitHub repository):** Licensed under **Apache-2.0** (see [`LICENSE`](LICENSE)).
- **LoRA adapter weights ([`Jbelnick/Qwen4-35B-A3B-OFv2-LoRA`](https://huggingface.co/Jbelnick/Qwen4-35B-A3B-OFv2-LoRA)):** Licensed under **Creative Commons Attribution-NonCommercial 4.0 International (`CC-BY-NC-4.0`)**, reflecting upstream non-commercial prompt subsets inside `aimar00/OpenFrontier-10K` (`38` train / `6` val rows from `PatronusAI/HaluBench` under `CC-BY-NC-2.0` and `6` train / `2` val rows from `facebook/research-plan-gen` under `CC-BY-NC` + its Llama 4 card notice).

- **Base model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`Apache-2.0`; QLoRA trained via `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit`, `Apache-2.0`).
- **Direct training datasets:** [`aimar00/OpenFrontier-10K`](https://huggingface.co/datasets/aimar00/OpenFrontier-10K) (`MIT`), [`AmanPriyanshu/tool-reasoning-sft-CODING-text_to_terminal_v2-sft-tool-use-agent-data-cleaned-rectified`](https://huggingface.co/datasets/AmanPriyanshu/tool-reasoning-sft-CODING-text_to_terminal_v2-sft-tool-use-agent-data-cleaned-rectified) (`Apache-2.0`), and [`SWE-bench/SWE-smith-trajectories`](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) (`MIT`).
- **Important provenance caveats (see [`NOTICE`](NOTICE) for full row counts):**
  - Inside the `OpenFrontier-10K` subset, `PatronusAI/HaluBench` (`38` train / `6` val rows) carries `CC-BY-NC-2.0`, and `facebook/research-plan-gen` (`6` train / `2` val rows) carries `CC-BY-NC` plus the Llama 4 Community License notice: the dataset card classifies the `goal` prompts themselves (not just solutions) as Llama 4 outputs intended for benchmarking only with a Llama naming clause for derivative models, even though OpenFrontier-10K replaced the solutions with Claude/Gemini completions.
  - `AmanPriyanshu`'s dataset inherits `Apache-2.0` from `muellerzr/text_to_terminal_v2`, whose upstream source `Priyansh0305/text_to_terminal-v2` has no declared license file on Hugging Face.
  - Both `OpenFrontier-10K` and `SWE-bench/SWE-smith-trajectories` contain completions/trajectories generated by proprietary frontier APIs (Claude / Gemini). Because the released adapter weights are `CC-BY-NC-4.0` (non-commercial use only), downstream users should review both the non-commercial terms and upstream provider/Llama 4 notices before use.
