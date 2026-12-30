# Qwen4-35B-A3B-OFv2-LoRA

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Jbelnick/Qwen4-35B-A3B-OFv2-LoRA)
[![GitHub](https://img.shields.io/badge/GitHub-Code%20%26%20Evals-181717?logo=github&logoColor=white)](https://github.com/jbelnick/qwen4-35b-a3b-ofv2-lora)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen4--35B--A3B-5B61F6)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![Code License](https://img.shields.io/badge/Code-Apache--2.0-2563EB)](LICENSE)
[![Weights License](https://img.shields.io/badge/Weights-CC--BY--NC--4.0-D97706)](https://huggingface.co/Jbelnick/Qwen4-35B-A3B-OFv2-LoRA/blob/main/LICENSE)
[![Adapter Size](https://img.shields.io/badge/Adapter%20Size-66.9%20MB-0D9488)](SHA256SUMS.txt)
[![Splash Verified](https://img.shields.io/badge/Splash%201.9.2-Verified%20PASS-16A34A)](evals/splash_validation_v2.json)

[Introduction](#introduction) | [Highlights](#key-highlights) | [Quick Start](#quick-start) | [Benchmarks](#benchmarks-and-performance) | [How It Works](#how-it-works) | [Reproduce](#reproducing-from-scratch) | [Licensing](#licensing-and-attribution) | [Citation](#citation)

## Introduction

**Qwen4-35B-A3B-OFv2-LoRA** is a lightweight PEFT LoRA adapter for Stock [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), built for local multi-turn coding agents, terminal tool use, and single-shot code generation.

Running a 35B Mixture-of-Experts model with 3B active parameters gives you interactive speed on a 64 GB Apple Silicon Mac or a single GPU, yet stock weights still miss tricky multi-file edits and edge-case specifications. OFv2 bridges much of that reliability gap in a 66.9 MB drop-in adapter, letting developers stay on fast local hardware instead of falling back to slow multi-hundred-billion-parameter cluster models. It leaves the Stock Qwen4 tokenizer, chat template, and multimodal towers untouched.

This GitHub repository hosts the deterministic curation pipeline, QLoRA training script, zero-dependency Splash validator, and machine-readable evaluation data under `Apache-2.0`. The adapter weights live on Hugging Face at [`Jbelnick/Qwen4-35B-A3B-OFv2-LoRA`](https://huggingface.co/Jbelnick/Qwen4-35B-A3B-OFv2-LoRA) under `CC-BY-NC-4.0`.

## Key Highlights

- **Built for interactive local coding agents:** Handles multi-turn codebase inspection, multi-file edits, and terminal debugging reliably while keeping interactive local speed (212.1 tok/s median decode on a 64 GB Apple M4 Max running Splash 1.9.2 with DFlash2).
- **Top-ranked Qwen4-35B-A3B coding variant:** Leads all 48 full runs on **[MiaAI-Lab/local-coding-eval](https://github.com/MiaAI-Lab/local-coding-eval)** Suite 12 (held-out evaluation benchmark created by **MiaAI-Lab**, commit `80e940c7`, zero 13-gram overlap in training), spanning 36 non-LoRA baseline and community variants plus 12 LoRA iterations and reaching **96.4% valid checks** (54/56, including a 35/35 multi-turn agentic sweep) compared to 87.5% (49/56) for Stock Qwen4.
- **Near-frontier quality without cluster latency:** Outscores five 95B to 1.1T MoE models running on Single and Dual NVIDIA DGX Sparks at 2.6× to 8.9× faster decode, trailing only three slower ceiling model families (3.2× to 5.2× slower decode).
- **Shorter, more disciplined completions:** Emits **14.9% fewer completion tokens** than Stock Qwen4 on Suite 12 (184,228 down to 156,785) and passes every unseen `gen16` task finished inside a tight 4,096-token budget (10/10 finished tasks, 21/21 checks).
- **Targeted hybrid-architecture design:** Freezes Qwen4's recurrent Gated DeltaNet (`linear_attn.*`) layers and adapts only the 10 full-attention layers and 40 dense shared-expert layers (`r=32`, `alpha=16`), fitting in 66.9 MB (63.8 MiB) after a 41-minute run on one NVIDIA A100-40GB.

## Quick Start

> [!IMPORTANT]
> **Stock `Qwen/Qwen4-35B-A3B` lineage only.**
>
> Attach this adapter only to Stock `Qwen/Qwen4-35B-A3B` weights or direct quantizations of Stock `Qwen/Qwen4-35B-A3B` (such as `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` or `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit`). Do not apply it to community fine-tunes or abliterated derivatives such as `Swift-Qwen4-35B-A3B`, `Swift-Qwen4-Heretic`, `Cyber-Frost-35B`, or `ThinkingCap-Qwen4`.

### Recommended Inference Settings

- **Reasoning effort:** `reasoning_effort="low"` (recommended default for coding and agentic workflows, avoiding `off`/`none` and `xhigh`).
- **Sampling (thinking mode):** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`.
- **Output budget:** `max_tokens` between `16,384` and `32,768` for complex single-shot code generation so reasoning traces finish cleanly.

### Download and Verify

Download the adapter weights from Hugging Face Hub, check SHA-256 hashes against [`SHA256SUMS.txt`](SHA256SUMS.txt), and validate Splash compatibility:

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

Add `--draft-model <path-to-qwen4-dflash2-draft>` and `--verify-rows all` if running with a DFlash2 drafter.

### vLLM (`--enable-lora`)

> Note: Splash/MLX was live-benchmarked in the tables below. Verify vLLM compatibility on a release that supports `Qwen4MoeForConditionalGeneration` LoRA loading.

```bash
vllm serve Qwen/Qwen4-35B-A3B \
  --enable-lora \
  --max-lora-rank 32 \
  --lora-modules qwen4-ofv2=Jbelnick/Qwen4-35B-A3B-OFv2-LoRA \
  --port 8000
```

### Transformers + PEFT

Requires `transformers>=5.27.0`, `peft>=0.22.0`, and `tiktoken` (`trust_remote_code=True` for Qwen4's reference tokenizer):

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

---

## Benchmarks and Performance

We evaluate models on Suite 12 from **[MiaAI-Lab/local-coding-eval](https://github.com/MiaAI-Lab/local-coding-eval)** (commit `80e940c7`), a held-out evaluation benchmark created by **MiaAI-Lab** (verified zero 13-gram overlap in training). Suite 12 is a 12-task coding harness covering 6 multi-turn agentic repo-editing tasks and 6 single-shot backend and frontend builds (57 raw assertions with 1 known harness quirk in `fe_optimistic_store`, normalized to **56 valid checks**: 35 agentic plus 21 single-shot, where 3/4 on `fe_optimistic_store` counts as a normalized task pass). To check out-of-distribution generalization and token discipline, we also run **unseen `gen16`**, a 16-task screen (41 checks across Python, JavaScript, math/logic, and calibration) capped tightly at 4,096 output tokens (2,048 on `math_inclusion_excl`).

Full machine-readable records live in [`evals/suite12_cross_model_leaderboard.json`](evals/suite12_cross_model_leaderboard.json) and [`evals/suite12_and_gen16_summary.json`](evals/suite12_and_gen16_summary.json).

![Suite 12 Coding Accuracy vs Decode Speed Pareto Frontier](assets/pareto-speed-accuracy.png)

![Qwen4-35B-A3B Family Comparison and Head-to-Head Gains Over Stock](assets/qwen4-family-and-gains.png)

### Cross-Model Suite 12 Leaderboard

All rows ran with `0` serving errors on the identical 12-task harness. Only **3 slower ceiling model families** (`4` tested arms running `3.2×–5.2×` slower decode than OFv2) score above OFv2's `54/56`:

| Tier | Model & Stack | Hardware | Effort | Tasks (Raw / Norm) | Valid Checks (/56) | Agentic (/35) | Single-Shot (/21) | Wall Time | Decode Speed | Speed vs OFv2 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ceiling | `NemoChonk-Flash 422B` (FITQ-2 3.5bpw, NemoChonk-Engine) | Dual NVIDIA DGX Spark (256 GB) | `low` | 11/12 / 12/12 | 56/56 (100.0%) | 35/35 | 21/21 | 52.2 m | 40.5 tok/s | 5.2× slower |
| Ceiling | `Muse-Glimmer 1.5 Q8` (Stock Q8_0, Splash + DFlash2) | Apple M4 Max (64 GB) | `low` | 11/12 / 12/12 | 56/56 (100.0%) | 35/35 | 21/21 | 12.1 m | 67.2 tok/s | 3.2× slower |
| Ceiling | `Muse-Glimmer 1.5 DERISKED Q8` (Splash + DFlash2) | Apple M4 Max (64 GB) | `low` | 10/12 / 11/12 | 55/56 (98.2%) | 35/35 | 20/21 | 13.6 m | 62.5 tok/s | 3.4× slower |
| Ceiling | `Inkling 2 Small 594B` (2.55bpw, TensorFold TP=2) | Dual NVIDIA DGX Spark (256 GB) | `med (0.7)` | 10/12 / 11/12 | 55/56 (98.2%) | 34/35 | 21/21 | 47.3 m | 64.8 tok/s (Ag) | 3.3× slower |
| **Pareto #1** | **`Qwen4-35B-A3B + OFv2 LoRA` (Splash 1.9.2 + DFlash2)** | **Apple M4 Max (64 GB)** | **`low`** | **9/12 / 10/12** | **54/56 (96.4%)** | **35/35** | **19/21** | **18.8 m** | **212.1 tok/s** | **1.0× (ref)** |
| Outscored | `Muse-Glimmer 1.5 4-bit` (Splash GGUF) | Apple M4 Max (64 GB) | `low` | 9/12 / 10/12 | 53/56 (94.6%) | 33/35 | 20/21 | 8.3 m | 92.7 tok/s | 2.3× slower |
| Outscored | `DeepSeek-V4.1-Flash 1214` (552B, TensorFold TP=2) | Dual NVIDIA DGX Spark (256 GB) | `low` | 9/12 / 10/12 | 52/56 (92.9%) | 35/35 | 17/21 | 45.9 m | 80.7 tok/s | 2.6× slower |
| Outscored | `Amazon Ergo 1.1T` (EXL3 v2, TensorFold TP=2) | Dual NVIDIA DGX Spark (256 GB) | `high (10K)` | 9/12 / 10/12 | 52/56 (92.9%) | 35/35 | 17/21 | 123.1 m | 23.8 tok/s | 8.9× slower |
| Outscored | `Swift-Qwen4-35B Heretic` (TensorFold 1.4.8) | Apple M4 Max (64 GB) | `high` | 8/12 / 9/12 | 51/56 (91.1%) | 35/35 | 16/21 | 18.7 m | not logged | — |
| Outscored | `NemoChonk-Nano 95B` (MXFP8, NemoChonk-Engine) | Single NVIDIA DGX Spark (128 GB) | `low` | 7/12 / 8/12 | 50/56 (89.3%) | 35/35 | 15/21 | 48.3 m | 59.9 tok/s | 3.5× slower |
| Outscored | `Stock Qwen4-35B-A3B` (Splash 1.9.2 + DFlash2, no LoRA) | Apple M4 Max (64 GB) | `low` | 7/12 / 8/12 | 49/56 (87.5%) | 34/35 | 15/21 | 17.6 m | 229.3 tok/s | 1.08× faster |
| Outscored | `Swift-Qwen4-35B-A3B` (Splash 1.9.1 + DFlash2) | Apple M4 Max (64 GB) | `high` | 5/12 / 6/12 | 49/56 (87.5%) | 32/35 | 17/21 | 16.8 m | 212.0 tok/s | 1.0× tied |
| Outscored | `Hy4.1 Flash 220B` (NVFP4, vLLM TP=2 + EP=2) | Dual NVIDIA DGX Spark (256 GB) | `off` | 6/12 / 7/12 | 47/56 (83.9%) | 34/35 | 13/21 | 33.3 m | 52.8 tok/s | 4.0× slower |
| Outscored | `Cyber-Frost-35B v2` (Splash 1.9.1 + DFlash2) | Apple M4 Max (64 GB) | `low` | 6/12 / 7/12 | 46/56 (82.1%) | 34/35 | 12/21 | 12.2 m | 204.8 tok/s | 1.04× slower |
| Outscored | `GLM-5.3-Flash 320B` (4bpw, TensorFold TP=2) | Dual NVIDIA DGX Spark (256 GB) | `high` | 7/12 / 8/12 | 42/56 (75.0%) | 31/35 | 11/21 | 83.8 m | 39.6 tok/s | 5.4× slower |

*Notes: Each model family is shown at its canonical/best wall-time arm (`Muse-Glimmer 1.5 INT4` at `high` effort also reached `56/56` at `89.4 med tok/s`, taking `67.1 m` wall time vs `12.1 m` for `Q8 low`). `Inkling 2 Small 594B` logged `64.8 tok/s` on agentic tasks and `32.7 tok/s` on single-shot tasks. `Swift-Qwen4-35B Heretic` (TensorFold `high`) did not log decode speed and is omitted from the speed-accuracy scatter.*

### Qwen4-35B-A3B Family Comparison (48 Full Runs)

Best arm per Qwen4-35B-A3B variant across `36` non-LoRA baseline and community runs (`Stock`, `Swift-Qwen4`, `Swift-Qwen4-Heretic`, `Thinkingless Q8`, `Cyber-Frost v2` across Splash and TensorFold at `none`/`low`/`high`/`xhigh` efforts) plus `12` OpenFrontier LoRA iterations on Apple M4 Max (64 GB):

| Qwen4-35B-A3B Variant (Best Arm) | Runtime & Effort | Tasks (Raw / Norm) | Valid Checks (/56) | Agentic (/35) | Single-Shot (/21) | Wall Time | Decode Speed |
|---|---|---:|---:|---:|---:|---:|---:|
| **`OFv2 LoRA` (released)** | **Splash 1.9.2 + DFlash2 (`low`)** | **9/12 / 10/12** | **54/56 (96.4%)** | **35/35** | **19/21** | **18.8 m** | **212.1 tok/s** |
| `Swift-Qwen4-Heretic` | TensorFold 1.4.8 (`high`) | 8/12 / 9/12 | 51/56 (91.1%) | 35/35 | 16/21 | 18.7 m | not logged |
| `Stock Qwen4-35B-A3B` | Splash 1.9.2 + DFlash2 (`low`) | 7/12 / 8/12 | 49/56 (87.5%) | 34/35 | 15/21 | 17.6 m | 229.3 tok/s |
| `Swift-Qwen4-35B-A3B` | Splash 1.9.1 + DFlash2 (`high`) | 5/12 / 6/12 | 49/56 (87.5%) | 32/35 | 17/21 | 16.8 m | 212.0 tok/s |
| `Thinkingless Q8` | Splash 1.9.1 + DFlash2 (`low`) | 6/12 / 7/12 | 47/56 (83.9%) | 32/35 | 15/21 | 8.0 m | 192.7 tok/s |
| `Cyber-Frost-35B v2` | Splash 1.9.1 + DFlash2 (`low`) | 6/12 / 7/12 | 46/56 (82.1%) | 34/35 | 12/21 | 12.2 m | 204.8 tok/s |
| `OFv1 LoRA` (with GDN `linear_attn.*`) | Splash 1.9.2 + DFlash2 (`low`) | 1/12 / 2/12 | 22/56 (39.3%) | 22/35 | 0/21 | 20.0 m | 223.8 tok/s |

Head-to-head on matched hardware and Splash `1.9.2` + DFlash2 (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, `low` effort), OFv2 gained `+6` checks across 4 tasks (`fe_datagrid`, `ss_be_cron_parser`, `ss_fe_reactive_signals`, `ss_fe_css_selector`), had `1` regression (`ss_fe_vdom_diff`: `2/2 → 1/2`), netted **`+5` valid checks (`+8.9 pp`, `+19.1 pp` on single-shot)**, and emitted **`14.9%` fewer completion tokens**.

### Unseen `gen16` 4K-Cap Stress Screen

| Configuration (`low` effort) | Tasks Passed | Accuracy on Finished Tasks | Total Checks (/41) | Truncated Tasks (`finish_reason="length"`) | Wall Time | Median Decode |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B + OFv2 LoRA`** | **10/16** | **10/10 (100.0%)** (`21/21` checks) | **22/41 (53.7%)** | 6 | 168.3 s | 196.9 tok/s |
| Stock `Qwen4-35B-A3B` (no LoRA) | 9/16 | 9/9 (100.0%) (`17/17` checks) | 17/41 (41.5%) | 7 | 147.7 s | 238.4 tok/s |

Every unseen task OFv2 finished inside the `4,096`-token cap passed cleanly (`10/10 = 100.0%`, `21/21` checks, plus `1/4` partial credit on a truncated JS task = `22/41`), lifting total checks `+12.2 pp` over Stock (`js_promise_pool` flipped from length-truncated `0/4` to `4/4`). All `6` missed tasks hit `finish_reason="length"`, confirming why `16K–32K` `max_tokens` helps complex single-shot coding.

<details>
<summary><b>Per-Task Suite 12 Breakdown: OFv2 LoRA vs Stock Qwen4 (12 Tasks)</b></summary>

Matched Apple M4 Max (64 GB), Splash `1.9.2` + DFlash2 over `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, `low` effort (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `0` serving errors).

| Task | Kind | Stock Qwen4 | OFv2 LoRA | Wall Time (Stock → OFv2) | Turns / Tokens Delta | Outcome |
|---|---|---:|---:|---:|---|---|
| `be_ledger_api` | Agentic | 10/10 | 10/10 | 48.6 s → 71.9 s | 15 → 22 turns | Tie (PASS) |
| `be_dag_scheduler` | Agentic | 6/6 | 6/6 | 215.4 s → 191.8 s | `-59.0%` tokens (`36.3K → 14.9K`) | Tie (faster, leaner) |
| `be_rbac_query` | Agentic | 6/6 | 6/6 | 97.9 s → 46.0 s | **`19 → 7` turns (`-53%` wall, `-59%` tok)** | Tie (2.1× faster) |
| `fe_datagrid` | Agentic | 5/6 | **6/6** | 34.4 s → 102.4 s | 11 → 22 turns | **WIN: FAIL → PASS (`+1`)** |
| `fe_optimistic_store`* | Agentic | 3/4* | 3/4* | 50.9 s → 31.9 s | **`25 → 8` turns (`-37%` wall)** | Normalized PASS tie |
| `fe_command_palette` | Agentic | 4/4 | 4/4 | 172.2 s → 121.8 s | 25 → 25 turns (`-29%` wall) | Tie (faster) |
| `ss_be_cron_parser` | Single-Shot | 3/6 | **5/6** | 72.7 s → 122.9 s | `15.2K → 20.2K` tok | **WIN (`+2` checks)** |
| `ss_be_lsm_kv` | Single-Shot | 4/4 | 4/4 | **114.0 s → 47.0 s** | **`-63.5%` tokens (`21.8K → 8.0K`)** | Tie (**2.4× faster**) |
| `ss_be_rate_limiter` | Single-Shot | 4/4 | 4/4 | 22.0 s → 25.2 s | `4.9K → 4.7K` tok | Tie (PASS) |
| `ss_fe_vdom_diff` | Single-Shot | **2/2** | 1/2 | 71.4 s → 65.0 s | `13.5K → 10.7K` tok | **Regression (`-1` check)** |
| `ss_fe_reactive_signals` | Single-Shot | 2/3 | **3/3** | 84.0 s → 216.9 s | `14.5K → 31.4K` tok | **WIN: FAIL → PASS (`+1`)** |
| `ss_fe_css_selector` | Single-Shot | 0/2 | **2/2** | 72.5 s → 83.0 s | `16.2K → 15.1K` tok | **WIN: FAIL → PASS (`+2`)** |
| **Total (56 valid checks)** | **12 tasks** | **49/56 (87.5%)** | **54/56 (96.4%)** | **17.6 m → 18.8 m** | **`-14.9%` tokens (`184.2K → 156.8K`)** | **`+5` checks (`+8.9 pp`), `+2` tasks** |

*\*`fe_optimistic_store` has 1 known harness quirk across all tested models (`3/4` counts as a full `3/3` valid check pass).*

</details>

<details>
<summary><b>LoRA Iteration Log (v1 through v8)</b></summary>

| Iteration | Key Design Choice | Suite 12 Valid Checks | Unseen `gen16` (/41) | Outcome |
|---|---|---:|---:|---|
| `v1` (`sft_best_lora`) | Included recurrent `linear_attn.*` (GDN), 0% tool-use trajectories | 22/56 (39.3%) | — | Failed (GDN destabilized long rollouts) |
| **`v2` (`sft_v2_best_lora`)** | **Zero `linear_attn.*`, `self_attn` + `mlp.shared_expert` only, `r=32, alpha=16`, `1,926` coding + tool-use rows** | **54/56 (96.4%)** | **22/41 (53.7%)** | **Winner (released, `+32` checks over `v1`)** |
| `v3` | `r=64, alpha=32` + additional synthetic mixes | 21/56 (37.5%) | — | Regressed |
| `v4` | Concise-filtered shards (`1,326` rows) | 49/56 (87.5%) | 24/41 | Trailed `v2` on Suite 12 (`-5` checks) |
| `v6` (`ckpt60`, RFT) | On-policy context-distilled RFT | 43/56 (76.8%) | 28/41 | High `gen16`, regressed on Suite 12 (`-11` checks) |
| `v7` (`ckpt80`) | Balanced RFT blend | 40/56 (71.4%) | 25/41 | Regressed on Suite 12 (`-14` checks) |
| `v8` (`Step 38` / `Step 19`) | Continual SFT on `v2` | 46/56 / 42/56 | 22/41 / 25/41 | Trailed `v2` on Suite 12 (`-8` to `-12` checks) |

</details>

---

## How It Works

Qwen4-35B-A3B uses a hybrid 40-layer architecture: 30 recurrent Gated DeltaNet (`linear_attn.*`) layers interleaved with 10 full-attention (`self_attn.*`) layers, each followed by sparse routed experts plus one dense shared expert.

Our first LoRA attempt (`v1`) adapted the recurrent `linear_attn.*` projections and trained without multi-turn tool-use trajectories. Small low-rank perturbations inside recurrent state transitions compounded over long coding generations, collapsing single-shot coding to `0/21` (`22/56` overall on Suite 12).

`v2` fixed the failure at the architecture level:

1. **Freeze recurrent and routed layers:** We excluded `linear_attn.*` (Gated DeltaNet), routed MoE `mlp.experts.*`, `mtp.*`, the vision encoder, `embed_tokens`, and `lm_head`.
2. **Adapt only stable high-leverage pathways:** We targeted the 10 full-attention layers (`self_attn.{q_proj, k_proj, v_proj, o_proj}`, 40 module pairs) and all 40 dense shared-expert layers (`mlp.shared_expert.{gate_proj, up_proj, down_proj}`, 120 module pairs) — `320` F32 tensors (`16,711,680` trainable parameters) with gentle `0.5×` scaling (`r=32`, `lora_alpha=16`, `lora_dropout=0.0`, `bias="none"`).
3. **Curate a clean coding and tool-use mix:** We trained on `1,926` decontaminated rows (`3,093,252` total tokens, `2,166,758` assistant-trained tokens) combining `OpenFrontier-10K` STEM and coding with multi-turn Bash (`text_to_terminal`) and resolved `SWE-smith` agent trajectories, using exact assistant-only loss masking, `0` train/val prompt overlap, and `0` Suite 12 13-gram leaks.

One epoch (`121` steps, effective batch size `16`, cosine LR `1.5e-5`, `15` warmup steps, `weight_decay=0.05`, `max_grad_norm=0.5`, `adamw_8bit`, BF16, `seed=20261225`) finished in **`41.1 minutes`** (`2,464.7 s`, `27.21 GiB` peak VRAM) on a single `NVIDIA A100-SXM4-40GB`. Held-out validation loss fell monotonically from `0.9275` to `0.8541` (`-0.0734` nats, `-7.9%`), unlocking a `+32`-check leap over `v1`.

<details>
<summary><b>Training Validation Curve, Gate 0 Smoke Outputs & Dataset Manifest</b></summary>

#### Held-Out Validation Loss (`197` unseen rows)

| Step | 0 (Baseline) | 35 | 70 | 105 | 121 (Best) |
|---|---:|---:|---:|---:|---:|
| **Eval Loss** | `0.9275` | `0.9094` | `0.8701` | `0.8550` | **`0.8541`** |

Full log: [`evals/sft_v2_training_summary.json`](evals/sft_v2_training_summary.json).

#### Gate 0 Smoke Test (Effort Control & Native Tool Calling)

- `off`: `14` tokens (`391 + 19 = **410**<|im_end|>`, zero `<think>` leakage)
- `low`: `25` tokens (`17*23 = 391, +19 = 410.</think>410<|im_end|>`)
- `high`: `31` tokens (`17 * 23 = 391. 391 + 19 = 410.</think>410<|im_end|>`)
- `tool_call_low`: `54` tokens (clean `<think>...</think><tool_call><function=bash>...`)

Full output: [`evals/smoke_test_v2.json`](evals/smoke_test_v2.json).

#### Curated Dataset Manifest (`seed=20261225`, `max_seq_length=8192`)

Curation produced `1,928` training rows (`508` with native Qwen4 tool definitions, `992` `high` / `936` `low` effort labels) and `197` validation rows. During tokenization at `max_seq_length=8192`, `2` `SWE-smith` training rows exceeded `8,192` tokens and were dropped (`0` validation rows dropped).

| Dataset (HF Repo ID) | Commit / Shard | Bucket | Curated Train | Trained (<=8K) | Val |
|---|---|---|---:|---:|---:|
| [`aimar00/OpenFrontier-10K`](https://huggingface.co/datasets/aimar00/OpenFrontier-10K) | `a130bc629841` (`default`) | `of10k_stem` (STEM & reasoning) | 870 | 870 | 80 |
| [`aimar00/OpenFrontier-10K`](https://huggingface.co/datasets/aimar00/OpenFrontier-10K) | `a130bc629841` (`default`) | `of10k_coding` (coding) | 550 | 550 | 61 |
| [`AmanPriyanshu/tool-reasoning-sft-CODING-text_to_terminal_v2-sft-tool-use-agent-data-cleaned-rectified`](https://huggingface.co/datasets/AmanPriyanshu/tool-reasoning-sft-CODING-text_to_terminal_v2-sft-tool-use-agent-data-cleaned-rectified) | `528942dabacd` (`train` shard 0) | `terminal_bash_tool` (Bash tool-use) | 405 | 405 | 45 |
| [`SWE-bench/SWE-smith-trajectories`](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) | `08e109b4a59e` (`tool` shards 1–4) | `agentic_swe_tool` (resolved SWE) | 103 | 101 | 11 |
| **Total** | | | **1,928** | **1,926** | **197** |

</details>

---

## Reproducing From Scratch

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

3. **Train QLoRA (`r=32`, `lora_alpha=16`, 1 epoch on a 40 GB+ CUDA GPU):**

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

- [`assets/pareto-speed-accuracy.png`](assets/pareto-speed-accuracy.png) & [`assets/qwen4-family-and-gains.png`](assets/qwen4-family-and-gains.png) — 2× Retina benchmark charts.
- [`adapter/adapter_config.json`](adapter/adapter_config.json) — PEFT adapter configuration matching the Hugging Face Hub release byte-for-byte (no binary weights stored in Git).
- [`SHA256SUMS.txt`](SHA256SUMS.txt) — SHA-256 checksums for `adapter_model.safetensors` and `adapter_config.json`.
- [`scripts/curate_openfrontier_base.py`](scripts/curate_openfrontier_base.py) — Deterministic OpenFrontier-10K quality and control-token filter.
- [`scripts/curate_v2.py`](scripts/curate_v2.py) — Deterministic v2 coding, tool-use, and SWE-smith curation plus 13-gram decontamination script.
- [`scripts/train_v2_lora.py`](scripts/train_v2_lora.py) — Reproducible QLoRA training, exact multi-turn assistant-only loss masking, Gate 0 smoke tests, and Splash validation script.
- [`scripts/validate_splash_lora.py`](scripts/validate_splash_lora.py) — Pure-stdlib validator enforcing Splash 1.9.1/1.9.2 Qwen4 LoRA allowlist and safetensors header checks.
- [`evals/`](evals/) — Verified cross-model Suite 12 leaderboard, curation, training, smoke-test, Splash-validation, and Suite 12 / `gen16` evaluation summaries.
- [`docs/PUBLISH.md`](docs/PUBLISH.md) — Maintainer publishing and verification runbook.
- [`LICENSE`](LICENSE) & [`NOTICE`](NOTICE) — `Apache-2.0` license for this code repository (`CC-BY-NC-4.0` for the HF LoRA weights) and complete upstream model, dataset, and evaluation benchmark attributions and provenance caveats.

## Limitations

- **Stock `Qwen/Qwen4-35B-A3B` base only:** Do not apply to Swift-Qwen4, Swift-Qwen4-Heretic, Cyber-Frost, or other fine-tuned Qwen4 derivatives.
- **Output-token budget:** Provide generous `max_tokens` (`16,384`–`32,768`) for complex single-shot coding tasks so reasoning traces finish cleanly without hitting output length caps.
- **Frozen multimodal layers:** Vision and video towers remained frozen during training and were not re-evaluated with this adapter attached. Verification covers English coding, terminal tool use, and technical reasoning at `low` reasoning effort.

## Licensing and Attribution

- **Code, scripts, evaluation summaries, and documentation (this GitHub repository):** Licensed under **Apache-2.0** (see [`LICENSE`](LICENSE)).
- **LoRA adapter weights ([`Jbelnick/Qwen4-35B-A3B-OFv2-LoRA`](https://huggingface.co/Jbelnick/Qwen4-35B-A3B-OFv2-LoRA)):** Licensed under **Creative Commons Attribution-NonCommercial 4.0 International (`CC-BY-NC-4.0`)**, reflecting upstream non-commercial prompt subsets inside `aimar00/OpenFrontier-10K` (`38` train / `6` val rows from `PatronusAI/HaluBench` under `CC-BY-NC-2.0`, and `6` train / `2` val rows from `facebook/research-plan-gen` under `CC-BY-NC` plus its Llama 4 card notice).
- **Base model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`Apache-2.0`), trained via QLoRA on [`unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) (`Apache-2.0`) and evaluated on [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) (`Apache-2.0`).
- **Direct training datasets:** [`aimar00/OpenFrontier-10K`](https://huggingface.co/datasets/aimar00/OpenFrontier-10K) (`MIT`), [`AmanPriyanshu/tool-reasoning-sft-CODING-text_to_terminal_v2-sft-tool-use-agent-data-cleaned-rectified`](https://huggingface.co/datasets/AmanPriyanshu/tool-reasoning-sft-CODING-text_to_terminal_v2-sft-tool-use-agent-data-cleaned-rectified) (`Apache-2.0`), and [`SWE-bench/SWE-smith-trajectories`](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) (`MIT`).
- **Evaluation benchmark:** Suite 12 coding evaluations use **[MiaAI-Lab/local-coding-eval](https://github.com/MiaAI-Lab/local-coding-eval)** (commit `80e940c7`), created by **MiaAI-Lab**. It was used strictly as a held-out evaluation harness with zero 13-gram overlap in training data, and no license file was declared on GitHub as of 2026-12-29.

### Upstream Provenance Caveats

See [`NOTICE`](NOTICE) for full row counts and hashes:

- Inside our `1,420` train / `141` val rows drawn from `aimar00/OpenFrontier-10K`, `PatronusAI/HaluBench` (`38` train, `6` val rows) carries `CC-BY-NC-2.0`, and `facebook/research-plan-gen` (`6` train, `2` val rows) carries `CC-BY-NC` plus the verbatim Llama 4 Community License card notice: *"The Data is released CC-by-NC and is intended for benchmarking purposes only. The goal, grading rubrics and solutions are outputs of Llama 4, and subject to the Llama 4 license ... If you use this portion of the data to create, train, fine tune, or otherwise improve an AI model, which is distributed or made available, you shall also include 'Llama' at the beginning of any such AI model name."* Those `6` train / `2` val rows contain the dataset's `goal` prompt text (classified by the card as a Llama 4 output), even though OpenFrontier-10K paired them with Claude/Gemini teacher completions.
- Within the same `OpenFrontier-10K` slice, `m-a-p/SuperGPQA` (`203` train, `13` val) and `allenai/Dolci-Think-RL-32B` (`3` train, `1` val) carry `ODC-BY`, and `open-r1/codeforces` (`306` train, `38` val) and `bench-llm/or-bench` (`79` train, `1` val) carry `CC-BY-4.0`.
- `AmanPriyanshu`'s dataset inherits `Apache-2.0` from `muellerzr/text_to_terminal_v2`, which reuploaded `Priyansh0305/text_to_terminal-v2` (a root repo with no README or declared license metadata on Hugging Face).
- Both `OpenFrontier-10K` (Claude and Gemini teachers) and `SWE-bench/SWE-smith-trajectories` (SWE-agent trajectories generated with Claude 3.5 Sonnet `claude-3-5-sonnet-20241022` across `95` matched curated train and `11` val rows, and Claude 3.7 Sonnet `claude-3-7-sonnet-20250219` across `5` matched curated train rows) contain reasoning traces or trajectories from proprietary frontier APIs. Because the released adapter weights are `CC-BY-NC-4.0` (non-commercial use only), downstream users should review both the non-commercial terms and the upstream provider and Llama 4 notices before use.

### Acknowledgments

Credit and thanks to **MiaAI-Lab** for creating the **[MiaAI-Lab/local-coding-eval](https://github.com/MiaAI-Lab/local-coding-eval)** Suite 12 coding benchmark harness, to the **Alibaba Qwen Team** for `Qwen/Qwen4-35B-A3B`, and to the upstream dataset and quantization contributors (`aimar00`, `AmanPriyanshu`, the `SWE-bench` team, `unsloth`, and `mlx-community`).

## Citation

If you use `Qwen4-35B-A3B-OFv2-LoRA` or this training recipe in your work, please cite:

```bibtex
@misc{belnick2026qwen4ofv2lora,
  title        = {Qwen4-35B-A3B-OFv2-LoRA: Targeted Attention and Shared-Expert LoRA for Local Agentic Coding},
  author       = {Jason Belnick},
  year         = {2026},
  month        = {December},
  howpublished = {\url{https://huggingface.co/Jbelnick/Qwen4-35B-A3B-OFv2-LoRA}},
  note         = {Code and evaluation data: \url{https://github.com/jbelnick/qwen4-35b-a3b-ofv2-lora}}
}
```
