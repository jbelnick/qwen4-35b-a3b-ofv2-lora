# Qwen4-35B-A3B-OFv2-LoRA

**`54/56 (96.4%)` on Local Coding Eval Suite 12, `35/35 (100%)` multi-turn agentic, and `212.1 tok/s` on a single Apple M4 Max (64 GB) — from a `66.9 MB` (`63.8 MiB`) LoRA trained in `41 minutes` on one `NVIDIA A100-40GB`.**

- **#1 Qwen4-35B-A3B Variant Tested:** Outperforms every one of `36` tested non-LoRA Qwen4-35B-A3B arms (`48` full Suite 12 runs including all `12` LoRA iterations) across Stock, Swift-Qwen4, Swift-Qwen4-Heretic, Thinkingless Q8, and Cyber-Frost v2.
- **Punches Far Above Its Weight Class:** With only `3B` active parameters on a single 64 GB laptop/desktop-class chip, OFv2 outscores `95B–1.1T` MoE models running on Single and Dual NVIDIA DGX Sparks (`128–256 GB`) — including `DeepSeek-V4.1-Flash 1214 (552B)`, `Amazon Ergo 1.1T`, `NemoChonk-Nano 95B`, `Hy4.1 Flash 220B`, and `GLM-5.3-Flash 320B` — at **`2.6×–8.9×` their decode speed**, and outscores `Muse-Glimmer 1.5 4-bit` at `2.3×` its decode speed.
- **Architecture Insight (`+32` checks over `v1`):** Excluding Qwen4's recurrent Gated DeltaNet (`linear_attn.*`) layers and adapting only the `10` full-attention layers plus `40` dense shared-expert layers (`320` F32 tensors / `16.71M` params, `r=32`, `alpha=16`) lifts Suite 12 from `22/56` (`v1`) and `49/56` (Stock) to **`54/56` (`+8.9 pp` over Stock, `+19.1 pp` on single-shot coding)** while emitting **`14.9%` fewer completion tokens**.

| Resource | Link |
|---|---|
| **Adapter Weights (Hugging Face Hub)** | [`Jbelnick/Qwen4-35B-A3B-OFv2-LoRA`](https://huggingface.co/Jbelnick/Qwen4-35B-A3B-OFv2-LoRA) (`CC-BY-NC-4.0`) |
| **Code, Scripts & Evals License (this repo)** | [`Apache-2.0`](LICENSE) |
| **Canonical Base Model** | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`Apache-2.0`) |
| **Adapter Config & Checksums** | [`adapter/adapter_config.json`](adapter/adapter_config.json) and [`SHA256SUMS.txt`](SHA256SUMS.txt) |
| **Machine-Readable Eval Data** | [`evals/suite12_cross_model_leaderboard.json`](evals/suite12_cross_model_leaderboard.json) and [`evals/suite12_and_gen16_summary.json`](evals/suite12_and_gen16_summary.json) |

![Suite 12 Coding Accuracy vs Decode Speed Pareto Frontier](assets/pareto-speed-accuracy.png)

![Qwen4-35B-A3B Family Comparison and Head-to-Head Gains Over Stock](assets/qwen4-family-and-gains.png)

> [!IMPORTANT]
> **Stock `Qwen/Qwen4-35B-A3B` lineage ONLY — NOT compatible with Swift-Qwen4 or other fine-tunes.**
>
> Use this adapter only on Stock `Qwen/Qwen4-35B-A3B` weights or direct quantizations of Stock `Qwen/Qwen4-35B-A3B` (such as `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` or `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit`). Do not apply it to `Swift-Qwen4-35B-A3B`, `Swift-Qwen4-Heretic`, `Cyber-Frost-35B`, or `ThinkingCap-Qwen4`.

---

## Cross-Model Suite 12 Leaderboard

All runs were graded on the identical 12-task Local Coding Eval Suite 12 (`6` multi-turn agentic tasks, `6` single-shot tasks, `57` raw assertions with `1` known harness quirk in `fe_optimistic_store`, so all arms are scored out of **`56` valid checks**: `35` agentic + `21` single-shot; `3/4` on `fe_optimistic_store` counts as a normalized task pass; `0` serving errors across all rows). Full verified data is in [`evals/suite12_cross_model_leaderboard.json`](evals/suite12_cross_model_leaderboard.json).

Only **3 slower ceiling model families** (`4` tested arms running `3.2×–5.2×` slower decode than OFv2) score above OFv2's `54/56`:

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

---

## Qwen4-35B-A3B Family Comparison (48 Full Suite 12 Runs)

Across `36` full Suite 12 runs of non-LoRA Qwen4-35B-A3B variants (`Stock`, `Swift-Qwen4`, `Swift-Qwen4-Heretic`, `Thinkingless Q8`, `Cyber-Frost v2` across Splash & TensorFold and `none`/`low`/`high`/`xhigh` efforts) plus `12` OpenFrontier LoRA iterations (`48` total full runs on Apple M4 Max 64 GB), **`OFv2 LoRA` ranks `#1`**:

| Qwen4-35B-A3B Variant (Best Arm) | Runtime & Effort | Tasks (Raw / Norm) | Valid Checks (/56) | Agentic (/35) | Single-Shot (/21) | Wall Time | Decode Speed |
|---|---|---:|---:|---:|---:|---:|---:|
| **`OFv2 LoRA` (released)** | **Splash 1.9.2 + DFlash2 (`low`)** | **9/12 / 10/12** | **54/56 (96.4%)** | **35/35** | **19/21** | **18.8 m** | **212.1 tok/s** |
| `Swift-Qwen4-Heretic` | TensorFold 1.4.8 (`high`) | 8/12 / 9/12 | 51/56 (91.1%) | 35/35 | 16/21 | 18.7 m | not logged |
| `Stock Qwen4-35B-A3B` | Splash 1.9.2 + DFlash2 (`low`) | 7/12 / 8/12 | 49/56 (87.5%) | 34/35 | 15/21 | 17.6 m | 229.3 tok/s |
| `Swift-Qwen4-35B-A3B` | Splash 1.9.1 + DFlash2 (`high`) | 5/12 / 6/12 | 49/56 (87.5%) | 32/35 | 17/21 | 16.8 m | 212.0 tok/s |
| `Thinkingless Q8` | Splash 1.9.1 + DFlash2 (`low`) | 6/12 / 7/12 | 47/56 (83.9%) | 32/35 | 15/21 | 8.0 m | 192.7 tok/s |
| `Cyber-Frost-35B v2` | Splash 1.9.1 + DFlash2 (`low`) | 6/12 / 7/12 | 46/56 (82.1%) | 34/35 | 12/21 | 12.2 m | 204.8 tok/s |
| `OFv1 LoRA` (with GDN `linear_attn.*`) | Splash 1.9.2 + DFlash2 (`low`) | 1/12 / 2/12 | 22/56 (39.3%) | 22/35 | 0/21 | 20.0 m | 223.8 tok/s |

### Why `v2` Won Over Earlier & Later LoRA Iterations

| Iteration | Key Design Choice | Suite 12 Valid Checks | Unseen `gen16` (/41) | Outcome |
|---|---|---:|---:|---|
| `v1` (`sft_best_lora`) | Included recurrent `linear_attn.*` (GDN); 0% tool-use trajectories | 22/56 (39.3%) | — | Failed (GDN destabilized long rollouts) |
| **`v2` (`sft_v2_best_lora`)** | **Zero `linear_attn.*`; `self_attn` + `mlp.shared_expert` only; `r=32, alpha=16`; `1,926` coding + tool-use rows** | **54/56 (96.4%)** | **22/41 (53.7%)** | **Winner (released; `+32` checks over `v1`)** |
| `v3` | `r=64, alpha=32` + additional synthetic mixes | 21/56 (37.5%) | — | Regressed |
| `v4` | Concise-filtered shards (`1,326` rows) | 49/56 (87.5%) | 24/41 | Trailed `v2` on Suite 12 (`-5` checks) |
| `v6` (`ckpt60`, RFT) | On-policy context-distilled RFT | 43/56 (76.8%) | 28/41 | High `gen16`, regressed on Suite 12 (`-11` checks) |
| `v7` (`ckpt80`) | Balanced RFT blend | 40/56 (71.4%) | 25/41 | Regressed on Suite 12 (`-14` checks) |
| `v8` (`Step 38` / `Step 19`) | Continual SFT on `v2` | 46/56 / 42/56 | 22/41 / 25/41 | Trailed `v2` on Suite 12 (`-8` to `-12` checks) |

---

## Per-Task Suite 12 Breakdown: OFv2 LoRA vs Stock Qwen4

Matched Apple M4 Max (64 GB), Splash `1.9.2` + DFlash2 over `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, `low` effort (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `0` errors). OFv2 gained **`+6` checks** across 4 tasks, had **`1` regression** (`ss_fe_vdom_diff`: `2/2 → 1/2`), finished **`+5` net valid checks ahead (`+8.9 pp`)**, swept **`35/35` agentic checks**, boosted single-shot coding **`+19.1 pp` (`71.4% → 90.5%`)**, and cut total completion tokens by **`14.9%`** (`184,228 → 156,785`).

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

*\*`fe_optimistic_store` has 1 known harness quirk across all tested models; `3/4` is a full `3/3` valid check pass.*

---

## Unseen `gen16` 4K-Cap Stress Screen

On a separate 16-task unseen generalization screen (`41` total checks across Python, JavaScript, Math/Logic, and Calibration) capped tightly at `4,096` output tokens (`2,048` on `math_inclusion_excl`):

| Configuration (`low` effort) | Tasks Passed | Accuracy on Finished Tasks | Total Checks (/41) | Truncated Tasks (`finish_reason="length"`) | Wall Time | Median Decode |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B + OFv2 LoRA`** | **10/16** | **10/10 (100.0%)** (`21/21` checks) | **22/41 (53.7%)** | 6 | 168.3 s | 196.9 tok/s |
| Stock `Qwen4-35B-A3B` (no LoRA) | 9/16 | 9/9 (100.0%) (`17/17` checks) | 17/41 (41.5%) | 7 | 147.7 s | 238.4 tok/s |

- **Zero errors on completed outputs (`10/10 = 100.0%`):** Every single task that OFv2 finished inside the `4,096`-token cap passed `100%` of its checks (`21/21` checks, plus `1/4` partial credit on a truncated JS task = `22/41`).
- **`+12.2 pp` over Stock (`17/41 → 22/41`):** OFv2 solved `js_promise_pool` (`4/4`, where Stock truncated at `0/4`) and delivered `+5` additional checks. All `6` OFv2 misses hit `finish_reason="length"`, confirming that generous `max_tokens` (`16K–32K`) unlocks complex single-shot coding.

---

## Adapter Architecture & Training Summary

- **Targets (`320` F32 tensors / `160` module pairs / `16,711,680` trainable params):**
  - 10 full-attention layers: `self_attn.{q_proj, k_proj, v_proj, o_proj}` (40 pairs)
  - All 40 dense shared-expert layers: `mlp.shared_expert.{gate_proj, up_proj, down_proj}` (120 pairs)
  - Explicitly excludes `linear_attn.*` (Gated DeltaNet), routed MoE `mlp.experts.*`, `mtp.*`, vision encoder, `embed_tokens`, and `lm_head`.
- **Scaling & precision:** `r=32`, `lora_alpha=16` (`0.5×`), `lora_dropout=0.0`, `bias="none"`, F32 weights (`66,896,904` bytes).
- **Dataset counts (seed `20261225`, `0` train/val prompt overlap, `0` Suite 12 13-gram leaks):**
  - `1,928` curated train rows → **`1,926` trained** (`3,093,252` total tokens, `2,166,758` assistant-only masked tokens; `2` `SWE-smith` rows exceeded `8,192` tokens and were dropped).
  - `197` validation rows (`0` dropped).
  - Breakdown of trained rows: `870` `OpenFrontier-10K` STEM/reasoning + `550` `OpenFrontier-10K` coding + `405` `text_to_terminal` Bash tool-use + `101` resolved `SWE-smith` multi-turn SWE trajectories.
- **Training run:** 1 epoch (`121` steps, effective batch size `16`, cosine LR `1.5e-5`, `15` warmup steps, `weight_decay=0.05`, `max_grad_norm=0.5`, `adamw_8bit`, BF16) on `NVIDIA A100-SXM4-40GB` (`41.1 m` / `2,464.7 s`, `27.21 GiB` peak VRAM reserved). Held-out validation loss dropped monotonically from `0.9275` → `0.8541` (`-0.0734` nats / `-7.9%`). See [`evals/sft_v2_training_summary.json`](evals/sft_v2_training_summary.json) and [`evals/smoke_test_v2.json`](evals/smoke_test_v2.json).

---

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

Recommended wire setting: `reasoning_effort="low"` (`max_tokens` `16,384`–`32,768` for complex single-shot coding).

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

---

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

---

## Limitations

- **Stock `Qwen/Qwen4-35B-A3B` base only:** Do not apply to Swift-Qwen4, Swift-Qwen4-Heretic, Cyber-Frost, or other fine-tuned Qwen4 derivatives.
- **Output-token budget:** Provide generous `max_tokens` (`16,384`–`32,768`) for complex single-shot coding tasks so reasoning traces finish cleanly without hitting output length caps.
- **Frozen multimodal layers:** Vision and video towers were kept frozen during training and were not re-evaluated with this adapter attached; verification covers English coding, terminal tool use, and technical reasoning at `low` reasoning effort.

## Repository Layout

- [`assets/pareto-speed-accuracy.png`](assets/pareto-speed-accuracy.png) & [`assets/qwen4-family-and-gains.png`](assets/qwen4-family-and-gains.png) — 2× Retina benchmark charts.
- [`adapter/adapter_config.json`](adapter/adapter_config.json) — PEFT adapter configuration matching the Hugging Face Hub release byte-for-byte (no binary weights stored in Git).
- [`SHA256SUMS.txt`](SHA256SUMS.txt) — SHA-256 checksums for `adapter_model.safetensors` and `adapter_config.json`.
- [`scripts/curate_openfrontier_base.py`](scripts/curate_openfrontier_base.py) — Deterministic OpenFrontier-10K quality/control-token filter.
- [`scripts/curate_v2.py`](scripts/curate_v2.py) — Deterministic v2 coding + tool-use + SWE-smith curation & 13-gram decontamination script.
- [`scripts/train_v2_lora.py`](scripts/train_v2_lora.py) — Reproducible QLoRA training, exact multi-turn assistant-only loss masking, Gate 0 smoke tests, and Splash validation script.
- [`scripts/validate_splash_lora.py`](scripts/validate_splash_lora.py) — Pure-stdlib validator enforcing Splash 1.9.1/1.9.2 Qwen4 LoRA allowlist and safetensors header checks.
- [`evals/`](evals/suite12_cross_model_leaderboard.json) — Verified cross-model Suite 12 leaderboard, curation, training, smoke-test, Splash-validation, and Suite 12 / `gen16` evaluation summaries.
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
